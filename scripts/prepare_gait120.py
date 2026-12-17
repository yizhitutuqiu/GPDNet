"""Read official MATLAB tables and construct subject-isolated physical-time windows."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

TASKS = (
    "LevelWalking",
    "StairAscent",
    "StairDescent",
    "SlopeAscent",
    "SlopeDescent",
    "SitToStand",
    "StandToSit",
)
ANGLES = (
    "hip_flexion_r",
    "hip_adduction_r",
    "hip_rotation_r",
    "knee_angle_r",
    "ankle_angle_r",
    "subtalar_angle_r",
)


def normalize_opaque_fields(value):
    """Bridge stock SciPy's legacy opaque field names to mat-io's named API."""
    from scipy.io.matlab._mio5_params import MatlabOpaque

    if isinstance(value, dict):
        return {k: normalize_opaque_fields(v) for k, v in value.items()}
    if not isinstance(value, np.ndarray):
        return value
    if isinstance(value, MatlabOpaque) and value.dtype.names == ("s0", "s1", "s2", "arr"):
        names = ("_Name", "_TypeSystem", "_Class", "_ObjectMetadata")
        result = np.empty(value.shape, dtype=[(name, object) for name in names]).view(MatlabOpaque)
        for idx in np.ndindex(value.shape):
            for old, new in zip(value.dtype.names, names):
                item = value[idx][old]
                result[idx][new] = item.decode() if isinstance(item, bytes) else item
        return result
    if value.dtype == object:
        for idx in np.ndindex(value.shape):
            value[idx] = normalize_opaque_fields(value[idx])
    elif value.dtype.names:
        for idx in np.ndindex(value.shape):
            for name in value.dtype.names:
                value[idx][name] = normalize_opaque_fields(value[idx][name])
    return value


def load_tables(path):
    import matio.matio5 as reader
    from matio import load_from_mat

    if not getattr(reader, "_gait_compat", False):
        original_load, original_sub = reader.loadmat, reader.read_subsystem
        reader.loadmat = lambda *a, **k: normalize_opaque_fields(original_load(*a, **k))
        reader.read_subsystem = lambda *a, **k: normalize_opaque_fields(original_sub(*a, **k))
        reader._gait_compat = True
    return simplify(load_from_mat(str(path)))


def simplify(value):
    import pandas as pd

    if isinstance(value, pd.DataFrame):
        return value
    if isinstance(value, dict):
        return {k: simplify(v) for k, v in value.items() if not k.startswith("__")}
    if isinstance(value, np.ndarray) and value.size == 1:
        if value.dtype.names:
            return {name: simplify(value.reshape(-1)[0][name]) for name in value.dtype.names}
        if value.dtype == object:
            return simplify(value.item())
    return value


def read_mot(path):
    import pandas as pd

    with Path(path).open() as handle:
        for line in handle:
            if line.strip().lower() == "endheader":
                break
        else:
            raise ValueError(f"No endheader: {path}")
        table = pd.read_csv(handle, sep=r"\s+")
    times = table["time"].to_numpy(dtype=np.float64)
    if len(times) < 30 or not np.allclose(np.diff(times), 0.01, atol=1e-5):
        raise ValueError(f"Expected >=30 samples at 100Hz: {path}")
    return times, table[list(ANGLES)].to_numpy(dtype=np.float32)


def align_envelope(envelope, angles):
    envelope = np.asarray(envelope, dtype=np.float32)
    if envelope.ndim != 2 or envelope.shape[1] != 12 or len(envelope) != 20 * len(angles):
        raise ValueError(
            f"2000Hz EMG / 100Hz motion sample mismatch: {envelope.shape}, {angles.shape}"
        )
    if not np.isfinite(envelope).all() or not np.isfinite(angles).all():
        raise ValueError("Nonfinite signal")
    if envelope.min() < -1e-10:
        raise ValueError("Envelope must be nonnegative")
    return envelope.reshape(len(angles), 20, 12).mean(axis=1)


def subject_split(subjects):
    subjects = list(sorted(subjects))
    if len(subjects) != 120:
        raise ValueError(f"Expected 120 subjects, found {len(subjects)}")
    order = np.random.default_rng(602).permutation(subjects).tolist()
    return dict(train=sorted(order[:84]), dev=sorted(order[84:102]), test=sorted(order[102:]))


def source_digest(root):
    digest = hashlib.sha256()
    files = [root / "EMG/ProcessedData.mat", *sorted((root / "JointAngle").glob("*/Trial*/*.mot"))]
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.stat().st_size.to_bytes(8, "big"))
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def prepare(DATA, inspect=False):
    import pandas as pd

    OUT = DATA / "prepared_30frames"
    people = sorted(
        p.parent.parent.name for p in (DATA / "extracted").glob("*/EMG/ProcessedData.mat")
    )
    split = subject_split(people)
    if inspect:
        d = load_tables(DATA / "extracted/S001/EMG/ProcessedData.mat")
        print("tasks", list(d), flush=True)
        sample = d["LevelWalking"]["Trial01"]["Step01"]["EMGs_env"]
        print("table", type(sample), sample.shape, list(sample.columns), sample.head(2), flush=True)
        times, angles = read_mot(DATA / "extracted/S001/JointAngle/LevelWalking/Trial01/step01.mot")
        emg = align_envelope(sample.to_numpy(), angles)
        print("alignment_verified", emg.shape, angles.shape, "time", times[[0, -1]], flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    specification = dict(
        seed=602,
        subjects=split,
        angles=list(ANGLES),
        tasks=list(TASKS),
        frame_rate=100,
        emg_rate=2000,
        window=30,
        stride=15,
        normalization="train-only channel mean/std; no MVC, no phase resampling",
    )
    manifest = OUT / "specification.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != specification:
            raise ValueError("Cached and requested preprocessing specifications differ")
    else:
        manifest.write_text(json.dumps(specification, indent=2) + "\n")
    errors, accepted, emg_columns = [], [], None
    for i, person in enumerate(people):
        cache = OUT / f"{person}.npz"
        audit = OUT / f"{person}_audit.json"
        source_hash = source_digest(DATA / "extracted" / person)
        if cache.exists() and audit.exists():
            record = json.loads(audit.read_text())
            if (
                record.get("source_sha256") != source_hash
                or record.get("cache_sha256") != hashlib.sha256(cache.read_bytes()).hexdigest()
            ):
                raise ValueError(f"Changed or unverified {person}; prepare in a fresh directory")
            columns = record["emg_columns"]
            if emg_columns is not None and columns != emg_columns:
                raise ValueError(f"Unexpected EMG ordering in {cache}")
            emg_columns = columns
            continue
        d = load_tables(DATA / "extracted" / person / "EMG/ProcessedData.mat")
        emgs, angles_all, labels, keys = [], [], [], []
        for label, task in enumerate(TASKS):
            for mot in sorted(
                (DATA / "extracted" / person / "JointAngle" / task).glob("Trial*/*.mot")
            ):
                trial, step = mot.parent.name, mot.stem.capitalize()
                try:
                    table = d[task][trial][step]["EMGs_env"]
                    if not isinstance(table, pd.DataFrame):
                        raise ValueError("EMGs_env is not a table")
                    columns = list(map(str, table.columns))
                    if emg_columns is None:
                        emg_columns = columns
                    if columns != emg_columns:
                        raise RuntimeError("EMG column ordering changed")
                    _, angle = read_mot(mot)
                    emg = align_envelope(table.to_numpy(), angle)
                except (KeyError, ValueError) as error:
                    errors.append(
                        dict(subject=person, path=str(mot.relative_to(DATA)), error=str(error))
                    )
                    continue
                starts = range(0, len(angle) - 29, 15)
                for start in starts:
                    emgs.append(emg[start : start + 30])
                    angles_all.append(angle[start : start + 30])
                    labels.append(label)
                    keys.append(f"{person}/{task}/{trial}/{step}/{start}")
                accepted.append(
                    dict(
                        subject=person,
                        task=task,
                        trial=trial,
                        step=step,
                        motion_frames=len(angle),
                        emg_samples=len(table),
                        windows=len(starts),
                    )
                )
        if not keys:
            raise ValueError(f"No usable windows for {person}")
        tmp = cache.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            emg=np.stack(emgs),
            angles=np.stack(angles_all),
            labels=np.array(labels),
            keys=np.array(keys),
        )
        tmp.replace(cache)
        (OUT / f"{person}_audit.json").write_text(
            json.dumps(
                dict(
                    emg_columns=emg_columns,
                    source_sha256=source_hash,
                    cache_sha256=hashlib.sha256(cache.read_bytes()).hexdigest(),
                    accepted=[a for a in accepted if a["subject"] == person],
                    errors=[e for e in errors if e["subject"] == person],
                ),
                indent=2,
            )
            + "\n"
        )
        print(
            f"{i+1}/120 {person}: {len(keys)} windows, rejected cycles={len([e for e in errors if e['subject']==person])}",
            flush=True,
        )
    audits = [json.loads((OUT / f"{p}_audit.json").read_text()) for p in people]
    counts = {
        name: sum(v["windows"] for a in audits for v in a["accepted"] if v["subject"] in subjects)
        for name, subjects in split.items()
    }
    all_errors = [e for a in audits for e in a["errors"]]
    all_accepted = [e for a in audits for e in a["accepted"]]
    # Abort rather than silently launch an experiment on an unrepresentative parsed subset.
    if not all(counts.values()) or len(all_errors) > 0.05 * (len(all_errors) + len(all_accepted)):
        raise ValueError(
            f"Empty split or excessive rejections: {counts}, {len(all_errors)} rejected"
        )
    (OUT / "READY.json").write_text(
        json.dumps(
            dict(
                completed=time.time(),
                cache_sha256={p: a["cache_sha256"] for p, a in zip(people, audits)},
                counts=counts,
                accepted_cycles=len(all_accepted),
                rejected_cycles=all_errors,
                subjects=split,
                emg_columns=audits[0]["emg_columns"],
                angle_columns=list(ANGLES),
                source_only_normalization=True,
                physical_time_windows=True,
            ),
            indent=2,
        )
        + "\n"
    )
    print("READY", counts, "accepted cycles", len(all_accepted), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "root", type=Path, help="Directory containing extracted/S001, ..., extracted/S120"
    )
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    prepare(args.root, args.inspect)
