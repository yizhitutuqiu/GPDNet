"""Published MIA lists and trial-disjoint Gait120 protocols."""

from collections import defaultdict
from dataclasses import dataclass
import json
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, TensorDataset

EXERCISES = (
    "ElbowPunch",
    "FrontKick",
    "FrontPunch",
    "HighKick",
    "HookPunch",
    "JumpingJack",
    "KneeKick",
    "LegBack",
    "LegCross",
    "RonddeJambe",
    "Running",
    "Shuffle",
    "SideLunges",
    "SlowSkater",
    "Squat",
)
PROTOCOLS = ("id", "shared-person", "shared-exercise", "strict-person", "strict-exercise")


@dataclass
class Splits:
    train: Dataset
    dev: Dataset
    test: dict[str, Dataset]
    stats: dict[str, torch.Tensor]
    fingerprint: str = ""


def split_digest(train, dev, test):
    """Fingerprint ordered window IDs, without publishing any individual paths."""
    h = hashlib.sha256()
    for group in (train, dev, test):
        for key in group:
            h.update(str(key).encode("utf-8") + b"\n")
        h.update(b"\0")
    return h.hexdigest()


def root_relative(pose):
    return pose - pose[..., 8:9, :]


class MIA(Dataset):
    def __init__(self, root, paths):
        self.root, self.paths = root, paths
        if not paths or len(set(paths)) != len(paths):
            raise ValueError("Empty or duplicate MIA windows")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.root / self.paths[index]
        pose = torch.from_numpy(np.load(path / "joints3d.npy")[:, :25]).float()
        emg = torch.from_numpy(np.load(path / "emgvalues.npy")).float()
        if pose.shape != (30, 25, 3) or emg.shape != (30, 8):
            raise ValueError(f"Unexpected shape at {path}: {pose.shape}, {emg.shape}")
        if not torch.isfinite(pose).all() or not torch.isfinite(emg).all():
            raise ValueError(f"Nonfinite signals at {path}")
        return root_relative(pose), emg, EXERCISES.index(path.parent.name)


def mia_splits(root, protocol, fold):
    base = root / "musclesinaction" / "ablation"

    def read(name):
        lines = (base / name).read_text().splitlines()
        paths = [Path(s.strip()) for s in lines if s.strip()]
        for p in paths:
            if len(p.parts) != 5 or p.parts[0] != "MIADatasetOfficial" or ".." in p.parts:
                raise ValueError(f"Malformed MIA entry: {p}")
            if p.parts[2] not in {f"Subject{i}" for i in range(10)} or p.parts[3] not in EXERCISES:
                raise ValueError(f"Unexpected subject or exercise: {p}")
        return paths

    if protocol == "id":
        train = sorted(read("datasetsplits/train.txt"))
        groups = {ex: read(f"generalization_ID_nocond_exercises/val{ex}.txt") for ex in EXERCISES}
        if any(p.parts[3] != ex for ex, paths in groups.items() for p in paths):
            raise ValueError("MIA ID exercise does not match its reporting group")
        dev = sorted(p for paths in groups.values() for p in paths)
    else:
        if protocol.endswith("person"):
            if fold not in {f"Subject{i}" for i in range(10)}:
                raise ValueError("MIA person fold: Subject0 through Subject9")
            prefix = "generalization_ID_nocond_people"
            train = read(f"{prefix}/train.txt")
            outer = read(f"{prefix}/val{fold}.txt")
            column = 2
        else:
            if fold not in EXERCISES:
                raise ValueError(f"MIA exercise fold must be one of {EXERCISES}")
            train = read(f"generalizationexercises/train_{fold}.txt")
            outer = read(f"generalizationexercises/val_{fold}.txt")
            column = 3
        train = [p for p in train if p.parts[column] != fold]
        if any(p.parts[column] != fold for p in outer):
            raise ValueError("Unexpected group in the outer fold")
        groups = {fold: outer}
        if protocol.startswith("strict"):
            people = sorted({p.parts[2] for p in train})
            inner = people[602 % len(people)]
            dev = [p for p in train if p.parts[2] == inner]
            train = [p for p in train if p.parts[2] != inner]
            if set(dev).intersection(outer):
                raise ValueError("Outer group leaked into validation")
        else:
            dev = outer  # Historical shared protocol uses the same list for selection.
    if set(train).intersection(dev) or any(set(train).intersection(g) for g in groups.values()):
        raise ValueError("Train/evaluation overlap")
    return Splits(
        MIA(root, train),
        MIA(root, dev),
        {k: MIA(root, v) for k, v in groups.items()},
        {},
        split_digest(train, dev, (p for group in groups.values() for p in group)),
    )


def partition_trials(keys):
    trials = defaultdict(set)
    for key in keys:
        person, action, trial, *_ = key.split("/")
        trials[person, action].add(trial)
    assignment, exceptions = {}, []
    for group, available in sorted(trials.items()):
        ordered = sorted(available, key=lambda s: int(s.removeprefix("Trial")))
        for index, trial in enumerate(ordered):
            split = "train"
            if len(ordered) >= 2 and index == len(ordered) - 1:
                split = "test"
            elif len(ordered) >= 3 and index == len(ordered) - 2:
                split = "dev"
            assignment[(*group, trial)] = split
        if len(ordered) < 3:
            exceptions.append(dict(person=group[0], action=group[1], trials=ordered))
    return np.array([assignment[tuple(k.split("/")[:3])] for k in keys]), exceptions


def gait_splits(root, protocol, fold):
    if not (root / "READY.json").is_file():
        raise ValueError("Run scripts/prepare_gait120.py to completion first")
    spec = json.loads((root / "specification.json").read_text())
    hashes = json.loads((root / "READY.json").read_text()).get("cache_sha256")
    pieces = defaultdict(list)
    for i in range(1, 121):
        person = f"S{i:03d}"
        path = root / f"{person}.npz"
        if hashes is not None and hashlib.sha256(path.read_bytes()).hexdigest() != hashes.get(
            person
        ):
            raise ValueError(f"Changed Gait120 cache: {path}")
        with np.load(path) as pack:
            for field in ("angles", "emg", "labels", "keys"):
                pieces[field].append(pack[field])
        keys = pieces["keys"][-1]
        labels = pieces["labels"][-1]
        if labels.shape != (len(keys),) or any(
            len(k.split("/")) != 5
            or k.split("/")[0] != person
            or not 0 <= label < len(spec["tasks"])
            or k.split("/")[1] != spec["tasks"][label]
            for k, label in zip(keys, labels)
        ):
            raise ValueError(f"Incorrect subject or action labels in {path}")
        for field, width in (("angles", 6), ("emg", 12)):
            values = pieces[field][-1]
            if values.shape != (len(keys), 30, width) or not np.isfinite(values).all():
                raise ValueError(f"Malformed {field} in {path}")
    data = {field: np.concatenate(parts) for field, parts in pieces.items()}
    keys = data.pop("keys")
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate Gait120 windows")
    pools, _ = partition_trials(keys)
    people = np.array([k.split("/")[0] for k in keys])
    actions = np.array([k.split("/")[1] for k in keys])
    masks = {}
    for split in ("train", "dev", "test"):
        mask = pools == split
        if protocol.endswith("person"):
            subjects = np.isin(people, spec["subjects"][split])
            mask = subjects if protocol == "strict-person" else mask & subjects
        elif protocol.endswith("exercise"):
            if fold not in spec["tasks"]:
                raise ValueError(f"Unknown exercise. Expected one of {spec['tasks']}")
            target = split == "test" or (split == "dev" and protocol == "shared-exercise")
            mask &= (actions == fold) if target else (actions != fold)
        if not mask.any():
            raise ValueError(f"Empty {split} split")
        masks[split] = mask

    trial_groups = [{tuple(k.split("/")[:3]) for k in keys[m]} for m in masks.values()]
    if len(set.union(*trial_groups)) != sum(map(len, trial_groups)):
        raise ValueError("Gait120 trial leakage")
    fit = masks["train"] if protocol.startswith("strict") else pools == "train"
    stats = {}
    for name in ("angles", "emg"):
        source = data[name][fit]
        mean = source.mean((0, 1), dtype=np.float64).astype(np.float32)
        std = source.std((0, 1), dtype=np.float64).clip(min=1e-6).astype(np.float32)
        stats[name + "_mean"], stats[name + "_std"] = torch.from_numpy(mean), torch.from_numpy(std)
        data[name] = (data[name] - mean) / std

    def subset(split):
        return TensorDataset(
            *(torch.from_numpy(data[k][masks[split]]) for k in ("angles", "emg", "labels"))
        )

    return Splits(
        subset("train"),
        subset("dev"),
        {fold or protocol: subset("test")},
        stats,
        split_digest(*(keys[masks[s]] for s in ("train", "dev", "test"))),
    )


def load_splits(dataset, root, protocol, fold=None):
    if protocol not in PROTOCOLS or dataset not in ("mia", "gait120"):
        raise ValueError((dataset, protocol))
    if fold and (protocol == "id" or (dataset == "gait120" and protocol.endswith("person"))):
        raise ValueError("This protocol does not take a fold")
    loader = mia_splits if dataset == "mia" else gait_splits
    return loader(Path(root), protocol, fold)
