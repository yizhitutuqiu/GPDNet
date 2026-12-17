"""Inspect archived results, check local runs or generate training commands."""

import argparse
from collections import defaultdict
import csv
import hashlib
from importlib.resources import files
import json
import math
from pathlib import Path
import shlex
from statistics import mean

import torch

from .data import EXERCISES, PROTOCOLS, load_splits
from .evaluate import evaluate, load_predictor, metric_for
from .train import prior_scope

FIELDS = ("dataset", "protocol", "fold", "backbone", "task")
TOLERANCE = {
    "root8_mpjpe_mm": 0.01,
    "stored_mpjpe_mm": 0.01,
    "raw_emg_rmse": 0.001,
    "angle_rmse_deg": 0.001,
    "standardized_emg_rmse": 0.0001,
}


def key(row, size=5):
    return tuple(row[k] or "" for k in FIELDS[:size])


def records(name, size=5):
    source = files("gpdnet").joinpath("benchmarks", name + ".csv")
    data = {}
    with source.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            entry = key(row, size)
            if entry in data:
                raise ValueError(f"Duplicate benchmark row: {entry}")
            data[entry] = row
    return data


def verify_value(value, ref):
    expected = float(ref["gpdnet"])
    if not math.isfinite(value) or abs(value - expected) > TOLERANCE[ref["metric"]]:
        raise ValueError(f"{key(ref)}: got {value}, expected {expected} ({ref['metric']})")


def validate_tables(refs, splits, replay):
    for ds, counts in (("mia", (1, 10, 15, 10, 15)), ("gait120", (1, 1, 7, 1, 7))):
        for protocol, expected in zip(PROTOCOLS, counts):
            if sum(k[:2] == (ds, protocol) for k in splits) != expected:
                raise ValueError(f"Incomplete split list: {ds}/{protocol}")
    expected = {
        (*k, b, task)
        for k in splits
        for b in ("convtrans", "bilstm", "fconv")
        for task in ("emg2pose", "pose2emg")
    }
    if set(refs) != expected or not replay.keys() <= refs.keys():
        raise ValueError("Missing or unexpected benchmark runs")
    for k, ref in refs.items():
        if ref["metric"] != metric_for(k[0], k[4], k[1], k[3]):
            raise ValueError(f"Unexpected coordinate or unit: {k}")
        if any(not 0 < float(ref[c]) < math.inf for c in ("bare", "gpdnet")):
            raise ValueError(f"Nonpositive or missing reference: {k}")
        if k in replay:
            verify_value(float(replay[k]["value"]), ref)
            if replay[k]["windows"] != splits[k[:3]]["test"]:
                raise ValueError(f"Incorrect replay denominator: {k}")


def summary(refs, replay):
    groups = defaultdict(list)
    for k, ref in refs.items():
        groups[k[:2] + k[3:]].append(ref)
    print("dataset,protocol,backbone,task,metric,folds,bare,gpdnet,replayed,weights")
    for k, rows in sorted(groups.items()):
        a, b = (mean(float(r[c]) for r in rows) for c in ("bare", "gpdnet"))
        checked = [replay[key(r)] for r in rows if key(r) in replay]
        print(
            *k,
            rows[0]["metric"],
            len(rows),
            f"{a:.8f}",
            f"{b:.8f}",
            len(checked),
            sum(bool(r["filename"]) for r in checked),
            sep=",",
        )


def check_data(spec, root):
    ds, protocol, fold = key(spec, 3)
    data = load_splits(ds, root, protocol, fold or None)
    counts = (len(data.train), len(data.dev), sum(map(len, data.test.values())))
    if (
        counts != tuple(int(spec[s]) for s in ("train", "dev", "test"))
        or data.fingerprint != spec["sha256"]
    ):
        raise ValueError(f"Split or order mismatch for {ds}/{protocol}/{fold}: {counts}")
    return data


def check_weights(args, selected, specs, replay):
    runs = [k for k in selected if k in replay and replay[k]["filename"]]
    if not runs:
        raise ValueError("No packaged checkpoint candidates for this selection")
    last = None
    for k in runs:
        path = args.weights / replay[k]["filename"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != replay[k]["sha256"]:
            raise ValueError(f"Checksum mismatch: {path.name}")
        if k[:3] != last:
            data = check_data(specs[k[:3]], args.data)
            last = k[:3]
        model, stats, cfg = load_predictor(path, args.device)
        if key(cfg) != k or cfg["fusion"] != "dpfd" or cfg["tokens"] != 8:
            raise ValueError(f"Unexpected checkpoint config: {path.name}")
        result = evaluate(model, stats, cfg, data, args.device)
        verify_value(result["value"], selected[k])
        print(f"{path.name}: {result['value']:.8f} {result['metric']} (verified)", flush=True)
    print(
        f"Verified {len(runs)} checkpoints; {len(selected)-len(runs)} other selected runs have no packaged weights."
    )


def run_dir(output, k):
    dataset, protocol, fold, backbone, task = k
    return output / dataset / protocol / (fold or "all") / backbone / task


def compare_results(selected, specs, output):
    """Do not report partial means or silently combine different metric definitions."""
    groups = defaultdict(list)
    for k, ref in selected.items():
        path = run_dir(output, k) / "metrics.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        cfg = report["config"]
        spec = specs[k[:3]]
        scores = report["groups"]
        if (
            key(cfg) != k
            or cfg["fusion"] != "dpfd"
            or cfg["tokens"] != 8
            or report["metric"] != ref["metric"]
            or report["split_sha256"] != spec["sha256"]
            or sum(report["windows"].values()) != int(spec["test"])
            or scores.keys() != report["windows"].keys()
            or set(scores) != (set(EXERCISES) if k[:2] == ("mia", "id") else {k[2] or k[1]})
            or not math.isfinite(report["value"])
            or not math.isclose(mean(scores.values()), report["value"])
        ):
            raise ValueError(f"Invalid result or mismatched protocol: {path}")
        groups[k[:2] + k[3:]].append((float(ref["gpdnet"]), report["value"]))
    print("dataset,protocol,backbone,task,metric,folds,reference,retrained,delta")
    for k, pairs in sorted(groups.items()):
        reference, measured = map(mean, zip(*pairs))
        print(
            *k,
            metric_for(k[0], k[3], k[1], k[2]),
            len(pairs),
            f"{reference:.8f}",
            f"{measured:.8f}",
            f"{measured-reference:+.8f}",
            sep=",",
        )


def commands(selected, data, output):
    """Emit one prior run per unique training domain, then all requested predictors."""
    priors = set()
    for dataset, protocol, fold, backbone, task in selected:
        base = ["--dataset", dataset, "--data", str(data)]
        domain, held = prior_scope(protocol, fold or None)
        prior = output / dataset / domain / (held or "all") / "prior"
        if prior not in priors:
            opts = ["--protocol", domain] + (["--fold", held] if held else [])
            yield shlex.join(
                ["python", "-m", "gpdnet.train", "1", *base, *opts, "--output", str(prior)]
            )
            priors.add(prior)
        dest = run_dir(output, (dataset, protocol, fold, backbone, task))
        opts = ["--protocol", protocol] + (["--fold", fold] if fold else [])
        yield shlex.join(
            [
                "python",
                "-m",
                "gpdnet.train",
                "2",
                *base,
                *opts,
                "--task",
                task,
                "--backbone",
                backbone,
                "--prior",
                str(prior / "best.pt"),
                "--output",
                str(dest),
            ]
        )
        yield shlex.join(
            [
                "python",
                "-m",
                "gpdnet.evaluate",
                str(dest / "best.pt"),
                "--data",
                str(data),
                "--output",
                str(dest / "metrics.json"),
            ]
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("mia", "gait120"))
    parser.add_argument("--protocol", choices=PROTOCOLS)
    parser.add_argument("--backbone", choices=("convtrans", "bilstm", "fconv"))
    parser.add_argument("--task", choices=("emg2pose", "pose2emg"))
    parser.add_argument("--fold")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--weights", type=Path, help="Audit original files by hash, not retrained models"
    )
    mode.add_argument(
        "--commands", type=Path, help="Print commands using this run root; do not execute"
    )
    mode.add_argument(
        "--results", type=Path, help="Compare a complete set of new metrics to the reference"
    )
    args = parser.parse_args()
    if args.results and (args.data or args.fold):
        parser.error(
            "Use --results without --data or --fold; complete protocol groups are required"
        )
    if (args.commands or args.weights or args.data) and not (args.dataset and args.data):
        parser.error("Specify --dataset and --data together for data or checkpoint operations")
    if args.fold and not (args.data or args.commands):
        parser.error("Fold selection is for data checks, replay or commands, not macro averages")
    refs, specs, replay = records("reference"), records("splits", 3), records("replay")
    validate_tables(refs, specs, replay)
    selected = {
        k: row
        for k, row in refs.items()
        if all(not getattr(args, f) or getattr(args, f) == row[f] for f in FIELDS)
    }
    if not selected:
        parser.error("No matching benchmark runs")
    if args.results:
        compare_results(selected, specs, args.results)
    elif args.commands:
        for cmd in commands(selected, args.data, args.commands):
            print(cmd)
    elif args.weights:
        check_weights(args, selected, specs, replay)
    elif args.data:
        for k in sorted({k[:3] for k in selected}):
            check_data(specs[k], args.data)
            print(*k, "verified")
    else:
        summary(selected, replay)


if __name__ == "__main__":
    main()
