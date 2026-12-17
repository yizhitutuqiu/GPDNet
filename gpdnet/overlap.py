"""Check exact paired-frame overlap and optionally rescore MIA ID without those windows."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .data import EXERCISES, MIA, load_splits
from .evaluate import evaluate, load_predictor


def paired_frames(directory):
    """Compare raw signals before root centering, normalization or dtype conversion."""
    emg = np.load(directory / "emgvalues.npy", allow_pickle=False)
    pose = np.load(directory / "joints3d.npy", allow_pickle=False)[:, :25]
    if emg.shape != (30, 8) or pose.shape != (30, 25, 3):
        raise ValueError(f"Invalid MIA clip: {directory}")
    for e, p in zip(emg, pose):
        yield hashlib.sha256(e.tobytes() + p.tobytes()).digest()


def audit(root, splits, check_ood=False):
    # Index only the reporting set. Retain the matching train IDs so that
    # each outer fold can be checked against its own source training pool.
    index = defaultdict(list)
    for path in splits.dev.paths:
        for frame in paired_frames(root / path):
            index[frame].append(path)
    matches = defaultdict(set)
    common = set()
    for path in splits.train.paths:
        for frame in paired_frames(root / path):
            if frame in index:
                common.add(frame)
                for val in index[frame]:
                    matches[val].add(path)
    counts = Counter(p for frame in common for p in index[frame])
    result = dict(
        train_windows=len(splits.train),
        report_windows=len(splits.dev),
        overlapping_windows=len(counts),
        fully_covered_windows=sum(n == 30 for n in counts.values()),
        matching_report_frame_positions=sum(counts.values()),
        unique_matching_frames=len(common),
        remaining_windows=len(splits.dev) - len(counts),
    )
    if check_ood:
        train, report = set(splits.train.paths), set(splits.dev.paths)
        folds = {}
        for axis, labels in (
            ("person", [f"Subject{i}" for i in range(10)]),
            ("exercise", EXERCISES),
        ):
            for protocol in ("shared-" + axis, "strict-" + axis):
                for fold in labels:
                    outer = load_splits("mia", root, protocol, fold)
                    source = set(outer.train.paths)
                    test = set(outer.test[fold].paths)
                    if not source <= train or not test <= report:
                        raise ValueError(f"Unindexed paths in {protocol}/{fold}")
                    folds[protocol + "/" + fold] = sum(
                        not source.isdisjoint(matches.get(p, ())) for p in test
                    )
        result["stage2_overlapping_test_windows"] = folds
    return result, set(matches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--check-ood", action="store_true")
    parser.add_argument("--checkpoint", type=Path, action="append", default=[])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    splits = load_splits("mia", args.data, "id")
    result, exclude = audit(args.data, splits, args.check_ood)
    if args.checkpoint:
        from dataclasses import replace

        filtered = replace(
            splits,
            test={
                action: MIA(args.data, [p for p in group.paths if p not in exclude])
                for action, group in splits.test.items()
            },
        )
        result["fixed_model_sensitivity"] = []
        for path in args.checkpoint:
            model, stats, cfg = load_predictor(path, args.device)
            if cfg["dataset"] != "mia" or cfg["protocol"] != "id":
                parser.error("Sensitivity requires a MIA ID predictor")
            full = evaluate(model, stats, cfg, splits, args.device)
            subset = evaluate(model, stats, cfg, filtered, args.device)
            result["fixed_model_sensitivity"].append(
                dict(
                    checkpoint=path.name,
                    metric=full["metric"],
                    original=full["value"],
                    filtered=subset["value"],
                    remaining_by_exercise=subset["windows"],
                )
            )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
