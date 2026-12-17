"""Evaluate a trained Stage 2 model or predict from one modality."""

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import load_splits, root_relative
from .model import GPDNet
from .prior import Prior


def load_predictor(checkpoint, device):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = saved["config"]
    if cfg["stage"] != 2:
        raise ValueError("Expected a Stage 2 checkpoint")
    prior = Prior(cfg["dataset"], cfg["tokens"]) if cfg["tokens"] else None
    model = GPDNet(
        cfg["task"],
        prior,
        dataset=cfg["dataset"],
        backbone=cfg["backbone"],
        fusion=cfg["fusion"],
        freeze_ema=cfg["freeze_ema"],
    )
    model.load_state_dict(saved["model"])
    stats = {k: v.to(device) for k, v in saved["stats"].items()}
    return model.to(device).eval(), stats, cfg


def pair(task, motion, emg):
    return (motion, emg) if task == "pose2emg" else (emg, motion)


def raw_emg(x, stats):
    if "emg_std" not in stats:
        return x
    return x * stats["emg_std"] + stats["emg_mean"]


@torch.inference_mode()
def predict(model, stats, x):
    """Input and output in dataset units. No paired target or action label required."""
    model.eval()
    to_motion = model.task == "emg2pose"
    expected = (30, 25, 3) if model.dataset == "mia" and not to_motion else (30, model.inputs)
    if x.shape[1:] != expected or not len(x):
        raise ValueError(
            f"{model.dataset}/{model.task} expects a nonempty batch of clips "
            f"with shape {expected}, got batch shape {tuple(x.shape)}"
        )
    if not torch.isfinite(x).all():
        raise ValueError("Input clips contain NaN or infinite values")
    if model.dataset == "gait120":
        name = "emg" if to_motion else "angles"
        x = (x - stats[name + "_mean"]) / stats[name + "_std"]
    elif not to_motion:
        x = root_relative(x)
    y = model(x)
    if not to_motion:
        return raw_emg(y, stats)
    if model.dataset == "gait120":
        return y * stats["angles_std"] + stats["angles_mean"]
    return root_relative(y)


@torch.inference_mode()
def score(model, loader, stats, device, *, selection=False, both_coordinates=False):
    """Selection uses coordinate RMSE. Pose reporting can expose both conventions."""
    model.eval()
    total, count = 0.0, 0
    stored = 0.0
    for motion, emg, _ in loader:
        x, target = pair(model.task, motion.to(device), emg.to(device))
        pred = model(x)
        if model.dataset == "mia" and model.task == "emg2pose" and not selection:
            target = root_relative(target)
            error = (root_relative(pred) - target).double()
            if both_coordinates:
                stored += torch.linalg.vector_norm((pred - target).double(), dim=-1).sum().item()
            distances = torch.linalg.vector_norm(error, dim=-1)
            total += distances.sum().item()
            count += distances.numel()
        else:
            if model.dataset == "mia" and model.task == "pose2emg":
                pred = raw_emg(pred, stats)
            error = pred - target
            if model.dataset == "gait120" and model.task == "emg2pose":
                error = error * stats["angles_std"]
            total += error.double().square().sum().item()
            count += error.numel()
    if not count or not math.isfinite(total):
        raise ValueError("Empty evaluation or non-finite predictions")
    if model.dataset == "mia" and model.task == "emg2pose" and not selection:
        if both_coordinates:
            return {
                "root8_mpjpe_mm": 1000 * total / count,
                "stored_mpjpe_mm": 1000 * stored / count,
            }
        return 1000 * total / count
    return math.sqrt(total / count)


def metric_for(dataset, task, protocol, backbone):
    if dataset == "mia" and task == "emg2pose":
        # Table 1 re-centers predictions only for ConvTrans ID and shared OOD.
        recenter = backbone == "convtrans" and not protocol.startswith("strict-")
        return "root8_mpjpe_mm" if recenter else "stored_mpjpe_mm"
    if dataset == "mia":
        return "raw_emg_rmse"
    return "angle_rmse_deg" if task == "emg2pose" else "standardized_emg_rmse"


def evaluate(model, stats, cfg, splits, device, batch_size=None):
    """Return the archived metric and, for MIA pose, the alternative in the same pass."""
    if cfg.get("split_sha256", splits.fingerprint) != splits.fingerprint:
        raise ValueError("Checkpoint split differs from the supplied data")
    for key, value in splits.stats.items():
        torch.testing.assert_close(value, stats[key].cpu(), atol=1e-10, rtol=1e-5)
    metric = metric_for(model.dataset, model.task, cfg["protocol"], model.temporal.backbone)
    if batch_size is None:
        batch_size = 128 if model.dataset == "gait120" else 64
    metrics = {}
    # Gait120 evaluation ran in the training process with deterministic convolutions.
    context = (
        torch.backends.cudnn.flags(
            enabled=True,
            deterministic=True,
            benchmark=False,
            allow_tf32=torch.backends.cudnn.allow_tf32,
        )
        if model.dataset == "gait120"
        else nullcontext()
    )
    with context:
        for group, ds in splits.test.items():
            result = score(model, DataLoader(ds, batch_size), stats, device, both_coordinates=True)
            if not isinstance(result, dict):
                result = {metric: result}
            for name, value in result.items():
                metrics.setdefault(name, {})[group] = value
    return dict(
        config=cfg,
        metric=metric,
        batch_size=batch_size,
        groups=metrics[metric],
        split_sha256=splits.fingerprint,
        value=mean(metrics[metric].values()),
        all_metrics={k: mean(v.values()) for k, v in metrics.items()},
        windows={k: len(v) for k, v in splits.test.items()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path, help="Evaluate the original protocol and fold")
    source.add_argument("--input", type=Path, help="Predict from one batch of clips (.npy)")
    parser.add_argument("--output", type=Path, help="Metrics (.json) or predictions (.npy)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.input and (args.input.suffix != ".npy" or not args.output):
        parser.error("--input requires a .npy file and an --output path")
    if args.output:
        ext = ".npy" if args.input else ".json"
        if args.output.suffix != ext or args.output.exists():
            parser.error(f"Provide an unused {ext} output path")
    model, stats, cfg = load_predictor(args.checkpoint, args.device)
    if args.input:
        try:
            clips = np.load(args.input, allow_pickle=False)
            if not isinstance(clips, np.ndarray) or clips.ndim < 2 or clips.dtype.kind not in "iuf":
                parser.error("Expected a real numeric .npy array with a batch dimension")
            x = torch.from_numpy(clips.astype(np.float32, copy=False))
            y = [
                predict(model, stats, part.to(args.device)).cpu()
                for part in x.split(args.batch_size or 64)
            ]
        except ValueError as exc:
            parser.error(str(exc))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.output, torch.cat(y).numpy())
        return

    splits = load_splits(cfg["dataset"], args.data, cfg["protocol"], cfg["fold"])
    result = evaluate(model, stats, cfg, splits, args.device, args.batch_size)
    report = json.dumps(result, indent=2, allow_nan=False)
    print(report)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n")


if __name__ == "__main__":
    main()
