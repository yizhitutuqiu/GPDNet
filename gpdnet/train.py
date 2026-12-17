"""Train a paired prior or a directional predictor on one protocol and fold."""

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import PROTOCOLS, load_splits
from .evaluate import pair, score
from .model import GPDNet
from .prior import Prior


def prior_scope(protocol, fold):
    return (protocol, fold) if protocol.startswith("strict") else ("id", None)


def load_prior(path, dataset, protocol, fold, fingerprint=None):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    cfg = saved["config"]
    expected = (1, dataset, *prior_scope(protocol, fold))
    actual = (cfg["stage"], cfg["dataset"], cfg["protocol"], cfg["fold"])
    if actual != expected:
        raise ValueError(f"Wrong Stage 1 checkpoint: expected {expected}, got {actual}")
    if fingerprint and cfg.get("split_sha256") != fingerprint:
        raise ValueError("Stage 1 checkpoint does not match the expected prior split")
    prior = Prior(dataset, cfg["tokens"])
    prior.load_state_dict(saved["model"])
    return prior


def batches(loader, dataset, seed, start=0):
    if dataset == "gait120":
        step = start
        while True:
            rng = np.random.default_rng(np.random.SeedSequence([seed, step]))
            idx = rng.choice(len(loader.dataset), loader.batch_size, replace=False)
            yield loader.dataset[idx]
            step += 1
    else:
        while True:
            yield from loader


@torch.no_grad()
def initialize_table(model, loader, device):
    from sklearn.cluster import KMeans

    model.eval()
    vectors, count = [], 0
    for pose, emg, _ in batches(loader, model.dataset, 602, start=100000):
        for mod, x in ((model.joints3d, pose), (model.emg, emg)):
            z = mod.encode(x.to(device))[1].reshape(-1, 256)
            vectors.append(z.cpu())
            count += len(z)
        if count >= 5000:
            break
    mia = model.dataset == "mia"
    km = KMeans(
        n_clusters=256, n_init=3, random_state=42 if mia else 602, max_iter=300 if mia else 100
    )
    centers = km.fit(torch.cat(vectors)[:5000].numpy()).cluster_centers_
    model.vq.embedding.copy_(torch.from_numpy(centers))
    model.vq.ema_cluster_size.fill_(1.0)
    model.vq.ema_embed_sum.copy_(model.vq.embedding)
    model.train()


def pretrain_loss(model, batch, step, steps):
    gait = model.dataset == "gait120"
    if 200 <= step < 300 and not gait:
        model.joints3d.eval()
        model.emg.eval()
    start = 320 if gait else int(steps * 0.1)
    beta = 1.5 * max(0.0, (step - start) / max(1, steps - start))
    return model(
        *batch,
        warmup=step < 200,
        beta=beta,
        skip_reset=gait and step < 300,
        noise=1.5 if 300 <= step < 1300 else 0.0,
    )


@torch.no_grad()
def prior_score(model, loader, device):
    model.eval()
    gait = model.dataset == "gait120"
    total, count = 0.0, 0
    for batch in loader:
        batch = [x.to(device) for x in batch]
        loss = model(*batch, beta=1.5 if gait else None)
        weight = len(batch[0]) if gait else 1
        total += float(loss) * weight
        count += weight
    return total / count


def regression_loss(model, batch, stats):
    x, target = pair(model.task, *batch[:2])
    pred = model(x)
    if model.dataset == "gait120":
        if model.task == "emg2pose":
            std = stats["angles_std"]
            return ((pred - target) * std).square().mean() / std.square().mean()
        return F.mse_loss(pred, target)
    if model.task == "pose2emg":
        if "emg_mean" in stats:
            target = (target - stats["emg_mean"]) / stats["emg_std"]
        return F.smooth_l1_loss(pred, target)
    return 1000 * F.smooth_l1_loss(pred, target)


def normalize_mia_target(args):
    # The strict recurrent and convolutional runs inherited the bare raw-EMG loss.
    raw = args.protocol.startswith("strict-") and args.backbone in ("bilstm", "fconv")
    return args.dataset == "mia" and args.task == "pose2emg" and not raw


def build(args, stats, fingerprint):
    if args.stage == 1:
        return Prior(args.dataset, args.tokens)
    prior = None
    if args.prior:
        # Gait120 loaded the frozen prior in an isolated RNG context.
        with torch.random.fork_rng(devices=[]) if args.dataset == "gait120" else nullcontext():
            prior = load_prior(args.prior, args.dataset, args.protocol, args.fold, fingerprint)
        if normalize_mia_target(args):
            std = prior.emg.standardizer
            stats["emg_mean"] = std.mean.reshape(1, 30, 8).clone()
            stats["emg_std"] = (std.var.clamp_min(1e-4) + 1e-6).sqrt().reshape(1, 30, 8)
    if args.fusion == "bare":
        prior = None  # No encoder or codebook, even when reusing EMG target statistics.
    return GPDNet(
        args.task,
        prior,
        dataset=args.dataset,
        backbone=args.backbone,
        fusion=args.fusion,
        freeze_ema=args.freeze_ema,
        paper_init=args.fusion == "dpfd",
    )


def adapt_gradients(optimizer, dataset):
    # Zero gradients still advance AdamW moments and decay; None skips the parameter.
    optimizer.zero_grad(set_to_none=dataset == "gait120")


def train(args):
    pretrain = args.stage == 1
    gait = args.dataset == "gait120"
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    # The MIA codebook used cuDNN autotuning, unlike both predictor training and Gait120.
    torch.backends.cudnn.benchmark = pretrain and not gait
    torch.backends.cudnn.deterministic = not torch.backends.cudnn.benchmark
    splits = load_splits(args.dataset, args.data, args.protocol, args.fold)
    if len(splits.train) < args.batch_size:
        raise ValueError("Training split smaller than one batch")
    persistent = args.workers > 0 and not gait and (pretrain or args.backbone == "convtrans")
    loader = DataLoader(
        splits.train,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.workers,
        persistent_workers=persistent,
    )
    dev = DataLoader(
        splits.dev,
        batch_size=args.batch_size,
        num_workers=args.workers,
        persistent_workers=persistent,
    )
    prior_digest = splits.fingerprint
    if args.prior and args.protocol.startswith("shared-"):
        prior_digest = load_splits(args.dataset, args.data, "id").fingerprint
    model = build(args, splits.stats, prior_digest).to(args.device)
    stats = {k: v.to(args.device) for k, v in splits.stats.items()}
    cfg = {k: v for k, v in vars(args).items() if k not in ("data", "output", "prior", "device")}
    cfg["tokens"] = model.tokens
    cfg["split_sha256"] = splits.fingerprint
    if not pretrain:
        cfg["ema_updates"] = bool(model.tokens and model.update_ema)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "config.json").open("x") as handle:
        json.dump(cfg, handle, indent=2)
    print(json.dumps(cfg), flush=True)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=1e-3 if pretrain else 1e-4,
        weight_decay=1e-4,
    )
    if pretrain:

        def multiplier(i):
            if i < 600:
                return (i + 1) / 600
            progress = (i - 600) / max(1, args.steps - 600)
            return 0.06 + 0.47 * (1 + math.cos(math.pi * progress))

        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
    else:
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=8e-6)

    stream = batches(loader, args.dataset, args.seed)
    best = math.inf
    for step in range(args.steps):
        if pretrain and step == 200:
            initialize_table(model, loader, args.device)
        model.train()
        batch = [x.to(args.device) for x in next(stream)]
        optimizer.zero_grad(set_to_none=True)
        loss = (
            pretrain_loss(model, batch, step, args.steps)
            if pretrain
            else regression_loss(model, batch, stats)
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step + 1}")
        loss.backward()
        if pretrain and 200 <= step < 300:
            adapt_gradients(optimizer, args.dataset)
        if not pretrain or gait:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        done = step + 1
        if done == 1 or done % 25 == 0:
            print(f"step={done} loss={loss.item():.6f}", flush=True)
        if done != args.steps and (
            done % args.eval_every or (pretrain and not gait and done <= 300)
        ):
            continue
        value = (
            prior_score(model, dev, args.device)
            if pretrain
            else score(model, dev, stats, args.device, selection=True)
        )
        if not math.isfinite(value):
            raise FloatingPointError("Non-finite validation metric")
        print(f"step={done} validation={value:.8g}", flush=True)
        payload = dict(
            model=model.state_dict(), stats=stats, config=cfg, step=done, validation=value
        )
        if value < best:
            best = value
            save(payload, args.output / "best.pt")
        if done == args.steps:
            save(payload, args.output / "last.pt")


def save(payload, dest):
    tmp = dest.with_suffix(".tmp.pt")
    torch.save(payload, tmp)
    tmp.replace(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=int, choices=(1, 2))
    parser.add_argument("--dataset", choices=("mia", "gait120"), default="mia")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", choices=PROTOCOLS, default="id")
    parser.add_argument("--fold")
    parser.add_argument("--task", choices=("emg2pose", "pose2emg"))
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--backbone", choices=("convtrans", "bilstm", "fconv"))
    parser.add_argument("--fusion", choices=("dpfd", "add", "bare"))
    parser.add_argument("--freeze-ema", action="store_true")
    parser.add_argument("--tokens", type=int, choices=(1, 2, 4, 8), help="Stage 1 only")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--eval-every", type=int)
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    pretrain = args.stage == 1
    gait = args.dataset == "gait120"
    if args.workers is None:
        args.workers = 0 if gait else 8 if pretrain else 2
    if args.workers < 0:
        parser.error("--workers must be nonnegative")
    if pretrain and (args.backbone or args.fusion or args.freeze_ema):
        parser.error("--backbone, --fusion and --freeze-ema are Stage 2 options")
    args.backbone = args.backbone or "convtrans"
    args.fusion = args.fusion or "dpfd"
    if pretrain:
        if args.prior or args.task or args.protocol.startswith("shared"):
            parser.error("Stage 1 uses id or a strict fold, without --task/--prior")
        args.tokens = args.tokens or 8
    else:
        if args.tokens or not args.task or (args.fusion != "bare" and not args.prior):
            parser.error("Stage 2 needs --task and (unless bare) --prior; omit --tokens")
        if args.fusion == "bare":
            if args.freeze_ema:
                parser.error("Bare models have no EMA table")
            if args.dataset == "mia" and args.backbone == "convtrans":
                parser.error("Use python -m gpdnet.official_mia for the bare MIA ConvTrans")
            if bool(args.prior) != normalize_mia_target(args):
                parser.error("Bare --prior is required only for MIA ID/shared Pose2EMG statistics")
    if args.steps is None:
        args.steps = (
            3200 if gait else 6000 if pretrain else 20000 if args.protocol == "id" else 10000
        )
    if args.seed is None:
        reverse = args.task == "emg2pose" and (
            gait or args.backbone == "convtrans" or args.protocol.startswith("strict-")
        )
        args.seed = 602 if pretrain else 621 if reverse else 620
    if args.batch_size is None:
        args.batch_size = 256 if pretrain and not gait else 64
    if args.eval_every is None:
        args.eval_every = 200 if pretrain or gait else 400
    if min(args.steps, args.batch_size, args.eval_every) < 1:
        parser.error("Steps, batch size and evaluation interval must be positive")
    if pretrain and args.steps <= 300:
        parser.error("Use >300 Stage 1 updates to complete warmup and train with VQ")
    train(args)


if __name__ == "__main__":
    main()
