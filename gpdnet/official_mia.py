"""Run the external MIA ConvTrans control in a fresh process, one fold at a time."""

import argparse
from functools import partial
import hashlib
import importlib
import json
import math
from pathlib import Path
from statistics import mean
import sys
import types

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import PROTOCOLS, root_relative
from .reproduce import check_data, records

REVISION = "acd31dd3302b3c64a2cb19b1dc81143dea606fba"
RELEASED_SHA256 = "ccc5617769ebd1c9ea8017472cfaa2c4799b1efcc8e1130fd4401e053bf668c5"
NATIVE = "inference_scripts/inference_id_transf_cond_exercises_posetoemg.py"
HASHES = {
    "train.py": "1740f84953859f33e46b493297b9fafa1fd196340d96e2029093f56b0ba1c81f",
    "pipeline.py": "1ba8a285601a67bc86cf113b7c76b8dc1475c84ae54176b04c2d861d3ba1ebf9",
    "dataloader/data.py": "4465a583d333a789c3ab6e485075c5fad075bbc9d036f8fa163ee82794641e7a",
    "models/modelposetoemg.py": "1f66bc176a5a1e520d5ea7c66bc54ecd368754066fb15aaf913a4f48870663d7",
    "models/modelemgtopose.py": "2ddeb38fba0e92fe89410514fdde525645fa1eafc224669d2158c8f4d406b53e",
    "configs/train.yaml": "d8f5da86ef1855e3bb8f478a231d19a50cf4d1d895ba57c6b001ba6eefc47f2e",
    NATIVE: "31d88b5956c001e7792144e3f3ff26a79ab471a4bd818aefd3b33cd3d7a67ba2",
    "configs/inference.yaml": "b1d5281fd356d293ca93ba810b31bccbf9b4be61ba8f78296c823f648d30498f",
    "losses/loss.py": "8a817c141a29ffd5a18a4aef0c36277703939d5d0d71e248e9080889fc8332f6",
}


def recipe(protocol, task):
    strict = protocol.startswith("strict-")
    legacy = not strict and task == "pose2emg"
    return dict(
        seed=100,
        bs=64,
        num_epochs=101,
        cond=str(not strict),
        predemg=str(task == "pose2emg"),
        threed="True",
        std="False",
        learn_rate=5e-5 if legacy else 5e-4,
        num_workers=0 if legacy else 2,
        gradient_clip=0.0,
        lr_decay=1.0,
        percent=1.0,
        device="cuda",
        resume=None,
        name="gpdnet_control",
    )


def table_field(protocol, task):
    return "native_replay" if (protocol, task) == ("shared-person", "pose2emg") else "full_eval"


def prepare(args):
    for name, expected in HASHES.items():
        if hashlib.sha256((args.source / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Wrong upstream file {name}; use {REVISION}")
    key = ("mia", args.protocol, args.fold or "")
    if key not in records("splits", 3):
        raise ValueError(f"Unknown MIA fold: {args.protocol}/{args.fold}")
    splits = check_data(records("splits", 3)[key], args.data)
    train, dev = splits.train.paths, splits.dev.paths
    if args.protocol == "id" and not args.released:
        # The local ID retrain used the upstream order, not the sorted prior list.
        path = args.data / "musclesinaction/ablation/generalization_ID_nocond_exercises/train.txt"
        ordered = [Path(s.strip()) for s in path.read_text().splitlines() if s.strip()]
        if sorted(ordered) != train:
            raise ValueError("ID trainer list does not match the ID training pool")
        train, dev = ordered, splits.test["Running"].paths
    params = recipe(args.protocol, args.task)
    if args.smoke:
        train, dev = train[:128], dev[:67]
        params.update(num_epochs=1, num_workers=0)
    lists = {"train": train, "dev": dev, **{f"test_{k}": v.paths for k, v in splits.test.items()}}
    if args.released:
        # Upstream's original training lists are unavailable. Never fabricate them.
        del lists["train"], lists["dev"]
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = dict(
        protocol=args.protocol,
        fold=args.fold,
        task=args.task,
        upstream=REVISION,
        split_sha256=splits.fingerprint,
        smoke=args.smoke,
        replay_only=args.released,
        settings=params,
        lists={},
        table_field=table_field(args.protocol, args.task),
        reference=records("reference")[(*key, "convtrans", args.task)]["bare"],
    )
    for name, paths in lists.items():
        content = "".join(f"{p}\n" for p in paths).encode()
        (args.output / f"{name}.txt").write_bytes(content)
        manifest["lists"][name] = dict(count=len(paths), sha256=hashlib.sha256(content).hexdigest())
    if not args.released:
        manifest["training_steps"] = len(train) // 64 * params["num_epochs"]
    else:
        manifest["settings"] = None
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return params, splits


class Fields:
    """Use the original 3D inputs, omitting mesh and rendering data."""

    def __init__(
        self, dataset_root, logger, phase, percent, step, std, cond, transform=None, *, root
    ):
        if float(percent) != 1 or str(std) != "False" or int(step) != 30:
            raise ValueError("Expected complete raw 30-frame windows")
        self.paths = (Path(dataset_root)).read_text().splitlines()
        self.root = root
        self.conditioned = str(cond) == "True"

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        name = self.paths[index]
        folder = self.root / name
        person = int(Path(name).parts[2].removeprefix("Subject"))
        pose = np.load(folder / "joints3d.npy")[:, :25]
        if not self.conditioned:
            pose = root_relative(pose)
        cond = (10 - person) / 10 if self.conditioned else 0.1
        other = (
            (0.1, 0.3, 0.6, 0.6, 0.1, 0.6, 0.6, 0.6, 0.6, 0.9)[person] if self.conditioned else 0.9
        )
        return {
            "filepath": name,
            "condval": np.array([cond]),
            "condvalbad": np.array([other]),
            "3dskeleton": pose,
            "2dskeleton": np.load(folder / "joints2d.npy")[:, :25],
            "emg_values": np.load(folder / "emgvalues.npy").T,
        }


class Selector:
    """Select only after a complete source validation pass, or at a fixed epoch."""

    def __init__(self, args, epochs):
        self.args, self.epochs = args, epochs
        self.best = math.inf
        self.count = self.sse = 0
        self.expected = (
            len((args.output / "dev.txt").read_text().splitlines())
            * 30
            * (8 if args.task == "pose2emg" else 75)
        )

    def observe(self, batch, outputs):
        if self.args.task == "pose2emg":
            y, target = outputs["emg_output"], batch["emg_values"]
        else:
            y, target = outputs["pose_output"], batch["3dskeleton"].flatten(2)
        diff = y.detach().double() - target.to(y).double()
        self.sse += diff.square().sum().item()
        self.count += diff.numel()

    def epoch_finished(self, epoch):
        value = None
        select = epoch + 1 == self.epochs
        if self.args.strict:
            if self.count != self.expected or not math.isfinite(self.sse):
                raise ValueError("Incomplete or nonfinite source validation")
            value = self.sse / self.count
            select = value < self.best
            self.best = min(value, self.best)
        if select:
            payload = dict(
                epoch=epoch,
                my_model=self.model.state_dict(),
                source_mse=value,
                scope=(self.args.protocol, self.args.fold, self.args.task),
                smoke=self.args.smoke,
            )
            torch.save(payload, self.args.output / "selected.pth")
        print(f"epoch={epoch} source_mse={value} saved={select}", flush=True)
        self.count = self.sse = 0

    def info(self, *a, **kw):
        pass

    save_args = init_wandb = report_scalar = handle_train_step = handle_val_step = info
    warning = print


class TorchAdapter:
    """Intercept native last-batch saves and serve only an already loaded checkpoint."""

    def __init__(self, payload=None):
        self.payload = payload

    def __getattr__(self, key):
        return getattr(torch, key)

    def save(self, *a, **kw):
        pass

    def load(self, *a, **kw):
        return self.payload


def configure(args, params):
    import yaml

    sys.path[:0] = [str(args.source), str(args.source.parent)]
    # Upstream imports its renderer and argument parser even when main receives both.
    for name in ("vis.logvis", "musclesinaction.vis.logvis", "musclesinaction.configs.args"):
        importlib.import_module(name.rsplit(".", 1)[0])
        sys.modules[name] = types.ModuleType(name)
    module = importlib.import_module("musclesinaction.train")
    if Path(module.__file__).resolve() != args.source / "train.py":
        raise RuntimeError("Unexpected MIA import; launch in a fresh interpreter")
    module.data.MyMuscleDataset = partial(Fields, root=args.data)
    config = yaml.safe_load((args.source / "configs/train.yaml").read_text())
    config.update(
        params,
        checkpoint_path=str(args.output),
        log_path=str(args.output),
        data_path_train=str(args.output / "train.txt"),
        data_path_val=str(args.output / "dev.txt"),
    )
    return module, argparse.Namespace(**config)


def fit(module, config, args):
    logger = Selector(args, config.num_epochs)
    if args.strict:
        original = module.data.create_train_val_data_loaders

        def loaders(*a, **kw):
            train, ordered, dev, _, opts = original(*a, **kw)
            full = DataLoader(dev.dataset, batch_size=config.bs, num_workers=config.num_workers)
            return train, ordered, full, full, opts

        module.data.create_train_val_data_loaders = loaders

    class Observed(module.pipeline.MyTrainPipeline):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            logger.model = self.my_model

        def forward(self, batch, *a, **kw):
            outputs, loss = super().forward(batch, *a, **kw)
            if args.strict and self.phase == "eval":
                logger.observe(batch, outputs)
            return outputs, loss

    module.pipeline.MyTrainPipeline = Observed
    module.torch = TorchAdapter()
    module.main(config, logger)
    return args.output / "selected.pth"


@torch.no_grad()
def historical(args, config, payload, group):
    import yaml

    native = importlib.import_module("musclesinaction." + NATIVE[:-3].replace("/", "."))
    cfg = yaml.safe_load((args.source / "configs/inference.yaml").read_text())
    cfg.update(
        data_path_train=config.data_path_train,
        data_path_val=str(args.output / f"test_{group}.txt"),
        resume="in-memory",
        checkpoint_path=str(args.output),
        log_path=str(args.output),
    )
    native.torch = TorchAdapter(payload)
    native.pdb = types.SimpleNamespace(set_trace=lambda: None)
    native.tqdm = types.SimpleNamespace(tqdm=lambda it: it)
    values = []
    native.print = lambda v: values.append(float(v))
    native.main(argparse.Namespace(**cfg), Selector(args, 0))
    (value,) = values
    return value


@torch.no_grad()
def evaluate(module, config, args, payload, splits):
    motion = args.task == "emg2pose"
    impl = module.transmodelemgtopose if motion else module.transmodelposetoemg
    fields = (
        "threed",
        "num_tokens",
        "dim_model",
        "num_classes",
        "num_heads",
        "classif",
        "num_encoder_layers",
        "num_decoder_layers",
        "dropout_p",
        "device",
        "embedding",
        "step",
    )
    net = impl.TransformerEnc(**{k: getattr(config, k) for k in fields})
    net.load_state_dict(payload["my_model"])
    net.cuda().eval()
    scores = {}
    for name in splits.test:
        ds = Fields(
            args.output / f"test_{name}.txt",
            None,
            "test",
            1,
            30,
            "False",
            config.cond,
            root=args.data,
        )
        total = count = 0
        for batch in DataLoader(ds, batch_size=32):
            pose, emg, cond = [
                batch[k].cuda().float() for k in ("3dskeleton", "emg_values", "condval")
            ]
            if motion:
                pred = net(emg, cond).reshape_as(pose)
                if not args.strict:
                    pred, pose = root_relative(pred), root_relative(pose)
                errors = torch.linalg.vector_norm((pred - pose).double(), dim=-1)
            else:
                errors = (net(pose.flatten(2), cond) - emg).double().square()
            total += errors.sum().item()
            count += errors.numel()
        scores[name] = 1000 * total / count if motion else math.sqrt(total / count)
    result = dict(epoch=payload["epoch"], groups=scores, full_eval=mean(scores.values()))
    result["table_field"] = table_field(args.protocol, args.task)
    if result["table_field"] == "native_replay":
        native = {name: historical(args, config, payload, name) for name in splits.test}
        result.update(native_groups=native, native_replay=mean(native.values()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("data", "upstream", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--protocol", choices=PROTOCOLS, required=True)
    parser.add_argument("--fold")
    parser.add_argument("--task", choices=("pose2emg", "emg2pose"), required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--checkpoint", type=Path)
    mode.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--trusted-legacy",
        action="store_true",
        help="Allow pickle for a trusted external checkpoint only",
    )
    args = parser.parse_args()
    args.source = args.upstream.resolve() / "musclesinaction"
    args.strict = args.protocol.startswith("strict-")
    args.released = args.protocol == "id" and args.task == "pose2emg"
    if (args.protocol == "id") != (args.fold is None):
        parser.error("Supply --fold for OOD only")
    if args.released and not (args.prepare_only or args.checkpoint):
        parser.error("ID Pose2EMG requires the upstream model_100.pth; not a local retrain")
    if args.trusted_legacy and not args.checkpoint:
        parser.error("--trusted-legacy requires an explicit --checkpoint")
    params, splits = prepare(args)
    if args.prepare_only:
        return
    if torch.cuda.device_count() != 1:
        parser.error("Expose exactly one CUDA device for the upstream implementation")
    module, config = configure(args, params)
    path = args.checkpoint or fit(module, config, args)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if args.released and digest != RELEASED_SHA256:
        raise ValueError("Expected the released Cond ID Pose2EMG model_100.pth")
    payload = torch.load(path, map_location="cpu", weights_only=not args.trusted_legacy)
    if (
        payload.get("scope", (args.protocol, args.fold, args.task))
        != (args.protocol, args.fold, args.task)
        or payload.get("smoke", False) != args.smoke
    ):
        raise ValueError("Wrong control checkpoint scope or smoke status")
    if "train_args" in payload:
        cfg = payload["train_args"]
        for field in ("cond", "predemg", "threed", "std"):
            if str(getattr(cfg, field)) != str(getattr(config, field)):
                raise ValueError(f"Checkpoint does not match requested {field}")
    if not args.smoke and not args.strict and payload["epoch"] != 100:
        raise ValueError("ID/shared requires epoch 100")
    if args.smoke:
        print("Smoke only; no outer-test scoring")
        return
    result = evaluate(module, config, args, payload, splits)
    result.update(
        protocol=args.protocol,
        fold=args.fold,
        task=args.task,
        split_sha256=splits.fingerprint,
        checkpoint_sha256=digest,
    )
    report = json.dumps(result, indent=2, allow_nan=False)
    (args.output / "metrics.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
