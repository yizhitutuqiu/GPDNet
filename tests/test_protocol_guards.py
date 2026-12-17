"""Small protocol, optimizer and numerical regressions without third-party data."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from gpdnet import GPDNet, Prior
from gpdnet.data import EXERCISES, MIA, load_splits
from gpdnet.model import Temporal
from gpdnet.official_mia import Fields, Selector, recipe, table_field
from gpdnet.overlap import audit
from gpdnet.quantizer import VQEMAConfig, VectorQuantizerEMA
from gpdnet.train import load_prior, main
from scripts.prepare_gait120 import source_digest


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_frame_matching_requires_both_modalities(self):
        pose = np.arange(30 * 25 * 3).reshape(30, 25, 3)
        emg = np.arange(30 * 8).reshape(30, 8)
        for name, p, e in (
            ("a", pose, emg),
            ("b", pose, emg + 1000),
            ("c", pose + 1000, emg),
            ("d", pose, emg),
            ("e", pose, emg.copy()),
        ):
            if name == "e":
                e[0] += 1
            folder = self.root / name
            folder.mkdir()
            np.save(folder / "joints3d.npy", p)
            np.save(folder / "emgvalues.npy", e)
        s = SimpleNamespace(train=MIA(self.root, ["a"]), dev=MIA(self.root, list("bcde")))
        report, omit = audit(self.root, s)
        self.assertEqual(omit, {"d", "e"})
        self.assertEqual(report["unique_matching_frames"], 30)
        self.assertEqual(report["fully_covered_windows"], 1)
        self.assertEqual(report["matching_report_frame_positions"], 59)

    def test_misfiled_mia_action(self):
        base = self.root / "musclesinaction/ablation"
        (base / "datasetsplits").mkdir(parents=True)
        (base / "datasetsplits/train.txt").write_text("MIADatasetOfficial/train/Subject0/Squat/1\n")
        groups = base / "generalization_ID_nocond_exercises"
        groups.mkdir()
        for i, ex in enumerate(EXERCISES):
            (groups / f"val{ex}.txt").write_text(f"MIADatasetOfficial/val/Subject1/Squat/{i}\n")
        with self.assertRaisesRegex(ValueError, "reporting group"):
            load_splits("mia", self.root, "id")

    def test_source_hash_includes_motion_and_mat(self):
        folder = self.root / "JointAngle/walk/Trial01"
        folder.mkdir(parents=True)
        (self.root / "EMG").mkdir()
        mat = self.root / "EMG/ProcessedData.mat"
        mat.write_bytes(b"abc")
        first = source_digest(self.root)
        (folder / "step01.mot").write_bytes(b"123")
        second = source_digest(self.root)
        mat.write_bytes(b"abd")
        self.assertEqual(len({first, second, source_digest(self.root)}), 3)

    def test_shared_prior_requires_matching_id_hash(self):
        cfg = dict(stage=1, dataset="mia", protocol="id", fold=None, split_sha256="old")
        with patch("gpdnet.train.torch.load", return_value=dict(config=cfg)):
            with self.assertRaisesRegex(ValueError, "prior split"):
                load_prior("unused", "mia", "shared-person", "Subject0", "new")

    def test_invalid_options_fail_before_data_access(self):
        for options in (
            ["1", "--workers", "-1"],
            ["1", "--fusion", "dpfd"],
            ["2", "--task", "emg2pose", "--fusion", "bare"],
            ["2", "--task", "pose2emg", "--backbone", "bilstm", "--fusion", "bare"],
        ):
            with (
                patch("sys.argv", ["train", *options, "--data", ".", "--output", "."]),
                patch("sys.stderr"),
            ):
                with self.assertRaises(SystemExit):
                    main()

    def test_official_scope_and_condition(self):
        self.assertEqual(table_field("shared-person", "pose2emg"), "native_replay")
        self.assertEqual(table_field("shared-exercise", "pose2emg"), "full_eval")
        self.assertEqual(recipe("strict-person", "pose2emg")["learn_rate"], 5e-4)
        self.assertEqual(recipe("shared-person", "pose2emg")["learn_rate"], 5e-5)
        name = "MIADatasetOfficial/val/Subject2/Squat/1"
        folder = self.root / name
        folder.mkdir(parents=True)
        for key, dims in (
            ("emgvalues", (30, 8)),
            ("joints3d", (30, 25, 3)),
            ("joints2d", (30, 25, 2)),
        ):
            np.save(folder / f"{key}.npy", np.ones(dims))
        path = self.root / "dev.txt"
        path.write_text(name + "\n")
        for flag, code, coord in (("True", 0.8, 1), ("False", 0.1, 0)):
            item = Fields(path, None, "val", 1, 30, "False", flag, root=self.root)[0]
            self.assertEqual(item["condval"].item(), code)
            self.assertTrue((item["3dskeleton"] == coord).all())

    def test_strict_selector_weights_partial_batch_and_rejects_short_pass(self):
        (self.root / "dev.txt").write_text("a\nb\nc\n")
        args = SimpleNamespace(
            output=self.root,
            task="pose2emg",
            protocol="strict-person",
            fold="Subject0",
            strict=True,
            smoke=False,
        )
        selector = Selector(args, 2)
        selector.model = torch.nn.Linear(1, 1)
        for n, level in ((2, 1), (1, 2)):
            y = torch.ones(n, 8, 30) * level
            selector.observe({"emg_values": torch.zeros_like(y)}, {"emg_output": y})
        selector.epoch_finished(0)
        self.assertEqual(selector.best, 2.0)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            selector.epoch_finished(1)

    def test_gait_bare_draws_first_step(self):
        for task, seed, inputs, outputs in (("emg2pose", 621, 12, 6), ("pose2emg", 620, 6, 12)):
            torch.manual_seed(seed)
            ref = Temporal("convtrans", inputs, outputs, 8, "dpfd", paper_init=True).net
            torch.empty(1, 1, 8, 256).normal_(std=0.02)
            torch.empty(1, 30, 1, 256).normal_(std=0.02)
            state = torch.get_rng_state()
            torch.manual_seed(seed)
            model = GPDNet(task, None, dataset="gait120", fusion="bare")
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            x = torch.randn(3, 30, inputs)
            state = torch.get_rng_state()
            expected = ref.out0(ref.encode(ref.stem(x)))
            torch.set_rng_state(state)
            actual = model(x)
            self.assertTrue(torch.equal(actual, expected))
            expected.square().mean().backward()
            actual.square().mean().backward()
            for name, param in model.temporal.net.named_parameters():
                target = dict(ref.named_parameters())[name]
                self.assertTrue(torch.equal(param, target))
                self.assertTrue(torch.equal(param.grad, target.grad))

    def test_vq_call_boundary(self):
        for skip in (True, False):
            vq = VectorQuantizerEMA(VQEMAConfig(4, 3))
            vq.step.fill_(198)
            x = torch.zeros(8, 3)
            vq(x)
            self.assertEqual((int(vq.step), int(vq.num_resets)), (199, 0))
            vq(x, skip_dead_code_reset=skip)
            self.assertEqual((int(vq.step), int(vq.num_resets)), (200, 0 if skip else 3))

    def test_gain_and_frozen_buffers(self):
        model = GPDNet("emg2pose", Prior(), freeze_ema=True)
        buffers = {k: v.clone() for k, v in model.vq.named_buffers()}
        model(torch.randn(3, 30, 8)).square().mean().backward()
        self.assertNotEqual(model.temporal.lowpass_gain.grad.item(), 0)
        self.assertEqual(model.temporal.lowpass_src_norm.weight.grad.abs().max().item(), 0)
        for key, value in model.vq.named_buffers():
            self.assertTrue(torch.equal(buffers[key], value))

    def test_adaptation_preserves_optimizer_semantics(self):
        from gpdnet.train import adapt_gradients

        for dataset in ("mia", "gait120"):
            prior = Prior(dataset)
            param = prior.emg.encoder.conv.weight
            optimizer = torch.optim.AdamW([param])
            param.grad = torch.ones_like(param)
            optimizer.step()
            before = param.detach().clone()
            param.grad = torch.ones_like(param)
            adapt_gradients(optimizer, dataset)
            optimizer.step()
            self.assertEqual(torch.equal(param, before), dataset == "gait120")
            self.assertEqual(int(optimizer.state[param]["step"]), 1 if dataset == "gait120" else 2)


if __name__ == "__main__":
    unittest.main()
