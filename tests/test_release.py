"""CPU checks. No external data, model downloads or GPU required."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from gpdnet import GPDNet, Prior
from gpdnet.data import partition_trials, root_relative
from gpdnet.evaluate import load_predictor, predict, score
from gpdnet.train import build, load_prior, pretrain_loss, regression_loss


class ReleaseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(602)

    def test_stage1(self):
        batch = (torch.randn(2, 30, 25, 3), torch.randn(2, 30, 8), torch.tensor([2, 4]))
        prior = Prior()
        for step, updates in ((0, 0), (201, 2), (400, 4)):
            prior.train()
            prior.zero_grad(set_to_none=True)
            loss = pretrain_loss(prior, batch, step, 6000)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertEqual(prior.vq.step.item(), updates)
            self.assertIsNotNone(prior.emg.encoder.conv.weight.grad)
        prior.eval()
        prior(*batch)
        self.assertEqual(prior.vq.step.item(), 4)

    def test_all_backbones(self):
        for dataset in ("mia", "gait120"):
            motion = torch.randn(2, 30, 25, 3) if dataset == "mia" else torch.randn(2, 30, 6)
            emg = torch.randn(2, 30, 8 if dataset == "mia" else 12)
            for task in ("pose2emg", "emg2pose"):
                x, y = (motion, emg) if task == "pose2emg" else (emg, motion)
                for backbone in ("convtrans", "bilstm", "fconv"):
                    with self.subTest(dataset=dataset, task=task, backbone=backbone):
                        net = GPDNet(task, Prior(dataset), dataset=dataset, backbone=backbone)
                        loss = regression_loss(net, (motion, emg), {"angles_std": torch.ones(6)})
                        loss.backward()
                        self.assertTrue(torch.isfinite(net.temporal.lowpass_gain.grad))
                        self.assertTrue(all(p.grad is None for p in net.encoder.parameters()))
                        updates = int(dataset == "mia" and backbone == "convtrans")
                        self.assertEqual(net.vq.step.item(), updates)
                        net.eval()
                        with torch.no_grad():
                            pred = net(x)
                        self.assertEqual(pred.shape, y.shape)
                        self.assertTrue(torch.isfinite(pred).all())
                        self.assertEqual(net.vq.step.item(), updates)
                        if updates:
                            expected = 10934325 if task == "emg2pose" else 10421052
                            self.assertEqual(sum(p.numel() for p in net.parameters()), expected)
                        del net, loss

    def test_controls_and_tokens(self):
        x = torch.randn(2, 30, 8)
        for k in (1, 2, 4, 8):
            model = GPDNet("emg2pose", Prior(tokens=k), freeze_ema=True)
            with torch.no_grad():
                self.assertEqual(model(x).shape, (2, 30, 25, 3))
            self.assertEqual(model.vq.step.item(), 0)
        for fusion in ("bare", "add"):
            model = GPDNet("emg2pose", None if fusion == "bare" else Prior(), fusion=fusion)
            self.assertEqual(model(x).shape, (2, 30, 25, 3))

    def test_strict_scope_and_reload(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights.pt"
            cfg = dict(stage=1, dataset="mia", protocol="strict-person", fold="Subject0", tokens=8)
            torch.save(dict(config=cfg, model=Prior().state_dict()), path)
            for protocol, fold in (("strict-person", "Subject1"), ("shared-person", "Subject0")):
                with self.assertRaises(ValueError):
                    load_prior(path, "mia", protocol, fold)
            prior = load_prior(path, "mia", "strict-person", "Subject0")
            net = GPDNet("emg2pose", prior).eval()
            cfg.update(
                stage=2, task="emg2pose", fusion="dpfd", backbone="convtrans", freeze_ema=False
            )
            torch.save(dict(config=cfg, model=net.state_dict(), stats={}), path)
            loaded, stats, _ = load_predictor(path, "cpu")
            batch = torch.randn(2, 30, 8)
            y = predict(loaded, stats, batch)
            torch.testing.assert_close(y, predict(net, stats, batch))
            self.assertEqual(y[:, :, 8].abs().max().item(), 0.0)

    def test_mia_emg_training_units(self):
        args = SimpleNamespace(
            stage=2,
            dataset="mia",
            task="pose2emg",
            prior="prior.pt",
            fold=None,
            fusion="dpfd",
            freeze_ema=False,
        )
        with patch("gpdnet.train.load_prior", return_value=Prior()):
            for args.backbone, args.protocol, standardized in (
                ("bilstm", "strict-person", False),
                ("fconv", "strict-exercise", False),
                ("convtrans", "strict-person", True),
                ("bilstm", "shared-person", True),
                ("fconv", "id", True),
            ):
                with self.subTest(backbone=args.backbone, protocol=args.protocol):
                    stats = {}
                    build(args, stats, "digest")
                    self.assertEqual(set(stats), {"emg_mean", "emg_std"} if standardized else set())

    def test_common_coordinates(self):
        net = GPDNet("emg2pose", None, fusion="bare").eval()
        x = torch.randn(2, 30, 8)
        with torch.no_grad():
            target = root_relative(net(x)) + 1.0
        self.assertLess(score(net, [(target, x, None)], {}, "cpu"), 0.001)
        target[:, :, 1, 0] += 0.025
        self.assertAlmostEqual(score(net, [(target, x, None)], {}, "cpu"), 1.0, places=3)

    def test_predict_rejects_malformed_clips_before_normalization(self):
        # A single input channel could otherwise broadcast across all channels.
        net = GPDNet("emg2pose", None, dataset="gait120", fusion="bare")
        for shape in ((2, 30, 1), (30, 12), (0, 30, 12), (2, 29, 12)):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "gait120/emg2pose"):
                predict(net, {}, torch.zeros(shape))
        with self.assertRaisesRegex(ValueError, "NaN"):
            predict(net, {}, torch.full((2, 30, 12), float("nan")))

    def test_trial_boundaries(self):
        keys = [f"S001/LevelWalking/Trial{i:02d}/Step01/{j}" for i in range(1, 5) for j in (0, 15)]
        split, exceptions = partition_trials(keys)
        self.assertFalse(exceptions)
        np.testing.assert_array_equal(split, ["train"] * 4 + ["dev"] * 2 + ["test"] * 2)


if __name__ == "__main__":
    unittest.main()
