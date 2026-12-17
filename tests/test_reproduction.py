"""Regression checks on archived denominators, metric conventions and release tables."""

import csv
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from statistics import mean
import tempfile
import unittest

import torch
from torch.utils.data import TensorDataset

from gpdnet import GPDNet
from gpdnet.data import PROTOCOLS, Splits, split_digest
from gpdnet.evaluate import evaluate, metric_for
from gpdnet.reproduce import (
    commands,
    compare_results,
    records,
    run_dir,
    validate_tables,
    verify_value,
)


class ReproductionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.ref = records("reference")
        cls.splits = records("splits", 3)
        cls.replay = records("replay")

    def test_archived_matrix(self):
        validate_tables(self.ref, self.splits, self.replay)
        self.assertEqual(len(self.ref), 408)
        self.assertEqual(len(self.splits), 68)
        self.assertEqual(len(self.replay), 230)
        self.assertEqual(sum(bool(r["filename"]) for r in self.replay.values()), 24)
        path = Path(__file__).resolve().parents[1] / "docs/ood_reference.csv"
        with path.open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 48)
        for row in rows:
            ds, protocol = row["dataset"], row["protocol"]
            task = row["direction"].replace("angle", "pose")
            group = [
                v
                for k, v in self.ref.items()
                if k[:2] == (ds, protocol) and k[3:] == (row["backbone"].lower(), task)
            ]
            for column in ("bare", "gpdnet"):
                self.assertAlmostEqual(
                    mean(float(v[column]) for v in group), float(row[column]), places=7
                )

    def test_main_results_match_fold_means(self):
        path = Path(__file__).resolve().parents[1] / "docs/results.md"
        table = path.read_text(encoding="utf-8")
        strict_wins = 0
        for dataset in ("mia", "gait120"):
            for task in ("emg2pose", "pose2emg"):
                digits = 4 if (dataset, task) == ("gait120", "pose2emg") else 2
                for name in ("ConvTrans", "BiLSTM", "FConv"):
                    cells = [name]
                    for protocol in PROTOCOLS:
                        folds = [
                            row
                            for key, row in self.ref.items()
                            if key[:2] == (dataset, protocol) and key[3:] == (name.lower(), task)
                        ]
                        bare, ours = (
                            mean(float(row[field]) for row in folds) for field in ("bare", "gpdnet")
                        )
                        if protocol.startswith("strict-") and ours < bare:
                            strict_wins += 1
                        a, b = f"{bare:.{digits}f}", f"{ours:.{digits}f}"
                        cells.append(f"{a} → **{b}**" if ours < bare else f"**{a}** → {b}")
                    self.assertIn("| " + " | ".join(cells) + " |", table)
        self.assertEqual(strict_wins, 21)

    def test_incomplete_ledgers_and_bad_scores(self):
        partial = self.ref.copy()
        _, ref = partial.popitem()
        with self.assertRaises(ValueError):
            validate_tables(partial, self.splits, self.replay)
        for value in (float("nan"), float(ref["gpdnet"]) + 1):
            with self.assertRaises(ValueError):
                verify_value(value, ref)

    def test_training_commands_reuse_only_shared_priors(self):
        rows = [k for k in self.ref if k[0] == "mia" and k[3] == "convtrans"]
        lines = list(commands(rows, "my data", Path("runs")))
        self.assertEqual(sum("train 1 " in line for line in lines), 26)
        self.assertEqual(sum("train 2 " in line for line in lines), 102)
        self.assertEqual(sum("gpdnet.evaluate " in line for line in lines), 102)
        self.assertTrue(all("'my data'" in line for line in lines))
        for line in lines:
            if "train 2 " in line and "--protocol strict-person --fold Subject0 " in line:
                self.assertIn("--prior runs/mia/strict-person/Subject0/prior/best.pt", line)

    def test_retrained_results_require_complete_matched_folds(self):
        selected = {
            k: r
            for k, r in self.ref.items()
            if k[:2] == ("mia", "strict-person") and k[3:] == ("convtrans", "emg2pose")
        }
        with tempfile.TemporaryDirectory() as root, redirect_stdout(io.StringIO()) as out:
            for k, ref in selected.items():
                path = run_dir(Path(root), k) / "metrics.json"
                path.parent.mkdir(parents=True)
                spec = self.splits[k[:3]]
                value = float(ref["gpdnet"]) + 1
                report = dict(
                    config=dict(ref, fusion="dpfd", tokens=8),
                    metric=ref["metric"],
                    split_sha256=spec["sha256"],
                    windows={k[2]: int(spec["test"])},
                    groups={k[2]: value},
                    value=value,
                )
                with self.assertRaises(FileNotFoundError):
                    compare_results(selected, self.splits, Path(root))
                path.write_text(json.dumps(report))
            self.assertFalse(out.getvalue())
            compare_results(selected, self.splits, Path(root))
            self.assertIn(",10,", out.getvalue())
            self.assertTrue(out.getvalue().strip().endswith(",+1.00000000"))
            report["metric"] = "root8_mpjpe_mm"
            path.write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                compare_results(selected, self.splits, Path(root))

    def test_table_one_pose_conventions(self):
        for backbone in ("convtrans", "bilstm", "fconv"):
            for protocol in (
                "id",
                "shared-person",
                "shared-exercise",
                "strict-person",
                "strict-exercise",
            ):
                recentered = backbone == "convtrans" and protocol in (
                    "id",
                    "shared-person",
                    "shared-exercise",
                )
                self.assertEqual(
                    metric_for("mia", "emg2pose", protocol, backbone),
                    "root8_mpjpe_mm" if recentered else "stored_mpjpe_mm",
                )

    def test_strict_and_common_pose_are_distinct(self):
        model = GPDNet("emg2pose", None, fusion="bare").eval()
        x = torch.zeros(2, 30, 8)
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
            model.temporal.net.out0.bias[0::3] = 0.01
        ds = TensorDataset(torch.zeros(2, 30, 25, 3), x, torch.zeros(2))
        splits = Splits(ds, ds, {"test": ds}, {}, "abc")
        for protocol, expected in (("strict-person", 10.0), ("shared-person", 0.0), ("id", 0.0)):
            report = evaluate(model, {}, {"protocol": protocol}, splits, "cpu")
            self.assertAlmostEqual(report["value"], expected, places=5)
            self.assertEqual(report["all_metrics"]["root8_mpjpe_mm"], 0.0)
            self.assertAlmostEqual(report["all_metrics"]["stored_mpjpe_mm"], 10.0, places=5)
        with self.assertRaises(ValueError):
            evaluate(model, {}, {"protocol": "id", "split_sha256": "other"}, splits, "cpu")
        self.assertNotEqual(split_digest(["a", "b"], [], []), split_digest(["b", "a"], [], []))
        self.assertNotEqual(split_digest(["a", "b"], [], []), split_digest(["a"], ["b"], []))


if __name__ == "__main__":
    unittest.main()
