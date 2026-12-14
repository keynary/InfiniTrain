"""End-to-end checks for the offline tensor comparison CLI."""

import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


class PrecisionReportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name) / "errors.csv"
        self.candidate = Path(tmp.name) / "candidate"
        self.reference = Path(tmp.name) / "reference"
        for root in (self.candidate, self.reference):
            (root / "rank_0").mkdir(parents=True)

    def run_compare(self, *extra):
        return subprocess.run(
            [
                sys.executable,
                Path(__file__).with_name("precision_compare.py"),
                "--dir1",
                self.candidate,
                "--dir2",
                self.reference,
                *extra,
            ],
            text=True,
            capture_output=True,
        )

    def report(self, expected_exit):
        proc = self.run_compare("--csv", self.output)
        self.assertEqual(proc.returncode, expected_exit, proc.stdout + proc.stderr)
        with self.output.open(encoding="utf-8", newline="") as f:
            return {row["file"]: row for row in csv.DictReader(f)}

    def test_reference_norm_and_interpolated_percentile(self):
        name = "rank_0/Linear,0_backward.npy"
        np.save(self.candidate / name, [[3.0, 6.0]])
        np.save(self.reference / name, [[3.0, 4.0]])
        row = self.report(1)[name]
        self.assertEqual(row["match"], "False")
        self.assertAlmostEqual(float(row["max_abs_diff"]), 2.0)
        self.assertAlmostEqual(float(row["mean_abs_diff"]), 1.0)
        self.assertAlmostEqual(float(row["p99_abs_diff"]), 1.98)
        self.assertAlmostEqual(float(row["relative_l2"]), 2 / 5)

    def test_zero_reference_preserves_absolute_tolerance(self):
        for name, value in [("same.npy", 0.0), ("small.npy", 1e-7)]:
            np.save(self.candidate / name, value)
            np.save(self.reference / name, 0.0)
        rows = self.report(0)
        self.assertEqual(float(rows["same.npy"]["relative_l2"]), 0)
        self.assertEqual(float(rows["small.npy"]["relative_l2"]), float("inf"))
        self.assertEqual(rows["small.npy"]["match"], "True")

    def test_invalid_tensors_report_errors_without_metrics(self):
        for name, a, b in [
            ("shape.npy", [1], [1, 2]),
            ("dtype.npy", [1], [1.0]),
            ("empty.npy", [], []),
            ("nan.npy", [np.nan], [1.0]),
            ("inf.npy", [np.inf], [np.inf]),
        ]:
            np.save(self.candidate / name, a)
            np.save(self.reference / name, b)
        rows = self.report(1)
        self.assertEqual(len(rows), 5)
        for row in rows.values():
            self.assertTrue(row["error"])
            self.assertEqual(row["relative_l2"], "")
            self.assertEqual(row["p99_abs_diff"], "")

    def test_disjoint_directories(self):
        np.save(self.candidate / "a.npy", [0])
        np.save(self.reference / "b.npy", [0])
        rows = self.report(1)
        self.assertEqual(rows["a.npy"]["error"], "Missing in dir2")
        self.assertEqual(rows["b.npy"]["error"], "Missing in dir1")

    def test_rank_paths_are_distinct_with_partial_coverage(self):
        for root in (self.candidate, self.reference):
            np.save(root / "rank_0/x.npy", [1.0])
        (self.reference / "rank_1").mkdir()
        np.save(self.reference / "rank_1/x.npy", [2.0])
        rows = self.report(0)
        self.assertEqual(rows["rank_0/x.npy"]["match"], "True")
        self.assertEqual(rows["rank_1/x.npy"]["match"], "")
        self.assertEqual(rows["rank_1/x.npy"]["error"], "Missing in dir1")

    def test_report_is_optional_and_protects_inputs(self):
        tensor = self.reference / "x.npy"
        np.save(tensor, [1])
        np.save(self.candidate / "x.npy", [1])
        self.assertEqual(self.run_compare().returncode, 0)
        self.assertFalse(self.output.exists())
        self.assertNotEqual(self.run_compare("--csv", tensor).returncode, 0)
        np.testing.assert_array_equal(np.load(tensor), [1])
