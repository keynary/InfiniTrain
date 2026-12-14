"""Local tests for the offline readers and sampler checks. No GPU required."""

import tempfile
import unittest
from pathlib import Path

import torch

from check_ddp import check_indices
from reference import read_dump, stats
from summarize import parse


class ValidationTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_sampler_checks_overlap_and_duplicates(self):
        a, b = self.root / "rank0-1.txt", self.root / "rank1-1.txt"
        a.write_text("2\n4\n")
        b.write_text("1\n3\n")
        check_indices(self.root, 2, 4)
        for content in ("4\n3\n", "1\n1\n", "1\n", "1\n50000\n"):
            with self.subTest(content=content), self.assertRaises(ValueError):
                b.write_text(content)
                check_indices(self.root, 2, 4)

    def test_truncated_or_ambiguous_archives(self):
        path = self.root / "input.bin"
        header = b"CIFAR1 dump\n0 0\n"
        tensor = b"x f4 4 1\n" + bytes.fromhex("0000803f")
        valid = header + b"1\n" + tensor
        path.write_bytes(valid)
        self.assertEqual(read_dump(path)["x"].item(), 1.0)
        for payload in (
            valid[:-1],
            valid + b"!",
            header + b"2\n" + tensor + tensor,
            valid.replace(b"f4 4", b"f4 8"),
        ):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                path.write_bytes(payload)
                read_dump(path)

    def test_gradient_norm_uses_reference(self):
        a, b = torch.tensor([6.0, 8.0]), torch.tensor([3.0, 4.0])
        self.assertAlmostEqual(stats(a, b)["rel_l2"], 1.0)
        self.assertAlmostEqual(stats(b, a)["rel_l2"], 0.5)
        self.assertGreater(stats(a, torch.zeros_like(a))["rel_l2"], 1e12)
        with self.assertRaises(ValueError):
            stats(a, b.unsqueeze(0))

    def test_summary_rejects_smoke_runs(self):
        path = self.root / "resnet18.train"
        log = (
            "model=resnet18 world=1 synthetic=0 augment=1 batch=128 resume_step=0\n"
            "train epoch=1 step=390 measured_steps=390 seconds=20 loss=1\n"
            "eval epoch=1 samples=10000 top1=40 test_loss=1.2\n"
        )
        path.write_text(log)
        self.assertEqual(parse(path, "resnet18", 1, 128)[0]["top1"], 40)
        for case in (
            log.replace("10000", "128"),
            log.replace("390", "2"),
            log.replace("synthetic=0", "synthetic=1"),
            log.replace("1.2", "nan"),
        ):
            with self.subTest(case=case), self.assertRaises(ValueError):
                path.write_text(case)
                parse(path, "resnet18", 1, 128)


if __name__ == "__main__":
    unittest.main()
