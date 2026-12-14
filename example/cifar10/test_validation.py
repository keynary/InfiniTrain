"""Local tests for the offline readers and sampler checks. No GPU required."""

import csv
import tempfile
import unittest
from pathlib import Path

import torch

from check_ddp import check_indices, check_updates
from reference import read_dump, stats
from summarize import parse
from verify_ddp import rates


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

    def test_update_checks_skip_only_rank_local_buffers(self):
        state = {
            "w": torch.ones(2),
            "velocity.w": torch.zeros(2),
            "bn.running_mean": torch.ones(1),
        }
        local = state | {"bn.running_mean": torch.zeros(1)}
        check_updates([state, local], {"grad.w"})
        for key in ("w", "velocity.w"):
            for value in (2.0, float("nan")):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    bad = local | {key: torch.full((2,), value)}
                    check_updates([state, bad], {"grad.w"})

    def test_scaling_requires_matched_global_batch_and_complete_repeats(self):
        path = self.root / "speed.csv"
        records = [
            dict(
                model=model,
                device="cuda",
                ranks=2,
                batch=128,
                repeat=i,
                cuda_graph=False,
                warmup=10,
                steps=40,
                lr=0.001,
                cxx_img_s=rate,
                cxx_mean_loss=1.5,
            )
            for model in ("resnet18", "mobilenetv2")
            for i, rate in enumerate((100, 99, 500))
        ]

        def write(rows):
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=records[0])
                writer.writeheader()
                writer.writerows(rows)

        write(records)
        self.assertEqual(rates(path, 2, 128), {"resnet18": 100, "mobilenetv2": 100})
        write([r | {"cuda_graph": True} for r in records])
        self.assertEqual(
            rates(path, 2, 128, True), {"resnet18": 100, "mobilenetv2": 100}
        )
        with self.assertRaises(ValueError):
            rates(path, 2, 128)
        for change in (
            dict(batch=64),
            dict(ranks=1),
            dict(repeat=1),
            dict(cuda_graph=True),
            dict(cxx_img_s="nan"),
            dict(cxx_mean_loss="inf"),
        ):
            write([records[0] | change, *records[1:]])
            with self.subTest(change), self.assertRaises(ValueError):
                rates(path, 2, 128)
        write(records[:-1])
        with self.assertRaises(ValueError):
            rates(path, 2, 128)

    def test_gradient_norm_uses_reference(self):
        a, b = torch.tensor([6.0, 8.0]), torch.tensor([3.0, 4.0])
        self.assertAlmostEqual(stats(a, b)["rel_l2"], 1.0)
        self.assertAlmostEqual(stats(b, a)["rel_l2"], 0.5)
        self.assertGreater(stats(a, torch.zeros_like(a))["rel_l2"], 1e12)
        with self.assertRaises(ValueError):
            stats(a, b.unsqueeze(0))

    def test_summary_checks_both_ranks_and_uses_global_batch(self):
        path = self.root / "resnet18.train"
        header = "model=resnet18 rank={} world=2 synthetic=0 augment=1 batch=64 resume_step=0\n"
        log = (
            header.format(1)
            + header.format(0)
            + "train epoch=1 step=390 measured_steps=390 seconds=20 loss=1\n"
            + "eval epoch=1 samples=10000 top1=40 test_loss=1.2\n"
        )
        path.write_text(log)
        self.assertEqual(parse(path, "resnet18", 1, 128, 2)[0]["top1"], 40)
        for case in (
            log.replace(header.format(1), ""),
            log.replace("rank=1", "rank=0"),
            log.replace("batch=64", "batch=128", 1),
            log.replace("390", "781"),
        ):
            with self.subTest(case=case), self.assertRaises(ValueError):
                path.write_text(case)
                parse(path, "resnet18", 1, 128, 2)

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
