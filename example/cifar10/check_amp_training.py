"""Validate full CIFAR-10 runs, including per-rank indices, scale and reload."""

import argparse
import csv
import hashlib
import math
from pathlib import Path

from check_ddp import check_indices
from summarize import parse


def audit(root, model, dtype, ranks, epochs, local_batch):
    batch = local_batch * ranks
    log = root / "train.log"
    steps = 50000 // batch
    records = parse(log, model, epochs, batch, ranks)
    lines = log.read_text().splitlines()
    headers = [line for line in lines if line.startswith("model=")]
    if not all(f"dtype={dtype}" in line.split() for line in headers):
        raise ValueError(f"wrong precision in {log}")
    expected = [line for line in lines if line.startswith("eval epoch=")]
    restored = [
        line
        for line in (root / "eval.log").read_text().splitlines()
        if line.startswith("eval epoch=")
    ]
    if expected[-1:] != restored:
        raise ValueError(f"reloaded metrics differ in {root}")
    by_epoch = {}
    for line in lines:
        if not line.startswith("scaler rank="):
            continue
        values = dict(word.split("=", 1) for word in line.split()[1:])
        rank = int(values.pop("rank"))
        epoch = int(values.pop("epoch"))
        if rank in by_epoch.setdefault(epoch, {}) or rank not in range(ranks):
            raise ValueError(f"invalid scale log for rank {rank}")
        by_epoch[epoch][rank] = values
    if set(by_epoch) != (set(range(1, epochs + 1)) if dtype == "float16" else set()):
        raise ValueError("wrong number of scaler reports")
    skipped = 0
    for epoch, row in enumerate(records, 1):
        check_indices(root / "samples", ranks, steps * batch, epoch)
        if not math.isclose(
            row["seconds"] * row["images_per_second"], steps * batch, rel_tol=1e-6
        ):
            raise ValueError("mismatched timing and throughput")
        if by_epoch:
            statuses = by_epoch[epoch]
            if len(statuses) != ranks or not all(
                statuses[0] == s for s in statuses.values()
            ):
                raise ValueError(f"scaler divergence in {root}, epoch {epoch}")
            scale = float(statuses[0]["scale"])
            count = int(statuses[0]["timed_skipped"])
            skipped += count
            if (
                not 0 <= count < steps
                or skipped != int(statuses[0]["skipped"])
                or not 0 < scale < math.inf
            ):
                raise ValueError("invalid loss scale or skipped-update count")
            row["scale"] = scale
            row["skipped"] = count
        else:
            row["scale"] = None
            row["skipped"] = 0
    expected_files = {f"ckpt/rank{i}.bin" for i in range(ranks)}
    checks = {}
    for line in (root / "ckpt.sha256").read_text().splitlines():
        digest, name = line.split()
        if name in checks or name not in expected_files:
            raise ValueError("invalid checkpoint list")
        with (root / name).open("rb") as stream:
            checks[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        if checks[name] != digest:
            raise ValueError(f"corrupt {name}")
    if set(checks) != expected_files:
        raise ValueError("missing checkpoints")
    seconds = sum(row["seconds"] for row in records)
    return records, dict(
        epochs=epochs,
        steps=steps * epochs,
        skipped=skipped,
        seconds=seconds,
        images_s=steps * epochs * batch / seconds,
        update_images_s=(steps * epochs - skipped) * batch / seconds,
        final_top1=records[-1]["top1"],
        final_loss=records[-1]["test_loss"],
        peak_top1=max(row["top1"] for row in records),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--local-batch", type=int, default=128)
    parser.add_argument("--ranks", type=int, required=True, choices=[1, 2])
    args = parser.parse_args()
    summary = []
    series = []
    for model in ("mobilenetv2", "resnet18"):
        for dtype in ("bfloat16", "float16"):
            key = dict(
                model=model, dtype=dtype, ranks=args.ranks, local_batch=args.local_batch
            )
            records, metrics = audit(
                args.root / f"{model}-{dtype}-r{args.ranks}",
                model,
                dtype,
                args.ranks,
                args.epochs,
                args.local_batch,
            )
            summary.append(key | metrics)
            series.extend(key | row for row in records)
    for filename, rows in (("training.csv", summary), ("epochs.csv", series)):
        with (args.root / filename).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    print((args.root / "training.csv").read_text(), end="")


if __name__ == "__main__":
    main()
