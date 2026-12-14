"""Summarize a single throughput CSV or validate and export complete training logs."""

import argparse
import csv
import json
import math
from pathlib import Path
import statistics

MODELS = {"resnet18": "ResNet-18", "mobilenetv2": "MobileNetV2"}


def parse(path, model, epochs, batch, ranks=1):
    if ranks not in (1, 2) or not 0 < batch <= 50000 or batch % ranks:
        raise ValueError("expected an even split of the global batch across ranks")
    lines = path.read_text().splitlines()
    headers = [set(line.split()) for line in lines if line.startswith("model=")]
    required = {
        f"model={model}",
        f"world={ranks}",
        "synthetic=0",
        "augment=1",
        f"batch={batch // ranks}",
        "resume_step=0",
    }
    if len(headers) != ranks or not all(required <= header for header in headers):
        raise ValueError(f"not a full augmented run with {ranks} ranks in {path}")
    if ranks == 2 and sorted(
        [word for word in header if word.startswith("rank=")] for header in headers
    ) != [["rank=0"], ["rank=1"]]:
        raise ValueError(f"missing or repeated training rank in {path}")
    result = []
    pending = None
    steps = 50000 // batch
    for line in lines:
        if not line.startswith(("train epoch=", "eval epoch=")):
            continue
        mode, *parts = line.split()
        row = {k: float(v) for k, v in (part.split("=", 1) for part in parts)}
        if (
            not all(math.isfinite(value) for value in row.values())
            or row["epoch"] != len(result) + 1
        ):
            raise ValueError(f"invalid epoch in {path}")
        if mode == "train":
            if (
                pending
                or row["step"] != steps * row["epoch"]
                or row["measured_steps"] != steps
                or row["seconds"] <= 0
            ):
                raise ValueError(f"incomplete epoch in {path}")
            pending = row
        else:
            if not pending or row["samples"] != 10000 or not 0 <= row["top1"] <= 100:
                raise ValueError(f"incomplete evaluation in {path}")
            result.append(pending | row)
            pending = None
    if len(result) != epochs or pending:
        raise ValueError(f"{path} has only {len(result)} complete train/eval records")
    return result


def chart(records, seed, epochs, batch, ranks=1):
    panels = []
    fields = [
        ("top1", "test", "top1"),
        ("loss", "test", "test_loss"),
        ("loss", "train", "loss"),
        ("rate", "train", "images_per_second"),
        ("seconds", "train", "seconds"),
        ("lr", "train", "lr"),
        ("peak", "train", "peak_mb"),
    ]
    for metric, split, field in fields:
        curves = {}
        for name, rows in records.items():
            curves[name] = {
                "x": [r["epoch"] for r in rows],
                "mean": [r[field] for r in rows],
            }
        panels.append(
            dict(
                cohort="single", axis="epoch", split=split, metric=metric, curves=curves
            )
        )
    return {
        "schema_version": 2,
        "meta": {
            "title": "CIFAR-10 · InfiniTrain "
            + ("单卡训练" if ranks == 1 else "双卡 DDP 训练"),
            "aggregation_note": f"每轮评估全部 10,000 张测试图。训练计时含取样与传输。单次训练，batch {batch}，seed {seed}。平滑仅用于观察趋势，末轮数值请看原始线。",
            "default_smoothing": 0.9,
            "default_panel": {"metric": "top1", "split": "test"},
            "export_prefix": "CIFAR10",
            "ranges": (
                [{"label": "最后五轮", "axis": "epoch", "range": [epochs - 4, epochs]}]
                if epochs >= 5
                else []
            ),
        },
        "methods": list(records),
        "styles": {
            "ResNet-18": {"color": "#145C91", "line": "solid", "marker": "o"},
            "MobileNetV2": {"color": "#BD511C", "line": "solid", "marker": "D"},
        },
        "cohorts": {"single": {"label": f"Seed {seed}"}},
        "axes": {
            "epoch": {
                "label": "训练轮次",
                "name": "轮次",
                "reference_interval": 1,
                "format": ".0f",
            }
        },
        "metrics": {
            "top1": {"label": "Top-1 准确率 (%)", "suffix": "%"},
            "loss": {"label": "交叉熵", "format": ".4f"},
            "rate": {"label": "训练吞吐量（张/秒）"},
            "seconds": {"label": "每轮训练用时（秒）"},
            "lr": {"label": "学习率", "format": ".6f"},
            "peak": {"label": "显存池峰值（MiB）"},
        },
        "splits": {"test": {"label": "测试集"}, "train": {"label": "训练集"}},
        "panels": panels,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--ranks", type=int, choices=[1, 2], default=1)
    parser.add_argument("--seed", type=int, help="Required for training logs")
    args = parser.parse_args()
    root = args.root
    if root.is_file() and root.suffix == ".csv":
        summarize_rates(root)
        return
    if args.seed is None:
        parser.error("--seed is required when summarizing training logs")
    records = {
        name: parse(root / f"{key}.train", key, args.epochs, args.batch, args.ranks)
        for key, name in MODELS.items()
    }
    with (root / "epochs.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["model", *next(iter(records.values()))[0]]
        )
        writer.writeheader()
        for model, rows in records.items():
            writer.writerows(dict(model=model, **r) for r in rows)
            seconds = sum(r["seconds"] for r in rows)
            rate = sum(r["measured_steps"] for r in rows) * args.batch / seconds
            print(
                f"{model} top1 {rows[-1]['top1']:.2f}% · {seconds:.2f} train seconds · {rate:.2f} images/s"
            )
    (root / "curves.json").write_text(
        json.dumps(
            chart(records, args.seed, args.epochs, args.batch, args.ranks),
            ensure_ascii=False,
            indent=2,
        )
    )
    for file in (
        "gpu-ablation.csv",
        "mac-ablation.csv",
        "cuda-repeat.csv",
        "cuda-32.csv",
        "latest/fast.csv",
        "latest/stable.csv",
    ):
        if not (root / file).exists():
            continue
        summarize_rates(root / file)


def summarize_rates(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"no benchmark data in {path}")
    for model, batch in sorted(
        {(r["model"], r["batch"]) for r in rows}, key=lambda p: (p[0], int(p[1]))
    ):
        group = [r for r in rows if r["model"] == model and r["batch"] == batch]
        if "version" in group[0]:
            a, b = [
                statistics.median(
                    float(r["images_per_second"]) for r in group if r["version"] == v
                )
                for v in ("after", "before")
            ]
        else:
            if all(not r["torch_img_s"] for r in group):
                rate = statistics.median(float(r["cxx_img_s"]) for r in group)
                print(f"{path.name} {model} batch {batch} · {rate:.2f} images/s")
                continue
            a, b = [
                statistics.median(float(r[k]) for r in group)
                for k in ("cxx_img_s", "torch_img_s")
            ]
        print(f"{path.name} {model} batch {batch} · {a:.2f} / {b:.2f} = {a/b:.4f}")


if __name__ == "__main__":
    main()
