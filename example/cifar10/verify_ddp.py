"""Run both CIFAR-10 models on two GPUs and measure fixed-global-batch scaling."""

import argparse
import csv
import math
from pathlib import Path
import statistics
import subprocess
import sys

import torch

import check_resume

MODELS = ("resnet18", "mobilenetv2")
REPEATS = 3


def rates(path, ranks, batch, graph=False):
    results = {model: {} for model in MODELS}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            speed = float(row["cxx_img_s"])
            rep = int(row["repeat"])
            model = row["model"]
            if (
                row["device"] != "cuda"
                or row["cuda_graph"] != str(graph)
                or int(row["ranks"]) != ranks
                or int(row["batch"]) != batch
                or int(row["warmup"]) != 10
                or int(row["steps"]) != 40
                or float(row["lr"]) != 0.001
                or model not in results
                or rep not in range(REPEATS)
                or rep in results[model]
                or not math.isfinite(float(row["cxx_mean_loss"]))
                or not math.isfinite(speed)
                or speed <= 0
            ):
                raise ValueError(f"inconsistent throughput row in {path}")
            results[model][rep] = speed
    if any(len(values) != REPEATS for values in results.values()):
        raise ValueError(f"incomplete throughput results in {path}")
    return {k: statistics.median(v.values()) for k, v in results.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--launcher", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--require-5090", action="store_true")
    parser.add_argument(
        "--cuda-graph",
        action="store_true",
        help="Check DDP replay against eager updates and benchmark replay on both sides",
    )
    args = parser.parse_args()
    if not 0 < args.batch <= 10000 or args.batch % 2:
        parser.error("the global batch must be even and fit five CIFAR-10 updates")
    if torch.cuda.device_count() != 2:
        parser.error("expose exactly two local CUDA devices")
    devices = [torch.cuda.get_device_properties(i) for i in range(2)]
    if len({str(d.uuid) for d in devices}) != 2:
        parser.error("two distinct devices are required")
    if args.require_5090 and not all("RTX 5090" in d.name for d in devices):
        parser.error("expected two RTX 5090 devices")

    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    hardware = "\n".join(
        f"{i} {d.name} {d.uuid} {d.total_memory}" for i, d in enumerate(devices)
    )
    (out / "devices.txt").write_text(hardware + "\n")
    print(hardware, flush=True)
    common = ["--binary", args.binary, "--launcher", args.launcher, "--data", args.data]

    def invoke(script, *options):
        subprocess.run(
            [sys.executable, Path(__file__).with_name(script), *common, *options],
            check=True,
        )

    for model in MODELS:
        invoke(
            "check_ddp.py",
            "--model",
            model,
            "--batch",
            str(args.batch),
            "--output",
            out / model,
        )
        check_resume.run(
            args.binary,
            args.data,
            model,
            "cuda",
            out / model,
            graph=args.cuda_graph,
            launcher=args.launcher,
            batch=args.batch,
        )

    speed = {}
    for ranks in (1, 2):
        path = out / f"ranks-{ranks}.csv"
        invoke(
            "benchmark.py",
            "--ranks",
            str(ranks),
            "--device",
            "cuda",
            "--batches",
            str(args.batch),
            "--warmup",
            "10",
            "--steps",
            "40",
            "--repeat",
            str(REPEATS),
            "--output",
            path,
            *(["--cuda-graph"] if args.cuda_graph else []),
        )
        speed[ranks] = rates(path, ranks, args.batch, args.cuda_graph)

    with (out / "scaling.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "model",
                "global_batch",
                "single_img_s",
                "dual_img_s",
                "speedup",
                "cuda_graph",
            ]
        )
        for model in MODELS:
            one, two = speed[1][model], speed[2][model]
            writer.writerow([model, args.batch, one, two, two / one, args.cuda_graph])
            print(
                f"{model} global batch {args.batch} · {one:.2f} -> {two:.2f} images/s · {two / one:.3f}x"
            )


if __name__ == "__main__":
    main()
