"""Compare two InfiniTrain builds, including CIFAR-10 sampling and input transfer."""

import argparse
import csv
import statistics
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--after-graph",
        action="store_true",
        help="Enable CUDA graph replay for the second binary",
    )
    args = parser.parse_args()
    if args.after_graph and (args.device != "cuda" or args.steps + args.warmup < 2):
        parser.error("--after-graph requires CUDA and at least two updates")
    if args.repeats <= 0 or args.steps <= 0 or args.warmup < 0:
        parser.error("invalid benchmark length")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "model",
                "device",
                "batch",
                "steps",
                "warmup",
                "repeat",
                "version",
                "images_per_second",
                "loss",
                "peak_mb",
                "cuda_graph",
                "graph_peak_mib",
            ]
        )
        for model in ("resnet18", "mobilenetv2"):
            variants = [("before", args.before), ("after", args.after)]
            rates = {v: [] for v, _ in variants}
            for rep in range(args.repeats):
                for version, binary in variants:
                    graph = args.after_graph and version == "after"
                    log = subprocess.check_output(
                        [
                            binary,
                            f"--data={args.data}",
                            f"--device={args.device}",
                            f"--model={model}",
                            "--epochs=1",
                            f"--steps={args.warmup+args.steps}",
                            f"--warmup={args.warmup}",
                            f"--batch_size={args.batch}",
                            "--eval_batches=-1",
                            "--log_interval=0",
                            "--lr=0.001",
                        ]
                        + (["--cuda_graph"] if graph else []),
                        text=True,
                    )
                    line = next(
                        line
                        for line in log.splitlines()
                        if line.startswith("train epoch=")
                    )
                    metrics = dict(word.split("=", 1) for word in line.split()[1:])
                    rate = float(metrics["images_per_second"])
                    peaks = [
                        s.split("graph_peak_mib=")[1]
                        for s in log.splitlines()
                        if "graph_peak_mib=" in s
                    ]
                    if graph and len(peaks) != 1:
                        raise RuntimeError("missing graph execution")
                    writer.writerow(
                        [
                            model,
                            args.device,
                            args.batch,
                            args.steps,
                            args.warmup,
                            rep,
                            version,
                            rate,
                            metrics["loss"],
                            metrics["peak_mb"],
                            graph,
                            peaks[0] if peaks else None,
                        ]
                    )
                    out.flush()
                    rates[version].append(rate)
                variants.reverse()
            before = statistics.median(rates["before"])
            after = statistics.median(rates["after"])
            print(
                f"{model} {before:.2f} -> {after:.2f} images/s, {after/before:.3f}x",
                flush=True,
            )


if __name__ == "__main__":
    main()
