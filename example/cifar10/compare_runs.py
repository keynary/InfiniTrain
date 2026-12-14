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
    args = parser.parse_args()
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
            ]
        )
        for model in ("resnet18", "mobilenetv2"):
            variants = [("before", args.before), ("after", args.after)]
            rates = {v: [] for v, _ in variants}
            for rep in range(args.repeats):
                for version, binary in variants:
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
                        ],
                        text=True,
                    )
                    line = next(
                        line
                        for line in log.splitlines()
                        if line.startswith("train epoch=")
                    )
                    metrics = dict(word.split("=", 1) for word in line.split()[1:])
                    rate = float(metrics["images_per_second"])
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
