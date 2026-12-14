"""Compare 1 GPU with 2 GPUs at equal per-rank batch size, including AMP skips."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import statistics
import subprocess

import torch

MODELS = ("mobilenetv2", "resnet18")
DTYPES = ("float32", "bfloat16", "float16")


def parse(log, *, model, dtype, ranks, batch, graph, steps, warmup, constant, side):
    def rows(prefix):
        return [
            dict(item.split("=", 1) for item in line.split() if "=" in item)
            for line in log.splitlines()
            if line.startswith(prefix)
        ]

    starts = rows("model=")
    if (
        len(starts) != ranks
        or {int(r["rank"]) for r in starts} != set(range(ranks))
        or any(
            r["model"] != model
            or r["dtype"] != dtype
            or int(r["world"]) != ranks
            or int(r["batch"]) != batch
            or int(r["synthetic"]) != constant
            or int(r["augment"]) != 1 - constant
            or int(r["resume_step"])
            for r in starts
        )
    ):
        raise ValueError("wrong rank, model, precision, input or local batch")
    inputs = rows("benchmark=")
    if len(inputs) != ranks * constant or any(
        int(r["image_size"]) != side or r["constant"] != "1" for r in inputs
    ):
        raise ValueError("wrong resident benchmark input")
    graph_rows = rows("cuda_graph=")
    if len(graph_rows) != ranks * graph or any(
        r["cuda_graph"] != "1" for r in graph_rows
    ):
        raise ValueError("unexpected CUDA graph execution")
    [metrics] = rows("train epoch=")
    rate, seconds, loss = (
        float(metrics[k]) for k in ("images_per_second", "seconds", "loss")
    )
    if (
        int(metrics["measured_steps"]) != steps
        or int(metrics["step"]) != steps + warmup
        or int(metrics["epoch"]) != 1
        or not math.isfinite(loss)
        or not math.isfinite(seconds)
        or seconds <= 0
        or not math.isfinite(rate)
        or not math.isclose(rate * seconds, steps * batch * ranks, rel_tol=1e-6)
    ):
        raise ValueError("invalid throughput or timing window")
    scales = rows("scaler rank=")
    if len(scales) != (ranks if dtype == "float16" else 0):
        raise ValueError("missing or unexpected loss scaler")
    skipped = 0
    if scales:
        if {int(r["rank"]) for r in scales} != set(range(ranks)) or len(
            {
                (r["scale"], r["skipped"], r["growth"], r["timed_skipped"])
                for r in scales
            }
        ) != 1:
            raise ValueError("loss scalers disagree across ranks")
        scale = float(scales[0]["scale"])
        skipped = int(scales[0]["timed_skipped"])
        total = int(scales[0]["skipped"])
        if (
            not math.isfinite(scale)
            or scale <= 0
            or not 0 <= skipped < steps
            or not 0 <= total - skipped <= warmup
        ):
            raise ValueError("invalid FP16 update count")
    return dict(
        model=model,
        dtype=dtype,
        ranks=ranks,
        cuda_graph=graph,
        local_batch=batch,
        global_batch=batch * ranks,
        image_size=side,
        input="constant" if constant else "cifar10",
        warmup=warmup,
        steps=steps,
        seconds=seconds,
        mean_loss=loss,
        images_s=rate,
        timed_skips=skipped,
        update_images_s=(steps - skipped) * batch * ranks / seconds,
        scale=float(scales[0]["scale"]) if scales else None,
        total_skips=int(scales[0]["skipped"]) if scales else 0,
        peak_mib=int(metrics["peak_mb"]),
        graph_peak_mib=max(
            (int(r["graph_peak_mib"]) for r in graph_rows), default=None
        ),
    )


def summarize(records, repeats):
    if len(records) != repeats * 2 or {(r["ranks"], r["repeat"]) for r in records} != {
        (k, j) for k in (1, 2) for j in range(repeats)
    }:
        raise ValueError("incomplete 1-to-2 GPU comparison")
    keys = (
        "model",
        "dtype",
        "input",
        "image_size",
        "local_batch",
        "steps",
        "warmup",
        "cuda_graph",
    )
    if any(len({r[k] for r in records}) != 1 for k in keys):
        raise ValueError("mixed benchmark configurations")
    result = {k: records[0][k] for k in keys}
    for col, prefix in [("images_s", ""), ("update_images_s", "update_")]:
        one, two = (
            statistics.median(r[col] for r in records if r["ranks"] == k)
            for k in (1, 2)
        )
        result[prefix + "single"] = one
        result[prefix + "dual"] = two
        result[prefix + "speedup"] = two / one
    result["max_timed_skips"] = max(r["timed_skips"] for r in records)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--launcher", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--data",
        type=Path,
        help="Use fresh CIFAR-10 batches instead of constant RGB 0.25, label 1",
    )
    p.add_argument("--dtypes", choices=DTYPES, nargs="+", default=DTYPES)
    p.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    p.add_argument("--image-size", choices=[32, 224], type=int, default=32)
    p.add_argument("--local-batch", type=int, default=128)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--cuda-graph", action="store_true")
    p.add_argument("--bucket-mb", type=int, default=0)
    args = p.parse_args()
    if min(args.local_batch, args.steps, args.repeat) < 1 or args.warmup < (
        3 if args.cuda_graph else 0
    ):
        p.error("invalid batch or timing window")
    if args.data and (
        args.image_size != 32
        or 2 * args.local_batch * (args.steps + args.warmup) > 50000
    ):
        p.error("real data must fit one CIFAR-10 epoch")
    if torch.cuda.device_count() != 2:
        p.error("expose exactly two CUDA devices")
    devices = [torch.cuda.get_device_properties(i) for i in range(2)]
    if str(devices[0].uuid) == str(devices[1].uuid):
        p.error("two physical GPUs required")
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    (root / "run.json").write_text(
        json.dumps(
            dict(
                options=vars(args),
                devices=[
                    dict(name=d.name, uuid=str(d.uuid), bytes=d.total_memory)
                    for d in devices
                ],
                deterministic=os.getenv("INFINITRAIN_CUDNN_DETERMINISTIC", "0"),
            ),
            default=str,
            indent=2,
        )
    )
    with (root / "runs.csv").open("w", newline="") as raw, (root / "scaling.csv").open(
        "w", newline=""
    ) as out:
        writer = summary = None
        for model in args.models:
            for dtype in args.dtypes:
                records = []
                for rep in range(args.repeat):
                    for ranks in ((1, 2) if rep % 2 == 0 else (2, 1)):
                        cmd = (
                            [args.launcher, "--nproc_per_node=2"] if ranks == 2 else []
                        )
                        cmd += [
                            args.binary,
                            "--device=cuda",
                            f"--model={model}",
                            f"--dtype={dtype}",
                            f"--batch_size={args.local_batch*ranks}",
                            "--epochs=1",
                            f"--steps={args.warmup+args.steps}",
                            f"--warmup={args.warmup}",
                            "--log_interval=0",
                            "--eval_batches=-1",
                            "--lr=0.1",
                            "--seed=42",
                            "--momentum=0.9",
                            "--weight_decay=0.0005",
                            f"--ddp_bucket_mb={args.bucket_mb}",
                        ]
                        cmd.append(
                            f"--data={args.data}"
                            if args.data
                            else f"--bench_image_size={args.image_size}"
                        )
                        if args.cuda_graph:
                            cmd.append("--cuda_graph")
                        path = root / f"{model}-{dtype}-r{ranks}-{rep}.log"
                        with path.open("w") as log:
                            subprocess.run(
                                cmd, stdout=log, stderr=subprocess.STDOUT, check=True
                            )
                        row = parse(
                            path.read_text(),
                            model=model,
                            dtype=dtype,
                            ranks=ranks,
                            batch=args.local_batch,
                            graph=args.cuda_graph,
                            steps=args.steps,
                            warmup=args.warmup,
                            constant=args.data is None,
                            side=args.image_size,
                        )
                        row["repeat"] = rep
                        records.append(row)
                        if writer is None:
                            writer = csv.DictWriter(raw, fieldnames=row)
                            writer.writeheader()
                        writer.writerow(row)
                        raw.flush()
                result = summarize(records, args.repeat)
                if summary is None:
                    summary = csv.DictWriter(out, fieldnames=result)
                    summary.writeheader()
                summary.writerow(result)
                out.flush()
                print(model, dtype, result, flush=True)


if __name__ == "__main__":
    main()
