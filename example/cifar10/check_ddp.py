"""Validate two physical GPUs against the average of two local InfiniTrain gradients.

BN is local to a rank. Each reference pass replays that rank's exact indices.
"""

import argparse
import csv
import os
from pathlib import Path
import subprocess

import torch

from reference import read_dump


def check_indices(root, world, batch, epoch=1):
    shards = []
    for rank in range(world):
        path = root / f"rank{rank}-{epoch}.txt"
        ids = list(map(int, path.read_text().split()))
        if len(ids) != batch // world or any(i < 0 or i >= 50000 for i in ids):
            raise ValueError(f"invalid indices in {path}")
        shards.extend(ids)
    if len(set(shards)) != batch:
        raise ValueError("overlap between ranks or duplicate samples")


def check_updates(states, gradients):
    if any("amp.scale" in state or "amp.tracker" in state for state in states):
        for state in states:
            if (
                state["amp.tracker"].tolist() != [1.0, 0.0, 0.0]
                or state["amp.scale"].item() != 128.0
            ):
                raise ValueError(
                    "FP16 verification expects a successful unscaled update"
                )
    # BN's running estimates are rank-local. Parameters and momentum are not.
    for grad in gradients:
        param = grad.removeprefix("grad.")
        for key in (param, "velocity." + param):
            first = states[0][key]
            if not torch.isfinite(first).all() or any(
                not torch.equal(first, state[key]) for state in states[1:]
            ):
                raise ValueError(f"nonfinite or unsynchronized update for {key}")


def compare(output, world, batch):
    check_indices(output / "indices", world, batch)
    ranks = []
    refs = []
    for rank in range(world):
        reduced = read_dump(output / f"ddp/rank{rank}/1.bin")
        local = read_dump(output / f"local{rank}/rank0/1.bin")
        for key in ("x", "y"):
            if not torch.equal(reduced[key], local[key]):
                raise ValueError(f"rank {rank} input mismatch for {key}")
        ranks.append(reduced)
        refs.append(local)
    names = {key for key in ranks[0] if key.startswith("grad.")}
    initial = read_dump(output / "ddp/rank0/initial.bin")
    expected = {
        "grad." + key.removeprefix("velocity.")
        for key in initial
        if key.startswith("velocity.")
    }
    if (
        not names
        or names != expected
        or any({k for k in r if k.startswith("grad.")} != names for r in refs + ranks)
    ):
        raise ValueError("missing or unexpected gradient")
    worst = 0.0
    with (output / "grads.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["name", "rank_max_abs", "average_max_abs"])
        for name in sorted(names):
            average = torch.stack([local[name] for local in refs]).mean(dim=0)
            if not all(torch.isfinite(r[name]).all() for r in refs + ranks):
                raise ValueError(f"nonfinite gradient {name}")
            delta = max((r[name] - average).abs().max().item() for r in ranks)
            error = max((r[name] - ranks[0][name]).abs().max().item() for r in ranks)
            writer.writerow([name, error, delta])
            worst = max(worst, delta, error)
    print(f"{batch} disjoint samples, {len(names)} tensors, worst max_abs={worst}")
    if worst > 1e-5:
        raise ValueError("gradient comparison failed")
    check_updates(
        [read_dump(output / f"ddp/rank{rank}/1-after.bin") for rank in range(world)],
        names,
    )
    print("rank parameters and momentum identical after SGD")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--launcher", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument(
        "--dtype", choices=["float32", "bfloat16", "float16"], default="float32"
    )
    parser.add_argument("--model", choices=["resnet18", "mobilenetv2"], required=True)
    args = parser.parse_args()
    world = 2
    if args.batch % world or not 0 < args.batch <= 50000:
        parser.error("batch must be even, 2 to 50000")
    if torch.cuda.device_count() < world:
        parser.error("two visible CUDA devices required")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    cmd = [
        str(args.binary),
        f"--model={args.model}",
        f"--dtype={args.dtype}",
        f"--data={args.data}",
        "--device=cuda",
        "--epochs=1",
        "--steps=1",
        "--noaugment",
        "--eval_batches=-1",
    ]
    if args.dtype == "float16":
        # Keep both local gradients representable for the arithmetic check.
        cmd.append("--grad_scaler_init_scale=128")
    env = dict(
        os.environ,
        INFINITRAIN_CUDNN_DETERMINISTIC="1",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
    )
    subprocess.run(
        [args.launcher, f"--nproc_per_node={world}"]
        + cmd
        + [
            f"--dump={out}/ddp",
            f"--indices={out}/indices",
            f"--batch_size={args.batch}",
        ],
        check=True,
        env=env,
    )
    for rank in range(world):
        subprocess.run(
            cmd
            + [
                f"--dump={out}/local{rank}",
                f"--batch_size={args.batch//world}",
                f"--replay_indices={out}/indices/rank{rank}-1.txt",
            ],
            check=True,
            env=env,
        )
    compare(out, world, args.batch)


if __name__ == "__main__":
    main()
