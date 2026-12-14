"""Check saved inference and split-versus-continuous training on real CIFAR-10."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile


def run(
    binary,
    data,
    model,
    device,
    root,
    graph=False,
    launcher=None,
    batch=8,
    dtype="float32",
):
    steps = 5 if graph or launcher else 2
    ranks = 2 if launcher else 1
    base = [
        binary,
        f"--device={device}",
        f"--model={model}",
        f"--dtype={dtype}",
        f"--data={data}",
        "--epochs=2",
        f"--steps={steps}",
        "--log_interval=1",
        f"--batch_size={batch}",
        "--lr=0.001",
        "--eval_batches=0" if launcher else "--eval_batches=1",
    ]
    if dtype == "float16":
        # Exercise growth and restore the scaler across an epoch boundary.
        base.extend(
            ["--grad_scaler_growth_interval=3", "--grad_scaler_init_scale=1024"]
        )
    if launcher:
        base = [launcher, "--nproc_per_node=2"] + base

    def execute(name, *options):
        env = dict(
            os.environ,
            INFINITRAIN_CUDNN_DETERMINISTIC="1",
            CUBLAS_WORKSPACE_CONFIG=":4096:8",
        )
        graph_epochs = (
            {"split": 1, "continued": 1, "replay": 2}.get(name, 0) if graph else 0
        )
        extra = ["--cuda_graph"] if graph_epochs else []
        log = subprocess.check_output(base + extra + list(options), text=True, env=env)
        (root / f"{name}.log").write_text(log)
        if log.count("cuda_graph=1 ") != ranks * graph_epochs:
            raise RuntimeError(f"unexpected number of graph executions in {name}")
        return [line for line in log.splitlines() if line.startswith("eval epoch=")]

    full = root / "full"
    split = root / "split"
    expected = execute("full", f"--save={full}", f"--indices={full}")
    epoch1 = execute(
        "split", f"--save={split}", f"--indices={split}", "--stop_after_epoch=1"
    )
    reloaded = execute("reloaded", f"--resume={split}", "--eval_only")
    epoch2 = execute(
        "continued", f"--resume={split}", f"--save={split}", f"--indices={split}"
    )
    if len(expected) != 2 or expected != epoch1 + epoch2 or reloaded != epoch1:
        raise RuntimeError(f"eval mismatch {expected} {epoch1} {reloaded} {epoch2}")

    def updates(name):
        return [
            line
            for line in (root / f"{name}.log").read_text().splitlines()
            if line.startswith("step=")
        ]

    reference = updates("full")
    if len(reference) != steps * 2 or reference != updates("split") + updates(
        "continued"
    ):
        raise RuntimeError("step, learning rate or loss mismatch")

    # Resuming creates a fresh process. Also check that destroying the first
    # epoch's graph and capturing the next one in place keeps the same state.
    comparisons = [split]
    if graph:
        replay = root / "replay"
        metrics = execute("replay", f"--save={replay}", f"--indices={replay}")
        if metrics != expected or updates("replay") != reference:
            raise RuntimeError("continuous replay differs from eager training")
        comparisons.append(replay)

    def checksum(path):
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    if launcher:
        from check_ddp import check_indices

        if not all("samples=10000" in line.split() for line in expected):
            raise RuntimeError("incomplete DDP evaluation")
        print(*expected, sep="\n")
        for epoch in (1, 2):
            check_indices(full, ranks, steps * batch, epoch)
    for rank in range(ranks):
        for suffix in ["-1.txt", "-2.txt", ".bin"]:
            name = f"rank{rank}{suffix}"
            left = checksum(full / name)
            for directory in comparisons:
                if left != checksum(directory / name):
                    raise RuntimeError(f"mismatch {directory.name}/{name}")
            print(model, device, name, left)
    print(
        f"{model} ranks={ranks} graph={graph} identical losses, eval, sampler and final checkpoint"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--launcher", type=Path, help="Run with two local CUDA ranks")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument(
        "--dtype", choices=["float32", "bfloat16", "float16"], default="float32"
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--models", nargs="+", default=["resnet18", "mobilenetv2"])
    parser.add_argument(
        "--cuda-graph",
        action="store_true",
        help="Compare split graph execution to uninterrupted eager training",
    )
    args = parser.parse_args()
    if args.dtype != "float32" and args.device != "cuda":
        parser.error("mixed precision requires CUDA")
    if args.cuda_graph and args.device != "cuda":
        parser.error("--cuda-graph requires --device cuda")
    if not 0 < args.batch <= 50000 // (5 if args.cuda_graph or args.launcher else 2):
        parser.error("batch does not fit the CIFAR-10 replay")
    if args.launcher and (args.device != "cuda" or args.batch % 2):
        parser.error("--launcher requires two CUDA ranks and an even batch")
    for model in args.models:
        with tempfile.TemporaryDirectory() as root:
            run(
                args.binary,
                args.data,
                model,
                args.device,
                Path(root),
                args.cuda_graph,
                args.launcher,
                args.batch,
                args.dtype,
            )


if __name__ == "__main__":
    main()
