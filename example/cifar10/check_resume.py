"""Check saved inference and split-versus-continuous training on real CIFAR-10."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile


def run(binary, data, model, device, root):
    base = [
        binary,
        f"--device={device}",
        f"--model={model}",
        f"--data={data}",
        "--epochs=2",
        "--steps=2",
        "--batch_size=8",
        "--lr=0.001",
        "--eval_batches=1",
    ]

    def execute(name, *options):
        env = dict(
            os.environ,
            INFINITRAIN_CUDNN_DETERMINISTIC="1",
            CUBLAS_WORKSPACE_CONFIG=":4096:8",
        )
        log = subprocess.check_output(base + list(options), text=True, env=env)
        (root / f"{name}.log").write_text(log)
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

    def checksum(path):
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    for name in ["rank0-1.txt", "rank0-2.txt", "rank0.bin"]:
        left = checksum(full / name)
        if left != checksum(split / name):
            raise RuntimeError(f"mismatch {name}")
        print(model, device, name, left)
    print(f"{model} identical eval, sampler and final checkpoint")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--models", nargs="+", default=["resnet18", "mobilenetv2"])
    args = parser.parse_args()
    for model in args.models:
        with tempfile.TemporaryDirectory() as root:
            run(args.binary, args.data, model, args.device, Path(root))


if __name__ == "__main__":
    main()
