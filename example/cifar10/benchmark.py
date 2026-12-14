"""Measure FP32 SGD steps on the same resident, real CIFAR-10 batch."""

import argparse
import csv
import os
import subprocess
import tempfile
import time
from pathlib import Path

import torch

from reference import load_model, read_dump


def torch_run(root, device, lr, warmup, steps, graph=False):
    model, opt, _ = load_model(root, device)
    batch = read_dump(root / "batch.bin")
    x, y = batch["x"].to(device), batch["y"].to(device)
    model.train()
    opt.param_groups[0]["lr"] = lr
    total = torch.zeros((), device=device)

    def update():
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        total.add_(loss.detach())

    if graph:
        # A real warmup update initializes all optimizer and library state.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            update()
        torch.cuda.current_stream().wait_stream(stream)
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured, stream=stream):
            update()
        for _ in range(warmup - 1):
            captured.replay()
        advance = captured.replay
    else:
        for _ in range(warmup):
            update()
        advance = update
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for _ in range(steps):
        advance()
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None
    if not torch.isfinite(total).item():
        raise ValueError("nonfinite PyTorch loss")
    return steps * len(y) / elapsed, peak, total.item() / (warmup + steps)


def run(args, model, batch, root, repeat):
    command = [
        args.binary,
        f"--model={model}",
        f"--device={args.device}",
        f"--data={args.data}",
        f"--batch_size={batch}",
        "--epochs=1",
        f"--steps={args.steps+args.warmup}",
        f"--warmup={args.warmup}",
        "--eval_batches=-1",
        "--log_interval=0",
        f"--benchmark={root}",
        f"--lr={args.lr}",
    ]
    if args.cuda_graph:
        command.append("--cuda_graph")
    if args.ranks > 1:
        command = [args.launcher, f"--nproc_per_node={args.ranks}"] + command
    log = subprocess.check_output(command, text=True)
    metrics = next(line for line in log.splitlines() if line.startswith("train epoch="))
    metrics = dict(word.split("=", 1) for word in metrics.split()[1:])
    peaks = [
        int(line.split("graph_peak_mib=")[1])
        for line in log.splitlines()
        if "graph_peak_mib=" in line
    ]
    if (
        len(peaks) != (args.ranks if args.cuda_graph else 0)
        or int(metrics["measured_steps"]) != args.steps
    ):
        raise RuntimeError("unexpected capture mode or number of timed steps")
    rate = float(metrics["images_per_second"])
    reference = peak = mean_loss = None
    if args.ranks == 1:
        reference, peak, mean_loss = torch_run(
            root / "rank0",
            args.device,
            args.lr,
            args.warmup,
            args.steps,
            args.cuda_graph,
        )
    return dict(
        model=model,
        device=args.device,
        ranks=args.ranks,
        batch=batch,
        repeat=repeat,
        cuda_graph=args.cuda_graph,
        warmup=args.warmup,
        steps=args.steps,
        lr=args.lr,
        cxx_img_s=rate,
        torch_img_s=reference,
        ratio=rate / reference if reference else None,
        cxx_ms=batch * 1e3 / rate,
        torch_ms=batch * 1e3 / reference if reference else None,
        cxx_peak_mib=metrics["peak_mb"] if args.device == "cuda" else None,
        cxx_graph_peak_mib=max(peaks, default=None),
        torch_peak_mib=peak,
        cxx_mean_loss=float(metrics["loss"]),
        torch_mean_loss=mean_loss,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--models", nargs="+", default=["resnet18", "mobilenetv2"])
    parser.add_argument("--batches", nargs="+", type=int, default=[32, 64, 128, 256])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--launcher", type=Path)
    parser.add_argument(
        "--cuda-graph",
        action="store_true",
        help="Replay the full SGD step (including DDP collectives for multiple ranks)",
    )
    parser.add_argument(
        "--cpu-im2col",
        action="store_true",
        help="Use the ATen CPU convolution path for the im2col comparison",
    )
    args = parser.parse_args()
    if args.cuda_graph and (args.device != "cuda" or args.warmup < 3):
        parser.error("--cuda-graph requires CUDA and at least three warmup steps")
    if args.cpu_im2col:
        if args.device != "cpu":
            parser.error("--cpu-im2col requires CPU")
        torch.backends.nnpack.set_flags(False)
        torch.backends.mkldnn.enabled = False
    if args.ranks > 1 and (not args.launcher or args.device != "cuda"):
        parser.error("multi-GPU runs need --launcher and --device cuda")
    if args.steps < 1 or args.warmup < 0 or args.repeat < 1 or args.ranks < 1:
        parser.error("invalid benchmark length or number of ranks")
    if any(b <= 0 or b % args.ranks for b in args.batches):
        parser.error("each global batch must divide evenly across ranks")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    deterministic = os.getenv("INFINITRAIN_CUDNN_DETERMINISTIC") == "1"
    torch.backends.cudnn.deterministic = deterministic
    print(f"deterministic cuDNN convolutions={deterministic}")
    print(
        f"torch={torch.__version__} threads={torch.get_num_threads()} CUDA={torch.version.cuda}"
    )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", newline="") as stream:
        writer = None
        for model in args.models:
            for batch in args.batches:
                for repeat in range(args.repeat):
                    if args.device == "cuda":
                        torch.cuda.empty_cache()
                    with tempfile.TemporaryDirectory() as tmp:
                        row = run(args, model, batch, Path(tmp), repeat)
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=row.keys())
                        writer.writeheader()
                    writer.writerow(row)
                    stream.flush()
                    print(row, flush=True)


if __name__ == "__main__":
    main()
