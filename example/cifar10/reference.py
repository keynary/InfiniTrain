"""PyTorch-only oracle. Read C++ graph and exact tensors without reimplementing the sampler."""

import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from torch import nn


def read_dump(path):
    result = {}
    with path.open("rb") as f:
        if f.readline() != b"CIFAR1 dump\n":
            raise ValueError(f"not an exported tensor archive: {path}")
        f.readline()
        for _ in range(int(f.readline())):
            name, dtype, size, *dims = f.readline().decode().split()
            dtype = np.dtype("<" + dtype)
            shape = tuple(map(int, dims))
            if name in result or dtype.itemsize * np.prod(shape, dtype=np.int64) != int(
                size
            ):
                raise ValueError(f"bad tensor header {name}")
            data = np.fromfile(f, dtype=dtype, count=int(size) // dtype.itemsize)
            result[name] = torch.from_numpy(data.reshape(shape))
        if f.read():
            raise ValueError(f"trailing bytes in {path}")
    return result


class Reference(nn.Module):
    def __init__(self, graph):
        super().__init__()
        self.graph = []
        for line in graph.read_text().splitlines():
            key, op, *values = line.split()
            source, skip, ci, co, k, stride, groups = map(int, values)
            layer = {
                "conv": lambda: nn.Conv2d(
                    ci, co, k, stride, k // 2, groups=groups, bias=False
                ),
                "bn": lambda: nn.BatchNorm2d(co),
                "linear": lambda: nn.Linear(ci, co),
                "relu": nn.ReLU,
                "relu6": nn.ReLU6,
                "avg": lambda: nn.AdaptiveAvgPool2d(1),
                "flatten": nn.Flatten,
                "add": lambda: None,
            }[op]()
            if layer is not None:
                self.add_module(key, layer)
            self.graph.append((key, source, skip))

    def forward(self, x, trace=None):
        values = [x]
        for key, source, skip in self.graph:
            if skip >= 0:
                values.append(values[source] + values[skip])
            else:
                values.append(getattr(self, key)(values[source]))
                if trace is not None:
                    trace[key] = values[-1].detach().cpu()
        return values[-1]


def compare_layers(root, trace):
    actual = read_dump(root / "layers.bin")
    if actual.keys() != trace.keys():
        raise ValueError("incomplete layer capture")
    with (root / "layers.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "max_abs", "mismatches", "sign_changes"])
        for name, ref in trace.items():
            x = actual[name]
            if x.shape != ref.shape:
                raise ValueError(f"layer shape mismatch {name}")
            writer.writerow(
                [
                    name,
                    (x - ref).abs().max().item(),
                    (x != ref).sum().item(),
                    ((x > 0) != (ref > 0)).sum().item(),
                ]
            )


def stats(actual, reference):
    a = actual.detach().cpu().numpy().astype(np.float64, copy=False)
    b = reference.detach().cpu().numpy().astype(np.float64, copy=False)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} {b.shape}")
    diff = np.abs(a - b)
    denom = np.sqrt(np.sum(b * b)) + 1e-12
    return dict(
        max_abs=float(np.max(diff)),
        mean_abs=float(np.mean(diff)),
        p50=float(np.percentile(diff, 50)),
        p99=float(np.percentile(diff, 99)),
        rel_l2=float(np.sqrt(np.sum(diff * diff)) / denom),
    )


def load_model(root, device):
    model = Reference(root / "graph.txt")
    initial = read_dump(root / "initial.bin")
    expected = {k for k in model.state_dict() if not k.endswith("num_batches_tracked")}
    if set(initial) != expected | {
        "velocity." + k for k, _ in model.named_parameters()
    }:
        raise ValueError("inconsistent model or optimizer keys")
    model.load_state_dict({k: initial[k] for k in expected}, strict=True)
    model.to(device)
    momentum, decay, start, world = (root / "config.txt").read_text().split()
    if int(world) != 1:
        raise ValueError("use check_ddp.py for multi-rank dumps")
    opt = torch.optim.SGD(
        model.parameters(), lr=0.0, momentum=float(momentum), weight_decay=float(decay)
    )
    for name, p in model.named_parameters():
        opt.state[p]["momentum_buffer"] = initial["velocity." + name].to(device)
    return model, opt, int(start)


def compare(root, device):
    model, opt, start = load_model(root, device)
    records = []
    cuda = device == "cuda"

    def record(step, kind, name, actual, ref, limits):
        errors = stats(actual, ref)
        passed = all(np.isfinite(v) for v in errors.values()) and all(
            errors[k] <= v for k, v in limits.items()
        )
        records.append(dict(step=step, kind=kind, name=name, **errors, passed=passed))

    paths = sorted(
        (p for p in root.glob("*.bin") if p.stem.isdecimal()), key=lambda p: int(p.stem)
    )
    if not paths:
        raise ValueError("no training steps to compare")
    for step, path in enumerate(paths, start + 1):
        if int(path.stem) != step:
            raise ValueError("non-contiguous steps or stale dumps")
        batch = read_dump(path)
        after = read_dump(root / f"{step}-after.bin")
        opt.param_groups[0]["lr"] = batch["lr"].item()
        opt.zero_grad(set_to_none=True)
        trace = {} if step == start + 1 and (root / "layers.bin").exists() else None
        logits = model(batch["x"].to(device), trace)
        if trace is not None:
            compare_layers(root, trace)
        loss = nn.functional.cross_entropy(logits, batch["y"].to(device))
        loss.backward()
        record(
            step,
            "loss",
            "cross_entropy",
            batch["loss"],
            loss,
            {"max_abs": 1e-5} if step == start + 1 else {"rel_l2": 0.01},
        )
        # Only the first step starts from exactly identical weights. For later
        # steps the loss tolerance measures drift of independent trajectories.
        if step == start + 1:
            limit = {"max_abs": 1e-3, "rel_l2": 1e-4} if cuda else {"max_abs": 1e-4}
            record(step, "logits", "logits", batch["logits"], logits, limit)
            # Also report the norm of the complete gradient vector. The per-tensor
            # limits above remain mandatory even for nearly zero gradients.
            squared_diff = 0.0
            squared_ref = 0.0
            for name, p in model.named_parameters():
                g = p.grad.detach().cpu().double()
                squared_diff += (
                    (batch["grad." + name].double() - g).square().sum().item()
                )
                squared_ref += g.square().sum().item()
                record(
                    step,
                    "grad",
                    name,
                    batch["grad." + name],
                    p.grad,
                    {"rel_l2": 1e-3 if cuda else 1e-4},
                )
            print(
                f"global_gradient_rel_l2={np.sqrt(squared_diff)/(np.sqrt(squared_ref)+1.e-12):.9g}"
            )
        opt.step()
        if step == start + 1:
            for name, value in model.state_dict().items():
                if not name.endswith("num_batches_tracked"):
                    record(
                        step,
                        "buffer" if "running_" in name else "parameter",
                        name,
                        after[name],
                        value,
                        {"max_abs": 1e-5},
                    )
        print(f"step={step} cxx={batch['loss'].item():.8f} torch={loss.item():.8f}")
    # Isolate inference precision by loading the same final state (including BN).
    evals = sorted(root.glob("eval-*.bin"), key=lambda p: int(p.stem.split("-")[1]))
    if evals:
        model.load_state_dict(
            {
                k: after[k]
                for k in model.state_dict()
                if not k.endswith("num_batches_tracked")
            },
            strict=True,
        )
        model.eval()
        batch = read_dump(evals[-1])
        with torch.no_grad():
            logits = model(batch["x"].to(device))
            loss = nn.functional.cross_entropy(logits, batch["y"].to(device))
        record(step, "eval", "logits", batch["logits"], logits, limit)
        record(step, "eval", "loss", batch["loss"], loss, {"max_abs": 1e-5})
    with (root / "precision.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    for kind in sorted({r["kind"] for r in records}):
        items = [r for r in records if r["kind"] == kind]
        failed = sum(not r["passed"] for r in items)
        print(
            f"{kind}: {failed}/{len(items)} failed, worst max_abs={max(r['max_abs'] for r in items):.4g}, rel_l2={max(r['rel_l2'] for r in items):.4g}"
        )
    return all(r["passed"] for r in records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dump", type=Path, help="Directory with graph.txt and initial.bin"
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Select deterministic CUDA convolutions for independent replay",
    )
    parser.add_argument(
        "--cpu-im2col",
        action="store_true",
        help="Use the ATen CPU convolution path for the im2col comparison",
    )
    args = parser.parse_args()
    if args.cpu_im2col:
        if args.device != "cpu":
            parser.error("--cpu-im2col requires CPU")
        torch.backends.nnpack.set_flags(False)
        torch.backends.mkldnn.enabled = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = args.deterministic
    if not compare(args.dump, args.device):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
