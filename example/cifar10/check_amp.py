"""Replay the exact first mixed-precision update with PyTorch and audit FP32 SGD."""

import argparse
import csv
import os
from pathlib import Path
import subprocess

import torch
from torch import nn
from torch.nn import functional as F

from reference import Reference, read_dump


def inspect(root, model, dtype):
    before = read_dump(root / "initial.bin")
    data = read_dump(root / "1.bin")
    after = read_dump(root / "1-after.bin")
    if dtype == torch.float16:
        if after["amp.scale"].item() != 128:
            raise ValueError("unexpected FP16 loss scale")
        torch.testing.assert_close(after["amp.tracker"], torch.tensor([1.0, 0.0, 0.0]))
    reference = Reference(root / "graph.txt")
    reference.load_state_dict(
        {
            key: before[key]
            for key in reference.state_dict()
            if not key.endswith("num_batches_tracked")
        },
        strict=True,
    )
    reference.cuda().train()
    x = data["x"].cuda().contiguous(memory_format=torch.channels_last)
    target = data["y"].cuda()
    # Convolution and BN activations in the selected dtype, final reduction
    # and linear layer in FP32, just like the InfiniTrain policy.
    values = [x.to(dtype)]
    for key, src, skip in reference.graph:
        z = values[src]
        if skip >= 0:
            y = z + values[skip]
        else:
            layer = getattr(reference, key)
            if isinstance(layer, nn.Conv2d):
                weight = layer.weight.to(dtype).contiguous(
                    memory_format=torch.channels_last
                )
                y = F.conv2d(
                    z,
                    weight,
                    None,
                    layer.stride,
                    layer.padding,
                    layer.dilation,
                    layer.groups,
                )
            else:
                if isinstance(layer, nn.AdaptiveAvgPool2d):
                    z = z.float()
                y = layer(z)
        values.append(y)
    logits = values[-1]
    loss = F.cross_entropy(logits, target)
    factor = 128 if dtype == torch.float16 else 1
    (loss * factor).backward()
    # Check exact model state transitions using the C++ unscaled gradient.
    # Separately report discrepancies between independently executed backends.
    torch.testing.assert_close(
        data["loss"], F.cross_entropy(data["logits"], data["y"]), rtol=1e-5, atol=1e-6
    )
    sq = base = dot = actual = 0.0
    maximum = 0.0
    for name, param in reference.named_parameters():
        grad = data["grad." + name]
        expected = param.grad.detach().cpu() / factor
        if (
            grad.shape != expected.shape
            or not torch.isfinite(grad).all()
            or not torch.isfinite(expected).all()
        ):
            raise ValueError(f"invalid gradient {name}")
        v = before["velocity." + name] * 0.9 + grad + before[name] * 0.0005
        torch.testing.assert_close(after["velocity." + name], v, rtol=2e-6, atol=1e-7)
        torch.testing.assert_close(
            after[name], before[name] - data["lr"].item() * v, rtol=2e-6, atol=1e-7
        )
        diff = grad.double() - expected.double()
        maximum = max(maximum, diff.abs().max().item())
        sq += diff.square().sum().item()
        base += expected.double().square().sum().item()
        dot += (grad.double() * expected.double()).sum().item()
        actual += grad.double().square().sum().item()
    if not (base > 0 and actual > 0 and torch.isfinite(loss)):
        raise ValueError("invalid reference or actual gradient norm")
    return dict(
        model=model,
        dtype=str(dtype),
        tensors=len(list(reference.parameters())),
        loss_actual=data["loss"].item(),
        loss_torch=loss.item(),
        logits_max_abs=(logits.detach().cpu() - data["logits"]).abs().max().item(),
        grad_max_abs=maximum,
        grad_rel_l2=(sq / base) ** 0.5,
        grad_cosine=dot / (base * actual) ** 0.5,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch", type=int, default=128)
    args = p.parse_args()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "torch.csv").open("w", newline="") as stream:
        writer = None
        for model in ["mobilenetv2", "resnet18"]:
            for dtype in ["bfloat16", "float16"]:
                root = args.out / f"{model}-{dtype}"
                cmd = [
                    args.binary,
                    "--device=cuda",
                    f"--data={args.data}",
                    f"--batch_size={args.batch}",
                    f"--model={model}",
                    f"--dtype={dtype}",
                    "--grad_scaler_init_scale=128",
                    "--eval_batches=-1",
                    "--steps=1",
                    "--epochs=1",
                    f"--dump={root}",
                ]
                subprocess.run(
                    cmd,
                    check=True,
                    env=dict(
                        os.environ,
                        INFINITRAIN_CUDNN_DETERMINISTIC="1",
                        CUBLAS_WORKSPACE_CONFIG=":4096:8",
                    ),
                )
                result = inspect(root / "rank0", model, getattr(torch, dtype))
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=result)
                    writer.writeheader()
                writer.writerow(result)
                print(result, flush=True)
                stream.flush()


if __name__ == "__main__":
    main()
