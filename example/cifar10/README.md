# CIFAR-10 视觉训练

从仓库根目录运行下面的命令。训练入口使用 C++20、InfiniTrain Tensor、Module、Autograd、Dispatcher、Optimizer 与 DistributedDataParallel。Python 负责可选的数据转换、独立对照和报告。训练进程不链接 LibTorch，也不启动 Python。

## 构建

先按仓库说明初始化子模块。CPU 版本使用 Eigen，macOS 上的卷积使用 Accelerate。关闭 OpenMP 可以在没有 OpenMP 运行库的机器上构建。

```bash
cmake -S . -B build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DUSE_CUDA=OFF -DUSE_OMP=OFF -DUSE_NCCL=OFF -DBUILD_TEST=ON
cmake --build build/cpu -j 6 --target cifar10 test_module_cpu test_autograd_cpu
build/cpu/tests/module/test_module_cpu --gtest_filter='*Vision*'
build/cpu/tests/autograd/test_autograd_cpu --gtest_filter='*Loss*'
```

CUDA 版本需要 cuDNN 开发文件。双卡额外需要 NCCL。按实际设备设置架构，L4 用 89，A100 用 80，RTX 5090 用 120 和支持该架构的 CUDA 12.8 或更高版本。若只有单卡且未安装 NCCL，可将 USE_NCCL 关掉。

```bash
cmake -S . -B build/gpu -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DUSE_CUDA=ON -DUSE_OMP=OFF -DUSE_NCCL=ON -DBUILD_TEST=ON \
  -DCMAKE_CUDA_STANDARD=20 -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build/gpu -j 8 --target cifar10 infini_run test_module_cuda test_autograd_cuda
build/gpu/tests/module/test_module_cuda --gtest_filter='*Vision*'
build/gpu/tests/autograd/test_autograd_cuda --gtest_filter='*Linear*:*Loss*'
```

若 cuDNN 位于自定义目录，配置时传入 `-DCUDNN_INCLUDE_DIR=...` 及 `-DCUDNN_LIBRARY=/.../libcudnn.so.9`。用 `ldd build/gpu/cifar10` 核对实际动态库。未找到 cuDNN 时仍能编译其他 CUDA 功能，视觉入口会明确报错。

## 输入和训练

使用 [CIFAR-10 官方二进制包](https://www.cs.toronto.edu/~kriz/cifar.html) 解压出的目录。包含 data_batch_1.bin 至 data_batch_5.bin 和 test_batch.bin，单个文件有 10,000 条记录。每条由一个标签字节和 3,072 个按 RGB 平面排列的字节组成。若只有官方 Python 包，安装 NumPy 后执行下面的转换。程序会先校验原始批次的 MD5。

```bash
export DATA=/path/to/cifar-10-batches-bin
export OUT=/path/to/experiment
mkdir -p "$OUT"
python example/cifar10/prepare.py /path/to/cifar-10-batches-py "$DATA"
```

以下是完整单卡训练。指定 CPU 可改用 build/cpu/cifar10 和 `--device=cpu`。调试时可加 `--epochs=1 --steps=2 --batch_size=8 --eval_batches=1 --lr=0.001`。`--steps` 限制**每一轮**的训练步数。默认值 0 使用全部完整批次，尾部不足一个全局批次的样本当轮丢弃。测试集包含末批。使用 `--noaugment` 可关闭增强。`--synthetic` 只供环境自检。

```bash
set -o pipefail
for model in resnet18 mobilenetv2
do
  build/gpu/cifar10 --model="$model" --device=cuda --data="$DATA" \
    --batch_size=128 --epochs=20 --lr=0.1 --momentum=0.9 --weight_decay=0.0005 \
    --seed=42 --save="$OUT/checkpoints/$model" --indices="$OUT/indices/$model" \
    | tee "$OUT/$model.train"
done
python example/cifar10/summarize.py "$OUT" --seed 42
```

- 输入为 NCHW、FP32。训练集每轮洗牌，四周补零 4 像素，随机裁剪 32×32，随机水平翻转。均值为 (0.4914, 0.4822, 0.4465)，标准差为 (0.2470, 0.2435, 0.2616)。测试只做归一化。
- ResNet-18 从步幅 1 的 3×3 卷积开始，四个阶段各两个残差块，通道数为 64、128、256、512。跨阶段由步幅 2 的 1×1 卷积加 BN 投影。
- MobileNetV2 宽度倍率为 1。首层步幅为 1，七个阶段输出 16、24、32、64、96、160、320 通道，首块步幅依次为 1、1、2、2、1、2、1。扩张层和深度卷积之后使用 BN、ReLU6，投影保持线性。最后映射到 1,280 通道。两套网络都使用全局平均池化和 10 类线性分类头。
- 优化器在一次遍历中完成 L2 衰减、动量与参数更新。按轮余弦调度，以 0 为首轮序号。训练日志记录每轮平均损失、实际计时步数、耗时、吞吐和 CUDA 池峰值。CPU 路径的显存项无意义。评估记录样本加权交叉熵和百分比 Top-1。
- `epochs.csv` 和 `curves.json` 来自逐轮日志。汇总脚本检查完整增强训练的批次数和测试集覆盖情况。默认使用单卡日志。双卡日志用 `--ranks 2`，`--batch` 始终表示全局批量。

## 保存、恢复与数值校验

检查点按轮以临时文件写完后改名。每个 rank 的文件含参数、BN 均值和方差、动量、已完成轮数、全局步数、调度参数以及洗牌和增强的随机数状态。恢复时沿用模型、全局批量、训练轮数、数据、增强和优化器配置。要在第 10 轮暂停计划 20 轮的训练，可加 `--stop_after_epoch=10`，再次运行时去掉它并加 `--resume=原检查点目录`。

```bash
build/gpu/cifar10 --device=cuda --data="$DATA" --model=resnet18 \
  --eval_only --resume="$OUT/checkpoints/resnet18"
python example/cifar10/check_resume.py --device cuda --binary build/gpu/cifar10 --data "$DATA"
```

独立对照需要 Python 3.11+、PyTorch 和 NumPy。建议两端使用相同版本的 cuDNN。Linux 上若 PyTorch 使用 NVIDIA 的 pip 包，可先在当前 shell 设置下列库路径。运行时先核对目录存在及实际加载版本。

```bash
DNN_LIB=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/nvidia/cudnn/lib")')
test -f "$DNN_LIB/libcudnn.so.9" && export LD_LIBRARY_PATH="$DNN_LIB:$LD_LIBRARY_PATH"
ldd build/gpu/cifar10 | grep cudnn
python -c 'import torch; print(torch.__version__, torch.backends.cudnn.version())'
```

下面的命令用同一组权重、实际输入、增强结果、标签和学习率，连续独立更新 60 步。每次使用新的输出目录。完整导出包含每步梯度和更新后状态，ResNet-18 的 60 步需约 8 GiB 空间。另可用 20 轮、每轮 3 步检查学习率变化。

```bash
export INFINITRAIN_CUDNN_DETERMINISTIC=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
for model in resnet18 mobilenetv2
do
  build/gpu/cifar10 --device=cuda --model="$model" --data="$DATA" \
    --epochs=1 --steps=60 --eval_batches=1 --dump="$OUT/check/$model"
  python example/cifar10/reference.py "$OUT/check/$model/rank0" --device cuda --deterministic
done
```

`graph.txt` 来自实际 C++ 网络。首步比较 logits、loss、各参数梯度、更新后参数及 BN 缓冲区。随后每步比较独立演进的损失。评估时加载相同的最终参数和 BN 缓冲区，单独测试推理路径。`precision.csv` 给出最大和平均绝对误差、P50、P99、相对二范数及是否达标。相对二范数为差值二范数除以参考二范数加 1e-12。整体梯度误差单列输出，各张量判据保持独立。任一超差返回非零。使用 `--trace_layers` 可附加首步逐层输出，对照程序会写出 `layers.csv`。

在 Mac 上可给 CPU 对照程序加 `--cpu-im2col` 以匹配矩阵展开卷积路径。该开关显式禁用 PyTorch 的 NNPACK 和 MKLDNN 卷积。保留未加开关的结果以观察默认后端差异。接近零的偏置梯度也要单独检查。

## 性能与双卡

```bash
python example/cifar10/benchmark.py --binary build/gpu/cifar10 --device cuda \
  --data "$DATA" --warmup 10 --steps 30 --output "$OUT/throughput.csv"
python example/cifar10/compare_runs.py --device cuda --data "$DATA" \
  --before /path/to/previous/cifar10 --after build/gpu/cifar10 --out "$OUT/ablation.csv"
```

基准脚本固定相同的设备端批次、初始权重、FP32 和优化器，默认批量 32、64、128、256，计时包含前向、反向、清梯度和优化器。两端在计时边界同步。对照脚本交替运行两个版本，包含真实样本选择、增强和传输，报告各自的中位吞吐。显存池高水位与 PyTorch 分配器统计口径有差异。运行时记录确定性设置，避免混用不同条件的计时。

### CUDA Graph

训练命令增加 `--cuda_graph` 即可启用。默认关闭。这个选项适合调度开销占比较大的小批量训练。每轮单卡先执行一次普通更新，双卡先执行两次，留出记录梯度就绪顺序和重建分桶的时间。随后录制并回放完整的前向、反向、DDP 梯度通信、SGD 和损失累加。后续每步将新图像和标签复制到固定地址再回放。学习率按值录入，每轮重新录制。普通训练默认计入录制时间。每轮单卡至少两步，双卡至少三步。回放无法与逐步导出或单独推理一起使用。

```bash
python example/cifar10/check_resume.py --device cuda --binary build/gpu/cifar10 \
  --data "$DATA" --batch 32 --cuda-graph
python example/cifar10/benchmark.py --binary build/gpu/cifar10 --device cuda \
  --data "$DATA" --warmup 10 --steps 40 --repeat 3 --batches 32 128 \
  --cuda-graph --output "$OUT/graph.csv"
python example/cifar10/compare_runs.py --device cuda --data "$DATA" \
  --before build/gpu/cifar10 --after build/gpu/cifar10 --after-graph \
  --batch 32 --warmup 10 --steps 50 --repeats 3 --out "$OUT/pipeline.csv"
python example/cifar10/summarize.py "$OUT/graph.csv"
```

恢复测试使用确定性卷积，比较连续普通训练、连续回放训练和分两次启动的回放训练，逐步核对学习率、损失、评估结果、采样顺序和完整检查点。固定批次基准里的 `--cuda-graph` 至少预热三步，单卡同时启用 PyTorch 和 InfiniTrain 的回放，双卡只测 InfiniTrain。端到端对照里的 `--after-graph` 只对后一个程序启用回放。预热设为 0 可计入首次录制成本。图分配器峰值 `graph_peak_mib` 与常规内存池峰值分别统计，二者的峰值可能出现在不同时刻。双卡基准的图分配器峰值取两个 rank 的较大值。

### 同机双卡

用 `verify_ddp.py` 依次验证两套模型。输出目录必须是新目录。脚本核实两张卡的 UUID，校验各 rank 的数据与同步梯度、更新后的权重和动量。随后运行两轮各五步的确定性恢复测试，每轮在 rank 0 评估全部 10,000 张测试图片，比较每个 rank 的采样索引和检查点。短程训练的准确率只用于核对恢复行为。最后按相同全局批量测普通单卡和双卡各三次，预热 10 步、计时 40 步，生成 `scaling.csv`。在其他型号的双卡上运行时去掉 `--require-5090`。

```bash
CUDA_VISIBLE_DEVICES=0,1 python example/cifar10/verify_ddp.py --require-5090 \
  --launcher build/gpu/infini_run --binary build/gpu/cifar10 --data "$DATA" \
  --batch 128 --output "$OUT/ddp-suite"
CUDA_VISIBLE_DEVICES=0,1 python example/cifar10/verify_ddp.py --require-5090 \
  --launcher build/gpu/infini_run --binary build/gpu/cifar10 --data "$DATA" \
  --batch 128 --cuda-graph --output "$OUT/ddp-graph"
```

第二条命令先用普通执行导出首步梯度，再对照回放与普通训练的逐步结果和完整检查点。吞吐对照两侧均启用回放。比较 `scaling.csv` 时请核对 `cuda_graph` 和全局批量。固定批次不计取样和录图开销，完整训练耗时需另测。

若需计入每步的取样、增强和传输，用同一份可执行文件交替运行单卡与双卡。下面每次预热 10 步，计时 200 步。去掉 `--cuda-graph` 即可在两侧都关闭回放。CSV 中 `ranks` 标明实际进程数。

```bash
CUDA_VISIBLE_DEVICES=0,1 python example/cifar10/compare_runs.py --device cuda \
  --before build/gpu/cifar10 --after build/gpu/cifar10 --data "$DATA" \
  --ddp-launcher build/gpu/infini_run --cuda-graph --batch 128 \
  --warmup 10 --steps 200 --repeats 3 --out "$OUT/scaling-pipeline.csv"
```

如 RTX 5090 在首次 AllReduce 时出现 `enqueue.cc:1500 ... invalid argument`，可先用两个独立进程测试 NCCL 求和，再检查实际加载的动态库。在 CUDA 12.8 的一套环境中，NCCL 2.25.1 可复现这一错误，在独立目录加载 2.27.5 后通信通过。下面的设置仅作用于当前 shell 及其子进程。

```bash
python -m pip install --no-deps --target "$OUT/nccl" nvidia-nccl-cu12==2.27.5
export LD_LIBRARY_PATH="$OUT/nccl/nvidia/nccl/lib:${LD_LIBRARY_PATH:-}"
ldd build/gpu/cifar10 | grep nccl
```

也可单独启动双卡训练或检查一批梯度。

```bash
export CUDA_VISIBLE_DEVICES=0,1
build/gpu/infini_run --nproc_per_node=2 build/gpu/cifar10 \
  --device=cuda --model=resnet18 --data="$DATA" --batch_size=128 \
  --save="$OUT/ddp/checkpoints" --indices="$OUT/ddp/indices"
python example/cifar10/check_ddp.py --launcher build/gpu/infini_run \
  --binary build/gpu/cifar10 --model resnet18 --data "$DATA" --output "$OUT/ddp-check"
```

全局批量均分，同一洗牌序列按 rank 交错分片。DDP 使用框架的分桶同步梯度，BN 统计保留在各 rank，rank 0 使用本地统计评估整个测试集。验证脚本检查索引互斥、输入逐值相等、所有梯度键齐全，并让单卡分别重放两个 rank 的样本，比较各 rank 的同步梯度与两个本地梯度的平均值。最大绝对误差阈值为 1e-5。给基准脚本加 `--ranks 2 --launcher build/gpu/infini_run` 可在相同全局批量下测双卡吞吐。
