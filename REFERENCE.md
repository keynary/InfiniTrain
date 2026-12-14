# CIFAR-10 视觉训练的参考与实现说明

- [视觉赛道任务说明](https://gxtctab8no8.feishu.cn/wiki/KKkFw60JfiP9NokIuiScjxaFnsd)规定了训练框架、模型与对照目标。代码基于 InfiniTensor/InfiniTrain 的 C++ 框架和已有的自动微分、线性层、交叉熵及分布式组件。
- 数据来自多伦多大学的 [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)。代码仓库不包含数据、训练权重或参赛队伍的其他实现。
- 模型结构参考 [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) 和 [MobileNetV2](https://arxiv.org/abs/1801.04381)，输入端与降采样针对 32×32 图像调整。
- CPU 卷积在 macOS 上使用 Accelerate BLAS，其余平台使用 Eigen。GPU 版使用 CUDA、cuBLAS 和 [cuDNN](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/cudnn-cnn-library.html)。CUDA 分布式通信由框架调用 NCCL。
- 确定性深度卷积的滤波器梯度归约参考了 [PyTorch 的 CUDA 深度卷积实现](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/DepthwiseConv2d.cu)中按图像分配 warp 的思路，在本框架上实现了 3×3、填充 1 的 FP32 专用路径。其他形状使用 cuDNN。
- PyTorch 仅用于独立验证和基准测试。训练二进制的前向、反向、优化器和检查点写入均在 C++ 进程内完成。
- 本任务分支由 OpenAI Codex 协助编写、调试和测试。提交比赛前需由参赛者自行审阅，准确说明实际分工和 AI 使用范围。
