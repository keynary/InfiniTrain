#pragma once
#include <memory>
#include <vector>

#include "infini_train/include/nn/modules/module.h"
namespace infini_train {
class Tensor;
}
namespace infini_train::nn {
// FP32 uses NCHW. CUDA FP16/BF16 training uses dense NHWC activations,
// FP32 master parameters and FP32 running statistics. The global average
// converts back to FP32 for the classification head.
class Conv2d : public CloneableModule<Conv2d> {
 public:
  Conv2d(int in_channels, int out_channels, int kernel_size, int stride = 1,
         int padding = 0, int groups = 1, bool bias = true);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>>& inputs) override;

 private:
  int stride_, padding_, groups_;
};
class BatchNorm2d : public CloneableModule<BatchNorm2d> {
 public:
  explicit BatchNorm2d(int channels, double eps = 1e-5, float momentum = 0.1f);
  // Only applies to reduced-precision training.
  void FuseTrainingReLU(bool clipped);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>>& inputs) override;

 private:
  double eps_;
  float momentum_, activation_limit_ = 0.f;
};
class MaxPool2d : public CloneableModule<MaxPool2d> {
 public:
  explicit MaxPool2d(int kernel_size, int stride = 0, int padding = 0);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>>& inputs) override;

 private:
  int kernel_, stride_, padding_;
};
class AdaptiveAvgPool2d : public CloneableModule<AdaptiveAvgPool2d> {
 public:
  explicit AdaptiveAvgPool2d(int output_size = 1);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>>& inputs) override;
};
class ReLU : public CloneableModule<ReLU> {
 public:
  ReLU();
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>>& inputs) override;
};
class ReLU6 : public CloneableModule<ReLU6> {
 public:
  ReLU6();
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>>& inputs) override;
};
class Flatten : public CloneableModule<Flatten> {
 public:
  Flatten();
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>>& inputs) override;
};
}  // namespace infini_train::nn
