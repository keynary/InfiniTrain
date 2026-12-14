#pragma once
#include <cstdint>
namespace infini_train {
class Tensor;
}
namespace infini_train::vision {
enum class Op : uint8_t {
  kConv,
  kBatchNorm,
  kMaxPool,
  kGlobalAverage,
  kRelu,
  kRelu6
};
// All dense tensors are FP32 NCHW. Filters are OIHW per group.
// The autograd boundary owns all storage, including saved batch statistics.
struct Spec {
  Op op;
  int kernel = 1, stride = 1, padding = 0, groups = 1;
  bool training = true;
  double eps = 1e-5;
  float momentum = 0.1f;
};
struct Call {
  Spec spec;
  Tensor *x, *y;
  Tensor *weight = nullptr, *bias = nullptr;
  Tensor *running_mean = nullptr, *running_var = nullptr;
  Tensor *mean = nullptr, *inv_std = nullptr;
  Tensor *dy = nullptr, *dx = nullptr, *dw = nullptr, *db = nullptr;
};
}  // namespace infini_train::vision
