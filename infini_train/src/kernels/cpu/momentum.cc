#include <cstddef>

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
namespace infini_train::kernels::cpu {
namespace {
void MomentumUpdate(Tensor* param, Tensor* grad, Tensor* velocity, float lr,
                    float momentum, float decay) {
  auto* p = static_cast<float*>(param->DataPtr());
  auto* v = static_cast<float*>(velocity->DataPtr());
  const auto* g = static_cast<const float*>(grad->DataPtr());
  const size_t n = param->NumElements();
  for (size_t i = 0; i < n; ++i) {
    v[i] = momentum * v[i] + (g[i] + decay * p[i]);
    p[i] -= lr * v[i];
  }
}
REGISTER_KERNEL(Device::DeviceType::kCPU, MomentumUpdate, MomentumUpdate)
}  // namespace
}  // namespace infini_train::kernels::cpu
