#include <cstddef>

#include <cuda_runtime.h>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
namespace infini_train::kernels::cuda {
namespace {
__global__ void Update(size_t n, float* p, const float* g, float* v, float lr,
                       float momentum, float decay) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    // Round the scaled velocity before adding the regularized gradient.
    float u = __fmul_rn(momentum, v[i]) + fmaf(decay, p[i], g[i]);
    v[i] = u;
    p[i] -= lr * u;
  }
}
void MomentumUpdate(Tensor* param, Tensor* grad, Tensor* velocity, float lr,
                    float momentum, float decay) {
  auto device = param->GetDevice();
  auto stream = dynamic_cast<core::cuda::CudaStream*>(
                    core::GetDeviceGuardImpl(device.type())->GetStream(device))
                    ->cuda_stream();
  const auto n = param->NumElements();
  if (!n) return;
  Update<<<(n + 255) / 256, 256, 0, stream>>>(
      n, static_cast<float*>(param->DataPtr()),
      static_cast<const float*>(grad->DataPtr()),
      static_cast<float*>(velocity->DataPtr()), lr, momentum, decay);
  CUDA_CHECK(cudaGetLastError());
}
REGISTER_KERNEL(Device::DeviceType::kCUDA, MomentumUpdate, MomentumUpdate)
}  // namespace
}  // namespace infini_train::kernels::cuda
