#include <cstddef>
#include <initializer_list>
#include <limits>
#include <memory>

#include <cuda_runtime.h>

#include "glog/logging.h"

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

// Kernel arguments are copied into the CUDA graph, so the optimizer never
// needs a host readback or a host-to-device pointer-table transfer on replay.
constexpr int kGroup = 64, kChunk = 2048;
struct Slice {
  float *p, *g, *v;
  int n, first;
};
struct Group {
  Slice item[kGroup];
  int count;
};

// The scan must finish for all parameters before any update is allowed.
// DDP has already averaged gradients in FP32, so overflow is rank-consistent.
template <bool Scan>
__global__ void ScaledStep(Group group, const float* scale, float* counters,
                           float lr, float momentum, float decay) {
  if constexpr (!Scan)
    if (counters[2] != 0.f) return;
  int block = blockIdx.x, lo = 0, hi = group.count;
  while (lo + 1 < hi) {
    int mid = (lo + hi) / 2;
    if (group.item[mid].first <= block)
      lo = mid;
    else
      hi = mid;
  }
  Slice s = group.item[lo];
  int base = (block - s.first) * kChunk;
  bool bad = false;
  float inv = 1.f / *scale;
#pragma unroll
  for (int j = 0; j < kChunk; j += 256) {
    int i = base + threadIdx.x + j;
    if (i < s.n) {
      if constexpr (Scan) {
        float g = s.g[i] * inv;
        bad |= !isfinite(g);
        s.g[i] = g;
      } else {
        float p = s.p[i];
        float u = __fmul_rn(momentum, s.v[i]) + fmaf(decay, p, s.g[i]);
        s.v[i] = u;
        s.p[i] = p - lr * u;
      }
    }
  }
  if constexpr (Scan) {
    if (__syncthreads_or(bad) && threadIdx.x == 0)
      atomicExch(counters + 2, 1.f);
  }
}

__global__ void AdjustScale(float* scale, float* counters, int interval) {
  if (counters[2] != 0.f) {
    *scale = fmaxf(*scale * 0.5f, 0x1p-126f);
    counters[0] = 0;
    counters[1] += 1.f;
    counters[2] = 0;
  } else if (++counters[0] >= interval) {
    if (isfinite(*scale * 2.f)) *scale *= 2.f;
    counters[0] = 0;
  }
}

void ScaledMomentum(std::shared_ptr<Tensor>* params,
                    std::shared_ptr<Tensor>* velocities, size_t count,
                    Tensor* scale, Tensor* tracking, int interval, float lr,
                    float momentum, float decay) {
  auto dev = scale->GetDevice();
  auto stream = dynamic_cast<core::cuda::CudaStream*>(
                    core::GetDeviceGuardImpl(dev.type())->GetStream(dev))
                    ->cuda_stream();
  auto* factor = static_cast<float*>(scale->DataPtr());
  auto* state = static_cast<float*>(tracking->DataPtr());
  for (bool scan : {true, false}) {
    for (size_t base = 0; base < count; base += kGroup) {
      Group group{};
      int blocks = 0;
      for (size_t i = base; i < count && i < base + kGroup; ++i) {
        auto& p = params[i];
        CHECK_LE(p->NumElements(), std::numeric_limits<int>::max() - kChunk);
        int n = p->NumElements();
        if (!n) continue;
        group.item[group.count++] = {
            static_cast<float*>(p->DataPtr()),
            static_cast<float*>(p->grad()->DataPtr()),
            static_cast<float*>(velocities[i]->DataPtr()), n, blocks};
        blocks += (n + kChunk - 1) / kChunk;
      }
      if (!blocks) continue;
      if (scan)
        ScaledStep<true><<<blocks, 256, 0, stream>>>(group, factor, state, lr,
                                                     momentum, decay);
      else
        ScaledStep<false><<<blocks, 256, 0, stream>>>(group, factor, state, lr,
                                                      momentum, decay);
    }
  }
  AdjustScale<<<1, 1, 0, stream>>>(factor, state, interval);
  CUDA_CHECK(cudaGetLastError());
}
REGISTER_KERNEL(Device::DeviceType::kCUDA, ScaledMomentum, ScaledMomentum)
}  // namespace
}  // namespace infini_train::kernels::cuda
