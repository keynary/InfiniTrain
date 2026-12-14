// CUDA training path for dense channels-last activations.
#ifdef INFINITRAIN_CUDNN
#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/vision.h"

namespace infini_train::vision {
namespace {
constexpr int kBlock = 256;
template <class T>
T* Data(Tensor* x) {
  return x ? static_cast<T*>(x->DataPtr()) : nullptr;
}
cudaStream_t Stream(Device device) {
  return dynamic_cast<core::cuda::CudaStream*>(
             core::GetDeviceGuardImpl(device.type())->GetStream(device))
      ->cuda_stream();
}

template <class T>
__global__ void PackRGB(int pixels, int area, const float* x, T* out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < pixels) {
    int j = (i / area) * (3 * area) + i % area;
#pragma unroll
    for (int k = 0; k < 3; k++) out[3 * i + k] = T(x[j + k * area]);
  }
}
void Input(Tensor* x, Tensor* out) {
  CHECK(x->Dtype() == DataType::kFLOAT32 && x->Dims().size() == 4 &&
        x->Dims()[1] == 3 && x->Dims()[2] > 0 && x->Dims()[3] > 0 &&
        x->NumElements() == out->NumElements() && x->IsContiguous() &&
        out->IsContiguous() && x->GetDevice() == out->GetDevice() &&
        !x->requires_grad());
  auto stream = Stream(x->GetDevice());
  int n = x->NumElements() / 3, area = x->Dims()[2] * x->Dims()[3];
  if (out->Dtype() == DataType::kFLOAT16)
    PackRGB<<<(n + 255) / 256, 256, 0, stream>>>(n, area, Data<float>(x),
                                                 Data<__half>(out));
  else {
    CHECK(out->Dtype() == DataType::kBFLOAT16);
    PackRGB<<<(n + 255) / 256, 256, 0, stream>>>(n, area, Data<float>(x),
                                                 Data<__nv_bfloat16>(out));
  }
  CUDA_CHECK(cudaGetLastError());
}

// Convert FP32 OIHW master weights to OHWI once per update. The same
// allocation is saved for the input gradient. Return dW in master layout.
template <class T, bool Backward>
__global__ void Filter(int n, int ci, int area, float* master, T* packed) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    int j = area == 1
                ? i
                : ((i / ci / area) * ci + i % ci) * area + (i / ci) % area;
    if constexpr (Backward)
      master[j] = float(packed[i]);
    else
      packed[i] = T(master[j]);
  }
}
template <class T>
void Conv(Call a, cudaStream_t stream) {
  int count = a.weight->NumElements(), ci = a.weight->Dims()[1],
      area = a.spec.kernel * a.spec.kernel;
  auto* master = a.weight;
  auto* grad = a.dw;
  std::unique_ptr<Tensor> tmp;
  a.weight = a.packed;
  if (!a.dy)
    Filter<T, false><<<(count + 255) / 256, 256, 0, stream>>>(
        count, ci, area, Data<float>(master), Data<T>(a.packed));
  else if (grad) {
    tmp = std::make_unique<Tensor>(a.packed->Dims(), a.x->Dtype(),
                                   a.x->GetDevice());
    a.dw = tmp.get();
  }
  Dispatcher::Instance().Call<void>(
      {Device::DeviceType::kCUDA, a.dy ? "VisionBackward" : "VisionForward"},
      &a);
  if (grad)
    Filter<T, true><<<(count + 255) / 256, 256, 0, stream>>>(
        count, ci, area, Data<float>(grad), Data<T>(a.dw));
}

template <class T, int N>
struct alignas(sizeof(T) * N) Pack {
  T v[N];
};

template <class T>
struct Norm {
  const T *x, *dy, *activated;
  T* dst;
  const float *gamma, *beta;
  float *rm, *rv, *mean, *inv, *dg, *db;
  float2* tmp;
  int rows, channels;
  float eps, momentum, cap;
};

// Tile contiguous groups of channels and reduce over N*H*W. Each block
// writes a distinct partial. Keep all sums and running buffers in FP32.
template <class T, int N, bool Backward>
__global__ void Moments(Norm<T> a) {
  using V = Pack<T, N>;
  __shared__ float sx[N][kBlock], sy[N][kBlock];
  int tid = threadIdx.y * blockDim.x + threadIdx.x;
  int c = (blockIdx.x * blockDim.x + threadIdx.x) * N;
  float sum[N] = {}, dot[N] = {};
  int begin = blockIdx.y * kBlock;
  if (c < a.channels) {
    // Accumulate around a fixed channel sample to keep nearly constant
    // feature maps from losing all variance to cancellation.
    float center[N];
#pragma unroll
    for (int j = 0; j < N; ++j)
      center[j] = Backward ? a.mean[c + j] : float(a.x[c + j]);
    for (int row = begin + threadIdx.y; row < min(begin + kBlock, a.rows);
         row += blockDim.y) {
      int i = row * a.channels + c;
      V x = *reinterpret_cast<const V*>(a.x + i), g{}, y{};
      if constexpr (Backward) {
        g = *reinterpret_cast<const V*>(a.dy + i);
        if (a.activated) y = *reinterpret_cast<const V*>(a.activated + i);
      }
#pragma unroll
      for (int j = 0; j < N; ++j) {
        float z = float(x.v[j]) - center[j];
        float u = z;
        if constexpr (Backward) {
          u = float(g.v[j]);
          if (a.activated && !(float(y.v[j]) > 0 && float(y.v[j]) < a.cap))
            u = 0;
        }
        sum[j] += u;
        dot[j] = fmaf(u, z, dot[j]);
      }
    }
  }
#pragma unroll
  for (int j = 0; j < N; ++j) {
    sx[j][tid] = sum[j];
    sy[j][tid] = dot[j];
  }
  __syncthreads();
  for (int step = kBlock / 2; step >= int(blockDim.x); step /= 2) {
    if (tid < step) {
#pragma unroll
      for (int j = 0; j < N; ++j) {
        sx[j][tid] += sx[j][tid + step];
        sy[j][tid] += sy[j][tid + step];
      }
    }
    __syncthreads();
  }
  if (threadIdx.y == 0 && c < a.channels) {
#pragma unroll
    for (int j = 0; j < N; ++j)
      a.tmp[blockIdx.y * a.channels + c + j] =
          make_float2(sx[j][tid], sy[j][tid]);
  }
}

template <class T, bool Backward>
__global__ void Finish(Norm<T> a, int tiles) {
  int c = blockIdx.x, lane = threadIdx.x;
  float sum = 0, dot = 0;
  for (int r = lane; r < tiles; r += 32) {
    auto v = a.tmp[r * a.channels + c];
    sum += v.x;
    dot += v.y;
  }
  for (int i = 16; i; i /= 2) {
    sum += __shfl_down_sync(0xffffffff, sum, i);
    dot += __shfl_down_sync(0xffffffff, dot, i);
  }
  if (lane) return;
  if constexpr (Backward) {
    a.db[c] = sum;
    a.dg[c] = dot * a.inv[c];
  } else {
    float mean = sum / a.rows;
    float var = fmaxf(0.f, fmaf(-mean, mean, dot / a.rows));
    mean += float(a.x[c]);
    a.mean[c] = mean;
    a.inv[c] = rsqrtf(var + a.eps);
    a.rm[c] += a.momentum * (mean - a.rm[c]);
    a.rv[c] += a.momentum * (var * a.rows / (a.rows - 1) - a.rv[c]);
  }
}

template <class T, int N, bool Backward>
__global__ void Normalize(Norm<T> a) {
  using V = Pack<T, N>;
  int i = (blockIdx.x * blockDim.x + threadIdx.x) * N;
  if (i >= a.rows * a.channels) return;
  int c = i % a.channels;
  V x = *reinterpret_cast<const V*>(a.x + i), g{}, y{}, out;
  if constexpr (Backward) {
    g = *reinterpret_cast<const V*>(a.dy + i);
    if (a.activated) y = *reinterpret_cast<const V*>(a.activated + i);
  }
#pragma unroll
  for (int j = 0; j < N; ++j) {
    int k = c + j;
    float z = (float(x.v[j]) - a.mean[k]) * a.inv[k];
    if constexpr (Backward) {
      float u = float(g.v[j]);
      if (a.activated && !(float(y.v[j]) > 0 && float(y.v[j]) < a.cap)) u = 0;
      out.v[j] =
          T(a.gamma[k] * a.inv[k] * (u - (a.db[k] + z * a.dg[k]) / a.rows));
    } else {
      float v = fmaf(z, a.gamma[k], a.beta[k]);
      if (a.cap > 0 && !isnan(v)) v = fminf(a.cap, fmaxf(0.f, v));
      out.v[j] = T(v);
    }
  }
  *reinterpret_cast<V*>(a.dst + i) = out;
}

template <class T, int N, bool Backward>
void BN(Call& a, cudaStream_t stream) {
  int c = a.x->Dims()[3], m = a.x->NumElements() / c,
      tiles = (m + kBlock - 1) / kBlock;
  auto alloc = [&](size_t bytes) {
    void* p = nullptr;
    CUDA_CHECK(cudaMallocAsync(&p, bytes, stream));
    return p;
  };
  auto* scratch =
      static_cast<float2*>(alloc((size_t(tiles) + 1) * c * sizeof(float2)));
  auto* aux = reinterpret_cast<float*>(scratch + tiles * c);
  Norm<T> b{Data<T>(a.x),
            Data<T>(a.dy),
            Backward ? Data<T>(a.y) : nullptr,
            Data<T>(Backward ? a.dx : a.y),
            Data<float>(a.weight),
            Data<float>(a.bias),
            Data<float>(a.running_mean),
            Data<float>(a.running_var),
            Data<float>(a.mean),
            Data<float>(a.inv_std),
            a.dw ? Data<float>(a.dw) : aux,
            a.db ? Data<float>(a.db) : aux + c,
            scratch,
            m,
            c,
            float(a.spec.eps),
            a.spec.momentum,
            a.spec.activation_limit};
  int cols = std::min(32, c / N);
  while (cols & (cols - 1)) cols &= cols - 1;
  Moments<T, N, Backward><<<dim3((c / N + cols - 1) / cols, tiles),
                            dim3(cols, kBlock / cols), 0, stream>>>(b);
  Finish<T, Backward><<<c, 32, 0, stream>>>(b, tiles);
  if (b.dst)
    Normalize<T, N, Backward><<<(m * c / N + 255) / 256, 256, 0, stream>>>(b);
  CUDA_CHECK(cudaFreeAsync(scratch, stream));
}
template <class T>
__global__ void Average(int batch, int channels, int area, const T* x,
                        const float* dy, T* dx, float* y) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= batch * channels) return;
  int pos = (i / channels) * area * channels + i % channels;
  if (dy) {
    T v = T(dy[i] / area);
    for (int j = 0; j < area; j++) dx[pos + j * channels] = v;
  } else {
    float sum = 0;
    for (int j = 0; j < area; j++) sum += float(x[pos + j * channels]);
    y[i] = sum / area;
  }
}
template <class T>
__global__ void Relu(int n, float cap, const T* x, const T* dy, T* out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float v = float(x[i]);
    out[i] = dy ? (v > 0 && v < cap ? dy[i] : T(0.f))
                : T(isnan(v) ? v : fminf(cap, fmaxf(0.f, v)));
  }
}
template <class T>
void Run(Call& a, cudaStream_t stream) {
  const auto& d = a.x->Dims();
  int n = a.x->NumElements();
  if (a.spec.op == Op::kConv)
    Conv<T>(a, stream);
  else if (a.spec.op == Op::kBatchNorm) {
    const auto aligned = [](Tensor* t) {
      return !t ||
             reinterpret_cast<uintptr_t>(t->DataPtr()) % alignof(Pack<T, 4>) ==
                 0;
    };
    if (d[3] % 4 == 0 && aligned(a.x) && aligned(a.y) && aligned(a.dx) &&
        aligned(a.dy)) {
      if (a.dy)
        BN<T, 4, true>(a, stream);
      else
        BN<T, 4, false>(a, stream);
    } else {
      if (a.dy)
        BN<T, 1, true>(a, stream);
      else
        BN<T, 1, false>(a, stream);
    }
  } else if (a.spec.op == Op::kGlobalAverage) {
    Average<<<(d[0] * d[3] + 255) / 256, 256, 0, stream>>>(
        d[0], d[3], d[1] * d[2], Data<T>(a.x), Data<float>(a.dy), Data<T>(a.dx),
        Data<float>(a.y));
  } else {
    CHECK(a.spec.op == Op::kRelu || a.spec.op == Op::kRelu6);
    float cap =
        a.spec.op == Op::kRelu6 ? 6.f : std::numeric_limits<float>::infinity();
    Relu<<<(n + 255) / 256, 256, 0, stream>>>(
        n, cap, Data<T>(a.x), Data<T>(a.dy), Data<T>(a.dy ? a.dx : a.y));
  }
}
void Mixed(Call* a) {
  auto dev = a->x->GetDevice();
  core::DeviceGuard guard(dev);
  CHECK_LE(a->x->NumElements(), std::numeric_limits<int>::max());
  if (a->x->Dtype() == DataType::kFLOAT16)
    Run<__half>(*a, Stream(dev));
  else
    Run<__nv_bfloat16>(*a, Stream(dev));
  CUDA_CHECK(cudaGetLastError());
}
REGISTER_KERNEL(Device::DeviceType::kCUDA, VisionAMP, Mixed)
REGISTER_KERNEL(Device::DeviceType::kCUDA, VisionInput, Input)
}  // namespace
}  // namespace infini_train::vision
#endif
