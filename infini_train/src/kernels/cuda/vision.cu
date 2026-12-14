#ifdef INFINITRAIN_CUDNN
#include "infini_train/src/kernels/vision.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <ostream>
#include <string_view>
#include <vector>

#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

#include <cudnn.h>

namespace infini_train::vision {
namespace {
constexpr float kOne = 1.f, kZero = 0.f;
constexpr int kThreads = 256;
float* Ptr(Tensor* t) {
  return t ? static_cast<float*>(t->DataPtr()) : nullptr;
}
void Check(cudnnStatus_t status) {
  CHECK_EQ(status, CUDNN_STATUS_SUCCESS) << cudnnGetErrorString(status);
}
struct Handle {
  cudnnHandle_t value;
  Handle() { Check(cudnnCreate(&value)); }
  ~Handle() { cudnnDestroy(value); }
};
cudnnDataType_t Type(Tensor* t) {
  switch (t->Dtype()) {
    case DataType::kBFLOAT16:
      return CUDNN_DATA_BFLOAT16;
    case DataType::kFLOAT16:
      return CUDNN_DATA_HALF;
    default:
      return CUDNN_DATA_FLOAT;
  }
}
struct TensorDesc {
  cudnnTensorDescriptor_t desc;
  TensorDesc(int n, int c, int h, int w) {
    Check(cudnnCreateTensorDescriptor(&desc));
    Check(cudnnSetTensor4dDescriptor(desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
                                     n, c, h, w));
  }
  explicit TensorDesc(Tensor* t) {
    const auto& d = t->Dims();
    bool mixed = Type(t) != CUDNN_DATA_FLOAT;
    Check(cudnnCreateTensorDescriptor(&desc));
    Check(cudnnSetTensor4dDescriptor(
        desc, mixed ? CUDNN_TENSOR_NHWC : CUDNN_TENSOR_NCHW, Type(t), d[0],
        d[mixed ? 3 : 1], d[mixed ? 1 : 2], d[mixed ? 2 : 3]));
  }
  ~TensorDesc() { cudnnDestroyTensorDescriptor(desc); }
  operator cudnnTensorDescriptor_t() const { return desc; }
};

bool Deterministic() {
  static const bool deterministic = [] {
    const auto* value = std::getenv("INFINITRAIN_CUDNN_DETERMINISTIC");
    return value && std::string_view(value) == "1";
  }();
  return deterministic;
}

template <typename Perf>
Perf Pick(Perf* options, int count, bool mixed,
          size_t max_bytes = 256u * 1024 * 1024) {
  for (int i = 0; i < count; ++i) {
    const auto& p = options[i];
    if (Deterministic() && p.determinism != CUDNN_DETERMINISTIC) continue;
    if (p.status == CUDNN_STATUS_SUCCESS && p.memory <= max_bytes &&
        (mixed || p.mathType == CUDNN_FMA_MATH))
      return p;
  }
  LOG(FATAL) << "No convolution algorithm within workspace limit";
  return {};
}
struct Plan {
  TensorDesc x, y, b;
  cudnnFilterDescriptor_t w;
  cudnnConvolutionDescriptor_t conv;
  cudnnConvolutionFwdAlgoPerf_t fwd{};
  cudnnConvolutionBwdFilterAlgoPerf_t filter{};
  cudnnConvolutionBwdDataAlgoPerf_t data{};
  bool have_backward = false;
  bool mixed;
  bool rgb;
  Plan(cudnnHandle_t handle, Call& a, Tensor* out)
      : x(a.x),
        y(out),
        b(1, out->Dims()[Type(a.x) == CUDNN_DATA_FLOAT ? 1 : 3], 1, 1),
        mixed(Type(a.x) != CUDNN_DATA_FLOAT),
        rgb(Type(a.x) == CUDNN_DATA_HALF && a.x->Dims()[3] == 3) {
    auto s = a.spec;
    Check(cudnnCreateFilterDescriptor(&w));
    Check(cudnnSetFilter4dDescriptor(
        w, Type(a.x), mixed ? CUDNN_TENSOR_NHWC : CUDNN_TENSOR_NCHW,
        out->Dims()[mixed ? 3 : 1], a.x->Dims()[mixed ? 3 : 1] / s.groups,
        s.kernel, s.kernel));
    Check(cudnnCreateConvolutionDescriptor(&conv));
    Check(cudnnSetConvolution2dDescriptor(
        conv, s.padding, s.padding, s.stride, s.stride, 1, 1,
        CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
    Check(cudnnSetConvolutionGroupCount(conv, s.groups));
    Check(cudnnSetConvolutionMathType(
        conv, mixed ? CUDNN_TENSOR_OP_MATH : CUDNN_FMA_MATH));
    int count = 0;
    cudnnConvolutionFwdAlgoPerf_t options[16];
    Check(cudnnGetConvolutionForwardAlgorithm_v7(handle, x, w, conv, y, 16,
                                                 &count, options));
    fwd = Pick(options, count, mixed);
    // With FP16 NHWC the v7 heuristic may report a smaller workspace
    // than the selected execution plan requires. Query its actual size.
    if (mixed) {
      Check(cudnnSetConvolutionMathType(conv, fwd.mathType));
      Check(cudnnGetConvolutionForwardWorkspaceSize(handle, x, w, conv, y,
                                                    fwd.algo, &fwd.memory));
    }
  }
  void Backward(cudnnHandle_t handle) {
    if (have_backward) return;
    if (mixed) Check(cudnnSetConvolutionMathType(conv, CUDNN_TENSOR_OP_MATH));
    int count = 0;
    cudnnConvolutionBwdFilterAlgoPerf_t weights[16];
    Check(cudnnGetConvolutionBackwardFilterAlgorithm_v7(handle, x, y, conv, w,
                                                        16, &count, weights));
    // Large, early feature maps can exceed the normal scratch budget for
    // deterministic FFT weight gradients. Only expand it for reproducible runs.
    filter = Pick(weights, count, mixed,
                  (Deterministic() ? 1024u : 256u) * 1024 * 1024);
    int weight_count = count;
    cudnnConvolutionBwdDataAlgoPerf_t inputs[16];
    Check(cudnnGetConvolutionBackwardDataAlgorithm_v7(handle, w, y, conv, x, 16,
                                                      &count, inputs));
    data = Pick(inputs, count, mixed);
    if (mixed) {
      // At three input channels the FP16 algorithm 1 launches very few
      // independent blocks. Prefer a parallel reduction for the RGB stem.
      if (rgb && !Deterministic()) {
        for (int i = 0; i < weight_count; ++i) {
          if (weights[i].status == CUDNN_STATUS_SUCCESS &&
              weights[i].memory <= 256u * 1024 * 1024 &&
              weights[i].algo == CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0) {
            filter = weights[i];
            break;
          }
        }
      }
      Check(cudnnSetConvolutionMathType(conv, filter.mathType));
      Check(cudnnGetConvolutionBackwardFilterWorkspaceSize(
          handle, x, y, conv, w, filter.algo, &filter.memory));
      Check(cudnnSetConvolutionMathType(conv, data.mathType));
      Check(cudnnGetConvolutionBackwardDataWorkspaceSize(
          handle, w, y, conv, x, data.algo, &data.memory));
    }
    have_backward = true;
  }
  ~Plan() {
    cudnnDestroyFilterDescriptor(w);
    cudnnDestroyConvolutionDescriptor(conv);
  }
};

__device__ float WarpSum(float value) {
  for (int distance = 16; distance; distance /= 2)
    value += __shfl_down_sync(0xffffffff, value, distance);
  return value;
}

// Reproducible accumulation for 3x3 depthwise filters. Each block owns one
// coefficient, so there are no atomic additions or cross-block dependencies.
__global__ void DepthwiseFilter(const float* x, const float* dy, float* dw,
                                int n, int channels, int height, int width,
                                int oh, int ow, int stride) {
  __shared__ float partial[8];
  const int tap = blockIdx.x % 9, channel = blockIdx.x / 9;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32,
            warps = blockDim.x / 32;
  float dot = 0.f;
  for (int sample = warp; sample < n; sample += warps) {
    const int plane = sample * channels + channel;
    for (int pos = lane; pos < oh * ow; pos += 32) {
      const int row = (pos / ow) * stride + tap / 3 - 1;
      const int col = (pos % ow) * stride + tap % 3 - 1;
      if (static_cast<unsigned>(row) < height &&
          static_cast<unsigned>(col) < width) {
        dot = fmaf(x[(plane * height + row) * width + col],
                   dy[plane * oh * ow + pos], dot);
      }
    }
  }
  dot = WarpSum(dot);
  if (lane == 0) partial[warp] = dot;
  __syncthreads();
  if (warp == 0) {
    float result = WarpSum(lane < warps ? partial[lane] : 0.f);
    if (lane == 0) dw[blockIdx.x] = result;
  }
}

void Convolution(cudnnHandle_t handle, cudaStream_t stream, Call& a) {
  auto* out = a.dy ? a.dy : a.y;
  const auto& d = a.x->Dims();
  const auto& o = out->Dims();
  const bool mixed = Type(a.x) != CUDNN_DATA_FLOAT;
  using Key = std::array<int, 11>;
  const Key key = {a.x->GetDevice().index(),
                   int(d[0]),
                   int(d[1]),
                   int(d[2]),
                   int(d[3]),
                   int(o[mixed ? 3 : 1]),
                   int(Type(a.x)),
                   a.spec.kernel,
                   a.spec.stride,
                   a.spec.padding,
                   a.spec.groups};
  static thread_local std::map<Key, std::unique_ptr<Plan>> cache;
  if (cache.size() >= 256) cache.clear();
  auto& plan = cache[key];
  if (!plan) plan = std::make_unique<Plan>(handle, a, out);
  auto& p = *plan;
  if (a.dy) p.Backward(handle);
  // Winograd transforms introduce extra rounding even when the inputs and
  // gradients are all ones. Keep direct accumulation for these depthwise
  // weight gradients without changing the other convolution algorithms.
  const bool direct_filter =
      !mixed && a.dw && a.spec.groups == d[1] && o[1] == d[1] &&
      a.spec.kernel == 3 && a.spec.padding == 1 &&
      (Deterministic() ||
       p.filter.algo == CUDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD_NONFUSED);
  size_t bytes = a.dy ? std::max(a.dw && !direct_filter ? p.filter.memory : 0,
                                 a.dx ? p.data.memory : 0)
                      : p.fwd.memory;
  void* space = nullptr;
  if (bytes) CUDA_CHECK(cudaMallocAsync(&space, bytes, stream));
  if (!a.dy) {
    if (mixed) Check(cudnnSetConvolutionMathType(p.conv, p.fwd.mathType));
    Check(cudnnConvolutionForward(handle, &kOne, p.x, a.x->DataPtr(), p.w,
                                  a.weight->DataPtr(), p.conv, p.fwd.algo,
                                  space, bytes, &kZero, p.y, out->DataPtr()));
    if (a.bias)
      Check(cudnnAddTensor(handle, &kOne, p.b, Ptr(a.bias), &kOne, p.y,
                           Ptr(out)));
  } else {
    if (direct_filter) {
      DepthwiseFilter<<<d[1] * 9, 32 * std::min(8, int(d[0])), 0, stream>>>(
          Ptr(a.x), Ptr(out), Ptr(a.dw), d[0], d[1], d[2], d[3], o[2], o[3],
          a.spec.stride);
    } else if (a.dw) {
      if (mixed) Check(cudnnSetConvolutionMathType(p.conv, p.filter.mathType));
      Check(cudnnConvolutionBackwardFilter(
          handle, &kOne, p.x, a.x->DataPtr(), p.y, out->DataPtr(), p.conv,
          p.filter.algo, space, bytes, &kZero, p.w, a.dw->DataPtr()));
    }
    if (a.dx) {
      if (mixed) Check(cudnnSetConvolutionMathType(p.conv, p.data.mathType));
      Check(cudnnConvolutionBackwardData(
          handle, &kOne, p.w, a.weight->DataPtr(), p.y, out->DataPtr(), p.conv,
          p.data.algo, space, bytes, &kZero, p.x, a.dx->DataPtr()));
    }
    if (a.db)
      Check(cudnnConvolutionBackwardBias(handle, &kOne, p.y, Ptr(out), &kZero,
                                         p.b, Ptr(a.db)));
  }
  if (space) CUDA_CHECK(cudaFreeAsync(space, stream));
}

__global__ void SaveEvalStats(int ch, float eps, const float* rm,
                              const float* rv, float* mean, float* inv) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c < ch) {
    mean[c] = rm[c];
    inv[c] = rsqrtf(rv[c] + eps);
  }
}
__global__ void EvalGrad(int n, int channels, int area, const float* x,
                         const float* dy, const float* gamma, const float* mean,
                         const float* inv, float* dx, float* dw, float* db) {
  int c = blockIdx.x, t = threadIdx.x;
  __shared__ float sums[kThreads], dots[kThreads];
  float sum = 0, dot = 0;
  for (int j = t; j < n * area; j += kThreads) {
    int i = ((j / area) * channels + c) * area + j % area;
    if (dx) dx[i] = dy[i] * gamma[c] * inv[c];
    sum += dy[i];
    dot += dy[i] * (x[i] - mean[c]);
  }
  sums[t] = sum;
  dots[t] = dot;
  __syncthreads();
  for (int s = kThreads / 2; s > 0; s >>= 1) {
    if (t < s) {
      sums[t] += sums[t + s];
      dots[t] += dots[t + s];
    }
    __syncthreads();
  }
  if (t == 0) {
    if (db) db[c] = sums[0];
    if (dw) dw[c] = dots[0] * inv[c];
  }
}
void BatchNorm(cudnnHandle_t handle, cudaStream_t stream, Call& a) {
  const auto& d = a.x->Dims();
  int ch = d[1];
  TensorDesc x(a.x), params(1, ch, 1, 1);
  double eps = std::max(1.e-5, static_cast<double>(a.spec.eps));
  constexpr auto mode = CUDNN_BATCHNORM_SPATIAL;
  if (!a.dy) {
    if (a.spec.training) {
      Check(cudnnBatchNormalizationForwardTraining(
          handle, mode, &kOne, &kZero, x, Ptr(a.x), x, Ptr(a.y), params,
          Ptr(a.weight), Ptr(a.bias), a.spec.momentum, Ptr(a.running_mean),
          Ptr(a.running_var), eps, Ptr(a.mean), Ptr(a.inv_std)));
    } else {
      Check(cudnnBatchNormalizationForwardInference(
          handle, mode, &kOne, &kZero, x, Ptr(a.x), x, Ptr(a.y), params,
          Ptr(a.weight), Ptr(a.bias), Ptr(a.running_mean), Ptr(a.running_var),
          eps));
      SaveEvalStats<<<(ch + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
          ch, eps, Ptr(a.running_mean), Ptr(a.running_var), Ptr(a.mean),
          Ptr(a.inv_std));
    }
  } else if (a.spec.training) {
    // cuDNN requires all three outputs even if some inputs are frozen.
    std::vector<std::unique_ptr<Tensor>> scratch;
    auto ptr = [&](Tensor* t, Tensor* like) {
      if (t) return Ptr(t);
      scratch.push_back(std::make_unique<Tensor>(
          like->Dims(), DataType::kFLOAT32, like->GetDevice()));
      return Ptr(scratch.back().get());
    };
    auto *dx = ptr(a.dx, a.x), *dw = ptr(a.dw, a.weight),
         *db = ptr(a.db, a.weight);
    Check(cudnnBatchNormalizationBackward(handle, mode, &kOne, &kZero, &kOne,
                                          &kZero, x, Ptr(a.x), x, Ptr(a.dy), x,
                                          dx, params, Ptr(a.weight), dw, db,
                                          eps, Ptr(a.mean), Ptr(a.inv_std)));
  } else {
    EvalGrad<<<ch, kThreads, 0, stream>>>(
        d[0], ch, d[2] * d[3], Ptr(a.x), Ptr(a.dy), Ptr(a.weight), Ptr(a.mean),
        Ptr(a.inv_std), Ptr(a.dx), Ptr(a.dw), Ptr(a.db));
  }
}

__global__ void Activate(int n, float cap, const float* x, const float* dy,
                         float* dst) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    dst[i] = dy ? (x[i] > 0 && x[i] < cap ? dy[i] : 0.f)
                : fminf(cap, fmaxf(x[i], 0.f));
}
__global__ void GlobalPool(int area, const float* x, const float* dy,
                           float* out) {
  int offset = blockIdx.x * area, t = threadIdx.x;
  if (dy) {
    float value = dy[blockIdx.x] / area;
    for (int j = t; j < area; j += blockDim.x) out[offset + j] = value;
  } else {
    float sum = 0;
    for (int j = t; j < area; j += blockDim.x) sum += x[offset + j];
    for (int s = 16; s > 0; s /= 2) sum += __shfl_down_sync(0xffffffff, sum, s);
    if (t == 0) out[blockIdx.x] = sum / area;
  }
}
void RunCuda(Call* args) {
  auto& a = *args;
  auto device = a.x->GetDevice();
  core::DeviceGuard guard(device);
  auto stream = dynamic_cast<core::cuda::CudaStream*>(
                    core::GetDeviceGuardImpl(device.type())->GetStream(device))
                    ->cuda_stream();
  auto s = a.spec;
  if (s.op == Op::kRelu || s.op == Op::kRelu6) {
    int count = a.x->NumElements();
    Activate<<<(count + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        count,
        s.op == Op::kRelu6 ? 6.f : std::numeric_limits<float>::infinity(),
        Ptr(a.x), Ptr(a.dy), Ptr(a.dy ? a.dx : a.y));
  } else if (s.op == Op::kGlobalAverage) {
    const auto& d = a.x->Dims();
    GlobalPool<<<d[0] * d[1], 32, 0, stream>>>(d[2] * d[3], Ptr(a.x), Ptr(a.dy),
                                               Ptr(a.dy ? a.dx : a.y));
  } else {
    static thread_local std::map<int, Handle> handles;
    auto handle = handles[device.index()].value;
    Check(cudnnSetStream(handle, stream));
    if (s.op == Op::kConv)
      Convolution(handle, stream, a);
    else if (s.op == Op::kBatchNorm)
      BatchNorm(handle, stream, a);
    else {
      cudnnPoolingDescriptor_t pool;
      Check(cudnnCreatePoolingDescriptor(&pool));
      Check(cudnnSetPooling2dDescriptor(
          pool, CUDNN_POOLING_MAX_DETERMINISTIC, CUDNN_PROPAGATE_NAN, s.kernel,
          s.kernel, s.padding, s.padding, s.stride, s.stride));
      TensorDesc x(a.x), y(a.y);
      if (a.dy)
        Check(cudnnPoolingBackward(handle, pool, &kOne, y, Ptr(a.y), y,
                                   Ptr(a.dy), x, Ptr(a.x), &kZero, x,
                                   Ptr(a.dx)));
      else
        Check(cudnnPoolingForward(handle, pool, &kOne, x, Ptr(a.x), &kZero, y,
                                  Ptr(a.y)));
      Check(cudnnDestroyPoolingDescriptor(pool));
    }
  }
  CUDA_CHECK(cudaGetLastError());
}
REGISTER_KERNEL(Device::DeviceType::kCUDA, VisionForward, RunCuda)
REGISTER_KERNEL(Device::DeviceType::kCUDA, VisionBackward, RunCuda)
}  // namespace
}  // namespace infini_train::vision
#endif
