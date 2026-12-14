#include "infini_train/src/kernels/vision.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <vector>
#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#else
#include "Eigen/Dense"
#endif
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::vision {
namespace {
float *Ptr(Tensor *t) {
  return t ? static_cast<float *>(t->DataPtr()) : nullptr;
}

// One image and group at a time, so workspace is independent of batch size.
void Gemm(bool ta, bool tb, int m, int n, int k, const float *a, const float *b,
          float *c, bool add) {
#ifdef __APPLE__
  cblas_sgemm(CblasRowMajor, ta ? CblasTrans : CblasNoTrans,
              tb ? CblasTrans : CblasNoTrans, m, n, k, 1, a, ta ? m : k, b,
              tb ? k : n, add ? 1 : 0, c, n);
#else
  using Mat =
      Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  Eigen::Map<const Mat> lhs(a, ta ? k : m, ta ? m : k),
      rhs(b, tb ? n : k, tb ? k : n);
  Eigen::Map<Mat> dst(c, m, n);
  if (!add) dst.setZero();
  if (ta)
    dst.noalias() += lhs.transpose() * rhs;
  else if (tb)
    dst.noalias() += lhs * rhs.transpose();
  else
    dst.noalias() += lhs * rhs;
#endif
}

template <bool scatter>
void Columns(float *image, float *col, int channels, int h, int w, int oh,
             int ow, Spec s) {
  for (int c = 0; c < channels; ++c) {
    for (int u = 0; u < s.kernel; ++u)
      for (int v = 0; v < s.kernel; ++v) {
        for (int i = 0; i < oh; ++i, col += ow) {
          const int r = i * s.stride + u - s.padding;
          if (r < 0 || r >= h) {
            if constexpr (!scatter) std::fill_n(col, ow, 0.f);
            continue;
          }
          auto *row = image + (c * h + r) * w;
          if (s.stride == 1) {
            int start = std::clamp(s.padding - v, 0, ow),
                end = std::clamp(w + s.padding - v, 0, ow);
            if constexpr (!scatter) {
              std::fill(col, col + start, 0.f);
              std::fill(col + end, col + ow, 0.f);
            }
            for (int j = start; j < end; ++j) {
              if constexpr (scatter)
                row[j + v - s.padding] += col[j];
              else
                col[j] = row[j + v - s.padding];
            }
          } else
            for (int j = 0; j < ow; ++j) {
              const int q = j * s.stride + v - s.padding;
              if constexpr (scatter) {
                if (q >= 0 && q < w) row[q] += col[j];
              } else
                col[j] = q >= 0 && q < w ? row[q] : 0.f;
            }
        }
      }
  }
}

// Assign every spatial location of a channel to one task. This includes
// the entire batch, so no inter-thread reduction of filter gradients is needed.
template <class F>
void Channels(int channels, int elements, F body) {
#ifdef __APPLE__
  if (channels >= 8 && elements >= 32768) {
    dispatch_apply_f(
        channels, DISPATCH_APPLY_AUTO, &body,
        [](void *ctx, size_t channel) { (*static_cast<F *>(ctx))(channel); });
    return;
  }
#elif defined(USE_OMP)
#pragma omp parallel for schedule(static) if (channels >= 8 && \
                                                  elements >= 32768)
#endif
  for (int c = 0; c < channels; ++c) body(c);
}

// Avoid im2col and one tiny GEMM per image per channel for MobileNet.
template <int Stride>
void Depthwise(Call &a, int n, int h, int w, int oh, int ow) {
  const int channels = a.spec.groups;
  auto *in = Ptr(a.x), *out = Ptr(a.y), *kernel = Ptr(a.weight),
       *bias = Ptr(a.bias);
  auto *grad = Ptr(a.dy), *dx = Ptr(a.dx), *dw = Ptr(a.dw), *db = Ptr(a.db);
  Channels(channels, n * channels * h * w, [&](int c) {
    double weights[9] = {}, offset = 0;
    for (int b = 0; b < n; ++b) {
      const int plane = b * channels + c;
      const auto *x = in + plane * h * w;
      auto *delta = dx ? dx + plane * h * w : nullptr;
      if (delta) std::fill_n(delta, h * w, 0.f);
      for (int r = 0; r < oh; ++r) {
        const int base = (plane * oh + r) * ow;
        auto *y = out ? out + base : nullptr;
        const auto *dy = grad ? grad + base : nullptr;
        if (y) std::fill_n(y, ow, bias ? bias[c] : 0.f);
        if (db) offset += std::accumulate(dy, dy + ow, 0.0);
        for (int u = 0; u < 3; ++u) {
          const int row = r * Stride + u - 1;
          if (row < 0 || row >= h) continue;
          for (int v = 0; v < 3; ++v) {
            const int tap = u * 3 + v;
            const float filter = kernel[9 * c + tap];
            const int left = v == 0 ? 1 : 0,
                      right = std::min(ow, (w + Stride - v) / Stride);
            const int start = row * w + v - 1;
            if (y) {
              for (int j = left; j < right; ++j)
                y[j] += x[start + j * Stride] * filter;
            } else {
              if (delta)
                for (int j = left; j < right; ++j)
                  delta[start + j * Stride] += dy[j] * filter;
              if (dw) {
                double sum = 0;
                for (int j = left; j < right; ++j)
                  sum += static_cast<double>(dy[j]) * x[start + j * Stride];
                weights[tap] += sum;
              }
            }
          }
        }
      }
    }
    if (dw) std::copy_n(weights, 9, dw + c * 9);
    if (db) db[c] = offset;
  });
}

void Conv(Call &a) {
  const auto s = a.spec;
  const auto &shape = a.x->Dims();
  const auto &os = (a.dy ? a.dy : a.y)->Dims();
  const int n = shape[0], h = shape[2], w = shape[3], ic = shape[1] / s.groups,
            oc = os[1] / s.groups;
  const int oh = os[2], ow = os[3], k = ic * s.kernel * s.kernel,
            area = oh * ow;
  if (ic == 1 && oc == 1 && s.kernel == 3 && s.padding == 1) {
    if (s.stride == 1) return Depthwise<1>(a, n, h, w, oh, ow);
    if (s.stride == 2) return Depthwise<2>(a, n, h, w, oh, ow);
  }
  const bool direct = s.kernel == 1 && s.stride == 1 && !s.padding;
  std::vector<float> scratch(direct ? 0 : k * area);
  if (a.dx && !direct) std::fill_n(Ptr(a.dx), a.dx->NumElements(), 0.f);
  if (a.db) std::fill_n(Ptr(a.db), os[1], 0.f);
  for (int i = 0; i < n * s.groups; ++i) {
    const int group = i % s.groups;
    auto *x = Ptr(a.x) + i * ic * h * w,
         *weight = Ptr(a.weight) + group * oc * k;
    auto *col = direct ? x : scratch.data();
    if (!direct && (!a.dy || a.dw)) Columns<false>(x, col, ic, h, w, oh, ow, s);
    if (!a.dy) {
      auto *y = Ptr(a.y) + i * oc * area;
      Gemm(false, false, oc, area, k, weight, col, y, false);
      if (a.bias)
        for (int c = 0; c < oc; ++c) {
          float bias = Ptr(a.bias)[group * oc + c];
          for (int j = 0; j < area; ++j) y[c * area + j] += bias;
        }
    } else {
      auto *dy = Ptr(a.dy) + i * oc * area;
      if (a.db)
        for (int c = 0; c < oc; ++c)
          Ptr(a.db)[group * oc + c] +=
              std::accumulate(dy + c * area, dy + (c + 1) * area, 0.0);
      if (a.dw)
        Gemm(false, true, oc, k, area, dy, col, Ptr(a.dw) + group * oc * k,
             i >= s.groups);
      if (a.dx) {
        auto *dx = Ptr(a.dx) + i * ic * h * w;
        Gemm(true, false, k, area, oc, weight, dy, direct ? dx : col, false);
        if (!direct) Columns<true>(dx, col, ic, h, w, oh, ow, s);
      }
    }
  }
}

void BatchNorm(Call &a) {
  const auto &d = a.x->Dims();
  const int n = d[0], ch = d[1], area = d[2] * d[3], count = n * area;
  const auto s = a.spec;
  auto *x = Ptr(a.x), *dy = Ptr(a.dy);
  Channels(ch, n * ch * area, [&](int c) {
    float &mu = Ptr(a.mean)[c], &inv = Ptr(a.inv_std)[c];
    float gamma = Ptr(a.weight)[c];
    if (!dy) {
      auto &rm = Ptr(a.running_mean)[c], &rv = Ptr(a.running_var)[c];
      if (s.training) {
        double total = 0, ss = 0;
        for (int b = 0; b < n; ++b) {
          auto *p = x + (b * ch + c) * area;
          total += std::accumulate(p, p + area, 0.0);
        }
        mu = total / count;
        for (int b = 0; b < n; ++b) {
          auto *p = x + (b * ch + c) * area;
          for (int j = 0; j < area; ++j) {
            const float delta = p[j] - mu;
            const float squared = delta * delta;
            ss += squared;
          }
        }
        // The training output uses population variance, the running estimate is
        // unbiased.
        const float sum_squares = static_cast<float>(ss);
        const float variance = sum_squares / count;
        inv = 1 / std::sqrt(static_cast<double>(variance) + s.eps);
        rm = s.momentum * mu + (1.f - s.momentum) * rm;
        rv = s.momentum * (sum_squares / (count - 1)) + (1.f - s.momentum) * rv;
      } else {
        mu = rm;
        inv = 1 / std::sqrt(static_cast<double>(rv) + s.eps);
      }
      for (int b = 0; b < n; ++b) {
        const int off = (b * ch + c) * area;
        auto *y = Ptr(a.y) + off;
        // Preserve the FP32 rounding boundary between scaling and shifting.
        const float scale = gamma * inv;
        const float center = mu * scale;
        const float bias = Ptr(a.bias)[c] - center;
        for (int j = 0; j < area; ++j) {
          const float scaled = x[off + j] * scale;
          y[j] = scaled + bias;
        }
      }
    } else {
      double sum = 0, dot = 0;
      for (int b = 0; b < n; ++b) {
        const int off = (b * ch + c) * area;
        for (int i = off; i < off + area; ++i) {
          sum += dy[i];
          dot += double(dy[i]) * (x[i] - mu);
        }
      }
      if (a.db) Ptr(a.db)[c] = sum;
      if (a.dw) Ptr(a.dw)[c] = dot * inv;
      if (!a.dx) return;
      const float shift = s.training ? sum / count : 0,
                  coeff = s.training ? dot * inv * inv / count : 0,
                  scale = gamma * inv;
      float *dx = Ptr(a.dx);
      for (int b = 0; b < n; ++b) {
        const int off = (b * ch + c) * area;
        for (int i = off; i < off + area; ++i)
          dx[i] = (dy[i] - shift - (x[i] - mu) * coeff) * scale;
      }
    }
  });
}

void Pool(Call &a) {
  const auto &d = a.x->Dims(), &o = (a.dy ? a.dy : a.y)->Dims();
  int h = d[2], w = d[3], oh = o[2], ow = o[3];
  auto s = a.spec;
  if (a.dx) std::fill_n(Ptr(a.dx), a.dx->NumElements(), 0.f);
  for (int i = 0; i < d[0] * d[1]; ++i) {
    auto *x = Ptr(a.x) + i * h * w;
    if (s.op == Op::kGlobalAverage) {
      if (a.dy)
        std::fill_n(Ptr(a.dx) + i * h * w, h * w, Ptr(a.dy)[i] / (h * w));
      else
        Ptr(a.y)[i] = std::accumulate(x, x + h * w, 0.0) / (h * w);
      continue;
    }
    for (int r = 0; r < oh; ++r)
      for (int c = 0; c < ow; ++c) {
        int y = r * s.stride - s.padding, z = c * s.stride - s.padding;
        int best = std::max(0, y) * w + std::max(0, z);
        for (int u = std::max(0, y); u < std::min(y + s.kernel, h); ++u)
          for (int v = std::max(0, z); v < std::min(z + s.kernel, w); ++v)
            if (x[u * w + v] > x[best]) best = u * w + v;
        int dst = (i * oh + r) * ow + c;
        if (a.dy)
          Ptr(a.dx)[i * h * w + best] += Ptr(a.dy)[dst];
        else
          Ptr(a.y)[dst] = x[best];
      }
  }
}

void Run(Call *args) {
  auto &a = *args;
  switch (a.spec.op) {
    case Op::kConv:
      return Conv(a);
    case Op::kBatchNorm:
      return BatchNorm(a);
    case Op::kMaxPool:
    case Op::kGlobalAverage:
      return Pool(a);
    case Op::kRelu:
    case Op::kRelu6: {
      const auto len = a.x->NumElements();
      auto *x = Ptr(a.x);
      const float limit = a.spec.op == Op::kRelu6
                              ? 6.f
                              : std::numeric_limits<float>::infinity();
      if (a.dy) {
        auto *dx = Ptr(a.dx), *dy = Ptr(a.dy);
        for (size_t i = 0; i < len; ++i)
          dx[i] = x[i] > 0 && x[i] < limit ? dy[i] : 0;
      } else {
        auto *y = Ptr(a.y);
        for (size_t i = 0; i < len; ++i) y[i] = std::clamp(x[i], 0.f, limit);
      }
    }
  }
}

REGISTER_KERNEL(Device::DeviceType::kCPU, VisionForward, Run)
REGISTER_KERNEL(Device::DeviceType::kCPU, VisionBackward, Run)
}  // namespace
}  // namespace infini_train::vision
