#include "infini_train/include/nn/modules/vision.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <ostream>
#include <string>
#include <unordered_map>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/vision.h"

namespace infini_train::nn {
namespace {
using T = std::shared_ptr<Tensor>;
using List = std::vector<T>;
using vision::Call;
using vision::Op;
using vision::Spec;

T Empty(const std::vector<int64_t>& dims, Device dev = Device(),
        DataType type = DataType::kFLOAT32) {
  return std::make_shared<Tensor>(dims, type, dev);
}

class VisionFunction final : public autograd::Function {
 public:
  VisionFunction(Spec spec, const std::string& name)
      : Function(name + "Function"), spec_(spec) {}
  List Forward(const List& in) override {
    const auto& x = in[0];
    const auto dev = x->GetDevice();
    const bool amp = x->Dtype() != DataType::kFLOAT32;
    if (amp) {
      CHECK(dev.type() == Device::DeviceType::kCUDA &&
            (x->Dtype() == DataType::kBFLOAT16 ||
             x->Dtype() == DataType::kFLOAT16));
      CHECK(spec_.op != Op::kMaxPool && spec_.training)
          << "Use FP32 for max pooling and evaluation";
    }
    for (std::size_t i = 1; i < in.size(); ++i)
      CHECK(in[i] && in[i]->GetDevice() == dev &&
            in[i]->Dtype() == DataType::kFLOAT32);
    const int channel = amp ? 3 : 1;
    const int spatial = amp ? 1 : 2;
    auto shape = x->Dims();
    CHECK_GT(x->NumElements(), 0u);
    if (spec_.op != Op::kRelu && spec_.op != Op::kRelu6)
      CHECK_EQ(shape.size(), 4u);
    T w, b, mean, inv, packed;
    if (spec_.op == Op::kConv || spec_.op == Op::kMaxPool) {
      if (spec_.op == Op::kConv) {
        w = in[1];
        CHECK_EQ(shape[channel], w->Dims()[1] * spec_.groups);
        shape[channel] = w->Dims()[0];
        if (amp) {
          CHECK(in.size() == 2)
              << "Mixed precision convolutions require bias=false";
          packed =
              Empty({shape[channel], spec_.kernel, spec_.kernel, w->Dims()[1]},
                    dev, x->Dtype());
        }
        if (in.size() == 3) b = in[2];
      }
      for (int d : {spatial, spatial + 1}) {
        const auto span = shape[d] + 2 * spec_.padding - spec_.kernel;
        CHECK_GE(span, 0);
        shape[d] = 1 + span / spec_.stride;
      }
    } else if (spec_.op == Op::kGlobalAverage) {
      shape[spatial] = shape[spatial + 1] = 1;
    } else if (spec_.op == Op::kBatchNorm) {
      w = in[1];
      b = in[2];
      CHECK_EQ(shape[channel], w->Dims()[0]);
      if (spec_.training)
        CHECK_GT(shape[0] * shape[spatial] * shape[spatial + 1], 1);
      mean = Empty({shape[channel]}, dev);
      inv = Empty({shape[channel]}, dev);
    }
    auto y =
        Empty(shape, dev,
              spec_.op == Op::kGlobalAverage ? DataType::kFLOAT32 : x->Dtype());
    Call call{spec_, x.get(), y.get(), w.get(), b.get()};
    if (spec_.op == Op::kBatchNorm) {
      call.running_mean = in[3].get();
      call.running_var = in[4].get();
      call.mean = mean.get();
      call.inv_std = inv.get();
    }
    call.packed = packed.get();
    Dispatcher::Instance().Call<void>(
        {dev.type(), amp ? "VisionAMP" : "VisionForward"}, &call);
    ctx_.SaveForBackward(
        {x, w,
         (spec_.op == Op::kMaxPool || (amp && spec_.activation_limit > 0))
             ? y
             : nullptr,
         mean, inv, packed});
    return {y};
  }
  List Backward(const List& grads) override {
    const auto s = ctx_.GetSavedTensors();
    const auto& need = ctx_.needs_input_grad();
    const auto dev = s[0]->GetDevice();
    List out(need.size());
    const bool amp = s[0]->Dtype() != DataType::kFLOAT32;
    if (need[0]) out[0] = Empty(s[0]->Dims(), dev, s[0]->Dtype());
    if (s[1] && need[1]) out[1] = Empty(s[1]->Dims(), dev);
    if (need.size() > 2 && need[2]) out[2] = Empty({s[1]->Dims()[0]}, dev);
    Call call{spec_, s[0].get(), s[2].get(), s[1].get()};
    call.mean = s[3].get();
    call.inv_std = s[4].get();
    call.dy = grads[0].get();
    call.packed = s[5].get();
    call.dx = out[0].get();
    if (need.size() > 1) call.dw = out[1].get();
    if (need.size() > 2) call.db = out[2].get();
    Dispatcher::Instance().Call<void>(
        {dev.type(), amp ? "VisionAMP" : "VisionBackward"}, &call);
    return out;
  }

 private:
  Spec spec_;
};

T Dense(const List& xs) {
  CHECK_EQ(xs.size(), 1u);
  CHECK(xs.front());
  return xs[0]->IsContiguous() ? xs[0] : xs[0]->Contiguous();
}

List ApplyOp(const std::string& name, Spec spec, const List& xs) {
  return std::make_shared<VisionFunction>(spec, name)->Apply(xs);
}
}  // namespace

Conv2d::Conv2d(int ci, int co, int k, int stride, int padding, int groups,
               bool bias)
    : CloneableModule("Conv2d"),
      stride_(stride),
      padding_(padding),
      groups_(groups) {
  CHECK(ci > 0 && co > 0 && k > 0 && stride > 0 && padding >= 0 && groups > 0 &&
        ci % groups == 0 && co % groups == 0);
  const float bound = 1.0f / std::sqrt(static_cast<float>(ci / groups * k * k));
  parameters_["weight"] =
      init::Uniform(Empty({co, ci / groups, k, k}), -bound, bound)
          ->RequiresGrad();
  if (bias)
    parameters_["bias"] =
        init::Uniform(Empty({co}), -bound, bound)->RequiresGrad();
}
List Conv2d::Forward(const List& xs) {
  List in{Dense(xs), parameter("weight")};
  if (has_parameter("bias")) in.push_back(parameter("bias"));
  return ApplyOp(type_,
                 {Op::kConv, static_cast<int>(in[1]->Dims()[2]), stride_,
                  padding_, groups_},
                 in);
}
BatchNorm2d::BatchNorm2d(int channels, double eps, float momentum)
    : CloneableModule("BatchNorm2d"), eps_(eps), momentum_(momentum) {
  CHECK(channels > 0 && eps >= 1e-5f && momentum >= 0 && momentum <= 1);
  parameters_["weight"] = init::Ones(Empty({channels}))->RequiresGrad();
  parameters_["bias"] = init::Zeros(Empty({channels}))->RequiresGrad();
  buffers_["running_mean"] = init::Zeros(Empty({channels}));
  buffers_["running_var"] = init::Ones(Empty({channels}));
}
void BatchNorm2d::FuseTrainingReLU(bool clipped) {
  activation_limit_ = clipped ? 6.f : std::numeric_limits<float>::infinity();
}
List BatchNorm2d::Forward(const List& xs) {
  Spec spec{Op::kBatchNorm};
  spec.training = IsTraining();
  spec.eps = eps_;
  spec.momentum = momentum_;
  spec.activation_limit = activation_limit_;
  return ApplyOp(type_, spec,
                 {Dense(xs), parameter("weight"), parameter("bias"),
                  buffers_.at("running_mean"), buffers_.at("running_var")});
}
MaxPool2d::MaxPool2d(int k, int stride, int pad)
    : CloneableModule("MaxPool2d"),
      kernel_(k),
      stride_(stride ? stride : k),
      padding_(pad) {
  CHECK(k > 0 && stride_ > 0 && pad >= 0 && pad <= k / 2);
}
List MaxPool2d::Forward(const List& xs) {
  return ApplyOp(type_, {Op::kMaxPool, kernel_, stride_, padding_},
                 {Dense(xs)});
}
AdaptiveAvgPool2d::AdaptiveAvgPool2d(int size)
    : CloneableModule("AdaptiveAvgPool2d") {
  CHECK_EQ(size, 1);
}
List AdaptiveAvgPool2d::Forward(const List& xs) {
  return ApplyOp(type_, {Op::kGlobalAverage}, {Dense(xs)});
}
ReLU::ReLU() : CloneableModule("ReLU") {}
List ReLU::Forward(const List& xs) {
  return ApplyOp(type_, {Op::kRelu}, {Dense(xs)});
}
ReLU6::ReLU6() : CloneableModule("ReLU6") {}
List ReLU6::Forward(const List& xs) {
  return ApplyOp(type_, {Op::kRelu6}, {Dense(xs)});
}
Flatten::Flatten() : CloneableModule("Flatten") {}
List Flatten::Forward(const List& xs) {
  auto x = Dense(xs);
  CHECK_GE(x->Dims().size(), 2u);
  auto n = x->Dims()[0];
  CHECK_GT(n, 0);
  return {x->View({n, static_cast<int64_t>(x->NumElements()) / n})};
}
}  // namespace infini_train::nn
