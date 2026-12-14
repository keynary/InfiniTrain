#include "example/cifar10/net.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <ostream>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/vision.h"
#include "infini_train/include/tensor.h"

namespace infini_train::cifar10 {
int Network::Layer(std::shared_ptr<nn::Module> layer, const std::string& op,
                   int input, int ci, int co, int k, int stride, int groups,
                   int skip) {
  std::string key = "l" + std::to_string(nodes_.size() + 1);
  if (layer) modules_[key] = std::move(layer);
  nodes_.push_back({key, op, input, skip, ci, co, k, stride, groups});
  ++uses_.at(input);
  if (skip >= 0) ++uses_.at(skip);
  uses_.push_back(0);
  return static_cast<int>(nodes_.size());
}
int Network::ConvBN(int input, int ci, int co, int k, int stride, int groups) {
  int conv = Layer(
      std::make_shared<nn::Conv2d>(ci, co, k, stride, k / 2, groups, false),
      "conv", input, ci, co, k, stride, groups);
  return Layer(std::make_shared<nn::BatchNorm2d>(co), "bn", conv, co, co);
}
int Network::Relu(int input, bool clipped) {
  if (dtype_ != DataType::kFLOAT32 && nodes_.at(input - 1).op == "bn") {
    auto layer = std::static_pointer_cast<nn::BatchNorm2d>(
        modules_.at(nodes_[input - 1].name));
    layer->FuseTrainingReLU(clipped);
  }
  if (clipped) return Layer(std::make_shared<nn::ReLU6>(), "relu6", input);
  return Layer(std::make_shared<nn::ReLU>(), "relu", input);
}
int Network::Residual(int input, int skip) {
  return Layer(nullptr, "add", input, 0, 0, 0, 1, 1, skip);
}
int Network::Resnet() {
  int x = Relu(ConvBN(0, 3, 64, 3)), ci = 64;
  for (int co : {64, 128, 256, 512}) {
    for (int block = 0; block < 2; ++block) {
      const int stride = ci == co ? 1 : 2;
      int y = Relu(ConvBN(x, ci, co, 3, stride));
      y = ConvBN(y, co, co, 3);
      if (ci != co) x = ConvBN(x, ci, co, 1, stride);
      x = Relu(Residual(y, x));
      ci = co;
    }
  }
  return x;
}
int Network::MobileNet() {
  struct Stage {
    int expand, channels, blocks, stride;
  };
  constexpr Stage stages[] = {{1, 16, 1, 1}, {6, 24, 2, 1}, {6, 32, 3, 2},
                              {6, 64, 4, 2}, {6, 96, 3, 1}, {6, 160, 3, 2},
                              {6, 320, 1, 1}};
  int x = Relu(ConvBN(0, 3, 32, 3), true), ci = 32;
  for (auto [expand, co, blocks, first] : stages) {
    for (int block = 0; block < blocks; ++block) {
      const int hidden = ci * expand, stride = block == 0 ? first : 1;
      int y = expand == 1 ? x : Relu(ConvBN(x, ci, hidden, 1), true);
      y = Relu(ConvBN(y, hidden, hidden, 3, stride, hidden), true);
      y = ConvBN(y, hidden, co, 1);
      x = (stride == 1 && ci == co) ? Residual(y, x) : y;
      ci = co;
    }
  }
  return Relu(ConvBN(x, ci, 1280, 1), true);
}
Network::Network(const std::string& model, unsigned seed, DataType dtype)
    : Module(model), dtype_(dtype) {
  CHECK(model == "resnet18" || model == "mobilenetv2");
  const bool mobile = model == "mobilenetv2";
  int x = mobile ? MobileNet() : Resnet();
  x = Layer(std::make_shared<nn::AdaptiveAvgPool2d>(), "avg", x);
  x = Layer(std::make_shared<nn::Flatten>(), "flatten", x);
  int width = mobile ? 1280 : 512;
  Layer(std::make_shared<nn::Linear>(width, 10), "linear", x, width, 10);
  std::mt19937 rng(seed);
  for (const auto& node : nodes_) {
    if (node.op != "conv" && node.op != "linear") continue;
    auto& layer = modules_.at(node.name);
    auto w = layer->parameter("weight");
    auto* data = static_cast<float*>(w->DataPtr());
    std::normal_distribution<float> init(
        0, node.op == "linear" ? 0.01f
                               : std::sqrt(2.f / (node.k * node.k * node.co)));
    for (size_t i = 0; i < w->NumElements(); ++i) data[i] = init(rng);
    if (node.op == "linear") layer->parameter("bias")->Fill(0.0f);
  }
}
std::vector<std::shared_ptr<Tensor>> Network::Forward(
    const std::vector<std::shared_ptr<Tensor>>& inputs) {
  CHECK_EQ(inputs.size(), 1u);
  auto left = uses_;
  auto values = inputs;
  const bool amp = IsTraining() && dtype_ != DataType::kFLOAT32;
  if (amp) {
    const auto& image = inputs[0];
    auto dev = image->GetDevice();
    CHECK(dev.type() == Device::DeviceType::kCUDA);
    auto packed = std::make_shared<Tensor>(
        std::vector<int64_t>{image->Dims()[0], image->Dims()[2],
                             image->Dims()[3], 3},
        dtype_, dev);
    Dispatcher::Instance().Call<void>({dev.type(), "VisionInput"}, image.get(),
                                      packed.get());
    values[0] = packed;
  }
  values.reserve(left.size());
  for (const auto& node : nodes_) {
    const auto& x = values[node.input];
    if (amp && (node.op == "relu" || node.op == "relu6") &&
        nodes_.at(node.input - 1).op == "bn") {
      values.push_back(x);
    } else if (node.skip >= 0) {
      values.push_back(x->Add(values[node.skip]));
      if (--left[node.skip] == 0) values[node.skip].reset();
    } else
      values.push_back((*modules_.at(node.name))({x})[0]);
    if (--left[node.input] == 0) values[node.input].reset();
  }
  return {values.back()};
}
void Network::Export(std::ostream& out) const {
  for (const auto& n : nodes_)
    out << n.name << " " << n.op << " " << n.input << " " << n.skip << " "
        << n.ci << " " << n.co << " " << n.k << " " << n.stride << " "
        << n.groups << "\n";
}
}  // namespace infini_train::cifar10
