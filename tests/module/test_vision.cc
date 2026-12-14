#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/vision.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train {
namespace {
using T = std::shared_ptr<Tensor>;
T Input(Device device, std::vector<int64_t> dims,
        const std::vector<float>& data) {
  auto x =
      std::make_shared<Tensor>(data.data(), dims, DataType::kFLOAT32, device);
  return x->RequiresGrad();
}
void Expect(const T& t, const std::vector<float>& expected, float tol = 1e-5) {
  ASSERT_TRUE(t);
  ASSERT_EQ(t->NumElements(), expected.size());
  auto cpu = t->To(Device());
  core::GetDeviceGuardImpl(t->GetDevice().type())
      ->SynchronizeDevice(t->GetDevice());
  auto* v = static_cast<const float*>(cpu.DataPtr());
  for (size_t i = 0; i < expected.size(); ++i)
    EXPECT_NEAR(v[i], expected[i], tol) << i;
}
class VisionTest : public test::InfiniTrainTest {
 protected:
  void SetUp() override {
#ifndef INFINITRAIN_CUDNN
    if (GetDevice().IsCUDA()) GTEST_SKIP() << "CUDA vision tests need cuDNN";
#endif
  }
};

TEST_P(VisionTest, DepthwiseShapes) {
  for (int batch : {1, 8, 128}) {
    for (int size : {32, 64}) {
      for (int stride : {1, 2}) {
        const int width = size / stride;
        auto layer = std::make_shared<nn::Conv2d>(2, 2, 3, stride, 1, 2, true);
        layer->To(GetDevice());
        layer->parameter("weight")->Fill(1.f);
        layer->parameter("bias")->Fill(0.5f);
        auto x = Input(GetDevice(), {batch, 2, size, size},
                       std::vector<float>(batch * 2 * size * size, 1.f));
        auto y = layer->Forward({x})[0];
        ASSERT_EQ(y->Dims(), (std::vector<int64_t>{batch, 2, width, width}));
        const int positions = batch * width * width;
        auto host = y->To(Device());
        core::GetDeviceGuardImpl(GetDevice().type())
            ->SynchronizeDevice(GetDevice());
        auto* p = static_cast<const float*>(host.DataPtr());
        EXPECT_FLOAT_EQ(p[0], 4.5f);
        EXPECT_FLOAT_EQ(p[width + 1], 9.5f);
        EXPECT_FLOAT_EQ(p[2 * positions - 1], stride == 1 ? 4.5f : 9.5f);
        y->Backward(Input(GetDevice(), y->Dims(),
                          std::vector<float>(2 * positions, 1.f)));
        const float count = positions;
        Expect(layer->parameter("bias")->grad(), {count, count});
        std::vector<float> expected;
        for (int i = 0; i < 18; ++i) {
          const int u = i % 9 / 3, v = i % 3;
          int rows = width - (u == 0 || (u == 2 && stride == 1));
          int cols = width - (v == 0 || (v == 2 && stride == 1));
          expected.push_back(batch * rows * cols);
        }
        Expect(layer->parameter("weight")->grad(), expected);
      }
    }
  }
}
TEST_P(VisionTest, MomentumAndWeightDecay) {
  auto p = Input(GetDevice(), {1}, {2.f});
  optimizers::MomentumSGD step({{"p", p}}, 0.1f, 0.5f, 0.25f);
  p->set_grad(Input(GetDevice(), {1}, {1.f}));
  step.Step();
  Expect(p, {1.85f});
  auto state = step.StateDict();
  Expect(state.at("velocity.p"), {1.5f});
  optimizers::MomentumSGD resumed({{"p", p}}, 0.1f, 0.5f, 0.25f);
  resumed.LoadStateDict(state);
  p->set_grad(Input(GetDevice(), {1}, {-1.f}));
  resumed.Step();
  Expect(p, {1.82875f});
  Expect(resumed.StateDict().at("velocity.p"), {0.2125f});
}
TEST_P(VisionTest, DepthwiseAndUpdate) {
  auto layer = std::make_shared<nn::Conv2d>(2, 2, 2, 1, 0, 2, true);
  layer->To(GetDevice());
  layer->parameter("weight")->Fill(1.f);
  layer->parameter("bias")->Fill(0.f);
  auto x = Input(GetDevice(), {1, 2, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8});
  auto y = layer->Forward({x})[0];
  Expect(y, {10, 26});
  y->Backward(Input(GetDevice(), {1, 2, 1, 1}, {2, -1}));
  Expect(x->grad(), {2, 2, 2, 2, -1, -1, -1, -1});
  Expect(layer->parameter("weight")->grad(), {2, 4, 6, 8, -5, -6, -7, -8});
  Expect(layer->parameter("bias")->grad(), {2, -1});
  optimizers::SGD step(layer->Parameters(), 0.5f);
  step.Step();
  Expect(layer->parameter("bias"), {-1, 0.5});
}
TEST_P(VisionTest, GroupedPointwise) {
  auto layer = std::make_shared<nn::Conv2d>(4, 4, 1, 1, 0, 2, false);
  layer->To(GetDevice());
  layer->parameter("weight")->Fill(1.f);
  auto x = Input(GetDevice(), {1, 4, 1, 1}, {1, 2, 4, 8});
  auto y = layer->Forward({x})[0];
  Expect(y, {3, 3, 12, 12});
  y->Backward(Input(GetDevice(), {1, 4, 1, 1}, {1, 2, 3, 4}));
  Expect(x->grad(), {3, 3, 7, 7});
  Expect(layer->parameter("weight")->grad(), {1, 2, 2, 4, 12, 24, 16, 32});
}
TEST_P(VisionTest, StrideAndPadding) {
  auto layer = std::make_shared<nn::Conv2d>(1, 1, 3, 2, 1, 1, false);
  layer->To(GetDevice());
  layer->parameter("weight")->Fill(1.f);
  auto x = Input(GetDevice(), {1, 1, 3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9});
  auto y = layer->Forward({x})[0];
  Expect(y, {12, 16, 24, 28});
  y->Backward(Input(GetDevice(), {1, 1, 2, 2}, {1, 1, 1, 1}));
  Expect(x->grad(), {1, 2, 1, 2, 4, 2, 1, 2, 1});
  Expect(layer->parameter("weight")->grad(), {5, 10, 5, 10, 20, 10, 5, 10, 5});
}
TEST_P(VisionTest, BatchNormStateAndGrad) {
  auto layer = std::make_shared<nn::BatchNorm2d>(1, 1e-5f, 0.5f);
  layer->To(GetDevice());
  auto x = Input(GetDevice(), {1, 1, 1, 2}, {1, 3});
  auto y = layer->Forward({x})[0];
  Expect(y, {-1, 1});
  y->Backward(Input(GetDevice(), {1, 1, 1, 2}, {1, 3}));
  Expect(x->grad(), {-1e-5f, 1e-5f}, 2e-6f);
  Expect(layer->parameter("weight")->grad(), {2}, 2e-5f);
  Expect(layer->parameter("bias")->grad(), {4});
  EXPECT_EQ(layer->Parameters().size(), 2u);
  EXPECT_EQ(layer->Buffers().size(), 2u);
  Expect(layer->StateDict().at("running_mean"), {1});
  Expect(layer->StateDict().at("running_var"), {1.5f});
  layer->Eval();
  auto z = Input(GetDevice(), {1, 1, 1, 2}, {1, 3});
  auto q = layer->Forward({z})[0];
  const float r = 1.f / std::sqrt(1.50001f);
  Expect(q, {0, 2 * r});
  q->Backward(Input(GetDevice(), {1, 1, 1, 2}, {1, 2}));
  Expect(z->grad(), {r, 2 * r});
  Expect(layer->StateDict().at("running_var"), {1.5f});
}
TEST_P(VisionTest, PoolAndFlatten) {
  auto x = Input(GetDevice(), {1, 1, 3, 3}, {1, 2, 3, 4, 9, 6, 7, 8, 5});
  auto y = nn::MaxPool2d(2, 1).Forward({x})[0];
  Expect(y, {9, 9, 9, 9});
  auto z = nn::Flatten().Forward(nn::AdaptiveAvgPool2d().Forward({y}))[0];
  ASSERT_EQ(z->Dims(), (std::vector<int64_t>{1, 1}));
  z->Backward(Input(GetDevice(), {1, 1}, {2}));
  Expect(x->grad(), {0, 0, 0, 0, 2, 0, 0, 0, 0});
}
TEST_P(VisionTest, ReluBoundsAndResidual) {
  auto x = Input(GetDevice(), {1, 5}, {-1, 0, 1, 6, 7});
  auto y = nn::ReLU().Forward({x})[0]->Add(nn::ReLU6().Forward({x})[0]);
  Expect(y, {0, 0, 2, 12, 13});
  y->Backward(Input(GetDevice(), {1, 5}, {1, 1, 1, 1, 1}));
  Expect(x->grad(), {0, 0, 2, 1, 1});
}
INFINI_TRAIN_REGISTER_TEST(VisionTest);
}  // namespace
}  // namespace infini_train
