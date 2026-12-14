#include "example/cifar10/dataset.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <ostream>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

namespace infini_train::cifar10 {
namespace {
constexpr int kBytes = 3073, kRecords = 10000;
constexpr float kMean[] = {0.4914f, 0.4822f, 0.4465f},
                kStd[] = {0.2470f, 0.2435f, 0.2616f};
}  // namespace
Dataset::Dataset(const std::filesystem::path& root, bool train, int generated) {
  if (generated) {
    data_.resize(static_cast<size_t>(generated) * kBytes);
    std::mt19937 random(train ? 17 : 19);
    for (auto& value : data_) value = static_cast<uint8_t>(random());
    for (int i = 0; i < generated; ++i) data_[i * kBytes] = i % 10;
    return;
  }
  for (int i = 1; i <= (train ? 5 : 1); ++i) {
    auto path = root / (train ? "data_batch_" + std::to_string(i) + ".bin"
                              : "test_batch.bin");
    std::ifstream file(path, std::ios::binary);
    CHECK(file) << "Missing CIFAR-10 binary batch " << path;
    const auto offset = data_.size();
    data_.resize(offset + kBytes * kRecords);
    CHECK(file.read(reinterpret_cast<char*>(data_.data() + offset),
                    kRecords * kBytes) &&
          file.peek() == std::ifstream::traits_type::eof())
        << "Invalid size " << path;
    for (int j = 0; j < kRecords; ++j) CHECK_LT(data_[offset + j * kBytes], 10);
  }
}
int Dataset::Size() const { return static_cast<int>(data_.size() / kBytes); }
std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> Dataset::Batch(
    const int* ids, int n, Device device, std::mt19937* rng) const {
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{n, 3, 32, 32},
                                    DataType::kFLOAT32, Device());
  auto y = std::make_shared<Tensor>(std::vector<int64_t>{n}, DataType::kINT64,
                                    Device());
  auto* out = static_cast<float*>(x->DataPtr());
  std::uniform_int_distribution<int> crop(0, 8);
  for (int i = 0; i < n; ++i) {
    CHECK(ids[i] >= 0 && ids[i] < Size());
    const auto* src = data_.data() + ids[i] * kBytes;
    static_cast<int64_t*>(y->DataPtr())[i] = *src++;
    const int top = rng ? crop(*rng) - 4 : 0, left = rng ? crop(*rng) - 4 : 0;
    const bool flip = rng && ((*rng)() & 1);
    for (int c = 0; c < 3; ++c) {
      const float scale = 1.f / (255.f * kStd[c]), offset = -kMean[c] / kStd[c];
      for (int h = 0; h < 32; ++h, out += 32) {
        int row = h + top;
        for (int w = 0; w < 32; ++w) {
          int col = (flip ? 31 - w : w) + left;
          int value = row >= 0 && row < 32 && col >= 0 && col < 32
                          ? src[(32 * c + row) * 32 + col]
                          : 0;
          out[w] = value * scale + offset;
        }
      }
    }
  }
  if (device == Device()) return {x, y};
  return {std::make_shared<Tensor>(x->To(device)),
          std::make_shared<Tensor>(y->To(device))};
}
}  // namespace infini_train::cifar10
