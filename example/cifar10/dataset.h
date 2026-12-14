#pragma once
#include <cstdint>
#include <filesystem>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include "infini_train/include/device.h"
namespace infini_train {
class Tensor;
}
namespace infini_train::cifar10 {
class Dataset {
 public:
  Dataset(const std::filesystem::path& root, bool train, int generated = 0);
  int Size() const;
  std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> Batch(
      const int* indices, int count, Device device,
      std::mt19937* rng = nullptr) const;

 private:
  std::vector<uint8_t> data_;
};
}  // namespace infini_train::cifar10
