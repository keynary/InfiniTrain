#pragma once
#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>

namespace infini_train {
class Tensor;
}
namespace infini_train::cifar10 {
using State = std::unordered_map<std::string, std::shared_ptr<Tensor>>;
struct Progress {
  int epoch = 0, step = 0;
  std::mt19937 shuffle, augment;
};
void Save(const std::filesystem::path& path, const State& tensors,
          const Progress& progress = {}, const std::string& config = "dump");
Progress Restore(const std::filesystem::path& path, const State& tensors,
                 const std::string& config);
}  // namespace infini_train::cifar10
