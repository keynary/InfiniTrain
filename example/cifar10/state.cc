#include "example/cifar10/state.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

namespace infini_train::cifar10 {
namespace {
std::vector<std::string> Keys(const State& tensors) {
  std::vector<std::string> keys;
  for (const auto& [name, t] : tensors) {
    CHECK(t &&
          (t->Dtype() == DataType::kFLOAT32 || t->Dtype() == DataType::kINT64))
        << name;
    keys.push_back(name);
  }
  std::sort(keys.begin(), keys.end());
  return keys;
}
std::string Header(const std::string& name, const Tensor& t) {
  std::ostringstream out;
  out << name << " " << (t.Dtype() == DataType::kFLOAT32 ? "f4" : "i8") << " "
      << t.SizeInBytes();
  for (auto dim : t.Dims()) out << " " << dim;
  return out.str();
}
}  // namespace
void Save(const std::filesystem::path& path, const State& tensors,
          const Progress& progress, const std::string& config) {
  if (!path.parent_path().empty())
    std::filesystem::create_directories(path.parent_path());
  auto tmp = path.string() + ".tmp";
  std::ofstream out(tmp, std::ios::binary);
  CHECK(out) << tmp;
  out << "CIFAR1 " << config << "\n"
      << progress.epoch << " " << progress.step << "\n";
  if (config != "dump")
    out << progress.shuffle << "\n" << progress.augment << "\n";
  out << tensors.size() << "\n";
  for (const auto& name : Keys(tensors)) {
    auto t = tensors.at(name);
    if (!t->IsContiguous()) t = t->Contiguous();
    out << Header(name, *t) << "\n";
    Tensor cpu(t->Dims(), t->Dtype(), Device());
    cpu.CopyFrom(t);
    auto dev = t->GetDevice();
    core::GetDeviceGuardImpl(dev.type())->SynchronizeDevice(dev);
    out.write(static_cast<const char*>(cpu.DataPtr()), cpu.SizeInBytes());
  }
  out.close();
  CHECK(out) << path;
  std::filesystem::rename(tmp, path);
}
Progress Restore(const std::filesystem::path& path, const State& tensors,
                 const std::string& config) {
  std::ifstream in(path, std::ios::binary);
  CHECK(in) << path;
  std::string line;
  std::getline(in, line);
  CHECK_EQ(line, "CIFAR1 " + config) << "Training configuration mismatch";
  Progress p;
  CHECK(in >> p.epoch >> p.step >> p.shuffle >> p.augment);
  CHECK(p.epoch >= 0 && p.step >= 0);
  std::getline(in, line);
  std::getline(in, line);
  CHECK_EQ(line, std::to_string(tensors.size()));
  for (const auto& name : Keys(tensors)) {
    auto t = tensors.at(name);
    std::getline(in, line);
    CHECK_EQ(line, Header(name, *t));
    Tensor cpu(t->Dims(), t->Dtype(), Device());
    CHECK(in.read(static_cast<char*>(cpu.DataPtr()), cpu.SizeInBytes()))
        << name;
    t->CopyFrom(cpu);
    auto dev = t->GetDevice();
    core::GetDeviceGuardImpl(dev.type())->SynchronizeDevice(dev);
  }
  CHECK_EQ(in.peek(), std::ifstream::traits_type::eof());
  return p;
}
}  // namespace infini_train::cifar10
