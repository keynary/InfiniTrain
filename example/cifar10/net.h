#pragma once
#include <iosfwd>
#include <memory>
#include <string>
#include <vector>

#include "infini_train/include/datatype.h"
#include "infini_train/include/nn/modules/module.h"
namespace infini_train {
class Tensor;
}
namespace infini_train::cifar10 {
// Input is node 0. The same graph drives the C++ model and the reference
// export.
class Network final : public nn::Module {
 public:
  Network(const std::string& model, unsigned seed,
          DataType dtype = DataType::kFLOAT32);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>>& inputs) override;
  void Export(std::ostream& out) const;

 private:
  struct Node {
    std::string name, op;
    int input, skip, ci, co, k, stride, groups;
  };
  int Layer(std::shared_ptr<nn::Module> layer, const std::string& op, int input,
            int ci = 0, int co = 0, int k = 0, int stride = 1, int groups = 1,
            int skip = -1);
  int ConvBN(int input, int ci, int co, int k, int stride = 1, int groups = 1);
  int Relu(int input, bool clipped = false);
  int Residual(int input, int skip);
  int Resnet();
  int MobileNet();
  DataType dtype_;
  std::vector<Node> nodes_;
  std::vector<int> uses_{0};
};
}  // namespace infini_train::cifar10
