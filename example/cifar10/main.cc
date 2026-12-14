#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numbers>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifdef USE_CUDA
#include <stddef.h>

#include <cuda_runtime.h>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/runtime_common.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

#include <driver_types.h>
#endif

#include "gflags/gflags.h"
#include "glog/logging.h"

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/parallel/comm.h"
#include "infini_train/include/nn/parallel/ddp/distributed_data_parallel.h"
#include "infini_train/include/nn/parallel/ddp/distributed_data_parallel_config.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/model_parallel_config.h"
#include "infini_train/include/nn/parallel/process_group.h"
#include "infini_train/include/nn/parallel/rank.h"
#include "infini_train/include/nn/parallel/reduce_op_type.h"
#include "infini_train/include/nn/parallel/utils.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "example/cifar10/dataset.h"
#include "example/cifar10/net.h"
#include "example/cifar10/state.h"

DEFINE_bool(cuda_graph, false,
            "Replay a complete CUDA update after one eager step on a single "
            "GPU or two eager steps in DDP each epoch");
DEFINE_double(grad_scaler_init_scale, 65536., "Initial FP16 loss scale");
DEFINE_int32(grad_scaler_growth_interval, 2000,
             "Finite updates before doubling the FP16 scale");
DEFINE_string(
    dtype, "float32",
    "Training precision: float32, bfloat16 or float16 (CUDA only for AMP)");
DEFINE_string(model, "resnet18", "resnet18 or mobilenetv2");
DEFINE_bool(trace_layers, false,
            "Save the first training step's layer outputs under --dump");
DEFINE_string(benchmark, "",
              "Replay one resident batch and export its PyTorch inputs here");
DEFINE_string(device, "cpu", "cpu or cuda");
DEFINE_string(data, "cifar-10-batches-bin", "CIFAR-10 binary batch directory");
DEFINE_int32(bench_image_size, 0,
             "Use a resident square RGB batch filled with 0.25 and label 1, "
             "for benchmarking only");
DEFINE_int32(
    eval_batch_size, 0,
    "Evaluation batch size on rank zero, defaults to local train batch");
DEFINE_int32(ddp_bucket_mb, 0,
             "Gradient bucket target in MiB (0 uses the default)");
DEFINE_int32(batch_size, 128, "Global batch size");
DEFINE_int32(epochs, 20, "Cosine schedule horizon");
DEFINE_int32(steps, 0, "Limit steps per epoch (0 runs the whole split)");
DEFINE_int32(stop_after_epoch, 0,
             "Stop at this completed epoch without changing the schedule");
DEFINE_int32(warmup, 0, "Steps excluded from throughput");
DEFINE_int32(eval_batches, 0, "Limit evaluation batches (0 all, -1 skip)");
DEFINE_int32(seed, 42, "Seed for weights, sampler and augmentation");
DEFINE_double(lr, 0.1, "Starting learning rate");
DEFINE_double(momentum, 0.9, "SGD momentum");
DEFINE_double(weight_decay, 0.0005, "Coupled L2 regularization");
DEFINE_bool(augment, true, "Zero-pad by four, random crop and horizontal flip");
DEFINE_bool(synthetic, false,
            "Use deterministic random samples for smoke tests only");
DEFINE_string(save, "", "Checkpoint directory updated after each epoch");
DEFINE_string(resume, "", "Checkpoint directory to restore");
DEFINE_bool(eval_only, false, "Evaluate restored weights");
DEFINE_string(
    dump, "",
    "Export topology, inputs, gradients and states for reference comparison");
DEFINE_string(indices, "", "Write this rank's sample indices per epoch");
DEFINE_string(replay_indices, "",
              "Replay one unaugmented local batch from a sampler log for "
              "gradient verification");
DEFINE_int32(log_interval, 50,
             "Print train metrics every N steps (0 disables)");
namespace infini_train::cifar10 {
namespace {
namespace fs = std::filesystem;
namespace parallel = nn::parallel;
namespace global = parallel::global;
using T = std::shared_ptr<Tensor>;
using Clock = std::chrono::steady_clock;
#ifdef USE_CUDA
// An epoch owns the graph because SGD captures its learning rate by value.
// Optimizer state and BN buffers are persistent. All intermediate tensors,
// including gradients, must die inside the capture.
class StepGraph final {
 public:
  StepGraph() = default;
  StepGraph(const StepGraph&) = delete;
  StepGraph& operator=(const StepGraph&) = delete;
  ~StepGraph() {
    if (exec_) CUDA_CHECK(cudaGraphExecDestroy(exec_));
    if (graph_) CUDA_CHECK(cudaGraphDestroy(graph_));
  }

  template <typename Step>
  T Run(const T& x, const T& y, Optimizer& opt, Step&& step) {
    if (!exec_) {
      auto dev = x->GetDevice();
      stream_ = dynamic_cast<core::cuda::CudaStream*>(
                    core::GetDeviceGuardImpl(dev.type())->GetStream(dev))
                    ->cuda_stream();
      x_ = x;
      y_ = y;
      loss_ = std::make_shared<Tensor>(std::vector<int64_t>{},
                                       DataType::kFLOAT32, dev);
      opt.ZeroGrad();
      CUDA_CHECK(cudaStreamSynchronize(stream_));
      CUDA_CHECK(
          cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
      loss_->CopyFrom(step(x_, y_));
      opt.ZeroGrad();
      CUDA_CHECK(cudaStreamEndCapture(stream_, &graph_));
      CUDA_CHECK(cudaGraphInstantiate(&exec_, graph_, 0));
    } else {
      if (x_.get() != x.get()) x_->CopyFrom(x);
      if (y_.get() != y.get()) y_->CopyFrom(y);
    }
    CUDA_CHECK(cudaGraphLaunch(exec_, stream_));
    return loss_;
  }

 private:
  T x_, y_, loss_;
  cudaStream_t stream_ = nullptr;
  cudaGraph_t graph_ = nullptr;
  cudaGraphExec_t exec_ = nullptr;
};
#endif

void Sync(Device device) {
  core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
}
float ScalarValue(const T& t) {
  auto host = t->To(Device());
  Sync(t->GetDevice());
  return *static_cast<const float*>(host.DataPtr());
}
void Evaluate(Network& model, const Dataset& test, Device device, int batch,
              int epoch, const fs::path& dump) {
  autograd::NoGradGuard guard;
  model.Eval();
  int count = 0, correct = 0;
  double loss = 0;
  std::vector<int> ids(test.Size());
  std::iota(ids.begin(), ids.end(), 0);
  nn::CrossEntropyLoss criterion;
  while (count < test.Size() &&
         (FLAGS_eval_batches == 0 || count / batch < FLAGS_eval_batches)) {
    int n = std::min(batch, test.Size() - count);
    auto [x, y] = test.Batch(ids.data() + count, n, device);
    auto logits = model({x})[0];
    auto l = criterion.Forward({logits, y})[0];
    auto scores = logits->To(Device()), labels = y->To(Device());
    loss += n * ScalarValue(l);
    const auto* p = static_cast<const float*>(scores.DataPtr());
    const auto* target = static_cast<const int64_t*>(labels.DataPtr());
    for (int i = 0; i < n; ++i, p += 10)
      correct += std::max_element(p, p + 10) - p == target[i];
    if (count == 0 && !dump.empty())
      Save(dump / ("eval-" + std::to_string(epoch) + ".bin"),
           {{"x", x}, {"y", y}, {"logits", logits}, {"loss", l}});
    count += n;
  }
  CHECK(count > 0 && std::isfinite(loss));
  std::cout << "eval epoch=" << epoch << " samples=" << count
            << " test_loss=" << loss / count
            << " top1=" << 100.0 * correct / count << std::endl;
}
void Run() {
  parallel::ModelParallelConfig config;
  config.expert_tensor_parallel_size = 1;
  global::InitAllEnv(1, config);
  parallel::Rank rank(global::GetGlobalProcRank(), 0, global::GetNprocPerNode(),
                      1);
  int id = rank.GlobalRank(), world = global::GetDataParallelSize();
  global::thread_global_rank = id;
  CHECK(FLAGS_device == "cpu" || FLAGS_device == "cuda");
  CHECK(FLAGS_batch_size > 0 && FLAGS_batch_size <= 50000 &&
        FLAGS_batch_size % world == 0);
  CHECK(FLAGS_epochs > 0 && FLAGS_steps >= 0 && FLAGS_warmup >= 0 &&
        FLAGS_eval_batches >= -1 && FLAGS_log_interval >= 0);
  CHECK(FLAGS_stop_after_epoch >= 0 && FLAGS_stop_after_epoch <= FLAGS_epochs);
  CHECK(!FLAGS_eval_only || (!FLAGS_resume.empty() && FLAGS_eval_batches >= 0));
  CHECK(FLAGS_eval_batch_size >= 0 && FLAGS_eval_batch_size <= 10000);
  CHECK(FLAGS_bench_image_size == 0 || FLAGS_bench_image_size == 32 ||
        FLAGS_bench_image_size == 224);
  const bool constant = FLAGS_bench_image_size > 0;
  const bool bench = !FLAGS_benchmark.empty() || constant;
  if (bench) {
    CHECK(FLAGS_epochs == 1 && FLAGS_steps > 0 && FLAGS_save.empty() &&
          FLAGS_resume.empty() && FLAGS_dump.empty() && FLAGS_indices.empty() &&
          FLAGS_eval_batches == -1);
  }
  CHECK(world == 1 || FLAGS_device == "cuda");
  CHECK(FLAGS_ddp_bucket_mb >= 0 && FLAGS_ddp_bucket_mb <= 1024);
  if (FLAGS_cuda_graph) {
    CHECK(FLAGS_device == "cuda" && FLAGS_dump.empty() && !FLAGS_eval_only)
        << "CUDA graph requires CUDA training without diagnostic dumps";
  }
  Device device = FLAGS_device == "cpu" ? Device()
                                        : Device(Device::DeviceType::kCUDA,
                                                 global::GetDeviceIndex(0));
  CHECK(Dispatcher::Instance().HasKernel({device.type(), "VisionForward"}))
      << "Build with cuDNN for CUDA";
  core::DeviceGuard guard(device);
  auto* impl = core::GetDeviceGuardImpl(device.type());
  const int batch = FLAGS_batch_size / world;
  if (FLAGS_bench_image_size == 224) CHECK_LE(batch, 128);
  const int eval_batch = FLAGS_eval_batch_size ? FLAGS_eval_batch_size : batch;
  const std::string suffix = "rank" + std::to_string(id);
  CHECK(FLAGS_dtype == "float32" || FLAGS_dtype == "bfloat16" ||
        FLAGS_dtype == "float16");
  const auto dtype = FLAGS_dtype == "bfloat16"
                         ? DataType::kBFLOAT16
                         : (FLAGS_dtype == "float16" ? DataType::kFLOAT16
                                                     : DataType::kFLOAT32);
  if (dtype != DataType::kFLOAT32) {
    CHECK(FLAGS_device == "cuda" && !FLAGS_trace_layers)
        << "AMP requires CUDA and cannot trace fused layers";
  }
  auto model = std::make_shared<Network>(FLAGS_model, FLAGS_seed, dtype);
  model->To(device);
  auto params = model->NamedParameters();
  optimizers::MomentumSGD opt(params, FLAGS_lr, FLAGS_momentum,
                              FLAGS_weight_decay);
  State state = model->StateDict();
  state.merge(opt.StateDict());
  T scale, tracker;
  if (dtype == DataType::kFLOAT16) {
    const float initial = static_cast<float>(FLAGS_grad_scaler_init_scale);
    CHECK(std::isnormal(initial) && initial > 0 &&
          FLAGS_grad_scaler_growth_interval > 0 &&
          FLAGS_grad_scaler_growth_interval <= (1 << 24));
    scale = std::make_shared<Tensor>(std::vector<int64_t>{}, DataType::kFLOAT32,
                                     device);
    tracker = std::make_shared<Tensor>(std::vector<int64_t>{3},
                                       DataType::kFLOAT32, device);
    scale->Fill(initial);
    tracker->Fill(0.f);
    state.emplace("amp.scale", scale);
    state.emplace("amp.tracker", tracker);
  }
  std::ostringstream settings;
  settings << std::setprecision(17) << FLAGS_model << " " << FLAGS_epochs << " "
           << FLAGS_batch_size << " " << FLAGS_steps << " " << FLAGS_seed << " "
           << FLAGS_augment << " " << FLAGS_synthetic << " " << FLAGS_lr << " "
           << FLAGS_momentum << " " << FLAGS_weight_decay << " " << world << " "
           << id;
  if (dtype != DataType::kFLOAT32) settings << " " << FLAGS_dtype;
  if (scale)
    settings << " " << FLAGS_grad_scaler_init_scale << " "
             << FLAGS_grad_scaler_growth_interval;
  Progress progress;
  progress.shuffle.seed(FLAGS_seed);
  progress.augment.seed(static_cast<unsigned>(FLAGS_seed) + 1 + id);
  if (!FLAGS_resume.empty())
    progress = Restore(fs::path(FLAGS_resume) / (suffix + ".bin"), state,
                       settings.str());
  fs::path dump;
  State activations;
  bool trace = FLAGS_trace_layers;
  CHECK(!trace || !FLAGS_dump.empty());
  if (trace) {
    for (auto& [key, layer] : model->NamedModules()) {
      if (key.empty()) continue;
      layer->RegisterForwardPostHook(
          [&, name = key](nn::Module*, const auto&, const auto& outputs) {
            if (trace) activations.emplace(name, outputs.at(0));
          });
    }
  }
  if (!FLAGS_dump.empty() || !FLAGS_benchmark.empty()) {
    dump = fs::path(bench ? FLAGS_benchmark : FLAGS_dump) / suffix;
    fs::create_directories(dump);
    std::ofstream topology(dump / "graph.txt");
    model->Export(topology);
    std::ofstream meta(dump / "config.txt");
    meta << std::setprecision(17) << FLAGS_momentum << " " << FLAGS_weight_decay
         << " " << progress.step << " " << world << "\n";
    Save(dump / "initial.bin", state);
  }
  std::cout << std::setprecision(9) << "model=" << FLAGS_model << " rank=" << id
            << " world=" << world << " device=" << device << " batch=" << batch
            << " synthetic=" << (FLAGS_synthetic || constant)
            << " augment=" << (FLAGS_augment && !constant)
            << " resume_step=" << progress.step << " dtype=" << FLAGS_dtype
            << std::endl;
  std::unique_ptr<Dataset> test;
  if (id == 0 && FLAGS_eval_batches >= 0)
    test = std::make_unique<Dataset>(FLAGS_data, false,
                                     FLAGS_synthetic ? eval_batch : 0);
  if (FLAGS_eval_only) {
    if (test) Evaluate(*model, *test, device, eval_batch, progress.epoch, dump);
    return;
  }
  std::shared_ptr<parallel::DistributedDataParallel> ddp;
  const parallel::ProcessGroup* group = nullptr;
  std::shared_ptr<nn::Module> train = model;
  if (world > 1) {
    auto* factory = parallel::ProcessGroupFactory::Instance(device.type());
    group = factory->GetOrCreate(
        parallel::GetDataParallelWithContextProcessGroupName(id),
        parallel::GetDataParallelWithContextGroupRanks(id));
    parallel::DistributedDataParallelConfig ddp_config;
    // Smaller buckets let MobileNetV2 overlap its FP32 gradient traffic
    // with the remaining reduced-precision backward kernels.
    if (dtype != DataType::kFLOAT32) ddp_config.normal_bucket_cap_mb = 2;
    if (FLAGS_ddp_bucket_mb > 0)
      ddp_config.normal_bucket_cap_mb = FLAGS_ddp_bucket_mb;
    ddp = std::make_shared<parallel::DistributedDataParallel>(model, rank,
                                                              ddp_config);
    train = ddp;
    if (!id)
      std::cout << "ddp_bucket_mb=" << ddp_config.normal_bucket_cap_mb
                << std::endl;
  }
  Dataset data(FLAGS_data, true,
               (FLAGS_synthetic || constant)
                   ? FLAGS_batch_size * std::min(16, 50000 / FLAGS_batch_size)
                   : 0);
  nn::CrossEntropyLoss criterion;
  const int end =
      FLAGS_stop_after_epoch ? FLAGS_stop_after_epoch : FLAGS_epochs;
  const int available = data.Size() / FLAGS_batch_size;
  int steps = FLAGS_steps ? FLAGS_steps : available;
  CHECK(steps > FLAGS_warmup &&
        (bench || FLAGS_synthetic || steps <= available));
  // DDP records gradient order in the first backward and rebuilds the buckets
  // on the next iteration. Capture only after their addresses are stable.
  const int eager_steps = ddp ? 2 : 1;
  if (FLAGS_cuda_graph) CHECK_GT(steps, eager_steps);
  CHECK(progress.epoch < end && progress.step == progress.epoch * steps);
  for (int epoch = progress.epoch; epoch < end; ++epoch) {
    model->Train();
    float lr = FLAGS_lr * 0.5 *
               (1 + std::cos(std::numbers::pi * epoch / FLAGS_epochs));
    opt.set_learning_rate(lr);
    std::vector<int> ids(data.Size());
    std::iota(ids.begin(), ids.end(), 0);
    std::shuffle(ids.begin(), ids.end(), progress.shuffle);
    std::vector<int> shard;
    for (int i = id; i < available * FLAGS_batch_size; i += world)
      shard.push_back(ids[i]);
    if (!FLAGS_replay_indices.empty()) {
      CHECK(world == 1 && FLAGS_steps == 1 && FLAGS_epochs == 1 &&
            !FLAGS_augment && !bench && FLAGS_save.empty() &&
            !FLAGS_dump.empty());
      std::ifstream replay(FLAGS_replay_indices);
      for (int i = 0; i < batch; ++i) {
        CHECK(replay >> shard[i]);
        CHECK(shard[i] >= 0 && shard[i] < data.Size());
      }
    }
    if (!FLAGS_indices.empty()) {
      fs::create_directories(FLAGS_indices);
      std::ofstream index(fs::path(FLAGS_indices) /
                          (suffix + "-" + std::to_string(epoch + 1) + ".txt"));
      for (int i = 0; i < steps * batch; ++i)
        index << shard[i % shard.size()] << "\n";
      CHECK(index);
    }
    std::pair<T, T> fixed;
    if (bench) {
      if (constant) {
        const int side = FLAGS_bench_image_size;
        fixed.first =
            std::make_shared<Tensor>(std::vector<int64_t>{batch, 3, side, side},
                                     DataType::kFLOAT32, device);
        fixed.second = std::make_shared<Tensor>(std::vector<int64_t>{batch},
                                                DataType::kINT64, device);
        fixed.first->Fill(0.25f);
        fixed.second->Fill(int64_t{1});
      } else {
        fixed = data.Batch(shard.data(), batch, device,
                           FLAGS_augment ? &progress.augment : nullptr);
      }
      if (!dump.empty())
        Save(dump / "batch.bin", {{"x", fixed.first}, {"y", fixed.second}});
      dump.clear();
      std::cout << "benchmark=resident_batch image_size="
                << (constant ? FLAGS_bench_image_size : 32)
                << " constant=" << constant << std::endl;
    }
    Clock::time_point begin;
    auto total = std::make_shared<Tensor>(std::vector<int64_t>{},
                                          DataType::kFLOAT32, device);
    total->Fill(0.f);
    const auto accumulate =
        Dispatcher::Instance().GetKernel({device.type(), "AccumulateGrad"});
#ifdef USE_CUDA
    StepGraph graph;
#endif
    auto step = [&](const T& x, const T& y) {
      opt.ZeroGrad();
      auto logits = (*train)({x})[0];
      if (trace) {
        Save(dump / "layers.bin", activations);
        activations.clear();
        trace = false;
      }
      auto loss = criterion.Forward({logits, y})[0];
      loss->Backward(scale);
      if (ddp) ddp->FinishGradSync();
      // Export unscaled gradients even for FP16.
      if (scale)
        opt.StepScaled(scale.get(), tracker.get(),
                       FLAGS_grad_scaler_growth_interval);
      else
        opt.Step();
      const std::string stem =
          dump.empty() ? std::string() : std::to_string(progress.step);
      if (!dump.empty()) {
        State snapshot = {
            {"x", x},
            {"y", y},
            {"logits", logits},
            {"loss", loss},
            {"lr", std::make_shared<Tensor>(&lr, std::vector<int64_t>{1},
                                            DataType::kFLOAT32)}};
        for (const auto& [name, p] : params)
          snapshot.emplace("grad." + name, p->grad());
        Save(dump / (stem + ".bin"), snapshot);
      }
      if (!dump.empty()) Save(dump / (stem + "-after.bin"), state);
      // Keep the running sum on device. Only reporting boundaries need
      // a host synchronization or a separate scalar collective.
      accumulate.Call<void, const T&, float, const T&>(loss, 1.f, total);
      return loss;
    };
    float skipped_before = 0;
    for (int s = 0; s < steps; ++s) {
      if (s == FLAGS_warmup) {
        if (tracker) {
          auto host = tracker->To(Device());
          Sync(device);
          skipped_before = static_cast<const float*>(host.DataPtr())[1];
        }
        if (group && FLAGS_warmup > 0) {
          auto ready = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                                DataType::kFLOAT32, device);
          ready->Fill(1.f);
          parallel::comm::AllReduce(ready, parallel::comm::ReduceOpType::kSum,
                                    group);
        }
        Sync(device);
        impl->ResetMemPoolHighWatermarks(device);
        begin = Clock::now();
      }
      auto [x, y] =
          bench ? fixed
                : data.Batch(&shard[(s % available) * batch], batch, device,
                             FLAGS_augment ? &progress.augment : nullptr);
      ++progress.step;
      T loss;
#ifdef USE_CUDA
      if (FLAGS_cuda_graph && s >= eager_steps) {
        loss = graph.Run(x, y, opt, step);
      } else
#endif
      {
        loss = step(x, y);
      }
      if (FLAGS_log_interval > 0 &&
          ((s + 1) % FLAGS_log_interval == 0 || s == 0)) {
        if (group)
          parallel::comm::AllReduce(loss, parallel::comm::ReduceOpType::kAvg,
                                    group);
        float value = ScalarValue(loss);
        CHECK(std::isfinite(value))
            << "Nonfinite loss at step " << progress.step;
        if (id == 0)
          std::cout << "step=" << progress.step << " epoch=" << epoch + 1
                    << " lr=" << lr << " loss=" << value << std::endl;
      }
    }
    Sync(device);
    double seconds =
        std::chrono::duration<double>(Clock::now() - begin).count();
    auto [used, reserved] = impl->GetMemPoolPeakMB(device);
    if (group)
      parallel::comm::AllReduce(total, parallel::comm::ReduceOpType::kAvg,
                                group);
    float average = ScalarValue(total) / steps;
    CHECK(std::isfinite(average));
    progress.epoch = epoch + 1;
#ifdef USE_CUDA
    if (FLAGS_cuda_graph) {
      size_t bytes = 0;
      CUDA_CHECK(cudaDeviceGetGraphMemAttribute(
          device.index(), cudaGraphMemAttrUsedMemHigh, &bytes));
      std::cout << "cuda_graph=1 graph_peak_mib=" << (bytes / (1024 * 1024))
                << std::endl;
    }
#endif
    if (scale) {
      auto host = tracker->To(Device());
      float factor = ScalarValue(scale);
      auto* counts = static_cast<const float*>(host.DataPtr());
      std::cout << "scaler rank=" << id << " epoch=" << progress.epoch
                << " scale=" << factor << " growth=" << counts[0]
                << " skipped=" << counts[1]
                << " timed_skipped=" << counts[1] - skipped_before << std::endl;
    }
    if (!id)
      std::cout << "train epoch=" << progress.epoch << " step=" << progress.step
                << " lr=" << lr << " loss=" << average
                << " measured_steps=" << steps - FLAGS_warmup
                << " seconds=" << seconds << " images_per_second="
                << (steps - FLAGS_warmup) * FLAGS_batch_size / seconds
                << " peak_mb=" << used << " reserved_mb=" << reserved
                << std::endl;
    if (test) Evaluate(*model, *test, device, eval_batch, progress.epoch, dump);
    if (!FLAGS_save.empty())
      Save(fs::path(FLAGS_save) / (suffix + ".bin"), state, progress,
           settings.str());
    if (group) {
      auto ready = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                            DataType::kFLOAT32, device);
      ready->Fill(1.0f);
      parallel::comm::AllReduce(ready, parallel::comm::ReduceOpType::kSum,
                                group);
      CHECK_EQ(ScalarValue(ready), world);
    }
  }
}
}  // namespace
}  // namespace infini_train::cifar10
int main(int argc, char** argv) {
  google::InitGoogleLogging(argv[0]);
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  infini_train::cifar10::Run();
  google::ShutdownGoogleLogging();
  return 0;
}
