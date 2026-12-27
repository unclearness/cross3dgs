#pragma once

#include <filesystem>
#include <string>

#include "cross3dgs/instant/trainer.h"

namespace cross3dgs::instant {

// Shared by the training CLI, Android JNI and the iOS apps. The unified
// interface counts actual optimizer updates. The legacy trainer stores
// the exclusive end iteration in TrainOptions.
struct RunOptions {
    SceneOptions scene;
    TrainOptions train;
    uint32_t repeat = 1;
    bool render_train = false;
    bool legacy_images = false;
    bool print_summary = false;
    std::filesystem::path benchmark;
    std::filesystem::path images;
    std::filesystem::path ply;
    std::filesystem::path checkpoint;

    RunOptions();
    void setUpdates(uint32_t count);
};

struct RunResult {
    TrainResult training;
    bool test_set = false;
    size_t views = 0;
    double mean_psnr = 0.0;
    double global_psnr = 0.0;
    double mean_l1 = 0.0;
    double fps = 0.0;
    double load_seconds = 0.0;
    double prepare_seconds = 0.0;
    double evaluation_seconds = 0.0;
    double export_seconds = 0.0;
    double wall_seconds = 0.0;
    uint64_t device_bytes = 0;
};

RunOptions MobileOptions(const std::filesystem::path& scene,
                         const std::string& images, const std::string& sparse,
                         const std::filesystem::path& output, uint32_t updates,
                         uint32_t capacity, uint32_t pair_capacity, uint32_t seed);

// Platform adapters provide display and cancellation callbacks. A zero
// interval keeps headless runs free from preview readbacks.
struct MobileCallbacks {
    uint32_t every = 25;
    bool panels = true;
    std::function<bool()> cancelled;
    std::function<void(int, int, float, double)> progress;
    std::function<void(const TrainingPreviewLayout&)> layout;
    std::function<void(const FloatImage&)> show;
};

RunResult RunMobile(const RunOptions& options, const MobileCallbacks& callbacks);
std::string CompletionMessage(const RunResult& result);

// The completion report is written last. A failed run never publishes a
// successful report for a partially trained model.
RunResult Run(const RunOptions& options, const TrainingCallbacks& callbacks = {});

}  // namespace cross3dgs::instant
