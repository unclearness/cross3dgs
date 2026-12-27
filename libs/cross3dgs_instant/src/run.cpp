#include "cross3dgs/instant/run.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

#include <stb_image_write.h>

namespace cross3dgs::instant {
namespace {

using Clock = std::chrono::steady_clock;

double Seconds(Clock::time_point begin) {
    return std::chrono::duration<double>(Clock::now() - begin).count();
}

void CheckCancelled(const TrainingCallbacks& callbacks) {
    if (callbacks.cancelled && callbacks.cancelled()) {
        throw std::runtime_error("InstantGS training cancelled");
    }
}

void CheckCapacity(const TrainResult& result) {
    if (result.pair_overflow) throw std::runtime_error("pair overflow: increase the pair capacity");
    if (result.gaussian_overflow) throw std::runtime_error("increase the Gaussian capacity");
    if (result.probe_overflow) throw std::runtime_error("frequency probe buffer overflow");
    if (result.large_overflow) throw std::runtime_error("large projection buffer overflow");
    if (result.split_clamped) throw std::runtime_error("structure split exceeded the child limit");
}

void PrintTraining(const TrainResult& result, bool verbose) {
    if (verbose) {
        std::printf("raster backward: %s, training raster: %s\n",
                    result.used_cooperative_matrix ? "cooperative matrix" :
                    result.used_subgroup_backward ? "subgroup" : "scalar",
                    result.used_fast_raster ? "fast" : "strict");
    }
    std::printf("train: %.6f s, %u Gaussians (peak %u), peak pairs "
                "%u, peak large splats %u%s%s%s%s%s\n",
                result.train_seconds, result.gaussians,
                result.peak_gaussians, result.peak_pairs,
                result.peak_large_splats,
                result.large_overflow ? ", LARGE QUEUE OVERFLOW" : "",
                result.pair_overflow ? ", PAIR OVERFLOW" : "",
                result.gaussian_overflow ? ", GAUSSIAN OVERFLOW" : "",
                result.probe_overflow ? ", PROBE OVERFLOW" : "",
                result.split_clamped ? ", SPLIT CLAMPED" : "");
    for (const auto& phase : result.phases) {
        double total = 0.0;
        for (const auto& timing : phase.timings) {
            total += timing.gpu_microseconds;
        }
        const double steps = static_cast<double>(
                phase.last_iteration - phase.first_iteration + 1);
        std::printf("  phase %u-%u (%ux%u x%u): %.1f ms, %.0f us/it:",
                    phase.first_iteration, phase.last_iteration,
                    phase.width, phase.height, phase.views,
                    total * 1e-3, total / steps);
        for (const char* label :
             {"project.comp", "step_project.comp", "project_large.comp",
              "sort_upsweep.comp", "sort_spine.comp", "sort_downsweep.comp",
              "raster_forward.comp", "loss.comp", "raster_backward.comp",
              "step.comp"}) {
            for (const auto& timing : phase.timings) {
                if (timing.label == label) {
                    std::printf(" %s %.0f",
                                timing.label
                                        .substr(0,
                                                timing.label.size() - 5)
                                        .c_str(),
                                timing.gpu_microseconds / steps);
                }
            }
        }
        std::printf("\n");
    }
    for (const auto& timing : result.timings) {
        if (timing.calls == 0) {
            continue;
        }
        std::printf("  %-28s %9.3f ms  %6llu calls  %8.2f us/call\n",
                    timing.label.c_str(),
                    timing.gpu_microseconds * 1e-3,
                    static_cast<unsigned long long>(timing.calls),
                    timing.gpu_microseconds /
                            static_cast<double>(timing.calls));
    }
}

void SavePng(const std::filesystem::path& path, uint32_t width,
             uint32_t height, const uint8_t* rgb) {
    if (!stbi_write_png(path.string().c_str(), static_cast<int>(width),
                        static_cast<int>(height), 3, rgb,
                        static_cast<int>(width * 3))) {
        throw std::runtime_error("cannot write " + path.string());
    }
}

std::vector<uint8_t> UnpackRgb(const ImageStack& stack, size_t index) {
    const size_t pixels = stack.pixelsPerImage();
    const uint32_t* in = stack.image(index);
    std::vector<uint8_t> rgb(pixels * 3);
    for (size_t p = 0; p < pixels; p++) {
        rgb[3 * p] = static_cast<uint8_t>(in[p] & 255u);
        rgb[3 * p + 1] = static_cast<uint8_t>((in[p] >> 8) & 255u);
        rgb[3 * p + 2] = static_cast<uint8_t>((in[p] >> 16) & 255u);
    }
    return rgb;
}

double Psnr(double mse) {
    return mse > 0.0 ? -10.0 * std::log10(mse) : 99.0;
}

void Evaluate(Trainer& trainer, const SceneData& scene,
              const RunOptions& options, bool save_images,
              const TrainingCallbacks& callbacks, RunResult& summary) {
    const bool test = summary.test_set;
    const ImageStack& targets = test ? scene.test_images : scene.train_images;
    const auto root = options.images;
    const auto render_dir = options.legacy_images ?
            root / (test ? "test" : "train") / "renders" : root / "render";
    const auto gt_dir = options.legacy_images ?
            root / (test ? "test" : "train") / "gt" : root / "target";
    if (save_images) {
        std::filesystem::create_directories(render_dir);
        std::filesystem::create_directories(gt_dir);
    }
    double psnr_sum = 0.0, mse_sum = 0.0, l1_sum = 0.0, time_sum = 0.0;
    size_t timed = 0;
    std::vector<std::vector<uint8_t>> pending;
    // Only encoding runs concurrently. Bound the pending RGB data on
    // mobile, where training buffers still occupy most of the GPU heap.
    const size_t batch = options.train.stream_targets ? 1 :
            std::clamp<size_t>((16u << 20) / targets.pixelsPerImage(), 1, 16);
    for (size_t i = 0; i < summary.views; ++i) {
        CheckCancelled(callbacks);
        double seconds = 0.0;
        auto rgb = trainer.render(test, static_cast<uint32_t>(i), &seconds);
        auto gt = UnpackRgb(targets, i);
        double squared = 0.0, absolute = 0.0;
        for (size_t j = 0; j < rgb.size(); ++j) {
            const double d = static_cast<double>(rgb[j]) - gt[j];
            squared += d * d;
            absolute += std::abs(d);
        }
        const double mse = squared / (255.0 * 255.0 * static_cast<double>(rgb.size()));
        mse_sum += mse;
        psnr_sum += Psnr(mse);
        l1_sum += absolute / (255.0 * static_cast<double>(rgb.size()));
        if (i >= 5) {
            time_sum += seconds;
            ++timed;
        }
        if (!save_images) continue;
        pending.push_back(std::move(rgb));
        pending.push_back(std::move(gt));
        if (pending.size() == 2 * batch || i + 1 == summary.views) {
            const size_t first = i + 1 - pending.size() / 2;
            ParallelFor(pending.size(), [&](size_t j) {
                char name[48];
                const auto* format = options.legacy_images ? "%05zu.png" : "view_%03zu.png";
                std::snprintf(name, sizeof(name), format, first + j / 2);
                const auto& dir = j % 2 == 0 ? render_dir : gt_dir;
                SavePng(dir / name, scene.width, scene.height, pending[j].data());
            });
            pending.clear();
        }
    }
    const double n = static_cast<double>(summary.views);
    summary.mean_psnr = psnr_sum / n;
    summary.global_psnr = Psnr(mse_sum / n);
    summary.mean_l1 = l1_sum / n;
    summary.fps = time_sum > 0.0 ? static_cast<double>(timed) / time_sum : 0.0;
}

void WriteReport(const RunOptions& options, const SceneData& scene,
                 const RunResult& summary) {
    if (options.benchmark.empty()) return;
    if (!options.benchmark.parent_path().empty()) {
        std::filesystem::create_directories(options.benchmark.parent_path());
    }
    const auto& result = summary.training;
    std::ofstream json(options.benchmark);
    json.exceptions(std::ofstream::failbit | std::ofstream::badbit);
    json << std::setprecision(10) << "{\n"
         << "  \"schema_version\": 1,\n"
         << "  \"backend\": \"InstantGS Vulkan\",\n"
         << "  \"iterations\": " << result.updates << ",\n"
         << "  \"completed_iterations\": " << result.updates << ",\n"
         << "  \"sampled_train_image_count\": " << scene.train.size() << ",\n"
         << "  \"validation_image_count\": " << scene.test.size() << ",\n"
         << "  \"training_view_seed\": " << options.train.seed << ",\n"
         << "  \"width\": " << scene.width << ",\n"
         << "  \"height\": " << scene.height << ",\n"
         << "  \"initial_point_count\": " << scene.points_xyz.size() / 3 << ",\n"
         << "  \"gaussian_count\": " << result.gaussians << ",\n"
         << "  \"final_gaussian_count\": " << result.gaussians << ",\n"
         << "  \"ssim_weight\": " << options.train.lambda_dssim << ",\n"
         << "  \"compact_box_mult\": " << options.train.compact_box_mult << ",\n"
         << "  \"device_bytes\": " << summary.device_bytes << ",\n"
         << "  \"input_setup_seconds\": " << summary.load_seconds << ",\n"
         << "  \"setup_pipeline_upload_seconds\": " << summary.prepare_seconds << ",\n"
         << "  \"total_train_seconds\": " << result.train_seconds << ",\n"
         << "  \"total_train_seconds_semantics\": \"update_loop_through_gpu_wait_including_requested_previews\",\n"
         << "  \"optimization_loop_wall_seconds\": " << result.train_seconds << ",\n"
         << "  \"evaluation_seconds\": " << summary.evaluation_seconds << ",\n"
         << "  \"artifact_io_seconds\": " << summary.export_seconds << ",\n"
         << "  \"run_wall_seconds\": " << summary.wall_seconds << ",\n"
         << "  \"overflow_count\": " << (result.pair_overflow ? 1 : 0) << ",\n"
         << "  \"evaluation_mean_view_psnr\": " << summary.mean_psnr << ",\n"
         << "  \"evaluation_psnr\": " << summary.global_psnr << ",\n"
         << "  \"evaluation_mean_l1\": " << summary.mean_l1 << ",\n"
         << "  \"trainer\": \"instantgs\",\n"
         << "  \"updates\": " << result.updates << ",\n"
         << "  \"training_views\": " << result.training_views << ",\n"
         << "  \"evaluation_split\": \"" << (summary.test_set ? "test" : "train") << "\",\n"
         << "  \"evaluation_views\": " << summary.views << ",\n"
         << "  \"vendor_id\": " << result.vendor_id << ",\n"
         << "  \"device_id\": " << result.device_id << ",\n"
         << "  \"seed\": " << options.train.seed << ",\n"
         << "  \"backward_subgroup_size\": " << result.backward_lanes << ",\n"
         << "  \"gradient_cas\": " << (result.used_cas ? "true" : "false") << ",\n"
         << "  \"paired_rows\": " << (result.paired_rows ? "true" : "false") << ",\n"
         << "  \"subgroup_size\": " << result.subgroup_size << ",\n"
         << "  \"subgroup_backward\": "
         << (result.used_subgroup_backward ? "true" : "false") << ",\n"
         << "  \"streamed_targets\": "
         << (result.streamed_targets ? "true" : "false") << ",\n"
         << "  \"paged_storage\": "
         << (result.used_paged_storage ? "true" : "false") << ",\n"
         << "  \"train_time_sec\": " << result.train_seconds << ",\n"
         << "  \"vulkan_api\": \"" << (result.used_vulkan14 ? "1.4" : "1.1")
         << "\",\n"
         << "  \"spirv_version\": \"" << (result.used_vulkan14 ? "1.6" : "1.3")
         << "\",\n"
         << "  \"shader_bounds_checks\": "
         << (result.used_shader_bounds_checks ? "true" : "false") << ",\n"
         << "  \"cooperative_matrix\": "
         << (result.used_cooperative_matrix ? "true" : "false") << ",\n"
         << "  \"fast_training_raster\": "
         << (result.used_fast_raster ? "true" : "false") << ",\n"
         << "  \"submit_interval\": " << result.submit_interval << ",\n"
         << "  \"gaussian_number\": " << result.gaussians << ",\n"
         << "  \"peak_gaussians\": " << result.peak_gaussians << ",\n"
         << "  \"peak_pairs\": " << result.peak_pairs << ",\n"
         << "  \"pair_overflow\": "
         << (result.pair_overflow ? "true" : "false") << ",\n"
         << "  \"gaussian_overflow\": "
         << (result.gaussian_overflow ? "true" : "false") << ",\n"
         << "  \"large_overflow\": "
         << (result.large_overflow ? "true" : "false") << ",\n"
         << "  \"probe_overflow\": "
         << (result.probe_overflow ? "true" : "false") << ",\n"
         << "  \"split_clamped\": "
         << (result.split_clamped ? "true" : "false") << ",\n"
         << "  \"PSNR\": " << summary.mean_psnr << ",\n"
         << "  \"test_fps\": " << summary.fps << "\n"
         << "}\n";
    json.close();
}

}  // namespace

RunOptions::RunOptions() {
    scene.eval = true;
    train.strict_raster = true;
    train.lambda_dssim = 0.65f;
    train.compact_box_mult = 0.25f;
}

void RunOptions::setUpdates(uint32_t count) {
    if (count == 0 || count >= uint32_t(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("invalid number of training updates");
    }
    train.iterations = count + 1;
}

RunOptions MobileOptions(const std::filesystem::path& scene,
                         const std::string& images, const std::string& sparse,
                         const std::filesystem::path& output, uint32_t updates,
                         uint32_t capacity, uint32_t pair_capacity, uint32_t seed) {
    RunOptions options;
    options.scene.scene_path = scene;
    options.scene.image_dir = images;
    options.scene.sparse_dir = sparse;
#ifndef _WIN32
    options.scene.map_images = true;
    options.scene.mapping_directory = output;
#endif
    options.setUpdates(updates);
    options.train.stream_targets = true;
    options.train.capacity = capacity;
    options.train.pair_capacity = pair_capacity;
    options.train.seed = seed;
    options.ply = output / "splat.ply";
    options.checkpoint = output / "checkpoint.d3gs";
    options.benchmark = output / "bench.json";
    options.images = output;
    return options;
}

RunResult Run(const RunOptions& options, const TrainingCallbacks& callbacks) {
    if (options.repeat == 0 || options.train.iterations < 2) {
        throw std::invalid_argument("expected at least one run and one training update");
    }
    const auto start = Clock::now();
    CheckCancelled(callbacks);
    if (options.scene.map_images && !options.scene.mapping_directory.empty()) {
        std::filesystem::create_directories(options.scene.mapping_directory);
    }
    const bool export_model = !options.ply.empty() || !options.checkpoint.empty();
    glm::mat4 transform(1.0f);
    const auto scene = LoadScene(options.scene, export_model ? &transform : nullptr);
    RunResult summary;
    summary.load_seconds = Seconds(start);
    summary.test_set = !scene.test.empty() && !options.render_train;
    summary.views = summary.test_set ? scene.test.size() :
                    std::min<size_t>(scene.train.size(), 8);
    if (options.print_summary) {
        std::printf("scene: %zu train / %zu test views, %ux%u, %zu points, "
                    "extent %.3f (load %.2f s)\n",
                    scene.train.size(), scene.test.size(), scene.width, scene.height,
                    scene.points_xyz.size() / 3, static_cast<double>(scene.extent),
                    summary.load_seconds);
    }
    for (uint32_t i = 0; i < options.repeat; ++i) {
        CheckCancelled(callbacks);
        const bool last = i + 1 == options.repeat;
        const auto prepare = Clock::now();
        Trainer trainer(scene, options.train);
        summary.device_bytes = trainer.allocatedBytes();
        summary.prepare_seconds = Seconds(prepare);
        if (options.print_summary) {
            std::printf("prepare: %.2f s, %.2f GiB device memory\n",
                        summary.prepare_seconds, double(summary.device_bytes) / (1ull << 30));
        }
        summary.training = trainer.train(callbacks);
        if (options.print_summary) {
            PrintTraining(summary.training, options.train.profile || options.train.verbose);
        }
        CheckCapacity(summary.training);
        const auto evaluate = Clock::now();
        Evaluate(trainer, scene, options, last && !options.images.empty(), callbacks, summary);
        trainer.readCounters(summary.training);
        CheckCapacity(summary.training);
        summary.evaluation_seconds = Seconds(evaluate);
        if (options.print_summary) {
            std::printf("eval: %zu %s views, PSNR %.3f dB, %.1f fps\n", summary.views,
                        summary.test_set ? "test" : "train", summary.mean_psnr, summary.fps);
        }
        if (last && export_model) {
            CheckCancelled(callbacks);
            const auto begin = Clock::now();
            trainer.saveModel(options.ply, options.checkpoint, transform);
            summary.export_seconds = Seconds(begin);
        }
    }
    CheckCancelled(callbacks);
    summary.wall_seconds = Seconds(start);
    WriteReport(options, scene, summary);
    return summary;
}

RunResult RunMobile(const RunOptions& options, const MobileCallbacks& callbacks) {
    TrainingCallbacks hooks;
    hooks.cancelled = callbacks.cancelled;
    hooks.preview_every = callbacks.every;
    hooks.preview = [&](uint32_t step, uint32_t total, double elapsed,
                        const TrainingPreview& preview) {
        if (callbacks.panels && callbacks.layout) {
            callbacks.layout(MakeTrainingPreviewLayout(
                    preview.target.width, preview.target.height));
        }
        if (callbacks.show) {
            if (callbacks.panels) callbacks.show(ComposeTrainingPreview(preview));
            else callbacks.show(preview.rendered);
        }
        if (callbacks.progress) {
            const auto l1 = std::accumulate(preview.loss.begin(), preview.loss.end(), 0.0) /
                            static_cast<double>(preview.loss.size());
            callbacks.progress(static_cast<int>(step), static_cast<int>(total),
                               static_cast<float>(l1), elapsed);
        }
    };
    return Run(options, hooks);
}

std::string CompletionMessage(const RunResult& result) {
    std::ostringstream message;
    message << "InstantGS " << result.training.updates << " updates in "
            << std::fixed << std::setprecision(2) << result.training.train_seconds
            << " s, PSNR " << std::setprecision(3) << result.mean_psnr << " dB";
    return message.str();
}

}  // namespace cross3dgs::instant
