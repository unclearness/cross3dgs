#ifndef CROSS3DGS_INSTANT_TRAINER_H
#define CROSS3DGS_INSTANT_TRAINER_H

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "cross3dgs/gpu/compute_runtime.h"
#include "cross3dgs/instant/scene.h"
#include "cross3dgs/training_preview.h"

namespace cross3dgs::instant {

// Defaults follow InstantGS (arguments/__init__.py at e2a14b9).
struct TrainOptions {
    // Schedule
    uint32_t iterations = 1000;
    std::vector<uint32_t> sh_degree_iterations{150, 350, 550};
    std::vector<uint32_t> res_downscales{4, 2};
    std::vector<uint32_t> res_downscale_until_iter{400, 600};
    std::vector<uint32_t> batch_sizes{4, 2};
    std::vector<uint32_t> batch_size_until_iter{800};

    // Learning rates
    double position_lr_init = 0.00016;
    double position_lr_final = 5e-06;
    double feature_lr = 0.0025;
    double feature_rest_lr = 0.00065;
    double opacity_lr = 0.05;
    double scaling_lr_init = 0.04;
    double scaling_lr_final = 0.01;
    double rotation_lr_init = 0.004;
    double rotation_lr_final = 0.002;

    // Adam
    double adam_beta1 = 0.6;
    double adam_beta2 = 0.9985;
    double adam_eps = 1e-8;
    double ema_decay = 0.98;

    // Loss
    float lambda_dssim = 0.2f;
    float lambda_l2 = 6.0f;
    float lambda_opacity_entropy = 0.03f;
    uint32_t opacity_entropy_window = 100;
    uint32_t opacity_entropy_stride = 2;
    float lambda_scale_reg = 1e-07f;

    // Densification (long-axis split)
    uint32_t densification_interval = 40;
    uint32_t densify_from_iter = 60;
    uint32_t densify_until_iter = 700;
    float densify_grad_abs_threshold = 0.0005f;
    float densify_grad_consistency_threshold_mult = 1.5f;
    float densify_prune_min_opacity = 0.005f;
    float densify_child_shrink = 0.45f;
    float densify_child_offset = 1.0f;
    float densify_child_opacity_scale = 0.8f;

    // Structure densification
    uint32_t structure_densification_interval = 200;
    uint32_t opacity_reset_after_structure_densify = 50;
    float opacity_reset_decay = 0.9f;
    float structure_grad_threshold = 0.0002f;
    float structure_grad_abs_threshold = 0.0002f;
    float percent_dense = 0.001f;
    float importance_score_threshold = 0.5f;
    float split_ratio_threshold = 0.8f;
    float split_ratio_grad_threshold = 1e-05f;
    float structure_child_scale_power = 1.0f;
    float structure_child_opacity_scale = 1.0f;

    // Pruning
    float prune_ratio_threshold = 0.8f;
    float prune_min_opacity = 0.05f;
    std::vector<uint32_t> prune_iterations{500, 750};
    float optimizer_prune_fraction = 0.25f;

    // Probes
    float probe_radius = 1.0f;
    float probe_split_ratio_threshold = 0.6f;
    float probe_loss_ratio_threshold = 0.7f;

    // Frequency statistics
    uint32_t freq_stats_interval = 20;
    float freq_opacity_threshold = 0.4f;
    float freq_transmittance_threshold = 0.9f;
    float eta_high_threshold = 0.75f;
    float eta_low_threshold = 0.1f;

    // Scene bounds / rasterizer
    bool sample_bbox_faces = true;
    float compact_box_mult = 1.0f;

    // Port-specific
    uint32_t capacity = 0;       // Gaussian capacity; 0 picks a default
    uint32_t pair_capacity = 0;  // (tile, splat) pair capacity; 0 = default
    uint32_t seed = 0;
    // Zero uses the device policy. All updates run in order.
    uint32_t submit_interval = 0;
    bool density_control = true;
    bool profile = false;
    bool verbose = false;
    std::string shader_dir;      // empty = shaders embedded in the library
    bool cooperative_matrix = true;  // false selects the scalar reference
    bool subgroup_backward = false;  // explicitly test the portable bucket queue
    bool stream_targets = false;     // upload only the current batch of images
    bool strict_raster = false;  // keep the training cutoff at 1/8192
};

// Per-kernel GPU times of one stretch of iterations that share a resolution
// and a batch size.
struct PhaseTimings {
    uint32_t first_iteration = 0;
    uint32_t last_iteration = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t views = 0;
    std::vector<gpu::RtTiming> timings;
};

struct TrainResult {
    double train_seconds = 0.0;
    uint32_t gaussians = 0;
    uint32_t peak_gaussians = 0;
    uint32_t peak_pairs = 0;
    uint32_t peak_large_splats = 0;  // most many-tile splats in one draw
    bool large_overflow = false;     // their queue ran out (slow path used)
    bool pair_overflow = false;
    bool gaussian_overflow = false;
    bool probe_overflow = false;  // probe rows ran out (statistics shared)
    bool split_clamped = false;   // a structure split hit the child limit
    std::vector<gpu::RtTiming> timings;  // filled when profiling
    std::vector<PhaseTimings> phases;    // filled when profiling
    bool used_cooperative_matrix = false;
    bool used_subgroup_backward = false;
    bool streamed_targets = false;
    bool used_paged_storage = false;
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
    uint32_t subgroup_size = 0;
    uint32_t backward_lanes = 0;
    bool used_cas = false;
    bool paired_rows = false;
    uint32_t updates = 0;
    uint64_t training_views = 0;
    bool used_fast_raster = false;
    uint32_t submit_interval = 1;
    bool used_vulkan14 = false;  // actual target, not the loader version
    bool used_shader_bounds_checks = false;  // selected built-in pipelines
};

// Optional UI hooks run on the calling thread. Preview reports use the
// first camera of a batch and a sampled RGB L1 map from that same draw.
struct TrainingCallbacks {
    std::function<bool()> cancelled;
    uint32_t preview_every = 0;
    std::function<void(uint32_t update, uint32_t total, double seconds,
                       const TrainingPreview& preview)> preview;
};

class Trainer {
public:
    Trainer(const SceneData& scene, const TrainOptions& options,
            gpu::VkContextPtr context = nullptr);
    ~Trainer();
    Trainer(const Trainer&) = delete;
    Trainer& operator=(const Trainer&) = delete;

    // Headless training avoids intermediate readback. When requested,
    // previews and their synchronization count towards the measured time.
    TrainResult train(const TrainingCallbacks& callbacks = {});

    // Export in the existing viewer's coordinate system and state layout.
    void saveModel(const std::filesystem::path& ply,
                   const std::filesystem::path& checkpoint,
                   const glm::mat4& transform);

    // Renders one view of the train or test set at full resolution and
    // returns tightly packed 8-bit RGB.  `gpu_seconds` receives the
    // submit-to-idle wall time of the draw.
    std::vector<uint8_t> render(bool test_set, uint32_t index,
                                double* gpu_seconds = nullptr);

    // Evaluation can exceed the pair budget even after a valid training run.
    void readCounters(TrainResult& result);
    uint32_t gaussianCount();
    uint64_t allocatedBytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

}  // namespace cross3dgs::instant

#endif  // CROSS3DGS_INSTANT_TRAINER_H
