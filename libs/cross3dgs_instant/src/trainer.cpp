#include "cross3dgs/instant/trainer.h"

#include "cross3dgs/instant/structure_tensor.h"
#include "model.h"
#include "schedule.h"
#include "shader.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <future>
#include <limits>
#include <map>
#include <stdexcept>
#include <system_error>

namespace cross3dgs::instant {

namespace {

using detail::FloatBits;
using detail::Frame;
using detail::kFrameCompactGrads;
using detail::kFrameCompactPixels;
using detail::kFrameEntropy;
using detail::kFrameFreq;
using detail::kFrameStats;
using detail::kFrameTrain;
using detail::kLossColumns;
using detail::kLossRows;
using gpu::RtBuffer;
using gpu::RtKernel;
using gpu::RtShaderOptions;

// Small draws have too few independent tiles to hide long depth lists.
// Above this size the extra subdivision pass costs more than it saves.
constexpr uint32_t kMaxSplitTiles = 4096;
constexpr uint32_t kTileW = 16;
constexpr uint32_t kTileH = 8;
constexpr uint32_t kCamStride = 32;
constexpr uint32_t kSplatStride = 8;
constexpr uint32_t kGradStride = 12;
// Per-Gaussian state: four 64-byte rows (see common.glsl).
using detail::kGeomStride;
using detail::kRestStride;
constexpr uint32_t kMomStride = 16;
constexpr uint32_t kShmStride = 16;
constexpr uint32_t kInitialGeomStride = 12;  // BuildInitialGaussians rows
constexpr uint32_t kStatStride = 4;
constexpr uint32_t kFreqStride = 4;
constexpr uint32_t kHyperStride = 16;
constexpr uint32_t kProbeCells = 27;

// State slots (mirrors shaders/common.glsl).
constexpr uint32_t kStN = 0;
constexpr uint32_t kStFlags = 2;
constexpr uint32_t kStProbeUsed = 5;
constexpr uint32_t kStPeakPairs = 19;
constexpr uint32_t kStPeakN = 20;
constexpr uint32_t kStPeakLarge = 22;
constexpr uint32_t kStateWords = 64;

constexpr uint32_t kIndGaussians = 1;
constexpr uint32_t kIndSort = 2;
constexpr uint32_t kIndPairs = 3;
constexpr uint32_t kIndNewGaussians = 4;
constexpr uint32_t kIndScan0 = 5;
constexpr uint32_t kIndScan1 = 6;
constexpr uint32_t kIndProbeRows = 7;
constexpr uint32_t kIndBuckets = 8;
constexpr uint32_t kIndLarge = 9;
constexpr uint32_t kLargeStride = 24;
constexpr uint32_t kLargeCapacity = 1u << 19;  // queued many-tile splats
constexpr uint32_t kBucketShift = 7;
constexpr uint32_t kMatrixShift = 6;
constexpr uint32_t kTailQueues = 8;  // TAIL_QUEUES in common.glsl
constexpr uint32_t kIndirectSlots = 16;

constexpr uint32_t kScanBlock = 4096;
constexpr uint32_t kPruneBins = 2048;
constexpr uint32_t kModeCopy = 0;
constexpr uint32_t kModeLongAxis = 1;
constexpr uint32_t kModeStructure = 2;
constexpr uint32_t kSplitKMax = 64;
constexpr uint32_t kSplitChildMax = 4096;

// Columns of the optimizer table (mirrors shaders/common.glsl).
constexpr uint32_t kHyXyzStep = 0;
constexpr uint32_t kHyScaleStep = 1;
constexpr uint32_t kHyRotationStep = 2;
constexpr uint32_t kHyDcStep = 3;
constexpr uint32_t kHyShStep = 4;
constexpr uint32_t kHyOpacityStep = 5;
constexpr uint32_t kHyK = 6;
constexpr uint32_t kHyScaleLr = 7;
constexpr uint32_t kHyScaleReg = 8;
constexpr uint32_t kHyOpacityLr = 9;
constexpr uint32_t kHyEntropy = 10;
constexpr uint32_t kHyEmaWeight = 11;
constexpr uint32_t kHyBeta1 = 12;
constexpr uint32_t kHyBeta2 = 13;
constexpr uint32_t kHyEps = 14;

float HalfToFloat(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1u;
    const uint32_t exponent = (h >> 10) & 31u;
    const uint32_t mantissa = h & 1023u;
    float value;
    if (exponent == 0) {
        value = std::ldexp(static_cast<float>(mantissa), -24);
    } else if (exponent == 31) {
        value = mantissa == 0 ? INFINITY : NAN;
    } else {
        value = std::ldexp(static_cast<float>(mantissa | 1024u),
                           static_cast<int>(exponent) - 25);
    }
    return sign ? -value : value;
}

uint32_t BitsFor(uint32_t value) {
    uint32_t bits = 0;
    while ((1ull << bits) <= value) {
        bits++;
    }
    return bits;
}

uint32_t RoundUp(uint32_t value, uint32_t multiple) {
    return (value + multiple - 1) / multiple * multiple;
}

struct Level {
    uint32_t scale = 1;
    uint32_t width = 0;
    uint32_t height = 0;
    RtBuffer targets;
    bool stream_targets = false;
    ImageStack host_targets;
    RtBuffer st_maps;                       // structure-tensor maps
    std::map<uint32_t, uint32_t> map_of;    // camera -> map index
};

// A float as a GLSL literal.
std::string Literal(double value) {
    char text[64];
    std::snprintf(text, sizeof(text), "%.9g", value);
    std::string out(text);
    if (out.find_first_of(".e") == std::string::npos) {
        out += ".0";
    }
    return "(" + out + ")";
}

struct GatherParams {
    uint32_t mode = 0;
    uint32_t iteration = 0;
    uint32_t capacity = 0;
    uint32_t probe_capacity = 0;
};

using detail::Event;
using detail::Step;

struct StepResources {
    uint32_t map_ids[8] = {};
    // A valid handle defers this update to the next projection.
    RtKernel update_on_next_projection;
};

}  // namespace

struct Trainer::Impl {
    const SceneData& scene;
    TrainOptions opt;
    const detail::Schedule schedule;
    gpu::ComputeRuntime rt;
    std::filesystem::path shader_dir;
    bool offset_principal_point = false;
    RtShaderOptions checked, forward_options, backward_options;
    // External shaders written for the original dispatch expect eight rows.
    uint32_t loss_rows = kTileH;

    uint32_t cap = 0;
    uint32_t pair_cap = 0;
    uint32_t large_cap = 0;
    bool queued_backward = false;
    bool use_matrix = false;
    bool global_depth_sort = false;
    bool narrow = false;
    bool use_cas = false;
    uint32_t loss_columns = kLossColumns;
    uint32_t split_limit = kMaxSplitTiles;
    bool paged_storage = false;
    bool paged_checkpoints = false;
    bool mobile_limits = false;
    uint32_t initial_count = 0;
    std::vector<Level> levels;  // [0] = full resolution

    // Device buffers.
    RtBuffer state, indirect, cams, hyper;
    RtBuffer geom[2], rest_sh[2], mom[2], shm[2];
    RtBuffer stats[2], freq[2];
    int cur = 0;  // which half of the ping-pong pairs is live
    RtBuffer splats, splat_flags, grads;
    RtBuffer keys[2], vals[2], global_hist, part_hist, ranges, split_ranges;
    bool reuse_gather_buffers = false;
    RtBuffer tile_order, order_hist;
    std::vector<uint8_t> order_ready;
    uint32_t order_width = 0, order_height = 0;
    RtBuffer image, dimage, pix_state;
    RtBuffer bucket_state, bucket_dir, large;
    RtBuffer ema;
    // Density control.
    RtBuffer scan_counts, scan_positions, scan_blocks, scan_aux;
    RtBuffer prune_keys, prune_hist, probe_count, probe_loss;
    uint32_t probe_cap = 0;
    uint32_t moments_zeroed_step = 0;

    // Kernels.
    RtKernel k_order_hist, k_order_scatter, k_ordered_forward;
    RtKernel k_project_large;
    RtKernel k_project_split, k_split_tiles, k_forward_split, k_backward_split;
    RtKernel k_begin, k_project, k_sort_prepare, k_sort_upsweep, k_sort_spine,
            k_sort_downsweep, k_tile_ranges, k_raster_forward;
    RtKernel k_loss, k_raster_backward, k_step, k_ema_commit;
    RtKernel k_publish, k_scan_local, k_scan_blocks, k_commit, k_decay,
            k_prune_count, k_long_axis_count, k_gather_geom, k_gather_sh,
            k_structure_select, k_prune_digit, k_prune_hist,
            k_structure_count, k_probe_clear, k_freq_stats;

    std::vector<StepResources> step_resources;

    Impl(const SceneData& scene_in, const TrainOptions& options,
         gpu::VkContextPtr context)
        : scene(scene_in), opt(options), schedule(options, scene.train.size()),
          rt(std::move(context)), shader_dir(options.shader_dir),
          levels(schedule.scales.size()), step_resources(schedule.steps.size()) {
        for (size_t i = 0; i < levels.size(); ++i) {
            levels[i].scale = schedule.scales[i];
        }
        levels.front().width = scene.width;
        levels.front().height = scene.height;
    }

    RtBuffer largeBuffer(const std::string& name, uint64_t bytes) {
        return rt.createBuffer(name, bytes, paged_storage ? gpu::RtBufferMode::Paged
                                                           : gpu::RtBufferMode::Storage);
    }

    void uploadTargets(Level& level, const ImageStack& stack) {
        const uint64_t bytes = stack.pixels.size() * 4;
        const auto name = "targets_" + std::to_string(level.scale);
        if (opt.stream_targets || detail::Mali16(rt.deviceCaps()) ||
            bytes > (rt.deviceCaps().max_storage_buffer_range & ~15ull)) {
            // Keep the full image stack on the host and stream the exact
            // requested views. This avoids a second copy on UMA as well
            // as per-allocation and descriptor size limits.
            level.stream_targets = true;
            level.targets = rt.createBuffer(
                    name, uint64_t(stack.width) * stack.height * schedule.max_views * 4,
                    gpu::RtBufferMode::Upload);
            return;
        }
        level.targets = rt.createBuffer(name, bytes);
        rt.upload(level.targets, stack.pixels.data(), bytes);
    }

    RtKernel kernel(const std::string& file, uint32_t bindings,
                    uint32_t push_bytes,
                    const std::vector<std::string>& defines = {},
                    RtShaderOptions options = {},
                    const char* label = nullptr) {
        const auto& caps = rt.deviceCaps();
        if (narrow) options.subgroup_size = detail::KernelSubgroup(caps, file);
        std::string source = detail::LoadShader(caps, shader_dir, file,
                                                options.subgroup_size);
        if (offset_principal_point) {
            source.insert(source.find('\n') + 1, "#define OFFSET_PRINCIPAL_POINT 1\n");
        }
        if (paged_storage) {
            options.paged_storage = true;
            if (paged_checkpoints) {
                source.insert(source.find('\n') + 1, "#define PAGED_CHECKPOINTS 1\n");
            }
            source.insert(source.find('\n') + 1, "#define PAGED_STORAGE 1\n");
        }
        if (!defines.empty()) {
            const size_t eol = source.find('\n');
            std::string injected;
            for (const std::string& define : defines) {
                injected += "#define " + define + "\n";
            }
            source.insert(eol + 1, injected);
        }
        return rt.createKernel(label ? label : file, source, bindings, push_bytes,
                               false, options);
    }

    std::vector<std::string> rasterDefines() const {
        std::vector<std::string> defs;
        if (queued_backward) {
            defs.emplace_back("MATRIX_BACKWARD 1");
            if (use_matrix && !opt.strict_raster) defs.emplace_back("FAST_TRAIN_RASTER 1");
        }
        return defs;
    }

    RtKernel queueKernel(bool split, bool matrix) {
        if (!matrix) {
            auto defs = rasterDefines();
            if (split) defs.emplace_back("SPLIT_TILE 1");
            return kernel("raster_backward_queued.comp", split ? 10 : 9, sizeof(Frame),
                          defs, backward_options, "raster_backward.comp");
        }
        auto src = detail::LoadShader(rt.deviceCaps(), shader_dir, "raster_backward_matrix.comp");
        if (split) src.insert(src.find('\n') + 1, "#define SPLIT_TILE 1\n");
        return rt.createKernel("raster_backward.comp", src, split ? 10 : 9,
                               sizeof(Frame), true, backward_options);
    }

    bool tryMatrixBackward();
    bool splitTiles(const Frame& frame) const;
    uint64_t prepareSplitTiles(uint64_t splat_count);
    void createKernels();
    void createBuffers();
    void prepareStepProjection();
    void uploadScene(std::vector<ImageStack>& downscaled,
                     const std::vector<float>& camera_table);
    std::vector<float> cameraTable();
    void uploadHyper();
    std::vector<std::vector<float>> buildStructureMaps(
            const std::vector<ImageStack>& downscaled);
    TrainingPreview downloadPreview(const Step& step);
    void recordTrainStep(uint32_t iteration);
    void recordEvents(uint32_t iteration);
    void recordGather(uint32_t mode, uint32_t iteration);

    Frame makeFrame(uint32_t width, uint32_t height, uint32_t views) const;
    void recordOrderedForward(const Frame& frame);
    void recordForward(const Frame& frame);
};

// Enable the fast path only if the driver supports both required shapes
// and its register layout passes an actual matrix-product test. This check
// runs once during preparation, outside the timed training loop.
bool Trainer::Impl::tryMatrixBackward() {
    if (!opt.cooperative_matrix || opt.subgroup_backward ||
        !rt.supportsMatrix16x8() ||
        !rt.deviceCaps().float32_atomic_add ||
        scene.width > (1u << 14) * kTileW || scene.height > (1u << 14) * kTileH) {
        return false;
    }
    const uint64_t checkpoint_bytes =
            (pair_cap >> kMatrixShift) * uint64_t(kTileW * kTileH * 8);
    if (checkpoint_bytes > rt.deviceCaps().max_storage_buffer_range) {
        return false;
    }

    try {
        const auto check = rt.createKernel(
                "matrix_check.comp",
                detail::LoadShader(rt.deviceCaps(), shader_dir, "matrix_check.comp"), 1, 0, true);
        const auto result = rt.createBuffer("matrix_check", sizeof(uint32_t));
        rt.dispatch(check, {result}, nullptr, 0, 1);
        uint32_t valid = 0;
        rt.download(result, &valid, sizeof(valid));
        if (valid != 1) {
            if (opt.verbose) std::fprintf(stderr, "Matrix layout check failed\n");
            return false;
        }
        k_raster_backward = queueKernel(false, true);
    } catch (const std::runtime_error& e) {
        // Older GLSL compilers may not understand the matrix extensions.
        if (opt.verbose) std::fprintf(stderr, "%s\n", e.what());
        return false;
    }
    return true;
}

void Trainer::Impl::createKernels() {
    const auto& caps = rt.deviceCaps();
    if (opt.verbose || opt.profile) {
        std::printf("compute target: %s\n",
                    rt.usesVulkan14() ? "Vulkan 1.4 / SPIR-V 1.6"
                                      : "Vulkan 1.1 / SPIR-V 1.3");
    }
    if (!detail::SupportedSubgroup(caps.subgroup_size)) {
        throw std::runtime_error(
                "InstantGS requires 16-, 32- or 64-lane subgroups, this device reports " +
                std::to_string(caps.subgroup_size));
    }
    if (opt.subgroup_backward && !opt.cooperative_matrix) {
        throw std::runtime_error(
                "--subgroup_backward and --no_cooperative_matrix are mutually exclusive");
    }
    paged_storage = caps.max_storage_buffer_range <= (512ull << 20) &&
                    rt.supportsPagedStorage() && !rt.supportsMatrix16x8();
    // Bound the default allocations on mobile. Explicit capacities
    // take precedence and all overflow indicators stay active.
    mobile_limits = paged_storage || detail::Mali16(caps);
    const bool full_hd = uint64_t(scene.width) * scene.height >= 1'920u * 1'080u;
    const uint32_t mobile_pairs = full_hd ? 16'777'216u : 8'388'608u;
    const uint32_t default_pairs = mobile_limits ? mobile_pairs : 64'000'000u;
    pair_cap = opt.pair_capacity != 0 ? opt.pair_capacity : default_pairs;
    if (pair_cap > UINT32_MAX - 2047u ||
        uint64_t(pair_cap) > uint64_t(caps.max_compute_groups_x) * 2048) {
        throw std::runtime_error("pair capacity exceeds the radix dispatch limit");
    }
    pair_cap = RoundUp(pair_cap, 2048);
    // One workgroup per queued footprint. Additional footprints are
    // emitted in projection by the existing serial fallback.
    large_cap = std::min(kLargeCapacity, caps.max_compute_groups_x);
    // Limit pipeline-specific tuning to the built-in matrix path. A
    // caller-supplied shader directory retains default storage checks.
    const bool builtin = shader_dir.empty();
    if (builtin && caps.subgroup_size == 32) loss_rows = kLossRows;
    if (builtin && rt.usesVulkan14()) {
        backward_options.optimization = RtShaderOptions::Optimization::SSA;
    }
    use_matrix = tryMatrixBackward();
    const bool tested_subgroups =
            (caps.vendor_id == detail::kAmd && caps.device_id == 0x7550) ||
            detail::NarrowKernels(caps) || detail::Mali16(caps) ||
            (caps.vendor_id == detail::kQualcomm && caps.subgroup_size == 64);
    const uint64_t checkpoints =
            (pair_cap >> kMatrixShift) * uint64_t(kTileW * kTileH * 8);
    queued_backward = use_matrix ||
            (opt.cooperative_matrix && (opt.subgroup_backward || tested_subgroups) &&
             scene.width <= (1u << 14) * kTileW &&
             scene.height <= (1u << 14) * kTileH &&
             checkpoints <= (paged_storage ? gpu::kMaxPagedBytes
                                           : caps.max_storage_buffer_range));
    if (opt.subgroup_backward && !queued_backward) {
        throw std::runtime_error("queued raster exceeds checkpoint or grid limits");
    }
    // At full HD a four-view draw can exceed the eight million pairs
    // that fit in one 128 MiB checkpoint binding. Keep the direct shader
    // for smaller budgets. Scalar buckets also have per-tile slots.
    const uint64_t tiles = ((uint64_t(scene.width) + kTileW - 1) / kTileW) *
                           ((uint64_t(scene.height) + kTileH - 1) / kTileH) * schedule.max_views;
    const uint64_t scalar_bytes = ((pair_cap >> kBucketShift) + tiles + 1) *
                                  kTileW * kTileH * 8;
    paged_checkpoints = paged_storage &&
            (queued_backward ? checkpoints : scalar_bytes) > caps.max_storage_buffer_range;
    narrow = queued_backward && detail::NarrowKernels(caps);
    loss_columns = detail::LossColumns(caps, narrow);
    // The 16-lane queued kernel processes eight pixels per lane on a
    // full tile. Splitting halves its live pixel state even at full
    // resolution. Keep the one-dimensional split dispatch in bounds.
    if (narrow || detail::Mali16(caps)) {
        split_limit = std::min(65535u, caps.max_compute_groups_x);
    }
    if (queued_backward && !use_matrix) {
        k_raster_backward = queueKernel(false, false);
    }
    use_cas = !caps.float32_atomic_add ||
              (queued_backward && !use_matrix && detail::PreferCas(caps));
    if (opt.verbose || opt.profile) {
        std::printf("subgroup: %u%s, gradient accumulation: %s, paged storage: %s\n",
                    caps.subgroup_size, narrow ? " (8/16 for selected kernels)" : "",
                    use_cas ? "compare-and-swap" : "atomicAdd", paged_storage ? "yes" : "no");
    }
    if (use_matrix && builtin && rt.usesVulkan14()) {
        forward_options.optimization = RtShaderOptions::Optimization::Performance;
        // Projection checks the live count and reserves bounded pair
        // ranges. Loss masks image edges and the final visibility word.
        // Omit redundant checks only on these specific pipelines.
        checked.storage_bounds_checked = rt.supportsPipelineRobustness();
    }
    if (opt.verbose || opt.profile) {
        std::printf("storage bounds: %s\n",
                    checked.storage_bounds_checked
                            ? "shader checks on selected pipelines"
                            : "device default");
    }
    const auto raster_defines = rasterDefines();
    if (!queued_backward) {
        k_raster_backward = kernel("raster_backward.comp", 9, sizeof(Frame));
    }
    k_begin = kernel("begin.comp", 3, 4);

    // Matrix training may move the visible-gradient clear into loss.
    // Projection and loss must use matching shader variants.
    std::vector<std::string> project_defs;
    if (queued_backward) project_defs.emplace_back("CLEAR_IN_LOSS 1");
    k_project = kernel("project.comp", 10, sizeof(Frame), project_defs,
                       checked);
    k_project_large = kernel("project_large.comp", 3, sizeof(Frame));
    k_sort_prepare = kernel("sort_prepare.comp", 2, 12, raster_defines);
    k_sort_upsweep = kernel("sort_upsweep.comp", 3, 8);
    const bool mobile_sort = queued_backward && caps.subgroup_size == 64;
    std::vector<std::string> scan_defs, sort_defs;
    if (mobile_sort) {
        scan_defs.emplace_back("SINGLE_WAVE_SCAN 1");
        sort_defs.emplace_back("SHARED_PEERS 1");
    }
    k_sort_spine = kernel("sort_spine.comp", 3, 8, scan_defs);
    if (caps.max_shared_memory >= detail::kPairedScatterBytes) {
        sort_defs.emplace_back("PAIRED_SCATTER 1");
    }
    k_sort_downsweep = kernel("sort_downsweep.comp", 7, 8, sort_defs);
    global_depth_sort = caps.subgroup_size != 32;
    k_tile_ranges = kernel("tile_ranges.comp", global_depth_sort ? 3 : 5, 8, {},
                           forward_options);
    k_raster_forward = kernel("raster_forward.comp", queued_backward ? 8 : 7,
                              sizeof(Frame), raster_defines, forward_options);
    auto loss_defs = raster_defines;
    if (queued_backward && detail::TiledLoss(caps, narrow)) {
        loss_defs.emplace_back("TILED_LOSS 1");
    }
    if (queued_backward) {
        loss_defs.emplace_back("CLEAR_IN_LOSS 1");
        loss_defs.emplace_back("LOSS_ROWS " + std::to_string(loss_rows));
    }
    k_loss = kernel("loss.comp", queued_backward ? 7 : 3, sizeof(Frame),
                    loss_defs, checked);
    // Compile away the extra SH-gradient loop for the common 1-4 view
    // schedule. One kernel still covers all batch sizes in this run.
    k_step = kernel("step.comp", 11, sizeof(Frame),
                    {schedule.max_views > 4 ? "SH_VIEW_SLOTS 8" : "SH_VIEW_SLOTS 4"});
    k_ema_commit = kernel("ema_commit.comp", 3, 4);

    const bool probes = opt.probe_split_ratio_threshold > 0.0f;
    const double shrink = opt.densify_child_shrink;
    const double freq_grad = 0.1 * opt.structure_grad_threshold;
    const std::vector<std::string> defines = {
            "LONG_AXIS_THRESHOLD " +
                    Literal(static_cast<double>(
                                    opt.densify_grad_abs_threshold) *
                            opt.densify_grad_consistency_threshold_mult),
            "LONG_AXIS_OPACITY_SCALE " +
                    Literal(opt.densify_child_opacity_scale),
            "LONG_AXIS_MIN_OPACITY " + Literal(opt.densify_prune_min_opacity),
            "LONG_AXIS_LOG_LONG " +
                    Literal(std::log(std::max(1.0 - shrink, 1e-6))),
            "LONG_AXIS_LOG_OTHER " +
                    Literal(0.5 *
                            std::log(std::max(1.0 - shrink * shrink, 1e-6))),
            "LONG_AXIS_OFFSET " + Literal(opt.densify_child_offset),
            "STRUCTURE_SCALE_POWER " +
                    Literal(opt.structure_child_scale_power),
            "STRUCTURE_OPACITY_SCALE " +
                    Literal(opt.structure_child_opacity_scale),
            "STRUCTURE_OPACITY_CAP " + Literal(0.8),
            "SPLIT_K_MAX " + std::to_string(kSplitKMax) + "u",
            "SPLIT_CHILD_MAX " + std::to_string(kSplitChildMax) + "u",
            "STRUCT_GRAD " + Literal(opt.structure_grad_threshold),
            "STRUCT_GRAD_ABS " + Literal(opt.structure_grad_abs_threshold),
            "STRUCT_RATIO_GRAD " + Literal(opt.split_ratio_grad_threshold),
            "STRUCT_SPLIT_RATIO " + Literal(opt.split_ratio_threshold),
            "STRUCT_PRUNE_RATIO " + Literal(opt.prune_ratio_threshold),
            "STRUCT_DENSE_EXTENT " +
                    Literal(static_cast<double>(opt.percent_dense) *
                            scene.extent),
            "STRUCT_IMPORTANCE " + Literal(opt.importance_score_threshold),
            "PRUNE_MIN_OPACITY " + Literal(opt.prune_min_opacity),
            "LOG2_BETA2 " + Literal(std::log2(opt.adam_beta2)),
            "OPTIMIZER_PRUNE " +
                    std::string(opt.optimizer_prune_fraction > 0.0f ? "1"
                                                                    : "0"),
            "PRUNE_FRACTION " + Literal(opt.optimizer_prune_fraction),
            "PROBES " + std::string(probes ? "1" : "0"),
            "PROBE_SPLIT_RATIO " + Literal(opt.probe_split_ratio_threshold),
            "PROBE_LOSS_RATIO " + Literal(opt.probe_loss_ratio_threshold),
            "PROBE_RADIUS " + Literal(opt.probe_radius),
            "FREQ_OPACITY " + Literal(opt.freq_opacity_threshold),
            "FREQ_GRAD2 " + Literal(freq_grad * freq_grad),
            "ETA_HIGH " + Literal(opt.eta_high_threshold),
            "ETA_LOW " + Literal(opt.eta_low_threshold),
            "FREQ_SEED " + std::to_string(opt.seed * 2654435761u) + "u",
    };
    k_publish = kernel("publish.comp", 2, 0);
    k_scan_local = kernel("scan_local.comp", 4, 0);
    k_scan_blocks = kernel("scan_blocks.comp", 2, 4);
    k_commit = kernel("commit.comp", 1, 4);
    k_decay = kernel("decay.comp", 4, 4);
    k_prune_count = kernel("prune_count.comp", 3, 4);
    k_long_axis_count = kernel("long_axis_count.comp", 4, 0, defines);
    k_gather_geom =
            kernel("gather_geom.comp", 13, sizeof(GatherParams), defines);
    k_gather_sh = kernel("gather_sh.comp", 11, sizeof(GatherParams), defines);
    k_structure_select = kernel("structure_select.comp", 8, 8, defines);
    k_prune_digit = kernel("prune_digit.comp", 2, 4, defines);
    k_prune_hist = kernel("prune_hist.comp", 3, 4, defines);
    k_structure_count = kernel("structure_count.comp", 8, 4, defines);
    k_probe_clear = kernel("probe_clear.comp", 3, 4);
    // freq_stats.comp reads the pixel gradients in the layout loss.comp wrote.
    auto freq_defines = defines;
    if (queued_backward) freq_defines.emplace_back("MATRIX_BACKWARD 1");
    k_freq_stats = kernel("freq_stats.comp", 10, sizeof(Frame), freq_defines);
}

bool Trainer::Impl::splitTiles(const Frame& frame) const {
    // Probes compare transmittance with a hard gate. Preserve the original
    // 64-splat checkpoint boundaries on those iterations.
    return split_ranges && (frame.flags & kFrameTrain) != 0u &&
           (frame.flags & kFrameFreq) == 0u &&
           frame.tiles_x * frame.tiles_y * frame.views <= split_limit;
}

// Only after the pyramid has been built do we know the exact grid sizes.
uint64_t Trainer::Impl::prepareSplitTiles(uint64_t splat_count) {
    // The serial emitter needs two spare bits per id. Checkpoint indices
    // have 24 bits, now shared between the two halves of a tile.
    if (!queued_backward || splat_count > (1ull << 30) ||
        (pair_cap >> kMatrixShift) > (1u << 23)) {
        return 0;
    }
    uint64_t largest = 0;
    for (const auto& step : schedule.steps) {
        if (!step.views || (step.flags & kFrameFreq) != 0u) continue;
        const auto& level = levels[step.level];
        const auto f = makeFrame(level.width, level.height, step.views);
        const uint64_t tiles = 1ull * f.tiles_x * f.tiles_y * f.views;
        if (tiles <= split_limit) largest = std::max(largest, tiles);
    }
    if (!largest) return 0;

    split_ranges = rt.createBuffer("split_ranges", largest * 2 * 8);
    k_project_split = kernel("project.comp", 10, sizeof(Frame),
                             {"SPLIT_TILE 1", "CLEAR_IN_LOSS 1"}, checked);
    k_split_tiles = kernel("split_tiles.comp", 5, 0);
    auto defs = rasterDefines();
    defs.emplace_back("SPLIT_TILE 1");
    k_forward_split = kernel("raster_forward.comp", 9, sizeof(Frame), defs,
                             forward_options);
    k_backward_split = queueKernel(true, use_matrix);
    return largest;
}

// A dense training tail can update a Gaussian and immediately project its
// new geometry and SH values into the next batch. Only the same invocation
// needs those writes. Keep a separate step at every scheduling boundary.
void Trainer::Impl::prepareStepProjection() {
    constexpr uint32_t bindings = 15;
    if (!queued_backward || !detail::SupportsStepProjection(rt.deviceCaps())) {
        return;
    }

    // The combined kernel only reads the previous gradients. Guarantee
    // that loss owns every gradient clear on this grid.
    const uint64_t pixels = uint64_t(scene.width) * scene.height;
    if ((cap + 3ull) / 4 > pixels) return;

    // Specialize only for batch sizes the plan actually uses.
    // Slot zero holds the generic Vulkan 1.1 pipeline.
    std::array<RtKernel, 5> variants{};
    for (uint32_t i = 1; i + 1 < opt.iterations; ++i) {
        const Step& step = schedule.steps[i];
        const Step& next = schedule.steps[i + 1];
        if (step.level != 0 || next.level != 0 ||
            step.views > 4 || next.views != step.views ||
            step.sh_degree != 3 || next.sh_degree != 3 ||
            (step.flags & (kFrameStats | kFrameFreq | kFrameEntropy)) != 0 ||
            next.flags != step.flags || step.event.any() ||
            static_cast<int>(i) == schedule.tail_start) {
            continue;
        }
        Frame frame = makeFrame(scene.width, scene.height, step.views);
        frame.flags = step.flags;
        if (splitTiles(frame)) continue;
        const uint32_t views = rt.usesVulkan14() ? step.views : 0u;
        auto& variant = variants[views];
        if (!variant) {
            variant = kernel("step.comp", bindings, sizeof(Frame),
                             {"SH_VIEW_SLOTS 4", "STEP_PROJECT 1", "CLEAR_IN_LOSS 1",
                              "STEP_PROJECT_VIEWS " + std::to_string(views) + "u"},
                             checked, "step_project.comp");
        }
        step_resources[i].update_on_next_projection = variant;
    }
}

void Trainer::Impl::createBuffers() {
    cap = opt.capacity != 0
                  ? opt.capacity
                  : std::max(mobile_limits ? 2'700'000u : 4'000'000u,
                             static_cast<uint32_t>(initial_count * 3 / 2));
    if (cap > UINT32_MAX - 255u ||
        uint64_t(RoundUp(cap, 256)) > uint64_t(rt.deviceCaps().max_compute_groups_x) * 64) {
        throw std::runtime_error("Gaussian capacity exceeds the projection dispatch limit");
    }
    cap = RoundUp(cap, 256);
    if (cap < initial_count) {
        throw std::runtime_error("Gaussian capacity is smaller than the initial point set");
    }

    const uint64_t f = sizeof(float);
    state = rt.createBuffer("state", kStateWords * 4);
    indirect = rt.createBuffer("indirect", kIndirectSlots * 16);
    cams = rt.createBuffer(
            "cams", (scene.train.size() + scene.test.size()) * kCamStride * f);
    hyper = rt.createBuffer("hyper",
                            (opt.iterations + 1ull) * kHyperStride * f);
    for (int i = 0; i < 2; i++) {
        const std::string tag = i == 0 ? "_a" : "_b";
        geom[i] = largeBuffer("geom" + tag, 1ull * cap * kGeomStride * f);
        rest_sh[i] =
                largeBuffer("rest_sh" + tag, 1ull * cap * kRestStride * 4);
        mom[i] = largeBuffer("mom" + tag, 1ull * cap * kMomStride * 4);
        shm[i] = largeBuffer("shm" + tag, 1ull * cap * kShmStride * 4);
        stats[i] = rt.createBuffer("stats" + tag, 1ull * cap * kStatStride * 4);
        freq[i] = rt.createBuffer("freq" + tag, 1ull * cap * kFreqStride * 4);
    }

    // Density control writes every live row of the inactive bank after the
    // backward pass. During a draw those four arrays are free for sorting.
    const uint64_t pair_bytes = 4ull * pair_cap;
    reuse_gather_buffers = (!paged_storage || pair_bytes <= gpu::kPageBytes) &&
                           std::min({geom[0].bytes, rest_sh[0].bytes,
                                     mom[0].bytes, shm[0].bytes}) >= pair_bytes;
    if (!reuse_gather_buffers) {
        for (int i = 0; i < 2; ++i) {
            keys[i] = rt.createBuffer("keys" + std::to_string(i), pair_bytes);
            vals[i] = rt.createBuffer("vals" + std::to_string(i), pair_bytes);
        }
    }
    const uint64_t splat_count = 1ull * cap * schedule.max_views;
    splats = largeBuffer("splats", splat_count * kSplatStride * 4);
    // Projection can append one visibility bit per Gaussian and view.
    // The capacity is rounded to a multiple of 256 above.
    const uint64_t masks = queued_backward ? splat_count / 32 : 0;
    splat_flags = rt.createBuffer("splat_flags", (cap + masks) * 4);
    grads = largeBuffer("grads", splat_count * kGradStride * f);
    global_hist = rt.createBuffer("global_hist", 4 * 256 * 4);
    // The radix spine loads four consecutive partition counts per digit.
    const uint32_t partitions = RoundUp(pair_cap / 2048, 4);
    part_hist = rt.createBuffer("part_hist", 1ull * partitions * 256 * 4);

    // Image-sized buffers cover the largest draw of the schedule and a
    // single full-resolution evaluation view.
    uint64_t max_pixels = 1ull * scene.width * scene.height;
    uint64_t max_tiles = 0;
    const auto consider = [&](uint32_t w, uint32_t h, uint32_t views) {
        max_pixels = std::max<uint64_t>(max_pixels, 1ull * w * h * views);
        const uint64_t tiles = 1ull * ((w + kTileW - 1) / kTileW) *
                               ((h + kTileH - 1) / kTileH) * views;
        max_tiles = std::max(max_tiles, tiles);
    };
    consider(scene.width, scene.height, schedule.max_views);
    for (const Level& level : levels) {
        consider(level.width, level.height, schedule.max_views);
    }
    ema = rt.createBuffer("ema", 1ull * cap * 4 * f);
    probe_cap = cap + cap / 2;
    scan_counts = rt.createBuffer("scan_counts", 1ull * cap * 4);
    scan_positions = rt.createBuffer("scan_positions", 1ull * cap * 4);
    scan_aux = rt.createBuffer("scan_aux", 1ull * cap * 4);
    scan_blocks = rt.createBuffer("scan_blocks", (cap / kScanBlock + 2ull) * 4);
    prune_keys = rt.createBuffer("prune_keys", 1ull * cap * 4);
    prune_hist = rt.createBuffer("prune_hist", 3ull * kPruneBins * 4);
    probe_count = largeBuffer("probe_count",
                                  1ull * probe_cap * kProbeCells * 4);
    probe_loss = largeBuffer("probe_loss",
                                 1ull * probe_cap * kProbeCells * f);
    image = rt.createBuffer("image", max_pixels * 8);
    // Four floats per pixel, or four gain-scaled halves on the matrix path.
    dimage = rt.createBuffer("dimage", max_pixels * (queued_backward ? 8 : 16));
    pix_state = rt.createBuffer("pix_state", max_pixels * 8);
    ranges = rt.createBuffer("ranges", (max_tiles + 1) * 8);
    // A cached tile permutation costs one uint per camera and full-size
    // tile. The runtime rounds buffer sizes up to 16 bytes. Fall back to
    // the regular grid when the permutation would exceed the device limit.
    const uint64_t order_bytes = (max_tiles / schedule.max_views) * scene.train.size() * 4;
    const uint64_t limit = rt.deviceCaps().max_storage_buffer_range;
    if (queued_backward && max_tiles > split_limit && order_bytes != 0 &&
        order_bytes <= (limit & ~15ull)) {
        tile_order = rt.createBuffer("tile_order", order_bytes);
        order_hist = rt.createBuffer("order_hist", schedule.max_views * 128 * 4);
        order_ready.resize(scene.train.size());
        k_order_hist = kernel("tile_order.comp", 2, sizeof(Frame));
        k_order_scatter = kernel("tile_order.comp", 3, sizeof(Frame),
                                 {"SCATTER_ORDER 1"});
        auto defs = rasterDefines();
        defs.emplace_back("ORDER_TILES 1");
        k_ordered_forward = kernel("raster_forward.comp", 9, sizeof(Frame), defs,
                                   forward_options);
    }

    const uint64_t split_tiles = prepareSplitTiles(splat_count);
    prepareStepProjection();
    // The matrix path stores checkpoints only between 64-splat buckets,
    // and schedules buckets of similar lengths together. Any one tail
    // queue can receive at most one partial bucket per tile.
    const uint64_t bucket_slots = queued_backward
            ? (pair_cap >> kMatrixShift)
            : (pair_cap >> kBucketShift) + max_tiles + 1;
    // Both halves can contain every id. They share the original checkpoint
    // allocation, but each has its own directory entries and tail queues.
    const uint64_t full_slots = split_tiles ? 2 * bucket_slots : bucket_slots;
    const uint64_t tail_slots = kTailQueues * std::max(max_tiles, 2 * split_tiles);
    const uint64_t dir_bytes = queued_backward ? (full_slots + tail_slots) * 16
                                                : bucket_slots * 4;
    bucket_dir = rt.createBuffer("bucket_dir", dir_bytes);
    large = rt.createBuffer("large", 4ull * large_cap * kLargeStride);
    bucket_state = rt.createBuffer("bucket_state", bucket_slots * kTileW * kTileH * 8,
            paged_checkpoints ? gpu::RtBufferMode::Paged : gpu::RtBufferMode::Storage);
}

std::vector<float> Trainer::Impl::cameraTable() {
    std::vector<float> table((scene.train.size() + scene.test.size()) *
                             kCamStride, 0.0f);
    const auto offset = [](float principal, float dimension) {
        // Allow one rounding step in the COLMAP-to-image resize.
        const float value = (principal - 0.5f * dimension) / dimension;
        return std::abs(value) <= std::numeric_limits<float>::epsilon() ? 0.0f : value;
    };
    const float width = static_cast<float>(scene.width);
    const float height = static_cast<float>(scene.height);
    const auto put = [&](size_t row, const ViewInfo& view) {
        if (!(view.fx > 0.0f && view.fy > 0.0f) || !std::isfinite(view.fx) ||
            !std::isfinite(view.fy) || !std::isfinite(view.cx) || !std::isfinite(view.cy)) {
            throw std::invalid_argument("invalid pinhole camera: " + view.name);
        }
        float* out = &table[row * kCamStride];
        std::memcpy(out, view.world_to_camera.data(), 12 * sizeof(float));
        out[12] = view.position[0];
        out[13] = view.position[1];
        out[14] = view.position[2];
        // Normalized offsets and tangents are invariant across pyramid levels.
        out[15] = width / (2.0f * view.fx);
        out[16] = height / (2.0f * view.fy);
        out[17] = offset(view.cx, width);
        out[18] = offset(view.cy, height);
        offset_principal_point |= out[17] != 0.0f || out[18] != 0.0f;
    };
    for (size_t i = 0; i < scene.train.size(); i++) {
        put(i, scene.train[i]);
    }
    for (size_t i = 0; i < scene.test.size(); i++) {
        put(scene.train.size() + i, scene.test[i]);
    }
    return table;
}

void Trainer::Impl::uploadScene(std::vector<ImageStack>& downscaled,
                                const std::vector<float>& camera_table) {
    for (size_t i = 1; i < levels.size(); i++) {
        const ImageStack& stack = downscaled[i - 1];
        uploadTargets(levels[i], stack);
        if (levels[i].stream_targets) {
            levels[i].host_targets = std::move(downscaled[i - 1]);
        }
    }

    rt.upload(cams, camera_table.data(), camera_table.size() * sizeof(float));
}

void Trainer::Impl::uploadHyper() {
    const uint32_t iterations = opt.iterations;
    std::vector<float> table((iterations + 1ull) * kHyperStride, 0.0f);
    const double total = static_cast<double>(iterations);
    const auto learning_rate = [&](double init, double final_value, double t) {
        return std::exp(std::log(init) * (1.0 - t / total) +
                        std::log(final_value) * t / total);
    };
    for (uint32_t i = 1; i <= iterations; i++) {
        float* row = &table[static_cast<size_t>(i) * kHyperStride];
        const double t = static_cast<double>(i);
        const double correction1 = 1.0 - std::pow(opt.adam_beta1, t);
        const double scale_lr =
                learning_rate(opt.scaling_lr_init, opt.scaling_lr_final, t);
        row[kHyXyzStep] = static_cast<float>(
                learning_rate(opt.position_lr_init, opt.position_lr_final, t) *
                scene.extent / correction1);
        row[kHyScaleStep] = static_cast<float>(scale_lr / correction1);
        row[kHyRotationStep] = static_cast<float>(
                learning_rate(opt.rotation_lr_init, opt.rotation_lr_final, t) /
                correction1);
        row[kHyDcStep] = static_cast<float>(opt.feature_lr / correction1);
        row[kHyShStep] = static_cast<float>(opt.feature_rest_lr / correction1);
        row[kHyOpacityStep] = static_cast<float>(opt.opacity_lr / correction1);
        row[kHyK] = static_cast<float>(
                1.0 / std::sqrt(1.0 - std::pow(opt.adam_beta2, t)));
        row[kHyScaleLr] = static_cast<float>(scale_lr);
        row[kHyScaleReg] =
                i <= opt.densify_until_iter ? opt.lambda_scale_reg : 0.0f;
        row[kHyOpacityLr] = static_cast<float>(opt.opacity_lr);
        row[kHyEntropy] = schedule.steps[i].entropy_weight;
        if (schedule.tail_start >= 0 && static_cast<int>(i) > schedule.tail_start) {
            row[kHyEmaWeight] = static_cast<float>(
                    std::pow(opt.ema_decay,
                             -static_cast<double>(i) + schedule.tail_start + 1.0));
        }
        row[kHyBeta1] = static_cast<float>(opt.adam_beta1);
        row[kHyBeta2] = static_cast<float>(opt.adam_beta2);
        row[kHyEps] = static_cast<float>(opt.adam_eps);
    }
    rt.upload(hyper, table.data(), table.size() * sizeof(float));
}

std::vector<std::vector<float>> Trainer::Impl::buildStructureMaps(
        const std::vector<ImageStack>& downscaled) {
    struct Job {
        uint32_t level;
        uint32_t camera;
        uint32_t index;
    };
    std::vector<Job> jobs;
    for (size_t i = 1; i < opt.iterations; ++i) {
        const Step& step = schedule.steps[i];
        if ((step.flags & kFrameFreq) == 0) {
            continue;
        }
        Level& level = levels[step.level];
        for (uint32_t v = 0; v < step.views; v++) {
            const auto [it, inserted] = level.map_of.try_emplace(
                    step.view_ids[v],
                    static_cast<uint32_t>(level.map_of.size()));
            if (inserted) {
                jobs.push_back({step.level, step.view_ids[v], it->second});
            }
            step_resources[i].map_ids[v] = it->second;
        }
    }
    std::vector<std::vector<float>> maps(levels.size());
    for (size_t i = 0; i < levels.size(); i++) {
        maps[i].resize(std::max<size_t>(1, levels[i].map_of.size()) *
                       levels[i].width * levels[i].height);
    }
    ParallelFor(jobs.size(), [&](size_t j) {
        const Job& job = jobs[j];
        const Level& level = levels[job.level];
        const ImageStack& stack = job.level == 0
                                          ? scene.train_images
                                          : downscaled[job.level - 1];
        const std::vector<float> map = ComputeStructureTensorMap(
                stack.image(job.camera), level.width, level.height);
        std::memcpy(&maps[job.level][static_cast<size_t>(job.index) *
                                     level.width * level.height],
                    map.data(), map.size() * sizeof(float));
    });
    return maps;
}

void Trainer::Impl::recordGather(uint32_t mode, uint32_t iteration) {
    GatherParams params;
    params.mode = mode;
    params.iteration = iteration;
    params.capacity = cap;
    params.probe_capacity = probe_cap;
    const int other = 1 - cur;
    rt.dispatchIndirect(k_scan_local,
                        {state, scan_counts, scan_positions, scan_blocks},
                        nullptr, 0, indirect, 16 * kIndScan0);
    rt.dispatch(k_scan_blocks, {state, scan_blocks}, &cap, 4, 1);
    rt.dispatchIndirect(k_gather_geom,
                        {state, scan_counts, scan_positions, scan_blocks,
                         scan_aux, geom[cur], geom[other], mom[cur],
                         mom[other], stats[cur], stats[other], freq[cur],
                         freq[other]},
                        &params, sizeof(params), indirect, 16 * kIndGaussians);
    rt.dispatchIndirect(k_gather_sh,
                        {state, scan_counts, scan_positions, scan_blocks,
                         rest_sh[cur], rest_sh[other], shm[cur], shm[other],
                         freq[cur], probe_count, probe_loss},
                        &params, sizeof(params), indirect, 16 * kIndGaussians);
    const uint32_t reset_probes = mode == kModeStructure ? 1 : 0;
    rt.dispatch(k_commit, {state}, &reset_probes, 4, 1);
    cur = other;
}

void Trainer::Impl::recordEvents(uint32_t iteration) {
    const Step& step = schedule.steps[iteration];
    const Event& event = step.event;
    if (!event.any()) {
        return;
    }
    if (event.structure) {
        rt.dispatch(k_publish, {state, indirect}, nullptr, 0, 1);
        rt.fill(prune_hist);
        const uint32_t select[2] = {iteration, moments_zeroed_step};
        rt.dispatchIndirect(k_structure_select,
                            {state, geom[cur], mom[cur], stats[cur],
                             freq[cur], scan_aux, prune_keys, prune_hist},
                            select, 8, indirect, 16 * kIndGaussians);
        if (opt.optimizer_prune_fraction > 0.0f) {
            for (uint32_t level = 0; level < 3; level++) {
                if (level != 0) {
                    rt.dispatchIndirect(k_prune_hist,
                                        {state, prune_keys, prune_hist},
                                        &level, 4, indirect,
                                        16 * kIndGaussians);
                }
                rt.dispatch(k_prune_digit, {state, prune_hist}, &level, 4, 1);
            }
        }
        rt.dispatchIndirect(k_structure_count,
                            {state, geom[cur], freq[cur], scan_aux, prune_keys,
                             probe_count, probe_loss, scan_counts},
                            &probe_cap, 4, indirect, 16 * kIndGaussians);
        rt.dispatchIndirect(k_probe_clear, {state, probe_count, probe_loss},
                            &probe_cap, 4, indirect, 16 * kIndProbeRows);
        recordGather(kModeStructure, iteration);
        moments_zeroed_step = iteration;
    } else if (event.long_axis) {
        rt.dispatch(k_publish, {state, indirect}, nullptr, 0, 1);
        rt.dispatchIndirect(k_long_axis_count,
                            {state, geom[cur], stats[cur], scan_counts},
                            nullptr, 0, indirect, 16 * kIndGaussians);
        recordGather(kModeLongAxis, iteration);
    }
    if (event.reset) {
        rt.dispatch(k_publish, {state, indirect}, nullptr, 0, 1);
        rt.dispatchIndirect(k_decay, {state, geom[cur], mom[cur], shm[cur]},
                            &opt.opacity_reset_decay, 4, indirect,
                            16 * kIndGaussians);
        moments_zeroed_step = iteration;
    }
    if (event.prune) {
        rt.dispatch(k_publish, {state, indirect}, nullptr, 0, 1);
        rt.dispatchIndirect(k_prune_count, {state, geom[cur], scan_counts},
                            &opt.prune_min_opacity, 4, indirect,
                            16 * kIndGaussians);
        recordGather(kModeCopy, iteration);
    }
}

Frame Trainer::Impl::makeFrame(uint32_t width, uint32_t height,
                               uint32_t views) const {
    Frame frame;
    frame.width = width;
    frame.height = height;
    frame.tiles_x = (width + kTileW - 1) / kTileW;
    frame.tiles_y = (height + kTileH - 1) / kTileH;
    frame.views = views;
    const uint32_t tiles = frame.tiles_x * frame.tiles_y * views;
    frame.depth_bits = 32 - BitsFor(tiles);
    frame.compact_mult = opt.compact_box_mult;
    frame.depth_scale = scene.extent;
    frame.pair_cap = pair_cap;
    frame.aux[3] = paged_storage ? cap * schedule.max_views : large_cap;
    return frame;
}

void Trainer::Impl::recordOrderedForward(const Frame& frame) {
    // List lengths drift across updates, but a permutation remains valid
    // for the entire grid. Cameras in a draw are distinct by construction.
    if (order_width != frame.tiles_x || order_height != frame.tiles_y) {
        std::fill(order_ready.begin(), order_ready.end(), 0u);
        order_width = frame.tiles_x;
        order_height = frame.tiles_y;
    }
    uint32_t refresh = 0;
    for (uint32_t v = 0; v < frame.views; ++v) {
        auto& ready = order_ready[frame.view_ids[v]];
        if (!ready) {
            refresh |= 1u << v;
            ready = 1;
        }
    }
    if (refresh) {
        Frame args = frame;
        args.aux[0] = refresh;
        const uint32_t groups = (frame.tiles_x * frame.tiles_y + 255) / 256;
        rt.fill(order_hist);
        rt.dispatch(k_order_hist, {ranges, order_hist}, &args, sizeof(Frame),
                    groups, frame.views);
        rt.dispatch(k_order_scatter, {ranges, order_hist, tile_order}, &args,
                    sizeof(Frame), groups, frame.views);
    }
    rt.dispatch(k_ordered_forward,
                {ranges, vals[0], splats, image, pix_state, bucket_state,
                 bucket_dir, indirect, tile_order},
                &frame, sizeof(Frame), frame.tiles_x, frame.tiles_y, frame.views);
}

void Trainer::Impl::recordForward(const Frame& frame) {
    if (reuse_gather_buffers) {
        const int other = 1 - cur;
        keys[0] = geom[other];
        keys[1] = rest_sh[other];
        vals[0] = mom[other];
        vals[1] = shm[other];
    }
    const uint32_t tiles = frame.tiles_x * frame.tiles_y * frame.views;
    // Sort the top 24 bits globally. tile_ranges orders the low byte
    // within each run. For extremely large grids, sort all four bytes
    // globally so tile boundaries are known before the final pass.
    // When the native width differs from the 32-lane fine sort,
    // finish all four bytes in vals[0] and just extract the ranges.
    const uint32_t first_pass = !global_depth_sort && frame.depth_bits >= 8 ? 1 : 0;
    const uint32_t dest = global_depth_sort ? 0 : 1;
    const uint32_t initial = dest ^ first_pass;
    rt.dispatch(k_begin, {state, indirect, ranges}, &tiles, 4, (tiles + 255) / 256);
    const bool split = splitTiles(frame);
    if (frame.iteration > 1 && step_resources[frame.iteration - 1].update_on_next_projection) {
        // target_ids is unused until loss. In this local copy carry the
        // cameras and optimizer index from the preceding draw.
        Frame both = frame;
        --both.iteration;
        const Step& prior = schedule.steps[both.iteration];
        std::copy_n(prior.view_ids, prior.views, both.target_ids);
        rt.dispatchIndirect(step_resources[both.iteration].update_on_next_projection,
                            {state, cams, hyper, geom[cur], rest_sh[cur], mom[cur],
                             shm[cur], stats[cur], grads, splat_flags, ema,
                             splats, keys[initial], vals[initial], large},
                            &both, sizeof(Frame), indirect, 16 * kIndGaussians);
    } else {
        rt.dispatchIndirect(split ? k_project_split : k_project,
                            {state, cams, geom[cur], rest_sh[cur], splats,
                             splat_flags, grads, keys[initial], vals[initial], large},
                            &frame, sizeof(Frame), indirect, 16 * kIndGaussians);
    }
    const uint32_t prepare_params[3] = {frame.pair_cap, tiles,
                                        large_cap};
    rt.dispatch(k_sort_prepare, {state, indirect},
                prepare_params, 12, 1);
    rt.dispatchIndirect(k_project_large, {large, keys[initial], vals[initial]}, &frame,
                        sizeof(Frame), indirect, 16 * kIndLarge);
    for (uint32_t pass = first_pass; pass < 4; pass++) {
        const int in = static_cast<int>((pass + dest) & 1u);
        const int out = 1 - in;
        const uint32_t params[2] = {pass, 8 * pass};
        rt.dispatchIndirect(k_sort_upsweep,
                            {state, keys[in], part_hist}, params,
                            8, indirect, 16 * kIndSort);
        rt.dispatch(k_sort_spine, {state, global_hist, part_hist}, params, 8,
                    256);
        rt.dispatchIndirect(k_sort_downsweep,
                            {state, global_hist, part_hist, keys[in], vals[in],
                             keys[out], vals[out]},
                            params, 8, indirect, 16 * kIndSort);
    }
    const uint32_t range_params[2] = {frame.depth_bits, tiles};
    if (global_depth_sort) {
        rt.dispatchIndirect(k_tile_ranges, {state, keys[0], ranges}, range_params,
                            8, indirect, 16 * kIndPairs);
    } else {
        rt.dispatchIndirect(k_tile_ranges, {state, keys[1], ranges, vals[1], vals[0]},
                            range_params, 8, indirect, 16 * kIndPairs);
    }
    if (split) {
        // Sorting is complete. Each half list fits in one of the key
        // buffers, and both remain live through the backward dispatch.
        rt.dispatch(k_split_tiles, {ranges, vals[0], split_ranges, keys[0], keys[1]},
                    nullptr, 0, tiles);
        rt.dispatch(k_forward_split,
                    {split_ranges, keys[0], splats, image, pix_state, bucket_state,
                     bucket_dir, indirect, keys[1]},
                    &frame, sizeof(Frame), 2 * frame.tiles_x, frame.tiles_y,
                    frame.views);
    } else if (tile_order && (frame.flags & kFrameTrain) &&
               tiles > split_limit) {
        recordOrderedForward(frame);
    } else if (queued_backward) {
        rt.dispatch(k_raster_forward,
                    {ranges, vals[0], splats, image, pix_state, bucket_state,
                     bucket_dir, indirect},
                    &frame, sizeof(Frame), frame.tiles_x, frame.tiles_y, frame.views);
    } else {
        if ((frame.flags & kFrameTrain) != 0) rt.fill(bucket_dir);
        rt.dispatch(k_raster_forward,
                    {ranges, vals[0], splats, image, pix_state, bucket_state,
                     bucket_dir},
                    &frame, sizeof(Frame), frame.tiles_x, frame.tiles_y, frame.views);
    }
}

void Trainer::Impl::recordTrainStep(uint32_t iteration) {
    const Step& step = schedule.steps[iteration];
    const Level& level = levels[step.level];
    Frame frame = makeFrame(level.width, level.height, step.views);
    frame.sh_degree = step.sh_degree;
    frame.flags = step.flags;
    // Probes need full-precision transmittance and the fourth loss channel.
    // Densification needs the extra two absolute gradient components.
    if (queued_backward && (frame.flags & (kFrameStats | kFrameFreq)) == 0) {
        frame.flags |= kFrameCompactGrads;
    }
    if (queued_backward && (frame.flags & kFrameFreq) == 0 && !splitTiles(frame)) {
        frame.flags |= kFrameCompactPixels;
    }
    frame.iteration = iteration;
    for (uint32_t v = 0; v < step.views; v++) {
        frame.view_ids[v] = step.view_ids[v];
        if (level.stream_targets) {
            const auto& stack = step.level == 0 ? scene.train_images : level.host_targets;
            const uint64_t bytes = uint64_t(stack.width) * stack.height * 4;
            rt.upload(level.targets, stack.image(step.view_ids[v]), bytes, v * bytes);
            frame.target_ids[v] = v;
        } else {
            frame.target_ids[v] = step.view_ids[v];
        }
    }
    frame.aux[0] = FloatBits(opt.lambda_dssim);
    frame.aux[1] = FloatBits(opt.lambda_l2);
    frame.aux[2] = FloatBits(opt.freq_transmittance_threshold);
    recordForward(frame);
    // Loss reserves two halo lanes at each end of the subgroup.
    const uint32_t strips = (frame.width + loss_columns - 1) / loss_columns;
    if (queued_backward) {
        const uint32_t rows = (frame.height + loss_rows - 1) / loss_rows;
        rt.dispatch(k_loss,
                    {image, level.targets, dimage, indirect, state, splat_flags, grads},
                    &frame, sizeof(Frame), strips, rows, frame.views);
        if (splitTiles(frame)) {
            rt.dispatchIndirect(k_backward_split,
                                {keys[0], splats, pix_state, dimage, grads, image,
                                 bucket_state, bucket_dir, indirect, keys[1]},
                                &frame, sizeof(Frame), indirect, 16 * kIndBuckets);
        } else {
            rt.dispatchIndirect(k_raster_backward,
                                {vals[0], splats, pix_state, dimage, grads, image,
                                 bucket_state, bucket_dir, indirect},
                                &frame, sizeof(Frame), indirect, 16 * kIndBuckets);
        }
    } else {
        rt.dispatch(k_loss, {image, level.targets, dimage}, &frame,
                    sizeof(Frame), strips, frame.tiles_y, frame.views);
        rt.dispatchIndirect(k_raster_backward,
                            {ranges, vals[0], splats, pix_state, dimage, grads,
                             image, bucket_state, bucket_dir},
                            &frame, sizeof(Frame), indirect, 16 * kIndBuckets);
    }
    if (!step_resources[iteration].update_on_next_projection) {
        rt.dispatchIndirect(k_step,
                            {state, cams, hyper, geom[cur], rest_sh[cur], mom[cur],
                             shm[cur], stats[cur], grads, splat_flags, ema},
                            &frame, sizeof(Frame), indirect, 16 * kIndGaussians);
    }
    if ((step.flags & kFrameFreq) != 0) {
        Frame stats_frame = frame;
        for (uint32_t v = 0; v < step.views; v++) {
            stats_frame.target_ids[v] = step_resources[iteration].map_ids[v];
        }
        stats_frame.aux[0] = probe_cap;
        rt.dispatchIndirect(k_freq_stats,
                            {state, cams, geom[cur], grads, splat_flags,
                             freq[cur], probe_count, probe_loss, level.st_maps,
                             dimage},
                            &stats_frame, sizeof(Frame), indirect,
                            16 * kIndGaussians);
    }
}

Trainer::Trainer(const SceneData& scene, const TrainOptions& options,
                 gpu::VkContextPtr context)
    : m_impl(std::make_unique<Impl>(scene, options, std::move(context))) {
    Impl& impl = *m_impl;
    if (scene.width == 0 || scene.height == 0) {
        throw std::invalid_argument("expected a non-empty scene with training views");
    }
    const auto camera_table = impl.cameraTable();

    // The CPU-only preparation runs in parallel with Vulkan pipeline
    // creation and the full-resolution upload. Only the calling thread
    // touches the runtime. Join before allocating size-dependent buffers.
    InitialGaussians initial;
    std::vector<ImageStack> downscaled;
    auto prepare = std::async(std::launch::async, [&] {
        initial = BuildInitialGaussians(scene, impl.opt.sample_bbox_faces);
        for (size_t i = 1; i < impl.levels.size(); i++) {
            downscaled.push_back(
                    DownscaleStack(scene.train_images, impl.levels[i].scale));
            impl.levels[i].width = downscaled.back().width;
            impl.levels[i].height = downscaled.back().height;
        }
        return impl.buildStructureMaps(downscaled);
    });
    impl.createKernels();
    impl.uploadTargets(impl.levels[0], scene.train_images);

    const auto maps = prepare.get();
    impl.initial_count = initial.count;
    impl.createBuffers();
    impl.uploadScene(downscaled, camera_table);
    impl.uploadHyper();
    for (size_t i = 0; i < impl.levels.size(); i++) {
        impl.levels[i].st_maps = impl.largeBuffer(
                "st_maps_" + std::to_string(impl.levels[i].scale),
                maps[i].size() * sizeof(float));
        impl.rt.upload(impl.levels[i].st_maps, maps[i].data(),
                       maps[i].size() * sizeof(float));
    }

    // Geometry rows carry the DC colour in their fourth quarter.
    std::vector<float> geom(static_cast<size_t>(initial.count) * kGeomStride,
                            0.0f);
    for (uint32_t i = 0; i < initial.count; i++) {
        float* row = &geom[static_cast<size_t>(i) * kGeomStride];
        std::memcpy(row,
                    &initial.geom[static_cast<size_t>(i) * kInitialGeomStride],
                    kInitialGeomStride * sizeof(float));
        std::memcpy(row + 12, &initial.dc[static_cast<size_t>(i) * 3],
                    3 * sizeof(float));
    }
    impl.rt.upload(impl.geom[0], geom.data(), geom.size() * sizeof(float));
    // createBuffer already zeroed SH rest values, moments and statistics.
    // Probe rows start out identity-mapped.
    std::vector<uint32_t> freq(static_cast<size_t>(initial.count) *
                               kFreqStride, 0u);
    for (uint32_t i = 0; i < initial.count; i++) {
        freq[static_cast<size_t>(i) * kFreqStride + 3] = i;
    }
    impl.rt.upload(impl.freq[0], freq.data(), freq.size() * 4);
    std::vector<uint32_t> state(kStateWords, 0u);
    state[kStN] = initial.count;
    state[kStProbeUsed] = initial.count;
    impl.rt.upload(impl.state, state.data(), state.size() * 4);
    impl.rt.wait();
}

Trainer::~Trainer() = default;

TrainingPreview Trainer::Impl::downloadPreview(const Step& step) {
    const auto& level = levels[step.level];
    const uint32_t w = level.width, h = level.height;
    const size_t pixels = size_t(w) * h;
    std::vector<uint32_t> rendered(pixels * 2);
    rt.download(image, rendered.data(), pixels * 8);
    std::vector<uint32_t> stored;
    const uint32_t* target;
    if (level.stream_targets) {
        const auto& stack = step.level == 0 ? scene.train_images : level.host_targets;
        target = stack.image(step.view_ids[0]);
    } else {
        stored.resize(pixels);
        rt.download(level.targets, stored.data(), pixels * 4, step.view_ids[0] * pixels * 4);
        target = stored.data();
    }
    // Expand only pixels used for display, keeping the heap bounded on phones.
    const uint32_t stride = (std::max(w, h) + kTrainingPreviewMaxPanelSide - 1) /
                            kTrainingPreviewMaxPanelSide;
    const uint32_t width = (w + stride - 1) / stride, height = (h + stride - 1) / stride;
    TrainingPreview frame;
    frame.view = step.view_ids[0];
    frame.target = {width, height, 4, std::vector<float>(size_t(width) * height * 4, 1.0f)};
    frame.rendered = frame.target;
    frame.loss.resize(size_t(width) * height);
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            const size_t src = size_t(y * stride) * w + x * stride;
            const size_t dst = size_t(y) * width + x;
            for (uint32_t c = 0; c < 3; ++c) {
                const float gt = float((target[src] >> (c * 8)) & 255u) / 255.0f;
                const uint32_t word = rendered[2 * src + c / 2];
                const float rgb = HalfToFloat(static_cast<uint16_t>(word >> (16 * (c % 2))));
                frame.target.pixels[4 * dst + c] = gt;
                frame.rendered.pixels[4 * dst + c] = rgb;
                frame.loss[dst] += std::abs(rgb - gt) / 3.0f;
            }
        }
    }
    return frame;
}

TrainResult Trainer::train(const TrainingCallbacks& callbacks) {
    Impl& impl = *m_impl;
    gpu::ComputeRuntime& rt = impl.rt;
    const uint32_t submit_interval = impl.opt.submit_interval != 0
            ? impl.opt.submit_interval
            : (impl.queued_backward && !impl.narrow ? 8u : 1u);
    rt.wait();
    rt.setProfiling(impl.opt.profile);
    TrainResult result;
    result.submit_interval = submit_interval;
    result.used_vulkan14 = rt.usesVulkan14();
    result.used_shader_bounds_checks = impl.checked.storage_bounds_checked;
    result.used_cooperative_matrix = impl.use_matrix;
    result.used_subgroup_backward = impl.queued_backward && !impl.use_matrix;
    result.streamed_targets = impl.levels[0].stream_targets;
    result.used_paged_storage = impl.paged_storage;
    result.vendor_id = rt.deviceCaps().vendor_id;
    result.device_id = rt.deviceCaps().device_id;
    result.subgroup_size = rt.deviceCaps().subgroup_size;
    result.backward_lanes = impl.narrow ? 16u : result.subgroup_size;
    result.used_cas = impl.use_cas;
    result.paired_rows = impl.use_matrix ||
                         (impl.queued_backward && detail::PairedRows(rt.deviceCaps()));
    result.updates = impl.opt.iterations - 1;
    for (uint32_t i = 1; i < impl.opt.iterations; ++i) {
        result.training_views += impl.schedule.steps[i].views;
    }
    result.used_fast_raster = impl.use_matrix && !impl.opt.strict_raster;
    // Profiling waits at every resolution or batch-size switch, so the
    // profiled wall time is slightly pessimistic.
    uint32_t phase_first = 1;
    const auto close_phase = [&](uint32_t next) {
        PhaseTimings phase;
        phase.first_iteration = phase_first;
        phase.last_iteration = next - 1;
        const Step& step = impl.schedule.steps[phase_first];
        phase.width = impl.levels[step.level].width;
        phase.height = impl.levels[step.level].height;
        phase.views = step.views;
        phase.timings = rt.takeTimings();
        result.phases.push_back(std::move(phase));
        phase_first = next;
    };
    // Bound the backlog on slower integrated GPUs. Hundreds of pending
    // submissions can time out i915 fences well before the GPU reaches them.
    const bool throttle = rt.deviceCaps().vendor_id == detail::kIntel ||
                          rt.deviceCaps().subgroup_size != 32;
    const auto begin = std::chrono::steady_clock::now();
    for (uint32_t i = 1; i < impl.opt.iterations; i++) {
        if (impl.opt.profile && i > 1 &&
            (impl.schedule.steps[i].level != impl.schedule.steps[i - 1].level ||
             impl.schedule.steps[i].views != impl.schedule.steps[i - 1].views)) {
            close_phase(i);
        }
        if (callbacks.cancelled && callbacks.cancelled()) {
            rt.wait();
            throw std::runtime_error("InstantGS training cancelled");
        }
        impl.recordTrainStep(i);
        impl.recordEvents(i);
        if (static_cast<int>(i) == impl.schedule.tail_start) {
            rt.fill(impl.ema);
        }
        if (callbacks.preview && callbacks.preview_every &&
            (i % callbacks.preview_every == 0 || i == result.updates)) {
            auto frame = impl.downloadPreview(impl.schedule.steps[i]);
            const double seconds = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - begin).count();
            callbacks.preview(i, result.updates, seconds, frame);
        }
        if (throttle && i % submit_interval == 0) {
            rt.wait();
        } else if (i % submit_interval == 0) {
            rt.flush();
        }
    }
    if (impl.schedule.ema_steps != 0) {
        const float factor = static_cast<float>(
                std::pow(impl.opt.ema_decay,
                         static_cast<double>(impl.schedule.ema_steps)));
        rt.dispatchIndirect(impl.k_ema_commit,
                            {impl.state, impl.geom[impl.cur], impl.ema},
                            &factor, 4, impl.indirect, 16 * kIndGaussians);
    }
    rt.wait();
    result.train_seconds = std::chrono::duration<double>(
                                   std::chrono::steady_clock::now() - begin)
                                   .count();
    if (impl.opt.profile) {
        close_phase(impl.opt.iterations);
        rt.setProfiling(false);
        for (const PhaseTimings& phase : result.phases) {
            for (const gpu::RtTiming& timing : phase.timings) {
                auto it = std::find_if(result.timings.begin(),
                                       result.timings.end(),
                                       [&](const gpu::RtTiming& total) {
                                           return total.label == timing.label;
                                       });
                if (it == result.timings.end()) {
                    result.timings.push_back(timing);
                } else {
                    it->gpu_microseconds += timing.gpu_microseconds;
                    it->calls += timing.calls;
                }
            }
        }
    }
    readCounters(result);
    return result;
}

void Trainer::readCounters(TrainResult& result) {
    Impl& impl = *m_impl;
    std::array<uint32_t, kStateWords> state{};
    impl.rt.download(impl.state, state.data(), sizeof(state));
    result.gaussians = state[kStN];
    result.peak_gaussians = std::max(state[kStPeakN], state[kStN]);
    result.peak_pairs = state[kStPeakPairs];
    result.peak_large_splats = state[kStPeakLarge];
    result.large_overflow = state[kStPeakLarge] > impl.large_cap;
    result.pair_overflow = (state[kStFlags] & 1u) != 0;
    result.gaussian_overflow = (state[kStFlags] & 2u) != 0;
    result.probe_overflow = (state[kStFlags] & 4u) != 0;
    result.split_clamped = (state[kStFlags] & 8u) != 0;
}

std::vector<uint8_t> Trainer::render(bool test_set, uint32_t index,
                                     double* gpu_seconds) {
    Impl& impl = *m_impl;
    const SceneData& scene = impl.scene;
    if (index >= (test_set ? scene.test.size() : scene.train.size())) {
        throw std::out_of_range("InstantGS camera index out of range");
    }
    Frame frame = impl.makeFrame(scene.width, scene.height, 1);
    frame.sh_degree =
            static_cast<uint32_t>(impl.opt.sh_degree_iterations.size());
    frame.view_ids[0] =
            test_set ? static_cast<uint32_t>(scene.train.size()) + index
                     : index;
    impl.rt.wait();
    const auto begin = std::chrono::steady_clock::now();
    impl.recordForward(frame);
    impl.rt.wait();
    if (gpu_seconds != nullptr) {
        *gpu_seconds = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - begin)
                               .count();
    }
    const size_t pixels = static_cast<size_t>(scene.width) * scene.height;
    std::vector<uint32_t> words(pixels * 2);
    impl.rt.download(impl.image, words.data(), words.size() * 4);
    std::vector<uint8_t> rgb(pixels * 3);
    for (size_t p = 0; p < pixels; p++) {
        const float c[3] = {
                HalfToFloat(static_cast<uint16_t>(words[2 * p] & 0xffffu)),
                HalfToFloat(static_cast<uint16_t>(words[2 * p] >> 16)),
                HalfToFloat(static_cast<uint16_t>(words[2 * p + 1] & 0xffffu))};
        for (int a = 0; a < 3; a++) {
            const float v = std::clamp(c[a], 0.0f, 1.0f) * 255.0f + 0.5f;
            rgb[3 * p + a] = static_cast<uint8_t>(v);
        }
    }
    return rgb;
}

void Trainer::saveModel(const std::filesystem::path& ply,
                        const std::filesystem::path& checkpoint,
                        const glm::mat4& transform) {
    Impl& impl = *m_impl;
    const uint32_t count = gaussianCount();
    if (count > impl.cap) throw std::runtime_error("Gaussian count exceeds capacity");
    SaveGaussianModelChunks(ply, checkpoint, count, [&](size_t first, size_t size) {
        std::vector<float> geometry(size * kGeomStride);
        std::vector<uint32_t> sh(size * kRestStride);
        impl.rt.download(impl.geom[impl.cur], geometry.data(), geometry.size() * sizeof(float),
                         first * kGeomStride * sizeof(float));
        impl.rt.download(impl.rest_sh[impl.cur], sh.data(), sh.size() * sizeof(uint32_t),
                         first * kRestStride * sizeof(uint32_t));
        return detail::DecodeModel(geometry, sh, transform);
    });
}

uint32_t Trainer::gaussianCount() {
    uint32_t count = 0;
    m_impl->rt.download(m_impl->state, &count, 4, 4 * kStN);
    return count;
}

uint64_t Trainer::allocatedBytes() const {
    return m_impl->rt.allocatedBytes();
}

}  // namespace cross3dgs::instant
