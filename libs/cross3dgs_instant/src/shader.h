#ifndef CROSS3DGS_INSTANT_SHADER_H
#define CROSS3DGS_INSTANT_SHADER_H

#include "cross3dgs/gpu/gpu_program.h"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace cross3dgs::instant::detail {

// Per-draw push constants, shared with frame.glsl.
constexpr uint32_t kFrameStats = 1;
constexpr uint32_t kFrameEntropy = 2;
constexpr uint32_t kFrameFreq = 4;
constexpr uint32_t kFrameTrain = 8;
constexpr uint32_t kFrameEma = 16;
constexpr uint32_t kFrameCompactGrads = 32;
constexpr uint32_t kFrameCompactPixels = 64;

struct Frame {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t tiles_x = 0;
    uint32_t tiles_y = 0;
    uint32_t views = 0;
    uint32_t sh_degree = 0;
    uint32_t flags = 0;
    uint32_t depth_bits = 0;
    uint32_t view_ids[8] = {};
    uint32_t target_ids[8] = {};
    float compact_mult = 1.0f;
    float depth_scale = 1.0f;
    uint32_t pair_cap = 0;
    uint32_t iteration = 0;
    uint32_t aux[4] = {};
};
static_assert(sizeof(Frame) == 128, "Frame must match the GLSL block");

inline uint32_t FloatBits(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

// Two halo lanes on either side of the SSIM strip (loss.comp).
constexpr uint32_t kLossColumns = 28;
// Nine output rows amortize the four halo rows. At four projections per
// pixel the subgroup still reads at most one visibility word per lane.
constexpr uint32_t kLossRows = 9;
static_assert(4 * kLossColumns * kLossRows <= 32 * 32);

// Two transposes, per-digit sums and up to 16 subgroup totals.
constexpr uint32_t kPairedScatterBytes = (2 * 2048 + 256 + 16) * sizeof(uint32_t);

std::string_view EmbeddedShader(std::string_view name);

inline std::string ExpandShader(const std::filesystem::path& dir,
                                const std::string& file, int depth = 0) {
    if (depth > 8) {
        throw std::runtime_error("shader include depth exceeded");
    }
    std::istringstream embedded;
    std::ifstream external;
    if (dir.empty()) {
        const auto source = EmbeddedShader(file);
        if (source.empty()) throw std::runtime_error("missing embedded shader " + file);
        embedded.str(std::string(source));
    } else {
        external.open(dir / file, std::ios::binary);
        if (!external) {
            throw std::runtime_error("cannot open shader " + (dir / file).string());
        }
    }
    std::istream& lines = dir.empty() ? static_cast<std::istream&>(embedded) : external;
    std::ostringstream out;
    std::string line;
    while (std::getline(lines, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        const size_t at = line.find("#include");
        if (at != std::string::npos &&
            line.find_first_not_of(" \t") == at) {
            const size_t open = line.find('"', at);
            const size_t close = line.find('"', open + 1);
            if (open == std::string::npos || close == std::string::npos) {
                throw std::runtime_error("malformed include: " + line);
            }
            const std::string name = line.substr(open + 1, close - open - 1);
            out << ExpandShader(dir, name, depth + 1) << "\n";
        } else {
            out << line << "\n";
        }
    }
    return out.str();
}

inline bool SupportedSubgroup(uint32_t width) {
    return width == 16 || width == 32 || width == 64;
}

constexpr uint32_t kAmd = 0x1002;
constexpr uint32_t kIntel = 0x8086;
constexpr uint32_t kQualcomm = 0x5143;
constexpr uint32_t kArm = 0x13b5;

inline bool Mali16(const gpu::DeviceCaps& caps) {
    return caps.vendor_id == kArm && caps.subgroup_size == 16;
}

// Enable paired half arithmetic only on the verified Mali-G1 model.
// Other 16-lane implementations use the same queue with FP32 recurrences.
inline bool PairedRows(const gpu::DeviceCaps& caps) {
    return Mali16(caps) && caps.device_id == 0xe8800010 && caps.f16_arithmetic;
}

inline uint32_t LossColumns(const gpu::DeviceCaps& caps, bool narrow = false) {
    return caps.subgroup_size == 16 || narrow ? 12 : kLossColumns;
}

inline bool PreferCas(const gpu::DeviceCaps& caps) {
    return caps.vendor_id == kAmd && caps.device_id == 0x7550;
}

inline bool NarrowKernels(const gpu::DeviceCaps& caps) {
    return caps.vendor_id == kIntel && caps.subgroup_size_control &&
           caps.subgroup_size == 32 && caps.min_subgroup_size <= 8;
}

inline bool TiledLoss(const gpu::DeviceCaps& caps, bool narrow = false) {
    const bool adreno = caps.vendor_id == kQualcomm && caps.subgroup_size == 64;
    const bool simd16 = narrow && NarrowKernels(caps);
    const uint32_t threads = (simd16 ? 16 : 32) * (kLossRows + 4);
    return (adreno || simd16) && caps.max_workgroup_invocations >= threads &&
           caps.max_shared_memory >= threads * 3 * 16;
}

// The fused tail is tuned for a full 32-bit visibility word. Native
// 16-lane devices and Intel's short SIMD kernels use separate passes.
inline bool SupportsStepProjection(const gpu::DeviceCaps& caps) {
    return caps.subgroup_size != 16 && !NarrowKernels(caps) &&
           caps.max_storage_buffer_bindings >= 15;
}

// The radix passes keep their native 32-bit ballots. Intel's wider SIMD
// compiler spills heavily in long-lived pixel and optimizer recurrences.
inline uint32_t KernelSubgroup(const gpu::DeviceCaps& caps,
                               const std::string& file) {
    if (!NarrowKernels(caps)) return 0;
    if (file == "raster_forward.comp" || file == "raster_backward_queued.comp" ||
        file == "loss.comp") return 16;
    if (file == "project.comp" || file == "step.comp" || file == "freq_stats.comp" ||
        file == "gather_geom.comp" || file == "gather_sh.comp" ||
        file == "long_axis_count.comp" || file == "structure_count.comp" ||
        file == "structure_select.comp") return 8;
    return 0;
}

// Keep the trainer and the independent kernel tests on matching variants.
inline std::string LoadShader(const gpu::DeviceCaps& caps,
                              const std::filesystem::path& dir,
                              const std::string& file, uint32_t subgroup = 0) {
    std::string source = ExpandShader(dir, file);
    std::string config;
    if (caps.max_compute_groups_x < (1u << 20)) config += "#define LIMITED_GRID 1\n";
    // Both tested RADV and Qualcomm drivers truncate packed halves.
    if (caps.vendor_id == kAmd || caps.vendor_id == kQualcomm) {
        config += "#define ROUND_HALF_RTE 1\n";
    }
    if (caps.subgroup_size == 64) config += "#define WIDE_SUBGROUP 1\n";
    if (caps.subgroup_size == 16) {
        config += "#define NATIVE_16 1\n#define SINGLE_WAVE_SCAN 1\n";
        subgroup = 16;
    }
    if (subgroup) {
        config += "#define KERNEL_WIDTH " + std::to_string(subgroup) + "u\n";
    }
    if (file == "step.comp" && Mali16(caps)) config += "#define FIXED_VIEW_SLOTS 1\n";
    // On the RX 9070 XT compare-and-swap substantially outperforms
    // native buffer float add. Keep native adds as the scalar reference.
    if (!caps.float32_atomic_add ||
        (PreferCas(caps) && file == "raster_backward_queued.comp")) {
        config += "#define EMULATE_FLOAT_ADD 1\n";
    }
    if (file == "raster_backward_queued.comp" && PairedRows(caps)) {
        config += "#define PAIRED_ROWS 1\n";
    }
    source.insert(source.find('\n') + 1, config);
    return source;
}

}  // namespace cross3dgs::instant::detail

#endif  // CROSS3DGS_INSTANT_SHADER_H
