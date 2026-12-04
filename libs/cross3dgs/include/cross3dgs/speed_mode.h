#pragma once

#include <cstdint>
#include <optional>
#include <string_view>

namespace cross3dgs {

// User-facing speed/quality trade-off. Each mode is a fixed bundle of the
// speedups surveyed in docs/perf_survey_experiment_log.md; the table below is
// the single definition shared by the desktop CLI, Android and iOS.
//
//   quality  exact changes only: render and gradients unchanged
//            (exact tile cull; chunked raster backward where the ledger
//            accepts it and the merge is u32 CAS).
//   normal   quality + changes with no measured quality loss
//            (BF16 Adam moments with stochastic rounding, sparse Adam 3).
//   fast     normal + changes that trade quality for time
//            (tile SSIM loss, 2x2 strided pixel sampling). The default.
//
// The camera-ready behavior (none of these) is the camera-ready branch of the
// repository; docs/speedup.md compares the modes with it. Modes only add:
// explicit per-option flags can enable more on top.
enum class SpeedMode : uint32_t { kQuality = 1, kNormal = 2, kFast = 3 };

inline constexpr SpeedMode kDefaultSpeedMode = SpeedMode::kFast;

struct SpeedModeSettings {
    bool exact_tile_cull = false;
    bool prefer_chunked_raster_backward = false;
    bool bf16_stochastic_moments = false;  // overrides fp32 moments
    uint32_t sparse_adam = 0;
    bool tile_ssim = false;
    uint32_t pixel_stride = 1;
};

inline constexpr SpeedModeSettings SpeedModeSettingsFor(SpeedMode mode) {
    SpeedModeSettings settings{};
    settings.exact_tile_cull = true;
    settings.prefer_chunked_raster_backward = true;
    if (mode == SpeedMode::kQuality) return settings;
    settings.bf16_stochastic_moments = true;
    settings.sparse_adam = 3;
    if (mode == SpeedMode::kNormal) return settings;
    settings.tile_ssim = true;
    settings.pixel_stride = 2;
    return settings;
}

inline constexpr std::optional<SpeedMode> ParseSpeedMode(std::string_view name) {
    if (name.empty()) return kDefaultSpeedMode;
    if (name == "quality") return SpeedMode::kQuality;
    if (name == "normal") return SpeedMode::kNormal;
    if (name == "fast") return SpeedMode::kFast;
    return std::nullopt;
}

inline constexpr const char* SpeedModeName(SpeedMode mode) {
    switch (mode) {
        case SpeedMode::kQuality: return "quality";
        case SpeedMode::kNormal: return "normal";
        default: return "fast";
    }
}

}  // namespace cross3dgs
