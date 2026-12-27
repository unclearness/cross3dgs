#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cross3dgs::instant {
struct TrainOptions;

namespace detail {

// Density-control actions scheduled after the optimizer step of an iteration
// (arguments/schedule.py of InstantGS).
struct Event {
    bool structure = false;
    bool long_axis = false;
    bool reset = false;
    bool prune = false;
    bool any() const { return structure || long_axis || reset || prune; }
};

struct Step {
    uint32_t level = 0;  // index into Schedule::scales
    uint32_t views = 0;
    uint32_t view_ids[8] = {};
    uint32_t sh_degree = 0;
    uint32_t flags = 0;
    float entropy_weight = 0.0f;
    Event event;
};

// Build the complete update sequence before allocating GPU resources.
// Entries [1, iterations) are updates. The extra final slot matches the
// one-based optimizer table used by the shaders.
struct Schedule {
    Schedule(const TrainOptions& options, size_t camera_count);

    std::vector<Step> steps;
    std::vector<uint32_t> scales{1};  // full resolution, then lower resolutions
    uint32_t max_views = 1;
    int tail_start = -1;
    uint32_t ema_steps = 0;
};

}  // namespace detail
}  // namespace cross3dgs::instant
