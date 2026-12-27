#include "schedule.h"

#include <algorithm>
#include <iterator>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>

#include "cross3dgs/instant/trainer.h"
#include "shader.h"

namespace cross3dgs::instant::detail {

namespace {

// Camera order is part of the training recipe. Draw from the end, leaving
// the new epoch behind any pending views when a batch spans two epochs.
class CameraSampler {
public:
    CameraSampler(uint32_t cameras, uint32_t seed) : cameras_(cameras), rng_(seed) {}

    void sample(Step& step, uint32_t batch) {
        batch = std::min(batch, cameras_);
        while (step.views < batch) {
            const auto available = [&](uint32_t id) {
                const auto end = step.view_ids + step.views;
                return std::find(step.view_ids, end, id) == end;
            };
            const auto it = std::find_if(stack_.rbegin(), stack_.rend(), available);
            if (it == stack_.rend()) {
                refill();
                continue;
            }
            step.view_ids[step.views++] = *it;
            stack_.erase(std::next(it).base());
        }
    }

private:
    void refill() {
        std::vector<uint32_t> order(cameras_);
        std::iota(order.begin(), order.end(), 0u);
        // Keep the same permutation for a seed across standard libraries.
        for (uint32_t i = cameras_; i > 1; --i) {
            std::swap(order[i - 1], order[rng_() % i]);
        }
        stack_.insert(stack_.begin(), order.rbegin(), order.rend());
    }

    uint32_t cameras_;
    std::mt19937 rng_;
    std::vector<uint32_t> stack_;
};

uint32_t BatchSize(const TrainOptions& opt, uint32_t iteration) {
    const auto count = std::min(opt.batch_sizes.size(), opt.batch_size_until_iter.size());
    for (size_t i = 0; i < count; ++i) {
        if (iteration < opt.batch_size_until_iter[i]) return opt.batch_sizes[i];
    }
    return opt.batch_sizes.empty() ? 1 : opt.batch_sizes.back();
}

}  // namespace

Schedule::Schedule(const TrainOptions& opt, size_t camera_count) {
    if (camera_count == 0 || camera_count > std::numeric_limits<uint32_t>::max()) {
        throw std::invalid_argument("expected a non-empty set of training cameras");
    }
    if (opt.iterations < 2 || opt.iterations > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("invalid end iteration");
    }
    if (opt.sh_degree_iterations.size() > 3) {
        throw std::invalid_argument("at most three SH degree changes are supported");
    }
    // Validate before filling the fixed-size view arrays in Step.
    for (const uint32_t batch : opt.batch_sizes) {
        if (batch == 0 || batch > 8) {
            throw std::runtime_error("expected 1 to 8 views per batch");
        }
        max_views = std::max(max_views, batch);
    }
    const uint32_t iterations = opt.iterations;
    const auto densification_range = [&](uint32_t interval) {
        std::vector<uint32_t> out;
        if (interval == 0) {
            return out;
        }
        const uint64_t first = (uint64_t(opt.densify_from_iter) / interval + 1) * interval;
        const uint32_t stop = std::min(opt.densify_until_iter, iterations);
        for (uint64_t i = first; i < stop; i += interval) {
            out.push_back(static_cast<uint32_t>(i));
        }
        return out;
    };
    int structure_until = -1;
    int densification_until = -1;
    std::vector<Event> events(iterations + 1);
    const std::vector<uint32_t> structure =
            densification_range(opt.structure_densification_interval);
    for (const uint32_t i : structure) {
        events[i].structure = true;
        structure_until = std::max(structure_until, static_cast<int>(i));
    }
    for (const uint32_t i : densification_range(opt.densification_interval)) {
        events[i].long_axis = !events[i].structure;
    }
    const uint32_t delay = opt.opacity_reset_after_structure_densify;
    const uint32_t structure_stop =
            std::min(opt.densify_until_iter, iterations);
    for (const uint32_t i : structure) {
        if (delay != 0 && delay < structure_stop - i) {
            events[i + delay].reset = true;
        }
    }
    int last_prune = -1;
    for (const uint32_t i : opt.prune_iterations) {
        if (i <= iterations) {
            events[i].prune = true;
            last_prune = std::max(last_prune, static_cast<int>(i));
        }
    }
    for (uint32_t i = 0; i <= iterations; i++) {
        if (events[i].structure || events[i].long_axis) {
            densification_until = static_cast<int>(i);
        }
        if (events[i].long_axis && (events[i].reset || events[i].prune)) {
            throw std::runtime_error(
                    "a long-axis split combined with an opacity reset or "
                    "prune is not supported");
        }
        if (events[i].structure && events[i].reset) {
            throw std::runtime_error(
                    "an opacity reset on a structure iteration is not "
                    "supported");
        }
    }

    const int last_iteration = static_cast<int>(iterations);
    const int tail = std::max({1, static_cast<int>(structure_stop), last_prune});
    tail_start = opt.ema_decay > 0.0 && tail < last_iteration ? tail : -1;
    ema_steps = tail_start >= 0
                        ? static_cast<uint32_t>(last_iteration - 1 - tail_start)
                        : 0;

    steps.resize(iterations + 1);
    if (opt.lambda_opacity_entropy > 0.0f && opt.opacity_entropy_stride > 0) {
        for (const uint32_t i : structure) {
            const uint64_t stop = std::min<uint64_t>(
                    iterations, uint64_t(i) + opt.opacity_entropy_window + 1);
            for (uint64_t j = i + 1; j < stop;
                 j += opt.opacity_entropy_stride) {
                steps[static_cast<size_t>(j)].entropy_weight = opt.lambda_opacity_entropy;
            }
        }
    }

    // Resolution levels: [0] is full resolution, then the schedule entries.
    std::vector<uint32_t> cutoffs;
    for (size_t i = 0; i < opt.res_downscales.size() &&
                       i < opt.res_downscale_until_iter.size();
         i++) {
        if (opt.res_downscales[i] > 1 && opt.res_downscale_until_iter[i] > 1) {
            scales.push_back(opt.res_downscales[i]);
            cutoffs.push_back(opt.res_downscale_until_iter[i]);
        }
    }

    if (!std::is_sorted(cutoffs.begin(), cutoffs.end())) {
        throw std::invalid_argument("resolution cutoffs must be ordered");
    }

    CameraSampler sampler(static_cast<uint32_t>(camera_count), opt.seed);
    for (uint32_t i = 1; i < iterations; i++) {
        Step& step = steps[i];
        sampler.sample(step, BatchSize(opt, i));
        const size_t index = std::upper_bound(cutoffs.begin(), cutoffs.end(),
                                              i) - cutoffs.begin();
        step.level = index < cutoffs.size()
                             ? static_cast<uint32_t>(index + 1)
                             : 0;
        for (const uint32_t at : opt.sh_degree_iterations) {
            step.sh_degree += i >= at ? 1 : 0;
        }
        step.flags = kFrameTrain;
        if (opt.density_control) {
            if (static_cast<int>(i) <= densification_until) {
                step.flags |= kFrameStats;
            }
            if (static_cast<int>(i) <= structure_until &&
                opt.freq_stats_interval != 0 &&
                i % opt.freq_stats_interval == 0) {
                step.flags |= kFrameFreq;
            }
            step.event = events[i];
        }
        if (step.entropy_weight != 0.0f) {
            step.flags |= kFrameEntropy;
        }
        if (tail_start >= 0 && static_cast<int>(i) > tail_start) {
            step.flags |= kFrameEma;
        }
    }
}

}  // namespace cross3dgs::instant::detail
