#include "../instant_fixture.h"

#include <algorithm>
#include <array>
#include <iostream>
#include <stdexcept>

#include "cross3dgs/instant/run.h"
#include "schedule.h"
#include "shader.h"

namespace {

using cross3dgs::instant::RunOptions;
using cross3dgs::instant::detail::Schedule;
using instant_test::Require;

void CheckRecipe() {
    using namespace cross3dgs::instant::detail;
    const RunOptions options;
    const auto& train = options.train;
    Require(train.strict_raster && train.lambda_dssim == 0.65f &&
                    train.compact_box_mult == 0.25f && train.iterations == 1000,
            "unexpected unified training defaults");

    const Schedule schedule(train, 9);
    Require(schedule.tail_start == 750 && schedule.ema_steps == 249, "EMA window");
    const std::array<uint32_t, 8> first_views{5, 2, 1, 4, 3, 6, 0, 7};
    uint32_t views = 0;
    for (uint32_t i = 1; i < train.iterations; ++i) {
        const auto& step = schedule.steps.at(i);
        const auto& event = step.event;
        Require(schedule.scales.at(step.level) == (i < 400 ? 4u : i < 600 ? 2u : 1u),
                "resolution phase");
        Require(step.views == (i < 800 ? 4u : 2u), "batch size");
        Require(step.sh_degree == uint32_t((i >= 150) + (i >= 350) + (i >= 550)),
                "SH degree");
        Require(event.structure == (i == 200 || i == 400 || i == 600), "structure split");
        Require(event.long_axis == (i >= 80 && i < 700 && i % 40 == 0 && !event.structure),
                "long-axis split");
        Require(event.reset == (i == 250 || i == 450 || i == 650), "opacity reset");
        Require(event.prune == (i == 500 || i == 750), "pruning");
        const bool entropy = i > 200 && i < 700 && i % 200 < 100 && i % 2 == 1;
        Require(step.entropy_weight == (entropy ? train.lambda_opacity_entropy : 0.0f),
                "entropy weight");
        uint32_t flags = kFrameTrain;
        if (i <= 680) flags |= kFrameStats;
        if (i <= 600 && i % 20 == 0) flags |= kFrameFreq;
        if (entropy) flags |= kFrameEntropy;
        if (i > 750) flags |= kFrameEma;
        Require(step.flags == flags, "scheduled shader flags");

        for (uint32_t j = 0; j < step.views; ++j, ++views) {
            const auto id = step.view_ids[j];
            const auto* current = step.view_ids + j;
            Require(id < 9 && std::find(step.view_ids, current, id) == current,
                    "invalid or repeated camera in batch");
            if (views < first_views.size()) {
                Require(id == first_views[views], "seeded camera order");
            }
        }
    }
    Require(views == 3596, "unexpected number of training views");
}

void CheckShortRun() {
    RunOptions options;
    options.setUpdates(3);
    options.train.density_control = false;
    const Schedule small(options.train, 2);
    for (uint32_t i = 1; i <= 3; ++i) {
        const auto& step = small.steps.at(i);
        Require(step.views == 2 && step.view_ids[0] != step.view_ids[1],
                "small camera set");
        Require(!step.event.any(), "unexpected density change");
    }
    Require(small.ema_steps == 0, "early stopping must not start EMA");
    for (const uint32_t size : {0u, 9u}) {
        options.train.batch_sizes = {size};
        try {
            const Schedule invalid(options.train, 10);
        } catch (const std::runtime_error&) {
            continue;
        }
        throw std::runtime_error("invalid batch size accepted");
    }
}

}  // namespace

int main() try {
    CheckRecipe();
    CheckShortRun();
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
