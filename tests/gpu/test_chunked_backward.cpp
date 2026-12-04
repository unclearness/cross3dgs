// Raster backward conformance on many overlapping Gaussians per tile: the
// chunked pixel-stream backward (several shared-memory chunks, partial last
// chunk, subgroups with differing terminals) and the per-splat backward
// (multiple 128-splat batches, tile-terminal skip) must reproduce the
// atomic-free exact gather gradients.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

#include <glm/glm.hpp>

#include "cross3dgs/gaussian_forward.h"

namespace {
using namespace cross3dgs;

constexpr uint32_t kWidth = 64;
constexpr uint32_t kHeight = 60;

// opaque: denser, high-opacity scene so pixels terminate well before the end
// of their tile list and tiles exceed one 128-splat per-splat batch.
GaussianStateCpu MakeScene(bool opaque) {
    std::mt19937 rng(opaque ? 99 : 1234);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    // Neither count is a multiple of any chunk size.
    const uint32_t gaussians = opaque ? 389 : 173;
    GaussianStateCpu state;
    for (uint32_t i = 0; i < gaussians; i++) {
        state.means.emplace_back((u(rng) - 0.5f) * 2.2f,
                                 (u(rng) - 0.5f) * 2.0f, 2.5f + 2.0f * u(rng),
                                 0.0f);
        state.scales_opacity.emplace_back(0.05f + 0.15f * u(rng),
                                          0.05f + 0.15f * u(rng),
                                          0.05f + 0.15f * u(rng),
                                          opaque ? 0.9f + 0.09f * u(rng)
                                                 : 0.2f + 0.6f * u(rng));
        state.rotations.push_back(glm::normalize(
                glm::vec4(1.0f, u(rng) - 0.5f, u(rng) - 0.5f, u(rng) - 0.5f)));
        state.sh_dc.emplace_back(u(rng) - 0.5f, u(rng) - 0.5f, u(rng) - 0.5f,
                                 0.0f);
    }
    state.sh_rest.assign(static_cast<size_t>(gaussians) * 12, glm::vec4(0.0f));
    return state;
}

GaussianGradientCpu Run(const GaussianStateCpu& state, bool exact_gather,
                        uint32_t chunk, bool per_splat, std::string* label) {
    Camera camera;
    camera.width = kWidth;
    camera.height = kHeight;
    camera.fx = 50.0f;
    camera.fy = 50.0f;
    camera.cx = 32.0f;
    camera.cy = 30.0f;
    camera.model = CameraModel::Pinhole;
    FloatImage target;
    target.width = kWidth;
    target.height = kHeight;
    target.pixels.assign(static_cast<size_t>(kWidth) * kHeight * 4, 0.3f);
    GaussianForwardConfig config{.width = kWidth,
                                 .height = kHeight,
                                 .gaussian_capacity = state.size(),
                                 .tile_size = 16,
                                 .tile_bin_capacity = 512,
                                 .enable_backward = true};
    config.atomic_free_exact_backward = exact_gather;
    config.force_pixel_subgroup_backward = !exact_gather && !per_splat;
    config.force_per_splat_backward = per_splat;
    config.force_cas_scatter_backward = !exact_gather;
    config.chunked_raster_backward = chunk;
    GaussianForwardProgram program(config);
    program.uploadState(state);
    program.uploadTarget(target);
    program.setCamera(camera);
    program.execute();
    const auto stats = program.stats();
    *label = program.schedule().backward_work_assignment + " max_tile=" +
             std::to_string(stats.max_tile_count) +
             " overflow=" + std::to_string(stats.overflow_count);
    return program.downloadGradients();
}

double RelativeError(const GaussianGradientCpu& a, const GaussianGradientCpu& b) {
    double max_abs = 0.0, max_diff = 0.0;
    const auto visit = [&](const std::vector<glm::vec4>& x,
                           const std::vector<glm::vec4>& y) {
        for (size_t i = 0; i < x.size(); i++) {
            for (int c = 0; c < 4; c++) {
                max_abs = std::max(max_abs, double(std::abs(x[i][c])));
                max_diff = std::max(max_diff, double(std::abs(x[i][c] - y[i][c])));
            }
        }
    };
    visit(a.means, b.means);
    visit(a.scales_opacity, b.scales_opacity);
    visit(a.rotations, b.rotations);
    visit(a.sh_dc, b.sh_dc);
    return max_abs > 0.0 ? max_diff / max_abs : 1.0;
}
}  // namespace

int main() {
    int failures = 0;
    for (bool opaque : {false, true}) {
        const auto state = MakeScene(opaque);
        std::string label;
        const auto reference = Run(state, true, 0, false, &label);
        std::cout << (opaque ? "[opaque] " : "[translucent] ")
                  << "exact_gather: " << label << "\n";
        if (label.find("max_tile=") == std::string::npos) failures++;
        const auto check = [&](const char* name, uint32_t chunk, bool per_splat) {
            const auto gradients = Run(state, false, chunk, per_splat, &label);
            const double error = RelativeError(reference, gradients);
            const bool ok = std::isfinite(error) && error < 1e-4;
            std::cout << "  " << name << " " << chunk << " (" << label
                      << "): relative max error " << error
                      << (ok ? "" : "  FAIL") << "\n";
            failures += ok ? 0 : 1;
        };
        for (uint32_t chunk : {0u, 4u, 8u, 16u, 32u}) check("chunk", chunk, false);
        check("per_splat", 0, true);
    }
    return failures == 0 ? 0 : 1;
}
