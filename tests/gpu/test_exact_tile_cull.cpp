// Exact tile cull drops a (tile, Gaussian) pair only when the alpha >= 1/255
// ellipse misses the tile, i.e. when the pair contributes nothing. If so, the
// rendered image is unchanged and the gradients differ only by summation
// order. This is the condition for treating the cull as a schedule lowering
// rather than a quality-changing operating point (docs/speedup.md).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include <glm/glm.hpp>

#include "cross3dgs/gaussian_forward.h"

namespace {
using namespace cross3dgs;

constexpr uint32_t kWidth = 96;
constexpr uint32_t kHeight = 80;

// Elongated, rotated, low- and high-opacity Gaussians so many rectangle
// tiles lie outside the alpha ellipse (the cull has work to do).
GaussianStateCpu MakeScene(uint32_t seed, uint32_t count) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    GaussianStateCpu state;
    for (uint32_t i = 0; i < count; i++) {
        state.means.emplace_back((u(rng) - 0.5f) * 2.6f,
                                 (u(rng) - 0.5f) * 2.2f, 2.5f + 2.5f * u(rng),
                                 0.0f);
        const float long_axis = 0.05f + 0.35f * u(rng);
        state.scales_opacity.emplace_back(long_axis, 0.01f + 0.04f * u(rng),
                                          0.02f + 0.08f * u(rng),
                                          0.01f + 0.98f * u(rng));
        state.rotations.push_back(glm::normalize(
                glm::vec4(u(rng) - 0.5f, u(rng) - 0.5f, u(rng) - 0.5f,
                          u(rng) - 0.5f)));
        state.sh_dc.emplace_back(u(rng) - 0.5f, u(rng) - 0.5f, u(rng) - 0.5f,
                                 0.0f);
    }
    state.sh_rest.assign(static_cast<size_t>(count) * 12, glm::vec4(0.0f));
    return state;
}

struct Result {
    FloatImage color;
    GaussianGradientCpu gradients;
    uint32_t pairs = 0;
};

Result Run(const GaussianStateCpu& state, bool cull) {
    Camera camera;
    camera.width = kWidth;
    camera.height = kHeight;
    camera.fx = 70.0f;
    camera.fy = 70.0f;
    camera.cx = 48.0f;
    camera.cy = 40.0f;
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
    // Same scatter backward on both legs (the cull is incompatible with the
    // atomic-free gather); only the pair list differs.
    config.force_pixel_subgroup_backward = true;
    config.force_cas_scatter_backward = true;
    config.exact_tile_cull = cull;
    GaussianForwardProgram program(config);
    program.uploadState(state);
    program.uploadTarget(target);
    program.setCamera(camera);
    program.execute();
    Result result;
    result.pairs = program.debugPairIntegrity().x;
    result.color = program.downloadColor();
    result.gradients = program.downloadGradients();
    return result;
}

double MaxAbs(const std::vector<float>& a, const std::vector<float>& b) {
    double diff = 0.0;
    for (size_t i = 0; i < a.size(); i++)
        diff = std::max(diff, double(std::abs(a[i] - b[i])));
    return diff;
}

double RelativeGradientError(const GaussianGradientCpu& a,
                             const GaussianGradientCpu& b) {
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
    for (uint32_t seed : {7u, 11u, 23u}) {
        const auto state = MakeScene(seed, 300);
        const auto full = Run(state, false);
        const auto culled = Run(state, true);
        const double color_error = MaxAbs(full.color.pixels, culled.color.pixels);
        const double gradient_error =
                RelativeGradientError(full.gradients, culled.gradients);
        // Pixel values are identical sums in the same depth order: allow only
        // float noise. Gradients may differ by scatter summation order.
        const bool culled_some = culled.pairs < full.pairs;
        const bool ok = culled_some && color_error <= 1e-6 &&
                        std::isfinite(gradient_error) && gradient_error < 1e-4;
        std::cout << "seed " << seed << ": pairs " << full.pairs << " -> "
                  << culled.pairs << ", color max abs diff " << color_error
                  << ", gradient rel. max error " << gradient_error
                  << (ok ? "" : "  FAIL") << "\n";
        failures += ok ? 0 : 1;
    }
    return failures == 0 ? 0 : 1;
}
