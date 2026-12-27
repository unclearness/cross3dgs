#include "model.h"

#include <cmath>
#include <stdexcept>

namespace cross3dgs::instant::detail {
namespace {

float DecodeChannel(uint32_t word, int channel, float scale) {
    const int bits = static_cast<int>((word >> (9 * channel)) & 511u);
    return static_cast<float>(bits < 256 ? bits : bits - 512) * scale;
}

void CheckFinite(const glm::vec4& value) {
    for (int i = 0; i < 4; ++i) {
        if (!std::isfinite(value[i])) {
            throw std::runtime_error("non-finite Gaussian in InstantGS model");
        }
    }
}

}  // namespace

GaussianStateCpu DecodeModel(std::span<const float> geometry,
                             std::span<const uint32_t> coefficients,
                             const glm::mat4& transform) {
    const size_t count = geometry.size() / kGeomStride;
    if (geometry.size() != count * kGeomStride ||
        coefficients.size() != count * kRestStride) {
        throw std::invalid_argument("incomplete packed Gaussian records");
    }
    const float scale = glm::length(glm::vec3(transform[0]));
    if (!(scale > 0.0f) || !std::isfinite(scale)) {
        throw std::invalid_argument("invalid model normalization scale");
    }
    CheckFinite(transform[3]);
    // A reflection is a proper rotation composed with inversion. Inversion
    // leaves covariance unchanged and negates only the odd SH bands.
    const glm::mat3 axes = glm::mat3(transform) / scale;
    const bool inverted = glm::determinant(axes) < 0.0f;
    GaussianStateCpu state;
    state.means.reserve(count);
    state.scales_opacity.reserve(count);
    state.rotations.reserve(count);
    state.sh_dc.reserve(count);
    state.sh_rest.assign(count * 12, glm::vec4(0.0f));
    for (size_t i = 0; i < count; ++i) {
        const float* g = geometry.data() + i * kGeomStride;
        const glm::vec3 point(g[0], g[1], g[2]);
        state.means.emplace_back(inverted ? -point : point, 0.0f);
        state.scales_opacity.emplace_back(
                scale * std::exp(g[4]), scale * std::exp(g[5]),
                scale * std::exp(g[6]), 1.0f / (1.0f + std::exp(-g[3])));
        const glm::vec4 q(g[8], g[9], g[10], g[11]);  // w, x, y, z
        const float norm = glm::length(q);
        state.rotations.push_back(norm < 1e-12f ? glm::vec4(1, 0, 0, 0) : q / norm);
        state.sh_dc.emplace_back(g[12], g[13], g[14], 0.0f);
        CheckFinite(state.means.back());
        CheckFinite(state.scales_opacity.back());
        CheckFinite(state.rotations.back());
        CheckFinite(state.sh_dc.back());
        for (int k = 0; k < 15; ++k) {
            const uint32_t word = coefficients[i * kRestStride + k];
            const int exponent = static_cast<int>(word >> 27) - 34;
            const float sign = inverted && (k < 3 || k >= 8) ? -1.0f : 1.0f;
            const float factor = std::ldexp(sign, exponent);
            for (int c = 0; c < 3; ++c) {
                const int lane = 3 * k + c;
                state.sh_rest[12 * i + lane / 4][lane % 4] =
                        DecodeChannel(word, c, factor);
            }
        }
    }
    // Turn both the orientation and the view-dependent colour. Scaling
    // and translating means alone would break the existing orbit viewer.
    auto result = RotateGaussianState(state, inverted ? -axes : axes);
    for (auto& mean : result.means) {
        mean = glm::vec4(scale * glm::vec3(mean) + glm::vec3(transform[3]), 0.0f);
        CheckFinite(mean);
    }
    return result;
}

}  // namespace cross3dgs::instant::detail
