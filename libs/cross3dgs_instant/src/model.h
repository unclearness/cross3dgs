#pragma once

#include <cstdint>
#include <span>

#include "cross3dgs/gaussian_state.h"

namespace cross3dgs::instant::detail {

// The on-device formats are defined in common.glsl and codec.glsl.
inline constexpr uint32_t kGeomStride = 16;
inline constexpr uint32_t kRestStride = 16;

// Decode a bounded range of complete records into the viewer's world.
GaussianStateCpu DecodeModel(std::span<const float> geometry,
                             std::span<const uint32_t> coefficients,
                             const glm::mat4& normalized_from_colmap);

}  // namespace cross3dgs::instant::detail
