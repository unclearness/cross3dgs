#ifndef CROSS3DGS_INSTANT_STRUCTURE_TENSOR_H
#define CROSS3DGS_INSTANT_STRUCTURE_TENSOR_H

#include <cstdint>
#include <vector>

namespace cross3dgs::instant {

// InstantGS multi-scale structure tensor map of one image, computed on the
// CPU. `pixels` holds width * height packed 0x00BBGGRR values (R in the low
// byte). Returns width * height floats, row-major: sqrt(lambda_max) of the
// fused structure tensor, in [0, 1]. Fine detail gives values near 1,
// coarser detail lower ones and flat regions 0.
// Reentrant and single-threaded, so it can run on one worker per image.
std::vector<float> ComputeStructureTensorMap(const uint32_t* pixels,
                                             uint32_t width, uint32_t height);

}  // namespace cross3dgs::instant

#endif  // CROSS3DGS_INSTANT_STRUCTURE_TENSOR_H
