// Checkpoint and RGB quantization should have no systematic dark bias.
// Some drivers pack both halves with a single round-toward-zero operation.
#ifdef ROUND_HALF_RTE
uint roundToHalf(float v) {
    uint bits = floatBitsToUint(v);
    uint sign_bit = (bits >> 16u) & 0x8000u;
    uint mag = bits & 0x7fffffffu;
    if (mag < 0x38800000u) return sign_bit | uint(roundEven(abs(v) * 16777216.0));
    if (mag >= 0x47800000u) return sign_bit | (mag > 0x7f800000u ? 0x7e00u : 0x7c00u);
    uint rounded = mag + 4095u + ((mag >> 13u) & 1u);
    return sign_bit | ((rounded - 0x38000000u) >> 13u);
}

uint packPair(vec2 v) {
    return roundToHalf(v.x) | (roundToHalf(v.y) << 16u);
}
#else
#define packPair packHalf2x16
#endif
