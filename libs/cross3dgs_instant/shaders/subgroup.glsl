// The radix and visibility layouts use 32-bit words on both wave32 and
// wave64. In a full subgroup each half of wave64 owns its own word.
#ifdef WIDE_SUBGROUP
#define WAVE_WIDTH 64u
#define WAVE_WORD (gl_SubgroupInvocationID >> 5u)
#define WORD_LANE (gl_SubgroupInvocationID & 31u)
#define WORD_INDEX (gl_SubgroupID * 2u + WAVE_WORD)

// On Adreno 740 multiple consecutive OpGroupNonUniformBallot operations
// can lose bits. Build the same two words with a native OR reduction.
uvec4 waveBallot(bool present) {
    uint bit = uint(present) << WORD_LANE;
    uvec2 bits = WAVE_WORD == 0u ? uvec2(bit, 0) : uvec2(0, bit);
    return uvec4(subgroupOr(bits), 0, 0);
}
#else
#ifdef KERNEL_WIDTH
#define WAVE_WIDTH KERNEL_WIDTH
#else
#define WAVE_WIDTH 32u
#endif
#define WAVE_WORD 0u
#define WORD_LANE gl_SubgroupInvocationID
#define WORD_INDEX gl_SubgroupID
#define waveBallot subgroupBallot
#endif
