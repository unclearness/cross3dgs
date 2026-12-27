// Per-draw constants shared by the projection, raster, loss and step kernels.
layout(push_constant) uniform Frame {
    uint width;
    uint height;
    uint tiles_x;
    uint tiles_y;
    uint views;
    uint sh_degree;
    uint flags;
    uint depth_bits;
    uint view_ids[8];
    uint target_ids[8];
    float compact_mult;
    float depth_scale;
    uint pair_cap;
    uint iteration;
    uint aux0;
    uint aux1;
    uint aux2;
    uint aux3;
} pc;

// Use at most four Gaussians per pixel. A 28x9 loss strip can
// therefore clear at most ceil(4 * 28 * 9 / 32) = 32 visibility words.
// For larger draws projection clears the gradients as it writes splats.
// Both stages must agree on which one owns the clear.
bool clearGradientsInLoss(uint n) {
#ifdef CLEAR_IN_LOSS
    return (n + 3u) / 4u <= pc.width * pc.height;
#else
    return false;
#endif
}

// Without density or frequency statistics, the optimizer consumes only
// components 0..8. Store two vec4 rows per projection, followed by a
// contiguous plane of opacity gradients, one float per projection.
bool compactGrads() {
    return (pc.flags & FRAME_COMPACT_GRADS) != 0u;
}

uint gradRow(uint splat) {
    return splat * (compactGrads() ? 2u : 3u);
}

uint opacityBase(uint records) {
    return 8u * records;
}

// When many records need clearing, load one bit per projection instead
// of rereading each Gaussian's flags once per view.
bool useVisibilityMasks(uint n) {
#ifdef KERNEL_WIDTH
    // A narrower projection subgroup cannot write a whole visibility
    // word. Have loss use the existing per-Gaussian flags instead.
    return false;
#else
    return n >= pc.width * pc.height;
#endif
}

uint visibilityWords(uint n) {
    return (n + 31u) / 32u;
}
