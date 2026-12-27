// Shared constants and layouts of the InstantGS Vulkan port.
#define TILE_W 16
#define TILE_H 8
#define TILE_PIXELS 128
#define BUCKET_SHIFT 7u   // scalar path: 128 splats
#define MATRIX_SHIFT 6u   // matrix path: two 64-splat buckets per subgroup
#define MATRIX_BUCKET (1u << MATRIX_SHIFT)

#define CAM_STRIDE 32u    // floats per camera row
#define SPLAT_STRIDE 8u   // words per projected splat
#define GRAD_STRIDE 12u   // allocated floats per projection
// Per-Gaussian state: four 64-byte rows.
#define GEOM_STRIDE 16u   // xyz, opacity | log-scale xyz, - | quaternion wxyz | dc rgb, -
#define REST_STRIDE 16u   // 15 SH rest coefficients (9-bit rgb, shared exponent)
#define MOM_STRIDE 16u    // 12 geometry words (m16 | root16 << 16), 16 SH root bytes
#define SHM_STRIDE 16u    // SH first moments: dc, then the 15 rest coefficients
#define STAT_STRIDE 4u    // grad sum, abs grad sum, denom, meta
#define FREQ_STRIDE 4u    // views | high<<16, low | kx<<16, ky | kz<<16, slot
#define HYPER_STRIDE 16u  // floats per iteration in the optimizer table
#define PROBE_CELLS 27u

// Slots of the GPU state buffer.
#define ST_N 0u           // live Gaussian count
#define ST_PAIRS 1u       // pair counter of the current draw
#define ST_FLAGS 2u       // sticky overflow flags
#define ST_SORT_COUNT 3u  // pairs to sort (clamped to capacity)
#define ST_NEW_N 4u       // Gaussian count after the pending density event
#define ST_PROBE_USED 5u  // bump allocator of probe rows
#define ST_PRUNE_CUT 6u   // optimizer-prune cut key
#define ST_PRUNE_TIES 7u  // ties still to remove at the cut
#define ST_VISIBLE 8u     // 8 per-view visible counts
#define ST_PRUNE_RANK 16u
#define ST_PRUNE_PREFIX 17u
#define ST_TIE_COUNTER 18u
#define ST_PEAK_PAIRS 19u
#define ST_PEAK_N 20u
#define ST_LARGE 21u      // splats queued for the parallel pair writer
#define ST_PEAK_LARGE 22u
#define ST_PREV_PAIRS 23u // previous draw, checked by the fused optimizer

#define FLAG_PAIR_OVERFLOW 1u
#define FLAG_GAUSSIAN_OVERFLOW 2u
#define FLAG_PROBE_OVERFLOW 4u
#define FLAG_SPLIT_CLAMPED 8u

// Density events.  A source Gaussian produces `count` outputs; the outputs of
// all sources are packed in source order (stable compaction).
#define SCAN_BLOCK 4096u
#define SCAN_BLOCK_SHIFT 12u
#define MODE_COPY 0u        // survivors keep every per-Gaussian array
#define MODE_LONG_AXIS 1u   // count 2 = split along the longest axis
#define MODE_STRUCTURE 2u   // clones and probe-guided grid splits
#define AUX_SPLIT 0x80000000u
#define SEL_CLONE 1u
#define SEL_SPLIT 2u
#define SEL_PRUNE 4u
#define SEL_PROTECTED 8u
#define PRUNE_BINS 2048u
#define PRUNE_DISABLED 0xffffffffu

// Slots (4 words each) of the indirect-dispatch buffer.
#define IND_GAUSSIANS 1u
#define IND_SORT 2u
#define IND_PAIRS 3u
#define IND_NEW_GAUSSIANS 4u
#define IND_SCAN0 5u
#define IND_SCAN1 6u
#define IND_PROBE_ROWS 7u
#define IND_BUCKETS 8u
#define IND_LARGE 9u

// Word offsets in the same 64-word buffer. The forward pass counts full
// buckets and groups tails by decreasing length (63..56, 55..48, ...).
// Loss turns these counts into exclusive ends in the dispatch order.
#define QUEUE_FULL 0u
#define QUEUE_COUNTS 40u
#define QUEUE_ENDS 48u
#define TAIL_QUEUES 8u

// The minimum Vulkan limit is 65535 groups along each dimension.
// Padding only affects the last row. Every consumer guards its live count.
uvec2 dispatchGrid(uint groups) {
#ifdef LIMITED_GRID
    uint rows = max(1u, (groups + 65534u) / 65535u);
    return uvec2((groups + rows - 1u) / rows, rows);
#else
    return uvec2(groups, 1u);
#endif
}

uint linearGroup() {
#ifdef LIMITED_GRID
    return gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x;
#else
    return gl_WorkGroupID.x;
#endif
}

// Groups of four radix partitions store one uvec4 per digit.
uint partitionCounter(uint part, uint digit) {
    return ((part / 4u) * 256u + digit) * 4u + (part & 3u);
}

// In small draws, the serial pair emitter tags halves outside the
// conservative pixel bounds. Large splats always visit both halves.
#define SKIP_LEFT 0x80000000u
#define SKIP_RIGHT 0x40000000u

// A splat that covers more tiles than this is written by project_large.
#define LARGE_THRESHOLD 24u
#define LARGE_STRIDE 24u  // words per queued splat

// Columns of the per-iteration optimizer table.
#define HY_XYZ_STEP 0u       // lr / (1 - beta1^t)
#define HY_SCALE_STEP 1u
#define HY_ROTATION_STEP 2u
#define HY_DC_STEP 3u
#define HY_SH_STEP 4u
#define HY_OPACITY_STEP 5u
#define HY_K 6u              // 1 / sqrt(1 - beta2^t)
#define HY_SCALE_LR 7u       // raw learning rates used by the regularizers
#define HY_SCALE_REG 8u
#define HY_OPACITY_LR 9u
#define HY_ENTROPY 10u
#define HY_EMA_WEIGHT 11u
#define HY_BETA1 12u
#define HY_BETA2 13u
#define HY_EPS 14u

const float kPenaltyLimit = 10.0;
const float kEntropyCutoff = 1e-6;

// Frame flags.
#define FRAME_STATS 1u    // accumulate densification statistics (abs grads)
#define FRAME_ENTROPY 2u  // opacity entropy regularizer is active
#define FRAME_FREQ 4u     // frequency-statistics iteration (max-T flags)
#define FRAME_TRAIN 8u    // training draw: zero projected gradients
#define FRAME_EMA 16u     // EMA tail is active
#define FRAME_COMPACT_GRADS 32u   // only the nine optimizer components
#define FRAME_COMPACT_PIXELS 64u  // pack last into the unused fourth loss channel
#define PACKED_PIXEL_BIT 128u     // bit 7 in the bucket length byte

const float kNearPlane = 0.2;
const float kFrustumGuard = 1.3;
const float kFilterVariance = 0.1;
const float kLog2e = 1.4426950408889634;
const float kLn2 = 0.6931471805599453;
const float kMaxAlpha = 255.0 / 256.0;
const float kMinAlphaLog2 = -8.0;
const float kStopTransmittance = 1.0 / 8192.0;
const float kShC0 = 0.28209479177387814;

float sigmoid(float x) {
    return 1.0 / (1.0 + exp(-x));
}

float logit(float p) {
    return log(p / (1.0 - p));
}

// Children per axis mapped onto the 3 probe cells of that axis.
uint probeSegment(uint k, uint cell) {
    return cell == 1u ? (k & 1u) : (k >> 1u);
}

uint probeCellOf(uint index, uint k) {
    uint half_k = k >> 1u;
    return index < half_k ? 0u : (index < half_k + (k & 1u) ? 1u : 2u);
}

uint pcg(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
