// Storage descriptors are limited to 128 MiB on some GPUs. A large
// allocation is exposed through up to eight ranges, each with a constant
// descriptor index. A dynamically indexed SSBO can fail pipeline creation
// on Adreno even when the descriptor-indexing feature is advertised.
#ifdef PAGED_STORAGE
#define PAGE_CASES(op, data, field) \
    case 0u: op(data[0].field[off]); break; \
    case 1u: op(data[1].field[off]); break; \
    case 2u: op(data[2].field[off]); break; \
    case 3u: op(data[3].field[off]); break; \
    case 4u: op(data[4].field[off]); break; \
    case 5u: op(data[5].field[off]); break; \
    case 6u: op(data[6].field[off]); break; \
    default: op(data[7].field[off]); break
#define PAGE_READ(element) return element
#define PAGE_WRITE(element) element = value
#define PAGE_SHIFT_v 25u
#define PAGE_SHIFT_q 23u
#define PAGE_SHIFT_pairs 24u
#define PAGE_ACCESS(op, data, field) \
    uint off = index & ((1u << PAGE_SHIFT_ ## field) - 1u); \
    switch (index >> PAGE_SHIFT_ ## field) { PAGE_CASES(op, data, field); }
#define PAGE_READER(T, field, data) \
    T load_ ## data(uint index) { PAGE_ACCESS(PAGE_READ, data, field) }
#define PAGE_WRITER(T, field, data) \
    void store_ ## data(uint index, T value) { PAGE_ACCESS(PAGE_WRITE, data, field) }
#define LARGE_READ(slot, Block, T, field, data) \
    layout(std430, binding = slot) readonly buffer Block { T field[]; } data[8]; \
    PAGE_READER(T, field, data)
#define LARGE_WRITE(slot, Block, T, field, data) \
    layout(std430, binding = slot) writeonly buffer Block { T field[]; } data[8]; \
    PAGE_WRITER(T, field, data)
#define LARGE_RW(slot, Block, T, field, data) \
    layout(std430, binding = slot) buffer Block { T field[]; } data[8]; \
    PAGE_READER(T, field, data) PAGE_WRITER(T, field, data)
#define WORD_AT(data, at) load_ ## data(uint(at))
#define ROW_AT(data, at) load_ ## data(uint(at))
#define WRITE_WORD(data, at, value) store_ ## data(uint(at), value)
#define WRITE_ROW(data, at, value) store_ ## data(uint(at), value)
#define GRAD_CAPACITY(field, stride) pc.aux3
#else
#define LARGE_READ(slot, Block, T, field, data) \
    layout(std430, binding = slot) readonly buffer Block { T field[]; } data;
#define LARGE_WRITE(slot, Block, T, field, data) \
    layout(std430, binding = slot) writeonly buffer Block { T field[]; } data;
#define LARGE_RW(slot, Block, T, field, data) \
    layout(std430, binding = slot) buffer Block { T field[]; } data;
#define WORD_AT(data, at) data.v[at]
#define ROW_AT(data, at) data.q[at]
#define WRITE_WORD(data, at, value) data.v[at] = value
#define WRITE_ROW(data, at, value) data.q[at] = value
#define GRAD_CAPACITY(field, stride) (uint(grads.field.length()) / (stride))
#endif

// Each checkpoint is a pair of packed half2 values. Keep the direct
// binding when the entire array fits within maxStorageBufferRange.
#ifdef PAGED_CHECKPOINTS
#define CHECKPOINTS_READ(slot) LARGE_READ(slot, BucketState, uvec2, pairs, bucket_state)
#define CHECKPOINTS_WRITE(slot) LARGE_WRITE(slot, BucketState, uvec2, pairs, bucket_state)
#define LOAD_CHECKPOINT(i) load_bucket_state(i)
#define STORE_CHECKPOINT(i, value) store_bucket_state(i, value)
#else
#define CHECKPOINTS_READ(slot) layout(std430, binding = slot) readonly buffer BucketState { uvec2 q[]; } bucket_state;
#define CHECKPOINTS_WRITE(slot) layout(std430, binding = slot) writeonly buffer BucketState { uvec2 q[]; } bucket_state;
#define LOAD_CHECKPOINT(i) bucket_state.q[i]
#define STORE_CHECKPOINT(i, value) bucket_state.q[i] = value
#endif
