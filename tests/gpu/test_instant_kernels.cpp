// Dataset-independent checks for the InstantGS GLSL paths. The trainer uses
// its own indirect radix sort and pixel/gradient layouts.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>

#include <glm/glm.hpp>
#include <glm/packing.hpp>

#include "cross3dgs/gpu/compute_runtime.h"
#include "cross3dgs/instant/scene.h"
#include "shader.h"

namespace {

using cross3dgs::gpu::ComputeRuntime;
using cross3dgs::gpu::RtBuffer;
using cross3dgs::gpu::RtKernel;
using cross3dgs::gpu::RtShaderOptions;
using namespace cross3dgs::instant::detail;

constexpr RtShaderOptions kForwardOptions{RtShaderOptions::Optimization::Performance};
constexpr RtShaderOptions kMatrixOptions{RtShaderOptions::Optimization::SSA};
constexpr RtShaderOptions kChecked{RtShaderOptions::Optimization::Default, true};

std::string Source(const ComputeRuntime& rt, const std::filesystem::path& dir,
                   const std::string& file, uint32_t width = 0) {
    return LoadShader(rt.deviceCaps(), dir, file, width);
}

template <class T>
RtBuffer Upload(ComputeRuntime& rt, const char* name, const std::vector<T>& v) {
    const auto bytes = v.size() * sizeof(T);
    const auto buf = rt.createBuffer(name, bytes);
    rt.upload(buf, v.data(), bytes);
    return buf;
}

// With a 2x triangle filter a linear ramp samples at 2*i+0.5 inside
// the image and 5/7 pixels from the two ends. The vertical pass wraps the row
// cache twice, and each frame has a distinct blue channel.
void CheckPyramid(bool mapped) {
    cross3dgs::instant::ImageStack stack;
    stack.pixels = decltype(stack.pixels)(
            cross3dgs::instant::ImageAllocator<uint32_t>(mapped));
    stack.width = 10;
    stack.height = 14;
    stack.count = 2;
    for (uint32_t i = 0; i < stack.count; ++i) {
        for (uint32_t y = 0; y < stack.height; ++y) {
            for (uint32_t x = 0; x < stack.width; ++x) {
                stack.pixels.push_back((14 + 14 * x) | ((8 + 14 * y) << 8) | (i << 16));
            }
        }
    }
    const auto small = cross3dgs::instant::DownscaleStack(stack, 2);
    if (small.pixels.get_allocator().mapped != mapped) {
        throw std::runtime_error("image pyramid changed its memory type");
    }
    if (small.width != 5 || small.height != 7 || small.count != stack.count) {
        throw std::runtime_error("incorrect image pyramid dimensions");
    }
    for (uint32_t i = 0; i < small.count; ++i) {
        size_t j = 0;
        for (uint32_t g : {18u, 43u, 71u, 99u, 127u, 155u, 180u}) {
            for (uint32_t r : {24u, 49u, 77u, 105u, 130u}) {
                if (small.image(i)[j++] != (r | (g << 8) | (i << 16))) {
                    throw std::runtime_error("image pyramid sample mismatch");
                }
            }
        }
    }
}

// Reusing an indirect buffer must not hide writes through a cached
// descriptor, a transfer, or a different command buffer.
void CheckIndirect(ComputeRuntime& rt) {
    const auto write = rt.createKernel("write", R"(#version 450
        layout(local_size_x = 1) in;
        layout(std430, binding = 0) buffer Args { uvec4 groups[2]; };
        layout(push_constant) uniform Params { uint n; };
        void main() {
            groups[0] = uvec4(n, 1, 1, 0);
            groups[1] = uvec4(n + 1, 1, 1, 0);
        })",
                                       1, 4);
    const auto count = rt.createKernel("count", R"(#version 450
        layout(local_size_x = 1) in;
        layout(std430, binding = 0) buffer Counter { uint total; };
        void main() { atomicAdd(total, 1u); })",
                                       1);
    const auto args = rt.createBuffer("args", 32);
    const auto dst = rt.createBuffer("counter", 4);
    const auto src = Upload(rt, "src", std::vector<uint32_t>{6});
    const auto emit = [&](uint32_t groups) {
        rt.dispatch(write, {args}, &groups, 4, 1);
    };
    const auto use = [&](uint64_t offset) {
        rt.dispatchIndirect(count, {dst}, nullptr, 0, args, offset);
    };
    emit(3);
    use(0);
    use(16);
    rt.flush();
    emit(2);
    use(0);
    rt.fill(args, 5, 0, 4);
    use(0);
    rt.copy(src, args, 4);
    use(0);
    uint32_t total = 0;
    rt.download(dst, &total, 4);
    if (total != 3 + 4 + 2 + 5 + 6) {
        throw std::runtime_error("stale indirect dispatch arguments");
    }
}

// Drop one source and split the last source of a partial workgroup.
// Check both 64-byte rows, moment inheritance and the 27-cell probe reset.
void CheckDensityGather(ComputeRuntime& rt, const std::filesystem::path& dir) {
    constexpr uint32_t n = 67, probe_rows = n + 3;
    std::vector<uint32_t> counters(64), counts(n, 1), positions(n), freq(4 * n);
    std::vector<float> geom(16 * n);
    std::vector<uint32_t> words(16 * n);
    std::iota(words.begin(), words.end(), 1u);
    counters[0] = n;
    counters[5] = n;  // ST_PROBE_USED
    counts.front() = 0;
    counts.back() = 2;
    for (uint32_t i = 0; i < n; i++) {
        if (i) positions[i] = i - 1;
        geom[16 * i] = static_cast<float>(i);
        geom[16 * i + 8] = 1.0f;
        geom[16 * i + 15] = static_cast<float>(n - i);
        freq[4 * i + 3] = (17 + i) % n;
    }
    const auto state = Upload(rt, "state", counters);
    const auto count = Upload(rt, "counts", counts);
    const auto pos = Upload(rt, "positions", positions);
    const auto block = rt.createBuffer("block", 4);
    const auto source = Upload(rt, "centres", geom);
    const auto records = Upload(rt, "records", words);
    const auto slots = Upload(rt, "slots", freq);
    const auto geometry = rt.createBuffer("geometry", n * 64);
    const auto moments = rt.createBuffer("moments", n * 64);
    const auto stats = rt.createBuffer("stats", n * 16);
    const auto out_freq = rt.createBuffer("frequency", n * 16);
    const auto sh = rt.createBuffer("sh", n * 64);
    const auto shm = rt.createBuffer("shm", n * 64);
    const auto hits = rt.createBuffer("probe counts", probe_rows * 27 * 4);
    const auto loss = rt.createBuffer("probe loss", probe_rows * 27 * 4);
    auto gs = Source(rt, dir, "gather_geom.comp");
    gs.insert(gs.find('\n') + 1, R"(
#define LONG_AXIS_LOG_LONG 0.0
#define LONG_AXIS_LOG_OTHER 0.0
#define LONG_AXIS_OFFSET 0.5
#define LONG_AXIS_OPACITY_SCALE 1.0
#define STRUCTURE_SCALE_POWER 1.0
#define STRUCTURE_OPACITY_SCALE 1.0
#define STRUCTURE_OPACITY_CAP 0.8
#define SPLIT_K_MAX 4u
)");
    const auto copy = rt.createKernel("geometry", gs, 13, 16);
    const auto colors = rt.createKernel("sh", Source(rt, dir, "gather_sh.comp"), 11, 16);
    const auto clear = rt.createKernel("clear", Source(rt, dir, "probe_clear.comp"), 3, 4);
    const uint32_t params[4] = {1, 23, n, probe_rows};  // MODE_LONG_AXIS
    rt.fill(hits, 1);
    rt.fill(loss, FloatBits(1.0f));
    rt.dispatch(copy, {state, count, pos, block, records, source, geometry, records,
                       moments, records, stats, slots, out_freq},
                params, 16, 2);
    rt.dispatch(colors, {state, count, pos, block, records, sh, records, shm,
                         slots, hits, loss}, params, 16, 2);
    std::vector<float> points(16 * n);
    rt.download(geometry, points.data(), 64 * n);
    if (points[0] != 1.0f || points[(n - 2) * 16] != 66.5f ||
        points[(n - 1) * 16] != 65.5f) {
        throw std::runtime_error("wrong gathered position");
    }
    std::vector<uint32_t> got(16 * n);
    for (const auto buf : {sh, shm, moments}) {
        rt.download(buf, got.data(), n * 64);
        for (uint32_t j = 0; j < got.size(); j++) {
            uint32_t parent = std::min(j / 16 + 1, n - 1);
            uint32_t expected = words[parent * 16 + j % 16];
            if (buf.id != sh.id && parent == n - 1) expected = 0;
            if (got[j] != expected)
                throw std::runtime_error("wrong gathered SH or moment word");
        }
    }
    std::vector<uint32_t> a(27 * probe_rows), b(a.size());
    for (bool all : {false, true}) {
        if (all) rt.dispatch(clear, {state, hits, loss}, &probe_rows, 4, 2);
        rt.download(hits, a.data(), 4 * a.size());
        rt.download(loss, b.data(), 4 * b.size());
        for (uint32_t j = 0; j < a.size(); j++) {
            bool reset = all ? j / 27 < n + 1 : j / 27 == freq.back();
            if (a[j] != uint32_t(!reset) || b[j] != FloatBits(reset ? 0.0f : 1.0f))
                throw std::runtime_error("wrong probe reset range");
        }
    }
}

void CheckProjection(ComputeRuntime& rt, const std::filesystem::path& dir,
                     bool split = false, RtKernel clear_loss = {}, uint32_t n = 35,
                     bool compact = false, bool narrow = false, bool off_axis = false) {
    // A partial subgroup, a non-contiguous visibility mask and a clamp bit
    // in the highest position of the packed per-Gaussian word.
    constexpr uint32_t mask = 0xa5;
    Frame f;
    f.width = 16;
    f.height = 8;
    f.tiles_x = f.tiles_y = 1;
    f.views = 8;
    f.pair_cap = n * f.views;
    f.depth_bits = 28;
    f.flags = kFrameTrain | kFrameEntropy;
    if (compact) f.flags |= kFrameCompactGrads;
    std::vector<float> cameras(32 * f.views), points(n * 16);
    for (uint32_t v = 0; v < f.views; ++v) {
        f.view_ids[v] = v;
        float* row = cameras.data() + 32 * v;
        row[0] = row[5] = row[10] = row[15] = row[16] = 1.0f;
        row[11] = (mask & (1u << v)) ? 0.0f : -4.0f;
        if (off_axis) {
            row[3] = 0.25f;
            row[7] = -0.25f;
            row[15] = 8.0f / (4.0f + v);
            row[16] = 4.0f / (2.0f + 0.5f * v);
        }
        row[17] = float(v + 1) / 64.0f;
        row[18] = -float(v + 1) / 64.0f;
    }
    // Compact runs leave holes inside each visibility word. In particular,
    // n = 129 exercises the last live bit in a partial subgroup.
    const auto hidden = [compact](uint32_t i) { return compact && i % 3 == 1; };
    uint32_t visible_count = 0;
    for (uint32_t i = 0; i < n; ++i) {
        float* row = points.data() + i * 16;
        if (!hidden(i)) ++visible_count;
        // Left only, both halves, right only in a single 16x8 tile.
        if (split) row[0] = float(i % 3) - 1.0f;
        row[2] = hidden(i) ? -2.0f : 2.0f;
        row[4] = row[5] = row[6] = -2.0f;
        row[8] = 1.0f;
        for (uint32_t c = 0; c < 3; ++c) {
            row[12 + c] = (i & (1u << c)) ? -3.0f : 0.0f;
        }
    }
    std::vector<uint32_t> counters(64), flags(n);
    counters[0] = n;
    const auto state = Upload(rt, "state", counters);
    const auto cams = Upload(rt, "cams", cameras);
    const auto geom = Upload(rt, "geometry", points);
    const auto sh = rt.createBuffer("sh", n * 64);
    const auto splats = rt.createBuffer("splats", f.pair_cap * 32);
    const uint32_t words = (n + 31) / 32;
    const auto packed = rt.createBuffer("flags", (n + words * f.views) * 4);
    const auto grads = rt.createBuffer("grads", f.pair_cap * 48);
    const auto keys = rt.createBuffer("keys", f.pair_cap * 4);
    const auto ids = rt.createBuffer("ids", f.pair_cap * 4);
    const auto large = rt.createBuffer("large", 96);
    RtShaderOptions options;
    if (narrow || clear_loss) {
        options.subgroup_size = KernelSubgroup(rt.deviceCaps(), "project.comp");
    }
    auto source = Source(rt, dir, "project.comp", options.subgroup_size);
    if (off_axis) source.insert(source.find('\n') + 1, "#define OFFSET_PRINCIPAL_POINT 1\n");
    if (split) source.insert(source.find('\n') + 1, "#define SPLIT_TILE 1\n");
    if (clear_loss) {
        source.insert(source.find('\n') + 1, "#define CLEAR_IN_LOSS 1\n");
        rt.fill(grads, FloatBits(1.0f));
    }
    const auto project = rt.createKernel("project", source, 10, sizeof(f), false, options);
    rt.dispatch(project,
                {state, cams, geom, sh, splats, packed, grads, keys, ids, large}, &f,
                sizeof(f), (n + 63) / 64);
    if (clear_loss) {
        const auto check = [&](bool cleared) {
            std::vector<float> values(n * f.views * 12);
            rt.download(grads, values.data(), values.size() * 4);
            const size_t records = n * f.views;
            for (size_t i = 0; i < values.size(); ++i) {
                size_t splat = i / 12;
                if (compact) splat = i < records * 8 ? i / 8 : i - records * 8;
                const auto view = static_cast<uint32_t>(splat / n);
                const auto index = static_cast<uint32_t>(splat % n);
                const bool visible = view < f.views && !hidden(index) &&
                                     (mask & (1u << view)) != 0;
                if (values[i] != (cleared && visible ? 0.0f : 1.0f))
                    throw std::runtime_error("wrong projected gradient clear");
            }
        };
        const uint32_t pixels = f.width * f.height;
        check(n > 4 * pixels);
        const auto rgb = rt.createBuffer("rgb", pixels * f.views * 8);
        const auto target = rt.createBuffer("target", pixels * 4);
        const auto dl = rt.createBuffer("pixel_gradient", pixels * f.views * 8);
        const auto args = rt.createBuffer("args", 64 * 4);
        const auto cols = LossColumns(rt.deviceCaps(), NarrowKernels(rt.deviceCaps()));
        rt.dispatch(clear_loss, {rgb, target, dl, args, state, packed, grads}, &f,
                    sizeof(f), (f.width + cols - 1) / cols, 1, f.views);
        check(true);
    }
    rt.download(state, counters.data(), 4 * counters.size());
    rt.download(packed, flags.data(), 4 * n);
    if (counters[1] != 4 * visible_count)
        throw std::runtime_error("wrong pair count");
    if (off_axis) {
        for (uint32_t v = 0; v < f.views; ++v) {
            if (!(mask & (1u << v))) continue;
            float xy[2];
            rt.download(splats, xy, sizeof(xy), v * n * 32ull);
            const float x = 7.5f + float(v + 1) / 4 + (4.0f + v) / 8;
            const float y = 3.5f - float(v + 1) / 8 - (2.0f + v * 0.5f) / 8;
            if (std::abs(xy[0] - x) > 1e-5f || std::abs(xy[1] - y) > 1e-5f)
                throw std::runtime_error("incorrect per-view camera intrinsics");
        }
    }
    if (split) {
        std::vector<uint32_t> values(counters[1]);
        rt.download(ids, values.data(), 4 * values.size());
        constexpr uint32_t skip[] = {0x40000000u, 0u, 0x80000000u};
        for (uint32_t value : values) {
            uint32_t index = value & 0x3fffffffu;
            if (index >= n * f.views || (value & 0xc0000000u) != skip[index % n % 3]) {
                throw std::runtime_error("incorrect half-tile mask");
            }
        }
    }
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t expected = hidden(i) ? 0 : mask;
        for (uint32_t v = 0; v < f.views; ++v) {
            const bool visible = (mask & (1u << v)) != 0;
            if (visible && !hidden(i))
                expected |= (i & 7u) << (8 + 3 * v);
            if (counters[8 + v] != (visible ? visible_count : 0)) {
                throw std::runtime_error(
                        "incorrect entropy visibility count for view " +
                        std::to_string(v) + ": " + std::to_string(counters[8 + v]) +
                        " vs " + std::to_string(visible ? visible_count : 0));
            }
        }
        if (flags[i] != expected)
            throw std::runtime_error("view flags mismatch");
    }
}

// Compare three ways of writing the same ordered list of pairs. A queue
// capacity of zero makes project.comp emit even the largest footprints.
void CheckTileEmission(ComputeRuntime& rt, const std::filesystem::path& dir) {
    const auto project = rt.createKernel("project", Source(rt, dir, "project.comp"), 10,
                                         sizeof(Frame));
    // The split path walks every slice again and tags the inactive side.
    // Use it as an independent check of the saved intervals.
    auto source = Source(rt, dir, "project.comp");
    source.insert(source.find('\n') + 1, "#define SPLIT_TILE 1\n");
    const auto serial = rt.createKernel("serial", source, 10, sizeof(Frame));
    const auto emit = rt.createKernel("large", Source(rt, dir, "project_large.comp"), 3,
                                      sizeof(Frame));
    std::vector<float> cam(32), point(16);
    cam[0] = cam[5] = cam[10] = cam[15] = cam[16] = 1.0f;
    point[2] = 2.0f;
    point[4] = point[5] = point[6] = -0.35f;
    point[8] = 1.0f;
    const auto cams = Upload(rt, "cams", cam);
    const auto geom = Upload(rt, "geom", point);
    const auto sh = rt.createBuffer("sh", 64);
    const auto splat = rt.createBuffer("splat", 32);
    const auto flags = rt.createBuffer("flags", 4);
    const auto grads = rt.createBuffer("grads", 48);
    const auto queue = rt.createBuffer("queue", 96);
    const auto run = [&](uint32_t nx, uint32_t ny) {
        Frame f;
        f.tiles_x = nx;
        f.tiles_y = ny;
        f.width = 16 * nx;
        f.height = 8 * ny;
        f.views = 1;
        f.pair_cap = nx * ny;
        f.depth_bits = 10;
        f.depth_scale = f.compact_mult = 1.0f;
        const auto keys = rt.createBuffer("keys", (f.pair_cap + 1) * 4);
        const auto ids = rt.createBuffer("ids", (f.pair_cap + 1) * 4);
        std::vector<uint32_t> expected;
        for (uint32_t mode : {0u, 1u, 2u}) {
            const uint32_t slots = mode == 2 ? 1 : 0;
            std::vector<uint32_t> counters(64);
            counters[0] = 1;
            const auto state = Upload(rt, "state", counters);
            f.aux[3] = slots;
            rt.fill(keys, 0xffffffffu);
            rt.fill(ids, 0xffffffffu);
            rt.dispatch(mode == 0 ? serial : project,
                        {state, cams, geom, sh, splat, flags, grads, keys, ids, queue},
                        &f, sizeof(f), 1);
            rt.download(state, counters.data(), counters.size() * 4);
            uint32_t n = counters[1];
            if (!n || n > f.pair_cap || (n > 24 && counters[21] != 1))
                throw std::runtime_error("unexpected projection counters");
            if (slots && counters[21])
                rt.dispatch(emit, {queue, keys, ids}, &f, sizeof(f), 1);
            std::vector<uint32_t> actual(n + 1), indices(n + 1);
            rt.download(keys, actual.data(), actual.size() * 4);
            rt.download(ids, indices.data(), indices.size() * 4);
            if (mode == 0) {
                for (uint32_t i = 0; i < n; ++i) indices[i] &= 0x3fffffffu;
            }
            if (actual.back() != 0xffffffffu || indices.back() != 0xffffffffu ||
                std::count(indices.begin(), indices.end(), 0u) != n ||
                std::count(actual.begin(), actual.end(), 0xffffffffu) != 1)
                throw std::runtime_error("incorrect large footprint bounds");
            if (mode == 0)
                expected = actual;
            else if (actual != expected)
                throw std::runtime_error("tile order mismatch");
        }
    };
    // Both orientations, across the limits of the packed 4 x 15 box.
    run(2, 3);
    run(4, 7);
    run(15, 4);
    run(4, 16);
    run(5, 8);
    // Include thin footprints in both directions and multiple batches.
    run(1, 97);
    run(111, 1);
    run(16, 53);
    run(17, 51);
    run(32, 44);
    run(71, 64);
    run(67, 103);
    run(1026, 1025);
}

void CheckSort(ComputeRuntime& rt, const std::filesystem::path& dir,
               bool paired) {
    // Cross a 2048-partition scan boundary and leave a short final subgroup.
    const bool full = paired || rt.deviceCaps().max_shared_memory < kPairedScatterBytes;
    const uint32_t n = (full ? 2048 * 2048 : 4096) + 37;
    const uint32_t parts = (n + 2047) / 2048;
    std::vector<uint32_t> input(n), ids(n), sorted(n);
    std::mt19937 rng(42);
    for (uint32_t i = 0; i < n; ++i) {
        // Duplicates, padded digits and keys indistinguishable from sentinels.
        input[i] = i % 7 == 0 ? 0xffffffffu : (i % 3 ? rng() % 13 : rng());
    }
    // Every lane in the first partition advances the same digit. Then
    // exercise all 256 digits and a partial tail tied with padding.
    std::fill_n(input.begin(), 2048, 0x10101010u);
    for (uint32_t i = 2048; i < 4096; ++i) input[i] = (i & 255u) * 0x01010101u;
    input.back() = 0xffffffffu;
    std::iota(ids.begin(), ids.end(), 0u);
    std::vector<uint32_t> counters(64);
    counters[1] = n;  // ST_PAIRS
    const auto state = Upload(rt, "state", counters);
    const auto args = rt.createBuffer("indirect", 16 * 16);
    // Match the trainer's allocation. Stale zero keys after the true
    // count must never enter the histogram, even in a partial vector.
    input.resize(parts * 2048u);
    auto src = Upload(rt, "keys", input);
    auto val = Upload(rt, "values", ids);
    auto dst = rt.createBuffer("sorted", 4 * input.size());
    auto out = rt.createBuffer("indices", 4 * n);
    const auto hist = rt.createBuffer("hist", 4 * 256 * 4);
    const auto local = rt.createBuffer("local", ((parts + 3u) & ~3u) * 256 * 4);
    rt.fill(local, 0xffffffffu);
    const auto prepare =
            rt.createKernel("prepare", Source(rt, dir, "sort_prepare.comp"), 2, 12);
    const auto up = rt.createKernel("up", Source(rt, dir, "sort_upsweep.comp"), 3, 8);
    auto spine = Source(rt, dir, "sort_spine.comp");
    auto scatter = Source(rt, dir, "sort_downsweep.comp");
    if (paired) scatter.insert(scatter.find('\n') + 1, "#define PAIRED_SCATTER 1\n");
    if (rt.deviceCaps().subgroup_size == 64 && paired) {
        spine.insert(spine.find('\n') + 1, "#define SINGLE_WAVE_SCAN 1\n");
        scatter.insert(scatter.find('\n') + 1, "#define SHARED_PEERS 1\n");
    }
    const auto scan = rt.createKernel("scan", spine, 3, 8);
    const auto down = rt.createKernel("down", scatter, 7, 8);
    const uint32_t params[] = {n, 1, 1};
    rt.dispatch(prepare, {state, args}, params, sizeof(params), 1);
    constexpr uint64_t sort_offset = 16 * 2;  // IND_SORT
    for (uint32_t pass = 0; pass < 4; ++pass) {
        const uint32_t pc[] = {pass, 8 * pass};
        rt.dispatchIndirect(up, {state, src, local}, pc, 8, args, sort_offset);
        rt.dispatch(scan, {state, hist, local}, pc, 8, 256);
        rt.dispatchIndirect(down, {state, hist, local, src, val, dst, out}, pc, 8, args,
                            sort_offset);
        std::swap(src, dst);
        std::swap(val, out);
    }
    rt.download(src, sorted.data(), 4 * n);
    rt.download(val, ids.data(), 4 * n);
    for (uint32_t i = 0; i < n; ++i) {
        if (ids[i] >= n || sorted[i] != input[ids[i]] ||
            (i && (sorted[i - 1] > sorted[i] ||
                   (sorted[i - 1] == sorted[i] && ids[i - 1] >= ids[i])))) {
            throw std::runtime_error("unstable radix result at " + std::to_string(i));
        }
    }
}

// Check the final byte separately, including runs that cross subgroups and
// workgroups, the counting-sort boundary, equal depths and a padded tail.
void CheckRanges(ComputeRuntime& rt, const std::filesystem::path& dir) {
    std::vector<uint32_t> input, order;
    std::mt19937 rng(731);
    constexpr uint32_t tiles = 64;
    std::vector<uint32_t> expected(2 * tiles, 0);
    for (uint32_t tile = 0; tile < tiles; ++tile) {
        if (tile % 5 == 2)
            continue;
        expected[2 * tile] = static_cast<uint32_t>(input.size());
        uint32_t prefix = tile << 24;
        for (uint32_t run : {1u, 3u, 31u, 32u, 33u, 255u, 256u, 257u, 258u, 4097u}) {
            for (uint32_t k = 0; k < run; ++k) {
                input.push_back(prefix | (tile % 7 ? rng() & 255u : 0u));
            }
            prefix += 256;
        }
        expected[2 * tile + 1] = static_cast<uint32_t>(input.size());
    }
    const uint32_t valid = static_cast<uint32_t>(input.size());
    input.resize(valid + 39, 0xffffffffu);
    const uint32_t n = static_cast<uint32_t>(input.size());
    order.resize(n);
    std::iota(order.begin(), order.end(), 0u);
    const bool global = rt.deviceCaps().subgroup_size != 32;
    // CheckSort already checks all four stable passes on this path.
    if (global) std::stable_sort(input.begin(), input.end());
    const auto keys = Upload(rt, "keys", input);
    const auto vals = Upload(rt, "vals", order);
    std::vector<uint32_t> counters(64);
    counters[3] = n;
    const auto state = Upload(rt, "state", counters);
    const auto args = rt.createBuffer("indirect", 16 * 16);
    const auto ranges = rt.createBuffer("ranges", 8 * tiles);
    // Reuse a dirty range buffer. Empty tiles must have no contributors.
    rt.fill(ranges, 0xffffffffu);
    const auto begin = rt.createKernel("begin", Source(rt, dir, "begin.comp"), 3, 4);
    rt.dispatch(begin, {state, args, ranges}, &tiles, 4, (tiles + 255) / 256);
    const auto dst = rt.createBuffer("dst", 4 * n);
    const auto shader = rt.createKernel("ranges", Source(rt, dir, "tile_ranges.comp"),
                                        global ? 3 : 5, 8, false, kForwardOptions);
    const uint32_t pc[2] = {24, tiles};
    if (global) {
        rt.dispatch(shader, {state, keys, ranges}, pc, 8, (n + 255) / 256);
    } else {
        rt.dispatch(shader, {state, keys, ranges, vals, dst}, pc, 8, (n + 255) / 256);
    }
    std::vector<uint32_t> actual(2 * tiles), sorted(valid);
    rt.download(ranges, actual.data(), actual.size() * 4);
    if (!global) rt.download(dst, sorted.data(), sorted.size() * 4);
    order.resize(valid);
    std::stable_sort(order.begin(), order.end(),
                     [&](uint32_t a, uint32_t b) { return input[a] < input[b]; });
    if (actual != expected) {
        const auto bad = std::mismatch(actual.begin(), actual.end(), expected.begin());
        throw std::runtime_error("tile range mismatch at " +
                                 std::to_string(bad.first - actual.begin()));
    }
    if (!global && sorted != order) {
        const auto bad = std::mismatch(sorted.begin(), sorted.end(), order.begin());
        throw std::runtime_error("unstable depth ordering at " +
                                 std::to_string(bad.first - sorted.begin()) + ": " +
                                 std::to_string(*bad.first) + " vs " +
                                 std::to_string(*bad.second));
    }
}

void CheckLoss(ComputeRuntime& rt, RtKernel loss, int w, int h, bool smooth = false,
               uint32_t columns = 0) {
    if (!columns) columns = LossColumns(rt.deviceCaps());
    Frame f;
    f.width = w;
    f.height = h;
    f.views = 2;
    f.target_ids[0] = 1;
    f.target_ids[1] = 0;
    constexpr float lambda = 0.65f;
    constexpr float l2 = 6.0f;
    f.aux[0] = FloatBits(lambda);
    f.aux[1] = FloatBits(l2);
    const int n = w * h;
    std::vector<uint32_t> image(4 * n), target(2 * n);
    std::vector<std::array<float, 4>> gradients(2 * n);
    std::mt19937 rng(7);
    for (int i = 0; i < 2 * n; ++i) {
        const auto value = [&]() { return float(1 + rng() % 127) / 128.0f; };
        image[2 * i] = glm::packHalf2x16({value(), value()});
        image[2 * i + 1] = glm::packHalf2x16({value(), 0.0f});
        target[i] = rng();
        if (smooth) {
            // The small variance of a flat patch stresses cancellation in B.
            const float x = float(32 + (i / 9) % 2) / 128.0f;
            image[2 * i] = glm::packHalf2x16({x, 0.5f});
            image[2 * i + 1] = glm::packHalf2x16({0.75f, 0.0f});
            target[i] = 0x00bf8040u;
        }
    }
    const auto pixels = Upload(rt, "image", image);
    const auto gt = Upload(rt, "target", target);
    const auto grad = rt.createBuffer("dimage", 2 * n * 16);
    rt.dispatch(loss, {pixels, gt, grad}, &f, sizeof(f),
                (w + columns - 1) / columns, (h + 7) / 8, f.views);
    rt.download(grad, gradients.data(), 2 * n * 16);

    // Differentiate the 3x3 definition numerically in double precision. Only
    // SSIM windows centred on the image contribute, with zeros outside.
    constexpr double weights[] = {0.307801329123, 0.384397341753, 0.307801329123};
    for (int i = 0; i < 2 * n; ++i) {
        const int x = i % w, y = (i % n) / w;
        double magnitude = 0;
        for (int c = 0; c < 3; ++c) {
            const auto pixel = [&](int j) {
                return double(glm::unpackHalf2x16(image[2 * j + c / 2])[c % 2]);
            };
            const auto truth = [&](int j) {
                return double((target[(j + n) % (2 * n)] >> (8 * c)) & 255u) / 255.0;
            };
            const auto ssim = [&](int cx, int cy, double delta) {
                double a = 0, b = 0, aa = 0, ab = 0, bb = 0;
                for (int u = std::max(0, cx - 1); u <= std::min(w - 1, cx + 1); ++u) {
                    for (int v = std::max(0, cy - 1); v <= std::min(h - 1, cy + 1);
                         ++v) {
                        const int j = (i / n) * n + v * w + u;
                        const double wt = weights[u - cx + 1] * weights[v - cy + 1];
                        const double p = pixel(j) + (i == j ? delta : 0.0);
                        const double q = truth(j);
                        a += wt * p;
                        b += wt * q;
                        aa += wt * p * p;
                        ab += wt * p * q;
                        bb += wt * q * q;
                    }
                }
                return (2 * a * b + 1e-4) * (2 * (ab - a * b) + 9e-4) /
                       ((a * a + b * b + 1e-4) * (aa + bb - a * a - b * b + 9e-4));
            };
            constexpr double eps = 1e-6;
            double ds = 0;
            for (int u = std::max(0, x - 1); u <= std::min(w - 1, x + 1); ++u) {
                for (int v = std::max(0, y - 1); v <= std::min(h - 1, y + 1); ++v) {
                    ds += (ssim(u, v, eps) - ssim(u, v, -eps)) / (2 * eps);
                }
            }
            const double diff = pixel(i) - truth(i);
            const double expected =
                    -lambda * ds + (1 - lambda) * (diff > 0 ? 1 : -1) + 2 * l2 * diff;
            if (!(std::abs(gradients[i][c] * (3 * n) - expected) < 0.001)) {
                throw std::runtime_error("loss gradient mismatch at " +
                                         std::to_string(i));
            }
            magnitude += std::abs(gradients[i][c]);
        }
        if (!(std::abs(magnitude - gradients[i][3]) < 1e-5 / n)) {
            throw std::runtime_error("probe gradient magnitude mismatch");
        }
    }
}

// A centred Gaussian with unequal X/Y scales has a diagonal projected
// covariance and a nonzero derivative for rotation about Z. Start with
// zero Adam moments and SH coefficients so the first update is analytic.
void CheckStep(ComputeRuntime& rt, const std::filesystem::path& dir, uint32_t slots,
               uint32_t degree, bool compact = false) {
    RtShaderOptions options;
    options.subgroup_size = KernelSubgroup(rt.deviceCaps(), "step.comp");
    std::string src = Source(rt, dir, "step.comp", options.subgroup_size);
    src.insert(src.find('\n') + 1,
               "#define SH_VIEW_SLOTS " + std::to_string(slots) + "\n");
    const auto step = rt.createKernel("step", src, 11, sizeof(Frame), false, options);
    constexpr uint32_t n = 3;
    Frame f;
    f.width = f.height = 8;
    f.views = slots;
    f.sh_degree = degree;
    f.flags = kFrameTrain | kFrameEma;
    if (compact) f.flags |= kFrameCompactGrads;
    // Only the last view is visible. Point 1 is invisible and point 2
    // has zero gradients. Neither may be stepped.
    std::vector<float> camera(32), geom(16 * n), grad(12 * n * slots), hyper(16);
    camera[0] = camera[5] = camera[10] = camera[15] = camera[16] = 1.0f;
    for (uint32_t i = 0; i < n; i++) {
        geom[i * 16 + 2] = 2.0f;
        geom[i * 16 + 5] = std::log(2.0f);
        geom[i * 16 + 8] = 1.0f;
    }
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t splat = (slots - 1) * n + i;
        if (compact) {
            std::fill_n(grad.begin() + splat * 8, 8, 1.0f);
            grad[8 * n * slots + splat] = 1.0f;
        } else {
            std::fill_n(grad.begin() + splat * 12, 9, 1.0f);
        }
    }
    constexpr float rate = 0.125f, eps = 0.25f;
    std::fill_n(hyper.begin(), 6, rate);
    hyper[6] = 1.0f;   // Adam bias correction
    hyper[11] = 0.5f;  // EMA
    hyper[14] = eps;
    const uint32_t mask = 1u << (slots - 1);
    const auto state = Upload(rt, "state", std::vector<uint32_t>{n, 0});
    const auto cams = Upload(rt, "cams", camera);
    const auto params = Upload(rt, "hyper", hyper);
    const auto points = Upload(rt, "geom", geom);
    const auto gradients = Upload(rt, "grads", grad);
    const auto flags = Upload(rt, "flags", std::vector<uint32_t>{mask, 0, mask});
    const auto sh = rt.createBuffer("sh", n * 64);
    const auto mom = rt.createBuffer("mom", n * 64);
    const auto shm = rt.createBuffer("shm", n * 64);
    const auto stats = rt.createBuffer("stats", n * 16);
    const auto ema = rt.createBuffer("ema", n * 16);
    rt.dispatch(
            step,
            {state, cams, params, points, sh, mom, shm, stats, gradients, flags, ema},
            &f, sizeof(f), 1);
    std::vector<float> got(16 * n), residual(4 * n);
    rt.download(points, got.data(), got.size() * 4);
    rt.download(ema, residual.data(), residual.size() * 4);
    // The two projection Jacobian rows have length 2. The unfiltered
    // variances are 4 and 16. P = Q = R = 1.
    const float da = -1.0f / (4.1f * 4.1f);
    const float db = -1.0f / (4.1f * 16.1f);
    const float dc = -1.0f / (16.1f * 16.1f);
    const std::array<float, 16> dx = {
            0.5f, 0.5f, -4 * da - 16 * dc, 0.25f,  // centre and opacity
            8 * da, 32 * dc, 0, 0,                // log scale
            0, 0, 0, -24 * db,                    // rotation
            0.2820948f, 0.2820948f, 0.2820948f, 0};  // DC
    for (size_t i = 0; i < got.size(); i++) {
        const float g = i < dx.size() ? dx[i] : 0.0f;
        const float expected = geom[i] - rate * g / (std::abs(g) + eps);
        if (!(std::abs(got[i] - expected) < 1.0e-6f))
            throw std::runtime_error("Adam row mismatch at " + std::to_string(i));
    }
    for (uint32_t i = 0; i < 4; ++i) {
        if (!(std::abs(residual[i] + 0.5f * (got[i + 3] - geom[i + 3])) < 1e-6f))
            throw std::runtime_error("Adam EMA mismatch");
    }
    uint32_t roots = 0, sh_z = 0;
    rt.download(mom, &roots, 4, 12 * 4);
    rt.download(sh, &sh_z, 4, 4);
    // The second first-order coefficient is the nonzero Z term.
    const bool dc_updated = (roots & 255u) != 0;
    const bool z_updated = ((roots >> 16) & 255u) != 0;
    if (!dc_updated || z_updated != (degree != 0) || (sh_z != 0) != z_updated) {
        throw std::runtime_error("DC and SH update mismatch");
    }
}

// Compare two dispatches against the fused tail path. The previous and
// next camera IDs differ. A hidden point and a zero-gradient point still
// participate in the next projection. Only one tile can receive each ID.
void CheckStepProjection(ComputeRuntime& rt, const std::filesystem::path& dir) {
    const bool can_fuse = SupportsStepProjection(rt.deviceCaps());
    const auto make = [&](const char* file, uint32_t bindings,
                          const std::string& defs) {
        auto options = bindings == 11 ? RtShaderOptions{} : kChecked;
        options.subgroup_size = KernelSubgroup(rt.deviceCaps(), file);
        auto text = Source(rt, dir, file, options.subgroup_size);
        text.insert(text.find('\n') + 1, defs);
        return rt.createKernel(file, text, bindings, sizeof(Frame), false, options);
    };
    const auto step = make("step.comp", 11, "#define SH_VIEW_SLOTS 4\n");
    const auto project = make("project.comp", 10, "#define CLEAR_IN_LOSS 1\n");
    const auto begin = rt.createKernel("begin", Source(rt, dir, "begin.comp"), 3, 4);
    constexpr uint32_t n = 129, tiles = 4;
    std::vector<float> cameras(8 * 32), points(16 * n), hyper(3 * 16);
    for (uint32_t v = 0; v < 8; ++v) {
        float* c = cameras.data() + 32 * v;
        c[0] = c[5] = c[10] = c[15] = c[16] = 1.0f;
        c[12] = 0.1f * float(v);
        c[3] = -c[12];
    }
    for (uint32_t i = 0; i < n; ++i) {
        float* g = points.data() + 16 * i;
        g[2] = 2.0f;
        g[4] = g[5] = g[6] = -2.0f;
        g[8] = 1.0f;
    }
    std::fill_n(hyper.begin() + 16, 6, 0.03125f);
    hyper[16 + 6] = 1.0f;
    hyper[16 + 11] = 0.25f;
    hyper[16 + 14] = 0.25f;
    const auto cams = Upload(rt, "cameras", cameras);
    const auto rates = Upload(rt, "hyper", hyper);
    for (uint32_t views : {1u, 2u, 3u, 4u}) {
        RtKernel both;
        if (can_fuse) {
            both = make("step.comp", 15,
                        "#define SH_VIEW_SLOTS 4\n#define STEP_PROJECT 1\n"
                        "#define CLEAR_IN_LOSS 1\n#define STEP_PROJECT_VIEWS " +
                                std::to_string(views) + "u\n");
        }
        Frame f;
        f.width = 16;
        f.height = 8;
        f.tiles_x = f.tiles_y = 1;
        f.views = views;
        f.sh_degree = 3;
        f.flags = kFrameTrain | kFrameCompactGrads | kFrameCompactPixels;
        if (views == 2) f.flags |= kFrameEma;
        f.iteration = 1;
        f.depth_scale = 2.0f;
        f.depth_bits = 28;
        f.pair_cap = n * views;
        for (uint32_t v = 0; v < views; ++v) {
            f.target_ids[v] = views - 1 - v;
            f.view_ids[v] = v + 4;
        }
        std::vector<uint32_t> flags(n + views * ((n + 31) / 32));
        std::vector<float> grads(12 * n * views);
        for (uint32_t i = 0; i < n; ++i) {
            const auto v = i % views;
            if (i % 3) flags[i] = 1u << v;
            if (i % 3 != 2) {
                const auto splat = v * n + i;
                std::fill_n(grads.begin() + 8 * splat, 8, 1.0f);
                grads[8 * n * views + splat] = 1.0f;
            }
        }
        const auto run = [&](bool fused, bool overflow) {
            std::vector<uint32_t> st(64);
            st[0] = n;
            st[1] = overflow ? f.pair_cap + 1 : 0;
            const auto state = Upload(rt, "state", st);
            const auto geom = Upload(rt, "geom", points);
            const auto grad = Upload(rt, "grads", grads);
            const auto vis = Upload(rt, "flags", flags);
            const auto sh = rt.createBuffer("sh", 64 * n);
            const auto mom = rt.createBuffer("mom", 64 * n);
            const auto shm = rt.createBuffer("shm", 64 * n);
            const auto stats = rt.createBuffer("stats", 16 * n);
            const auto ema = rt.createBuffer("ema", 16 * n);
            const auto splats = rt.createBuffer("splats", 32 * n * views);
            const auto keys = rt.createBuffer("keys", 4 * n * views);
            const auto vals = rt.createBuffer("vals", 4 * n * views);
            const auto large = rt.createBuffer("large", 96);
            const auto args = rt.createBuffer("indirect", 64 * 4);
            const auto ranges = rt.createBuffer("ranges", tiles * 8);
            constexpr uint32_t groups = (n + 63) / 64;
            if (!fused) {
                Frame prev = f;
                std::copy_n(f.target_ids, views, prev.view_ids);
                rt.dispatch(step, {state, cams, rates, geom, sh, mom, shm, stats,
                                    grad, vis, ema},
                            &prev, sizeof(prev), groups);
            }
            rt.dispatch(begin, {state, args, ranges}, &views, 4, 1);
            if (fused) {
                rt.dispatch(both, {state, cams, rates, geom, sh, mom, shm, stats,
                                   grad, vis, ema, splats, keys, vals, large},
                            &f, sizeof(f), groups);
            } else {
                rt.dispatch(project, {state, cams, geom, sh, splats, vis, grad,
                                      keys, vals, large},
                            &f, sizeof(f), groups);
            }
            rt.download(state, st.data(), st.size() * 4);
            if (st[1] != n * views) throw std::runtime_error("missing fused pairs");
            std::vector<uint32_t> words(n * views), id(n * views), out(n * views);
            rt.download(keys, words.data(), words.size() * 4);
            rt.download(vals, id.data(), id.size() * 4);
            for (uint32_t k = 0; k < id.size(); ++k) out.at(id[k]) = words[k];
            for (auto buf : {geom, sh, mom, shm, stats, grad, vis, ema, splats}) {
                size_t first = out.size();
                out.resize(first + buf.bytes / 4);
                rt.download(buf, out.data() + first, buf.bytes);
            }
            return out;
        };
        const auto updated = run(false, false);
        const auto skipped = run(false, true);
        // Verify the standalone update on every device. A previous overflow
        // must leave every geometry word unchanged, while the non-overflow
        // step must update at least one of the visible points.
        bool changed = false;
        for (size_t j = 0; j < points.size(); ++j) {
            const size_t k = n * views + j;
            if (skipped[k] != FloatBits(points[j])) {
                throw std::runtime_error("step changed geometry after overflow");
            }
            changed |= updated[k] != skipped[k];
        }
        if (!changed) throw std::runtime_error("step did not update geometry");
        if (can_fuse && (updated != run(true, false) || skipped != run(true, true))) {
            throw std::runtime_error("fused step/projection mismatch");
        }
    }
}

// Only the second camera passes the hit gate. The centre probe samples
// four pixels at equal weights. Exercise the FP32 and gain-scaled layouts
// consumed by freq_stats.comp with the same underlying gradient.
void CheckProbeGradient(ComputeRuntime& rt, const std::filesystem::path& dir,
                        bool packed) {
    auto source = Source(rt, dir, "freq_stats.comp");
    std::string defs =
            "#define FREQ_OPACITY 0.4\n#define FREQ_GRAD2 0.25\n"
            "#define ETA_HIGH 0.75\n#define ETA_LOW 0.1\n"
            "#define PROBE_RADIUS 1.0\n#define FREQ_SEED 0u\n"
            "#define PROBES 1\n";
    if (packed)
        defs += "#define MATRIX_BACKWARD 1\n";
    source.insert(source.find('\n') + 1, defs);
    const auto probe = rt.createKernel("probe", source, 10, sizeof(Frame));
    constexpr uint32_t w = 64, h = 8, n = w * h;
    Frame f;
    f.width = w;
    f.height = h;
    f.views = 2;
    f.aux[0] = 1;
    std::vector<float> camera(32), geom(16), grads(24);
    camera[0] = camera[5] = camera[10] = camera[15] = camera[16] = 1.0f;
    geom[2] = 2.0f;
    geom[4] = geom[5] = geom[6] = -3.0f;
    geom[8] = 1.0f;
    grads[0] = grads[12] = grads[23] = 1.0f;
    std::vector<uint32_t> pixels(2 * n * (packed ? 2 : 4));
    for (uint32_t i = 0; i < 2 * n; i++) {
        const float magnitude = i < n ? 0.5f : float((i % w) + (i % n) / w) / 1024.0f;
        if (packed) {
            // At 512 pixels the gain is two.
            pixels[2 * i + 1] =
                    glm::packHalf2x16({-0.5f * magnitude, 2.0f * magnitude});
        } else {
            pixels[4 * i + 3] = FloatBits(magnitude);
        }
    }
    const auto state = Upload(rt, "state", std::vector<uint32_t>{1, 0});
    const auto flags = Upload(rt, "flags", std::vector<uint32_t>{3});
    const auto freq = rt.createBuffer("freq", 16);
    const auto counts = rt.createBuffer("counts", 27 * 4);
    const auto losses = rt.createBuffer("losses", 27 * 4);
    const auto map = rt.createBuffer("map", n * 4);
    const auto cams = Upload(rt, "cams", camera);
    const auto points = Upload(rt, "geom", geom);
    const auto projected = Upload(rt, "gradient", grads);
    const auto image = Upload(rt, "dimage", pixels);
    // A constant frequency map produces a high hit in the interior.
    // At (63.5, 7.5) three taps fall outside, leaving only 1/4 weight
    // for both the frequency test and the gradient.
    rt.fill(map, FloatBits(1.0f));
    for (bool edge : {false, true}) {
        if (edge) {
            geom[0] = geom[1] = 2.0f;
            rt.upload(points, geom.data(), geom.size() * sizeof(float));
            rt.fill(counts);
            rt.fill(losses);
        }
        rt.dispatch(probe, {state, cams, points, projected, flags, freq, counts,
                            losses, map, image},
                    &f, sizeof(f), 1);
        uint32_t count = 0;
        float value = 0.0f;
        rt.download(counts, &count, 4, 13 * 4);
        rt.download(losses, &value, 4, 13 * 4);
        const float sample = edge ? 0.25f * 70.0f : 35.0f;
        const float expected = (sample / 1024.0f) * (float(n) / 3.0f);
        if (count != (edge ? 1u : 65537u) || !(std::abs(value - expected) < 1e-5f)) {
            throw std::runtime_error("incorrect frequency probe sample");
        }
    }
}

// A partial tile with a checkpoint and a short final chunk. The second
// case reaches the transmittance cutoff inside a chunk, before its end.
void CheckRaster(ComputeRuntime& rt, RtKernel forward, RtKernel backward, bool opaque,
                 uint32_t flags) {
    constexpr uint32_t width = 13, height = 7, pixels = width * height;
    constexpr uint32_t count = 137;
    Frame f;
    f.width = width;
    f.height = height;
    f.tiles_x = f.tiles_y = f.views = 1;
    f.flags = kFrameTrain | flags;
    f.aux[2] = FloatBits(0.9f);

    // Exactly representable colours, a tilted ellipse and an
    // off-centre mean. The last few splats are outside the tile.
    const float log_alpha = opaque ? -0.125f : -7.21f;
    const glm::vec3 color(0.75f, 0.5f, 0.25f);
    const glm::vec3 dl(0.5f, -0.125f, 0.25f);
    std::vector<uint32_t> data, ids(count);
    std::iota(ids.begin(), ids.end(), 0u);
    for (uint32_t j = 0; j < count; ++j) {
        data.insert(data.end(),
                    {FloatBits(j < 133 ? 6.25f : -40.0f), FloatBits(3.125f),
                     FloatBits(0.125f), FloatBits(-0.03125f), FloatBits(0.1875f),
                     FloatBits(log_alpha), glm::packHalf2x16({color.x, color.y}),
                     glm::packHalf2x16({color.z, 0.0f})});
    }
    const auto ranges = Upload(rt, "range", std::vector<uint32_t>{0, count});
    const auto order = Upload(rt, "ids", ids);
    const auto splats = Upload(rt, "splats", data);
    const auto dimage =
            Upload(rt, "dl", std::vector<glm::vec4>(pixels, glm::vec4(dl, 0)));
    const auto image = rt.createBuffer("rgb", pixels * 8);
    const auto state = rt.createBuffer("state", pixels * 8);
    const auto saved = rt.createBuffer("saved", 2 * 128 * 8);
    const auto buckets = rt.createBuffer("directory", 2 * 4);
    const auto grads = rt.createBuffer("grads", count * 12 * 4);
    rt.dispatch(forward, {ranges, order, splats, image, state, saved, buckets}, &f,
                sizeof(f), 1);
    rt.dispatch(backward,
                {ranges, order, splats, state, dimage, grads, image, saved, buckets},
                &f, sizeof(f), 2);
    std::vector<uint32_t> rgb(pixels * 2), ends(pixels * 2);
    std::vector<float> result(count * 12);
    rt.download(image, rgb.data(), pixels * 8);
    rt.download(state, ends.data(), pixels * 8);
    rt.download(grads, result.data(), count * 12 * 4);
    std::vector<double> expected(count * 12);
    for (uint32_t i = 0; i < pixels; ++i) {
        const double x = double(i % width) - 6.25;
        const double y = double(i / width) - 3.125;
        const double u = 0.125 * x - 0.03125 * y;
        const double v = 0.1875 * y - 0.03125 * x;
        const double power = log_alpha - x * u - y * v;
        const double alpha = power >= -8 ? std::exp2(power) : 0.0;
        double trans = 1.0;
        uint32_t last = 0;
        while (alpha && last < 133 && trans > 1.0 / 8192) {
            trans *= 1 - alpha;
            ++last;
        }
        const auto rg = glm::unpackHalf2x16(rgb[2 * i]);
        const auto bt = glm::unpackHalf2x16(rgb[2 * i + 1]);
        const glm::dvec3 diff =
                glm::dvec3(rg.x, rg.y, bt.x) - glm::dvec3(color) * (1 - trans);
        if (last != ends[2 * i + 1] || !(glm::length(diff) < 0.0006) ||
            !(std::abs(bt.y - trans) < 0.0003)) {
            std::ostringstream detail;
            detail << "forward blend mismatch at " << i << ", last " << ends[2 * i + 1]
                   << " vs " << last << ", RGB error " << glm::length(diff)
                   << ", T " << bt.y << " vs " << trans;
            throw std::runtime_error(detail.str());
        }
        // With all splats the same colour the opacity derivative has a
        // closed form and is independent of the contributor's depth.
        double t = 1;
        for (uint32_t j = 0; j < last; ++j) {
            const double a = alpha * trans / (1 - alpha) * glm::dot(color, dl);
            const double gx = a * u * std::log(2.0) * width;
            const double gy = a * v * std::log(2.0) * height;
            const double g[] = {gx,
                                gy,
                                -0.5 * a * x * x,
                                -a * x * y,
                                -0.5 * a * y * y,
                                alpha * t * dl.x,
                                alpha * t * dl.y,
                                alpha * t * dl.z,
                                a / std::exp2(log_alpha),
                                std::abs(gx),
                                std::abs(gy),
                                t > 0.9 ? 1.0 : 0.0};
            for (uint32_t k = 0; k < 12; ++k) expected[12 * j + k] += g[k];
            t *= 1 - alpha;
        }
    }
    for (size_t k = 0; k < result.size(); ++k) {
        if (k % 12 >= 9 && !(flags & kFrameStats))
            expected[k] = 0.0;
        if (k % 12 == 11 && !(flags & kFrameFreq))
            expected[k] = 0.0;
        // Checkpoints and final RGB are rounded independently to FP16.
        if (k % 12 == 11 ? (result[k] != 0) != (expected[k] != 0)
                         : !(std::abs(result[k] - expected[k]) <
                             0.0004 + 0.002 * std::abs(expected[k]))) {
            throw std::runtime_error(
                    "raster gradient mismatch at " + std::to_string(k) + ": " +
                    std::to_string(result[k]) + " vs " + std::to_string(expected[k]));
        }
    }
}

// All eight tail queues, exact multiples and empty tiles in two views.
// Follow with an empty draw without clearing the directory to catch stale slots.
void CheckMatrixQueues(ComputeRuntime& rt, RtKernel prepare, RtKernel forward,
                       RtKernel loss) {
    constexpr uint32_t views = 2, tiles_x = 6, tiles = tiles_x * views;
    constexpr uint32_t lengths[tiles] = {0, 1, 8, 16, 31, 32, 44, 51, 63, 64, 128, 191};
    constexpr uint32_t width = 16 * tiles_x, pixels = width * 8 * views;
    Frame f;
    f.width = width;
    f.height = 8;
    f.tiles_x = tiles_x;
    f.tiles_y = 1;
    f.views = views;
    f.flags = kFrameTrain;
    std::vector<uint32_t> bounds(2 * tiles), data, ids;
    uint32_t full = 0;
    std::array<uint32_t, 8> tails{};
    for (uint32_t i = 0; i < tiles; ++i) {
        bounds[2 * i] = static_cast<uint32_t>(ids.size());
        full += lengths[i] / 64;
        if (uint32_t n = lengths[i] % 64)
            ++tails[(63 - n) / 8];
        for (uint32_t j = 0; j < lengths[i]; ++j) {
            ids.push_back(static_cast<uint32_t>(ids.size()));
            data.insert(
                    data.end(),
                    {FloatBits(float(i % tiles_x * 16 + 8)), FloatBits(4.0f),
                     FloatBits(0.001f), 0u, FloatBits(0.001f), FloatBits(-6.0f),
                     glm::packHalf2x16({0.2f, 0.3f}), glm::packHalf2x16({0.1f, 0.0f})});
        }
        bounds[2 * i + 1] = static_cast<uint32_t>(ids.size());
    }
    const auto state = rt.createBuffer("state", 64 * 4);
    const auto args = rt.createBuffer("args", 16 * 16);
    const auto ranges = Upload(rt, "ranges", bounds);
    const auto vals = Upload(rt, "vals", ids);
    const auto splats = Upload(rt, "splats", data);
    const auto target = rt.createBuffer("gt", pixels * 4);
    const auto rgb = rt.createBuffer("rgb", pixels * 8);
    const auto pix = rt.createBuffer("pix", pixels * 8);
    const auto dl = rt.createBuffer("gradient", pixels * 8);
    const auto bucket = rt.createBuffer("bucket", ids.size() / 64 * 128 * 8);
    const auto table = rt.createBuffer("directory", (ids.size() / 64 + 8 * tiles) * 16);
    const uint32_t params[] = {static_cast<uint32_t>(ids.size()), tiles, 1};
    for (int draw = 0; draw < 2; ++draw) {
        if (draw == 1) {
            rt.fill(ranges);
            full = 0;
            tails.fill(0);
        }
        rt.dispatch(prepare, {state, args}, params, 12, 1);
        rt.dispatch(forward, {ranges, vals, splats, rgb, pix, bucket, table, args}, &f,
                    sizeof(f), tiles_x, 1, views);
        const auto cols = LossColumns(rt.deviceCaps(), NarrowKernels(rt.deviceCaps()));
        rt.dispatch(loss, {rgb, target, dl, args}, &f, sizeof(f),
                    (width + cols - 1) / cols, 1, views);
        std::array<uint32_t, 64> indices{};
        rt.download(args, indices.data(), sizeof(indices));
        uint32_t end = full;
        for (uint32_t q = 0; q < tails.size(); ++q) {
            end += tails[q];
            if (indices[40 + q] != tails[q] || indices[48 + q] != end) {
                throw std::runtime_error("bad matrix tail queue " + std::to_string(q));
            }
        }
        if (indices[0] != full || indices[32] != (end + 1) / 2 || indices[35] != end) {
            throw std::runtime_error("bad matrix bucket dispatch");
        }
    }
}

// Exercise both packed scans across subgroup and 512-item boundaries,
// a tile with no contributors, a one-sided tile and nonzero input offsets.
void CheckSplitLists(ComputeRuntime& rt, RtKernel split) {
    constexpr uint32_t n = 1629;
    const std::vector<uint32_t> ranges{0, 0, 0, 17, 17, 1042, 1042, 1554, 1554, n};
    std::vector<uint32_t> ids(n);
    for (uint32_t i = 0; i < n; i++) {
        uint32_t mask = i < 17 ? 1 : i >= 1554 ? 2 : i % 3;
        ids[i] = (mask << 30) | (i * 71 % n);
    }
    const auto r = Upload(rt, "ranges", ranges);
    const auto v = Upload(rt, "ids", ids);
    const auto spans = rt.createBuffer("split ranges", ranges.size() * 8);
    const auto left = rt.createBuffer("left", n * 4);
    const auto right = rt.createBuffer("right", n * 4);
    rt.dispatch(split, {r, v, spans, left, right}, nullptr, 0, 5);
    std::vector<uint32_t> ends(2 * ranges.size()), order(n);
    rt.download(spans, ends.data(), 4 * ends.size());
    for (uint32_t side = 0; side < 2; side++) {
        rt.download(side ? right : left, order.data(), 4 * n);
        for (size_t i = 0; i < ranges.size(); i += 2) {
            uint32_t at = ranges[i];
            for (uint32_t j = at; j < ranges[i + 1]; j++) {
                if ((ids[j] & (0x80000000u >> side)) == 0 &&
                    order[at++] != (ids[j] & 0x3fffffffu)) {
                    throw std::runtime_error("unstable half-tile list");
                }
            }
            size_t index = 2 * (i + side);
            if (ends[index] != ranges[i] || ends[index + 1] != at) {
                throw std::runtime_error("incorrect half-tile range");
            }
        }
    }
}

// The first pixel reaches the cutoff partway through an unrolled group.
// Its neighbour and the odd last pixel still consume all 16 contributors.
void CheckTrainingCutoff(ComputeRuntime& rt, RtKernel forward, bool fast) {
    Frame f;
    f.width = 3;
    f.height = f.views = f.tiles_x = f.tiles_y = 1;
    const auto ranges = Upload(rt, "ranges", std::vector<uint32_t>{0, 16});
    const auto ids = rt.createBuffer("ids", 16 * 4);
    const auto splat =
            Upload(rt, "splat",
                   std::vector<uint32_t>{0u, 0u, FloatBits(1.0f), 0u, FloatBits(1.0f),
                                         FloatBits(-1.0f), 0u, 0u});
    const auto rgb = rt.createBuffer("rgb", f.width * 8);
    const auto pixel = rt.createBuffer("pixel", f.width * 8);
    const auto bucket = rt.createBuffer("bucket", 128 * 8);
    const auto table = rt.createBuffer("table", 8 * 16);
    const auto args = rt.createBuffer("args", 16 * 16);
    for (uint32_t flags : {kFrameTrain, 0u}) {
        f.flags = flags;
        rt.dispatch(forward, {ranges, ids, splat, rgb, pixel, bucket, table, args}, &f,
                    sizeof(f), 1);
        uint32_t result[6];
        rt.download(pixel, result, sizeof(result));
        uint32_t count = flags && fast ? 9u : 13u;
        if (result[1] != count || result[0] != FloatBits(1.0f / float(1u << count))) {
            throw std::runtime_error("unexpected training or evaluation cutoff");
        }
        if (result[3] != 16u || result[5] != 16u) {
            throw std::runtime_error("early cutoff leaked into another pixel");
        }
    }
}

// Compare the scalar reduction and the paired path on the same splats.
// Include a shared splat and an odd number of buckets. The scalar path keeps
// float pixel gradients, the paired path packs them as halves times `gain`.
void CheckMatrixGradients(ComputeRuntime& rt, RtKernel prepare, RtKernel fwd,
                          RtKernel loss, RtKernel bwd, RtKernel forward,
                          RtKernel loss_ref, RtKernel backward, uint32_t w, uint32_t h,
                          float gain, RtKernel split = {}) {
    // The splats, ranges and dispatch counts below assume a 4x1 tile grid.
    if ((w + 15) / 16 != 4 || h == 0 || h > 8) {
        throw std::logic_error("CheckMatrixGradients expects a 4x1 tile grid");
    }
    const uint32_t pixels = w * h;
    const auto cols = LossColumns(rt.deviceCaps(), NarrowKernels(rt.deviceCaps()));
    const uint32_t strips = (w + cols - 1) / cols;
    const uint32_t ref_cols = LossColumns(rt.deviceCaps());
    const uint32_t ref_strips = (w + ref_cols - 1) / ref_cols;
    constexpr uint32_t n = 64 + 127 + 133 + 17;
    Frame f;
    f.pair_cap = 384;  // six full-size checkpoint slots
    f.width = w;
    f.height = h;
    f.tiles_x = 4;
    f.tiles_y = f.views = 1;
    f.aux[0] = FloatBits(0.65f);
    f.aux[1] = FloatBits(6.0f);
    f.aux[2] = FloatBits(0.9f);

    std::vector<uint32_t> ids(n), data, target(pixels);
    std::mt19937 rng(41);
    for (auto& t : target) t = rng();
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t x = i < 64 ? 0 : i < 191 ? 16 : i < 324 ? 32 : 48;
        ids[i] = i;
        data.insert(data.end(),
                    {FloatBits(float(x + rng() % 12) + 0.25f),
                     FloatBits(float(rng() % 6) + 0.375f), FloatBits(0.0625f),
                     FloatBits(-0.015625f), FloatBits(0.09375f), FloatBits(-4.75f),
                     glm::packHalf2x16({0.1f * (i % 8), 0.2f}),
                     glm::packHalf2x16({0.3f, 0.0f})});
    }
    ids[64] = ids[63];
    data[63 * 8] = FloatBits(15.5f);
    const auto ranges = Upload(rt, "ranges",
                               std::vector<uint32_t>{0, 64, 64, 191, 191, 324, 324, n});
    const auto vals = Upload(rt, "ids", ids);
    const auto splats = Upload(rt, "splats", data);
    const auto gt = Upload(rt, "gt", target);
    const auto state = rt.createBuffer("state", 64 * 4);
    const auto args = rt.createBuffer("args", 16 * 16);
    const auto rgb = rt.createBuffer("rgb", pixels * 8);
    const auto pix = rt.createBuffer("pix", pixels * 8);
    const auto dl = rt.createBuffer("gradient", pixels * 8);
    const auto dl_ref = rt.createBuffer("gradient_ref", pixels * 16);
    const auto bucket = rt.createBuffer("bucket", 6 * 128 * 8);
    const auto table = rt.createBuffer("directory", 2 * (6 + 8 * 4) * 16);
    RtBuffer split_ranges, left, right;
    if (split) {
        split_ranges = rt.createBuffer("split_ranges", 8 * 8);
        left = rt.createBuffer("left", n * 4);
        right = rt.createBuffer("right", n * 4);
        // The shared splat is at x=15.5. At eight columns away even the
        // largest alpha is below the cutoff for this conic.
        ids[63] |= 0x80000000u;
        ids[64] |= 0x40000000u;
        const auto masked = Upload(rt, "masked ids", ids);
        rt.dispatch(split, {ranges, masked, split_ranges, left, right}, nullptr, 0, 4);
    }
    // Leave unused capacity before the opacity plane to test its offset.
    constexpr uint32_t capacity = n + 7;
    const auto grad = rt.createBuffer("grads", capacity * 12 * 4);
    const uint32_t params[3] = {n, 4, 1};
    for (uint32_t flags : {0u, kFrameStats, kFrameStats | kFrameFreq,
                           kFrameCompactGrads, kFrameStats | kFrameCompactPixels,
                           kFrameCompactGrads | kFrameCompactPixels}) {
        const bool compact = (flags & kFrameCompactPixels) != 0;
        if (split && compact) continue;
        f.flags = flags | kFrameTrain;
        rt.dispatch(prepare, {state, args}, params, 12, 1);
        rt.fill(grad);
        if (split) {
            rt.dispatch(fwd, {split_ranges, left, splats, rgb, pix, bucket, table, args, right},
                        &f, sizeof(f), 8);
        } else {
            rt.dispatch(fwd, {ranges, vals, splats, rgb, pix, bucket, table, args}, &f,
                        sizeof(f), 4);
        }
        rt.dispatch(loss, {rgb, gt, dl, args}, &f, sizeof(f), strips);
        if (split) {
            rt.dispatchIndirect(bwd,
                                {left, splats, pix, dl, grad, rgb, bucket, table, args,
                                 right},
                                &f, sizeof(f), args, 8 * 16);
        } else {
            rt.dispatchIndirect(bwd,
                                {vals, splats, pix, dl, grad, rgb, bucket, table, args},
                                &f, sizeof(f), args, 8 * 16);
        }
        // The backward dispatch stays right behind the loss kernel that
        // publishes its bucket count, as in the trainer. The scalar loss then
        // sees the same render, so the packed image is the float one times
        // the gain after one rounding to FP16: at most 2^-10 relative if the
        // driver truncates, or the subnormal spacing of 2^-24. A driver may
        // also flush subnormal halves to zero.
        rt.dispatch(loss_ref, {rgb, gt, dl_ref}, &f, sizeof(f), ref_strips);
        std::vector<uint32_t> packed(2 * pixels);
        std::vector<glm::vec4> exact(pixels);
        rt.download(dl, packed.data(), packed.size() * 4);
        rt.download(dl_ref, exact.data(), exact.size() * 16);
        double image_norm = 0;
        for (uint32_t i = 0; i < pixels; i++) {
            const glm::vec4 halves(glm::unpackHalf2x16(packed[2 * i]),
                                   glm::unpackHalf2x16(packed[2 * i + 1]));
            for (int c = 0; c < (compact ? 3 : 4); c++) {
                const float want = gain * exact[i][c];
                image_norm += std::abs(want);
                const bool rounded =
                        std::abs(halves[c] - want) <= 1.5e-3f * std::abs(want) + 1e-7f;
                const bool flushed = halves[c] == 0.0f && std::abs(want) < 6.2e-5f;
                if (!rounded && !flushed) {
                    std::ostringstream message;
                    message << "packed pixel gradient mismatch, width " << w
                            << ", flags " << flags << ", pixel " << i << ", channel "
                            << c << ": " << halves[c] << " against " << want;
                    throw std::runtime_error(message.str());
                }
            }
        }
        if (!(image_norm > 0.0)) {
            throw std::runtime_error("empty pixel gradient image");
        }
        std::vector<float> got(12 * n), ref(12 * n);
        if (flags & kFrameCompactGrads) {
            std::vector<float> dense(12 * capacity);
            rt.download(grad, dense.data(), dense.size() * 4);
            for (uint32_t i = 0; i < n; ++i) {
                std::copy_n(dense.begin() + i * 8, 8, got.begin() + i * 12);
                got[i * 12 + 8] = dense[8 * capacity + i];
            }
        } else {
            rt.download(grad, got.data(), got.size() * 4);
        }
        uint32_t dispatch[4];
        rt.download(args, dispatch, sizeof(dispatch), 8 * 16);
        if (dispatch[0] != (dispatch[3] + 1u) / 2u ||
            (split ? dispatch[3] != 14u : dispatch[3] != 7u)) {
            throw std::runtime_error("incorrect paired bucket count, width " +
                                     std::to_string(w));
        }
        std::vector<uint32_t> image(pixels * 2), reference(pixels * 2);
        rt.download(rgb, image.data(), image.size() * 4);
        std::vector<uint32_t> packed_state;
        if (compact) {
            packed_state.resize(2 * pixels);
            rt.download(pix, packed_state.data(), packed_state.size() * 4);
        }
        f.flags &= ~(kFrameCompactPixels | kFrameCompactGrads);
        rt.fill(table);
        rt.fill(grad);
        rt.dispatch(forward, {ranges, vals, splats, rgb, pix, bucket, table}, &f,
                    sizeof(f), 4);
        rt.dispatch(loss_ref, {rgb, gt, dl_ref}, &f, sizeof(f), ref_strips);
        rt.dispatch(backward,
                    {ranges, vals, splats, pix, dl_ref, grad, rgb, bucket, table}, &f,
                    sizeof(f), 7);
        rt.download(grad, ref.data(), ref.size() * 4);
        rt.download(rgb, reference.data(), reference.size() * 4);
        if (compact) {
            std::vector<uint32_t> pixel_state(2 * pixels);
            rt.download(pix, pixel_state.data(), pixel_state.size() * 4);
            for (uint32_t i = 1; i < 2 * pixels; i += 2) {
                if ((packed[i] >> 16u) != pixel_state[i] ||
                    (image[i] >> 16u) != pixel_state[i])
                    throw std::runtime_error("lost contributor in loss strip");
                // A checkpoint reads the final colour and the last bucket
                // reads T scaled by 128. Allow truncation or flushed halves.
                const float want = 128.0f * glm::uintBitsToFloat(pixel_state[i - 1]);
                const float stored = glm::unpackHalf2x16(packed_state[i]).y;
                if (packed_state[i - 1] != reference[i - 1] ||
                    ((packed_state[i] ^ reference[i]) & 65535u) != 0u ||
                    !(std::abs(stored - want) <= std::max(6.2e-5f, 1.5e-3f * want)))
                    throw std::runtime_error("incorrect packed final pixel");
                image[i] &= 65535u;
                reference[i] &= 65535u;
            }
        }
        if (image != reference) {
            throw std::runtime_error("matrix and scalar renders differ");
        }
        for (uint32_t c = 0; c < 12; c++) {
            double err = 0, norm = 0;
            for (uint32_t j = c; j < got.size(); j += 12) {
                if (c == 11) {
                    if ((got[j] > 0.0f) != (ref[j] > 0.0f)) {
                        throw std::runtime_error("transmittance hit mismatch, width " +
                                                 std::to_string(w));
                    }
                    continue;
                }
                const double d = double(got[j]) - ref[j];
                err += d * d;
                norm += double(ref[j]) * ref[j];
            }
            // Relative L2 error of each gradient compared with the scalar
            // path. Inactive components must stay zero.
            constexpr double tolerance = 0.005;
            if (!(err <= tolerance * tolerance * norm + 1e-16)) {
                throw std::runtime_error(
                        "matrix gradient mismatch, width " + std::to_string(w) +
                        ", flags " + std::to_string(flags) + ", component " +
                        std::to_string(c) + ", relative error " +
                        std::to_string(std::sqrt(err / (norm + 1e-20))));
            }
        }
    }
}

// Exercise the camera cache across workgroups and nonconsecutive view IDs.
// Powers of two occupy distinct bins. Every point contributes to every
// pixel in its tile, so the expected last index is just the list length.
void CheckTileOrder(ComputeRuntime& rt, RtKernel histogram, RtKernel scatter,
                    RtKernel forward) {
    constexpr uint32_t nx = 19, ny = 17, tiles = nx * ny, views = 3;
    Frame f;
    f.width = 16 * nx;
    f.height = 8 * ny;
    f.tiles_x = nx;
    f.tiles_y = ny;
    f.views = views;
    f.view_ids[0] = 4;
    f.view_ids[1] = 1;
    f.view_ids[2] = 2;
    f.flags = kFrameTrain;
    std::vector<uint32_t> bounds, ids, data, lengths;
    for (uint32_t i = 0; i < views * tiles; ++i) {
        uint32_t e = (7 * i) % 9;
        uint32_t n = e == 0 ? 0u : (1u << (e - 1u));
        lengths.push_back(n);
        bounds.push_back(static_cast<uint32_t>(ids.size()));
        ids.insert(ids.end(), n, i);
        bounds.push_back(static_cast<uint32_t>(ids.size()));
        data.insert(data.end(), {FloatBits(float(16 * (i % nx) + 8)),
                                 FloatBits(float(8 * (i / nx % ny) + 4)),
                                 FloatBits(0.001f), 0u, FloatBits(0.001f),
                                 FloatBits(-6.0f), 0u, 0u});
    }
    const auto ranges = Upload(rt, "ranges", bounds);
    const auto hist = rt.createBuffer("hist", views * 128 * 4);
    const auto order = rt.createBuffer("order", 5 * tiles * 4);
    rt.fill(order, 0xffffffffu);
    std::vector<uint32_t> slots(tiles * 5);
    for (uint32_t mask : {5u, 2u}) {
        f.aux[0] = mask;
        rt.fill(hist);
        rt.dispatch(histogram, {ranges, hist}, &f, sizeof(f), 2, views);
        rt.dispatch(scatter, {ranges, hist, order}, &f, sizeof(f), 2, views);
        rt.download(order, slots.data(), slots.size() * 4);
        for (uint32_t v = 0; v < views; ++v) {
            std::vector<bool> seen(tiles);
            uint32_t last = 129;
            for (uint32_t j = 0; j < tiles; ++j) {
                uint32_t xy = slots[f.view_ids[v] * tiles + j];
                if (mask == 5 && v == 1) {
                    if (xy != 0xffffffffu)
                        throw std::runtime_error("updated an unrequested camera");
                    continue;
                }
                uint32_t x = xy & 16383u, y = xy >> 14u;
                uint32_t i = y * nx + x;
                if (x >= nx || y >= ny || seen[i] || lengths[v * tiles + i] > last)
                    throw std::runtime_error("invalid tile permutation");
                seen[i] = true;
                last = lengths[v * tiles + i];
            }
        }
    }

    const auto vals = Upload(rt, "ids", ids);
    const auto splats = Upload(rt, "splats", data);
    const auto rgb = rt.createBuffer("rgb", views * tiles * 128 * 8);
    const auto pix = rt.createBuffer("pixels", rgb.bytes);
    const auto saved = rt.createBuffer("saved", (ids.size() / 64 + 1) * 128 * 8);
    const auto args = rt.createBuffer("args", 64 * 4);
    std::vector<std::array<uint32_t, 4>> entries(ids.size() / 64 + 8 * tiles * views);
    const auto dir = rt.createBuffer("dir", entries.size() * 16);
    rt.dispatch(forward, {ranges, vals, splats, rgb, pix, saved, dir, args, order},
                &f, sizeof(f), nx, ny, views);
    rt.download(dir, entries.data(), entries.size() * 16);
    std::vector<uint32_t> actual(lengths.size());
    for (const auto& entry : entries) {
        uint32_t count = entry[3] & 255u;
        if (!count) continue;
        uint32_t x = entry[2] & 16383u, y = (entry[2] >> 14u) & 16383u;
        uint32_t v = entry[2] >> 28u;
        uint32_t tile = v * tiles + y * nx + x;
        if (v >= views || x >= nx || y >= ny ||
            entry[0] != bounds[2 * tile] + entry[1])
            throw std::runtime_error("wrong bucket origin after tile reorder");
        actual[tile] += count;
    }
    if (actual != lengths) throw std::runtime_error("lost ordered tile work");
}

// Two adjacent tiles straddle the limit for a 16-bit contributor tag.
// Only the final splat in each list is visible. The tag 0xffff must be
// copied as raw bits through loss even though it encodes an FP16 NaN.
void CheckLongTile(ComputeRuntime& rt, RtKernel forward, RtKernel loss,
                   RtKernel backward) {
    constexpr uint32_t boundary = 65535, pairs = 2 * boundary + 1;
    Frame f;
    f.width = 32;
    f.height = 1;
    f.tiles_x = 2;
    f.tiles_y = f.views = 1;
    f.flags = kFrameTrain | kFrameCompactPixels | kFrameCompactGrads;
    f.aux[0] = FloatBits(0.65f);
    const auto ranges = Upload(rt, "ranges",
                               std::vector<uint32_t>{0, boundary, boundary, pairs});
    std::vector<uint32_t> ids(pairs);
    ids[boundary - 1] = 1;
    ids.back() = 2;
    const auto vals = Upload(rt, "ids", ids);
    std::vector<uint32_t> data;
    for (float x : {-1000.0f, 8.0f, 24.0f}) {
        data.insert(data.end(), {FloatBits(x), 0u, FloatBits(0.01f), 0u,
                                 FloatBits(0.01f), FloatBits(-1.0f),
                                 glm::packHalf2x16({0.25f, 0.5f}), 0u});
    }
    const auto splats = Upload(rt, "splats", data);
    const auto rgb = rt.createBuffer("rgb", f.width * 8);
    const auto pix = rt.createBuffer("pix", f.width * 8);
    const auto target = rt.createBuffer("target", f.width * 4);
    const auto dl = rt.createBuffer("dl", f.width * 8);
    const auto grad = rt.createBuffer("grad", 3 * 12 * 4);
    rt.fill(grad);
    rt.fill(target);
    const auto saved = rt.createBuffer("saved", (pairs / 64 + 1) * 128 * 8);
    const auto dir = rt.createBuffer("dir", (pairs / 64 + 16) * 16);
    std::vector<uint32_t> init(64);
    init[33] = init[34] = 1;
    const auto args = Upload(rt, "indirect", init);
    rt.dispatch(forward, {ranges, vals, splats, rgb, pix, saved, dir, args}, &f,
                sizeof(f), 2);
    const auto cols = LossColumns(rt.deviceCaps(), NarrowKernels(rt.deviceCaps()));
    rt.dispatch(loss, {rgb, target, dl, args}, &f, sizeof(f), (f.width + cols - 1) / cols);
    rt.dispatchIndirect(backward,
                        {vals, splats, pix, dl, grad, rgb, saved, dir, args},
                        &f, sizeof(f), args, 8 * 16);
    std::vector<uint32_t> pixels(f.width * 2), tags(f.width * 2);
    rt.download(pix, pixels.data(), f.width * 8);
    rt.download(dl, tags.data(), f.width * 8);
    for (uint32_t i = 0; i < 16; ++i) {
        if ((tags[2 * i + 1] >> 16u) != boundary ||
            pixels[2 * (16 + i) + 1] != boundary + 1)
            throw std::runtime_error("wrong long-list pixel encoding");
    }
    // Both the short and the long layout must reach the last splat.
    std::array<float, 36> g{};
    rt.download(grad, g.data(), sizeof(g));
    for (uint32_t i : {1u, 2u}) {
        if (!(g[8 * i + 5] > 0.0f && g[24 + i] > 0.0f))
            throw std::runtime_error("lost large-index gradient");
    }
}

// Compare the packed gradients and contributor indices against the old
// eight-row window. At 56x18, four projections per pixel use all 32
// visibility words in a subgroup. The last word is deliberately partial.
void CheckLossStrips(ComputeRuntime& rt, RtKernel original, RtKernel current,
                     uint32_t width, uint32_t height) {
    Frame f;
    f.width = width;
    f.height = height;
    f.views = 2;
    f.target_ids[0] = 1;
    f.flags = kFrameTrain | kFrameCompactPixels | kFrameCompactGrads;
    f.aux[0] = FloatBits(0.65f);
    const uint32_t pixels = width * height;
    const uint32_t n = 4 * pixels - 1;
    const uint32_t words = (n + 31) / 32;
    const uint32_t total = f.views * n;
    std::vector<uint32_t> input(2 * pixels * f.views), target(pixels * f.views);
    std::mt19937 rng(5);
    for (uint32_t i = 0; i < target.size(); ++i) {
        const auto sample = [&]() { return float(rng() % 128) / 128.0f; };
        input[2 * i] = glm::packHalf2x16({sample(), sample()});
        input[2 * i + 1] = glm::packHalf2x16({sample(), 0.0f}) | (i << 16);
        target[i] = rng();
    }
    std::vector<uint32_t> mask(n + words * f.views);
    for (uint32_t i = 0; i < total; ++i) {
        if (i % 3 == 0) continue;
        if (rt.deviceCaps().subgroup_size == 16 || NarrowKernels(rt.deviceCaps())) {
            mask[i % n] |= 1u << (i / n);
        } else {
            mask[n + (i / n) * words + (i % n) / 32] |= 1u << (i % n % 32);
        }
    }

    const auto image = Upload(rt, "image", input);
    const auto gt = Upload(rt, "target", target);
    const auto args = rt.createBuffer("args", 64 * 4);
    const auto state = Upload(rt, "state", std::vector<uint32_t>{n});
    const auto bits = Upload(rt, "flags", mask);
    const auto grads = rt.createBuffer("gradients", 12 * total * 4);
    const auto a = rt.createBuffer("baseline", input.size() * 4);
    const auto b = rt.createBuffer("taller strips", input.size() * 4);
    rt.fill(grads, FloatBits(1.0f));
    rt.fill(b, 0xffffffffu);
    const auto cols = LossColumns(rt.deviceCaps(), NarrowKernels(rt.deviceCaps()));
    const uint32_t strips = (width + cols - 1) / cols;
    rt.dispatch(original, {image, gt, a, args}, &f, sizeof(f), strips,
                (height + 7) / 8, f.views);
    rt.dispatch(current, {image, gt, b, args, state, bits, grads}, &f,
                sizeof(f), strips, (height + kLossRows - 1) / kLossRows, f.views);
    std::vector<uint32_t> ref(input.size()), out(input.size());
    rt.download(a, ref.data(), ref.size() * 4);
    rt.download(b, out.data(), out.size() * 4);
    for (size_t i = 0; i < out.size(); ++i) {
        if (i % 2 && (out[i] >> 16) != (input[i] >> 16)) {
            throw std::runtime_error("loss strip lost a contributor index");
        }
        const auto x = glm::unpackHalf2x16(ref[i]);
        const auto y = glm::unpackHalf2x16(out[i]);
        for (int j = 0; j < (i % 2 ? 1 : 2); ++j) {
            if (!(std::abs(x[j] - y[j]) <= 6.2e-5f + 0.002f * std::abs(x[j]))) {
                throw std::runtime_error("loss strip gradient mismatch");
            }
        }
    }
    std::vector<float> cleared(12 * total);
    rt.download(grads, cleared.data(), cleared.size() * 4);
    for (uint32_t i = 0; i < cleared.size(); ++i) {
        const uint32_t splat = i < 8 * total ? i / 8 : i - 8 * total;
        const bool visible = splat < total && splat % 3 != 0;
        if (cleared[i] != (visible ? 0.0f : 1.0f)) {
            throw std::runtime_error("loss strip cleared the wrong gradient");
        }
    }
}

void CheckQueued(ComputeRuntime& rt, const std::filesystem::path& dir, RtKernel forward,
                 RtKernel loss_ref, RtKernel backward, bool coop) {
    if (coop) {
        const auto check = rt.createKernel(
                "matrix_check", Source(rt, dir, "matrix_check.comp"), 1, 0, true);
        const auto result = rt.createBuffer("result", 4);
        rt.dispatch(check, {result}, nullptr, 0, 1);
        uint32_t ok = 0;
        rt.download(result, &ok, 4);
        if (!ok) {
            std::cout << "Using portable reduction on this matrix layout\n";
            return;
        }
    }
    const char* reverse = coop ? "raster_backward_matrix.comp"
                               : "raster_backward_queued.comp";
    auto backward_options = kMatrixOptions;
    backward_options.subgroup_size = KernelSubgroup(rt.deviceCaps(), reverse);
    auto forward_options = kForwardOptions;
    forward_options.subgroup_size = KernelSubgroup(rt.deviceCaps(), "raster_forward.comp");
    auto loss_options = kChecked;
    const auto& caps = rt.deviceCaps();
    loss_options.subgroup_size = KernelSubgroup(caps, "loss.comp");
    const auto src = [&](const std::string& file) {
        const auto width = KernelSubgroup(caps, file);
        auto text = LoadShader(caps, dir, file, width);
        if (file == "loss.comp" && TiledLoss(caps, NarrowKernels(caps))) {
            text.insert(text.find('\n') + 1, "#define TILED_LOSS 1\n");
        }
        text.insert(text.find('\n') + 1, "#define MATRIX_BACKWARD 1\n");
        return text;
    };
    const auto prepare = rt.createKernel("prepare", src("sort_prepare.comp"), 2, 12);
    const auto fwd = rt.createKernel("forward", src("raster_forward.comp"), 8,
                                     sizeof(Frame), false, forward_options);
    const auto loss = rt.createKernel("loss", src("loss.comp"), 4, sizeof(Frame),
                                      false, loss_options);
    const auto bwd = rt.createKernel(reverse, src(reverse), 9,
                                     sizeof(Frame), coop, backward_options);
    CheckMatrixQueues(rt, prepare, fwd, loss);
    CheckLongTile(rt, fwd, loss, bwd);
    CheckStepProjection(rt, dir);
    const auto specialized = [&](const char* file, const char* define, uint32_t n) {
        auto text = src(file);
        text.insert(text.find('\n') + 1, std::string("#define ") + define + " 1\n");
        return rt.createKernel(file, text, n, sizeof(Frame), false,
                               std::string(file) == "raster_forward.comp"
                                       ? forward_options : RtShaderOptions{});
    };
    auto loss_src = src("loss.comp");
    loss_src.insert(loss_src.find('\n') + 1, "#define CLEAR_IN_LOSS 1\n#define LOSS_ROWS " +
                        std::to_string(kLossRows) + "\n");
    const auto clear = rt.createKernel("loss + clear", loss_src, 7, sizeof(Frame),
                                       false, loss_options);
    CheckLossStrips(rt, loss, clear, 56, 18);
    CheckLossStrips(rt, loss, clear, 57, 19);
    // 35 records require two iterations in one strip. At 128 records the
    // clear must remain in projection.
    CheckProjection(rt, dir, false, clear, 35);
    CheckProjection(rt, dir, true, clear, 35);
    CheckProjection(rt, dir, false, clear, 128);
    CheckProjection(rt, dir, false, clear, 35, true);
    CheckProjection(rt, dir, false, clear, 129, true);
    CheckProjection(rt, dir, true, clear, 129, true);
    CheckProjection(rt, dir, false, clear, 512, true);
    CheckProjection(rt, dir, false, clear, 513, true);
    // Like the trainer, use one label for both shader variants. A cached
    // module must reflect all defines, including SCATTER_ORDER.
    CheckTileOrder(rt,
                   rt.createKernel("tile_order.comp", Source(rt, dir, "tile_order.comp"),
                                   2, sizeof(Frame)),
                   specialized("tile_order.comp", "SCATTER_ORDER", 3),
                   specialized("raster_forward.comp", "ORDER_TILES", 9));
    auto fast = src("raster_forward.comp");
    fast.insert(fast.find('\n') + 1, "#define FAST_TRAIN_RASTER 1\n");
    CheckTrainingCutoff(rt, fwd, false);
    CheckTrainingCutoff(rt, rt.createKernel("fast", fast, 8, sizeof(Frame),
                                            false, kForwardOptions), true);
    // 61x7 ends in a partial tile and has a gain of one. 64x8 is the smallest
    // image for which loss.comp doubles the gradients, so the backward kernel
    // has to halve its sums again.
    CheckMatrixGradients(rt, prepare, fwd, loss, bwd, forward, loss_ref, backward,
                         61, 7, 1.0f);
    CheckMatrixGradients(rt, prepare, fwd, loss, bwd, forward, loss_ref, backward,
                         64, 8, 2.0f);

    CheckProjection(rt, dir, true);
    const auto split =
            rt.createKernel("split", Source(rt, dir, "split_tiles.comp"), 5, 0);
    CheckSplitLists(rt, split);
    const auto split_src = [&](const char* file) {
        auto text = src(file);
        text.insert(text.find('\n') + 1, "#define SPLIT_TILE 1\n");
        return text;
    };
    const auto half_fwd = rt.createKernel(
            "forward_split", split_src("raster_forward.comp"), 9, sizeof(Frame),
            false, forward_options);
    const auto half_bwd = rt.createKernel(
            "backward_split", split_src(reverse), 10,
            sizeof(Frame), coop, backward_options);
    CheckMatrixGradients(rt, prepare, half_fwd, loss, half_bwd, forward, loss_ref,
                         backward, 61, 7, 1.0f, split);
    CheckMatrixGradients(rt, prepare, half_fwd, loss, half_bwd, forward, loss_ref,
                         backward, 64, 8, 2.0f, split);
}

// Exercise both sides of the 65535 limit without allocating millions of
// splats. For a partial final row, only the padding may lie past the end.
void CheckLimitedGrid(ComputeRuntime& rt, const std::filesystem::path& dir) {
    auto caps = rt.deviceCaps();
    caps.max_compute_groups_x = 65535;
    const auto prepare = rt.createKernel(
            "limited sort setup", LoadShader(caps, dir, "sort_prepare.comp"), 2, 12);
    const auto publish = rt.createKernel(
            "limited probe setup", LoadShader(caps, dir, "publish.comp"), 2, 0);
    const auto state = rt.createBuffer("counts", 64 * 4);
    const auto args = rt.createBuffer("indirect", 64 * 4);
    const auto check = [](const auto& data, uint32_t slot, uint32_t groups) {
        const auto x = data[slot * 4], y = data[slot * 4 + 1];
        if (x > 65535 || y == 0 || y > 65535 || data[slot * 4 + 2] != 1 ||
            x * y < groups || x * y - groups >= y) {
            throw std::runtime_error("invalid 2D dispatch at slot " + std::to_string(slot));
        }
    };
    for (uint32_t n : {0u, 65535u, 65536u, 65537u, 250001u}) {
        std::array<uint32_t, 64> words{};
        words[1] = n * 256;
        words[5] = n * 64;
        rt.upload(state, words.data(), sizeof(words));
        const uint32_t params[3] = {n * 256, 50, 1};
        rt.dispatch(prepare, {state, args}, params, 12, 1);
        rt.dispatch(publish, {state, args}, nullptr, 0, 1);
        rt.download(args, words.data(), sizeof(words));
        check(words, 3, n);
        check(words, 7, n);
        check(words, 8, 2u * n + 51u);
    }
}

// The descriptor boundary must be transparent to vector writes, scalar
// reads and CAS. A normal staging upload seeds just the boundary rows.
void CheckPages(ComputeRuntime& rt, const std::filesystem::path& dir) {
    if (!rt.supportsPagedStorage()) return;
    using cross3dgs::gpu::RtBufferMode;
    constexpr uint64_t page = cross3dgs::gpu::kPageBytes;
    const auto data = rt.createBuffer("cross_page", page + 16, RtBufferMode::Paged);
    const auto batch = rt.createBuffer("target_batch", 16, RtBufferMode::Upload);
    const std::array<float, 4> inputs{1.0f, 2.0f, 3.0f, 4.0f};
    rt.upload(batch, inputs.data(), sizeof(inputs));
    rt.copy(batch, data, 16, 0, page - 16);
    const std::string source = R"(#version 450
#define PAGED_STORAGE 1
#define EMULATE_FLOAT_ADD 1
#define GRAD_BINDING 0
layout(local_size_x = 32) in;
)" + ExpandShader(dir, "storage.glsl") + ExpandShader(dir, "gradient_add.glsl") + R"(
LARGE_READ(1, Batch, vec4, q, batch)
void main() {
    uint i = gl_LocalInvocationIndex;
    if (i >= 4u) return;
    float delta = ROW_AT(batch, 0u)[i];
    addGradient(33554428u + i, delta);
    addGradient(33554432u + i, -delta);
}
)";
    RtShaderOptions options;
    options.paged_storage = true;
    const auto write = rt.createKernel("paged gradient", source, 2, 0, false, options);
    rt.dispatch(write, {data, batch}, nullptr, 0, 1);
    std::array<float, 8> actual{};
    rt.download(data, actual.data(), sizeof(actual), page - 16);
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (actual[i] != 2.0f * inputs[i] || actual[i + 4] != -inputs[i]) {
            throw std::runtime_error("gradient crossed a descriptor boundary incorrectly");
        }
    }
    const std::string prefix = R"(#version 450
#define PAGED_STORAGE 1
#define PAGED_CHECKPOINTS 1
layout(local_size_x = 1) in;
)" + ExpandShader(dir, "storage.glsl");
    const auto store = rt.createKernel("store checkpoint", prefix + R"(
CHECKPOINTS_WRITE(0)
void main() {
    STORE_CHECKPOINT(16777215u, uvec2(11, 22));
    STORE_CHECKPOINT(16777216u, uvec2(33, 44));
}
)", 1, 0, false, options);
    const auto load = rt.createKernel("load checkpoint", prefix + R"(
CHECKPOINTS_READ(0)
layout(std430, binding = 1) writeonly buffer Check { uvec4 result; };
void main() {
    result = uvec4(LOAD_CHECKPOINT(16777215u), LOAD_CHECKPOINT(16777216u));
}
)", 2, 0, false, options);
    const auto check = rt.createBuffer("checkpoint result", 16);
    rt.dispatch(store, {data}, nullptr, 0, 1);
    rt.dispatch(load, {data, check}, nullptr, 0, 1);
    std::array<uint32_t, 4> result{}, raw{};
    rt.download(check, result.data(), sizeof(result));
    rt.download(data, raw.data(), sizeof(raw), page - 8);
    if (raw != result || result != std::array<uint32_t, 4>{11, 22, 33, 44})
        throw std::runtime_error("checkpoint page boundary mismatch");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2)
            throw std::runtime_error("expected shader directory");
        for (const auto& file : std::filesystem::directory_iterator(argv[1])) {
            if (file.path().extension() != ".comp") continue;
            const auto name = file.path().filename().string();
            if (ExpandShader({}, name) != ExpandShader(argv[1], name)) {
                throw std::runtime_error("embedded shader mismatch: " + name);
            }
        }
        CheckPyramid(false);
#ifndef _WIN32
        CheckPyramid(true);
#endif
        ComputeRuntime rt;
        std::cout << (rt.usesVulkan14() ? "Vulkan 1.4 / SPIR-V 1.6"
                                       : "Vulkan 1.1 / SPIR-V 1.3") << '\n';
        const auto& caps = rt.deviceCaps();
        std::cout << "Subgroup " << caps.subgroup_size << ", storage range "
                  << caps.max_storage_buffer_range << ", native float atomic add "
                  << (caps.float32_atomic_add ? "available" : "unavailable")
                  << std::endl;
        if (!SupportedSubgroup(caps.subgroup_size)) {
            std::cout << "Skipping: InstantGS requires 16, 32 or 64 lanes\n";
            return 77;
        }
        CheckLimitedGrid(rt, argv[1]);
        CheckPages(rt, argv[1]);
        CheckIndirect(rt);
        CheckDensityGather(rt, argv[1]);
        CheckProjection(rt, argv[1]);
        CheckProjection(rt, argv[1], false, {}, 35, false, false, true);
        CheckTileEmission(rt, argv[1]);
        CheckStep(rt, argv[1], 4, 0);
        CheckStep(rt, argv[1], 8, 3);
        CheckStep(rt, argv[1], 4, 3, true);
        CheckStep(rt, argv[1], 8, 0, true);
        CheckSort(rt, argv[1], false);
        if (rt.deviceCaps().max_shared_memory >= kPairedScatterBytes) {
            CheckSort(rt, argv[1], true);
        }
        CheckRanges(rt, argv[1]);
        const auto loss = rt.createKernel("loss", Source(rt, argv[1], "loss.comp"), 3,
                                          sizeof(Frame));
        CheckLoss(rt, loss, 1, 1);
        CheckLoss(rt, loss, 28, 8);
        CheckLoss(rt, loss, 57, 11);
        CheckLoss(rt, loss, 31, 9, true);
        if (NarrowKernels(caps) || TiledLoss(caps)) {
            RtShaderOptions options;
            options.subgroup_size = KernelSubgroup(caps, "loss.comp");
            auto src = LoadShader(caps, argv[1], "loss.comp", options.subgroup_size);
            if (TiledLoss(caps, NarrowKernels(caps))) {
                src.insert(src.find('\n') + 1, "#define TILED_LOSS 1\n");
            }
            const auto tuned = rt.createKernel("loss", src, 3, sizeof(Frame),
                                                false, options);
            const uint32_t columns = NarrowKernels(caps) ? 12 : kLossColumns;
            CheckLoss(rt, tuned, 1, 1, false, columns);
            CheckLoss(rt, tuned, 57, 11, false, columns);
            CheckLoss(rt, tuned, 31, 9, true, columns);
        }
        if (NarrowKernels(caps)) {
            CheckProjection(rt, argv[1], false, {}, 129, true, true);
        }
        CheckProbeGradient(rt, argv[1], false);
        CheckProbeGradient(rt, argv[1], true);
        const auto forward = rt.createKernel(
                "fwd", Source(rt, argv[1], "raster_forward.comp"), 7, sizeof(Frame));
        const auto backward = rt.createKernel(
                "bwd", Source(rt, argv[1], "raster_backward.comp"), 9, sizeof(Frame));
        CheckRaster(rt, forward, backward, false, kFrameStats | kFrameFreq);
        CheckRaster(rt, forward, backward, true, kFrameStats);
        CheckRaster(rt, forward, backward, false, 0);
        CheckQueued(rt, argv[1], forward, loss, backward, false);
        if (rt.supportsMatrix16x8()) {
            CheckQueued(rt, argv[1], forward, loss, backward, true);
        }
        std::cout << "InstantGS shader checks passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
