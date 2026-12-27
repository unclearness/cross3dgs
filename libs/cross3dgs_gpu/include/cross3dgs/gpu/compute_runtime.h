#ifndef CROSS3DGS_GPU_COMPUTE_RUNTIME_H
#define CROSS3DGS_GPU_COMPUTE_RUNTIME_H

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

#include "cross3dgs/gpu/gpu_program.h"

namespace cross3dgs::gpu {

// Handle of a device-local buffer owned by a ComputeRuntime.
struct RtBuffer {
    int32_t id = -1;
    uint64_t bytes = 0;
    explicit operator bool() const { return id >= 0; }
};

// Match the statically indexed arrays and shifts in storage.glsl.
inline constexpr uint32_t kStoragePages = 8;
inline constexpr uint64_t kPageBytes = 128ull << 20;
inline constexpr uint64_t kMaxPagedBytes = kStoragePages * kPageBytes;

// Paged exposes up to eight 128 MiB ranges in a storage descriptor array.
// Upload uses coherent host-visible storage for streaming inputs.
enum class RtBufferMode { Storage, Paged, Upload };

// Handle of a compiled compute kernel (pipeline + layout).
struct RtKernel {
    int32_t id = -1;
    explicit operator bool() const { return id >= 0; }
};

// Optional pipeline hints for the Vulkan 1.4 streaming path.
struct RtShaderOptions {
    // Performance runs SPIRV-Tools' standard performance passes. SSA
    // rewrites local variables without inlining or unrolling the shader.
    enum class Optimization { Default, Performance, SSA };
    Optimization optimization = Optimization::Default;
    // Only opt in if the shader and its dispatch bounds cover every
    // storage buffer access. Other pipelines retain device robustness.
    bool storage_bounds_checked = false;
    // Statically indexed descriptor arrays, with one descriptor per page.
    bool paged_storage = false;
    // Zero keeps the context's default. An override needs size control.
    uint32_t subgroup_size = 0;
};

struct RtTiming {
    std::string label;
    double gpu_microseconds = 0.0;
    uint64_t calls = 0;
};

// Streaming compute runtime.  Unlike CustomGpuProgram, which pre-records one
// fixed pass list, this records dispatches on the fly into command buffers
// that are submitted without waiting, so a host loop can stay many iterations
// ahead of the GPU.  Kernels take per-dispatch push constants and their
// workgroup counts may come from a GPU-written indirect buffer, which lets
// data-dependent sizes (Gaussian or pair counts) stay on the device with no
// readback. Each operation orders shader and transfer accesses. Dispatch
// arguments stay visible to indirect reads until a possible write or wait.
class ComputeRuntime {
public:
    explicit ComputeRuntime(VkContextPtr context = nullptr);
    ~ComputeRuntime();
    ComputeRuntime(const ComputeRuntime&) = delete;
    ComputeRuntime& operator=(const ComputeRuntime&) = delete;

    // Buffers are storage + indirect + transfer capable and zero-filled.
    // Paged shaders must use the same range size as the runtime.
    bool supportsPagedStorage() const;
    RtBuffer createBuffer(const std::string& name, uint64_t bytes,
                          RtBufferMode mode = RtBufferMode::Storage);
    // Synchronous transfers: they flush and wait for all recorded work first.
    void upload(RtBuffer buffer, const void* data, uint64_t bytes,
                uint64_t offset = 0);
    void download(RtBuffer buffer, void* data, uint64_t bytes,
                  uint64_t offset = 0);

    // `glsl` is a complete compute shader whose descriptor set 0 declares
    // `binding_count` storage buffers at bindings 0..binding_count-1 and, when
    // push_constant_bytes > 0, one push-constant block of that size.
    RtKernel createKernel(const std::string& name, const std::string& glsl,
                          uint32_t binding_count,
                          uint32_t push_constant_bytes = 0,
                          bool require_full_subgroups = false,
                          RtShaderOptions options = {});

    // Both 16x8x8 and 16x8x16 subgroup products with FP16 inputs and
    // FP32 accumulation. The client must check any assumptions about
    // the implementation-defined mapping of elements to lanes.
    bool supportsMatrix16x8() const;
    // Reports the selected API target, independent of the driver's maximum.
    bool usesVulkan14() const;
    bool supportsPipelineRobustness() const;

    void dispatch(RtKernel kernel, std::initializer_list<RtBuffer> buffers,
                  const void* push_constants, uint32_t push_constant_bytes,
                  uint32_t groups_x, uint32_t groups_y = 1,
                  uint32_t groups_z = 1);
    // `args` holds a VkDispatchIndirectCommand at `offset_bytes`.
    void dispatchIndirect(RtKernel kernel,
                          std::initializer_list<RtBuffer> buffers,
                          const void* push_constants,
                          uint32_t push_constant_bytes, RtBuffer args,
                          uint64_t offset_bytes = 0);
    void fill(RtBuffer buffer, uint32_t value = 0, uint64_t offset = 0,
              uint64_t bytes = ~0ull);
    void copy(RtBuffer src, RtBuffer dst, uint64_t bytes,
              uint64_t src_offset = 0, uint64_t dst_offset = 0);

    // Ends and submits the open command buffer without waiting.
    void flush();
    // Flushes and blocks until every submitted command buffer has finished.
    void wait();

    // With profiling on, each operation is bracketed by timestamp queries
    // and takeTimings() returns the per-label totals gathered so far.
    void setProfiling(bool enabled);
    std::vector<RtTiming> takeTimings();

    const DeviceCaps& deviceCaps() const;
    uint64_t allocatedBytes() const;
    VkContextPtr context() const;

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

}  // namespace cross3dgs::gpu

#endif  // CROSS3DGS_GPU_COMPUTE_RUNTIME_H
