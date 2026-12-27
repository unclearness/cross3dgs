#ifndef CROSS3DGS_GPU_VK_CONTEXT_H
#define CROSS3DGS_GPU_VK_CONTEXT_H

#include <vkw/vkw.h>

#include <functional>
#include <memory>
#include <string>

namespace cross3dgs::gpu {

// Headless Vulkan bring-up shared by every CustomGpuProgram on one device.
struct VkContext {
    vkw::InstancePackPtr instance;
    vk::PhysicalDevice physical_device;
    uint32_t queue_family_idx = 0;
    uint32_t timestamp_valid_bits = 0;
    vk::UniqueDevice device;
    vk::Queue queue;
    vk::PhysicalDeviceLimits limits;
    // Required compute subgroup size, or zero for the device default.
    // The streaming context prefers 32 if the device can select it.
    // Set on variable-width SPIR-V 1.6 devices and on Intel Xe where
    // the 1.1 compiler may choose a narrower SIMD width than reported.
    uint32_t forced_subgroup_size = 0;
    // Enabled only for streaming contexts supporting both subgroup
    // multiply-add shapes, FP16 arithmetic and full 32-lane subgroups.
    bool matrix_16x8 = false;
    bool float16_arithmetic = false;
    // Streaming contexts only. Also selects the SPIR-V 1.6 compiler.
    bool vulkan14 = false;
    bool pipeline_robustness = false;
    // Submit batched training iterations one repetition at a time instead of
    // as a single 8x command buffer.  Set for Windows iGPUs (Intel) where a
    // multi-second submission trips the OS GPU watchdog (TDR, ~2 s) and
    // yields VK_ERROR_DEVICE_LOST once the Gaussian count grows; false
    // everywhere else keeps the single-submit fast path.
    bool split_batch_submits = false;
    std::unique_ptr<vkw::GLSLCompiler> glsl_compiler;
    std::unique_ptr<vkw::GLSLCompiler> glsl_size_compiler;

    // Reused one-shot command buffer + fence for synchronous transfers.
    mutable vkw::CommandBuffersPackPtr oneshot_cmds;
    mutable vkw::FencePtr oneshot_fence;
};
using VkContextPtr = std::shared_ptr<VkContext>;

// A 64-bit query result may contain fewer valid bits. Take the elapsed
// ticks modulo the selected queue family's clock, including a wrap.
constexpr uint64_t TimestampTicks(uint64_t start, uint64_t end, uint32_t bits) {
    const uint64_t mask = bits >= 64 ? ~uint64_t{0} : (uint64_t{1} << bits) - 1;
    return (end - start) & mask;
}
static_assert(TimestampTicks((uint64_t{1} << 36) - 2, 3, 36) == 5);
static_assert(TimestampTicks(10, (uint64_t{1} << 40) + 42, 36) == 32);
static_assert(TimestampTicks(~uint64_t{0}, 0, 64) == 1);

VkContextPtr CreateVkContext(bool debug_enable = false, bool matrices = false);
VkContextPtr CreateStreamingContext();
vkw::InstancePackPtr TryCreateVulkan14Instance(bool debug);
struct RtShaderOptions;
vkw::ShaderModulePackPtr CompileComputeShader(
        const VkContext& ctx, const std::string& glsl, const RtShaderOptions& options);

// Runs `record` into a one-shot command buffer, submits, and waits.
void RunOneShot(
        const VkContext& ctx,
        const std::function<void(const vk::UniqueCommandBuffer&)>& record);

}  // namespace cross3dgs::gpu

#endif  // CROSS3DGS_GPU_VK_CONTEXT_H
