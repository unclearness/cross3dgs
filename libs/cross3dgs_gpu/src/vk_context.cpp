#include "vk_context.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "cross3dgs/gpu/gpu_program.h"

namespace cross3dgs::gpu {

namespace {

std::string Setting(const char* name) {
#ifdef _MSC_VER
    char* text = nullptr;
    size_t size = 0;
    if (_dupenv_s(&text, &size, name) != 0 || !text) return {};
    const std::unique_ptr<char, decltype(&std::free)> owned(text, &std::free);
    return owned.get();
#else
    const char* text = std::getenv(name);
    return text ? text : "";
#endif
}

std::string ToLower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) {
                       return static_cast<char>(std::tolower(c));
                   });
    return value;
}

std::string DescribeDevices(const std::vector<vk::PhysicalDevice>& devices) {
    std::string description;
    for (size_t i = 0; i < devices.size(); i++) {
        description += "\n  [" + std::to_string(i) + "] " +
                       devices[i].getProperties().deviceName.data();
    }
    return description;
}

// CROSS3DGS_VK_DEVICE selects the physical device: either a 0-based index
// into the enumeration order, or a case-insensitive substring of the device
// name ("nvidia").  Unset keeps the previous behavior exactly -- the first
// enumerated device -- so no platform changes without opting in.
//
// The default is only a heuristic: enumeration order is not guaranteed, and
// Linux hosts routinely expose Mesa's lavapipe (a CPU software rasterizer)
// alongside the real GPU, so "the first one" is not always the intended
// device.  A wrong pick surfaces as an unrelated-looking failure (lavapipe
// dies with "radix sort subgroup layout exceeds shared memory"), hence the
// override.
vk::PhysicalDevice SelectPhysicalDevice(const vkw::InstancePackPtr& instance) {
    const std::string request = Setting("CROSS3DGS_VK_DEVICE");
    if (request.empty()) {
        return vkw::GetFirstPhysicalDevice(instance);
    }
    const auto devices = vkw::GetPhysicalDevices(instance);
    if (devices.empty()) {
        throw std::runtime_error("No physical devices");
    }
    size_t selected = devices.size();
    if (std::all_of(request.begin(), request.end(), [](unsigned char c) {
            return std::isdigit(c) != 0;
        })) {
        size_t index = devices.size();
        try {
            index = static_cast<size_t>(std::stoul(request));
        } catch (const std::exception&) {
            index = devices.size();  // overflow: report as out of range
        }
        if (index >= devices.size()) {
            throw std::runtime_error(
                    "CROSS3DGS_VK_DEVICE=" + request + " is out of range; " +
                    std::to_string(devices.size()) +
                    " device(s) available:" + DescribeDevices(devices));
        }
        selected = index;
    } else {
        const std::string needle = ToLower(request);
        for (size_t i = 0; i < devices.size(); i++) {
            const std::string name =
                    ToLower(devices[i].getProperties().deviceName.data());
            if (name.find(needle) != std::string::npos) {
                selected = i;
                break;
            }
        }
        if (selected == devices.size()) {
            throw std::runtime_error("CROSS3DGS_VK_DEVICE=\"" + request +
                                     "\" matches no device name:" +
                                     DescribeDevices(devices));
        }
    }
    vkw::PrintInfo("CROSS3DGS_VK_DEVICE=" + request + " -> using [" +
                   std::to_string(selected) + "] " +
                   devices[selected].getProperties().deviceName.data());
    return devices[selected];
}

#if defined(VK_KHR_cooperative_matrix) && VULKAN_HPP_DISPATCH_LOADER_DYNAMIC
// These structures must outlive the call to vkCreateDevice. The SPIR-V
// 1.3 target needs full subgroups for cooperative matrix operations.
struct MatrixFeatures {
    vk::PhysicalDeviceCooperativeMatrixFeaturesKHR matrix;
    vk::PhysicalDeviceShaderFloat16Int8FeaturesKHR arithmetic;
    vk::PhysicalDeviceVulkanMemoryModelFeaturesKHR memory;
    vk::PhysicalDeviceSubgroupSizeControlFeaturesEXT full;

    bool enable(vk::PhysicalDevice device, vk::PhysicalDeviceFeatures2& features,
                std::vector<const char*>& extensions) {
        vk::PhysicalDeviceFeatures2 query;
        query.pNext = &matrix;
        matrix.pNext = &arithmetic;
        arithmetic.pNext = &memory;
        memory.pNext = &full;
        device.getFeatures2(&query);

        vk::PhysicalDeviceCooperativeMatrixPropertiesKHR stages;
        vk::PhysicalDeviceSubgroupProperties subgroup;
        vk::PhysicalDeviceProperties2 properties;
        properties.pNext = &stages;
        stages.pNext = &subgroup;
        device.getProperties2(&properties);
        if (!matrix.cooperativeMatrix || !arithmetic.shaderFloat16 ||
            !memory.vulkanMemoryModel || !memory.vulkanMemoryModelDeviceScope ||
            !full.computeFullSubgroups || subgroup.subgroupSize != 32 ||
            !(stages.cooperativeMatrixSupportedStages &
              vk::ShaderStageFlagBits::eCompute)) {
            return false;
        }

        bool k8 = false, k16 = false;
        for (const auto& p : device.getCooperativeMatrixPropertiesKHR()) {
            if (p.scope == vk::ScopeKHR::eSubgroup &&
                p.AType == vk::ComponentTypeKHR::eFloat16 &&
                p.BType == vk::ComponentTypeKHR::eFloat16 &&
                p.CType == vk::ComponentTypeKHR::eFloat32 &&
                p.ResultType == vk::ComponentTypeKHR::eFloat32 &&
                !p.saturatingAccumulation && p.MSize == 16 && p.NSize == 8) {
                k8 |= p.KSize == 8;
                k16 |= p.KSize == 16;
            }
        }
        if (!k8 || !k16) return false;

        // Request only the queried features that the kernels actually use.
        matrix.cooperativeMatrixRobustBufferAccess = VK_FALSE;
        arithmetic.shaderInt8 = VK_FALSE;
        memory.vulkanMemoryModelAvailabilityVisibilityChains = VK_FALSE;
        full.subgroupSizeControl = VK_FALSE;
        full.pNext = const_cast<void*>(features.pNext);
        features.pNext = &matrix;
        extensions.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
        extensions.push_back(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
        extensions.push_back(VK_KHR_VULKAN_MEMORY_MODEL_EXTENSION_NAME);
        extensions.push_back(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
        return true;
    }
};
#endif

// SPIR-V 1.6 permits varying subgroup sizes even without the pipeline
// flag. The kernels size scratch and ballot masks for the reported width.
// Pin it where necessary, or let automatic selection fall back to 1.1.
bool SelectSubgroupSize(VkContext& ctx, bool always_pin, bool streaming) {
    vk::PhysicalDeviceSubgroupProperties subgroup;
    vk::PhysicalDeviceSubgroupSizeControlPropertiesEXT control;
    subgroup.pNext = &control;
    vk::PhysicalDeviceProperties2 properties;
    properties.pNext = &subgroup;
    ctx.physical_device.getProperties2(&properties);
    // The streaming kernels use 32-lane reductions. Prefer wave32 on
    // devices that support it even when their default is wave64.
    const uint32_t width =
            streaming && control.minSubgroupSize <= 32 && control.maxSubgroupSize >= 32
                    ? 32u
                    : subgroup.subgroupSize;
    if (!always_pin && control.minSubgroupSize == width &&
        control.maxSubgroupSize == width) {
        return true;
    }
    vk::PhysicalDeviceSubgroupSizeControlFeaturesEXT supported;
    vk::PhysicalDeviceFeatures2 query;
    query.pNext = &supported;
    ctx.physical_device.getFeatures2(&query);
    if (!supported.subgroupSizeControl ||
        !(control.requiredSubgroupSizeStages & vk::ShaderStageFlagBits::eCompute) ||
        width < control.minSubgroupSize || width > control.maxSubgroupSize) {
        return false;
    }
    ctx.forced_subgroup_size = width;
    return true;
}

bool DebugRequested() {
    const auto dbg = Setting("CROSS3DGS_VK_DEBUG");
    return !dbg.empty() && dbg[0] == '1';
}

}  // namespace

void ThrowCheckFailure(const std::string& msg, const char* file, int line) {
    std::ostringstream ss;
    ss << msg << " (" << file << ":" << line << ")";
    throw std::runtime_error(ss.str());
}

VkContextPtr CreateContext(bool debug) {
    return CreateVkContext(debug || DebugRequested());
}

VkContextPtr CreateStreamingContext() {
    return CreateVkContext(DebugRequested(), true);
}

VkContextPtr CreateVkContext(bool debug_enable, bool matrices) {
    auto ctx = std::make_shared<VkContext>();
    std::string api = matrices ? Setting("CROSS3DGS_VK_API") : "";
    if (api.empty()) api = "auto";
    if (api != "auto" && api != "1.1" && api != "1.4") {
        throw std::runtime_error("CROSS3DGS_VK_API must be auto, 1.1 or 1.4");
    }
#if defined(VK_VERSION_1_4)
    vk::PhysicalDeviceVulkan14Features v14;
    vk::PhysicalDeviceSynchronization2Features sync;
    vk::PhysicalDeviceMaintenance4Features maintenance;
    if (matrices && api != "1.1") {
        ctx->instance = TryCreateVulkan14Instance(debug_enable);
        if (ctx->instance) {
            ctx->physical_device = SelectPhysicalDevice(ctx->instance);
            const auto device = ctx->physical_device;
            if (device.getProperties().apiVersion >= VK_API_VERSION_1_4) {
                vk::PhysicalDeviceFeatures2 query;
                vk::PhysicalDeviceVulkan14Features available;
                query.pNext = &available;
                available.pNext = &sync;
                sync.pNext = &maintenance;
                device.getFeatures2(&query);
                v14.pipelineRobustness = available.pipelineRobustness;
                // Allow SPIR-V 1.6 compilers to emit LocalSizeId.
                ctx->vulkan14 = sync.synchronization2 && maintenance.maintenance4 &&
                                available.shaderExpectAssume &&
                                SelectSubgroupSize(*ctx, false, true);
            }
        }
    }
#endif
    if (!ctx->vulkan14) {
        if (api == "1.4") {
            throw std::runtime_error(
                    "CROSS3DGS_VK_API=1.4 requires a Vulkan 1.4 SDK, loader "
                    "and device with synchronization2, maintenance4, "
                    "shaderExpectAssume and a fixed compute subgroup size");
        }
        ctx->instance.reset();
        ctx->instance = vkw::CreateInstance("cross3dgs", 1, "cross3dgs", 1,
                                            debug_enable, false);
        ctx->physical_device = SelectPhysicalDevice(ctx->instance);
    }
    // Do NOT require the explicit TRANSFER bit (vkw's default): per the
    // spec, graphics or compute capability implies transfer support, and
    // Adreno omits the bit on its graphics+compute family ("No sufficient
    // queue" on Snapdragon otherwise).
    ctx->queue_family_idx = vkw::GetQueueFamilyIdx(
            ctx->physical_device,
            vk::QueueFlagBits::eGraphics | vk::QueueFlagBits::eCompute);
    ctx->timestamp_valid_bits = ctx->physical_device.getQueueFamilyProperties()
                                        .at(ctx->queue_family_idx).timestampValidBits;
    // Enable the physical device's full core feature set.  Extension
    // features must also be explicitly chained into device creation:
    // merely advertising VK_EXT_shader_atomic_float is not sufficient.  The
    // Gaussian backward kernels use buffer float32 atomicAdd and Mali rejects
    // their compute pipelines when that feature was not enabled.
    auto features = vkw::GetPhysicalFeatures2(ctx->physical_device);
    std::vector<const char*> device_extensions;
    vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT atomic_float_features;
    const auto extensions =
            ctx->physical_device.enumerateDeviceExtensionProperties();
    const auto has_extension = [&](const char* name) {
        return std::any_of(extensions.begin(), extensions.end(),
                           [&](const vk::ExtensionProperties& extension) {
                               return std::strcmp(extension.extensionName,
                                                  name) == 0;
                           });
    };
    // A portability implementation (MoltenVK) advertises
    // VK_KHR_portability_subset, and the spec then *requires* the device to
    // enable it (VUID-VkDeviceCreateInfo-pProperties-04451); vkCreateDevice is
    // invalid otherwise.  Spelled literally because the generated constant
    // lives in vulkan_beta.h, which only appears under
    // VK_ENABLE_BETA_EXTENSIONS -- defining that would drag in the whole
    // provisional extension set.  Conformant drivers never advertise it, so
    // Windows, Linux, and Android device creation is untouched.
    constexpr const char* kPortabilitySubsetExtension =
            "VK_KHR_portability_subset";
    if (has_extension(kPortabilitySubsetExtension)) {
        device_extensions.push_back(kPortabilitySubsetExtension);
    }
    const bool has_atomic_float =
            has_extension(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
    if (has_atomic_float) {
        features->pNext = &atomic_float_features;
        ctx->physical_device.getFeatures2(features.get());
        if (atomic_float_features.shaderBufferFloat32AtomicAdd) {
            device_extensions.push_back(
                    VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
        } else {
            features->pNext = nullptr;
        }
    }
#if defined(VK_KHR_cooperative_matrix) && VULKAN_HPP_DISPATCH_LOADER_DYNAMIC
    // The current reduction is designed for NVIDIA's fragment layout.
    // InstantGS also checks the actual products before using this path.
    constexpr uint32_t kNvidiaVendorId = 0x10de;
    MatrixFeatures matrix_features;
    if (matrices &&
        ctx->physical_device.getProperties().vendorID == kNvidiaVendorId &&
        has_extension(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) &&
        has_extension(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME) &&
        has_extension(VK_KHR_VULKAN_MEMORY_MODEL_EXTENSION_NAME) &&
        has_extension(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME)) {
        ctx->matrix_16x8 = matrix_features.enable(ctx->physical_device, *features,
                                                  device_extensions);
        if (ctx->matrix_16x8 && ctx->forced_subgroup_size) {
            matrix_features.full.subgroupSizeControl = VK_TRUE;
        }
    }
#else
    (void)matrices;
#endif
#if defined(VK_VERSION_1_4)
    if (ctx->vulkan14) {
        // Keep the existing matrix and subgroup-size feature chains intact.
        ctx->pipeline_robustness = v14.pipelineRobustness;
        v14.shaderExpectAssume = VK_TRUE;
        v14.pNext = &sync;
        maintenance.pNext = const_cast<void*>(features->pNext);
        features->pNext = &v14;
    }
#endif
    // Keep the original 1.1 Intel Xe workaround. Its compiler can use
    // SIMD8/16 even on a device reporting a 32-lane subgroup.
    constexpr uint32_t kIntelVendorId = 0x8086;
    const bool intel =
            ctx->physical_device.getProperties().vendorID == kIntelVendorId;
    if (!ctx->vulkan14 && !ctx->matrix_16x8 && (matrices || intel) &&
        has_extension(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME)) {
        SelectSubgroupSize(*ctx, intel, matrices);
    }
    vk::PhysicalDeviceSubgroupSizeControlFeaturesEXT subgroup_control;
    if (ctx->forced_subgroup_size && !ctx->matrix_16x8) {
        subgroup_control.subgroupSizeControl = VK_TRUE;
        subgroup_control.pNext = const_cast<void*>(features->pNext);
        features->pNext = &subgroup_control;
        if (!ctx->vulkan14) {
            device_extensions.push_back(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
        }
    }
    // Arithmetic on register pairs needs shaderFloat16, independently
    // of cooperative matrices or 16-bit storage. Query the feature bit.
    ctx->float16_arithmetic = ctx->matrix_16x8;
    vk::PhysicalDeviceShaderFloat16Int8FeaturesKHR arithmetic;
    if (matrices && !ctx->matrix_16x8 &&
        has_extension(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME)) {
        vk::PhysicalDeviceFeatures2 query;
        query.pNext = &arithmetic;
        ctx->physical_device.getFeatures2(&query);
        if (arithmetic.shaderFloat16) {
            ctx->float16_arithmetic = true;
            arithmetic.shaderInt8 = VK_FALSE;
            arithmetic.pNext = const_cast<void*>(features->pNext);
            features->pNext = &arithmetic;
            device_extensions.push_back(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
        }
    }
    // Windows arms a ~2 s GPU watchdog (TDR) per submission; Intel iGPUs
    // are slow enough that an 8-iteration training batch exceeds it once
    // MCMC grows the Gaussian count, losing the device mid-run.  Splitting
    // the batch keeps every submission short.  Intel-only: discrete GPUs
    // keep the single-submit path.
    if (intel) {
        ctx->split_batch_submits = true;
    }
    ctx->device = vkw::CreateDevice(ctx->queue_family_idx,
                                    ctx->physical_device, 1,
                                    /*swapchain_support=*/false,
                                    features, device_extensions);
    ctx->queue = vkw::GetQueue(ctx->device, ctx->queue_family_idx);
    ctx->limits = vkw::GetPhysicalProperties(ctx->physical_device)->limits;
    ctx->glsl_compiler = std::make_unique<vkw::GLSLCompiler>(true, false);
    ctx->glsl_size_compiler = std::make_unique<vkw::GLSLCompiler>(true, true);
    return ctx;
}

void RunOneShot(
        const VkContext& ctx,
        const std::function<void(const vk::UniqueCommandBuffer&)>& record) {
    if (!ctx.oneshot_cmds) {
        ctx.oneshot_cmds = vkw::CreateCommandBuffersPack(
                ctx.device, ctx.queue_family_idx, 1);
        ctx.oneshot_fence = vkw::CreateFence(ctx.device);
    }
    const auto& cmd = ctx.oneshot_cmds->cmd_bufs[0];
    vkw::ResetCommand(cmd);
    vkw::BeginCommand(cmd, /*one_time_submit=*/true);
    record(cmd);
    vkw::EndCommand(cmd);
    vkw::ResetFence(ctx.device, ctx.oneshot_fence);
    vkw::QueueSubmit(ctx.queue, cmd, ctx.oneshot_fence);
    const vk::Result result =
            vkw::WaitForFence(ctx.device, ctx.oneshot_fence);
    if (result != vk::Result::eSuccess) {
        throw std::runtime_error(
                "one-shot command failed (" + vk::to_string(result) + ")");
    }
}

}  // namespace cross3dgs::gpu
