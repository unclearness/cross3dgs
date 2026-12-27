#include "vk_context.h"

#include <cstring>
#include <stdexcept>
#include <vector>

#include "cross3dgs/gpu/compute_runtime.h"

// VulkanWrapper targets 1.1 / SPIR-V 1.3. Keep it as the portable path,
// including builds with older Vulkan SDKs or a statically linked ICD.
#if defined(VK_VERSION_1_4) && VULKAN_HPP_ENABLE_DYNAMIC_LOADER_TOOL && \
        !defined(__ANDROID__) && __has_include(<glslang/build_info.h>)
#include <glslang/build_info.h>
#if GLSLANG_VERSION_GREATER_OR_EQUAL_TO(15, 1, 0)
#define CROSS3DGS_HAVE_VULKAN14
BEGIN_VKW_SUPPRESS_WARNING
#include <SPIRV/GlslangToSpv.h>
#include <glslang/Public/ResourceLimits.h>
#include <glslang/Public/ShaderLang.h>
#include <spirv-tools/optimizer.hpp>
END_VKW_SUPPRESS_WARNING
#endif
#endif

namespace cross3dgs::gpu {

#ifdef CROSS3DGS_HAVE_VULKAN14
namespace {

VKAPI_ATTR VkBool32 VKAPI_CALL DebugMessage(
        VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT,
        const VkDebugUtilsMessengerCallbackDataEXT* data, void*) {
    const char* level = severity == VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT
                                ? "Validation Error"
                                : "Validation Warning";
    const char* id = data->pMessageIdName ? data->pMessageIdName : "Vulkan";
    vkw::PrintErr(std::string(level) + " [" + id + "] " + data->pMessage);
    return VK_FALSE;
}

// The context's vkw::GLSLCompiler owns glslang's process lifetime. Use
// the same glslang settings as 1.1, then apply the requested SPIR-V pass.
std::vector<uint32_t> CompileSpirv16(
        const std::string& glsl, RtShaderOptions::Optimization optimization) {
    const auto rules = static_cast<EShMessages>(EShMsgSpvRules | EShMsgVulkanRules);
    glslang::TShader shader(EShLangCompute);
    shader.setEnvClient(glslang::EShClientVulkan, glslang::EShTargetVulkan_1_4);
    shader.setEnvTarget(glslang::EShTargetSpv, glslang::EShTargetSpv_1_6);
    shader.setPreamble("#define CROSS3DGS_VK14 1\n");
    const char* source = glsl.c_str();
    shader.setStrings(&source, 1);
    if (!shader.parse(GetDefaultResources(), 100, false, rules)) {
        throw std::runtime_error(shader.getInfoLog());
    }
    glslang::TProgram program;
    program.addShader(&shader);
    if (!program.link(rules)) {
        throw std::runtime_error(program.getInfoLog());
    }
    glslang::SpvOptions options;
    options.disableOptimizer = false;
    options.optimizeSize = false;
    std::vector<uint32_t> code;
    glslang::GlslangToSpv(*program.getIntermediate(EShLangCompute), code, &options);
    if (code.size() < 5 || code[1] != 0x00010600u) {
        throw std::runtime_error("glslang did not produce SPIR-V 1.6");
    }
    using Optimization = RtShaderOptions::Optimization;
    if (optimization == Optimization::Default) return code;

    spvtools::Optimizer optimizer(SPV_ENV_VULKAN_1_4);
    if (optimization == Optimization::Performance) {
        optimizer.RegisterPerformancePasses();
    } else {
        // Keep the matrix kernel's loop and function structure. The full
        // performance pipeline inlines its large per-bucket reductions.
        optimizer.RegisterPass(spvtools::CreateSSARewritePass());
    }
    std::vector<uint32_t> optimized;
    if (optimizer.Run(code.data(), code.size(), &optimized) &&
        optimized.size() >= 5 && optimized[1] == code[1]) {
        return optimized;
    }
    vkw::PrintInfo("SPIR-V optimization unavailable, using glslang output");
    return code;
}

// Repeated trainers create new devices. Reuse only the device-independent
// SPIR-V, never a pipeline or a Vulkan handle. The expanded text includes
// every injected define and include, even for kernels with the same name.
const std::vector<uint32_t>& CachedSpirv16(
        const std::string& source, RtShaderOptions::Optimization optimization) {
    struct Entry {
        std::string source;
        RtShaderOptions::Optimization optimization;
        std::vector<uint32_t> code;
    };
    // One InstantGS training run has fewer than 50 variants. Keep the cache
    // bounded and local to the compilation thread.
    static thread_local std::vector<Entry> cache;
    for (const auto& entry : cache) {
        if (entry.optimization == optimization && entry.source == source) {
            return entry.code;
        }
    }
    if (cache.size() >= 64) cache.clear();
    cache.push_back({source, optimization, CompileSpirv16(source, optimization)});
    return cache.back().code;
}

}  // namespace
#endif

vkw::InstancePackPtr TryCreateVulkan14Instance(bool debug) {
#ifdef CROSS3DGS_HAVE_VULKAN14
    VULKAN_HPP_DEFAULT_DISPATCHER.init(::vkGetInstanceProcAddr);
    if (!VULKAN_HPP_DEFAULT_DISPATCHER.vkEnumerateInstanceVersion ||
        vk::enumerateInstanceVersion() < VK_API_VERSION_1_4) {
        return {};
    }
    vk::InstanceCreateFlags flags;
    std::vector<const char*> layers, extensions;
    bool messenger = false;
    for (const auto& ext : vk::enumerateInstanceExtensionProperties()) {
        const char* name = ext.extensionName;
        if (!std::strcmp(name, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
            extensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
            flags |= vk::InstanceCreateFlagBits::eEnumeratePortabilityKHR;
        }
        if (debug && !std::strcmp(name, VK_EXT_DEBUG_UTILS_EXTENSION_NAME)) {
            extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
            messenger = true;
        }
    }
    if (debug) {
        for (const auto& layer : vk::enumerateInstanceLayerProperties()) {
            if (!std::strcmp(layer.layerName, "VK_LAYER_KHRONOS_validation")) {
                layers.push_back("VK_LAYER_KHRONOS_validation");
            }
        }
        if (layers.empty() || !messenger) {
            vkw::PrintErr("Vulkan validation layer or debug utils unavailable");
        }
    }
    auto pack = std::make_shared<vkw::InstancePack>();
    const vk::ApplicationInfo app("cross3dgs", 1, "cross3dgs", 1, VK_API_VERSION_1_4);
    pack->instance = vk::createInstanceUnique({flags, &app, layers, extensions});
    VULKAN_HPP_DEFAULT_DISPATCHER.init(*pack->instance);
    if (messenger) {
        VkDebugUtilsMessengerCreateInfoEXT info{};
        info.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
        info.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                               VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        info.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                           VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT |
                           VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT;
        info.pfnUserCallback = &DebugMessage;
        pack->debug_utils_messenger =
                pack->instance->createDebugUtilsMessengerEXTUnique(info);
    }
    return pack;
#else
    (void)debug;
    return {};
#endif
}

vkw::ShaderModulePackPtr CompileComputeShader(
        const VkContext& ctx, const std::string& glsl, const RtShaderOptions& options) {
    constexpr auto stage = vk::ShaderStageFlagBits::eCompute;
#ifdef CROSS3DGS_HAVE_VULKAN14
    if (ctx.vulkan14) {
        const auto& code = CachedSpirv16(glsl, options.optimization);
        auto pack = std::make_shared<vkw::ShaderModulePack>();
        pack->stage = stage;
        pack->spv_size = code.size() * sizeof(uint32_t);
        pack->shader_module = ctx.device->createShaderModuleUnique(
                {{}, pack->spv_size, code.data()});
        return pack;
    }
#else
    (void)options;
#endif
    return ctx.glsl_compiler->compileFromString(ctx.device, glsl, stage);
}

}  // namespace cross3dgs::gpu
