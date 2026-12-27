#include "cross3dgs/gpu/compute_runtime.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <map>
#include <stdexcept>
#include <unordered_map>

#include "check.h"
#include "vk_context.h"

namespace cross3dgs::gpu {

namespace {

constexpr uint32_t kMaxBindings = 16;
constexpr uint32_t kMaxPushConstantBytes = 128;
#if defined(__APPLE__)
// A Metal timestamp is eight bytes. Stay within the 32 KiB counter
// sample buffer supported on the Apple devices tested with MoltenVK.
constexpr uint32_t kQueryCapacity = 4096;
#else
constexpr uint32_t kQueryCapacity = 32768;
#endif
constexpr uint32_t kQueryChunk = 2048;
constexpr uint64_t kStagingBytes = 64ull << 20;

struct DescriptorKey {
    int32_t kernel = -1;
    std::array<int32_t, kMaxBindings> buffers{};

    bool operator==(const DescriptorKey& other) const {
        return kernel == other.kernel && buffers == other.buffers;
    }
};

struct DescriptorKeyHash {
    size_t operator()(const DescriptorKey& key) const {
        uint64_t hash = 1469598103934665603ull ^ static_cast<uint32_t>(key.kernel);
        for (const int32_t buffer : key.buffers) {
            hash = (hash ^ static_cast<uint32_t>(buffer)) * 1099511628211ull;
        }
        return static_cast<size_t>(hash);
    }
};

}  // namespace

struct ComputeRuntime::Impl {
    struct Buffer {
        std::string name;
        vkw::BufferPackPtr pack;
        uint64_t bytes = 0;
        RtBufferMode mode = RtBufferMode::Storage;
    };
    struct Kernel {
        std::string name;
        uint32_t binding_count = 0;
        uint32_t pages = 1;
        uint32_t push_constant_bytes = 0;
        vk::UniqueDescriptorSetLayout set_layout;
        vk::UniquePipelineLayout layout;
        vk::UniquePipeline pipeline;
        vkw::ShaderModulePackPtr shader;
    };

    VkContextPtr ctx;
    DeviceCaps caps;
    std::vector<Buffer> buffers;
    std::vector<Kernel> kernels;
    uint64_t allocated_bytes = 0;

    vk::UniqueCommandPool pool;
    std::vector<vk::CommandBuffer> commands;
    size_t next_command = 0;
    vk::CommandBuffer open;
    bool has_open = false;
    bool pending = false;

    std::vector<vk::UniqueDescriptorPool> descriptor_pools;
    uint32_t sets_left = 0;
    uint32_t descriptors_left = 0;
    std::unordered_map<DescriptorKey, vk::DescriptorSet, DescriptorKeyHash>
            descriptor_sets;

    vkw::BufferPackPtr staging;

    bool profiling = false;
    vk::UniqueQueryPool query_pool;
    uint32_t query_next = 0;
    uint32_t query_chunk_end = 0;
    double timestamp_period_ns = 1.0;
    std::vector<int32_t> query_labels;  // label id of each query pair
    std::vector<std::string> label_names;
    std::unordered_map<std::string, int32_t> label_ids;
    std::vector<RtTiming> totals;

    vk::Device device() const { return ctx->device.get(); }

    Buffer& buffer(RtBuffer handle) {
        CROSS3DGS_CHECK(handle.id >= 0 &&
                                handle.id < static_cast<int32_t>(buffers.size()),
                        "invalid runtime buffer handle");
        return buffers[static_cast<size_t>(handle.id)];
    }

    Kernel& kernel(RtKernel handle) {
        CROSS3DGS_CHECK(handle.id >= 0 &&
                                handle.id < static_cast<int32_t>(kernels.size()),
                        "invalid runtime kernel handle");
        return kernels[static_cast<size_t>(handle.id)];
    }

    void ensureOpen() {
        if (has_open) {
            return;
        }
        if (next_command == commands.size()) {
            const uint32_t grow = 64;
            const auto allocated = device().allocateCommandBuffers(
                    {pool.get(), vk::CommandBufferLevel::ePrimary, grow});
            commands.insert(commands.end(), allocated.begin(), allocated.end());
        }
        open = commands[next_command++];
        open.begin({vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
        has_open = true;
        query_chunk_end = query_next;  // forces a chunk reset on first use
    }

    // The barrier for an indirect read publishes the entire argument
    // buffer, including the other dispatch slots. Keep it visible until
    // something may have written it. Repeating a draw-indirect barrier
    // for every radix pass stalls the command processor.
    int32_t visible_args = -1;

    void invalidate(RtBuffer buffer) {
        if (buffer.id == visible_args) {
            visible_args = -1;
        }
    }

    void barrier(RtBuffer args = {}, bool transfer = false) {
        const bool indirect = args && args.id != visible_args;
        if (indirect) visible_args = args.id;
#if defined(VK_VERSION_1_4)
        if (ctx->vulkan14) {
            using Stage = vk::PipelineStageFlagBits2;
            using Access = vk::AccessFlagBits2;
            vk::MemoryBarrier2 memory;
            memory.srcStageMask = Stage::eComputeShader | Stage::eDrawIndirect |
                                  Stage::eAllTransfer;
            memory.srcAccessMask = Access::eShaderStorageWrite | Access::eTransferWrite;
            if (transfer) {
                memory.dstStageMask = Stage::eAllTransfer;
                memory.dstAccessMask = Access::eTransferRead | Access::eTransferWrite;
            } else {
                memory.dstStageMask = Stage::eComputeShader;
                memory.dstAccessMask = Access::eShaderStorageRead |
                                       Access::eShaderStorageWrite;
            }
            if (indirect) {
                memory.dstStageMask |= Stage::eDrawIndirect;
                memory.dstAccessMask |= Access::eIndirectCommandRead;
            }
            open.pipelineBarrier2(vk::DependencyInfo({}, 1, &memory));
            return;
        }
#else
        (void)transfer;
#endif
        auto dst_stages = vk::PipelineStageFlagBits::eComputeShader |
                          vk::PipelineStageFlagBits::eTransfer;
        auto dst_access = vk::AccessFlagBits::eShaderRead |
                          vk::AccessFlagBits::eShaderWrite |
                          vk::AccessFlagBits::eTransferRead |
                          vk::AccessFlagBits::eTransferWrite;
        if (indirect) {
            dst_stages |= vk::PipelineStageFlagBits::eDrawIndirect;
            dst_access |= vk::AccessFlagBits::eIndirectCommandRead;
        }
        const vk::MemoryBarrier memory(
                vk::AccessFlagBits::eShaderWrite |
                        vk::AccessFlagBits::eTransferWrite,
                dst_access);
        open.pipelineBarrier(
                vk::PipelineStageFlagBits::eComputeShader |
                        vk::PipelineStageFlagBits::eDrawIndirect |
                        vk::PipelineStageFlagBits::eTransfer,
                dst_stages, {}, memory, {}, {});
    }

    int32_t labelId(const std::string& label) {
        const auto found = label_ids.find(label);
        if (found != label_ids.end()) {
            return found->second;
        }
        const int32_t id = static_cast<int32_t>(label_names.size());
        label_names.push_back(label);
        label_ids.emplace(label, id);
        totals.push_back({label, 0.0, 0});
        return id;
    }

    // Returns the query index to write after the operation, or ~0u.
    uint32_t beginTimed(const std::string& label) {
        if (!profiling) {
            return ~0u;
        }
        if (query_next + 2 > query_chunk_end) {
            if (query_next + kQueryChunk > kQueryCapacity) {
                // The pool is exhausted: drain and restart from the front.
                submitOpen();
                waitIdle();
                collect();
                ensureOpen();
            }
            open.resetQueryPool(query_pool.get(), query_next, kQueryChunk);
            query_chunk_end = query_next + kQueryChunk;
        }
        const uint32_t first = query_next;
        query_next += 2;
        query_labels.push_back(labelId(label));
        open.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe,
                            query_pool.get(), first);
        return first + 1;
    }

    void endTimed(uint32_t query) {
        if (query != ~0u) {
            open.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe,
                                query_pool.get(), query);
        }
    }

    void submitOpen() {
        if (!has_open) {
            return;
        }
        open.end();
#if defined(VK_VERSION_1_4)
        if (ctx->vulkan14) {
            const vk::CommandBufferSubmitInfo command(open);
            vk::SubmitInfo2 submit;
            submit.commandBufferInfoCount = 1;
            submit.pCommandBufferInfos = &command;
            ctx->queue.submit2(submit, nullptr);
        } else
#endif
        {
            vk::SubmitInfo submit;
            submit.commandBufferCount = 1;
            submit.pCommandBuffers = &open;
            ctx->queue.submit(submit, nullptr);
        }
        has_open = false;
        pending = true;
    }

    void waitIdle() {
        if (pending) {
            ctx->queue.waitIdle();
            pending = false;
        }
        device().resetCommandPool(pool.get(), {});
        next_command = 0;
        visible_args = -1;
    }

    void collect() {
        if (query_next == 0) {
            return;
        }
        std::vector<uint64_t> stamps(query_next);
        const vk::Result result = device().getQueryPoolResults(
                query_pool.get(), 0, query_next,
                stamps.size() * sizeof(uint64_t), stamps.data(),
                sizeof(uint64_t),
                vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWait);
        if (result == vk::Result::eSuccess) {
            for (size_t i = 0; i < query_labels.size(); i++) {
                const uint64_t begin = stamps[2 * i];
                const uint64_t end = stamps[2 * i + 1];
                RtTiming& total = totals[static_cast<size_t>(query_labels[i])];
                const auto ticks = TimestampTicks(begin, end, ctx->timestamp_valid_bits);
                total.gpu_microseconds += static_cast<double>(ticks) *
                                          timestamp_period_ns * 1e-3;
                total.calls++;
            }
        }
        query_labels.clear();
        query_next = 0;
        query_chunk_end = 0;
    }

    vk::DescriptorSet descriptorSet(RtKernel handle,
                                    std::initializer_list<RtBuffer> bound) {
        Kernel& k = kernel(handle);
        CROSS3DGS_CHECK(bound.size() == k.binding_count,
                        "kernel '" + k.name + "' expects " +
                                std::to_string(k.binding_count) +
                                " buffers, got " +
                                std::to_string(bound.size()));
        DescriptorKey key;
        key.kernel = handle.id;
        key.buffers.fill(-1);
        size_t slot = 0;
        for (const RtBuffer& b : bound) {
            // Bindings have no read-only annotation in this API. Treat
            // every binding as a possible write, including on cache hits.
            invalidate(b);
            key.buffers[slot++] = b.id;
        }
        const auto found = descriptor_sets.find(key);
        if (found != descriptor_sets.end()) {
            return found->second;
        }
        const uint32_t descriptor_count = k.binding_count * k.pages;
        if (sets_left == 0 || descriptors_left < descriptor_count) {
            const uint32_t pool_sets = 256;
            const uint32_t pool_descriptors = pool_sets * kMaxBindings;
            const vk::DescriptorPoolSize size(
                    vk::DescriptorType::eStorageBuffer, pool_descriptors);
            descriptor_pools.push_back(device().createDescriptorPoolUnique(
                    {{}, pool_sets, 1, &size}));
            sets_left = pool_sets;
            descriptors_left = pool_descriptors;
        }
        const vk::DescriptorSetLayout layout = k.set_layout.get();
        const vk::DescriptorSet set = device().allocateDescriptorSets(
                {descriptor_pools.back().get(), 1, &layout})[0];
        sets_left--;
        descriptors_left -= descriptor_count;
        std::array<vk::DescriptorBufferInfo, kMaxBindings * kStoragePages> infos;
        std::array<vk::WriteDescriptorSet, kMaxBindings> writes;
        uint32_t binding = 0;
        for (const RtBuffer& b : bound) {
            const Buffer& data = buffer(b);
            auto* pages = &infos[binding * k.pages];
            if (k.pages == 1 || data.mode != RtBufferMode::Paged) {
                // A plain binding (e.g. the target stack) may span more
                // than one page on devices with a 256 or 512 MiB limit.
                CROSS3DGS_CHECK(data.bytes <= caps.max_storage_buffer_range,
                                "oversized buffer on a non-paged kernel");
                std::fill_n(pages, k.pages, vk::DescriptorBufferInfo(
                        data.pack->buf.get(), 0, VK_WHOLE_SIZE));
            } else {
                // Any statically sized array must be fully bound. Repeat
                // page zero for unused descriptors, including scalar bindings.
                for (uint32_t p = 0; p < k.pages; ++p) {
                    const uint64_t at = p * kPageBytes;
                    const uint64_t offset = at < data.bytes ? at : 0;
                    pages[p] = vk::DescriptorBufferInfo(data.pack->buf.get(), offset,
                            std::min(kPageBytes, data.bytes - offset));
                }
            }
            writes[binding] = vk::WriteDescriptorSet(
                    set, binding, 0, k.pages, vk::DescriptorType::eStorageBuffer,
                    nullptr, pages, nullptr);
            binding++;
        }
        device().updateDescriptorSets(binding, writes.data(), 0, nullptr);
        descriptor_sets.emplace(key, set);
        return set;
    }

    void bind(RtKernel handle, std::initializer_list<RtBuffer> bound,
              const void* push_constants, uint32_t push_constant_bytes) {
        Kernel& k = kernel(handle);
        CROSS3DGS_CHECK(push_constant_bytes == k.push_constant_bytes,
                        "kernel '" + k.name + "' expects " +
                                std::to_string(k.push_constant_bytes) +
                                " push-constant bytes, got " +
                                std::to_string(push_constant_bytes));
        const vk::DescriptorSet set = descriptorSet(handle, bound);
        open.bindPipeline(vk::PipelineBindPoint::eCompute, k.pipeline.get());
        open.bindDescriptorSets(vk::PipelineBindPoint::eCompute,
                                k.layout.get(), 0, 1, &set, 0, nullptr);
        if (push_constant_bytes != 0) {
            open.pushConstants(k.layout.get(),
                               vk::ShaderStageFlagBits::eCompute, 0,
                               push_constant_bytes, push_constants);
        }
    }
};

ComputeRuntime::ComputeRuntime(VkContextPtr context)
    : m_impl(std::make_unique<Impl>()) {
    Impl& impl = *m_impl;
    impl.ctx = context ? std::move(context) : CreateStreamingContext();
    impl.caps = CustomGpuProgram(impl.ctx).deviceCaps();
    impl.caps.f16_arithmetic = impl.ctx->float16_arithmetic;
    if (impl.ctx->forced_subgroup_size) {
        vk::PhysicalDeviceSubgroupSizeControlPropertiesEXT control;
        vk::PhysicalDeviceProperties2 properties;
        properties.pNext = &control;
        impl.ctx->physical_device.getProperties2(&properties);
        impl.caps.subgroup_size = impl.ctx->forced_subgroup_size;
        impl.caps.min_subgroup_size = control.minSubgroupSize;
        impl.caps.max_subgroup_size = control.maxSubgroupSize;
        impl.caps.subgroup_size_control = true;
    }
    impl.pool = impl.device().createCommandPoolUnique(
            {vk::CommandPoolCreateFlags(), impl.ctx->queue_family_idx});
    impl.timestamp_period_ns = static_cast<double>(
            impl.ctx->physical_device.getProperties().limits.timestampPeriod);
}

ComputeRuntime::~ComputeRuntime() {
    if (m_impl) {
        try {
            m_impl->submitOpen();
            m_impl->waitIdle();
        } catch (...) {
        }
    }
}

bool ComputeRuntime::supportsPagedStorage() const {
    // All bindings may be arrays, with no optional indexing extensions.
    const auto& limits = m_impl->ctx->limits;
    const auto descriptors = kMaxBindings * kStoragePages;
    return limits.maxStorageBufferRange >= kPageBytes &&
           limits.maxPerStageDescriptorStorageBuffers >= descriptors &&
           limits.maxDescriptorSetStorageBuffers >= descriptors &&
           limits.maxPerStageResources >= descriptors;
}

RtBuffer ComputeRuntime::createBuffer(const std::string& name, uint64_t bytes,
                                      RtBufferMode mode) {
    Impl& impl = *m_impl;
    CROSS3DGS_CHECK(bytes > 0, "buffer '" + name + "' has zero size");
    const uint64_t rounded = (bytes + 15ull) & ~15ull;
    const bool pages = mode == RtBufferMode::Paged;
    CROSS3DGS_CHECK(!pages || supportsPagedStorage(), "storage buffer paging not enabled");
    const uint64_t limit = pages ? kMaxPagedBytes
                                 : impl.caps.max_storage_buffer_range;
    CROSS3DGS_CHECK(rounded >= bytes && rounded <= limit,
                    "buffer '" + name + "' (" + std::to_string(rounded) +
                            " bytes) exceeds storage buffer range");
    Impl::Buffer buffer;
    buffer.name = name;
    buffer.bytes = rounded;
    buffer.mode = mode;
    buffer.pack = vkw::CreateBufferPack(
            impl.ctx->physical_device, impl.ctx->device, rounded,
            vk::BufferUsageFlagBits::eStorageBuffer |
                    vk::BufferUsageFlagBits::eIndirectBuffer |
                    vk::BufferUsageFlagBits::eTransferSrc |
                    vk::BufferUsageFlagBits::eTransferDst,
            mode == RtBufferMode::Upload
                    ? vkw::HOST_VISIB_COHER_PROPS
                    : vk::MemoryPropertyFlags(vk::MemoryPropertyFlagBits::eDeviceLocal));
    impl.allocated_bytes += rounded;
    impl.buffers.push_back(std::move(buffer));
    RtBuffer handle;
    handle.id = static_cast<int32_t>(impl.buffers.size()) - 1;
    handle.bytes = rounded;
    fill(handle, 0);
    return handle;
}

void ComputeRuntime::upload(RtBuffer buffer, const void* data, uint64_t bytes,
                            uint64_t offset) {
    Impl& impl = *m_impl;
    Impl::Buffer& target = impl.buffer(buffer);
    CROSS3DGS_CHECK(offset + bytes <= target.bytes,
                    "upload exceeds buffer '" + target.name + "'");
    wait();
    if (target.mode == RtBufferMode::Upload) {
        const auto memory = target.pack->dev_mem_pack->dev_mem.get();
        auto* dest = static_cast<uint8_t*>(impl.device().mapMemory(memory, 0, VK_WHOLE_SIZE));
        std::memcpy(dest + offset, data, bytes);
        impl.device().unmapMemory(memory);
        return;
    }
    if (!impl.staging) {
        impl.staging = vkw::CreateBufferPack(
                impl.ctx->physical_device, impl.ctx->device, kStagingBytes,
                vk::BufferUsageFlagBits::eTransferSrc |
                        vk::BufferUsageFlagBits::eTransferDst,
                vkw::HOST_VISIB_COHER_PROPS);
    }
    const auto* source = static_cast<const uint8_t*>(data);
    for (uint64_t done = 0; done < bytes;) {
        const uint64_t chunk = std::min(kStagingBytes, bytes - done);
        vkw::SendToDevice(impl.ctx->device, impl.staging, source + done, chunk);
        RunOneShot(*impl.ctx, [&](const vk::UniqueCommandBuffer& cmd) {
            cmd->copyBuffer(impl.staging->buf.get(), target.pack->buf.get(),
                            vk::BufferCopy(0, offset + done, chunk));
        });
        done += chunk;
    }
}

void ComputeRuntime::download(RtBuffer buffer, void* data, uint64_t bytes,
                              uint64_t offset) {
    Impl& impl = *m_impl;
    Impl::Buffer& source = impl.buffer(buffer);
    CROSS3DGS_CHECK(offset + bytes <= source.bytes,
                    "download exceeds buffer '" + source.name + "'");
    wait();
    if (!impl.staging) {
        impl.staging = vkw::CreateBufferPack(
                impl.ctx->physical_device, impl.ctx->device, kStagingBytes,
                vk::BufferUsageFlagBits::eTransferSrc |
                        vk::BufferUsageFlagBits::eTransferDst,
                vkw::HOST_VISIB_COHER_PROPS);
    }
    auto* target = static_cast<uint8_t*>(data);
    for (uint64_t done = 0; done < bytes;) {
        const uint64_t chunk = std::min(kStagingBytes, bytes - done);
        RunOneShot(*impl.ctx, [&](const vk::UniqueCommandBuffer& cmd) {
            cmd->copyBuffer(source.pack->buf.get(), impl.staging->buf.get(),
                            vk::BufferCopy(offset + done, 0, chunk));
        });
        vkw::RecvFromDevice(impl.ctx->device, impl.staging, target + done,
                            chunk);
        done += chunk;
    }
}

bool ComputeRuntime::supportsMatrix16x8() const {
    return m_impl->ctx->matrix_16x8;
}

bool ComputeRuntime::usesVulkan14() const {
    return m_impl->ctx->vulkan14;
}

bool ComputeRuntime::supportsPipelineRobustness() const {
    return m_impl->ctx->pipeline_robustness;
}

RtKernel ComputeRuntime::createKernel(const std::string& name,
                                      const std::string& glsl,
                                      uint32_t binding_count,
                                      uint32_t push_constant_bytes,
                                      bool require_full_subgroups,
                                      RtShaderOptions options) {
    Impl& impl = *m_impl;
    CROSS3DGS_CHECK(binding_count <= kMaxBindings,
                    "kernel '" + name + "' has too many bindings");
    CROSS3DGS_CHECK(push_constant_bytes <= kMaxPushConstantBytes &&
                            push_constant_bytes % 4 == 0,
                    "kernel '" + name + "' has an invalid push-constant size");
    Impl::Kernel kernel;
    kernel.name = name;
    kernel.binding_count = binding_count;
    CROSS3DGS_CHECK(!options.paged_storage || supportsPagedStorage(),
                    "storage buffer paging not enabled");
    kernel.pages = options.paged_storage ? kStoragePages : 1;
    kernel.push_constant_bytes = push_constant_bytes;
    try {
        kernel.shader = CompileComputeShader(*impl.ctx, glsl, options);
    } catch (const std::exception& error) {
        throw std::runtime_error("kernel '" + name +
                                 "' failed to compile: " + error.what());
    }
    std::vector<vk::DescriptorSetLayoutBinding> bindings;
    for (uint32_t i = 0; i < binding_count; i++) {
        bindings.emplace_back(i, vk::DescriptorType::eStorageBuffer, kernel.pages,
                              vk::ShaderStageFlagBits::eCompute);
    }
    kernel.set_layout = impl.device().createDescriptorSetLayoutUnique(
            {{}, static_cast<uint32_t>(bindings.size()), bindings.data()});
    const vk::DescriptorSetLayout set_layout = kernel.set_layout.get();
    const vk::PushConstantRange range(vk::ShaderStageFlagBits::eCompute, 0,
                                      push_constant_bytes);
    kernel.layout = impl.device().createPipelineLayoutUnique(
            {{}, 1, &set_layout, push_constant_bytes != 0 ? 1u : 0u,
             push_constant_bytes != 0 ? &range : nullptr});
    vk::ComputePipelineCreateInfo pipeline_ci{
            vk::PipelineCreateFlags(),
            {vk::PipelineShaderStageCreateFlags(),
             vk::ShaderStageFlagBits::eCompute,
             kernel.shader->shader_module.get(), "main"},
            kernel.layout.get()};
    vk::PipelineShaderStageRequiredSubgroupSizeCreateInfoEXT subgroup_ci;
    if (require_full_subgroups) {
        CROSS3DGS_CHECK(supportsMatrix16x8(), "full subgroups not enabled");
        pipeline_ci.stage.flags |=
                vk::PipelineShaderStageCreateFlagBits::eRequireFullSubgroupsEXT;
    }
    if (options.subgroup_size != 0) {
        const uint32_t width = options.subgroup_size;
        CROSS3DGS_CHECK(impl.ctx->forced_subgroup_size && (width & (width - 1)) == 0 &&
                                width >= impl.caps.min_subgroup_size &&
                                width <= impl.caps.max_subgroup_size,
                        "unsupported subgroup size for '" + name + "'");
        subgroup_ci.requiredSubgroupSize = width;
        pipeline_ci.stage.pNext = &subgroup_ci;
    } else if (impl.ctx->forced_subgroup_size != 0) {
        subgroup_ci.requiredSubgroupSize = impl.ctx->forced_subgroup_size;
        pipeline_ci.stage.pNext = &subgroup_ci;
    }
#if defined(VK_VERSION_1_4)
    vk::PipelineRobustnessCreateInfo robustness;
    if (options.storage_bounds_checked && supportsPipelineRobustness()) {
        robustness.storageBuffers = vk::PipelineRobustnessBufferBehavior::eDisabled;
        pipeline_ci.pNext = &robustness;
    }
#endif
    auto created = [&] {
        try {
            return impl.device().createComputePipelineUnique(nullptr, pipeline_ci);
        } catch (const std::exception& e) {
            throw std::runtime_error("kernel '" + name +
                                     "' pipeline creation failed: " + e.what());
        }
    }();
    if (created.result != vk::Result::eSuccess) {
        throw std::runtime_error("kernel '" + name +
                                 "' pipeline creation failed");
    }
    kernel.pipeline = std::move(created.value);
    impl.kernels.push_back(std::move(kernel));
    RtKernel handle;
    handle.id = static_cast<int32_t>(impl.kernels.size()) - 1;
    return handle;
}

void ComputeRuntime::dispatch(RtKernel kernel,
                              std::initializer_list<RtBuffer> buffers,
                              const void* push_constants,
                              uint32_t push_constant_bytes, uint32_t groups_x,
                              uint32_t groups_y, uint32_t groups_z) {
    Impl& impl = *m_impl;
    if (groups_x == 0 || groups_y == 0 || groups_z == 0) {
        return;
    }
    impl.ensureOpen();
    impl.barrier();
    const uint32_t query = impl.beginTimed(impl.kernel(kernel).name);
    impl.bind(kernel, buffers, push_constants, push_constant_bytes);
    impl.open.dispatch(groups_x, groups_y, groups_z);
    impl.endTimed(query);
}

void ComputeRuntime::dispatchIndirect(RtKernel kernel,
                                      std::initializer_list<RtBuffer> buffers,
                                      const void* push_constants,
                                      uint32_t push_constant_bytes,
                                      RtBuffer args, uint64_t offset_bytes) {
    Impl& impl = *m_impl;
    impl.ensureOpen();
    impl.barrier(args);
    const uint32_t query = impl.beginTimed(impl.kernel(kernel).name);
    impl.bind(kernel, buffers, push_constants, push_constant_bytes);
    impl.open.dispatchIndirect(impl.buffer(args).pack->buf.get(),
                               offset_bytes);
    impl.endTimed(query);
}

void ComputeRuntime::fill(RtBuffer buffer, uint32_t value, uint64_t offset,
                          uint64_t bytes) {
    Impl& impl = *m_impl;
    Impl::Buffer& target = impl.buffer(buffer);
    if (bytes == ~0ull) {
        bytes = target.bytes - offset;
    }
    bytes = (bytes + 3ull) & ~3ull;
    CROSS3DGS_CHECK(offset % 4 == 0 && offset + bytes <= target.bytes,
                    "fill exceeds buffer '" + target.name + "'");
    if (bytes == 0) {
        return;
    }
    impl.ensureOpen();
    impl.barrier({}, true);
    impl.invalidate(buffer);
    const uint32_t query = impl.beginTimed("fill:" + target.name);
    impl.open.fillBuffer(target.pack->buf.get(), offset, bytes, value);
    impl.endTimed(query);
}

void ComputeRuntime::copy(RtBuffer src, RtBuffer dst, uint64_t bytes,
                          uint64_t src_offset, uint64_t dst_offset) {
    Impl& impl = *m_impl;
    Impl::Buffer& source = impl.buffer(src);
    Impl::Buffer& target = impl.buffer(dst);
    CROSS3DGS_CHECK(src_offset + bytes <= source.bytes &&
                            dst_offset + bytes <= target.bytes,
                    "copy exceeds buffer bounds");
    if (bytes == 0) {
        return;
    }
    impl.ensureOpen();
    impl.barrier({}, true);
    impl.invalidate(dst);
    const uint32_t query = impl.beginTimed("copy:" + target.name);
    impl.open.copyBuffer(source.pack->buf.get(), target.pack->buf.get(),
                         vk::BufferCopy(src_offset, dst_offset, bytes));
    impl.endTimed(query);
}

void ComputeRuntime::flush() {
    m_impl->submitOpen();
}

void ComputeRuntime::wait() {
    Impl& impl = *m_impl;
    impl.submitOpen();
    impl.waitIdle();
    if (impl.profiling) {
        impl.collect();
    }
}

void ComputeRuntime::setProfiling(bool enabled) {
    wait();
    // Leave ordinary training independent of counter support and cost.
    if (enabled && !m_impl->query_pool) {
        CROSS3DGS_CHECK(m_impl->ctx->timestamp_valid_bits != 0,
                        "the compute queue does not support GPU timestamps");
        m_impl->query_pool = m_impl->device().createQueryPoolUnique(
                {{}, vk::QueryType::eTimestamp, kQueryCapacity});
    }
    m_impl->profiling = enabled;
}

std::vector<RtTiming> ComputeRuntime::takeTimings() {
    wait();
    std::vector<RtTiming> result = m_impl->totals;
    for (RtTiming& total : m_impl->totals) {
        total.gpu_microseconds = 0.0;
        total.calls = 0;
    }
    return result;
}

const DeviceCaps& ComputeRuntime::deviceCaps() const {
    return m_impl->caps;
}

uint64_t ComputeRuntime::allocatedBytes() const {
    return m_impl->allocated_bytes;
}

VkContextPtr ComputeRuntime::context() const {
    return m_impl->ctx;
}

}  // namespace cross3dgs::gpu
