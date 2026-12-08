// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include <fmt/format.h>

#include "common/cityhash.h"
#include "common/common_types.h"
#include "common/logging.h"
#include "common/thread_worker.h"
#include "video_core/renderer_vulkan/library_binaries.h"
#include "video_core/renderer_vulkan/pre_raster_log.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan::AmdBuildBench {

/// EDEN_NX2_AMD_BUILD_BENCH=<count>: the first <count> graphics pipelines a session builds are
/// also compiled, one at a time and without any pipeline cache, as a whole optimized pipeline, as
/// a whole unoptimized one, and as graphics pipeline libraries joined by a fast link and by a
/// link-time-optimized link, and each step is timed into the log. It measures which way of
/// building takes a new pipeline off the draw's critical path on the device at hand.
inline u32 Limit() {
    static const u32 limit = [] {
        const char* value = std::getenv("EDEN_NX2_AMD_BUILD_BENCH");
        return value ? static_cast<u32>(std::strtoul(value, nullptr, 10)) : 0U;
    }();
    return limit;
}

inline bool Enabled() {
    return Limit() != 0;
}

namespace Detail {

/// Milliseconds a create call took, or -1 when it failed. The pipeline is destroyed unless kept.
inline double Timed(const vk::DeviceDispatch& dld, VkDevice device,
                    const VkGraphicsPipelineCreateInfo& ci, VkPipeline* kept = nullptr,
                    VkPipelineCache cache = VK_NULL_HANDLE) {
    VkPipeline pipeline = VK_NULL_HANDLE;
    const auto begin = std::chrono::steady_clock::now();
    // EDEN_NX2_LIBRARY_BINARIES: shader libraries through our own binaries (else the plain call)
    const VkResult result = LibraryBinaries::Create(dld, device, ci, cache, &pipeline);
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin)
            .count();
    PreRasterLog::Log(ci, result == VK_SUCCESS ? ms : -1.0, "timed");
    if (result != VK_SUCCESS) {
        if (pipeline != VK_NULL_HANDLE) {
            dld.vkDestroyPipeline(device, pipeline, nullptr);
        }
        return -1.0;
    }
    if (kept != nullptr) {
        *kept = pipeline;
    } else {
        dld.vkDestroyPipeline(device, pipeline, nullptr);
    }
    return ms;
}

inline bool IsPreRasterStage(VkShaderStageFlagBits stage) {
    return stage != VK_SHADER_STAGE_FRAGMENT_BIT;
}

/// Each present stage as `s<i>:<guest program hash>=<SPIR-V CityHash64>`, where stage `i - 1`
/// of `spirv` belongs to guest program `stage_hashes[i]`.
inline std::string SpirvPairs(std::span<const u64> stage_hashes,
                              std::span<const std::vector<u32>> spirv) {
    std::string listed;
    for (size_t stage = 0; stage < spirv.size() && stage + 1 < stage_hashes.size(); ++stage) {
        if (spirv[stage].empty() && stage_hashes[stage + 1] == 0) {
            continue;
        }
        const u64 code = spirv[stage].empty()
                             ? 0
                             : Common::CityHash64(
                                   reinterpret_cast<const char*>(spirv[stage].data()),
                                   spirv[stage].size() * sizeof(u32));
        listed += fmt::format("{}s{}:{:016x}={:016x}", listed.empty() ? "" : ",", stage + 1,
                              stage_hashes[stage + 1], code);
    }
    return listed;
}

} // namespace Detail

/// Compiles `whole` in every variant and logs the times. Serialized, so no build competes with
/// another inside the driver; the session's own build of the pipeline follows as usual.
inline void Run(const Device& device, const VkGraphicsPipelineCreateInfo& whole, u64 hash,
                std::span<const u64> stage_hashes, std::span<const std::vector<u32>> spirv,
                bool is_mesh) {
    static std::atomic<u32> taken{};
    const u32 number = taken.fetch_add(1, std::memory_order_relaxed);
    if (number >= Limit()) {
        // Past the timed ones, every pipeline's stages are still listed: which shader stages
        // the session's pipelines hold.
        std::string listed;
        for (const u64 stage_hash : stage_hashes) {
            if (stage_hash != 0) {
                listed += fmt::format("{}{:016x}", listed.empty() ? "" : ",", stage_hash);
            }
        }
        LOG_INFO(Render_Vulkan,
                 "AMD build bench census pipeline={:016x} mesh={} hashes={} spirv={}", hash,
                 is_mesh, listed, Detail::SpirvPairs(stage_hashes, spirv));
        return;
    }
    static std::mutex serial;
    std::scoped_lock lock{serial};

    const vk::DeviceDispatch& dld = device.GetDispatchLoader();
    const VkDevice handle = *device.GetLogical();

    // A whole pipeline, optimized as the session builds it, and unoptimized
    const double full = Detail::Timed(dld, handle, whole);
    VkGraphicsPipelineCreateInfo unoptimized_ci = whole;
    unoptimized_ci.flags |= VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT;
    const double unoptimized = Detail::Timed(dld, handle, unoptimized_ci);

    // Graphics pipeline libraries, kept for both links
    std::array<double, 4> library_ms{-2.0, -2.0, -2.0, -2.0};
    double fast_link = -2.0;
    double lto_link = -2.0;
    // Rasterizer discard set statically where it is dynamic state (EDS2) does not bind the
    // library: as in fast_graphics_pipeline.h, the library is built with discard off.
    bool discard_dynamic = false;
    if (whole.pDynamicState != nullptr) {
        for (u32 i = 0; i < whole.pDynamicState->dynamicStateCount; ++i) {
            if (whole.pDynamicState->pDynamicStates[i] ==
                VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE) {
                discard_dynamic = true;
            }
        }
    }
    const bool gpl = device.IsExtGraphicsPipelineLibraryEnabled() &&
                     whole.pRasterizationState != nullptr &&
                     (whole.pRasterizationState->rasterizerDiscardEnable == VK_FALSE ||
                      discard_dynamic);
    if (gpl) {
        VkPipelineRasterizationStateCreateInfo rasterization = *whole.pRasterizationState;
        rasterization.rasterizerDiscardEnable = VK_FALSE;
        std::array<VkPipelineShaderStageCreateInfo, 6> pre_raster_stages{};
        u32 pre_raster_count = 0;
        const VkPipelineShaderStageCreateInfo* fragment_stage = nullptr;
        for (u32 i = 0; i < whole.stageCount; ++i) {
            if (Detail::IsPreRasterStage(whole.pStages[i].stage)) {
                pre_raster_stages[pre_raster_count++] = whole.pStages[i];
            } else {
                fragment_stage = &whole.pStages[i];
            }
        }
        std::array<VkPipeline, 4> libraries{};
        const auto build_library = [&](size_t slot, VkGraphicsPipelineLibraryFlagsEXT subset,
                                       const VkGraphicsPipelineCreateInfo& base) {
            const VkGraphicsPipelineLibraryCreateInfoEXT library_ci{
                .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
                .pNext = nullptr,
                .flags = subset,
            };
            VkGraphicsPipelineCreateInfo ci = base;
            ci.pNext = &library_ci;
            ci.flags = whole.flags | VK_PIPELINE_CREATE_LIBRARY_BIT_KHR |
                       VK_PIPELINE_CREATE_RETAIN_LINK_TIME_OPTIMIZATION_INFO_BIT_EXT;
            ci.pDynamicState = whole.pDynamicState;
            library_ms[slot] = Detail::Timed(dld, handle, ci, &libraries[slot]);
        };
        if (!is_mesh) {
            build_library(0, VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT,
                          {
                              .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                              .pVertexInputState = whole.pVertexInputState,
                              .pInputAssemblyState = whole.pInputAssemblyState,
                          });
        }
        build_library(1, VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT,
                      {
                          .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                          .stageCount = pre_raster_count,
                          .pStages = pre_raster_stages.data(),
                          .pTessellationState = whole.pTessellationState,
                          .pViewportState = whole.pViewportState,
                          .pRasterizationState = &rasterization,
                          .layout = whole.layout,
                          .renderPass = whole.renderPass,
                          .subpass = whole.subpass,
                      });
        build_library(2, VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT,
                      {
                          .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                          .stageCount = fragment_stage ? 1U : 0U,
                          .pStages = fragment_stage,
                          .pMultisampleState = whole.pMultisampleState,
                          .pDepthStencilState = whole.pDepthStencilState,
                          .layout = whole.layout,
                          .renderPass = whole.renderPass,
                          .subpass = whole.subpass,
                      });
        build_library(3, VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT,
                      {
                          .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                          .pMultisampleState = whole.pMultisampleState,
                          .pColorBlendState = whole.pColorBlendState,
                          .renderPass = whole.renderPass,
                          .subpass = whole.subpass,
                      });
        std::array<VkPipeline, 4> linkable{};
        u32 linkable_count = 0;
        bool complete = true;
        for (size_t slot = 0; slot < libraries.size(); ++slot) {
            if (slot == 0 && is_mesh) {
                continue;
            }
            if (libraries[slot] == VK_NULL_HANDLE) {
                complete = false;
                continue;
            }
            linkable[linkable_count++] = libraries[slot];
        }
        if (complete) {
            const VkPipelineLibraryCreateInfoKHR link_ci{
                .sType = VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR,
                .pNext = nullptr,
                .libraryCount = linkable_count,
                .pLibraries = linkable.data(),
            };
            VkGraphicsPipelineCreateInfo link{
                .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                .pNext = &link_ci,
                .flags = whole.flags,
                .layout = whole.layout,
                .renderPass = whole.renderPass,
                .subpass = whole.subpass,
            };
            fast_link = Detail::Timed(dld, handle, link);
            link.flags |= VK_PIPELINE_CREATE_LINK_TIME_OPTIMIZATION_BIT_EXT;
            lto_link = Detail::Timed(dld, handle, link);
        }
        for (const VkPipeline library : libraries) {
            if (library != VK_NULL_HANDLE) {
                dld.vkDestroyPipeline(handle, library, nullptr);
            }
        }
    }

    std::string hashes;
    for (const u64 stage_hash : stage_hashes) {
        if (stage_hash != 0) {
            hashes += fmt::format("{}{:016x}", hashes.empty() ? "" : ",", stage_hash);
        }
    }
    LOG_INFO(Render_Vulkan,
             "AMD build bench #{} pipeline={:016x} mesh={} stages={} full={:.2f} unopt={:.2f} "
             "vi={:.2f} pre={:.2f} frag={:.2f} out={:.2f} fast={:.2f} lto={:.2f} hashes={} "
             "spirv={}",
             number, hash, is_mesh, whole.stageCount, full, unoptimized, library_ms[0],
             library_ms[1], library_ms[2], library_ms[3], fast_link, lto_link, hashes,
             Detail::SpirvPairs(stage_hashes, spirv));
}

} // namespace Vulkan::AmdBuildBench

namespace Vulkan::PrecompileBuild {

/// EDEN_NX2_GRAPHICS_PRECOMPILE: how GraphicsPipeline::MakePipeline builds a pipeline on a thread
/// that set t_override (the precompile's and the measurement's builds). Without the emulator's
/// pipeline binaries, and without a VkPipelineCache unless Override::cache names one, so only the
/// driver's own caches act.
enum class Mode : u8 {
    Full,      ///< The whole pipeline, then destroyed
    Libraries, ///< Pre-rasterization and fragment shader libraries (GPL), then destroyed
    Measure,   ///< The whole pipeline, timed, then destroyed
    FastLink,  ///< Measure: the four GPL libraries and a fast link (no link-time optimization)
    Binary,    ///< Measure: the session's path, PipelineBinaries::CreateGraphicsPipeline, timed
};

/// EDEN_NX2_PRECOMPILE_MEASURE: where one measured record's time goes, in nanoseconds, summed over
/// the record's stages and calls. Set by the measuring thread alone; null everywhere else.
struct Times {
    u64 read_envs{};     ///< The record's environments read (ReadGraphicsEnvs)
    u64 translate{};     ///< Maxwell -> IR: TranslateProgram (CFG, IR passes), MergeDualVertexPrograms
    u64 emit{};          ///< SPIR-V emission (EmitStageSpirv)
    u64 ctor{};          ///< GraphicsPipeline constructor: layouts, update template, allocator
    u64 modules{};       ///< vkCreateShaderModule (BuildGuestShader)
    u64 render_pass{};   ///< RenderPassCache::Get and Validate
    u64 make_pipeline{}; ///< GraphicsPipeline::MakePipeline, driver calls included
    u64 driver{};        ///< vkCreateGraphicsPipelines calls: the driver alone
    u64 keep{};          ///< After the build: SPIR-V compressed for kept_spirv, modules released
    u64 destroy{};       ///< The GraphicsPipeline object destroyed
};
inline thread_local Times* t_times{};

inline u64 MsToNs(double ms) {
    return ms > 0.0 ? static_cast<u64>(ms * 1'000'000.0) : 0;
}

/// Adds the time from construction to destruction to one member of t_times, when it is set.
class ScopedTime {
public:
    explicit ScopedTime(u64 Times::*member_) : times{t_times}, member{member_} {
        if (times != nullptr) {
            begin = std::chrono::steady_clock::now();
        }
    }
    ~ScopedTime() {
        if (times != nullptr) {
            times->*member += static_cast<u64>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - begin)
                    .count());
        }
    }
    ScopedTime(const ScopedTime&) = delete;
    ScopedTime& operator=(const ScopedTime&) = delete;

private:
    Times* times;
    u64 Times::*member;
    std::chrono::steady_clock::time_point begin{};
};

struct Override {
    Mode mode{Mode::Full};
    bool build_pre_raster{true}; ///< Libraries: build the pre-rasterization library
    bool build_fragment{true};   ///< Libraries: build the fragment shader library
    /// Libraries: with VK_PIPELINE_CREATE_RETAIN_LINK_TIME_OPTIMIZATION_INFO_BIT_EXT (round 6);
    /// off, the flags are those of BuildFastLinkedGraphicsPipeline.
    bool retain_lto{true};
    VkPipelineCache cache{VK_NULL_HANDLE};    ///< Given to every driver call
    Common::ThreadWorker* fragment_workers{}; ///< FastLink: the fragment library's worker
    double ms{-2.0};             ///< Time of the driver calls; -1 when one failed
    std::array<u64, 5> spirv{};  ///< CityHash64 of each stage's SPIR-V (0: none)
    bool ran{};
    /// FastLink: vertex input, pre-rasterization, fragment, fragment output libraries and the
    /// link, ms (-2: not built)
    std::array<double, 5> parts{-2.0, -2.0, -2.0, -2.0, -2.0};
    double serial_ms{-2.0}; ///< FastLink: the five calls one after another
    bool real_path{};       ///< FastLink: BuildFastLinkedGraphicsPipeline itself
    int binary_result{-1};  ///< Binary: 0 compiled, 1 from a stored binary, 2 stored one rejected
    u64 output_combo{};     ///< Render pass, samples and blend attachments as given to the driver
    std::string output_text; ///< Samples and blend attachments as given to the driver
};

inline thread_local Override* t_override{};

/// Marks the override run and keeps the SPIR-V hashes and the fragment output interface.
inline void Describe(const VkGraphicsPipelineCreateInfo& whole,
                     std::span<const std::vector<u32>> spirv, Override& o) {
    o.ran = true;
    for (size_t stage = 0; stage < spirv.size() && stage < o.spirv.size(); ++stage) {
        o.spirv[stage] = spirv[stage].empty()
                             ? 0
                             : Common::CityHash64(
                                   reinterpret_cast<const char*>(spirv[stage].data()),
                                   spirv[stage].size() * sizeof(u32));
    }
    std::string text;
    if (const VkPipelineMultisampleStateCreateInfo* ms = whole.pMultisampleState) {
        text += fmt::format("samples={} shading={} a2c={} a2o={}",
                            static_cast<u32>(ms->rasterizationSamples), ms->sampleShadingEnable,
                            ms->alphaToCoverageEnable, ms->alphaToOneEnable);
    }
    if (const VkPipelineColorBlendStateCreateInfo* cb = whole.pColorBlendState) {
        text += fmt::format(" logic={}:{}", cb->logicOpEnable, static_cast<u32>(cb->logicOp));
        for (u32 i = 0; i < cb->attachmentCount; ++i) {
            const VkPipelineColorBlendAttachmentState& a = cb->pAttachments[i];
            if (a.blendEnable) {
                text += fmt::format(" a{}=blend({},{},{}/{},{},{})m{:x}", i,
                                    static_cast<u32>(a.srcColorBlendFactor),
                                    static_cast<u32>(a.dstColorBlendFactor),
                                    static_cast<u32>(a.colorBlendOp),
                                    static_cast<u32>(a.srcAlphaBlendFactor),
                                    static_cast<u32>(a.dstAlphaBlendFactor),
                                    static_cast<u32>(a.alphaBlendOp), a.colorWriteMask);
            } else {
                text += fmt::format(" a{}=off m{:x}", i, a.colorWriteMask);
            }
        }
    }
    o.output_text = text;
    o.output_combo = Common::CityHash64(text.data(), text.size()) ^
                     (reinterpret_cast<u64>(whole.renderPass) * 0x9e3779b97f4a7c15ULL);
}

/// FastLink without BuildFastLinkedGraphicsPipeline (mesh, or more than a vertex and a fragment
/// stage): the same four libraries and link, one call after another. o.ms is the critical path a
/// parallel fragment library gives: vertex input + max(pre-rasterization, fragment) + output +
/// link.
inline void RunFastLinkSerial(const Device& device, const VkGraphicsPipelineCreateInfo& whole,
                              bool is_mesh, Override& o) {
    const vk::DeviceDispatch& dld = device.GetDispatchLoader();
    const VkDevice handle = *device.GetLogical();
    VkPipelineRasterizationStateCreateInfo rasterization = *whole.pRasterizationState;
    rasterization.rasterizerDiscardEnable = VK_FALSE;
    std::array<VkPipelineShaderStageCreateInfo, 6> pre_raster_stages{};
    u32 pre_raster_count = 0;
    const VkPipelineShaderStageCreateInfo* fragment_stage = nullptr;
    for (u32 i = 0; i < whole.stageCount; ++i) {
        if (AmdBuildBench::Detail::IsPreRasterStage(whole.pStages[i].stage)) {
            pre_raster_stages[pre_raster_count++] = whole.pStages[i];
        } else {
            fragment_stage = &whole.pStages[i];
        }
    }
    std::array<VkPipeline, 4> libraries{};
    bool failed = false;
    const auto build_library = [&](size_t slot, VkGraphicsPipelineLibraryFlagsEXT subset,
                                   const VkGraphicsPipelineCreateInfo& base) {
        const VkGraphicsPipelineLibraryCreateInfoEXT library_ci{
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
            .pNext = nullptr,
            .flags = subset,
        };
        VkGraphicsPipelineCreateInfo ci = base;
        ci.pNext = &library_ci;
        ci.flags = whole.flags | VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
        ci.pDynamicState = whole.pDynamicState;
        o.parts[slot] = AmdBuildBench::Detail::Timed(dld, handle, ci, &libraries[slot], o.cache);
        failed |= o.parts[slot] < 0.0;
    };
    if (!is_mesh) {
        build_library(0, VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT,
                      {
                          .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                          .pVertexInputState = whole.pVertexInputState,
                          .pInputAssemblyState = whole.pInputAssemblyState,
                      });
    }
    build_library(1, VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT,
                  {
                      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                      .stageCount = pre_raster_count,
                      .pStages = pre_raster_stages.data(),
                      .pTessellationState = whole.pTessellationState,
                      .pViewportState = whole.pViewportState,
                      .pRasterizationState = &rasterization,
                      .layout = whole.layout,
                      .renderPass = whole.renderPass,
                      .subpass = whole.subpass,
                  });
    build_library(2, VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT,
                  {
                      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                      .stageCount = fragment_stage ? 1U : 0U,
                      .pStages = fragment_stage,
                      .pMultisampleState = whole.pMultisampleState,
                      .pDepthStencilState = whole.pDepthStencilState,
                      .layout = whole.layout,
                      .renderPass = whole.renderPass,
                      .subpass = whole.subpass,
                  });
    build_library(3, VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT,
                  {
                      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                      .pMultisampleState = whole.pMultisampleState,
                      .pColorBlendState = whole.pColorBlendState,
                      .renderPass = whole.renderPass,
                      .subpass = whole.subpass,
                  });
    if (!failed) {
        std::array<VkPipeline, 4> linkable{};
        u32 linkable_count = 0;
        for (size_t slot = 0; slot < libraries.size(); ++slot) {
            if (libraries[slot] != VK_NULL_HANDLE) {
                linkable[linkable_count++] = libraries[slot];
            }
        }
        const VkPipelineLibraryCreateInfoKHR link_ci{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR,
            .pNext = nullptr,
            .libraryCount = linkable_count,
            .pLibraries = linkable.data(),
        };
        const VkGraphicsPipelineCreateInfo link{
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            .pNext = &link_ci,
            .flags = whole.flags,
            .layout = whole.layout,
            .renderPass = whole.renderPass,
            .subpass = whole.subpass,
        };
        o.parts[4] = AmdBuildBench::Detail::Timed(dld, handle, link, nullptr, o.cache);
        failed |= o.parts[4] < 0.0;
    }
    for (const VkPipeline library : libraries) {
        if (library != VK_NULL_HANDLE) {
            dld.vkDestroyPipeline(handle, library, nullptr);
        }
    }
    const auto part = [&o](size_t slot) { return o.parts[slot] > 0.0 ? o.parts[slot] : 0.0; };
    o.serial_ms = part(0) + part(1) + part(2) + part(3) + part(4);
    o.ms = failed ? -1.0 : part(0) + (std::max)(part(1), part(2)) + part(3) + part(4);
    if (t_times != nullptr) {
        t_times->driver += MsToNs(o.serial_ms);
    }
}

/// Builds `whole` as `o.mode` says.
inline void Run(const Device& device, const VkGraphicsPipelineCreateInfo& whole, bool is_mesh,
                std::span<const std::vector<u32>> spirv, Override& o) {
    Describe(whole, spirv, o);
    const vk::DeviceDispatch& dld = device.GetDispatchLoader();
    const VkDevice handle = *device.GetLogical();
    const bool gpl = device.IsExtGraphicsPipelineLibraryEnabled() &&
                     whole.pRasterizationState != nullptr;
    if (o.mode == Mode::FastLink && gpl) {
        RunFastLinkSerial(device, whole, is_mesh, o);
        return;
    }
    if (o.mode != Mode::Libraries || !gpl) {
        o.ms = AmdBuildBench::Detail::Timed(dld, handle, whole, nullptr, o.cache);
        if (t_times != nullptr) {
            t_times->driver += MsToNs(o.ms);
        }
        return;
    }
    VkPipelineRasterizationStateCreateInfo rasterization = *whole.pRasterizationState;
    rasterization.rasterizerDiscardEnable = VK_FALSE;
    std::array<VkPipelineShaderStageCreateInfo, 6> pre_raster_stages{};
    u32 pre_raster_count = 0;
    const VkPipelineShaderStageCreateInfo* fragment_stage = nullptr;
    for (u32 i = 0; i < whole.stageCount; ++i) {
        if (AmdBuildBench::Detail::IsPreRasterStage(whole.pStages[i].stage)) {
            pre_raster_stages[pre_raster_count++] = whole.pStages[i];
        } else {
            fragment_stage = &whole.pStages[i];
        }
    }
    double total = 0.0;
    bool failed = false;
    const auto build_library = [&](VkGraphicsPipelineLibraryFlagsEXT subset,
                                   const VkGraphicsPipelineCreateInfo& base) {
        const VkGraphicsPipelineLibraryCreateInfoEXT library_ci{
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
            .pNext = nullptr,
            .flags = subset,
        };
        VkGraphicsPipelineCreateInfo ci = base;
        ci.pNext = &library_ci;
        ci.flags = whole.flags | VK_PIPELINE_CREATE_LIBRARY_BIT_KHR |
                   (o.retain_lto ? VK_PIPELINE_CREATE_RETAIN_LINK_TIME_OPTIMIZATION_INFO_BIT_EXT
                                 : VkPipelineCreateFlags{0});
        ci.pDynamicState = whole.pDynamicState;
        const double ms = AmdBuildBench::Detail::Timed(dld, handle, ci, nullptr, o.cache);
        failed |= ms < 0.0;
        total += ms < 0.0 ? 0.0 : ms;
    };
    if (o.build_pre_raster && pre_raster_count != 0) {
        build_library(VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT,
                      {
                          .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                          .stageCount = pre_raster_count,
                          .pStages = pre_raster_stages.data(),
                          .pTessellationState = whole.pTessellationState,
                          .pViewportState = whole.pViewportState,
                          .pRasterizationState = &rasterization,
                          .layout = whole.layout,
                          .renderPass = whole.renderPass,
                          .subpass = whole.subpass,
                      });
    }
    if (o.build_fragment && fragment_stage != nullptr) {
        build_library(VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT,
                      {
                          .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                          .stageCount = 1U,
                          .pStages = fragment_stage,
                          .pMultisampleState = whole.pMultisampleState,
                          .pDepthStencilState = whole.pDepthStencilState,
                          .layout = whole.layout,
                          .renderPass = whole.renderPass,
                          .subpass = whole.subpass,
                      });
    }
    o.ms = failed ? -1.0 : total;
}

} // namespace Vulkan::PrecompileBuild
