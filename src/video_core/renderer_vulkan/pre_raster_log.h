// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

#include <fmt/format.h>

#include "common/cityhash.h"
#include "common/common_types.h"
#include "common/logging.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

/// EDEN_NX2_PRERASTER_LOG=1: every pre-rasterization library (GPL) a build creates is logged with
/// everything its create info holds, as content (SPIR-V hashes, layout and render pass contents),
/// so that libraries of different processes compare. Off (unset): nothing is read or logged.
namespace Vulkan::PreRasterLog {

inline bool Enabled() {
    static const bool enabled = std::getenv("EDEN_NX2_PRERASTER_LOG") != nullptr;
    return enabled;
}

/// The building thread's pipeline: its key hash and its shader modules' SPIR-V hashes
struct Context {
    u64 pipe{};
    std::array<std::pair<VkShaderModule, u64>, 6> modules{};
};
inline thread_local Context* t_context{};

namespace Detail {
struct Registry {
    std::mutex mutex;
    std::unordered_map<u64, u64> by_handle; ///< Layout or render pass handle -> content hash
    std::unordered_map<u64, u64> dynamic_lists; ///< Dynamic state list hash -> logged
};
inline Registry& Get() {
    static Registry registry;
    return registry;
}
inline u64 Handle(const void* handle) {
    return reinterpret_cast<u64>(handle);
}
} // namespace Detail

/// Remembers a layout's or render pass's content; logs the content the first time it is seen.
inline void Register(const char* kind, u64 handle, const std::string& content) {
    const u64 hash = Common::CityHash64(content.data(), content.size());
    auto& r = Detail::Get();
    std::scoped_lock lock{r.mutex};
    const auto [it, fresh] = r.by_handle.try_emplace(handle, hash);
    if (fresh || it->second != hash) {
        it->second = hash;
        LOG_INFO(Render_Vulkan, "PRERASTER {} {:016x} {}", kind, hash, content);
    }
}

inline u64 Content(u64 handle) {
    auto& r = Detail::Get();
    std::scoped_lock lock{r.mutex};
    const auto it = r.by_handle.find(handle);
    return it == r.by_handle.end() ? 0 : it->second;
}

/// sType list of a pNext chain with the fields of the structures a pre-rasterization library reads
inline std::string Chain(const void* next) {
    std::string text;
    for (auto* s = static_cast<const VkBaseInStructure*>(next); s != nullptr; s = s->pNext) {
        switch (s->sType) {
        case VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_EXT: {
            const auto* l = reinterpret_cast<const VkPipelineRasterizationLineStateCreateInfoEXT*>(s);
            text += fmt::format("+line({},{},{},{:x})", static_cast<u32>(l->lineRasterizationMode),
                                l->stippledLineEnable, l->lineStippleFactor,
                                l->lineStipplePattern);
            break;
        }
        case VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT: {
            const auto* c =
                reinterpret_cast<const VkPipelineRasterizationConservativeStateCreateInfoEXT*>(s);
            text += fmt::format("+cons({},{})", static_cast<u32>(c->conservativeRasterizationMode),
                                c->extraPrimitiveOverestimationSize);
            break;
        }
        case VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT: {
            const auto* p =
                reinterpret_cast<const VkPipelineRasterizationProvokingVertexStateCreateInfoEXT*>(
                    s);
            text += fmt::format("+prov({})", static_cast<u32>(p->provokingVertexMode));
            break;
        }
        case VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT: {
            const auto* d =
                reinterpret_cast<const VkPipelineViewportDepthClipControlCreateInfoEXT*>(s);
            text += fmt::format("+ndc({})", d->negativeOneToOne);
            break;
        }
        case VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT: {
            const auto* g =
                reinterpret_cast<const VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT*>(
                    s);
            text += fmt::format("+sg({})", g->requiredSubgroupSize);
            break;
        }
        case VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT: {
            const auto* g = reinterpret_cast<const VkGraphicsPipelineLibraryCreateInfoEXT*>(s);
            text += fmt::format("+gpl({:x})", g->flags);
            break;
        }
        default:
            text += fmt::format("+s{}", static_cast<u32>(s->sType));
            break;
        }
    }
    return text.empty() ? std::string{"-"} : text;
}

inline VkGraphicsPipelineLibraryFlagsEXT LibraryFlags(const VkGraphicsPipelineCreateInfo& ci) {
    for (auto* s = static_cast<const VkBaseInStructure*>(ci.pNext); s != nullptr; s = s->pNext) {
        if (s->sType == VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT) {
            return reinterpret_cast<const VkGraphicsPipelineLibraryCreateInfoEXT*>(s)->flags;
        }
    }
    return 0;
}

/// Logs `ci` when it creates a pre-rasterization library. `where`: which code built it.
inline void Log(const VkGraphicsPipelineCreateInfo& ci, double ms, const char* where) {
    if (!Enabled()) {
        return;
    }
    const VkGraphicsPipelineLibraryFlagsEXT library = LibraryFlags(ci);
    if ((library & VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT) == 0) {
        return;
    }
    static std::atomic<u64> sequence{};
    const Context* context = t_context;
    std::string stages;
    for (u32 i = 0; i < ci.stageCount; ++i) {
        const VkPipelineShaderStageCreateInfo& s = ci.pStages[i];
        u64 spirv = 0;
        if (context != nullptr) {
            for (const auto& [module, hash] : context->modules) {
                if (module == s.module && module != VK_NULL_HANDLE) {
                    spirv = hash;
                }
            }
        }
        std::string spec = "-";
        if (s.pSpecializationInfo != nullptr) {
            const VkSpecializationInfo& sp = *s.pSpecializationInfo;
            spec = fmt::format("{}:{:016x}", sp.mapEntryCount,
                               sp.dataSize ? Common::CityHash64(
                                                 static_cast<const char*>(sp.pData), sp.dataSize)
                                           : 0);
        }
        stages += fmt::format("{}{:x}:{:016x}:f{:x}:{}:spec={}:{}", stages.empty() ? "" : ";",
                              static_cast<u32>(s.stage), spirv, s.flags,
                              s.pName ? s.pName : "null", spec, Chain(s.pNext));
    }
    std::string dynamic = "-";
    if (ci.pDynamicState != nullptr) {
        const VkPipelineDynamicStateCreateInfo& d = *ci.pDynamicState;
        std::string list;
        for (u32 i = 0; i < d.dynamicStateCount; ++i) {
            list += fmt::format("{}{}", list.empty() ? "" : ",",
                                static_cast<u32>(d.pDynamicStates[i]));
        }
        const u64 hash = Common::CityHash64(list.data(), list.size());
        dynamic = fmt::format("{:016x}", hash);
        auto& r = Detail::Get();
        std::scoped_lock lock{r.mutex};
        if (r.dynamic_lists.try_emplace(hash, 1).second) {
            LOG_INFO(Render_Vulkan, "PRERASTER DYNLIST {:016x} n={} {}", hash, d.dynamicStateCount,
                     list);
        }
    }
    std::string viewport = "-";
    if (const VkPipelineViewportStateCreateInfo* v = ci.pViewportState) {
        viewport = fmt::format("{},{},{},{},f{:x}{}", v->viewportCount, v->scissorCount,
                               v->pViewports != nullptr, v->pScissors != nullptr, v->flags,
                               Chain(v->pNext));
    }
    std::string raster = "-";
    if (const VkPipelineRasterizationStateCreateInfo* r = ci.pRasterizationState) {
        raster = fmt::format("clamp={},discard={},poly={},cull={},front={},bias={}({},{},{}),"
                             "lw={},f{:x}{}",
                             r->depthClampEnable, r->rasterizerDiscardEnable,
                             static_cast<u32>(r->polygonMode), r->cullMode,
                             static_cast<u32>(r->frontFace), r->depthBiasEnable,
                             r->depthBiasConstantFactor, r->depthBiasClamp,
                             r->depthBiasSlopeFactor, r->lineWidth, r->flags, Chain(r->pNext));
    }
    const std::string tess = ci.pTessellationState
                                 ? fmt::format("{}", ci.pTessellationState->patchControlPoints)
                                 : std::string{"-"};
    const std::string ia = ci.pInputAssemblyState
                               ? fmt::format("{},{}",
                                             static_cast<u32>(ci.pInputAssemblyState->topology),
                                             ci.pInputAssemblyState->primitiveRestartEnable)
                               : std::string{"-"};
    const u64 layout = Content(Detail::Handle(ci.layout));
    const u64 render_pass = Content(Detail::Handle(ci.renderPass));
    LOG_INFO(Render_Vulkan,
             "PRERASTER LIB seq={} where={} ms={:.3f} pipe={:016x} flags={:x} lib={:x} "
             "stages={} layout={:016x} rp={:016x}/{} dyn={} vp={} rast={} tess={} ia={} vi={} "
             "ms_state={} ds={} cb={} next={}",
             sequence.fetch_add(1), where, ms, context ? context->pipe : 0, ci.flags, library,
             stages, layout, render_pass, ci.subpass, dynamic, viewport, raster, tess, ia,
             ci.pVertexInputState != nullptr, ci.pMultisampleState != nullptr,
             ci.pDepthStencilState != nullptr, ci.pColorBlendState != nullptr, Chain(ci.pNext));
}

} // namespace Vulkan::PreRasterLog
