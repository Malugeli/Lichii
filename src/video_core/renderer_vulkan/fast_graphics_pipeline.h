// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <chrono>
#include <cstdlib>
#include <future>
#include <memory>
#include <string>

#include "common/scope_exit.h"
#include "common/thread_worker.h"
#include "video_core/renderer_vulkan/library_binaries.h"
#include "video_core/renderer_vulkan/pre_raster_log.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

struct FastLinkedGraphicsPipeline {
    std::array<vk::Pipeline, 4> libraries;
    vk::Pipeline pipeline;
};

/// EDEN_NX2_PRECOMPILE_MEASURE_MODE=fastlink: each create call's time in ms, by library (vertex
/// input, pre-rasterization, fragment, fragment output) and the link last.
struct FastLinkTimes {
    std::array<double, 5> ms{-2.0, -2.0, -2.0, -2.0, -2.0};
};

[[nodiscard]] inline FastLinkedGraphicsPipeline BuildFastLinkedGraphicsPipeline(
    const vk::Device& device, VkPipelineCache cache, const VkGraphicsPipelineCreateInfo& whole,
    Common::ThreadWorker& fragment_workers, FastLinkTimes* times = nullptr) {
    FastLinkedGraphicsPipeline result;
    // Pre-rasterization stages first (vertex; or task and mesh), the fragment stage last. A mesh
    // pipeline (EDEN_NX2_FAST_LINK_RUNTIME) has no vertex input interface library.
    const u32 pre_raster_count = whole.stageCount - 1;
    const bool is_mesh = whole.pStages[0].stage == VK_SHADER_STAGE_TASK_BIT_EXT ||
                         whole.pStages[0].stage == VK_SHADER_STAGE_MESH_BIT_EXT;
    const bool log_pre_raster = PreRasterLog::Enabled();
    const auto create = [&](const VkGraphicsPipelineCreateInfo& ci, size_t slot) {
        const bool timed = times != nullptr || (log_pre_raster && slot == 1);
        const auto begin =
            timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        vk::Pipeline pipeline;
        if (LibraryBinaries::Active()) {
            // EDEN_NX2_LIBRARY_BINARIES: shader libraries through our own binaries
            const vk::DeviceDispatch& dld = *LibraryBinaries::Detail::Get().dld;
            VkPipeline raw = VK_NULL_HANDLE;
            if (LibraryBinaries::Create(dld, *device, ci, cache, &raw) == VK_SUCCESS) {
                pipeline = vk::Pipeline(raw, *device, dld);
            }
        } else {
            pipeline = device.CreateGraphicsPipeline(ci, cache);
        }
        if (timed) {
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - begin)
                                  .count();
            if (times != nullptr) {
                times->ms[slot] = ms;
            }
            if (log_pre_raster && slot == 1) {
                PreRasterLog::Log(ci, ms, "real");
            }
        }
        if (!pipeline) {
            throw vk::Exception{VK_ERROR_INITIALIZATION_FAILED};
        }
        return pipeline;
    };
    // EDEN_NX2_FAST_LINK_FUSE (diagnostic): fsout = fragment shader and output interface in one
    // library; prefrag = pre-rasterization, fragment and output in one; vipre = vertex input and
    // pre-rasterization in one; lto = the libraries retained and linked with link-time
    // optimization.
    static const std::string fuse = [] {
        const char* const env = std::getenv("EDEN_NX2_FAST_LINK_FUSE");
        return std::string{env != nullptr ? env : ""};
    }();
    const bool fs_output = fuse == "fsout";
    const bool pre_frag = fuse == "prefrag";
    const bool vi_pre = fuse == "vipre";
    const bool lto = fuse == "lto";
    constexpr VkGraphicsPipelineLibraryFlagsEXT LIB_VI =
        VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT;
    constexpr VkGraphicsPipelineLibraryFlagsEXT LIB_PRE =
        VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT;
    constexpr VkGraphicsPipelineLibraryFlagsEXT LIB_FRAG =
        VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT;
    constexpr VkGraphicsPipelineLibraryFlagsEXT LIB_OUT =
        VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT;
    const auto build_library = [&](VkGraphicsPipelineLibraryFlagsEXT subset) {
        const bool vertex_input = (subset & LIB_VI) != 0;
        const bool pre_raster = (subset & LIB_PRE) != 0;
        const bool fragment = (subset & LIB_FRAG) != 0;
        const bool output = (subset & LIB_OUT) != 0;
        const VkGraphicsPipelineLibraryCreateInfoEXT library_ci{
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
            .flags = subset,
        };
        auto rasterization = *whole.pRasterizationState;
        rasterization.rasterizerDiscardEnable = VK_FALSE;
        const size_t slot = pre_raster ? 1 : vertex_input ? 0 : fragment ? 2 : 3;
        const u32 first_stage = pre_raster ? 0U : pre_raster_count;
        const u32 stage_count = (pre_raster ? pre_raster_count : 0U) + (fragment ? 1U : 0U);
        const bool needs_pass = pre_raster || fragment || output;
        return create({
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            .pNext = &library_ci,
            .flags = whole.flags | VK_PIPELINE_CREATE_LIBRARY_BIT_KHR |
                     (lto ? VK_PIPELINE_CREATE_RETAIN_LINK_TIME_OPTIMIZATION_INFO_BIT_EXT : 0U),
            .stageCount = stage_count,
            .pStages = stage_count != 0 ? &whole.pStages[first_stage] : nullptr,
            .pVertexInputState = vertex_input ? whole.pVertexInputState : nullptr,
            .pInputAssemblyState = vertex_input ? whole.pInputAssemblyState : nullptr,
            .pTessellationState = pre_raster ? whole.pTessellationState : nullptr,
            .pViewportState = pre_raster ? whole.pViewportState : nullptr,
            .pRasterizationState = pre_raster ? &rasterization : nullptr,
            .pMultisampleState = fragment || output ? whole.pMultisampleState : nullptr,
            .pDepthStencilState = fragment ? whole.pDepthStencilState : nullptr,
            .pColorBlendState = output ? whole.pColorBlendState : nullptr,
            .pDynamicState = whole.pDynamicState,
            .layout = pre_raster || fragment ? whole.layout : VK_NULL_HANDLE,
            .renderPass = needs_pass ? whole.renderPass : VK_NULL_HANDLE,
            .subpass = needs_pass ? whole.subpass : 0U,
        }, slot);
    };
    if (pre_frag) {
        if (!is_mesh) {
            result.libraries[0] = build_library(LIB_VI);
        }
        result.libraries[1] = build_library(LIB_PRE | LIB_FRAG | LIB_OUT);
    } else {
        if (!is_mesh && !vi_pre) {
            result.libraries[0] = build_library(LIB_VI);
        }
        const auto build_fragment = [&] { return build_library(fs_output ? (LIB_FRAG | LIB_OUT) : LIB_FRAG); };
        auto task = std::make_shared<std::packaged_task<vk::Pipeline()>>(build_fragment);
        auto fragment = task->get_future();
        if (!fragment_workers.TryQueueWork([task] { (*task)(); })) {
            fragment = {};
        }
        SCOPE_EXIT {
            if (fragment.valid()) {
                fragment.wait();
            }
        };
        result.libraries[1] = build_library(vi_pre && !is_mesh ? (LIB_VI | LIB_PRE) : LIB_PRE);
        result.libraries[2] = fragment.valid() ? fragment.get() : build_fragment();
        if (!fs_output) {
            result.libraries[3] = build_library(LIB_OUT);
        }
    }

    std::array<VkPipeline, 4> handles{};
    u32 handle_count = 0;
    for (const vk::Pipeline& library : result.libraries) {
        if (library) {
            handles[handle_count++] = *library;
        }
    }
    const VkPipelineLibraryCreateInfoKHR link_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR,
        .libraryCount = handle_count,
        .pLibraries = handles.data(),
    };
    result.pipeline = create({
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = &link_ci,
        .flags = whole.flags | (lto ? VK_PIPELINE_CREATE_LINK_TIME_OPTIMIZATION_BIT_EXT : 0U),
        .layout = whole.layout,
        .renderPass = whole.renderPass,
        .subpass = whole.subpass,
    }, 4);
    return result;
}

} // namespace Vulkan
