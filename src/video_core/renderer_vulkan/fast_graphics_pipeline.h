// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <chrono>
#include <future>
#include <memory>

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
    const auto build_library = [&](VkGraphicsPipelineLibraryFlagBitsEXT subset) {
        const bool vertex_input = subset == VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT;
        const bool pre_raster = subset == VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT;
        const bool fragment = subset == VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT;
        const bool output = subset == VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT;
        const VkGraphicsPipelineLibraryCreateInfoEXT library_ci{
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
            .flags = static_cast<VkGraphicsPipelineLibraryFlagsEXT>(subset),
        };
        auto rasterization = *whole.pRasterizationState;
        rasterization.rasterizerDiscardEnable = VK_FALSE;
        const size_t slot = vertex_input ? 0 : pre_raster ? 1 : fragment ? 2 : 3;
        return create({
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            .pNext = &library_ci,
            .flags = whole.flags | VK_PIPELINE_CREATE_LIBRARY_BIT_KHR,
            .stageCount = pre_raster ? pre_raster_count : fragment ? 1U : 0U,
            .pStages = pre_raster ? &whole.pStages[0]
                       : fragment ? &whole.pStages[pre_raster_count]
                                  : nullptr,
            .pVertexInputState = vertex_input ? whole.pVertexInputState : nullptr,
            .pInputAssemblyState = vertex_input ? whole.pInputAssemblyState : nullptr,
            .pViewportState = pre_raster ? whole.pViewportState : nullptr,
            .pRasterizationState = pre_raster ? &rasterization : nullptr,
            .pMultisampleState = fragment || output ? whole.pMultisampleState : nullptr,
            .pDepthStencilState = fragment ? whole.pDepthStencilState : nullptr,
            .pColorBlendState = output ? whole.pColorBlendState : nullptr,
            .pDynamicState = whole.pDynamicState,
            .layout = pre_raster || fragment ? whole.layout : VK_NULL_HANDLE,
            .renderPass = vertex_input ? VK_NULL_HANDLE : whole.renderPass,
            .subpass = vertex_input ? 0U : whole.subpass,
        }, slot);
    };
    if (!is_mesh) {
        result.libraries[0] =
            build_library(VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT);
    }
    const auto build_fragment = [&] {
        return build_library(VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT);
    };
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
    result.libraries[1] =
        build_library(VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT);
    result.libraries[2] = fragment.valid() ? fragment.get() : build_fragment();
    result.libraries[3] = build_library(VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT);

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
        .flags = whole.flags,
        .layout = whole.layout,
        .renderPass = whole.renderPass,
        .subpass = whole.subpass,
    }, 4);
    return result;
}

} // namespace Vulkan
