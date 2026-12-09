// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <memory>
#include <vector>

#include "common/common_types.h"
#include "video_core/ocarina_upscale.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

class DescriptorPool;
class Device;
class MemoryAllocator;
class Scheduler;
class StagingBufferPool;

/// The temporal upscaler Ocarina uses this session: the settings, EDEN_NX2_DLSS_REPLACEMENT,
/// DLSS availability, and native when FSR 3.1 is unsupported on the device.
[[nodiscard]] VideoCommon::OcarinaUpscaleBackend ResolveOcarinaUpscaler(const Device& device);

/// How the game presents the frame the 4K scene is composited into.
struct Ocarina4kEncoding {
    bool pq{}; ///< HDR10: PQ-encoded BT.2020; else sRGB
    /// PQ only: the rows (padded to 4) of the game's final pass matrix, linear BT.709 to BT.2020
    /// nits, as read from its constant buffer.
    std::array<f32, 12> to_nits{};
};

struct OcarinaActorMesh {
    std::vector<u8> vertices;
    std::vector<u16> indices;
    std::array<f32, 4> current_origin;
    std::array<f32, 4> previous_origin;
    std::array<f32, 280 * 12> current_bones;
    std::array<f32, 280 * 12> previous_bones;
};

class OcarinaUpscaler {
public:
    OcarinaUpscaler(const Device& device, Scheduler& scheduler, DescriptorPool& pool,
                   ComputePassDescriptorQueue& queue, MemoryAllocator& allocator,
                   StagingBufferPool& staging, VideoCommon::OcarinaUpscaleBackend backend);
    ~OcarinaUpscaler();

    [[nodiscard]] bool EvaluationFailed() const;
    /// Copy the 1440p scene image (linear) the upscale just wrote, before the game draws its HUD
    /// into it.
    void SaveSceneReference(VkImageView color);
    /// Right after the game's final pass is drawn: copy its result (2560x1440) and the scene
    /// image it read (the one SaveSceneReference copied, now with the HUD). `srgb`: the target
    /// is an sRGB format, so the copy is encoded again as presented.
    void SaveFinalPass(VkImageView target, bool srgb, VkImageView scene);
    /// Composite the HUD from the guest image over the matching 4K scene. False when the saved
    /// reference does not fit the frame's encoding (the 1440p frame is presented then).
    [[nodiscard]] bool Composite4k(VkImageView native_composite, u64 frame,
                                   const Ocarina4kEncoding& encoding);
    /// Copy the scene colour once the fog is drawn, before the glows and particles that have no
    /// motion vectors of their own.
    void SaveEffectsBase(VkImageView scene, VkExtent2D extent, u64 frame);
    /// Mark the pixels those glows and particles changed since SaveEffectsBase, so Record can
    /// tell the temporal upscaler to use this frame's colour there.
    void MarkEffects(VkImageView scene, u64 frame);
    VkImage CompositedImage() const;
    VkImageView CompositedView() const;

    /// Queue motion, temporal evaluation and guest writeback for one frame. A false return leaves
    /// the guest dispatch in charge. The scheduler checks EvaluationFailed before skipping it.
    bool Record(VkImageView color, VkImageView depth, VkImageView target, VkExtent2D extent,
                VkExtent2D output_extent, VkExtent2D target_extent, const std::array<f32, 16>& current,
                const std::array<f32, 16>& previous, const OcarinaActorMesh& mesh,
                VkImage depth_image, u64 frame, std::array<f32, 2> jitter = {},
                VkExtent2D depth_extent = {});

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace Vulkan
