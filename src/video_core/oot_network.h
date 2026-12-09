// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <cstdlib>
#include <mutex>

#include "common/common_types.h"
#include "common/settings.h"
#include "video_core/engines/maxwell_3d.h"

// The Legend of Zelda: Ocarina of Time's anti-aliasing. After tonemapping, the game runs a
// single-frame tensor network on the tonemapped image and an output pass that sharpens the result
// hard. The No sharpening setting replaces the output pass with a copy of the tonemapped image
// and can also skip the update's network passes (docs/nx2/oot-network-bypass.md).
//
// The update and the base game use different native output programs.
namespace VideoCommon::OotNetwork {

constexpr u64 ProgramId = 0x0400486024DEC000ULL;

// Native program keys of the network's compute passes.
constexpr u64 PrepassProgramKey = 0x8475d671e6967428ULL;
// Match the native key, not this pass's lowered shader hash (d9ee412f00ce399a).
constexpr u64 UnusedDispatchProgramKey = 0x9387db798781f081ULL;
constexpr u64 NetworkProgramKey = 0x42593194bb0b2b32ULL;
constexpr u64 OutputProgramKey = 0xda6df3e54c716df2ULL;

// Base v65536 output passes sample cb0+0xc0 and store to cb0+0xd0. Match them
// before translation because the translator may reject their per-tap gathers.
struct BaseOutputProgram {
    u32 first_word;
    u32 size;
    u64 key;
};

constexpr std::array BaseOutputPrograms{
    BaseOutputProgram{0x006b7919, 0x57a0, 0x1e49acb491d9fb59ULL},
    BaseOutputProgram{0x00397919, 0x6430, 0x2142429c43740683ULL},
    BaseOutputProgram{0x003c7919, 0x6690, 0xd01939a775921a6cULL},
    BaseOutputProgram{0x00017919, 0x6430, 0x33c278200d771cd9ULL},
    BaseOutputProgram{0x003c7919, 0x66f0, 0x83deec1743ddee73ULL},
    BaseOutputProgram{0x00017919, 0x6250, 0x58bdd5733e364169ULL},
};

/// Constant buffer 0 offset of the output pass's texture handle for the image it samples. On the
/// update this is the HDR scene the tonemap pass reads, not the tonemapped image.
constexpr u32 InputImageHandleOffset = 0xc0;

/// Constant buffer 0 offset of the output pass's texture handle for the B10G11R11 image it writes
/// (the scene image the rest of the frame uses).
constexpr u32 OutputImageHandleOffset = 0xd0;

/// Owned by the rasterizer: the tonemap pass draws on the 3D engine, and the network's passes do
/// not all run on the same compute engine.
struct BypassState {
    std::mutex mutex;
    /// Render target 0 of the latest draw IsTonemapCandidate accepted since the last output pass,
    /// under mutex. Valid while latest_address is not 0.
    Tegra::Engines::Maxwell3D::Regs::RenderTargetConfig latest_draw{};
    std::atomic<u64> latest_address{};
    /// The input's size and the output's address at the latest output pass, 0 until one is seen.
    std::atomic<u32> input_width{};
    std::atomic<u32> input_height{};
    std::atomic<u64> output_address{};
    std::atomic<bool> output_replaced{}; ///< the latest output pass was replaced
    /// The prepass was skipped and no output pass has been replaced since.
    std::atomic<bool> output_pending{};
    /// The first native program dispatched after the network, 0 until one is seen.
    std::atomic<u64> after_network{};
};

/// Whether a temporal upscale ran on this frame or the one before it, last_frame 0 meaning it never
/// ran. The network is not bypassed while the upscaler really produces frames: a device or a scene
/// where it declines keeps the bypass and the frames that saves.
[[nodiscard]] constexpr bool UpscaleRanRecently(bool enabled, bool available, bool failed,
                                                u64 last_frame, u64 frame) noexcept {
    return enabled && available && !failed && last_frame != 0 && last_frame + 1 >= frame;
}

/// Whether a frame no temporal upscale ran on may still take the bypass. Only while the upscaler is
/// parked: the guest's network dispatch is the only way back to it, so skipping that too would end
/// its attempts for good.
[[nodiscard]] constexpr bool BypassWhileParked(u64 retry_frame, u64 frame) noexcept {
    return retry_frame != 0 && frame < retry_frame;
}

/// Whether a frame may take the bypass. Without temporal upscaling the bypass is the whole feature
/// (No sharpening), so it always applies; with it, the upscaler is only reached through the dispatch
/// the bypass skips, so the bypass waits for a park and the network runs otherwise.
[[nodiscard]] constexpr bool BypassOotNetworkNow(bool temporal, u64 retry_frame, u64 frame) noexcept {
    return !temporal || BypassWhileParked(retry_frame, frame);
}

/// Whether a B10G11R11 draw can hold the image the output pass shows: it has the size of the
/// output pass's input and is not its output. The latest such draw before the output pass is the
/// tonemap, whichever shader draws it, because it comes after the scene draws into the input.
constexpr bool IsTonemapCandidate(u64 address, u32 width, u32 height, u32 input_width,
                                  u32 input_height, u64 output_address) {
    return address != 0 && address != output_address && input_width != 0 && input_height != 0 &&
           width == input_width && height == input_height;
}

/// This program feeds only the bypassed network. Do not skip it outside its prepass window.
inline bool ShouldSkipUnusedDispatch(u64 native_key, bool output_replaced, bool output_pending) {
    return native_key == UnusedDispatchProgramKey && output_replaced && output_pending;
}

/// EDEN_NX2_OOT_FSR_SKIP_NETWORK=1: while the temporal upscaler (FSR or DLSS) replaces the output
/// pass, the passes that only feed that output pass (prepass, unused dispatch, network) are
/// skipped. Owned by the rasterizer; the network's passes run on more than one compute engine.
struct TemporalSkipState {
    std::atomic<u64> replaced{};      ///< output passes the temporal upscaler replaced
    std::atomic<bool> declined{};     ///< the latest output pass it was offered, it declined
    std::atomic<bool> skipping{};     ///< this frame's network passes are skipped
    std::atomic<u64> replaced_at_skip{}; ///< `replaced` when the prepass was skipped
    std::atomic<u64> skipped{};       ///< prepasses skipped
    std::atomic<u64> unfollowed{};    ///< skips no replaced output pass followed (must stay 0)
};

/// EDEN_NX2_OOT_FSR_SKIP_NETWORK=1 (TemporalSkipState)
inline bool TemporalSkipEnabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("EDEN_NX2_OOT_FSR_SKIP_NETWORK");
        return value != nullptr && value[0] == '1';
    }();
    return enabled;
}

/// At the prepass: skip this frame's network when the latest output pass was replaced and the
/// previous skip, if any, was followed by a replaced output pass.
[[nodiscard]] constexpr bool SkipNetworkForTemporal(u64 replaced, bool declined, bool skipped_before,
                                                    u64 replaced_at_skip) noexcept {
    const bool followed = !skipped_before || replaced != replaced_at_skip;
    return replaced != 0 && !declined && followed;
}

inline bool BypassEnabled(u64 program_id) {
    return program_id == ProgramId &&
           Settings::values.oot_anti_aliasing.GetValue() == Settings::OotAntiAliasing::NoSharpening;
}

} // namespace VideoCommon::OotNetwork
