// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <chrono>
#include <cstdlib>

#include "common/common_types.h"

// EDEN_NX2_HITCH_LOG=<file>: the gameplay harness's hitch log. One line per presented frame that
// took more than 25 ms since the previous one, with the time pipeline builds blocked during it:
// draws and dispatches the VulkanWorker held for an unbuilt pipeline (graphics RecordBinding,
// the emulated mesh dispatch, compute) and pipelines built on the GPU thread (vk_pipeline_cache
// ReportRuntimePipeline), each with its hash and, for graphics, whether it was fast-linked. A
// cumulative summary every 10 s and a final one when the renderer shuts down.
namespace VideoCommon::HitchLog {

enum class Kind : u8 {
    GraphicsWait, ///< VulkanWorker: RecordBinding waited for the graphics pipeline build
    MeshWait,     ///< VulkanWorker: the emulated mesh dispatch waited for the build
    ComputeWait,  ///< VulkanWorker: the compute dispatch waited for the build
    GpuRecorded,  ///< GPU thread: graphics, recorded on disk but not built at boot
    GpuNew,       ///< GPU thread: graphics, in no record
    GpuEvicted,   ///< GPU thread: graphics, translated again after eviction
    GpuCompute,   ///< GPU thread: compute
    GpuKept,      ///< GPU thread: graphics, rebuilt from kept SPIR-V
    GpuPrebuild,  ///< GPU thread: took a background prebuild entry still queued or building
    Count,
};

[[nodiscard]] inline bool Enabled() {
    static const bool enabled = [] {
        const char* const path = std::getenv("EDEN_NX2_HITCH_LOG");
        return path != nullptr && path[0] != '\0';
    }();
    return enabled;
}

using Clock = std::chrono::steady_clock;

/// A block that started at begin and ended at end. fast_linked: 1 yes, 0 no, -1 unknown.
void AddBlock(Kind kind, u64 hash, int fast_linked, Clock::time_point begin, Clock::time_point end);

/// Times a block while it runs: a frame presented meanwhile counts the part so far.
class BlockScope {
public:
    BlockScope(Kind kind, u64 hash);
    ~BlockScope();
    BlockScope(const BlockScope&) = delete;
    BlockScope& operator=(const BlockScope&) = delete;

    /// Set before the scope ends (graphics: known once the build finished)
    void SetFastLinked(bool value) {
        fast_linked = value ? 1 : 0;
    }

private:
    Kind kind;
    u64 hash;
    int fast_linked{-1};
    u64 id{};
    bool freezes{}; ///< holds the guest clock (EDEN_NX2_GUEST_TIME_FREEZE)
};

/// Called by the renderer at every presented frame (RendererVulkan::Composite).
void OnFrame();

/// Writes the final summary (once).
void Finish();

} // namespace VideoCommon::HitchLog
