// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>

#include "common/cpu_features.h"
#include <array>
#include <cstdio>
#include <mutex>
#include <string>
#include <vector>

#include <fmt/format.h>

#include "common/scm_rev.h"
#include "core/core.h"
#include "video_core/nx2_hitch_log.h"

namespace VideoCommon::HitchLog {
namespace {

constexpr size_t KindCount = static_cast<size_t>(Kind::Count);
constexpr std::array<const char*, KindCount> kind_names{
    "gfx_wait",     "mesh_wait",   "compute_wait", "gpu_recorded", "gpu_new",
    "gpu_evicted",  "gpu_compute", "gpu_kept",     "gpu_prebuild",
};
constexpr std::array<double, 3> thresholds{25.0, 50.0, 100.0};
constexpr double frame_budget_ms = 1000.0 / 60.0;
constexpr size_t max_listed_blocks = 8;
/// Shorter blocks are not blocks (each draw of an unbuilt pipeline records a wait; the first one
/// that runs holds, the later ones return at once)
constexpr Clock::duration min_block = std::chrono::microseconds{100};

struct Block {
    Kind kind;
    u64 hash;
    int fast_linked;
    Clock::time_point begin;
    Clock::time_point end;
    bool open;
    u64 id;
};

struct State {
    std::mutex mutex;
    std::FILE* file{};
    bool opened{};
    bool finished{};
    std::vector<Block> blocks;
    u64 next_id{1};
    Clock::time_point start{};
    Clock::time_point last{};
    Clock::time_point last_summary{};
    u64 frames{};
    std::array<u64, 3> over{};
    std::array<u64, 3> blocked_over{};
    double max_ms{};
    double hitch_blocked_ms{};
    std::array<u64, KindCount> block_count{};
    std::array<double, KindCount> block_ms{};
};

State& GetState() {
    static State state;
    return state;
}

double Ms(Clock::duration duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
}

/// Opens the file on first use (state.mutex held). Returns false when it cannot be written.
bool Open(State& state) {
    if (state.opened) {
        return state.file != nullptr;
    }
    state.opened = true;
    const char* const path = std::getenv("EDEN_NX2_HITCH_LOG");
    state.file = std::fopen(path, "wb");
    if (state.file == nullptr) {
        return false;
    }
    const std::string header = fmt::format(
        "# lichii hitch log, build {} {}\n"
        "# frame = presented frame (RendererVulkan::Composite), ms = time since the previous one; "
        "present = guest present count (TAS harness line = present - 1)\n"
        "# blocked_ms = union of the pipeline blocks overlapping the frame; pipeline_blocked = "
        "blocked_ms >= 1 and >= half of (ms - {:.2f})\n"
        "# blocks = kind:pipeline hash:fl=fast-linked (y/n/?):ms in this frame/ms in total "
        "(open = still running at the frame); blocks under 0.1 ms are dropped\n",
        Common::g_build_version, Common::g_scm_rev, frame_budget_ms);
    std::fwrite(header.data(), 1, header.size(), state.file);
    std::fflush(state.file);
    return true;
}

void CloseBlock(State& state, const Block& block) {
    const size_t index = static_cast<size_t>(block.kind);
    ++state.block_count[index];
    state.block_ms[index] += Ms(block.end - block.begin);
}

std::string Summary(const State& state, const char* which, Clock::time_point now) {
    std::string blocks;
    for (size_t index = 0; index < KindCount; ++index) {
        if (state.block_count[index] == 0) {
            continue;
        }
        blocks += fmt::format("{}{}:{}:{:.1f}", blocks.empty() ? "" : ",", kind_names[index],
                              state.block_count[index], state.block_ms[index]);
    }
    return fmt::format(
        "summary {} elapsed_s={:.1f} frames={} over25={} over50={} over100={} "
        "pipeline_blocked25={} pipeline_blocked50={} pipeline_blocked100={} max_ms={:.1f} "
        "hitch_blocked_ms={:.1f} present={} blocks={}\n",
        which,
        state.start == Clock::time_point{} ? 0.0
                                           : std::chrono::duration<double>(now - state.start).count(),
        state.frames,
        state.over[0], state.over[1], state.over[2], state.blocked_over[0],
        state.blocked_over[1], state.blocked_over[2], state.max_ms, state.hitch_blocked_ms,
        Core::g_nx2_present_count.load(std::memory_order_relaxed),
        blocks.empty() ? "none" : blocks,
        static_cast<double>(Common::GuestTimeFreeze::HeldTicks()) * 1000.0 /
            static_cast<double>(Common::g_wall_clock.NsToTicks(std::chrono::seconds{1})));
}

void Write(State& state, const std::string& text) {
    if (state.file != nullptr) {
        std::fwrite(text.data(), 1, text.size(), state.file);
        std::fflush(state.file);
    }
}

} // Anonymous namespace

void AddBlock(Kind kind, u64 hash, int fast_linked, Clock::time_point begin,
              Clock::time_point end) {
    if (!Enabled()) {
        return;
    }
    State& state = GetState();
    std::scoped_lock lock{state.mutex};
    if (state.finished || end - begin < min_block) {
        return;
    }
    const Block block{kind, hash, fast_linked, begin, end, false, 0};
    CloseBlock(state, block);
    // Only a frame not presented yet can still count it.
    if (end > state.last) {
        state.blocks.push_back(block);
    }
}

BlockScope::BlockScope(Kind kind_, u64 hash_) : kind{kind_}, hash{hash_} {
    if (!Enabled()) {
        return;
    }
    if (Common::GuestTimeFreeze::Enabled()) {
        Common::GuestTimeFreeze::Begin();
        freezes = true;
    }
    State& state = GetState();
    std::scoped_lock lock{state.mutex};
    id = state.next_id++;
    state.blocks.push_back(Block{kind, hash, -1, Clock::now(), {}, true, id});
}

BlockScope::~BlockScope() {
    if (freezes) {
        Common::GuestTimeFreeze::End();
    }
    if (id == 0) {
        return;
    }
    State& state = GetState();
    std::scoped_lock lock{state.mutex};
    const auto it = std::ranges::find(state.blocks, id, &Block::id);
    if (it == state.blocks.end()) {
        return;
    }
    it->end = Clock::now();
    it->open = false;
    it->fast_linked = fast_linked;
    if (it->end - it->begin < min_block) {
        state.blocks.erase(it); // A draw recorded after its pipeline finished: no block
        return;
    }
    CloseBlock(state, *it);
    if (it->end <= state.last) {
        state.blocks.erase(it);
    }
}

void OnFrame() {
    if (!Enabled()) {
        return;
    }
    State& state = GetState();
    std::scoped_lock lock{state.mutex};
    if (state.finished || !Open(state)) {
        return;
    }
    const Clock::time_point now = Clock::now();
    if (state.last == Clock::time_point{}) {
        state.start = now;
        state.last = now;
        state.last_summary = now;
        std::erase_if(state.blocks, [&](const Block& b) { return !b.open && b.end <= now; });
        return;
    }
    const Clock::time_point frame_begin = state.last;
    const double ms = Ms(now - frame_begin);
    ++state.frames;
    state.max_ms = (std::max)(state.max_ms, ms);

    if (ms > thresholds[0]) {
        // The blocks overlapping the frame, clipped to it
        struct Part {
            Clock::time_point begin;
            Clock::time_point end;
            const Block* block;
        };
        std::vector<Part> parts;
        for (const Block& block : state.blocks) {
            const Clock::time_point end = block.open ? now : block.end;
            const Clock::time_point begin = (std::max)(block.begin, frame_begin);
            const Clock::time_point clipped_end = (std::min)(end, now);
            if (clipped_end > begin) {
                parts.push_back(Part{begin, clipped_end, &block});
            }
        }
        std::ranges::sort(parts, {}, &Part::begin);
        double blocked_ms = 0.0;
        Clock::time_point covered{};
        for (const Part& part : parts) {
            const Clock::time_point from = (std::max)(part.begin, covered);
            if (part.end > from) {
                blocked_ms += Ms(part.end - from);
                covered = part.end;
            }
        }
        const bool pipeline_blocked =
            blocked_ms >= 1.0 && blocked_ms >= 0.5 * (ms - frame_budget_ms);
        for (size_t index = 0; index < thresholds.size(); ++index) {
            if (ms > thresholds[index]) {
                ++state.over[index];
                state.blocked_over[index] += pipeline_blocked ? 1 : 0;
            }
        }
        state.hitch_blocked_ms += blocked_ms;
        // Longest first
        std::ranges::sort(parts, [](const Part& a, const Part& b) {
            return (a.end - a.begin) > (b.end - b.begin);
        });
        std::string listed;
        for (size_t index = 0; index < parts.size() && index < max_listed_blocks; ++index) {
            const Part& part = parts[index];
            const Block& block = *part.block;
            const Clock::time_point end = block.open ? now : block.end;
            listed += fmt::format(
                "{}{}:{:016x}:fl={}:{:.1f}/{:.1f}{}", listed.empty() ? "" : ",",
                kind_names[static_cast<size_t>(block.kind)], block.hash,
                block.fast_linked < 0 ? '?' : (block.fast_linked != 0 ? 'y' : 'n'),
                Ms(part.end - part.begin), Ms(end - block.begin), block.open ? ":open" : "");
        }
        if (parts.size() > max_listed_blocks) {
            listed += fmt::format(",+{} more", parts.size() - max_listed_blocks);
        }
        Write(state,
              fmt::format("frame={} present={} ms={:.1f} blocked_ms={:.1f} pipeline_blocked={} "
                          "blocks={}\n",
                          state.frames, Core::g_nx2_present_count.load(std::memory_order_relaxed),
                          ms, blocked_ms, pipeline_blocked ? 1 : 0,
                          listed.empty() ? "none" : listed));
    }
    state.last = now;
    std::erase_if(state.blocks, [&](const Block& b) { return !b.open && b.end <= now; });
    if (now - state.last_summary >= std::chrono::seconds{10}) {
        state.last_summary = now;
        Write(state, Summary(state, "partial", now));
    }
}

void Finish() {
    if (!Enabled()) {
        return;
    }
    State& state = GetState();
    std::scoped_lock lock{state.mutex};
    if (state.finished) {
        return;
    }
    state.finished = true;
    if (!Open(state)) {
        return;
    }
    Write(state, Summary(state, "final", Clock::now()));
    std::fclose(state.file);
    state.file = nullptr;
}

} // namespace VideoCommon::HitchLog
