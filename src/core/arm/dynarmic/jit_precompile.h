// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "common/common_types.h"

namespace Dynarmic::A64 {
struct SharedCodeCache;
struct PrecompileEntry;
} // namespace Dynarmic::A64

namespace Core::Memory {
class Memory;
}

namespace Core {

/// Keeps the guest code blocks a title's shared JIT code cache compiled in a file per title, and
/// on the next boot compiles them on background threads before the game reaches them, so the
/// first visit of an area doesn't stall the guest cores on translation.
/// EDEN_NX2_JIT_PRECOMPILE=0 turns it off.
class JitPrecompiler {
public:
    JitPrecompiler(std::shared_ptr<Dynarmic::A64::SharedCodeCache> cache, Memory::Memory& memory,
                   u64 program_id);
    ~JitPrecompiler();

    JitPrecompiler(const JitPrecompiler&) = delete;
    JitPrecompiler& operator=(const JitPrecompiler&) = delete;

    /// Loads the title's file and starts compiling it in the background. The file keeps code
    /// addresses relative to `code_base`, which moves between boots.
    void Start(u64 code_base);
    /// Writes the blocks of this run and of the loaded file. Also runs every 60 s and at exit.
    void Save();

    static bool Enabled();

private:
    void Worker(size_t index, size_t count);
    void Saver();

    std::shared_ptr<Dynarmic::A64::SharedCodeCache> m_cache;
    Memory::Memory& m_memory;
    u64 m_program_id;
    u64 m_code_base = 0;
    bool m_started = false;
    std::vector<Dynarmic::A64::PrecompileEntry> m_loaded;
    std::vector<std::thread> m_workers;
    std::thread m_saver;
    std::atomic<bool> m_stop{false};
    size_t m_worker_count = 0;
    std::atomic<size_t> m_done_workers{0};
    std::atomic<u64> m_emitted{0};
    std::atomic<u64> m_skipped{0};
    std::mutex m_save_mutex;
    std::mutex m_wait_mutex;
    std::condition_variable m_wait_cv;
};

} // namespace Core
