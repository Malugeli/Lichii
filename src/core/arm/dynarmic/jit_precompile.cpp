// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string_view>
#include <unordered_map>

#include <fmt/format.h>

#include "common/fs/fs.h"
#include "common/fs/path_util.h"
#include "common/logging.h"
#include "common/thread.h"
#include "core/arm/dynarmic/jit_precompile.h"
#include "core/memory.h"
#include "dynarmic/interface/A64/a64.h"

namespace Core {

namespace {

constexpr char Magic[8] = {'L', 'X', 'J', 'I', 'T', 'P', 'C', '1'};
constexpr u32 Version = 1;
constexpr size_t MaxEntries = 600'000;
/// Code space kept free for the game's own compiles, so precompiling never forces a full clear.
constexpr size_t ReserveBytes = 192 * 1024 * 1024;

struct FileEntry {
    u64 location;
    u64 hash;
    u32 words;
    u32 reserved;
};
static_assert(sizeof(FileEntry) == 24);

/// Location descriptors hold the PC in their low 56 bits (dynarmic A64::LocationDescriptor).
constexpr u64 PcMask = (u64{1} << 56) - 1;

u64 MovePc(u64 location, u64 delta) {
    return (location & ~PcMask) | ((location + delta) & PcMask);
}

std::filesystem::path ProfilePath(u64 program_id) {
    return Common::FS::GetEdenPath(Common::FS::EdenPath::CacheDir) / "jit" /
           fmt::format("{:016X}.bin", program_id);
}

std::vector<Dynarmic::A64::PrecompileEntry> LoadProfile(const std::filesystem::path& path) {
    std::vector<Dynarmic::A64::PrecompileEntry> entries;
    std::ifstream file{path, std::ios::binary};
    if (!file) {
        return entries;
    }
    char magic[8]{};
    u32 version = 0;
    u32 count = 0;
    file.read(magic, sizeof(magic));
    file.read(reinterpret_cast<char*>(&version), sizeof(version));
    file.read(reinterpret_cast<char*>(&count), sizeof(count));
    if (!file || std::memcmp(magic, Magic, sizeof(Magic)) != 0 || version != Version ||
        count > MaxEntries) {
        LOG_WARNING(Core_ARM, "JIT precompile: ignoring {} (wrong header)", path.string());
        return entries;
    }
    std::vector<FileEntry> raw(count);
    file.read(reinterpret_cast<char*>(raw.data()), std::streamsize(raw.size() * sizeof(FileEntry)));
    if (!file) {
        LOG_WARNING(Core_ARM, "JIT precompile: ignoring {} (truncated)", path.string());
        return entries;
    }
    entries.reserve(raw.size());
    for (const FileEntry& e : raw) {
        entries.push_back({e.location, e.hash, e.words});
    }
    return entries;
}

} // namespace

bool JitPrecompiler::Enabled() {
    const char* env = std::getenv("EDEN_NX2_JIT_PRECOMPILE");
    return !(env && std::string_view{env} == "0");
}

JitPrecompiler::JitPrecompiler(std::shared_ptr<Dynarmic::A64::SharedCodeCache> cache,
                               Memory::Memory& memory, u64 program_id)
    : m_cache{std::move(cache)}, m_memory{memory}, m_program_id{program_id} {}

JitPrecompiler::~JitPrecompiler() {
    {
        std::scoped_lock lock{m_wait_mutex};
        m_stop.store(true);
    }
    m_wait_cv.notify_all();
    for (auto& worker : m_workers) {
        worker.join();
    }
    if (m_saver.joinable()) {
        m_saver.join();
    }
    Save();
}

void JitPrecompiler::Start(u64 code_base) {
    if (!m_cache || m_program_id == 0) {
        return;
    }
    m_code_base = code_base;
    m_started = true;
    m_loaded = LoadProfile(ProfilePath(m_program_id));
    for (auto& e : m_loaded) {
        e.location = MovePc(e.location, code_base);
    }
    const size_t hw = std::max(1u, std::thread::hardware_concurrency());
    const size_t count = m_loaded.empty() ? 0 : std::clamp<size_t>(hw / 6, 1, 3);
    LOG_INFO(Core_ARM, "JIT precompile: {} blocks from the last runs of {:016X}, {} threads",
             m_loaded.size(), m_program_id, count);
    m_worker_count = count;
    for (size_t i = 0; i < count; ++i) {
        m_workers.emplace_back([this, i, count] { Worker(i, count); });
    }
    m_saver = std::thread([this] { Saver(); });
}

void JitPrecompiler::Worker(size_t index, size_t count) {
    Common::SetCurrentThreadName(fmt::format("JitPrecompile{}", index).c_str());
    Common::SetCurrentThreadPriority(Common::ThreadPriority::Low);

    // The cache is set up by the first Jit that uses it.
    for (int i = 0; i < 200 && !m_stop.load(); ++i) {
        if (Dynarmic::A64::IsSharedCodeCacheReady(m_cache.get())) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    if (!Dynarmic::A64::IsSharedCodeCacheReady(m_cache.get())) {
        m_done_workers.fetch_add(1);
        return;
    }

    const auto read_code = [this](u64 vaddr) -> std::optional<u32> {
        if ((vaddr >> 48) != 0 || (vaddr & 3) != 0) {
            return std::nullopt;
        }
        const u8* const ptr = m_memory.GetPointerSilent(vaddr);
        if (!ptr) {
            return std::nullopt;
        }
        u32 word;
        std::memcpy(&word, ptr, sizeof(word));
        return word;
    };
    const std::function<std::optional<u32>(u64)> read_fn{read_code};

    const auto start = std::chrono::steady_clock::now();
    std::vector<size_t> skipped;
    for (size_t i = index; i < m_loaded.size() && !m_stop.load(); i += count) {
        if (Dynarmic::A64::PrecompileBlock(m_cache.get(), m_loaded[i], read_fn, ReserveBytes)) {
            m_emitted.fetch_add(1, std::memory_order_relaxed);
        } else {
            skipped.push_back(i);
        }
    }
    LOG_INFO(Core_ARM, "JIT precompile thread {}: first pass in {} ms, {} blocks left for later",
             index,
             std::chrono::duration_cast<std::chrono::milliseconds>(
                 std::chrono::steady_clock::now() - start)
                 .count(),
             skipped.size());
    // Modules the game maps later (NROs) can't be read at boot: try their blocks once more.
    {
        std::unique_lock lock{m_wait_mutex};
        m_wait_cv.wait_for(lock, std::chrono::seconds(30), [this] { return m_stop.load(); });
    }
    for (const size_t i : skipped) {
        if (m_stop.load()) {
            break;
        }
        if (Dynarmic::A64::PrecompileBlock(m_cache.get(), m_loaded[i], read_fn, ReserveBytes)) {
            m_emitted.fetch_add(1, std::memory_order_relaxed);
        } else {
            m_skipped.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (m_done_workers.fetch_add(1) + 1 == m_worker_count) {
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - start)
                            .count();
        LOG_INFO(Core_ARM,
                 "JIT precompile: {} of {} blocks compiled ahead, done after {} ms ({} already there, "
                 "changed or unmapped){}",
                 m_emitted.load(), m_loaded.size(), ms, m_skipped.load(),
                 m_stop.load() ? ", stopped early" : "");
    }
}

void JitPrecompiler::Saver() {
    Common::SetCurrentThreadName("JitProfileSave");
    std::unique_lock lock{m_wait_mutex};
    while (!m_stop.load()) {
        m_wait_cv.wait_for(lock, std::chrono::seconds(60), [this] { return m_stop.load(); });
        if (m_stop.load()) {
            break;
        }
        lock.unlock();
        Save();
        lock.lock();
    }
}

void JitPrecompiler::Save() {
    if (!m_started) {
        return;
    }
    std::scoped_lock save_lock{m_save_mutex};
    const auto compiled = Dynarmic::A64::GetCompiledBlocks(m_cache.get());
    if (compiled.empty()) {
        return;
    }
    // Earlier runs' blocks first, in their order, then this run's new ones; a block whose code
    // changed takes this run's hash.
    std::vector<FileEntry> out;
    out.reserve(m_loaded.size() + compiled.size());
    std::unordered_map<u64, size_t> index;
    index.reserve(out.capacity());
    const auto add = [&](const Dynarmic::A64::PrecompileEntry& e) {
        const auto [it, inserted] = index.try_emplace(e.location, out.size());
        const FileEntry entry{MovePc(e.location, u64{0} - m_code_base), e.hash, e.words, 0};
        if (inserted) {
            out.push_back(entry);
        } else {
            out[it->second] = entry;
        }
    };
    for (const auto& e : m_loaded) {
        add(e);
    }
    for (const auto& e : compiled) {
        add(e);
    }
    if (out.size() > MaxEntries) {
        out.resize(MaxEntries);
    }

    const auto path = ProfilePath(m_program_id);
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    auto tmp = path;
    tmp += ".tmp";
    {
        std::ofstream file{tmp, std::ios::binary | std::ios::trunc};
        const u32 count = static_cast<u32>(out.size());
        file.write(Magic, sizeof(Magic));
        file.write(reinterpret_cast<const char*>(&Version), sizeof(Version));
        file.write(reinterpret_cast<const char*>(&count), sizeof(count));
        file.write(reinterpret_cast<const char*>(out.data()),
                   std::streamsize(out.size() * sizeof(FileEntry)));
        if (!file) {
            LOG_WARNING(Core_ARM, "JIT precompile: could not write {}", tmp.string());
            return;
        }
    }
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        LOG_WARNING(Core_ARM, "JIT precompile: could not replace {}: {}", path.string(),
                    ec.message());
        return;
    }
    LOG_DEBUG(Core_ARM, "JIT precompile: saved {} blocks to {}", out.size(), path.string());
}

} // namespace Core
