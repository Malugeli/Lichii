// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <fmt/format.h>

#include "common/common_types.h"

/// The AMD Vulkan driver's own pipeline cache files (%LOCALAPPDATA%\AMD\VkCache\*.parc), read
/// for the precompile's size accounting and its cache-size guard. Nothing here writes them.
///
/// Measured on 2.0.416 (round 10/11): one file per executable path (name = path hash + device
/// hash), grown in 64 MiB steps, a 32-byte "FOTR" footer at the end (entry count at +4), the
/// unused part of the last step zero. At 4,362,076,160 B (4160 MiB) the driver stops growing the
/// file and overwrites it from the start (oldest entries first); a process that opens a full file
/// starts a _1 sibling, and both are read.
namespace Vulkan::DriverCacheFiles {

/// Size at which the driver wraps a cache file (measured, rounds 9 and 10)
constexpr u64 WrapBytes = 4'362'076'160ULL;

struct File {
    std::string name;
    u64 size{};
    u64 used{};     ///< Bytes before the zero gap ahead of the footer
    s64 entries{-1}; ///< Footer entry count, -1 without a footer
};

/// EDEN_NX2_DRIVER_CACHE_DIR (Vulkan::OpenLibrary): the driver's cache files are there
[[nodiscard]] inline bool Redirected() {
    const char* const dir = std::getenv("EDEN_NX2_DRIVER_CACHE_DIR");
    const char* const own = std::getenv("AMD_VK_PIPELINE_CACHE_PATH");
    return dir != nullptr && dir[0] != '\0' && own != nullptr && std::string_view{own} == dir;
}

/// EDEN_NX2_DRIVER_CACHE_SEAL_MIB: earlier files are read-only shards, only the new one grows
[[nodiscard]] inline bool Sealing() {
    const char* const seal = std::getenv("EDEN_NX2_DRIVER_CACHE_SEAL_MIB");
    return Redirected() && seal != nullptr && std::strtoull(seal, nullptr, 10) != 0;
}

inline std::filesystem::path Directory() {
    if (Redirected()) {
        return std::filesystem::path{std::getenv("EDEN_NX2_DRIVER_CACHE_DIR")};
    }
    const char* const local = std::getenv("LOCALAPPDATA");
    if (local == nullptr) {
        return {};
    }
    return std::filesystem::path{local} / "AMD" / "VkCache";
}

/// Used bytes of one cache file: everything before the zero run that precedes the footer.
inline File Read(const std::filesystem::path& path) {
    File file;
    file.name = path.filename().string();
    std::error_code ec;
    file.size = std::filesystem::file_size(path, ec);
    if (ec || file.size < 32) {
        return file;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return file;
    }
    char footer[32];
    in.seekg(static_cast<std::streamoff>(file.size - 32));
    in.read(footer, sizeof(footer));
    u64 end = file.size;
    if (in && std::memcmp(footer, "FOTR", 4) == 0) {
        end = file.size - 32;
        u32 count;
        std::memcpy(&count, footer + 4, sizeof(count));
        file.entries = count;
    }
    constexpr u64 Block = 1ULL << 20;
    std::vector<char> buffer(Block);
    u64 pos = end;
    while (pos > 0) {
        const u64 start = pos > Block ? pos - Block : 0;
        in.clear();
        in.seekg(static_cast<std::streamoff>(start));
        in.read(buffer.data(), static_cast<std::streamsize>(pos - start));
        if (!in) {
            break;
        }
        for (u64 i = pos - start; i > 0; --i) {
            if (buffer[i - 1] != 0) {
                file.used = start + i;
                return file;
            }
        }
        pos = start;
    }
    return file;
}

/// Every .parc file whose name starts with `prefix` (empty: all), sorted by name.
inline std::vector<File> Scan(const std::string& prefix = {}) {
    std::vector<File> files;
    std::error_code ec;
    const auto dir = Directory();
    if (dir.empty()) {
        return files;
    }
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        const auto name = entry.path().filename().string();
        if (entry.path().extension() != ".parc" || !name.starts_with(prefix)) {
            continue;
        }
        files.push_back(Read(entry.path()));
    }
    std::ranges::sort(files, {}, &File::name);
    return files;
}

inline std::string Text(const std::vector<File>& files) {
    std::string text;
    for (const File& f : files) {
        text += fmt::format(" {}:size={}:used={}:entries={}", f.name, f.size, f.used, f.entries);
    }
    return text.empty() ? std::string{" none"} : text;
}

/// The stem of a cache file name without a _N sibling suffix: "4EF7..BE17" for "4EF7..BE17_1".
inline std::string Stem(const std::string& name) {
    std::string stem = name.substr(0, name.rfind('.'));
    if (const auto underscore = stem.rfind('_'); underscore != std::string::npos) {
        stem.resize(underscore);
    }
    return stem;
}

inline const File* Find(const std::vector<File>& files, const std::string& name) {
    for (const File& f : files) {
        if (f.name == name) {
            return &f;
        }
    }
    return nullptr;
}

/// The file that grew most between two scans (the one this process writes), or none.
inline std::optional<File> Grown(const std::vector<File>& before, const std::vector<File>& after,
                                 u64& grown_bytes) {
    std::optional<File> best;
    grown_bytes = 0;
    for (const File& f : after) {
        const File* const old = Find(before, f.name);
        const u64 was = old ? old->used : 0;
        if (f.used > was && f.used - was > grown_bytes) {
            grown_bytes = f.used - was;
            best = f;
        }
    }
    return best;
}

/// Cache-size guard (round 11). The precompile records which driver cache file it wrote and how
/// full it left it (graphics-precompile.drivercache beside the marker). At the next title load:
/// - the recorded file is gone, or it reached WrapBytes since (the driver wrapped it and
///   overwrote its oldest entries, the precompile's first): the precompile counts as evicted and
///   runs again (into the newest file: a full file makes the driver start a _N sibling at open);
/// - headroom (WrapBytes - used) below the reserve: LowHeadroom() is set; optional writers (the
///   background whole-pipeline replacement) stop.
struct Sidecar {
    std::string file;
    u64 used_before{};
    u64 used_after{};
    u64 size_after{};
};

inline std::optional<Sidecar> ReadSidecar(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) {
        return std::nullopt;
    }
    Sidecar s;
    std::string key;
    while (in >> key) {
        if (key == "file") {
            in >> s.file;
        } else if (key == "used_before") {
            in >> s.used_before;
        } else if (key == "used_after") {
            in >> s.used_after;
        } else if (key == "size_after") {
            in >> s.size_after;
        }
    }
    if (s.file.empty()) {
        return std::nullopt;
    }
    return s;
}

inline void WriteSidecar(const std::filesystem::path& path, const Sidecar& s) {
    std::ofstream out(path, std::ios::trunc);
    out << "file " << s.file << "\nused_before " << s.used_before << "\nused_after "
        << s.used_after << "\nsize_after " << s.size_after << "\n";
}

/// EDEN_NX2_DRIVER_CACHE_RESERVE_MIB (default 512): headroom below which LowHeadroom is set
inline u64 ReserveBytes() {
    static const u64 reserve = [] {
        const char* const value = std::getenv("EDEN_NX2_DRIVER_CACHE_RESERVE_MIB");
        return (value ? std::strtoull(value, nullptr, 10) : 512ULL) << 20;
    }();
    return reserve;
}

/// Precompile byte budget (EDEN_NX2_PRECOMPILE_DRIVER_BUDGET=0 turns it off). Only what the cache
/// files grew since the precompile started counts, against the space the limits left at its
/// start: a precompile that finds its libraries in the cache adds nothing and never stops, one
/// that adds stops before either limit is passed, so neither the driver's wrap nor its folder
/// pruning evicts:
/// - file: no cache file that grew during the precompile may reach WrapBytes - ReserveBytes()
///   (the wrap overwrites the oldest entries, the precompile's own);
/// - folder: all cache files together stay below EDEN_NX2_DRIVER_CACHE_FOLDER_MIB (default 4160).
///   On 2026-12-09 the driver deleted 7 of 11 other cache files when a 3.6 GB precompile file
///   brought the folder to ~4.9 GB; the folder's exact limit is not measured, the default assumes
///   the per-file wrap size.
/// File sizes only (64 MiB steps, never below the used bytes), cheap enough to poll.
struct Budget {
    bool enabled{};
    u64 file_limit{};
    u64 folder_limit{};
    std::unordered_map<std::string, u64> sizes_before;
    u64 folder_before{};

    static std::unordered_map<std::string, u64> Sizes() {
        std::unordered_map<std::string, u64> sizes;
        std::error_code ec;
        const auto dir = Directory();
        if (dir.empty()) {
            return sizes;
        }
        for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
            if (entry.path().extension() == ".parc") {
                std::error_code size_ec;
                const u64 size = entry.file_size(size_ec);
                sizes.emplace(entry.path().filename().string(), size_ec ? 0 : size);
            }
        }
        return sizes;
    }

    static Budget Start() {
        Budget b;
        const char* const off = std::getenv("EDEN_NX2_PRECOMPILE_DRIVER_BUDGET");
        b.enabled = !Directory().empty() && (off == nullptr || std::string_view{off} != "0");
        const char* const folder = std::getenv("EDEN_NX2_DRIVER_CACHE_FOLDER_MIB");
        b.folder_limit = folder ? std::strtoull(folder, nullptr, 10) << 20 : WrapBytes;
        if (Sealing() && folder == nullptr) {
            // Read-only shards can't be wrapped over or pruned: only the file limit counts
            b.folder_limit = ~0ULL;
        }
        b.file_limit = WrapBytes > ReserveBytes() ? WrapBytes - ReserveBytes() : 0;
        b.sizes_before = Sizes();
        for (const auto& [name, size] : b.sizes_before) {
            b.folder_before += size;
        }
        return b;
    }

    /// The folder's space below its limit when the precompile started
    u64 FolderSpace() const {
        return folder_before < folder_limit ? folder_limit - folder_before : 0;
    }

    /// Bytes the precompile may still add, which limit that is, and what the files grew so far
    u64 Left(const char** limited_by = nullptr, u64* grown_out = nullptr) const {
        u64 grown = 0;
        u64 largest_grown = 0;
        for (const auto& [name, size] : Sizes()) {
            const auto it = sizes_before.find(name);
            const u64 was = it == sizes_before.end() ? 0 : it->second;
            if (size > was) {
                grown += size - was;
                largest_grown = std::max(largest_grown, size);
            }
        }
        const u64 folder_space = FolderSpace();
        const u64 folder_left = grown < folder_space ? folder_space - grown : 0;
        const u64 file_left = largest_grown == 0             ? ~0ULL
                              : largest_grown < file_limit ? file_limit - largest_grown
                                                           : 0;
        if (limited_by != nullptr) {
            *limited_by = folder_left <= file_left ? "folder" : "file";
        }
        if (grown_out != nullptr) {
            *grown_out = grown;
        }
        return std::min(folder_left, file_left);
    }

    /// Whether the precompile stops now: it grew a cache file, and less than one growth step of
    /// the driver's file (64 MiB) is left. Without growth nothing can be evicted.
    bool Exhausted(const char** limited_by = nullptr, u64* left_out = nullptr) const {
        static constexpr u64 Margin = 64ULL << 20;
        u64 grown = 0;
        const u64 left = Left(limited_by, &grown);
        if (left_out != nullptr) {
            *left_out = left;
        }
        return grown != 0 && left <= Margin;
    }
};

/// The guarded file (set by the guard at title load or by the precompile), empty when unknown
inline std::string& GuardedFile() {
    static std::string name;
    return name;
}

inline std::atomic<bool>& LowHeadroomFlag() {
    static std::atomic<bool> flag{};
    return flag;
}

/// Headroom of the guarded file now (re-read at most every 2 s); ~0 when no file is known.
inline u64 GuardedHeadroom() {
    static std::mutex mutex;
    static std::chrono::steady_clock::time_point last{};
    static u64 headroom = ~0ULL;
    std::scoped_lock lock{mutex};
    const auto now = std::chrono::steady_clock::now();
    if (GuardedFile().empty() || now - last < std::chrono::seconds{2}) {
        return headroom;
    }
    last = now;
    const File f = Read(Directory() / GuardedFile());
    headroom = f.size >= WrapBytes ? 0 : (f.used < WrapBytes ? WrapBytes - f.used : 0);
    if (headroom < ReserveBytes()) {
        LowHeadroomFlag() = true;
    }
    return headroom;
}

} // namespace Vulkan::DriverCacheFiles
