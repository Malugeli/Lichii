// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "common/logging.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

/// EDEN_NX2_LIBRARY_BINARIES=capture|load|both, file EDEN_NX2_LIBRARY_BINARIES_FILE: the
/// pre-rasterization and fragment shader libraries (GPL) kept as VK_KHR_pipeline_binary data in a
/// file of our own, keyed by the driver's key of the library's create info (vkGetPipelineKeyKHR).
///   capture: each library is built with VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR and its
///            binaries are kept; Save() writes them.
///   load:    a library whose key is in the file is created from the binaries; else built as usual.
///   both:    load, and capture what was not in the file.
/// Unset: nothing changes (Create is the plain vkCreateGraphicsPipelines call).
namespace Vulkan::LibraryBinaries {

enum class Mode : u8 { Off, Capture, Load, Both, Probe };

inline Mode GetMode() {
    static const Mode mode = [] {
        const char* value = std::getenv("EDEN_NX2_LIBRARY_BINARIES");
        if (value == nullptr) {
            return Mode::Off;
        }
        const std::string_view text{value};
        return text == "capture" ? Mode::Capture
               : text == "load"  ? Mode::Load
               : text == "both"  ? Mode::Both
               : text == "probe" ? Mode::Probe
                                 : Mode::Off;
    }();
    return mode;
}

inline bool Loads() {
    return GetMode() == Mode::Load || GetMode() == Mode::Both;
}
inline bool Captures() {
    return GetMode() == Mode::Capture || GetMode() == Mode::Both || GetMode() == Mode::Probe;
}

namespace Detail {

struct Span {
    size_t offset;
    size_t size;
};

struct State {
    const vk::DeviceDispatch* dld{};
    VkDevice device{};
    std::filesystem::path path;
    std::vector<u8> file_data;                    ///< The loaded file, immutable after Init
    std::unordered_map<std::string, Span> loaded; ///< Key -> blob in file_data
    std::mutex mutex;
    std::unordered_map<std::string, std::vector<u8>> captured; ///< Key -> blob, this process
    std::atomic<u64> key_ok{}, key_fail{}, key_ns{};
    std::atomic<u64> hit{}, hit_fail_binaries{}, hit_fail_pipeline{}, hit_ns{}, miss{};
    std::atomic<u64> captured_count{}, capture_dup{}, capture_create_fail{}, capture_get_fail{};
    std::atomic<u64> captured_bytes{}, capture_ns{}, plain{};
    std::atomic<u64> binaries_per_capture_max{};
    std::atomic<u32> logged{};
    std::atomic<u64> probe_ok{}, probe_fail{}, probe_ok_pre{}, probe_ok_frag{}, calls{};
    std::atomic<u64> plain_fail{};
};

inline State& Get() {
    static State state;
    return state;
}

inline u64 NsSince(std::chrono::steady_clock::time_point begin) {
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now() - begin)
                                .count());
}

inline const VkGraphicsPipelineLibraryCreateInfoEXT* FindLibrary(const void* next) {
    for (auto* item = static_cast<const VkBaseInStructure*>(next); item; item = item->pNext) {
        if (item->sType == VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT) {
            return reinterpret_cast<const VkGraphicsPipelineLibraryCreateInfoEXT*>(item);
        }
    }
    return nullptr;
}

template <typename T>
void Put(std::vector<u8>& out, const T& value) {
    const auto* bytes = reinterpret_cast<const u8*>(&value);
    out.insert(out.end(), bytes, bytes + sizeof(T));
}

template <typename T>
bool Take(const u8*& at, const u8* end, T& value) {
    if (static_cast<size_t>(end - at) < sizeof(T)) {
        return false;
    }
    std::memcpy(&value, at, sizeof(T));
    at += sizeof(T);
    return true;
}

/// Blob: u32 count, then per binary u32 key size, key, u64 data size, data
struct Decoded {
    std::vector<VkPipelineBinaryKeyKHR> keys;
    std::vector<VkPipelineBinaryDataKHR> data;
};

inline bool Decode(const u8* at, size_t size, Decoded& out) {
    const u8* end = at + size;
    u32 count = 0;
    if (!Take(at, end, count) || count == 0 || count > 64) {
        return false;
    }
    out.keys.resize(count);
    out.data.resize(count);
    for (u32 i = 0; i < count; ++i) {
        u32 key_size = 0;
        u64 data_size = 0;
        if (!Take(at, end, key_size) || key_size > VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR ||
            static_cast<size_t>(end - at) < key_size) {
            return false;
        }
        out.keys[i] = {.sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR, .keySize = key_size};
        std::memcpy(out.keys[i].key, at, key_size);
        at += key_size;
        if (!Take(at, end, data_size) || static_cast<u64>(end - at) < data_size) {
            return false;
        }
        out.data[i] = {.dataSize = static_cast<size_t>(data_size),
                       .pData = const_cast<u8*>(at)};
        at += data_size;
    }
    return true;
}

inline void LogFirst(const std::string& text) {
    if (Get().logged.fetch_add(1, std::memory_order_relaxed) < 40) {
        LOG_INFO(Render_Vulkan, "LIBRARY BINARIES {}", text);
    }
}

/// Captures the binaries of `pipeline` (built with the capture flag) into a blob
inline VkResult Capture(const vk::DeviceDispatch& dld, VkDevice device, VkPipeline pipeline,
                        std::vector<u8>& blob, u32& count_out) {
    const VkPipelineBinaryCreateInfoKHR binary_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR,
        .pipeline = pipeline,
    };
    VkPipelineBinaryHandlesInfoKHR handles{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR,
    };
    VkResult result = dld.vkCreatePipelineBinariesKHR(device, &binary_ci, nullptr, &handles);
    if (result != VK_SUCCESS) {
        return result;
    }
    count_out = handles.pipelineBinaryCount;
    if (handles.pipelineBinaryCount == 0 || handles.pipelineBinaryCount > 64) {
        return VK_ERROR_UNKNOWN;
    }
    std::vector<VkPipelineBinaryKHR> binaries(handles.pipelineBinaryCount, VK_NULL_HANDLE);
    handles.pPipelineBinaries = binaries.data();
    result = dld.vkCreatePipelineBinariesKHR(device, &binary_ci, nullptr, &handles);
    if (result == VK_SUCCESS) {
        Put(blob, static_cast<u32>(binaries.size()));
        for (const VkPipelineBinaryKHR binary : binaries) {
            const VkPipelineBinaryDataInfoKHR data_info{
                .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_DATA_INFO_KHR,
                .pipelineBinary = binary,
            };
            VkPipelineBinaryKeyKHR key{.sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR};
            size_t size = 0;
            result = dld.vkGetPipelineBinaryDataKHR(device, &data_info, &key, &size, nullptr);
            if (result != VK_SUCCESS || size == 0) {
                result = result != VK_SUCCESS ? result : VK_ERROR_UNKNOWN;
                break;
            }
            std::vector<u8> data(size);
            result = dld.vkGetPipelineBinaryDataKHR(device, &data_info, &key, &size, data.data());
            if (result != VK_SUCCESS) {
                break;
            }
            Put(blob, static_cast<u32>(key.keySize));
            blob.insert(blob.end(), key.key, key.key + key.keySize);
            Put(blob, static_cast<u64>(size));
            blob.insert(blob.end(), data.begin(), data.begin() + static_cast<ptrdiff_t>(size));
        }
    }
    for (const VkPipelineBinaryKHR binary : binaries) {
        if (binary != VK_NULL_HANDLE) {
            dld.vkDestroyPipelineBinaryKHR(device, binary, nullptr);
        }
    }
    return result;
}

/// Creates the library from a blob; `stage` names the failing call (1 binaries, 2 pipeline)
inline VkResult FromBlob(const vk::DeviceDispatch& dld, VkDevice device,
                         const VkGraphicsPipelineCreateInfo& ci, const u8* blob, size_t size,
                         VkPipeline* out, int& stage) {
    Decoded decoded;
    stage = 0;
    if (!Decode(blob, size, decoded)) {
        return VK_ERROR_UNKNOWN;
    }
    const u32 count = static_cast<u32>(decoded.keys.size());
    const VkPipelineBinaryKeysAndDataKHR keys_and_data{
        .binaryCount = count,
        .pPipelineBinaryKeys = decoded.keys.data(),
        .pPipelineBinaryData = decoded.data.data(),
    };
    const VkPipelineBinaryCreateInfoKHR binary_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR,
        .pKeysAndDataInfo = &keys_and_data,
    };
    std::vector<VkPipelineBinaryKHR> binaries(count, VK_NULL_HANDLE);
    VkPipelineBinaryHandlesInfoKHR handles{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR,
        .pipelineBinaryCount = count,
        .pPipelineBinaries = binaries.data(),
    };
    stage = 1;
    VkResult result = dld.vkCreatePipelineBinariesKHR(device, &binary_ci, nullptr, &handles);
    if (result == VK_SUCCESS) {
        stage = 2;
        const VkPipelineBinaryInfoKHR binary_info{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR,
            .pNext = ci.pNext,
            .binaryCount = count,
            .pPipelineBinaries = binaries.data(),
        };
        VkGraphicsPipelineCreateInfo from_binaries = ci;
        from_binaries.pNext = &binary_info;
        result = dld.vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &from_binaries, nullptr,
                                               out);
    }
    for (const VkPipelineBinaryKHR binary : binaries) {
        if (binary != VK_NULL_HANDLE) {
            dld.vkDestroyPipelineBinaryKHR(device, binary, nullptr);
        }
    }
    return result;
}

} // namespace Detail

inline void LogCounts(std::string_view when);

/// Called once with the device (PipelineCache); loads the file in load/both mode.
inline void Init(const vk::DeviceDispatch& dld, VkDevice device, bool binaries_enabled) {
    if (GetMode() == Mode::Off) {
        return;
    }
    Detail::State& s = Detail::Get();
    s.dld = &dld;
    s.device = device;
    const char* file = std::getenv("EDEN_NX2_LIBRARY_BINARIES_FILE");
    s.path = file ? std::filesystem::path{file} : std::filesystem::path{};
    if (!binaries_enabled || !dld.vkGetPipelineKeyKHR || !dld.vkCreatePipelineBinariesKHR) {
        LOG_WARNING(Render_Vulkan, "LIBRARY BINARIES: VK_KHR_pipeline_binary not enabled, off");
        s.dld = nullptr;
        return;
    }
    if (!Loads() || s.path.empty()) {
        LOG_INFO(Render_Vulkan, "LIBRARY BINARIES init mode={} file={} (no load)",
                 static_cast<int>(GetMode()), s.path.string());
        return;
    }
    const auto begin = std::chrono::steady_clock::now();
    std::ifstream in(s.path, std::ios::binary | std::ios::ate);
    if (!in) {
        LOG_INFO(Render_Vulkan, "LIBRARY BINARIES load: no file {}", s.path.string());
        return;
    }
    const auto size = static_cast<size_t>(in.tellg());
    in.seekg(0);
    s.file_data.resize(size);
    in.read(reinterpret_cast<char*>(s.file_data.data()), static_cast<std::streamsize>(size));
    const u64 read_ns = Detail::NsSince(begin);
    const auto parse_begin = std::chrono::steady_clock::now();
    const u8* at = s.file_data.data();
    const u8* end = at + s.file_data.size();
    char magic[8]{};
    u64 count = 0;
    bool ok = static_cast<size_t>(end - at) >= 8;
    if (ok) {
        std::memcpy(magic, at, 8);
        at += 8;
        ok = std::memcmp(magic, "LBIN0001", 8) == 0 && Detail::Take(at, end, count);
    }
    for (u64 i = 0; ok && i < count; ++i) {
        u32 key_size = 0;
        u64 blob_size = 0;
        ok = Detail::Take(at, end, key_size) && static_cast<size_t>(end - at) >= key_size;
        if (!ok) {
            break;
        }
        std::string key(reinterpret_cast<const char*>(at), key_size);
        at += key_size;
        ok = Detail::Take(at, end, blob_size) && static_cast<u64>(end - at) >= blob_size;
        if (!ok) {
            break;
        }
        s.loaded.emplace(std::move(key),
                         Detail::Span{static_cast<size_t>(at - s.file_data.data()),
                                      static_cast<size_t>(blob_size)});
        at += blob_size;
    }
    LOG_INFO(Render_Vulkan,
             "LIBRARY BINARIES load file={} bytes={} entries={} ok={} read_ms={:.1f} "
             "index_ms={:.1f} total_ms={:.1f}",
             s.path.string(), size, s.loaded.size(), ok, read_ns / 1e6,
             Detail::NsSince(parse_begin) / 1e6, Detail::NsSince(begin) / 1e6);
}

inline bool Active() {
    return GetMode() != Mode::Off && Detail::Get().dld != nullptr;
}

/// vkCreateGraphicsPipelines for one create info, through the library binaries where it applies
inline VkResult Create(const vk::DeviceDispatch& dld, VkDevice device,
                       const VkGraphicsPipelineCreateInfo& ci, VkPipelineCache cache,
                       VkPipeline* out) {
    Detail::State& s = Detail::Get();
    const VkGraphicsPipelineLibraryCreateInfoEXT* library =
        Active() ? Detail::FindLibrary(ci.pNext) : nullptr;
    constexpr VkGraphicsPipelineLibraryFlagsEXT shader_libraries =
        VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT |
        VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT;
    if (library == nullptr || (library->flags & shader_libraries) == 0) {
        return dld.vkCreateGraphicsPipelines(device, cache, 1, &ci, nullptr, out);
    }
    if (const u64 call = ++s.calls; call % 500 == 0) {
        LogCounts(fmt::format("progress calls={}", call));
    }
    const auto key_begin = std::chrono::steady_clock::now();
    const VkPipelineCreateInfoKHR key_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_INFO_KHR,
        .pNext = const_cast<VkGraphicsPipelineCreateInfo*>(&ci),
    };
    VkPipelineBinaryKeyKHR driver_key{.sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR};
    const VkResult key_result = dld.vkGetPipelineKeyKHR(device, &key_info, &driver_key);
    s.key_ns += Detail::NsSince(key_begin);
    if (key_result != VK_SUCCESS || driver_key.keySize == 0 ||
        driver_key.keySize > VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR) {
        ++s.key_fail;
        Detail::LogFirst(fmt::format("vkGetPipelineKeyKHR failed result={} size={} lib={:x}",
                                     static_cast<int>(key_result), driver_key.keySize,
                                     library->flags));
        ++s.plain;
        return dld.vkCreateGraphicsPipelines(device, cache, 1, &ci, nullptr, out);
    }
    ++s.key_ok;
    std::string key(reinterpret_cast<const char*>(driver_key.key), driver_key.keySize);
    key.push_back(static_cast<char>(library->flags));
    // EDEN_NX2_LIBRARY_BINARIES_KEYDIAG=<n>: for the first n libraries, which create-info fields
    // change the driver's key (each field replaced or dropped, key compared)
    static const u32 keydiag = [] {
        const char* value = std::getenv("EDEN_NX2_LIBRARY_BINARIES_KEYDIAG");
        return value ? static_cast<u32>(std::strtoul(value, nullptr, 10)) : 0U;
    }();
    static std::atomic<u32> keydiag_done{};
    if (keydiag != 0 && keydiag_done.fetch_add(1) < keydiag) {
        static std::mutex first_mutex;
        static VkRenderPass first_rp{};
        static VkPipelineLayout first_layout{};
        {
            std::scoped_lock lock{first_mutex};
            if (first_rp == VK_NULL_HANDLE) {
                first_rp = ci.renderPass;
                first_layout = ci.layout;
            }
        }
        const auto key_of = [&](const VkGraphicsPipelineCreateInfo& changed) {
            const VkPipelineCreateInfoKHR info{
                .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_INFO_KHR,
                .pNext = const_cast<VkGraphicsPipelineCreateInfo*>(&changed),
            };
            VkPipelineBinaryKeyKHR k{.sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR};
            if (dld.vkGetPipelineKeyKHR(device, &info, &k) != VK_SUCCESS) {
                return std::string{"fail"};
            }
            return std::string(reinterpret_cast<const char*>(k.key), k.keySize);
        };
        const std::string base = key.substr(0, key.size() - 1);
        const auto same = [&](const VkGraphicsPipelineCreateInfo& changed) {
            const std::string other = key_of(changed);
            return other == "fail" ? 'F' : other == base ? '=' : 'X';
        };
        VkGraphicsPipelineCreateInfo c = ci;
        std::string text;
        c.pTessellationState = ci.pTessellationState ? nullptr : ci.pTessellationState;
        text += fmt::format(" tess({})={}", ci.pTessellationState != nullptr, same(c));
        c = ci;
        c.renderPass = first_rp;
        text += fmt::format(" rp(other={})={}", first_rp != ci.renderPass, same(c));
        c = ci;
        c.layout = first_layout;
        text += fmt::format(" layout(other={})={}", first_layout != ci.layout, same(c));
        c = ci;
        c.pDynamicState = nullptr;
        text += fmt::format(" dyn={}", same(c));
        c = ci;
        c.pViewportState = nullptr;
        text += fmt::format(" vp={}", same(c));
        c = ci;
        c.pMultisampleState = nullptr;
        text += fmt::format(" ms={}", same(c));
        c = ci;
        c.pDepthStencilState = nullptr;
        text += fmt::format(" ds={}", same(c));
        c = ci;
        c.pRasterizationState = nullptr;
        text += fmt::format(" rast={}", same(c));
        const auto hex = [](const std::string& bytes) {
            std::string out;
            for (const char b : bytes) {
                out += fmt::format("{:02x}", static_cast<u8>(b));
            }
            return out;
        };
        LOG_INFO(Render_Vulkan, "LIBKEY lib={:x} key={} in_file={}{}", library->flags, hex(base),
                 s.loaded.contains(key), text);
    }
    if (Loads()) {
        const u8* blob = nullptr;
        size_t blob_size = 0;
        if (const auto it = s.loaded.find(key); it != s.loaded.end()) {
            blob = s.file_data.data() + it->second.offset;
            blob_size = it->second.size;
        }
        std::vector<u8> captured_copy;
        if (blob == nullptr && GetMode() == Mode::Both) {
            std::scoped_lock lock{s.mutex};
            if (const auto it = s.captured.find(key); it != s.captured.end()) {
                captured_copy = it->second;
                blob = captured_copy.data();
                blob_size = captured_copy.size();
            }
        }
        if (blob != nullptr) {
            const auto begin = std::chrono::steady_clock::now();
            int stage = 0;
            const VkResult result = Detail::FromBlob(dld, device, ci, blob, blob_size, out, stage);
            if (result == VK_SUCCESS) {
                ++s.hit;
                s.hit_ns += Detail::NsSince(begin);
                return result;
            }
            ++(stage == 1 ? s.hit_fail_binaries : s.hit_fail_pipeline);
            Detail::LogFirst(fmt::format("create from binaries failed result={} call={} lib={:x}",
                                         static_cast<int>(result),
                                         stage == 1   ? "vkCreatePipelineBinariesKHR"
                                         : stage == 2 ? "vkCreateGraphicsPipelines"
                                                      : "decode",
                                         library->flags));
        } else {
            ++s.miss;
        }
    }
    if (!Captures()) {
        ++s.plain;
        *out = VK_NULL_HANDLE;
        const VkResult plain = dld.vkCreateGraphicsPipelines(device, cache, 1, &ci, nullptr, out);
        if (plain != VK_SUCCESS) {
            ++s.plain_fail;
            Detail::LogFirst(fmt::format("plain build after the lookup failed result={} lib={:x}",
                                         static_cast<int>(plain), library->flags));
        }
        return plain;
    }
    const auto capture_begin = std::chrono::steady_clock::now();
    const VkPipelineCreateFlags2CreateInfoKHR capture_flags{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR,
        .pNext = ci.pNext,
        .flags = static_cast<VkPipelineCreateFlags2KHR>(ci.flags) |
                 VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR,
    };
    VkGraphicsPipelineCreateInfo capture_ci = ci;
    capture_ci.pNext = &capture_flags;
    // A capturing build takes no pipeline cache (VUID-vkCreateGraphicsPipelines-pNext-09617)
    VkResult result =
        dld.vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &capture_ci, nullptr, out);
    if (result != VK_SUCCESS) {
        ++s.capture_create_fail;
        Detail::LogFirst(fmt::format("capture build failed result={} lib={:x}",
                                     static_cast<int>(result), library->flags));
        ++s.plain;
        return dld.vkCreateGraphicsPipelines(device, cache, 1, &ci, nullptr, out);
    }
    std::vector<u8> blob;
    u32 count = 0;
    const VkResult captured = Detail::Capture(dld, device, *out, blob, count);
    const VkReleaseCapturedPipelineDataInfoKHR release{
        .sType = VK_STRUCTURE_TYPE_RELEASE_CAPTURED_PIPELINE_DATA_INFO_KHR,
        .pipeline = *out,
    };
    dld.vkReleaseCapturedPipelineDataKHR(device, &release, nullptr);
    if (captured != VK_SUCCESS) {
        ++s.capture_get_fail;
        Detail::LogFirst(fmt::format("capture of binaries failed result={} count={} lib={:x}",
                                     static_cast<int>(captured), count, library->flags));
        return VK_SUCCESS;
    }
    if (s.captured_count.load() < 5) {
        Detail::LogFirst(fmt::format("captured lib={:x} binaries={} blob_bytes={} key_bytes={}",
                                     library->flags, count, blob.size(), driver_key.keySize));
    }
    u64 max = s.binaries_per_capture_max.load();
    while (count > max && !s.binaries_per_capture_max.compare_exchange_weak(max, count)) {
    }
    const size_t blob_bytes = blob.size();
    const std::vector<u8> blob_for_probe = GetMode() == Mode::Probe ? blob : std::vector<u8>{};
    bool fresh = false;
    {
        std::scoped_lock lock{s.mutex};
        if (!s.loaded.contains(key)) {
            fresh = s.captured.try_emplace(std::move(key), std::move(blob)).second;
        }
    }
    if (GetMode() == Mode::Probe) {
        // EDEN_NX2_LIBRARY_BINARIES=probe: the library again from the binaries just captured,
        // with the identical create info; that one is returned (linked) when it was created.
        VkPipeline again = VK_NULL_HANDLE;
        int stage = 0;
        const VkResult probe = Detail::FromBlob(dld, device, ci, blob_for_probe.data(),
                                                blob_for_probe.size(), &again, stage);
        if (probe == VK_SUCCESS) {
            ++s.probe_ok;
            ++((library->flags & VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT)
                   ? s.probe_ok_pre
                   : s.probe_ok_frag);
            dld.vkDestroyPipeline(device, *out, nullptr);
            *out = again;
        } else {
            ++s.probe_fail;
            Detail::LogFirst(fmt::format("probe: from just-captured binaries failed result={} "
                                         "call={} lib={:x}",
                                         static_cast<int>(probe), stage, library->flags));
        }
    }
    if (fresh) {
        ++s.captured_count;
        s.captured_bytes += blob_bytes;
    } else {
        ++s.capture_dup;
    }
    s.capture_ns += Detail::NsSince(capture_begin);
    return VK_SUCCESS;
}

inline void LogCounts(std::string_view when) {
    if (GetMode() == Mode::Off) {
        return;
    }
    Detail::State& s = Detail::Get();
    LOG_INFO(Render_Vulkan,
             "LIBRARY BINARIES {} mode={} key_ok={} key_fail={} key_ms_sum={:.1f} hit={} "
             "hit_ms_sum={:.1f} hit_fail_binaries={} hit_fail_pipeline={} miss={} captured={} "
             "capture_dup={} capture_create_fail={} capture_get_fail={} captured_bytes={} "
             "capture_ms_sum={:.1f} max_binaries_per_library={} plain={} loaded_entries={} "
             "probe_ok={} (pre {} frag {}) probe_fail={} plain_fail={}",
             when, static_cast<int>(GetMode()), s.key_ok.load(), s.key_fail.load(),
             s.key_ns.load() / 1e6, s.hit.load(), s.hit_ns.load() / 1e6,
             s.hit_fail_binaries.load(), s.hit_fail_pipeline.load(), s.miss.load(),
             s.captured_count.load(), s.capture_dup.load(), s.capture_create_fail.load(),
             s.capture_get_fail.load(), s.captured_bytes.load(), s.capture_ns.load() / 1e6,
             s.binaries_per_capture_max.load(), s.plain.load(), s.loaded.size(),
             s.probe_ok.load(), s.probe_ok_pre.load(), s.probe_ok_frag.load(),
             s.probe_fail.load(), s.plain_fail.load());
}

/// Writes the loaded and the captured entries to the file (capture/both with new entries)
inline void Save() {
    Detail::State& s = Detail::Get();
    if (!Captures() || s.path.empty() || s.dld == nullptr) {
        LogCounts("end");
        return;
    }
    const auto begin = std::chrono::steady_clock::now();
    std::scoped_lock lock{s.mutex};
    if (s.captured.empty()) {
        LogCounts("save (nothing new)");
        return;
    }
    const std::filesystem::path temp = std::filesystem::path{s.path}.concat(".tmp");
    std::ofstream file(temp, std::ios::binary | std::ios::trunc);
    const u64 count = s.loaded.size() + s.captured.size();
    file.write("LBIN0001", 8);
    file.write(reinterpret_cast<const char*>(&count), sizeof(count));
    u64 bytes = 16;
    const auto write_entry = [&](const std::string& key, const u8* blob, u64 size) {
        const u32 key_size = static_cast<u32>(key.size());
        file.write(reinterpret_cast<const char*>(&key_size), sizeof(key_size));
        file.write(key.data(), key_size);
        file.write(reinterpret_cast<const char*>(&size), sizeof(size));
        file.write(reinterpret_cast<const char*>(blob), static_cast<std::streamsize>(size));
        bytes += sizeof(key_size) + key_size + sizeof(size) + size;
    };
    for (const auto& [key, span] : s.loaded) {
        write_entry(key, s.file_data.data() + span.offset, span.size);
    }
    for (const auto& [key, blob] : s.captured) {
        write_entry(key, blob.data(), blob.size());
    }
    file.close();
    std::error_code ec;
    std::filesystem::rename(temp, s.path, ec);
    LogCounts("save");
    LOG_INFO(Render_Vulkan, "LIBRARY BINARIES saved file={} entries={} bytes={} ok={} ms={:.1f}",
             s.path.string(), count, bytes, !ec, Detail::NsSince(begin) / 1e6);
}

} // namespace Vulkan::LibraryBinaries
