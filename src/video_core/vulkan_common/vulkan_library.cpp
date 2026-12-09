// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#include <string>

#ifdef _WIN32
#include <windows.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>

#include "video_core/vulkan_common/vulkan_overlay_filter.h"
#endif

#include "common/dynamic_library.h"
#include "common/fs/path_util.h"
#include "common/logging.h"
#ifdef _WIN32
#include "common/scope_exit.h"
#endif
#include "video_core/vulkan_common/vulkan_library.h"

namespace Vulkan {

#ifdef _WIN32
namespace {

void DisableOverwolfLayers() {
    static std::once_flag once;
    std::call_once(once, [] {
        std::set<std::string> names;
        std::map<std::string, std::string> environment;
        for (const auto hive : {HKEY_LOCAL_MACHINE, HKEY_CURRENT_USER}) {
            for (const auto view : {KEY_WOW64_64KEY, KEY_WOW64_32KEY}) {
                for (const auto subkey : {L"SOFTWARE\\Khronos\\Vulkan\\ImplicitLayers",
                                          L"SOFTWARE\\Khronos\\Vulkan\\ExplicitLayers"}) {
                    HKEY key{};
                    if (RegOpenKeyExW(hive, subkey, 0, KEY_QUERY_VALUE | view, &key) !=
                        ERROR_SUCCESS) {
                        continue;
                    }
                    SCOPE_EXIT {
                        RegCloseKey(key);
                    };
                    for (DWORD index = 0;; ++index) {
                        std::wstring path(32768, L'\0');
                        DWORD length = static_cast<DWORD>(path.size());
                        DWORD type{}, enabled{}, size = sizeof(enabled);
                        const auto result =
                            RegEnumValueW(key, index, path.data(), &length, nullptr, &type,
                                          reinterpret_cast<BYTE*>(&enabled), &size);
                        if (result == ERROR_NO_MORE_ITEMS) {
                            break;
                        }
                        if (result != ERROR_SUCCESS || type != REG_DWORD ||
                            size != sizeof(enabled) || enabled != 0) {
                            continue;
                        }
                        path.resize(length);
                        try {
                            const std::filesystem::path manifest_path{path};
                            std::error_code error;
                            const auto bytes = std::filesystem::file_size(manifest_path, error);
                            if (error || bytes > 1024 * 1024) {
                                continue;
                            }
                            std::ifstream file{manifest_path};
                            if (!file) {
                                continue;
                            }
                            const auto manifest = nlohmann::json::parse(file, nullptr, false);
                            const auto utf8 = manifest_path.u8string();
                            Detail::CollectOverwolfLayerControls(
                                manifest, std::string{utf8.begin(), utf8.end()}, names,
                                environment);
                        } catch (const std::exception& exception) {
                            LOG_WARNING(Render_Vulkan,
                                        "Skipping unreadable Vulkan layer manifest: {}",
                                        exception.what());
                        }
                    }
                }
            }
        }
        if (!names.empty()) {
            std::string disabled;
            if (const auto* current = std::getenv("VK_LOADER_LAYERS_DISABLE")) {
                disabled = current;
            }
            for (const auto& name : names) {
                if (!disabled.empty()) {
                    disabled += ',';
                }
                disabled += name;
            }
            environment.insert_or_assign("VK_LOADER_LAYERS_DISABLE", std::move(disabled));
        }
        for (const auto& [name, value] : environment) {
            if (_putenv_s(name.c_str(), value.c_str()) != 0) {
                LOG_WARNING(Render_Vulkan, "Could not set Overwolf layer disable control {}", name);
            }
        }
        if (!names.empty()) {
            LOG_INFO(Render_Vulkan,
                     "Disabled {} installed Overwolf Vulkan layer(s) for this process",
                     names.size());
        }
    });
}

// EDEN_NX2_DRIVER_CACHE_DIR=<dir> (AMD, experiment): the driver keeps its pipeline cache file in
// <dir> as <EDEN_NX2_DRIVER_CACHE_NAME, default lichii>.parc instead of
// %LOCALAPPDATA%\AMD\VkCache\<exe path hash>.parc, through AMDVLK's AMD_VK_PIPELINE_CACHE_PATH /
// AMD_VK_PIPELINE_CACHE_FILENAME (set before the driver loads; an AMD_VK_PIPELINE_CACHE_PATH of
// the user's own wins). Lichii's precompile then shares the folder with no other application's
// files (DriverCacheFiles::Directory follows it), and the name no longer depends on the exe path.
// EDEN_NX2_DRIVER_CACHE_SEAL_MIB=<n>: cache files in <dir> of at least n MiB are made read-only
// first; the driver reads them and writes new entries to a further file (_1, _2, ...), so what an
// earlier precompile shard wrote is never wrapped over, and the cache can hold more than one file's
// 4160 MiB. Whether the closed Windows driver honours either is checked by the precompile log
// (DRIVER CACHE before/after list the files in <dir>).
void RedirectAmdPipelineCache() {
    static std::once_flag once;
    std::call_once(once, [] {
        const char* const dir = std::getenv("EDEN_NX2_DRIVER_CACHE_DIR");
        if (dir == nullptr || dir[0] == '\0') {
            return;
        }
        if (const char* const own = std::getenv("AMD_VK_PIPELINE_CACHE_PATH");
            own != nullptr && own[0] != '\0') {
            LOG_INFO(Render_Vulkan, "DRIVER CACHE: AMD_VK_PIPELINE_CACHE_PATH={} is set already",
                     own);
            return;
        }
        const char* const name_env = std::getenv("EDEN_NX2_DRIVER_CACHE_NAME");
        const std::string name =
            name_env != nullptr && name_env[0] != '\0' ? name_env : std::string{"lichii"};
        const std::filesystem::path folder{dir};
        std::error_code ec;
        std::filesystem::create_directories(folder, ec);
        if (_putenv_s("AMD_VK_PIPELINE_CACHE_PATH", dir) != 0 ||
            _putenv_s("AMD_VK_PIPELINE_CACHE_FILENAME", name.c_str()) != 0) {
            LOG_ERROR(Render_Vulkan, "DRIVER CACHE: the redirect to {} could not be set", dir);
            return;
        }
        std::string sealed;
        if (const char* const seal_env = std::getenv("EDEN_NX2_DRIVER_CACHE_SEAL_MIB")) {
            const unsigned long long seal_bytes = std::strtoull(seal_env, nullptr, 10) << 20;
            for (const auto& entry : std::filesystem::directory_iterator(folder, ec)) {
                if (entry.path().extension() != ".parc") {
                    continue;
                }
                std::error_code size_ec;
                const auto size = entry.file_size(size_ec);
                if (size_ec || seal_bytes == 0 || size < seal_bytes) {
                    continue;
                }
                const DWORD attributes = GetFileAttributesW(entry.path().c_str());
                if (attributes == INVALID_FILE_ATTRIBUTES) {
                    continue;
                }
                if ((attributes & FILE_ATTRIBUTE_READONLY) == 0 &&
                    SetFileAttributesW(entry.path().c_str(),
                                       attributes | FILE_ATTRIBUTE_READONLY) == 0) {
                    continue;
                }
                sealed += fmt::format(" {}={}", entry.path().filename().string(), size);
            }
        }
        LOG_INFO(Render_Vulkan,
                 "DRIVER CACHE redirected: AMD_VK_PIPELINE_CACHE_PATH={} "
                 "AMD_VK_PIPELINE_CACHE_FILENAME={} | read-only:{}",
                 dir, name, sealed.empty() ? std::string{" none"} : sealed);
    });
}

} // namespace
#endif

std::shared_ptr<Common::DynamicLibrary> OpenLibrary(
    [[maybe_unused]] Core::Frontend::GraphicsContext* context) {
#ifdef _WIN32
    DisableOverwolfLayers();
    RedirectAmdPipelineCache();
#endif
    LOG_DEBUG(Render_Vulkan, "Looking for a Vulkan library");
#if defined(__ANDROID__) && defined(ARCHITECTURE_arm64)
    // Android manages its Vulkan driver from the frontend.
    return context->GetDriverLibrary();
#else
    auto library = std::make_shared<Common::DynamicLibrary>();
#ifdef __APPLE__
    const auto libvulkan_filename =
        Common::FS::GetBundleDirectory() / "Contents/Frameworks/libvulkan.1.dylib";
    const auto libmoltenvk_filename =
        Common::FS::GetBundleDirectory() / "Contents/Frameworks/libMoltenVK.dylib";
    const char* library_paths[] = {std::getenv("LIBVULKAN_PATH"), libvulkan_filename.c_str(),
                                   libmoltenvk_filename.c_str()};
    // Check if a path to a specific Vulkan library has been specified.
    for (const auto& library_path : library_paths) {
        if (library_path && library->Open(library_path)) {
            break;
        }
    }
#else
    std::string filename = Common::DynamicLibrary::GetVersionedFilename("vulkan", 1);
    LOG_DEBUG(Render_Vulkan, "Trying Vulkan library: {}", filename);
    if (!library->Open(filename.c_str())) {
        // Android devices may not have libvulkan.so.1, only libvulkan.so.
        filename = Common::DynamicLibrary::GetVersionedFilename("vulkan");
        LOG_DEBUG(Render_Vulkan, "Trying Vulkan library (second attempt): {}", filename);
        void(library->Open(filename.c_str()));
    }
#endif
    return library;
#endif
}

} // namespace Vulkan
