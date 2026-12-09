// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
#include <map>
#include <bit>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>
#include "common/cityhash.h"
#include "common/fs/file_lock.h"
#include "common/settings.h"
#include "common/fs/fs.h"
#include "common/fs/path_util.h"
#include "common/memory_detect.h"
#include "common/scope_exit.h"
#include "common/shutdown_progress.h"
#include "common/thread.h"
#include "common/thread_worker.h"
#include "common/zstd_compression.h"
#include "common/zstd_compression.h"
#include "core/core.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/environment.h"
#include "shader_recompiler/exception.h"
#include "shader_recompiler/frontend/maxwell/control_flow.h"
#include "video_core/nx2_compute_writes.h"
#include "video_core/nx2_hitch_log.h"
#include "shader_recompiler/frontend/maxwell/translate_program.h"
#include "shader_recompiler/ir_opt/passes.h"
#include "shader_recompiler/program_header.h"
#include "video_core/engines/kepler_compute.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/gpu_logging/gpu_logging.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2_perf.h"
#include "video_core/nx2_profile.h"
#include "video_core/nx2_stutter_trace.h"
#include "video_core/pipeline_cache_files.h"
#include "video_core/renderer_vulkan/async_draw_policy.h"
#include "video_core/renderer_vulkan/fixed_pipeline_state.h"
#include "video_core/renderer_vulkan/driver_cache_files.h"
#include "video_core/renderer_vulkan/library_binaries.h"
#include "video_core/renderer_vulkan/pre_raster_log.h"
#include "video_core/renderer_vulkan/maxwell_to_vk.h"
#include "video_core/renderer_vulkan/mesh_fallback_limits.h"
#include "video_core/renderer_vulkan/pipeline_eviction_policy.h"
#include "video_core/renderer_vulkan/pipeline_helper.h"
#include "video_core/renderer_vulkan/pipeline_shader_emission.h"
#include "video_core/renderer_vulkan/pipeline_statistics.h"
#include "video_core/renderer_vulkan/stage_store.h"
#include "video_core/renderer_vulkan/vertex_repack.h"
#include "video_core/renderer_vulkan/vk_compute_pipeline.h"
#include "video_core/renderer_vulkan/vk_cooperative_hmma_test.h"
#include "video_core/renderer_vulkan/vk_descriptor_pool.h"
#include "video_core/renderer_vulkan/vk_pipeline_binaries.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache_data.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache_records.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache_report.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_shader_cache_v2.h"
#include "video_core/renderer_vulkan/vk_shader_pool_reuse.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"
#include "video_core/renderer_vulkan/vk_state_tracker.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/shader_cache.h"
#include "video_core/shader_cache_v2/cache_file.h"
#include "video_core/shader_cache_v2/records.h"
#include "video_core/nx2_fast_draw.h"
#include "video_core/shader_environment.h"
#include "video_core/shader_notify.h"
#include "video_core/shader_warm/shader_warm_builder.h"
#include "video_core/shader_warm/shader_archives.h"
#include "video_core/shader_warm/warm_records.h"
#include "video_core/renderer_vulkan/amd_pipeline_bench.h"
#include "shader_recompiler/frontend/ampere/program_override.h"
#include "video_core/surface.h"
#include "video_core/vulkan_common/vk_enum_string_helper.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

#ifdef __ANDROID__
#include "../../android/app/src/main/jni/android_settings.h"
#endif

namespace Vulkan {

namespace {
using Shader::Backend::SPIRV::EmitSPIRV;
using Shader::Maxwell::ConvertLegacyToGeneric;
using Shader::Maxwell::GenerateGeometryPassthrough;
using Shader::Maxwell::MergeDualVertexPrograms;
using Shader::Maxwell::TranslateProgram;
using VideoCommon::ComputeEnvironment;
using VideoCommon::FileEnvironment;
using VideoCommon::GenericEnvironment;
using VideoCommon::GuessMissing;
using VideoCommon::GraphicsEnvironment;

constexpr u32 CACHE_VERSION = VideoCommon::VulkanPipelineCacheVersion;
const size_t VULKAN_CACHE_FLUSH_PIPELINES = []() -> size_t {
    if (const char* env = std::getenv("EDEN_NX2_VULKAN_CACHE_FLUSH")) {
        const std::string_view text{env};
        size_t value = 0;
        const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
        if (ec == std::errc{} && end == text.data() + text.size() && value > 0) {
            return value;
        }
    }
    return 128;
}();
constexpr size_t VULKAN_CACHE_FLUSH_MIN_SECONDS = 30;
constexpr auto& VULKAN_CACHE_MAGIC_NUMBER = VideoCommon::VulkanDriverPipelineCacheMagic;

template <typename Container>
auto MakeSpan(Container& container) {
    return std::span(container.data(), container.size());
}

Shader::OutputTopology MaxwellToOutputTopology(Maxwell::PrimitiveTopology topology) {
    switch (topology) {
    case Maxwell::PrimitiveTopology::Points:
        return Shader::OutputTopology::PointList;
    case Maxwell::PrimitiveTopology::LineStrip:
        return Shader::OutputTopology::LineStrip;
    default:
        return Shader::OutputTopology::TriangleStrip;
    }
}

Shader::CompareFunction MaxwellToCompareFunction(Maxwell::ComparisonOp comparison) {
    switch (comparison) {
    case Maxwell::ComparisonOp::Never_D3D:
    case Maxwell::ComparisonOp::Never_GL:
        return Shader::CompareFunction::Never;
    case Maxwell::ComparisonOp::Less_D3D:
    case Maxwell::ComparisonOp::Less_GL:
        return Shader::CompareFunction::Less;
    case Maxwell::ComparisonOp::Equal_D3D:
    case Maxwell::ComparisonOp::Equal_GL:
        return Shader::CompareFunction::Equal;
    case Maxwell::ComparisonOp::LessEqual_D3D:
    case Maxwell::ComparisonOp::LessEqual_GL:
        return Shader::CompareFunction::LessThanEqual;
    case Maxwell::ComparisonOp::Greater_D3D:
    case Maxwell::ComparisonOp::Greater_GL:
        return Shader::CompareFunction::Greater;
    case Maxwell::ComparisonOp::NotEqual_D3D:
    case Maxwell::ComparisonOp::NotEqual_GL:
        return Shader::CompareFunction::NotEqual;
    case Maxwell::ComparisonOp::GreaterEqual_D3D:
    case Maxwell::ComparisonOp::GreaterEqual_GL:
        return Shader::CompareFunction::GreaterThanEqual;
    case Maxwell::ComparisonOp::Always_D3D:
    case Maxwell::ComparisonOp::Always_GL:
        return Shader::CompareFunction::Always;
    }
    UNIMPLEMENTED_MSG("Unimplemented comparison op={}", comparison);
    return {};
}

Shader::AttributeType CastAttributeType(const FixedPipelineState::VertexAttribute& attr) {
    if (attr.enabled == 0) {
        return Shader::AttributeType::Disabled;
    }
    switch (attr.Type()) {
    case Maxwell::VertexAttribute::Type::UnusedEnumDoNotUseBecauseItWillGoAway:
        ASSERT_MSG(false, "Invalid vertex attribute type!");
        return Shader::AttributeType::Disabled;
    case Maxwell::VertexAttribute::Type::SNorm:
    case Maxwell::VertexAttribute::Type::UNorm:
    case Maxwell::VertexAttribute::Type::Float:
        return Shader::AttributeType::Float;
    case Maxwell::VertexAttribute::Type::SInt:
        return Shader::AttributeType::SignedInt;
    case Maxwell::VertexAttribute::Type::UInt:
        return Shader::AttributeType::UnsignedInt;
    case Maxwell::VertexAttribute::Type::UScaled:
        return Shader::AttributeType::UnsignedScaled;
    case Maxwell::VertexAttribute::Type::SScaled:
        return Shader::AttributeType::SignedScaled;
    }
    return Shader::AttributeType::Float;
}

Shader::AttributeType AttributeType(const FixedPipelineState& state, size_t index) {
    switch (state.DynamicAttributeType(index)) {
    case 0:
        return Shader::AttributeType::Disabled;
    case 1:
        return Shader::AttributeType::Float;
    case 2:
        return Shader::AttributeType::SignedInt;
    case 3:
        return Shader::AttributeType::UnsignedInt;
    }
    return Shader::AttributeType::Disabled;
}

// Switch 2 geometry shaders may write all 32 generic outputs next to Position and Layer: 133
// components where Vulkan devices allow 128 (maxGeometryOutputComponents). AMD's Windows driver
// closed the emulator compiling such a shader at the Mario Tennis Fever match start. Drop the
// outputs the fragment shader never reads; skipped where it can't tell (legacy, indexed, XFB) and
// for passthrough shaders the host runs natively (no IR writes the outputs there).
void PruneUnreadGeometryOutputs(Shader::IR::Program& geometry, const Shader::IR::Program& fragment,
                                const GraphicsPipelineCacheKey& key, bool native_passthrough) {
    const Shader::Info& fs{fragment.info};
    Shader::VaryingState& stores{geometry.info.stores};
    if (fragment.stage != Shader::Stage::Fragment || key.state.xfb_enabled ||
        (geometry.is_geometry_passthrough && native_passthrough) || fs.loads_indexed_attributes ||
        fs.loads.Legacy() || stores.Legacy()) {
        return;
    }
    for (size_t index = 0; index < Shader::IR::NUM_GENERICS; ++index) {
        if (!fs.loads.Generic(index)) {
            for (size_t element = 0; element < 4; ++element) {
                stores.Set(Shader::IR::Attribute::Generic0X + index * 4 + element, false);
            }
        }
    }
}

Shader::RuntimeInfo MakeRuntimeInfo(std::span<const Shader::IR::Program> programs,
                                    const GraphicsPipelineCacheKey& key,
                                    const Shader::IR::Program& program,
                                    const Shader::IR::Program* previous_program,
                                    const Vulkan::Device& device) {
    Shader::RuntimeInfo info;
    if (previous_program) {
        info.previous_stage_stores = previous_program->info.stores;
        info.previous_stage_legacy_stores_mapping = previous_program->info.legacy_stores_mapping;
        if (previous_program->is_geometry_passthrough) {
            info.previous_stage_stores.mask |= previous_program->info.passthrough.mask;
        }
    } else {
        info.previous_stage_stores.mask.set();
    }
    if (previous_program && previous_program->stage == Shader::Stage::Mesh) {
        for (const u32 line : previous_program->mesh.primitive_lines) {
            const auto attribute{static_cast<Shader::IR::Attribute>(line)};
            if (Shader::IR::IsGeneric(attribute)) {
                info.per_primitive_generics.set(Shader::IR::GenericAttributeIndex(attribute));
            }
        }
    }
    const Shader::Stage stage{program.stage};
    const bool has_geometry{key.unique_hashes[4] != 0 && !programs[4].is_geometry_passthrough};
    const bool gl_ndc{key.state.ndc_minus_one_to_one != 0};
    const float point_size{std::bit_cast<float>(key.state.point_size)};
    switch (stage) {
    case Shader::Stage::VertexB:
        if (!has_geometry) {
            if (key.state.topology == Maxwell::PrimitiveTopology::Points) {
                info.fixed_state_point_size = point_size;
            }
            if (key.state.xfb_enabled) {
                if (device.IsExtTransformFeedbackSupported()) {
                    auto [varyings, count] =
                        VideoCommon::MakeTransformFeedbackVaryings(key.state.xfb_state);
                    info.xfb_varyings = varyings;
                    info.xfb_count = count;
                } else {
                    LOG_WARNING(Render_Vulkan, "XFB requested in pipeline key but device lacks VK_EXT_transform_feedback; ignoring XFB decorations");
                }
            }
            info.convert_depth_mode = gl_ndc;
        }
        if (key.state.dynamic_vertex_input) {
            for (size_t index = 0; index < Maxwell::NumVertexAttributes; ++index) {
                info.generic_input_types[index] = AttributeType(key.state, index);
            }
        } else {
            std::ranges::transform(key.state.attributes, info.generic_input_types.begin(),
                                   &CastAttributeType);
        }
        break;
    case Shader::Stage::TessellationEval:
        info.tess_clockwise = key.state.tessellation_clockwise != 0;
        info.tess_primitive = [&key] {
            const u32 raw{key.state.tessellation_primitive.Value()};
            switch (static_cast<Maxwell::Tessellation::DomainType>(raw)) {
            case Maxwell::Tessellation::DomainType::Isolines:
                return Shader::TessPrimitive::Isolines;
            case Maxwell::Tessellation::DomainType::Triangles:
                return Shader::TessPrimitive::Triangles;
            case Maxwell::Tessellation::DomainType::Quads:
                return Shader::TessPrimitive::Quads;
            }
            ASSERT(false);
            return Shader::TessPrimitive::Triangles;
        }();
        info.tess_spacing = [&] {
            const u32 raw{key.state.tessellation_spacing};
            switch (static_cast<Maxwell::Tessellation::Spacing>(raw)) {
            case Maxwell::Tessellation::Spacing::Integer:
                return Shader::TessSpacing::Equal;
            case Maxwell::Tessellation::Spacing::FractionalOdd:
                return Shader::TessSpacing::FractionalOdd;
            case Maxwell::Tessellation::Spacing::FractionalEven:
                return Shader::TessSpacing::FractionalEven;
            }
            ASSERT(false);
            return Shader::TessSpacing::Equal;
        }();
        break;
    case Shader::Stage::Mesh:
        info.convert_depth_mode = gl_ndc;
        if (program.mesh.topology == 0) {
            info.fixed_state_point_size = point_size;
        }
        break;
    case Shader::Stage::Geometry:
        if (program.output_topology == Shader::OutputTopology::PointList) {
            info.fixed_state_point_size = point_size;
        }
        if (key.state.xfb_enabled != 0) {
            if (device.IsExtTransformFeedbackSupported()) {
                auto [varyings, count] =
                    VideoCommon::MakeTransformFeedbackVaryings(key.state.xfb_state);
                info.xfb_varyings = varyings;
                info.xfb_count = count;
            } else {
                LOG_WARNING(Render_Vulkan, "XFB requested in pipeline key but device lacks VK_EXT_transform_feedback; ignoring XFB decorations");
            }
        }
        info.convert_depth_mode = gl_ndc;
        break;
    case Shader::Stage::Fragment: {
        info.alpha_test_func = MaxwellToCompareFunction(
            key.state.UnpackComparisonOp(key.state.alpha_test_func.Value()));
        info.alpha_test_reference = std::bit_cast<float>(key.state.alpha_test_ref);

        info.dual_source_blend = key.state.attachment0_dual_source_blend != 0;

        const auto zeta_format{static_cast<Tegra::DepthFormat>(key.state.depth_format.Value())};
        info.quantize_frag_depth_d24 = key.state.depth_enabled != 0 &&
                                       !device.SupportsD24DepthBuffer() &&
                                       (zeta_format == Tegra::DepthFormat::Z24_UNORM_S8_UINT ||
                                        zeta_format == Tegra::DepthFormat::X8Z24_UNORM ||
                                        zeta_format == Tegra::DepthFormat::S8Z24_UNORM ||
                                        zeta_format == Tegra::DepthFormat::V8Z24_UNORM);

        if (device.IsMoltenVK()) {
            for (size_t i = 0; i < 8; ++i) {
                const auto format = static_cast<Tegra::RenderTargetFormat>(key.state.color_formats[i]);
                if (format == Tegra::RenderTargetFormat::NONE) {
                    info.color_output_types[i] = Shader::AttributeType::Float;
                    continue;
                }
                const auto pixel_format = VideoCore::Surface::PixelFormatFromRenderTargetFormat(format);
                if (VideoCore::Surface::IsPixelFormatInteger(pixel_format)) {
                    if (VideoCore::Surface::IsPixelFormatSignedInteger(pixel_format)) {
                        info.color_output_types[i] = Shader::AttributeType::SignedInt;
                    } else {
                        info.color_output_types[i] = Shader::AttributeType::UnsignedInt;
                    }
                } else {
                    info.color_output_types[i] = Shader::AttributeType::Float;
                }
            }
        }
        break;
    }
    default:
        break;
    }
    switch (key.state.topology) {
    case Maxwell::PrimitiveTopology::Points:
        info.input_topology = Shader::InputTopology::Points;
        break;
    case Maxwell::PrimitiveTopology::Lines:
    case Maxwell::PrimitiveTopology::LineLoop:
    case Maxwell::PrimitiveTopology::LineStrip:
        info.input_topology = Shader::InputTopology::Lines;
        break;
    case Maxwell::PrimitiveTopology::Triangles:
    case Maxwell::PrimitiveTopology::TriangleStrip:
    case Maxwell::PrimitiveTopology::TriangleFan:
    case Maxwell::PrimitiveTopology::Quads:
    case Maxwell::PrimitiveTopology::QuadStrip:
    case Maxwell::PrimitiveTopology::Polygon:
    case Maxwell::PrimitiveTopology::Patches:
        info.input_topology = Shader::InputTopology::Triangles;
        break;
    case Maxwell::PrimitiveTopology::LinesAdjacency:
    case Maxwell::PrimitiveTopology::LineStripAdjacency:
        info.input_topology = Shader::InputTopology::LinesAdjacency;
        break;
    case Maxwell::PrimitiveTopology::TrianglesAdjacency:
    case Maxwell::PrimitiveTopology::TriangleStripAdjacency:
        info.input_topology = Shader::InputTopology::TrianglesAdjacency;
        break;
    }
    info.force_early_z = key.state.early_z != 0;
    info.y_negate = key.state.y_negate != 0;
    // Transform feedback would capture the scaled values, a passthrough geometry shader doesn't
    // scale the outputs it writes itself, and indexed attribute reads in the fragment stage don't
    // undo the scaling, so all three keep native noperspective interpolation.
    const bool geometry_passthrough{key.unique_hashes[4] != 0 &&
                                    programs[4].is_geometry_passthrough};
    if (key.unique_hashes[5] != 0 && !geometry_passthrough && key.state.xfb_enabled == 0 &&
        !programs[5].info.loads_indexed_attributes) {
        const bool has_tess{key.unique_hashes[3] != 0};
        const bool last_pre_raster{
            (stage == Shader::Stage::VertexB && !has_tess && !has_geometry) ||
            (stage == Shader::Stage::TessellationEval && !has_geometry) ||
            (stage == Shader::Stage::Geometry && has_geometry)};
        if (stage == Shader::Stage::Fragment) {
            info.scaled_noperspective_inputs =
                previous_program && (previous_program->stage == Shader::Stage::VertexB ||
                                     previous_program->stage == Shader::Stage::TessellationEval ||
                                     previous_program->stage == Shader::Stage::Geometry);
        }
        if (last_pre_raster) {
            const auto& fragment_info{programs[5].info};
            for (size_t index = 0; index < 32; ++index) {
                if (fragment_info.interpolation[index] == Shader::Interpolation::NoPerspective) {
                    info.noperspective_outputs.set(index);
                }
            }
        }
    }
    return info;
}

/// SPIR-V emission of run-time pipelines: graphics on the GPU thread, graphics on workers and
/// compute on workers (shader cache v2)
std::array<std::atomic<std::chrono::nanoseconds::rep>, 3> runtime_spirv_ns{};

void AddRuntimeSpirvTime(size_t thread, std::chrono::steady_clock::time_point begin) {
    const auto elapsed = std::chrono::steady_clock::now() - begin;
    runtime_spirv_ns[thread].fetch_add(
        std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count(),
        std::memory_order::relaxed);
}

std::vector<u32> EmitStageSpirv(const Device& device, const Shader::Profile& profile,
                                const Shader::RuntimeInfo& runtime_info,
                                Shader::IR::Program& program, Shader::Backend::Bindings& binding,
                                u64 shader_hash, size_t stage_index,
                                std::span<const u32> reference = {}) {
    auto code = EmitPipelineShader(profile, runtime_info, program, binding, shader_hash, reference);
    device.SaveShader(code);

    // Text log + .spv dump. Text log is gated by gpu_log_level != Off; .spv dump
    // is independent and gated only by gpu_log_shader_dumps.
    const bool should_log = GPU::Logging::IsActive();
    const bool should_dump = Settings::values.gpu_log_shader_dumps.GetValue();
    if (should_log || should_dump) {
        static constexpr std::array stage_names{"vertex", "tess_control", "tess_eval", "geometry",
                                               "fragment"};
        const std::string shader_name =
            fmt::format("shader_{:016x}_{}", shader_hash, stage_names[stage_index]);
        if (should_log) {
            const std::string shader_info = fmt::format(
                "SPIR-V size: {} bytes, hash: {:016x}", code.size() * sizeof(u32), shader_hash);
            GPU::Logging::GPULogger::GetInstance().LogShaderCompilation(shader_name, shader_info);
        }
        if (should_dump) {
            GPU::Logging::DumpSpirvShader(shader_hash,
                                         std::span<const u32>(code.data(), code.size()));
        }
    }
    return code;
}

/// EDEN_NX2_COMPUTE_SPIRV_LOG: who emits the compute SPIR-V on this thread ("run": a dispatch,
/// "boot": a cache record, "pre": the compute precompile of the game files)
thread_local const char* t_compute_spirv_tag = "run";

std::FILE* ComputeSpirvLogFile() {
    static std::FILE* const file = [] {
        const char* const path = std::getenv("EDEN_NX2_COMPUTE_SPIRV_LOG");
        return path != nullptr && *path != '\0' ? std::fopen(path, "a") : nullptr;
    }();
    return file;
}

/// EDEN_NX2_COMPUTE_SPIRV_LOG: one line of the compute log
void LogComputeLine(const std::string& line) {
    std::FILE* const file = ComputeSpirvLogFile();
    if (file == nullptr) {
        return;
    }
    static std::mutex mutex;
    std::scoped_lock lock{mutex};
    std::fprintf(file, "%s\n", line.c_str());
    std::fflush(file);
}

/// EDEN_NX2_COMPUTE_SPIRV_LOG=<file>: one line per compute module with the shader hash and a hash
/// of its SPIR-V, to see whether the compute precompile emitted what a dispatch later needs.
void LogComputeSpirv(std::span<const u32> code, u64 shader_hash) {
    if (ComputeSpirvLogFile() == nullptr) {
        return;
    }
    const u64 spirv = Common::CityHash64(reinterpret_cast<const char*>(code.data()),
                                         code.size() * sizeof(u32));
    LogComputeLine(fmt::format("{} shader={:016x} spirv={:016x} words={}", t_compute_spirv_tag,
                               shader_hash, spirv, code.size()));
}

/// Also keeps the SPIR-V, compressed, for frame dumps.
vk::ShaderModule MakeComputeModule(const Device& device, std::span<const u32> code, u64 shader_hash,
                                   std::vector<u8>& kept_spirv) {
    LogComputeSpirv(code, shader_hash);
    kept_spirv = Common::Compression::CompressDataZSTD(reinterpret_cast<const u8*>(code.data()),
                                                       code.size() * sizeof(u32), 1);
    device.SaveShader(code);
    vk::ShaderModule spv_module{BuildGuestShader(device, code, shader_hash)};

    // Text log + .spv dump. Same split as the graphics path.
    const bool should_log = GPU::Logging::IsActive();
    const bool should_dump = Settings::values.gpu_log_shader_dumps.GetValue();
    if (should_log || should_dump) {
        const std::string shader_name = fmt::format("shader_{:016x}_compute", shader_hash);
        if (should_log) {
            const std::string shader_info = fmt::format("SPIR-V size: {} bytes, hash: {:016x}",
                code.size() * sizeof(u32), shader_hash);
            GPU::Logging::GPULogger::GetInstance().LogShaderCompilation(shader_name, shader_info);
        }
        if (should_dump) {
            GPU::Logging::DumpSpirvShader(shader_hash,
                                          std::span<const u32>(code.data(), code.size()));
        }
    }
    return spv_module;
}

vk::ShaderModule EmitComputeModule(const Device& device, const Shader::Profile& profile,
                                   Shader::IR::Program& program, u64 shader_hash,
                                   std::vector<u8>& kept_spirv) {
    const std::vector<u32> code{EmitComputeShader(profile, program, shader_hash)};
    return MakeComputeModule(device, code, shader_hash, kept_spirv);
}

/// A compute program whose SPIR-V the CPU stage of its pipeline's job emits (shader cache v2)
struct DeferredCompute {
    std::unique_ptr<QueuedIrBudget::Reservation> reservation;
    std::shared_ptr<ShaderPools> pools;
    Shader::IR::Program program;
    std::vector<u32> reference_spirv;
    /// The program's info as the reference emission left it, which goes with reference_spirv
    std::optional<Shader::Info> reference_info;
};

struct DeferredStages {
    std::unique_ptr<QueuedIrBudget::Reservation> reservation;
    std::shared_ptr<ShaderPools> pools;
    /// Pools of the stages translated on workers (ParallelTranslation)
    std::vector<std::shared_ptr<ShaderPools>> stage_pools;
    std::array<Shader::IR::Program, Maxwell::MaxShaderProgram> programs;
    std::array<std::optional<Shader::RuntimeInfo>, Maxwell::MaxShaderStage> runtime_infos;
    std::array<std::vector<u32>, Maxwell::MaxShaderStage> reference_spirv;
};

size_t GetTotalPipelineWorkers() {
    const size_t max_core_threads =
        std::max<size_t>(static_cast<size_t>(std::thread::hardware_concurrency()), 2ULL) - 1ULL;
#ifdef __ANDROID__
    const int configured = AndroidSettings::values.pipeline_worker_count.GetValue();
    const int clamped = std::clamp(configured, 2, 8);
    const size_t desired = static_cast<size_t>(clamped);
    if (desired == 0) {
        return 1ULL;
    }
    return std::min(max_core_threads, desired);
#else
    return max_core_threads;
#endif
}

} // Anonymous namespace

size_t ComputePipelineCacheKey::Hash() const noexcept {
    const u64 hash = Common::CityHash64(reinterpret_cast<const char*>(this), sizeof *this);
    return static_cast<size_t>(hash);
}

bool ComputePipelineCacheKey::operator==(const ComputePipelineCacheKey& rhs) const noexcept {
    return std::memcmp(&rhs, this, sizeof *this) == 0;
}

size_t ComputePipelineLookupKey::Hash() const noexcept {
    const u64 hash = Common::CityHash64(reinterpret_cast<const char*>(this), sizeof *this);
    return static_cast<size_t>(hash);
}

u64 ComputePipelineLookupKey::DriverBinaryKey() const noexcept {
    return local_memory_size == AnyLocalMemory ? key.Hash() : Hash();
}

bool ComputePipelineLookupKey::operator==(const ComputePipelineLookupKey& rhs) const noexcept {
    return std::memcmp(&rhs, this, sizeof *this) == 0;
}

ComputePipelineLookupKey RecordLookupKey(const ComputePipelineCacheKey& key,
                                         const VideoCommon::FileEnvironment& env) {
    return {key, env.LocalMemorySize(), env.RecordedLocalMemoryHighSize().value_or(0U)};
}

size_t GraphicsPipelineCacheKey::Hash() const noexcept {
    const u64 hash = Common::CityHash64(reinterpret_cast<const char*>(this), Size());
    return static_cast<size_t>(hash);
}

bool GraphicsPipelineCacheKey::operator==(const GraphicsPipelineCacheKey& rhs) const noexcept {
    if (unique_hashes != rhs.unique_hashes) {
        return false;
    }
    return std::memcmp(reinterpret_cast<const char*>(this) + sizeof(unique_hashes),
                       reinterpret_cast<const char*>(&rhs) + sizeof(unique_hashes),
                       state.Size()) == 0;
}

PipelineCache::PipelineCache(Tegra::MaxwellDeviceMemoryManager& device_memory_,
                             const Device& device_, Scheduler& scheduler_,
                             DescriptorPool& descriptor_pool_,
                             GuestDescriptorQueue& guest_descriptor_queue_,
                             DescriptorBufferRing& descriptor_buffer_ring_,
                             RenderPassCache& render_pass_cache_, BufferCache& buffer_cache_,
                             TextureCache& texture_cache_, VideoCore::ShaderNotify& shader_notify_)
    : VideoCommon::ShaderCache{device_memory_}, device{device_}, scheduler{scheduler_},
      descriptor_pool{descriptor_pool_}, guest_descriptor_queue{guest_descriptor_queue_},
      descriptor_buffer_ring{descriptor_buffer_ring_}, render_pass_cache{render_pass_cache_},
      buffer_cache{buffer_cache_}, texture_cache{texture_cache_}, shader_notify{shader_notify_},
      use_asynchronous_shaders{Settings::values.use_asynchronous_shaders.GetValue()},
      use_vulkan_pipeline_cache{Settings::values.use_vulkan_driver_pipeline_cache.GetValue() &&
                                !device_.DriverCachesPipelines()},
      serialization_thread(1, "VkPipelineSerialization", {}, Common::ThreadPlacement::Background) {
    // A sixty-fourth of the RAM (16 GB: 256 MB), about 25 KB per evicted pipeline
    const u64 ram = Common::GetMemInfo().TotalPhysicalMemory;
    kept_stages = decltype(kept_stages){ram != 0 ? ram / 64 : u64{256} << 20};
    if (Settings::values.use_vulkan_driver_pipeline_cache.GetValue() && !use_vulkan_pipeline_cache) {
        LOG_INFO(Render_Vulkan, "Driver keeps its own pipeline cache, not saving a Vulkan one");
    }
    const auto& float_control{device.FloatControlProperties()};
    const VkDriverId driver_id{device.GetDriverID()};
#if defined(__unix__) && !defined(__APPLE__) && !defined(__ANDROID__)
    if (driver_id == VK_DRIVER_ID_NVIDIA_PROPRIETARY) {
        // The driver's disk cache is the only one kept on NVIDIA (DriverCachesPipelines). The Qt
        // frontend sets both variables at startup unless the user did.
        const char* const path = std::getenv("__GL_SHADER_DISK_CACHE_PATH");
        const char* const size = std::getenv("__GL_SHADER_DISK_CACHE_SIZE");
        LOG_INFO(Render_Vulkan,
                 "NVIDIA shader disk cache: __GL_SHADER_DISK_CACHE_PATH={}, "
                 "__GL_SHADER_DISK_CACHE_SIZE={}",
                 path != nullptr ? path : "unset", size != nullptr ? size : "unset");
    }
#endif
    const VkShaderStageFlags subgroup_stages{device.GetSubgroupSupportedStages()};
    const auto subgroup_stage_bit{[subgroup_stages](VkShaderStageFlags flag, Shader::Stage stage) {
        return (subgroup_stages & flag) != 0 ? (1u << static_cast<u32>(stage)) : 0u;
    }};
    u32 supported_subgroup_stages{
        subgroup_stage_bit(VK_SHADER_STAGE_VERTEX_BIT, Shader::Stage::VertexA) |
        subgroup_stage_bit(VK_SHADER_STAGE_VERTEX_BIT, Shader::Stage::VertexB) |
        subgroup_stage_bit(VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
                           Shader::Stage::TessellationControl) |
        subgroup_stage_bit(VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
                           Shader::Stage::TessellationEval) |
        subgroup_stage_bit(VK_SHADER_STAGE_GEOMETRY_BIT, Shader::Stage::Geometry) |
        subgroup_stage_bit(VK_SHADER_STAGE_FRAGMENT_BIT, Shader::Stage::Fragment) |
        subgroup_stage_bit(VK_SHADER_STAGE_COMPUTE_BIT, Shader::Stage::Compute) |
        subgroup_stage_bit(VK_SHADER_STAGE_TASK_BIT_EXT, Shader::Stage::Task) |
        subgroup_stage_bit(VK_SHADER_STAGE_MESH_BIT_EXT, Shader::Stage::Mesh)};
    if (driver_id == VK_DRIVER_ID_MESA_TURNIP) {
        supported_subgroup_stages &= ~(1u << static_cast<u32>(Shader::Stage::Geometry));
    }
    const bool formatless_reads{device.IsFormatlessImageLoadSupported()};
    if (!formatless_reads) {
        LOG_INFO(Render_Vulkan, "No formatless storage image reads: typeless reads declare the "
                                "format of the image bound at translation");
    }
    const auto guest_float16 = [&]() {
        if (device.IsFloat16Supported()) {
            return true;
        }
        if (device.IsHostFloat16Supported() &&
            device.GetDriverID() == VK_DRIVER_ID_NVIDIA_PROPRIETARY &&
            Settings::CurrentProgramIsSwitch2()) {
            const char* env = std::getenv("EDEN_NX2_NVIDIA_FP16");
            if (env != nullptr && env[0] == '1') {
                LOG_INFO(Render_Vulkan,
                         "Enabling experimental native shaderFloat16 for Switch 2 on NVIDIA "
                         "Ampere+ (EDEN_NX2_NVIDIA_FP16=1)");
                return true;
            }
        }
        return false;
    }();
    profile = Shader::Profile{
        .supported_spirv = device.SupportedSpirvVersion(),
        .unified_descriptor_binding = true,
        .separate_texture_arrays = UsesSeparateTextureArrays(device),
        .support_descriptor_aliasing = device.IsDescriptorAliasingSupported(),
        .support_int8 = device.IsInt8Supported(),
        .support_uniform_and_storage_buffer_8bit =
            device.IsUniformAndStorageBuffer8BitAccessSupported(),
        .support_storage_buffer_8bit = device.IsStorageBuffer8BitAccessSupported(),
        .support_int16 = device.IsShaderInt16Supported(),
        .support_uniform_and_storage_buffer_16bit =
            device.IsUniformAndStorageBuffer16BitAccessSupported(),
        .support_storage_buffer_16bit = device.IsStorageBuffer16BitAccessSupported(),
        .support_int64 = device.IsShaderInt64Supported(),
        .support_vertex_instance_id = false,
        .support_float_controls = device.IsKhrShaderFloatControlsSupported(),
        .support_separate_denorm_behavior =
            float_control.denormBehaviorIndependence == VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL,
        .support_separate_rounding_mode =
            float_control.roundingModeIndependence == VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL,
        .support_fp16_denorm_preserve = float_control.shaderDenormPreserveFloat16 != VK_FALSE,
        .support_fp16_rounding_rte =
            guest_float16 && float_control.shaderRoundingModeRTEFloat16 != VK_FALSE,
        .fp16_float_controls_shared_with_fp64 =
            float_control.denormBehaviorIndependence ==
                VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_32_BIT_ONLY ||
            float_control.roundingModeIndependence ==
                VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_32_BIT_ONLY,
        .fp16_float_controls_independent_of_fp32 =
            float_control.denormBehaviorIndependence != VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE &&
            float_control.roundingModeIndependence != VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE,
        .support_fp64_rounding_rte = float_control.shaderRoundingModeRTEFloat64 != VK_FALSE,
        .support_fp64_denorm_preserve = float_control.shaderDenormPreserveFloat64 != VK_FALSE,
        .support_fp32_denorm_preserve = float_control.shaderDenormPreserveFloat32 != VK_FALSE,
        .support_fp16_denorm_flush = float_control.shaderDenormFlushToZeroFloat16 != VK_FALSE,
        .support_fp32_denorm_flush = float_control.shaderDenormFlushToZeroFloat32 != VK_FALSE,
        .support_fp16_signed_zero_nan_preserve =
            float_control.shaderSignedZeroInfNanPreserveFloat16 != VK_FALSE,
        .support_fp32_signed_zero_nan_preserve =
            float_control.shaderSignedZeroInfNanPreserveFloat32 != VK_FALSE,
        .support_fp64_signed_zero_nan_preserve =
            float_control.shaderSignedZeroInfNanPreserveFloat64 != VK_FALSE,
        .support_explicit_workgroup_layout = device.IsKhrWorkgroupMemoryExplicitLayoutSupported(),
        .support_workgroup_layout_8bit_access =
            device.IsWorkgroupMemoryExplicitLayout8BitAccessSupported(),
        .support_workgroup_layout_16bit_access =
            device.IsWorkgroupMemoryExplicitLayout16BitAccessSupported(),
        .support_shader_quad_control = device.IsKhrShaderQuadControlSupported(),
        .support_maximal_reconvergence = device.IsKhrShaderMaximalReconvergenceSupported(),
        .support_quad_shuffles = device.IsSubgroupFeatureSupported(VK_SUBGROUP_FEATURE_QUAD_BIT),
        .support_vote = device.IsSubgroupFeatureSupported(VK_SUBGROUP_FEATURE_VOTE_BIT),
        .support_shuffle_relative =
            device.IsSubgroupFeatureSupported(VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT),
        .supported_subgroup_stages = supported_subgroup_stages,
        .support_viewport_index_layer_non_geometry =
            device.IsExtShaderViewportIndexLayerSupported(),
        .support_viewport_mask = device.IsNvViewportArray2Supported(),
        .support_typeless_image_loads = formatless_reads,
        .support_demote_to_helper_invocation =
            device.IsExtShaderDemoteToHelperInvocationSupported(),
        .support_int64_atomics = device.IsExtShaderAtomicInt64Supported(),
        .support_shared_int64_atomics = device.IsSharedInt64AtomicsSupported(),
        .support_derivative_control = true,
        .support_geometry_shader_passthrough = device.IsNvGeometryShaderPassthroughSupported(),
        .support_native_ndc = device.IsExtDepthClipControlSupported(),
        .support_scaled_attributes = !device.MustEmulateScaledFormats(),
        .support_multi_viewport = device.SupportsMultiViewport(),
        .support_geometry_streams = device.AreTransformFeedbackGeometryStreamsSupported(),
        .support_sampled_image_array_nonuniform_indexing =
            device.IsSampledImageArrayNonUniformIndexingSupported(),
        .support_storage_image_array_nonuniform_indexing =
            device.IsStorageImageArrayNonUniformIndexingSupported(),
        .support_uniform_texel_buffer_array_nonuniform_indexing =
            device.IsUniformTexelBufferArrayNonUniformIndexingSupported(),
        .support_storage_texel_buffer_array_nonuniform_indexing =
            device.IsStorageTexelBufferArrayNonUniformIndexingSupported(),
        .select_global_memory_buffer = driver_id == VK_DRIVER_ID_NVIDIA_PROPRIETARY &&
                                       device.IsNonUniformStorageBufferPointerSupported(),

        .warp_size_potentially_larger_than_guest = device.IsWarpSizePotentiallyBiggerThanGuest(),

        .lower_left_origin_mode = false,
        .need_declared_frag_colors = false,
        .need_gather_subpixel_offset = driver_id == VK_DRIVER_ID_AMD_PROPRIETARY ||
                                       driver_id == VK_DRIVER_ID_AMD_OPEN_SOURCE ||
                                       driver_id == VK_DRIVER_ID_MESA_RADV ||
                                       driver_id == VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS ||
                                       driver_id == VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA ||
                                       driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY ||
                                       driver_id == VK_DRIVER_ID_MESA_TURNIP,

        .has_broken_spirv_clamp = driver_id == VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS,
        .has_broken_spirv_position_input = driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY,
        .has_broken_unsigned_image_offsets = false,
        .has_broken_signed_operations = false,
        .has_broken_fp16_float_controls = driver_id == VK_DRIVER_ID_NVIDIA_PROPRIETARY,
        .max_compute_shared_memory_size = device.GetMaxComputeSharedMemorySize(),
        .has_broken_fp32_denorm_flush = driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY,
        // EDEN_NX2_KEEP_DEMOTE=1: keep the plain demote (to compare pictures)
        .has_broken_demote_in_pipeline_libraries = driver_id == VK_DRIVER_ID_AMD_PROPRIETARY &&
                                                   std::getenv("EDEN_NX2_KEEP_DEMOTE") == nullptr,
        .ignore_nan_fp_comparisons = false,
        .has_broken_spirv_subgroup_mask_vector_extract_dynamic =
            driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY &&
            device.GetDriverVersion() < VK_MAKE_VERSION(512, 672, 0),
        .has_broken_spirv_subgroup_shuffle = driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY,
        .has_broken_spirv_fragment_shuffle = driver_id == VK_DRIVER_ID_AMD_PROPRIETARY,
        .max_subgroup_size = device.GetMaxSubgroupSize(),
        .has_broken_robust =
            device.IsNvidia() && device.GetNvidiaArch() <= NvidiaArchitecture::Arch_Pascal,
        .has_broken_global_memory_search_call =
            driver_id == VK_DRIVER_ID_NVIDIA_PROPRIETARY &&
            device.GetNvidiaArch() <= NvidiaArchitecture::Arch_Pascal,
        // Mesa MR 45092 ("radv: Clear stale vertex user SGPR state when binding mesh shaders"),
        // in 26.2.5. Only GFX11+ is affected, but the workaround costs one SGPR read anywhere.
        .has_broken_mesh_user_sgprs = driver_id == VK_DRIVER_ID_MESA_RADV &&
                                      device.GetDriverVersion() < VK_MAKE_VERSION(26, 2, 5),
        .min_ssbo_alignment = device.GetStorageBufferAlignment(),
        .max_user_clip_distances = device.GetMaxUserClipDistances()
    };
    profile.support_cooperative_hmma =
        device.IsCooperativeHmmaSupported() && TestCooperativeHmma(device);
    profile.support_cooperative_hmma_16x16x16 =
        !profile.support_cooperative_hmma && device.IsCooperativeHmma16x16x16Supported();
    if (profile.support_cooperative_hmma_16x16x16) {
        LOG_INFO(Render_Vulkan, "Guest tensor operations run on 16x16x16 cooperative matrices");
    }
    // Apple GPUs run compute in 32-lane SIMD groups, the tiles' and the staging's granularity,
    // though MoltenVK reports a minimum subgroup size of 4; other MoltenVK hosts may run smaller
    // subgroups.
    constexpr u32 APPLE_VENDOR_ID = 0x106B;
    profile.support_cooperative_hmma_8x8x8 =
        !profile.support_cooperative_hmma && !profile.support_cooperative_hmma_16x16x16 &&
        device.GetVendorID() == APPLE_VENDOR_ID && device.IsCooperativeHmma8x8x8Supported() &&
        TestCooperativeHmmaTiles(device);
    // Ocarina's output network (145 HMMAs a thread): 47 ms a dispatch on an M4 Pro through
    // shuffles, 8 ms through shared memory.
    profile.software_hmma_through_shared_memory = device.IsMoltenVK() &&
                                                  device.GetVendorID() == APPLE_VENDOR_ID &&
                                                  !profile.support_cooperative_hmma &&
                                                  !profile.support_cooperative_hmma_16x16x16 &&
                                                  !profile.support_cooperative_hmma_8x8x8;
    if (profile.software_hmma_through_shared_memory) {
        LOG_INFO(Render_Vulkan, "Software guest tensor operations read shared memory");
    }
    if (profile.has_broken_mesh_user_sgprs) {
        LOG_INFO(Render_Vulkan, "RADV before 26.2.5: native mesh shaders read the grid size to "
                                "avoid the stale mesh user SGPR hang");
    }
    if (profile.select_global_memory_buffer) {
        constexpr std::array arch_names{"Kepler or older", "Maxwell", "Pascal", "Volta", "Turing",
                                        "Ampere or newer"};
        LOG_INFO(Render_Vulkan, "NVIDIA {}: global memory accesses search the bound buffers {}",
                 arch_names[static_cast<size_t>(device.GetNvidiaArch())],
                 profile.has_broken_global_memory_search_call
                     ? "inline in every stage"
                     : "through one non-inlined function outside task and mesh programs");
    }

    host_info = Shader::HostTranslateInfo{
        .min_ssbo_alignment = device.GetStorageBufferAlignment(),
        .max_per_stage_descriptor_sampled_images = device.GetMaxPerStageDescriptorSampledImages(),
        .max_per_stage_resources = device.GetMaxPerStageResources(),
        .max_per_stage_descriptor_storage_buffers = device.GetMaxPerStageDescriptorStorageBuffers(),
        .max_per_stage_descriptor_samplers = device.GetMaxPerStageDescriptorSamplers(),
        .max_descriptor_set_samplers = device.GetMaxDescriptorSetSamplers(),
        .max_descriptor_set_uniform_buffers = device.GetMaxDescriptorSetUniformBuffers(),
        .max_descriptor_set_uniform_buffers_dynamic = device.GetMaxDescriptorSetUniformBuffersDynamic(),
        .max_descriptor_set_storage_buffers = device.GetMaxDescriptorSetStorageBuffers(),
        .max_descriptor_set_storage_buffers_dynamic = device.GetMaxDescriptorSetStorageBuffersDynamic(),
        .max_descriptor_set_sampled_images = device.GetMaxDescriptorSetSampledImages(),
        .max_descriptor_set_storage_images = device.GetMaxDescriptorSetStorageImages(),
        .max_descriptor_set_input_attachements = device.GetMaxDescriptorSetInputAttachments(),
        .max_compute_shared_memory_size = device.GetMaxComputeSharedMemorySize(),
        .support_float64 = device.IsFloat64Supported(),
        .support_float16 = guest_float16,
        .support_int64 = device.IsShaderInt64Supported(),
        .needs_demote_reorder = driver_id == VK_DRIVER_ID_AMD_PROPRIETARY ||
                                driver_id == VK_DRIVER_ID_AMD_OPEN_SOURCE ||
                                driver_id == VK_DRIVER_ID_SAMSUNG_PROPRIETARY,
        .support_snorm_render_buffer = true,
        .support_viewport_index_layer = device.IsExtShaderViewportIndexLayerSupported(),
        .support_viewport_mask = device.IsNvViewportArray2Supported(),
        .support_geometry_shader_passthrough = device.IsNvGeometryShaderPassthroughSupported(),
        .support_conditional_barrier = device.SupportsConditionalBarriers(),
        .single_lane_geometry_subgroups = !profile.SupportsSubgroupStage(Shader::Stage::Geometry),
        .support_byte_addressed_r16 = true,
        // The arrays are indexed per invocation, which needs nonuniform indexing to be defined.
        .support_handle_table_arrays = device.IsSampledImageArrayNonUniformIndexingSupported(),
        .needs_lrz_disable = driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY,
        .needs_typeless_read_formats = !formatless_reads,
        .support_storage_image_extended_formats = device.IsStorageImageExtendedFormatsSupported(),
    };
    // MoltenVK allows 16 samplers a stage, but more in sets from update-after-bind pools, which
    // it puts in Metal argument buffers. Layouts over the core limits take such a pool
    // (DescriptorLayoutBuilder).
    if (const auto limits = device.UpdateAfterBindSampledLimits()) {
        host_info.max_per_stage_descriptor_samplers = limits->per_stage_samplers;
        host_info.max_per_stage_descriptor_sampled_images = limits->per_stage_sampled_images;
        host_info.max_per_stage_resources = limits->per_stage_resources;
        host_info.max_descriptor_set_samplers = limits->set_samplers;
        host_info.max_descriptor_set_sampled_images = limits->set_sampled_images;
        LOG_INFO(Render_Vulkan,
                 "Descriptor sets over the core limits ({} samplers a stage) use update-after-bind "
                 "pools: up to {} samplers and {} sampled images a stage",
                 device.GetMaxPerStageDescriptorSamplers(), limits->per_stage_samplers,
                 limits->per_stage_sampled_images);
    }
    host_info.ApplyDescriptorLimitPolicy();

    LOG_INFO(Render_Vulkan,
             "Bindless handle tables: sampled image arrays indexed per invocation {}, up to {} "
             "sampled images per stage",
             device.IsSampledImageArrayNonUniformIndexingSupported() ? "supported" : "unsupported",
             host_info.max_per_stage_descriptor_sampled_images);

    if (device.GetMaxVertexInputAttributes() < Maxwell::NumVertexAttributes) {
        LOG_WARNING(Render_Vulkan, "maxVertexInputAttributes is too low: {} < {}",
                    device.GetMaxVertexInputAttributes(), Maxwell::NumVertexAttributes);
    }
    if (device.GetMaxVertexInputBindings() < Maxwell::NumVertexArrays) {
        LOG_WARNING(Render_Vulkan, "maxVertexInputBindings is too low: {} < {}",
                    device.GetMaxVertexInputBindings(), Maxwell::NumVertexArrays);
    }

    LOG_INFO(Render_Vulkan, "DynamicState setting value: {}", u32(Settings::values.dyna_state.GetValue()));

    dynamic_features = {};
    // Keys without the driver, so that a driver update keeps the recorded pipelines
    dynamic_features.driver_id = 0;
    dynamic_features.driver_version = 0;

    // User granularity enforced in vulkan_device.cpp switch statement:
    //   Level 0: Core Dynamic States only
    //   Level 1: Core + EDS1
    //   Level 2: Core + EDS1 + EDS2 (accumulative)
    //   Level 3: Core + EDS1 + EDS2 + EDS3 (accumulative)
    // Here we only verify if extensions were successfully loaded by the device

    dynamic_features.has_extended_dynamic_state =
        device.IsExtExtendedDynamicStateSupported();

    dynamic_features.has_extended_dynamic_state_2 =
        device.IsExtExtendedDynamicState2Supported();
    dynamic_features.has_extended_dynamic_state_2_logic_op =
        device.IsExtExtendedDynamicState2ExtrasSupported();
    dynamic_features.has_extended_dynamic_state_2_patch_control_points = false;

    dynamic_features.has_extended_dynamic_state_3_blend =
        device.IsExtExtendedDynamicState3BlendingSupported();
    dynamic_features.has_extended_dynamic_state_3_enables =
        device.IsExtExtendedDynamicState3EnablesSupported();
    dynamic_features.has_color_write_enable =
        device.IsExtColorWriteEnableSupported();
    dynamic_features.has_dynamic_state3_depth_clamp_enable =
        dynamic_features.has_extended_dynamic_state_3_enables &&
        device.SupportsDynamicState3DepthClampEnable();
    dynamic_features.has_dynamic_state3_logic_op_enable =
        dynamic_features.has_extended_dynamic_state_3_enables &&
        device.SupportsDynamicState3LogicOpEnable();
    dynamic_features.has_dynamic_state3_line_stipple_enable =
        dynamic_features.has_extended_dynamic_state_3_enables &&
        device.SupportsDynamicState3LineStippleEnable();

    // VIDS: Independent toggle (not affected by dyna_state levels)
    dynamic_features.has_dynamic_vertex_input =
        device.IsExtVertexInputDynamicStateSupported() &&
        Settings::values.vertex_input_dynamic_state.GetValue();
    dynamic_features.has_static_vertex_repack =
        StaticVertexRepackEnabled(device.GetMinVertexInputBindingStrideAlignment());
    VideoCommon::Nx2FastDraw::g_dynamic_vertex_input.store(
        dynamic_features.has_dynamic_vertex_input, std::memory_order_relaxed);
    VideoCommon::Nx2FastDraw::g_dynamic_vertex_streams.store(
        dynamic_features.has_dynamic_vertex_input && dynamic_features.has_extended_dynamic_state,
        std::memory_order_relaxed);
    {
        using Bit = VideoCommon::Nx2FastDraw::DynamicStateBit;
        u8 dynamic_mask = Bit::Core;
        if (dynamic_features.has_extended_dynamic_state) {
            dynamic_mask |= Bit::Ext1;
        }
        if (dynamic_features.has_extended_dynamic_state_2) {
            dynamic_mask |= Bit::Ext2;
        }
        if (dynamic_features.has_extended_dynamic_state_3_blend) {
            dynamic_mask |= Bit::Ext3Blend;
        }
        VideoCommon::Nx2FastDraw::g_dynamic_state_mask.store(dynamic_mask,
                                                             std::memory_order_relaxed);
    }

    dynamic_features.has_provoking_vertex = device.IsExtProvokingVertexSupported();
    dynamic_features.has_provoking_vertex_first_mode =
        device.SupportsProvokingVertexFirstMode();
    dynamic_features.has_provoking_vertex_last_mode =
        device.SupportsProvokingVertexLastMode();
    dynamic_features.has_provoking_vertex_tf_preserve =
        device.SupportsTransformFeedbackProvokingVertexPreservation();

    const size_t cpu_threads = GetTotalPipelineWorkers();
    const size_t driver_threads =
        device.HasBrokenParallelShaderCompiling()
            ? 1
            : std::min(cpu_threads, std::max<size_t>(std::thread::hardware_concurrency() / 2, 2));
    // EDEN_NX2_PRECOMPILE_GPL turns the extension on elsewhere for the precompile's libraries
    // alone: the game's pipelines stay whole there.
    if (device.IsExtGraphicsPipelineLibraryEnabled() &&
        !device.HasBrokenParallelShaderCompiling() &&
        !device.IsKhrPipelineExecutablePropertiesEnabled() &&
        (std::getenv("EDEN_NX2_PRECOMPILE_GPL") == nullptr ||
         device.GetDriverID() == VK_DRIVER_ID_NVIDIA_PROPRIETARY)) {
        fragment_library_workers.reset(new Common::ThreadWorker{
            driver_threads, "VkFragmentBuilder", {}, Common::ThreadPlacement::Background});
        LOG_INFO(Render_Vulkan, "Fast-linked graphics pipeline libraries enabled");
    }
    shader_jobs.emplace(VideoCommon::ShaderJobConfig{
        .cpu_threads = cpu_threads,
        .driver_threads = device.IsAmdLegacyGcn() ? std::min<size_t>(driver_threads, 2)
                                                  : driver_threads,
        .name = "VkShader",
    });
}

namespace {
// Pipelines the last two sessions used are built at boot. Each holds ~0.45 MB of driver memory:
// title 1 built 4,800 from eight sessions, 1.5 GB more than building them on first use (but that
// stalled frames 4x as often), while one session of its title screen uses ~1,500.
// MoltenVK keeps the previous eight sessions: a pipeline built while playing goes through
// SPIR-V -> MSL -> Metal, far more than the 2-3 ms the shorter window assumes, so each one
// built at boot is a stutter avoided.
// Ocarina still built pipelines for 1-2 s of every 10 s early in play with two sessions kept:
// keep sixteen (#161).
constexpr u8 UsedPipelinesMaxAge = 16;
constexpr u8 UsedPipelinesMaxAgeMoltenVK = 8;

// Loading Shaders always waits for the pipelines the last two sessions used. Those of older
// sessions go first in the background prebuild, and the load waits for them only while it has
// run less than OlderUsedPipelinesWait: where the driver's cache misses
// (AMD's Windows driver after a new build or driver changed the SPIR-V: ~70 ms a pipeline, an
// Ocarina used list of 14,687 took ~18 min) the game starts and they keep building.
constexpr u8 AwaitedUsedSessions = 2;
constexpr std::chrono::seconds OlderUsedPipelinesWait{60};

u8 MaxUsedPipelineAge(const Device& device) {
    if (device.IsMoltenVK()) {
        return UsedPipelinesMaxAgeMoltenVK;
    }
    return UsedPipelinesMaxAge;
}

// Without a list of the pipelines recent sessions used (the first boot with this cache, or a session
// that ended before saving it), this many cached graphics pipelines at most are built at boot and the
// rest when first needed. A cache that grew over many builds held 48k pipelines, ~21 GB of driver
// memory built before the game started; the list is only saved at exit or after two minutes, so a
// boot that ran out of memory never saved one and the next boot did the same.
constexpr size_t MaxPipelinesWithoutUsedList = 3000;

// Shader cache v2: bytes a job's stage is taken to hold for the scheduler's budget. EGLA-80
// measured ~100 MiB of commit per driver compile in flight (24 at once held ~2.5 GB more than
// idle). A translation's IR pools grow with the program; first guesses until measured.
constexpr u64 DriverCompileBytes = u64{96} << 20;

u64 TranslationBytes(u64 record_bytes) {
    return std::clamp<u64>(record_bytes * 512, u64{8} << 20, u64{512} << 20);
}

u64 IrBytes(std::span<const Shader::IR::Program> programs) {
    u64 bytes{};
    for (const Shader::IR::Program& program : programs) {
        for (const Shader::IR::Block* const block : program.blocks) {
            bytes += sizeof(Shader::IR::Block) + block->Instructions().size() * sizeof(Shader::IR::Inst);
        }
    }
    return bytes;
}

// A graphics pipeline unused for this many frames (~2.5 min at 60 FPS) may be destroyed.
constexpr u64 EvictAfterFrames = 9000;

/// Built graphics pipelines kept before unused ones are destroyed (KeptPipelinesForMemory). 0 on
/// Android, where driver memory is short: every pipeline unused for EvictAfterFrames is destroyed
/// there, except up to MaxUnusedPrebuiltPipelines prebuilt ones no draw has used.
size_t KeptPipelines() {
#ifdef __ANDROID__
    return 0;
#else
    static const size_t kept = KeptPipelinesForMemory(Common::GetMemInfo().TotalPhysicalMemory);
    return kept;
#endif
}

/// Destroys the pipelines of `pipelines` (a map or a deque of pairs holding unique_ptrs), telling
/// the frontend every few hundred that the teardown still moves: tens of thousands of them took
/// longer than the frontend waited for the emulation thread.
template <typename Container>
void DestroyPipelinesWithProgress(Container& pipelines) {
    constexpr size_t ProgressEvery = 256;
    size_t destroyed = 0;
    for (auto& entry : pipelines) {
        entry.second.reset();
        if (++destroyed % ProgressEvery == 0) {
            Common::NoteShutdownProgress();
        }
    }
    pipelines.clear();
    Common::NoteShutdownProgress();
}

/// Why a draw or dispatch built its pipeline at run time
enum class RuntimeBuild : size_t {
    Recorded, ///< Graphics, recorded on disk but not built at boot: translated from live state
    New,      ///< Graphics, in no record
    Evicted,  ///< Graphics, translated again after eviction
    Compute,
    Kept,     ///< Graphics, rebuilt from the SPIR-V kept at eviction, compiled on workers
    Prebuild, ///< Graphics, from the background prebuild while queued (built here) or building
};

void ReportRuntimePipeline(RuntimeBuild kind, std::chrono::steady_clock::duration elapsed,
                           std::string_view shaders = {},
                           std::chrono::nanoseconds translation_wait = {},
                           std::chrono::nanoseconds stage_translation = {});
void LogRuntimePipelineTotals();
} // Anonymous namespace

PipelineCache::~PipelineCache() {
    serialization_stop.request_stop();
    StopBackgroundJobs();
    // The pipelines' builds end before the driver pipeline cache they build into goes.
    shader_jobs->Shutdown();
    Common::NoteShutdownProgress();
    serialization_thread.WaitForRequests();
    Common::NoteShutdownProgress();
    SaveUsedPipelines();
    if (use_vulkan_pipeline_cache && !vulkan_pipeline_cache_filename.empty()) {
        SerializeVulkanPipelineCache(vulkan_pipeline_cache_filename, vulkan_pipeline_cache,
                                     CACHE_VERSION);
    }
    Common::NoteShutdownProgress();
    LogRuntimePipelineTotals();
    // After the records the serialization thread queued: its writer drains on destruction
    shader_cache_v2 = nullptr;
    cache_v2.reset();
    Common::NoteShutdownProgress();
    DestroyPipelinesWithProgress(graphics_cache);
    DestroyPipelinesWithProgress(evicted_pipelines);
    if (pipeline_binaries) {
        pipeline_binaries->LogCounts("at the end of the session");
        pipeline_binaries.reset();
    }
}

void PipelineCache::SaveUsedPipelines() {
    used_pipelines_saved = std::chrono::steady_clock::now();
    // A session too short to say what the game uses (a boot to the menu) keeps the old list.
    constexpr size_t MinimumUsed = 64;
    if (!cache_v2 || used_this_session.size() + used_and_evicted.size() < MinimumUsed) {
        return;
    }
    // This session's record, written by the cache's thread; older sessions keep theirs.
    VideoCommon::ShaderCacheV2::UsedRecord record{.session_time = used_session_time};
    for (const auto& [key, pipeline] : graphics_cache) {
        if (used_this_session.contains(pipeline.get())) {
            record.pipelines.push_back(key.Hash());
        }
    }
    record.pipelines.insert(record.pipelines.end(), used_and_evicted.begin(),
                            used_and_evicted.end());
    std::ranges::sort(record.pipelines);
    record.pipelines.erase(std::ranges::unique(record.pipelines).begin(), record.pipelines.end());
    cache_v2->Writer().Append(VideoCommon::ShaderCacheV2::RecordKind::Used, used_session_key,
                              VideoCommon::ShaderCacheV2::EncodeUsed(record));
}

GraphicsPipeline* PipelineCache::CurrentGraphicsPipeline(bool key_unchanged) {
    VideoCommon::GpuSplit::BackOwned("PipelineCache::CurrentGraphicsPipeline");

    if (VideoCommon::GpuSplit::TracksGraphicsLookups()) {
        ++graphics_lookups;
        last_lookup_kept = false;
    }
    std::array<u64, 6> hashes;
    if (key_unchanged) {
        hashes = graphics_key.unique_hashes;
    }
    if (!RefreshStages(graphics_key.unique_hashes)) {
        current_pipeline = nullptr;
        return nullptr;
    }
    const bool mesh_draw =
        maxwell3d->GetNativeMacroEngine().native_turing && maxwell3d->regs.IsMeshEnabled();
    // Refresh would rebuild the key current_pipeline was found with: same registers, programs and
    // topology (its parts kept behind dirty flags come from the same registers).
    if (key_unchanged && current_pipeline != nullptr && !mesh_draw && !vertex_input_lent &&
        hashes == graphics_key.unique_hashes) {
        last_lookup_kept = true;
        current_pipeline->MarkUsed(frame_count);
        if (current_pipeline->IsBuilt()) [[likely]] {
            return current_pipeline;
        }
        return BuiltPipeline(current_pipeline);
    }
    if (vertex_input_lent && !mesh_draw) {
        // Refresh keeps the key's vertex input until the registers change it.
        vertex_input_lent = false;
        maxwell3d->dirty.flags[Dirty::VertexInput] = true;
    }
    graphics_key.state.Refresh(*maxwell3d, dynamic_features);
    if (mesh_draw) {
        // Before the transitions, which hold the lender's key
        if (!mesh_vertex_inputs_seeded) {
            mesh_vertex_inputs_seeded = true;
            for (const auto& [key, pipeline] : graphics_cache) {
                if (CanSeedMeshVertexInput(pipeline.get())) {
                    mesh_vertex_inputs.Add(key);
                }
            }
        }
        vertex_input_lent |= mesh_vertex_inputs.Lend(graphics_key);
    }

    if (current_pipeline) {
        GraphicsPipeline* const next{current_pipeline->Next(graphics_key)};
        if (next) {
            current_pipeline = next;
            current_pipeline->MarkUsed(frame_count);
            if (current_pipeline->IsBuilt()) [[likely]] {
                return current_pipeline;
            }
            return BuiltPipeline(current_pipeline);
        }
    }
    return CurrentGraphicsPipelineSlowPath();
}

ComputePipeline* ComputePipelineCacheEntry::Get(bool native, GPUVAddr address,
                                                const ComputePipelineCacheKey& key) const {
    if (!pipeline && native) {
        throw Shader::RuntimeError(
            "Native compute pipeline unavailable: address={:#x} shader={:#016x} pipeline={:#016x}: {}",
            address, key.unique_hash, key.Hash(),
            failure.empty() ? "No compiler diagnostic was recorded" : failure);
    }
    return pipeline.get();
}

constexpr u32 MaxComputeRebuilds = 4;

bool PipelineCache::StaleNullPointerSlot(const ComputePipelineCacheEntry& entry) const {
    const auto& qmd{kepler_compute->launch_description};
    for (const auto& [index, offset] : entry.null_pointer_slots) {
        if (index >= qmd.const_buffer_config.size() ||
            ((qmd.const_buffer_enable_mask >> index) & 1) == 0) {
            continue;
        }
        const auto& cbuf{qmd.const_buffer_config[index]};
        if (offset + sizeof(u64) > cbuf.size) {
            continue; // The translator reads past the bound size as zero, too
        }
        const GPUVAddr slot{cbuf.Address() + offset};
        if (!gpu_memory->IsFullyMappedRange(slot, sizeof(u64))) {
            continue;
        }
        const GPUVAddr address{gpu_memory->Read<u64>(slot)};
        if (address != 0 && gpu_memory->IsWithinGPUAddressRange(address) &&
            gpu_memory->IsFullyMappedRange(address, 1)) {
            LOG_INFO(Render_Vulkan,
                     "Rebuilding compute program {:#x}: c{}[{:#x}] was null at translation and "
                     "now points to {:#x}",
                     kepler_compute->regs.code_loc.Address() + qmd.program_start, index, offset, address);
            return true;
        }
    }
    return false;
}

ComputePipelineLookupKey PipelineCache::DispatchLookupKey(
    const ComputePipelineCacheKey& key) const {
    const auto& qmd{kepler_compute->launch_description};
    const u32 high{kepler_compute->IsNativeMode() ? static_cast<u32>(qmd.local_crs_alloc.Value())
                                                  : 0U};
    return {key, qmd.local_pos_alloc + qmd.local_crs_alloc, high};
}

ComputePipeline* PipelineCache::CurrentComputePipeline(u64& native_key) {
    VideoCommon::GpuSplit::BackOwned("PipelineCache::CurrentComputePipeline");

    const ShaderInfo* const shader{ComputeShader()};
    if (!shader) {
        return nullptr;
    }
    native_key = shader->lowered_native ? shader->lowered_native->native_program_key : 0;
    const auto& qmd{kepler_compute->launch_description};
    const ComputePipelineCacheKey key{
        .unique_hash = shader->unique_hash,
        .shared_memory_size = qmd.shared_alloc,
        .workgroup_size{qmd.block_dim_x, qmd.block_dim_y, qmd.block_dim_z},
    };
    const ComputePipelineLookupKey lookup{DispatchLookupKey(key)};
    auto it{FindComputePipeline(compute_cache, lookup)};
    const bool is_new{it == compute_cache.end()};
    if (is_new) {
        auto created{CreateComputePipeline(key, shader)};
        const auto stored_key =
            created.pipeline ? TranslatedComputeKey(lookup, created.depends_on_local_memory_layout)
                             : lookup;
        it = compute_cache.try_emplace(stored_key).first;
        it->second = std::move(created);
    }
    ComputePipelineCacheEntry* entry{&it->second};
    const auto replace = [&](ComputePipelineCacheEntry&& rebuilt) {
        it = PublishComputeRebuild(compute_cache, it, std::move(rebuilt),
                                   [&](std::unique_ptr<ComputePipeline>&& pipeline) {
                                       retired_compute_pipelines.emplace_back(
                                           scheduler.CurrentTick(), std::move(pipeline));
                                   });
        entry = &it->second;
    };
    if (is_new) {
        // Built above
    } else if (entry->pending_rebuild) {
        if (entry->pending_rebuild->pipeline->IsBuilt()) {
            auto rebuilt{std::move(*entry->pending_rebuild)};
            entry->pending_rebuild.reset();
            if (rebuilt.pipeline->IsBound()) {
                replace(std::move(rebuilt));
            } else {
                LOG_WARNING(Render_Vulkan, "Keeping compute shader {:016x}: rebuild failed to compile",
                            key.unique_hash);
                retired_compute_pipelines.emplace_back(scheduler.CurrentTick(),
                                                       std::move(rebuilt.pipeline));
                entry->rebuilds = MaxComputeRebuilds;
            }
        }
    } else if (!entry->null_pointer_slots.empty() && entry->rebuilds < MaxComputeRebuilds &&
               StaleNullPointerSlot(*entry)) {
        // The translation dropped accesses through a pointer that was null back then. Which slots
        // the game fills depends on the area, so the new one keeps binding every pointer this one
        // binds, null now or not: a null pointer binds nothing.
        auto rebuilt{CreateComputePipeline(key, shader, entry->mapped_pointers)};
        // The current translation keeps running until the new one's driver compile is done.
        if (rebuilt.pipeline && entry->pipeline && !rebuilt.pipeline->IsBuilt()) {
            entry->pending_rebuild =
                std::make_unique<ComputePipelineCacheEntry>(std::move(rebuilt));
        } else if (rebuilt.pipeline && (!entry->pipeline || rebuilt.pipeline->IsBound())) {
            replace(std::move(rebuilt));
        } else {
            // Keep the working translation when the new one cannot be built (for example a
            // narrow access that now stays global across two buffers) or its driver compile
            // already failed, and stop retrying.
            LOG_WARNING(Render_Vulkan, "Keeping compute shader {:016x}: rebuild failed: {}",
                        key.unique_hash,
                        rebuilt.pipeline ? std::string{"driver compile failed"} : rebuilt.failure);
            if (rebuilt.pipeline) {
                retired_compute_pipelines.emplace_back(scheduler.CurrentTick(),
                                                       std::move(rebuilt.pipeline));
            }
            entry->rebuilds = MaxComputeRebuilds;
        }
    }
    if (!ServesLookup(it->first, lookup)) {
        // A rebuild for another dispatch's layout finished: this one needs its own.
        return CurrentComputePipeline(native_key);
    }
    if (VideoCommon::StutterTrace::Enabled() && !std::exchange(entry->used, true)) {
        VideoCommon::StutterTrace::CountLookup(
            is_new ? VideoCommon::StutterTrace::Lookup::ComputeNew
                   : VideoCommon::StutterTrace::Lookup::ComputePrebuilt);
    }
    ComputePipeline* const result =
        entry->Get(kepler_compute->IsNativeMode(),
                   kepler_compute->regs.code_loc.Address() + qmd.program_start, key);
    if (result != nullptr && kepler_compute->IsNativeMode()) {
        const u64 schema_gen = VideoCommon::Nx2ComputeWrites::Generation();
        const u64 code_addr = kepler_compute->regs.code_loc.Address() + qmd.program_start;
        const u64 as_id = gpu_memory->GetID();
        if (entry->write_schema_generation != schema_gen || entry->write_schema_addr != code_addr ||
            entry->write_schema_as != as_id) {
            VideoCommon::Nx2ComputeWrites::Publish(as_id, code_addr, result->ShaderInfo(),
                                                   entry->null_pointer_slots.empty());
            entry->write_schema_generation = schema_gen;
            entry->write_schema_addr = code_addr;
            entry->write_schema_as = as_id;
        }
    }
    return result;
}

ComputePipeline* PipelineCache::UnlentComputePipeline(u64& native_key) {
    VideoCommon::GpuSplit::BackOwned("PipelineCache::UnlentComputePipeline");
    const ShaderInfo* const shader{KnownComputeShader()};
    if (!shader) {
        return nullptr;
    }
    const auto& qmd{kepler_compute->launch_description};
    const ComputePipelineCacheKey key{
        .unique_hash = shader->unique_hash,
        .shared_memory_size = qmd.shared_alloc,
        .workgroup_size{qmd.block_dim_x, qmd.block_dim_y, qmd.block_dim_z},
    };
    const auto it{FindComputePipeline(compute_cache, DispatchLookupKey(key))};
    if (it == compute_cache.end()) {
        return nullptr;
    }
    ComputePipelineCacheEntry& entry{it->second};
    if (!entry.pipeline || entry.pending_rebuild ||
        (!entry.null_pointer_slots.empty() && entry.rebuilds < MaxComputeRebuilds &&
         StaleNullPointerSlot(entry)) ||
        !KnownComputeShaderChecks(shader)) {
        return nullptr;
    }
    native_key = shader->lowered_native ? shader->lowered_native->native_program_key : 0;
    if (VideoCommon::StutterTrace::Enabled() && !std::exchange(entry.used, true)) {
        VideoCommon::StutterTrace::CountLookup(VideoCommon::StutterTrace::Lookup::ComputePrebuilt);
    }
    ComputePipeline* const result = entry.pipeline.get();
    if (result != nullptr && kepler_compute->IsNativeMode()) {
        const u64 schema_gen = VideoCommon::Nx2ComputeWrites::Generation();
        const u64 code_addr = kepler_compute->regs.code_loc.Address() + qmd.program_start;
        const u64 as_id = gpu_memory->GetID();
        if (entry.write_schema_generation != schema_gen || entry.write_schema_addr != code_addr ||
            entry.write_schema_as != as_id) {
            VideoCommon::Nx2ComputeWrites::Publish(as_id, code_addr, result->ShaderInfo(),
                                                   entry.null_pointer_slots.empty());
            entry.write_schema_generation = schema_gen;
            entry.write_schema_addr = code_addr;
            entry.write_schema_as = as_id;
        }
    }
    return result;
}

void PipelineCache::LoadDiskResources(u64 title_id, std::stop_token stop_loading,
                                      const VideoCore::DiskResourceLoadCallback& callback) {
    if (title_id == 0) {
        return;
    }
    if (!pipeline_cache_filename.empty()) {
        StopBackgroundJobs();
        serialization_thread.WaitForRequests();
        if (use_vulkan_pipeline_cache && !vulkan_pipeline_cache_filename.empty()) {
            SerializeVulkanPipelineCache(vulkan_pipeline_cache_filename, vulkan_pipeline_cache,
                                         CACHE_VERSION);
        }
        shader_cache_v2 = nullptr;
        cache_v2.reset();
        pipeline_binaries.reset();
        stage_store.reset();
    }

    namespace StutterTrace = VideoCommon::StutterTrace;
    const auto load_begin = std::chrono::steady_clock::now();
    StutterTrace::BootMarker("shader_load_begin");
    const auto shader_dir{Common::FS::GetEdenPath(Common::FS::EdenPath::ShaderDir)};
    const auto base_dir{shader_dir / fmt::format("{:016x}", title_id)};
    if (!Common::FS::CreateDir(shader_dir) || !Common::FS::CreateDir(base_dir)) {
        LOG_ERROR(Common_Filesystem, "Failed to create pipeline cache directories");
        return;
    }
    namespace CacheV2 = VideoCommon::ShaderCacheV2;
    pipeline_cache_filename = base_dir / CacheV2::FileName;
    // Left by a boot load that never finished (a driver crash, abort or hang): this boot builds
    // nothing from the cache. The lock is held for as long as the marker may be there, so while
    // another emulator holds it, its load is running (or its crash dump is being written).
    auto boot_marker = pipeline_cache_filename;
    boot_marker += ".booting";
    auto boot_lock_path = boot_marker;
    boot_lock_path += ".lock";
    const Common::FS::FileLock boot_lock{boot_lock_path};
    const bool build_at_boot =
        boot_lock.Held() ? !Common::FS::Exists(boot_marker) : !boot_lock.Busy();
    if (boot_lock.Busy()) {
        LOG_WARNING(Render_Vulkan, "Shader cache v2: another emulator is loading this title's "
                                   "cache; building none at boot this time");
    } else if (!build_at_boot) {
        LOG_WARNING(Render_Vulkan, "Shader cache v2: the last boot ended while building cached "
                                   "pipelines; building none at boot this time");
    }
    const auto migration =
        MigrateLegacyPipelineCache(base_dir, pipeline_cache_filename, MaxUsedPipelineAge(device));
    if (migration.version) {
        LOG_INFO(Render_Vulkan,
                 "Shader cache v2 started from the version {} cache: {} graphics and {} "
                 "compute pipelines ({} records collapsed), {} used-list entries",
                 *migration.version, migration.graphics, migration.compute, migration.collapsed,
                 migration.used);
    } else if (migration.failed) {
        LOG_WARNING(Render_Vulkan, "Couldn't start shader cache v2 from the older cache");
    }
    cache_v2 = std::make_unique<CacheV2::Cache>(pipeline_cache_filename);
    if (!build_at_boot) {
        cache_v2->KeepStalePrograms();
    }
    shader_cache_v2 = cache_v2.get();
    pipeline_binaries = PipelineBinaries::Open(device, base_dir);
    // EDEN_NX2_LIBRARY_BINARIES: GPL shader libraries kept as pipeline binaries in a file of ours
    LibraryBinaries::Init(device.GetDispatchLoader(), *device.GetLogical(),
                          device.IsKhrPipelineBinarySupported(), device.GetDriverID(),
                          device.GetDriverVersion(), device.GetPipelineCacheUUID(),
                          base_dir / "lichii-cache.v2.libraries.bin");
    // Without the lock: another emulator's appends are complete records or a cut-off tail.
    // The payload hashes are checked on the shader job workers.
    auto log_v2 = std::make_shared<CacheV2::LogFile>(CacheV2::ReadLogFile(
        pipeline_cache_filename, [this](size_t count, const std::function<void(size_t)>& task) {
            VideoCommon::ParallelFor(*shader_jobs, count, task);
        }));
    cache_v2->LoadPrograms(log_v2->parsed.live);
    const CacheV2::LogStats& stats = log_v2->parsed.stats;
    LOG_INFO(Render_Vulkan,
             "Shader cache v2: {} bytes, {} live records, {} superseded, {} tombstones, {} "
             "damaged headers, {} damaged records, {} bytes skipped, {} bytes cut off",
             stats.file_size, stats.live, stats.superseded, stats.tombstones, stats.bad_headers,
             stats.bad_payloads, stats.skipped_bytes, stats.torn_tail_bytes);
    std::vector<u64> expired_sessions;
    used_pipelines =
        UsedPipelinesFromLog(log_v2->parsed.live, MaxUsedPipelineAge(device), expired_sessions);
    for (const u64 session : expired_sessions) {
        cache_v2->Writer().Append(CacheV2::RecordKind::Tombstone, session,
                                  CacheV2::TombstonePayload(CacheV2::RecordKind::Used));
    }
    used_session_time = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                             std::chrono::system_clock::now().time_since_epoch())
                                             .count());
    used_session_key = used_session_time ^ std::random_device{}();
    used_pipelines_saved = std::chrono::steady_clock::now();

    namespace ShaderWarm = VideoCommon::ShaderWarm;
    const bool precache =
        ShaderWarm::PrecacheBeforeStart(
            Settings::values.precache_shaders.GetValue(), ShaderWarm::TakeWarmBeforeStart(),
            ShaderWarm::WarmRequested(ShaderWarm::ComputeWarmPath(title_id))) &&
        build_at_boot;
    if (use_vulkan_pipeline_cache) {
        vulkan_pipeline_cache_filename =
            VideoCommon::VersionedPipelineCachePath(base_dir, "vulkan_pipelines", CACHE_VERSION);
        if (VideoCommon::CarryOverPipelineCache(
                base_dir, "vulkan_pipelines", VULKAN_CACHE_MAGIC_NUMBER,
                VideoCommon::CompatibleVulkanPipelineCacheVersions, CACHE_VERSION)
                .failed) {
            LOG_WARNING(Render_Vulkan,
                        "Couldn't copy the older driver pipeline cache; this one starts empty");
        }
        vulkan_pipeline_cache =
            LoadVulkanPipelineCache(vulkan_pipeline_cache_filename, CACHE_VERSION);
        if (!vulkan_pipeline_cache_restored) {
            // The precache progress names builds the lost cache held. Dropped before the empty
            // cache is saved, which would make the progress readable again at the next boot.
            std::error_code ec;
            std::filesystem::remove(
                ShaderWarm::WarmProgressPath(ShaderWarm::ComputeWarmPath(title_id)), ec);
        }
    }
    if (boot_lock.Held() && !Common::FS::NewFile(boot_marker)) {
        LOG_WARNING(Common_Filesystem, "Couldn't create {}",
                    Common::FS::PathToUTF8String(boot_marker));
    }
    LoadPipelinesV2(title_id, std::move(log_v2), stop_loading, callback, load_begin, precache,
                    build_at_boot);
    if (boot_lock.Held()) {
        Common::FS::RemoveFile(boot_marker);
    }
}

bool PipelineCache::KeyFitsDevice(const GraphicsPipelineCacheKey& key) const {
    if ((key.state.extended_dynamic_state != 0) != dynamic_features.has_extended_dynamic_state ||
        (key.state.extended_dynamic_state_2 != 0) !=
            dynamic_features.has_extended_dynamic_state_2 ||
        (key.state.extended_dynamic_state_2_logic_op != 0) !=
            dynamic_features.has_extended_dynamic_state_2_logic_op ||
        (key.state.extended_dynamic_state_3_blend != 0) !=
            dynamic_features.has_extended_dynamic_state_3_blend ||
        (key.state.extended_dynamic_state_3_enables != 0) !=
            dynamic_features.has_extended_dynamic_state_3_enables ||
        (key.state.color_write_enable_dynamic != 0) != dynamic_features.has_color_write_enable ||
        (key.state.dynamic_vertex_input != 0) != dynamic_features.has_dynamic_vertex_input) {
        return false;
    }
    const bool key_requests_provoking_last = key.state.provoking_vertex_last != 0;
    if (key_requests_provoking_last && !dynamic_features.has_provoking_vertex_last_mode) {
        return false;
    }
    const bool key_uses_transform_feedback = key.state.xfb_enabled != 0;
    return !key_uses_transform_feedback || !key_requests_provoking_last ||
           dynamic_features.has_provoking_vertex_tf_preserve;
}

PipelineBuildQueue PipelineCache::BuildQueue(bool build_in_parallel, u64 cpu_bytes) {
    if (!build_in_parallel) {
        return {.owner_builds = true};
    }
    return {.jobs = &*shader_jobs, .cpu_bytes = cpu_bytes, .driver_bytes = DriverCompileBytes};
}

std::shared_ptr<ShaderPools> PipelineCache::TakeSparePools() {
    {
        std::scoped_lock lock{spare_pools_mutex};
        if (!spare_pools.empty()) {
            auto pools = std::move(spare_pools.back());
            spare_pools.pop_back();
            return pools;
        }
    }
    return std::make_shared<ShaderPools>();
}

void PipelineCache::ReturnPools(std::shared_ptr<ShaderPools> pools) {
    ReturnShaderPools(std::move(pools), spare_pools_mutex, spare_pools);
}

void PipelineCache::StopBackgroundJobs() {
    scheduled_prebuild.reset();
}

// Set while this thread translates a cached graphics record: CreateGraphicsPipeline drops one
// that binds a pointer word its capture saw unmapped (Shader::Info::binds_unmapped_pointer_word)
// before it constructs the pipeline, and sets the flag
static thread_local bool* t_dropped_unmapped_pointer_word{};

namespace {
/// EDEN_NX2_PREDICT_SPIRV: set while this thread translates a graphics record for the diagnostic.
/// CreateGraphicsPipeline keeps each stage's SPIR-V here and constructs no pipeline.
struct PredictCapture {
    /// Program index (key.unique_hashes) whose runtime info or bindings are made independent of
    /// the other stages and the pipeline state; ~0 for none
    size_t target{~size_t{}};
    bool canonical_interface{}; ///< Inputs and outputs from the stage's own program alone
    bool canonical_state{};     ///< Default fixed state
    bool fresh_bindings{};      ///< Bindings counted from 0 as if no stage came before
    /// With canonical_state: the PredictStateField bits made canonical (the others keep the
    /// pipeline's values)
    u32 state_fields{~0U};
    /// Keep every stage's fixed state fields as text (before any canonical change), in `fields`
    bool record_fields{};
    /// With canonical attribute types: a generic the program reads only as integer bits
    /// (BitCastU32F32 of every load) is UnsignedInt, the others Float
    bool infer_attributes{};
    std::array<std::vector<u32>, Maxwell::MaxShaderProgram> spirv;
    std::array<std::array<std::string, 11>, Maxwell::MaxShaderProgram> fields;
    bool failed{};
    std::string error;
};
thread_local PredictCapture* t_predict{};

/// Fixed state fields of a stage's runtime info, for the state ablation
enum PredictStateField : u32 {
    StateAttributes,  ///< generic_input_types (of the generics the stage reads)
    StateConvertDepth,
    StateEarlyZ,
    StateD24,
    StateTopology,
    StatePointSize,
    StateAlphaTest,
    StateYNegate,
    StateXfb,
    StateColorTypes,
    StateDualSource,
    NumPredictStateFields,
};
constexpr std::array<const char*, NumPredictStateFields> PredictStateFieldNames{
    "attribute_types", "convert_depth", "early_z",     "d24_quantize",
    "input_topology",  "point_size",    "alpha_test",  "y_negate",
    "xfb",             "color_types",   "dual_source"};

/// Each fixed state field of `info` as text
std::array<std::string, NumPredictStateFields> StateFieldText(const Shader::RuntimeInfo& info,
                                                              const Shader::IR::Program& program) {
    std::array<std::string, NumPredictStateFields> text;
    for (size_t index = 0; index < info.generic_input_types.size(); ++index) {
        text[StateAttributes] += program.info.loads.Generic(index)
                                     ? static_cast<char>('0' + static_cast<int>(
                                                                   info.generic_input_types[index]))
                                     : '-';
    }
    text[StateConvertDepth] = info.convert_depth_mode ? "1" : "0";
    text[StateEarlyZ] = info.force_early_z ? "1" : "0";
    text[StateD24] = info.quantize_frag_depth_d24 ? "1" : "0";
    text[StateTopology] = fmt::format("{}", static_cast<int>(info.input_topology));
    text[StatePointSize] =
        info.fixed_state_point_size ? fmt::format("{}", *info.fixed_state_point_size) : "none";
    text[StateAlphaTest] =
        info.alpha_test_func ? fmt::format("{}/{}", static_cast<int>(*info.alpha_test_func),
                                           info.alpha_test_reference)
                             : fmt::format("none/{}", info.alpha_test_reference);
    text[StateYNegate] = info.y_negate ? "1" : "0";
    text[StateXfb] = fmt::format("{}", info.xfb_count);
    if (info.xfb_count != 0) {
        text[StateXfb] += fmt::format(
            ":{:016x}", Common::CityHash64(reinterpret_cast<const char*>(info.xfb_varyings.data()),
                                           sizeof(info.xfb_varyings)));
    }
    for (const auto type : info.color_output_types) {
        text[StateColorTypes] += static_cast<char>('0' + static_cast<int>(type));
    }
    text[StateDualSource] = info.dual_source_blend ? "1" : "0";
    return text;
}

/// The runtime info of `program` that depends on its own program only, for the parts the capture
/// asks for
void CanonicalRuntimeInfo(Shader::RuntimeInfo& info, const Shader::IR::Program& program,
                          const PredictCapture& capture) {
    const Shader::Stage stage{program.stage};
    if (capture.canonical_interface) {
        // The previous stage writes what this stage reads (the first stage: everything, as
        // without a previous program).
        if (stage == Shader::Stage::VertexB || stage == Shader::Stage::Task) {
            info.previous_stage_stores = {};
            info.previous_stage_stores.mask.set();
        } else {
            info.previous_stage_stores = program.info.loads;
        }
        info.previous_stage_legacy_stores_mapping.clear();
        info.per_primitive_generics.reset();
        info.noperspective_outputs.reset();
        info.scaled_noperspective_inputs =
            stage == Shader::Stage::Fragment && !program.info.loads_indexed_attributes;
    }
    if (capture.canonical_state) {
        const auto canonical = [&capture](PredictStateField field) {
            return (capture.state_fields & (1U << field)) != 0;
        };
        if (canonical(StateAttributes)) {
            info.generic_input_types.fill(Shader::AttributeType::Float);
            if (capture.infer_attributes) {
                std::array<bool, 32> integer_use{};
                std::array<bool, 32> float_use{};
                for (const Shader::IR::Block* const block : program.blocks) {
                    for (const Shader::IR::Inst& inst : block->Instructions()) {
                        for (size_t arg = 0; arg < inst.NumArgs(); ++arg) {
                            const Shader::IR::Value value{inst.Arg(arg)};
                            if (value.IsImmediate()) {
                                continue;
                            }
                            const Shader::IR::Inst* const load{value.InstRecursive()};
                            if (load->GetOpcode() != Shader::IR::Opcode::GetAttribute ||
                                !Shader::IR::IsGeneric(load->Arg(0).Attribute())) {
                                continue;
                            }
                            const u32 generic =
                                Shader::IR::GenericAttributeIndex(load->Arg(0).Attribute());
                            (inst.GetOpcode() == Shader::IR::Opcode::BitCastU32F32
                                 ? integer_use
                                 : float_use)[generic] = true;
                        }
                    }
                }
                for (size_t index = 0; index < 32; ++index) {
                    if (integer_use[index] && !float_use[index]) {
                        info.generic_input_types[index] = Shader::AttributeType::UnsignedInt;
                    }
                }
            }
        }
        if (canonical(StateConvertDepth)) {
            info.convert_depth_mode = false;
        }
        if (canonical(StateEarlyZ)) {
            info.force_early_z = false;
        }
        if (canonical(StateD24)) {
            info.quantize_frag_depth_d24 = false;
        }
        if (canonical(StateTopology)) {
            info.input_topology = Shader::InputTopology::Triangles;
        }
        if (canonical(StatePointSize)) {
            // Points from the program's own output topology keep a size: the default 1.0.
            info.fixed_state_point_size.reset();
            if ((stage == Shader::Stage::Mesh && program.mesh.topology == 0) ||
                (stage == Shader::Stage::Geometry &&
                 program.output_topology == Shader::OutputTopology::PointList)) {
                info.fixed_state_point_size = 1.0f;
            }
        }
        if (canonical(StateAlphaTest)) {
            info.alpha_test_func.reset();
            if (stage == Shader::Stage::Fragment) {
                info.alpha_test_func = Shader::CompareFunction::Always;
            }
            info.alpha_test_reference = 0.0f;
        }
        if (canonical(StateYNegate)) {
            info.y_negate = false;
        }
        if (canonical(StateXfb)) {
            info.xfb_varyings = {};
            info.xfb_count = 0;
        }
        if (canonical(StateColorTypes)) {
            info.color_output_types = {};
        }
        if (canonical(StateDualSource)) {
            info.dual_source_blend = false;
        }
    }
}

/// EDEN_NX2_GRAPHICS_PRECOMPILE: set while this thread translates a precompile unit or a
/// measured record. CreateGraphicsPipeline builds the pipeline object as usual (the caller builds
/// it), keeps each stage's SPIR-V hash and, when asked, makes every stage's runtime info canonical.
struct PrecompileCapture {
    bool canonical{};        ///< Every stage gets the default fixed state (CanonicalRuntimeInfo)
    bool infer_attributes{}; ///< With canonical: attribute types inferred from the program
    bool early_z{};          ///< With canonical: early fragment tests forced
    bool point_size{};       ///< With canonical: vertex programs write point size 1.0
    bool convert_depth{};    ///< With canonical: vertex and mesh programs convert depth to 0..1
    bool record_fields{};    ///< Keep each stage's state fields, as given and made canonical
    std::array<u64, Maxwell::MaxShaderProgram> spirv{};
    std::array<std::array<std::string, NumPredictStateFields>, Maxwell::MaxShaderProgram> fields;
    std::array<std::array<std::string, NumPredictStateFields>, Maxwell::MaxShaderProgram>
        canonical_fields;
    /// EDEN_NX2_PRERASTER_LOG: what the fragment stage's SPIR-V depends on besides its program
    /// (FragmentContextText)
    std::string fragment_context;
};
thread_local PrecompileCapture* t_precompile{};
/// EDEN_NX2_STAGE_STORE: what CreateGraphicsPipeline translated and emitted for a vertex + pixel
/// pipeline (written by the precompile, compared in verify mode). Emission is not deferred then.
thread_local StageStore::Capture* t_stage_capture{};

/// Vertex B and pixel programs alone: the pipelines the stage store keeps
[[nodiscard]] bool IsStorablePair(const GraphicsPipelineCacheKey& key) {
    for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
        if ((key.unique_hashes[index] != 0) != (index == 1 || index == 5)) {
            return false;
        }
    }
    return true;
}

/// Stage store outcomes of this session, logged as they come (the first of each reason with its
/// pipeline, then a summary every 128 lookups)
struct StageStoreCounts {
    enum Outcome : size_t { Hit, NotStored, ReadsDiffer, ReadsFailed, StateDiffers, SetLimit,
                            NotStorable, Same, Differs, Count };
    static constexpr std::array<const char*, Count> Names{
        "hit", "not stored", "reads differ", "reads failed", "state differs",
        "storage buffer set limit", "not storable", "verified same", "verified different"};
    std::array<std::atomic<u32>, Count> count{};
    std::atomic<u32> lookups{};

    void Add(Outcome outcome, u64 pipeline_hash, std::string_view detail = {}) {
        const u32 n = ++count[outcome];
        // Every miss is listed (with its programs and reason) up to 1024: the hitch log names the
        // pipelines that waited, and this tells why the store did not have them
        const bool miss = outcome != Hit && outcome != Same;
        if (n <= (miss ? 1024U : 16U)) {
            LOG_INFO(Render_Vulkan, "STAGE STORE {} pipeline={:016x}{}{}", Names[outcome],
                     pipeline_hash, detail.empty() ? "" : " ", detail);
        }
        if (outcome == Same || outcome == Differs) {
            return;
        }
        if (const u32 total = ++lookups; total % 128 == 0) {
            std::string text;
            for (size_t i = 0; i < Count; ++i) {
                text += fmt::format(" {}={}", Names[i], count[i].load());
            }
            LOG_INFO(Render_Vulkan, "STAGE STORE after {} lookups:{}", total, text);
        }
    }
};
StageStoreCounts stage_store_counts;

/// EDEN_NX2_STAGE_STORE=verify: whether the stages the store would have given are the ones this
/// translation emitted
void VerifyStoredStages(u64 pipeline_hash, const StageStore::Capture& capture,
                        const std::array<std::vector<u32>, 2>& stored_spirv,
                        const std::array<Shader::Info, 2>& stored_infos) {
    if (!capture.emitted[0] || !capture.emitted[1]) {
        return; // Not emitted here (no pipeline, or an exception)
    }
    std::string detail;
    static constexpr std::array<const char*, 2> StageNames{"vertex", "pixel"};
    for (size_t stage = 0; stage < 2; ++stage) {
        if (capture.variant.spirv[stage] != stored_spirv[stage]) {
            detail += fmt::format(" {} spirv {} vs {} words", StageNames[stage],
                                  capture.variant.spirv[stage].size(),
                                  stored_spirv[stage].size());
        }
        if (capture.variant.final_info[stage] != StageStore::EncodeInfo(stored_infos[stage])) {
            detail += fmt::format(" {} info", StageNames[stage]);
        }
    }
    stage_store_counts.Add(detail.empty() ? StageStoreCounts::Same : StageStoreCounts::Differs,
                           pipeline_hash, detail);
}

/// The profile, field by field (its padding is not part of it): emission reads it
[[nodiscard]] u64 ProfileHash(const Shader::Profile& profile) {
    u64 hash = 0xcbf29ce484222325ULL;
    const auto add = [&hash](u64 value) { hash = (hash ^ value) * 0x100000001b3ULL; };
    add(profile.supported_spirv);
    add(profile.unified_descriptor_binding);
    add(profile.separate_texture_arrays);
    add(profile.support_descriptor_aliasing);
    add(profile.support_int8);
    add(profile.support_uniform_and_storage_buffer_8bit);
    add(profile.support_storage_buffer_8bit);
    add(profile.support_int16);
    add(profile.support_uniform_and_storage_buffer_16bit);
    add(profile.support_storage_buffer_16bit);
    add(profile.support_int64);
    add(profile.support_vertex_instance_id);
    add(profile.support_float_controls);
    add(profile.support_separate_denorm_behavior);
    add(profile.support_separate_rounding_mode);
    add(profile.support_fp16_denorm_preserve);
    add(profile.support_fp16_rounding_rte);
    add(profile.fp16_float_controls_shared_with_fp64);
    add(profile.fp16_float_controls_independent_of_fp32);
    add(profile.support_fp64_rounding_rte);
    add(profile.support_fp64_denorm_preserve);
    add(profile.support_fp32_denorm_preserve);
    add(profile.support_fp16_denorm_flush);
    add(profile.support_fp32_denorm_flush);
    add(profile.support_fp16_signed_zero_nan_preserve);
    add(profile.support_fp32_signed_zero_nan_preserve);
    add(profile.support_fp64_signed_zero_nan_preserve);
    add(profile.support_explicit_workgroup_layout);
    add(profile.support_workgroup_layout_8bit_access);
    add(profile.support_workgroup_layout_16bit_access);
    add(profile.support_shader_quad_control);
    add(profile.support_maximal_reconvergence);
    add(profile.support_quad_shuffles);
    add(profile.support_vote);
    add(profile.support_shuffle_relative);
    add(profile.supported_subgroup_stages);
    add(profile.support_viewport_index_layer_non_geometry);
    add(profile.support_viewport_mask);
    add(profile.support_typeless_image_loads);
    add(profile.support_demote_to_helper_invocation);
    add(profile.support_int64_atomics);
    add(profile.support_shared_int64_atomics);
    add(profile.support_derivative_control);
    add(profile.support_geometry_shader_passthrough);
    add(profile.support_native_ndc);
    add(profile.support_gl_nv_gpu_shader_5);
    add(profile.support_gl_amd_gpu_shader_half_float);
    add(profile.support_gl_texture_shadow_lod);
    add(profile.support_gl_warp_intrinsics);
    add(profile.support_gl_variable_aoffi);
    add(profile.support_gl_sparse_textures);
    add(profile.support_gl_derivative_control);
    add(profile.support_scaled_attributes);
    add(profile.support_multi_viewport);
    add(profile.support_geometry_streams);
    add(profile.support_sampled_image_array_nonuniform_indexing);
    add(profile.support_storage_image_array_nonuniform_indexing);
    add(profile.support_uniform_texel_buffer_array_nonuniform_indexing);
    add(profile.support_storage_texel_buffer_array_nonuniform_indexing);
    add(profile.select_global_memory_buffer);
    add(profile.route_single_candidates);
    add(profile.warp_size_potentially_larger_than_guest);
    add(profile.lower_left_origin_mode);
    add(profile.need_declared_frag_colors);
    add(profile.need_fastmath_off);
    add(profile.need_gather_subpixel_offset);
    add(profile.has_broken_spirv_clamp);
    add(profile.has_broken_spirv_position_input);
    add(profile.has_broken_unsigned_image_offsets);
    add(profile.has_broken_signed_operations);
    add(profile.has_broken_fp16_float_controls);
    add(profile.max_compute_shared_memory_size);
    add(profile.has_broken_fp32_denorm_flush);
    add(profile.has_broken_demote_in_pipeline_libraries);
    add(profile.has_gl_component_indexing_bug);
    add(profile.has_gl_precise_bug);
    add(profile.has_gl_cbuf_ftou_bug);
    add(profile.has_gl_bool_ref_bug);
    add(profile.ignore_nan_fp_comparisons);
    add(profile.has_broken_spirv_subgroup_mask_vector_extract_dynamic);
    add(profile.has_broken_spirv_subgroup_shuffle);
    add(profile.has_broken_spirv_fragment_shuffle);
    add(profile.support_cooperative_hmma);
    add(profile.support_cooperative_hmma_16x16x16);
    add(profile.support_cooperative_hmma_8x8x8);
    add(profile.software_hmma_through_shared_memory);
    add(profile.max_subgroup_size);
    add(profile.gl_max_compute_smem_size);
    add(profile.has_broken_robust);
    add(profile.has_broken_global_memory_search_call);
    add(profile.has_broken_mesh_user_sgprs);
    add(profile.min_ssbo_alignment);
    add(profile.max_user_clip_distances);
    return hash;
}

/// What a stage store must have been made with to serve this process: this build's emission
/// (sources of the recompiler), the driver and device the profile came from. The game's code
/// needs no stamp: entries are found by the programs' unique hashes.
std::string StageStoreStamp(u32 driver_version, u32 device_id, u64 profile_hash) {
    return fmt::format("stage-store v1\nemission={:016x}\ndriver={:08x}\ndevice={:08x}\ncache={}\nprofile={:016x}\n",
                       VideoCommon::ShaderWarm::EmissionStamp(), driver_version, device_id,
                       CACHE_VERSION, profile_hash);
}

/// The fragment stage's inputs from outside its own program, as emitted: the binding numbers
/// the earlier stages used up, the generic input components the previous stage writes and this
/// one reads, the input types, per-primitive and noperspective inputs, the legacy mapping.
std::string FragmentContextText(const Shader::RuntimeInfo& info, const Shader::IR::Program& program,
                                const Shader::Backend::Bindings& binding) {
    u64 inputs_low = 0;
    u64 inputs_high = 0;
    u32 loads = 0;
    std::string types;
    for (size_t g = 0; g < 32; ++g) {
        loads |= program.info.loads.Generic(g) ? (1U << g) : 0U;
        for (size_t c = 0; c < 4; ++c) {
            if (info.previous_stage_stores.Generic(g, c) && program.info.loads.Generic(g, c)) {
                const size_t bit = g * 4 + c;
                (bit < 64 ? inputs_low : inputs_high) |= 1ULL << (bit & 63);
            }
        }
        if (program.info.loads.Generic(g)) {
            types += static_cast<char>('0' + static_cast<int>(info.generic_input_types[g]));
        }
    }
    return fmt::format("b={},{},{},{},{},{},{},{}|in={:016x}{:016x}|loads={:08x}|ty={}|pp={:08x}"
                       "|snp={}|lm={}",
                       binding.unified, binding.uniform_buffer, binding.storage_buffer,
                       binding.texture, binding.image, binding.texture_scaling_index,
                       binding.image_scaling_index, binding.separate_texture, inputs_high,
                       inputs_low, loads, types.empty() ? "-" : types,
                       info.per_primitive_generics.to_ulong(), info.scaled_noperspective_inputs,
                       info.previous_stage_legacy_stores_mapping.size());
}

u64 SpirvHash(const std::vector<u32>& code) {
    return code.empty() ? 0
                        : (std::max)(Common::CityHash64(reinterpret_cast<const char*>(code.data()),
                                                        code.size() * sizeof(u32)),
                                     u64{2});
}
} // Anonymous namespace

std::unique_ptr<GraphicsPipeline> PipelineCache::TranslateCachedGraphics(
    std::span<const u8> payload, const GraphicsPipelineCacheKey& key,
    PipelineStatistics* statistics, bool& incomplete) {
    std::vector<FileEnvironment> envs;
    Common::UniqueFunction<void, std::istream&, FileEnvironment> read_compute{
        [](std::istream&, FileEnvironment) {
            throw std::ios_base::failure("Compute pipeline in another kind of record");
        }};
    Common::UniqueFunction<void, std::istream&, std::vector<FileEnvironment>> read_graphics{
        [&](std::istream& file, std::vector<FileEnvironment> read) {
            GraphicsPipelineCacheKey read_key;
            file.read(reinterpret_cast<char*>(&read_key), sizeof(read_key));
            VideoCommon::CheckGraphicsRecord(read_key.unique_hashes, read.size());
            envs = std::move(read);
        }};
    VideoCommon::ReadPipelinePayload(payload, read_compute, read_graphics);
    ShaderPools pools;
    boost::container::static_vector<Shader::Environment*, Maxwell::MaxShaderProgram> env_ptrs;
    for (auto& env : envs) {
        env_ptrs.push_back(&env);
    }
    bool dropped{};
    t_dropped_unmapped_pointer_word = &dropped;
    SCOPE_EXIT {
        t_dropped_unmapped_pointer_word = nullptr;
    };
    auto pipeline{CreateGraphicsPipeline(pools, key, MakeSpan(env_ptrs), statistics, false)};
    if (dropped) {
        // The record froze a storage pointer the capture saw null (graphics translations aren't
        // rebuilt when it fills, compute ones are): captured again when the game draws it.
        LOG_INFO(Render_Vulkan,
                 "Pipeline record {:016x} binds a pointer as a texture handle; capturing it again",
                 key.Hash());
        incomplete = true;
        return nullptr;
    }
    const u32 read_properties = host_info.EnvironmentReadProperties();
    incomplete = std::ranges::any_of(envs, [read_properties](const FileEnvironment& env) {
        return env.LacksRecordedValue(read_properties);
    });
    if (incomplete) {
        return nullptr;
    }
    return pipeline;
}

namespace {
/// EDEN_NX2_PREDICT_SPIRV: one stage of one graphics record
struct PredictStage {
    u64 pipeline{};
    u64 program{};
    size_t index{}; ///< Program index in the key
    u8 type{};      ///< PredictTypeNames
    /// Hashes of the truth and of the variants (PredictVariantNames); 0: no SPIR-V (translation
    /// skipped the pipeline), 1: the translation threw
    std::array<u64, 6> hashes{};
    VideoCommon::PredictReads reads; ///< Of the P1 translation
    std::string error;               ///< First translation error
    /// Truth fixed state fields (PredictStateField) of the stage
    std::array<std::string, NumPredictStateFields> state;
    /// ShaderCache::MeshStateHash from the recorded environment: with its pass-through header,
    /// and without
    std::array<u64, 2> mesh_state{};
    u32 ablation_tried{}; ///< P1 mismatch: PredictAblation bits whose reads differ
    u32 ablation_fixed{}; ///< Of them: restoring that kind alone gives the truth
    bool state_ablated{}; ///< P1 matches and P2s doesn't: the state fields were ablated
    u64 p2s_inferred{};   ///< Vertex: P2s with attribute types inferred from the program
    u32 state_breaks{};   ///< Canonical value of this field alone breaks the match
    u32 state_restores{}; ///< Every field canonical but this one matches
};

/// Kinds of reads the P1 ablation restores from the record, one at a time
enum PredictAblation : u32 {
    // 0..NumCbufConsumers-1: constant buffer reads of that Shader::CbufConsumer
    AblateAllCbuf = Shader::NumCbufConsumers,
    AblateStoragePointer,
    AblateTextureType,
    AblatePixelFormat,
    AblateReplacement,
    AblateViewport,
    AblateEverything,
    NumAblations,
};
constexpr std::array<const char*, NumAblations> PredictAblationNames{
    "cbuf_other",     "cbuf_driver_fold", "cbuf_branch_table", "cbuf_texture_handle",
    "cbuf_texture_mask", "cbuf_all",      "storage_pointer",   "texture_type",
    "pixel_format",   "hle_replacement",  "viewport_transform", "everything"};
constexpr std::array<const char*, Shader::NumCbufConsumers> CbufConsumerNames{
    "other", "driver_fold", "branch_table", "texture_handle", "texture_mask"};

u32 AblationMask(size_t ablation) {
    using Reads = VideoCommon::PredictReads;
    constexpr u32 all_cbuf = (1U << Shader::NumCbufConsumers) - 1;
    switch (ablation) {
    case AblateAllCbuf:
        return all_cbuf;
    case AblateStoragePointer:
        return Reads::RestoreStoragePointer;
    case AblateTextureType:
        return Reads::RestoreTextureType;
    case AblatePixelFormat:
        return Reads::RestorePixelFormat;
    case AblateReplacement:
        return Reads::RestoreReplacement;
    case AblateViewport:
        return Reads::RestoreViewport;
    case AblateEverything:
        return all_cbuf | Reads::RestoreStoragePointer | Reads::RestoreTextureType |
               Reads::RestorePixelFormat | Reads::RestoreReplacement | Reads::RestoreViewport;
    default:
        return 1U << ablation;
    }
}

constexpr std::array PredictTypeNames{"vertex", "fragment", "mesh", "task", "other"};
constexpr std::array PredictVariantNames{"T", "P1", "P2", "P2i", "P2s", "P3"};
constexpr u64 PredictSkipped = 0;
constexpr u64 PredictFailed = 1;

u8 PredictType(Shader::Stage stage) {
    switch (stage) {
    case Shader::Stage::VertexA:
    case Shader::Stage::VertexB:
        return 0;
    case Shader::Stage::Fragment:
        return 1;
    case Shader::Stage::Mesh:
        return 2;
    case Shader::Stage::Task:
        return 3;
    default:
        return 4;
    }
}

std::string PredictCauses(const VideoCommon::PredictReads& reads) {
    std::string causes;
    const auto add = [&causes](u32 count, const char* name) {
        if (count != 0) {
            causes += causes.empty() ? "" : ",";
            causes += fmt::format("{}:{}", name, count);
        }
    };
    add(reads.texture_type, "texture_type");
    add(reads.pixel_format_class, "pixel_format_int_float");
    add(reads.pixel_format, "pixel_format_same_class");
    add(reads.cbuf_value, "cbuf_value");
    add(reads.storage_pointer, "storage_pointer");
    add(reads.cbuf_replacement, "cbuf_replacement");
    add(reads.viewport_transform, "viewport_transform");
    add(reads.unrecorded, "unrecorded");
    return causes.empty() ? "none" : causes;
}
} // Anonymous namespace

void PipelineCache::PredictGraphicsSpirv(
    std::span<const VideoCommon::ShaderCacheV2::LogRecord* const> plan,
    const VideoCommon::ShaderCacheV2::LogFile& log) {
    namespace CacheV2 = VideoCommon::ShaderCacheV2;
    const auto begin = std::chrono::steady_clock::now();
    std::vector<std::pair<const CacheV2::LogRecord*, GraphicsPipelineCacheKey>> work;
    std::unordered_set<u64> seen;
    for (const CacheV2::LogRecord* const record : plan) {
        if (record->kind != CacheV2::RecordKind::Graphics) {
            continue;
        }
        const auto key = PipelineRecordKey<GraphicsPipelineCacheKey>(record->payload);
        if (!key || !KeyFitsDevice(*key) || !seen.insert(key->Hash()).second) {
            continue;
        }
        work.emplace_back(record, *key);
    }
    static const VideoCommon::GuessMissing guess{};
    // Reads the record's environments, with the one at `predicted` (if any) answering guesses.
    const auto read_envs = [](std::span<const u8> payload, std::vector<FileEnvironment>& envs) {
        Common::UniqueFunction<void, std::istream&, FileEnvironment> read_compute{
            [](std::istream&, FileEnvironment) {
                throw std::ios_base::failure("Compute pipeline in another kind of record");
            }};
        Common::UniqueFunction<void, std::istream&, std::vector<FileEnvironment>> read_graphics{
            [&](std::istream& file, std::vector<FileEnvironment> read) {
                GraphicsPipelineCacheKey read_key;
                file.read(reinterpret_cast<char*>(&read_key), sizeof(read_key));
                VideoCommon::CheckGraphicsRecord(read_key.unique_hashes, read.size());
                envs = std::move(read);
            }};
        VideoCommon::ReadPipelinePayload(payload, read_compute, read_graphics);
    };
    struct Variant {
        bool predict;
        bool interface_;
        bool state;
        bool fresh;
    };
    static constexpr std::array<Variant, 6> variants{{
        {false, false, false, false}, // T
        {true, false, false, false},  // P1
        {true, true, true, false},    // P2
        {true, true, false, false},   // P2i
        {true, false, true, false},   // P2s
        {true, true, true, true},     // P3
    }};
    using StageFields =
        std::array<std::array<std::string, NumPredictStateFields>, Maxwell::MaxShaderProgram>;
    struct Extra {
        bool infer_attributes{};  ///< PredictCapture::infer_attributes
        u32 restore{};            ///< PredictReads::restore of the predicted environment
        u32 state_fields{~0U};    ///< PredictCapture::state_fields
        StageFields* fields{};    ///< Receives every stage's state fields
        u64 program{};            ///< Key hash of the predicted stage's program
    };
    // EDEN_NX2_PREDICTABLE_SPIRV: the predicted stage reads constant buffer 1 from its program's
    // game-file code (the last 0x100 bytes), not the guess.
    const bool game_constants = std::getenv("EDEN_NX2_PREDICTABLE_SPIRV") != nullptr;
    std::unordered_map<u64, std::span<const u8>> program_constants;
    if (const auto* const inventory = VideoCommon::ShaderWarm::PredictInventory();
        game_constants && inventory) {
        for (const auto& program : *inventory) {
            if (program.hashed && program.code.size() >= 0x100 + 128) {
                program_constants.emplace(
                    program.unique_hash,
                    std::span<const u8>{program.code}.subspan(program.code.size() - 0x100));
            }
        }
    }
    std::atomic<size_t> constants_found{};
    std::atomic<size_t> constants_missing{};
    // Translates the record with variant `v` for the stage at environment `env_index`, and
    // returns that stage's SPIR-V hash (or of every stage for the truth into `all`).
    const auto run = [&](const CacheV2::LogRecord& record, const GraphicsPipelineCacheKey& key,
                         const Variant& v, size_t env_index, size_t target,
                         VideoCommon::PredictReads* reads, std::string& error,
                         std::array<u64, Maxwell::MaxShaderProgram>* all,
                         const Extra& extra = {}) -> u64 {
        std::vector<FileEnvironment> envs;
        PredictCapture capture;
        capture.state_fields = extra.state_fields;
        capture.record_fields = extra.fields != nullptr;
        capture.infer_attributes = extra.infer_attributes;
        try {
            read_envs(record.payload, envs);
            if (v.predict) {
                reads->restore = extra.restore;
                envs.at(env_index).SetPredict(&guess, reads);
                if (game_constants) {
                    if (const auto it = program_constants.find(extra.program);
                        it != program_constants.end()) {
                        envs.at(env_index).SetPredictProgramConstants(it->second);
                        ++constants_found;
                    } else {
                        ++constants_missing;
                    }
                }
                capture.target = target;
                capture.canonical_interface = v.interface_;
                capture.canonical_state = v.state;
                capture.fresh_bindings = v.fresh;
            }
            boost::container::static_vector<Shader::Environment*, Maxwell::MaxShaderProgram>
                env_ptrs;
            for (auto& env : envs) {
                env_ptrs.push_back(&env);
            }
            ShaderPools pools;
            t_predict = &capture;
            SCOPE_EXIT {
                t_predict = nullptr;
            };
            CreateGraphicsPipeline(pools, key, MakeSpan(env_ptrs), nullptr, false);
        } catch (const std::exception& e) {
            capture.failed = true;
            capture.error = e.what();
        }
        if (extra.fields) {
            *extra.fields = capture.fields;
        }
        if (capture.failed) {
            if (error.empty()) {
                error = capture.error;
            }
            if (all) {
                all->fill(PredictFailed);
            }
            return PredictFailed;
        }
        const auto hash = [](const std::vector<u32>& code) {
            return code.empty() ? PredictSkipped
                                : (std::max)(Common::CityHash64(
                                                 reinterpret_cast<const char*>(code.data()),
                                                 code.size() * sizeof(u32)),
                                             u64{2});
        };
        if (all) {
            for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
                (*all)[index] = hash(capture.spirv[index]);
            }
        }
        return hash(capture.spirv[target]);
    };

    std::atomic<size_t> next{};
    std::mutex results_mutex;
    std::vector<PredictStage> results;
    const size_t thread_count =
        std::clamp<size_t>(std::thread::hardware_concurrency(), 3, 64) - 2;
    {
        std::vector<std::jthread> threads;
        for (size_t t = 0; t < thread_count; ++t) {
            threads.emplace_back([&] {
                std::vector<PredictStage> local;
                for (size_t item = next++; item < work.size(); item = next++) {
                    const auto& [record, key] = work[item];
                    std::string truth_error;
                    std::array<u64, Maxwell::MaxShaderProgram> truth{};
                    StageFields truth_fields;
                    run(*record, key, variants[0], 0, 0, nullptr, truth_error, &truth,
                        Extra{.fields = &truth_fields});
                    std::vector<std::pair<size_t, Shader::Stage>> stages;
                    std::vector<std::array<u64, 2>> mesh_states;
                    try {
                        std::vector<FileEnvironment> envs;
                        read_envs(record->payload, envs);
                        for (size_t index = 0, env = 0; index < Maxwell::MaxShaderProgram;
                             ++index) {
                            if (key.unique_hashes[index] != 0 && env < envs.size()) {
                                const FileEnvironment& stage_env = envs[env++];
                                stages.emplace_back(index, stage_env.ShaderStage());
                                // ShaderCache::MeshStateHash from the recorded registers, with
                                // the recorded pass-through header and with none
                                std::array<u32, 3 + 20> state{};
                                std::ranges::copy(stage_env.MeshRegisters(), state.begin());
                                const u64 without = Common::CityHash64(
                                    reinterpret_cast<const char*>(state.data()), sizeof(state)) | 1;
                                std::memcpy(state.data() + 3, &stage_env.MeshPrimitiveHeader(),
                                            (std::min)(sizeof(Shader::ProgramHeader),
                                                       size_t{20 * sizeof(u32)}));
                                const u64 with = Common::CityHash64(
                                    reinterpret_cast<const char*>(state.data()), sizeof(state)) | 1;
                                mesh_states.push_back({with, without});
                            }
                        }
                    } catch (const std::exception&) {
                    }
                    for (size_t env_index = 0; env_index < stages.size(); ++env_index) {
                        const auto [index, stage] = stages[env_index];
                        // VertexA is merged into VertexB's SPIR-V.
                        const size_t target = index == 0 ? 1 : index;
                        PredictStage result;
                        result.pipeline = key.Hash();
                        result.program = key.unique_hashes[index];
                        result.index = index;
                        result.type = PredictType(stage);
                        result.hashes[0] = truth[target];
                        result.error = truth_error;
                        result.state = truth_fields[target];
                        result.mesh_state = mesh_states[env_index];
                        for (size_t v = 1; v < variants.size(); ++v) {
                            VideoCommon::PredictReads reads;
                            result.hashes[v] = run(*record, key, variants[v], env_index, target,
                                                   &reads, result.error, nullptr,
                                                   Extra{.program = result.program});
                            if (v == 1) {
                                result.reads = reads;
                            }
                        }
                        const bool truth_ok = result.hashes[0] > PredictFailed;
                        // Vertex: default state with attribute types inferred from the program
                        if (truth_ok && result.type == 0) {
                            VideoCommon::PredictReads reads;
                            std::string ignored;
                            result.p2s_inferred =
                                run(*record, key, variants[4], env_index, target, &reads, ignored,
                                    nullptr,
                                    Extra{.infer_attributes = true, .program = result.program});
                        }
                        // P1 ablation: the record's answers for one kind of read at a time
                        if (truth_ok && result.hashes[1] > PredictFailed &&
                            result.hashes[1] != result.hashes[0]) {
                            const auto& r = result.reads;
                            for (size_t c = 0; c < NumAblations; ++c) {
                                bool differs = false;
                                if (c < Shader::NumCbufConsumers) {
                                    differs = std::ranges::any_of(
                                        r.cbuf_reads, [c](const auto& read) {
                                            return read.differs &&
                                                   static_cast<size_t>(read.consumer) == c;
                                        });
                                } else if (c == AblateAllCbuf) {
                                    differs = std::ranges::any_of(
                                        r.cbuf_reads, [](const auto& read) { return read.differs; });
                                } else if (c == AblateStoragePointer) {
                                    differs = r.storage_pointer != 0;
                                } else if (c == AblateTextureType) {
                                    differs = r.texture_type != 0;
                                } else if (c == AblatePixelFormat) {
                                    differs = r.pixel_format != 0 || r.pixel_format_class != 0;
                                } else if (c == AblateReplacement) {
                                    differs = r.cbuf_replacement != 0;
                                } else if (c == AblateViewport) {
                                    differs = r.viewport_transform != 0;
                                } else {
                                    differs = true;
                                }
                                if (!differs) {
                                    continue;
                                }
                                result.ablation_tried |= 1U << c;
                                VideoCommon::PredictReads reads;
                                std::string ignored;
                                const u64 hash =
                                    run(*record, key, variants[1], env_index, target, &reads,
                                        ignored, nullptr,
                                        Extra{.restore = AblationMask(c), .program = result.program});
                                if (hash == result.hashes[0]) {
                                    result.ablation_fixed |= 1U << c;
                                }
                            }
                        }
                        // State ablation: P1 matches, P2s doesn't
                        if (truth_ok && result.hashes[1] == result.hashes[0] &&
                            result.hashes[4] > PredictFailed &&
                            result.hashes[4] != result.hashes[0]) {
                            result.state_ablated = true;
                            for (u32 f = 0; f < NumPredictStateFields; ++f) {
                                std::string ignored;
                                VideoCommon::PredictReads reads;
                                const u64 alone =
                                    run(*record, key, variants[4], env_index, target, &reads,
                                        ignored, nullptr,
                                        Extra{.state_fields = 1U << f, .program = result.program});
                                result.state_breaks |= alone != result.hashes[0] ? 1U << f : 0;
                                VideoCommon::PredictReads reads2;
                                const u64 except =
                                    run(*record, key, variants[4], env_index, target, &reads2,
                                        ignored, nullptr,
                                        Extra{.state_fields = ~(1U << f), .program = result.program});
                                result.state_restores |= except == result.hashes[0] ? 1U << f : 0;
                            }
                        }
                        local.push_back(std::move(result));
                    }
                }
                std::scoped_lock lock{results_mutex};
                results.insert(results.end(), std::make_move_iterator(local.begin()),
                               std::make_move_iterator(local.end()));
            });
        }
    }
    std::ranges::sort(results, [](const PredictStage& a, const PredictStage& b) {
        return std::tie(a.pipeline, a.index) < std::tie(b.pipeline, b.index);
    });
    const auto show = [](u64 hash) {
        return hash == PredictSkipped  ? std::string{"skipped"}
               : hash == PredictFailed ? std::string{"failed"}
                                       : fmt::format("{:016x}", hash);
    };
    constexpr size_t Types = PredictTypeNames.size();
    struct Totals {
        size_t stages{};
        std::array<size_t, 6> match{};   ///< Variant hash equals T (T valid)
        std::array<size_t, 6> failed{};
        std::array<size_t, 6> skipped{};
        std::array<size_t, 8> causes{};  ///< Stages whose P1 differs, by cause
        size_t p1_mismatch{};
        size_t p1_mismatch_no_cause{};
    };
    std::array<Totals, Types + 1> totals{};
    std::map<std::string, size_t> errors;
    for (const PredictStage& r : results) {
        LOG_INFO(Render_Vulkan,
                 "PREDICT stage={} type={} prog={:016x} pipe={:016x} T={} P1={} P2={} P2i={} "
                 "P2s={} P3={} causes={}{}",
                 r.index, PredictTypeNames[r.type], r.program, r.pipeline, show(r.hashes[0]),
                 show(r.hashes[1]), show(r.hashes[2]), show(r.hashes[3]), show(r.hashes[4]),
                 show(r.hashes[5]), PredictCauses(r.reads),
                 r.error.empty() ? std::string{} : fmt::format(" error=\"{}\"", r.error));
        if (!r.error.empty()) {
            ++errors[r.error.substr(0, 120)];
        }
        for (Totals* t : {&totals[r.type], &totals[Types]}) {
            ++t->stages;
            for (size_t v = 0; v < variants.size(); ++v) {
                t->failed[v] += r.hashes[v] == PredictFailed;
                t->skipped[v] += r.hashes[v] == PredictSkipped;
                t->match[v] += r.hashes[0] > PredictFailed && r.hashes[v] == r.hashes[0];
            }
            if (r.hashes[0] > PredictFailed && r.hashes[1] > PredictFailed &&
                r.hashes[1] != r.hashes[0]) {
                ++t->p1_mismatch;
                const std::array<u32, 8> counts{r.reads.texture_type,     r.reads.pixel_format_class,
                                                r.reads.pixel_format,     r.reads.cbuf_value,
                                                r.reads.storage_pointer,  r.reads.cbuf_replacement,
                                                r.reads.viewport_transform, r.reads.unrecorded};
                bool any{};
                for (size_t c = 0; c < counts.size(); ++c) {
                    t->causes[c] += counts[c] != 0;
                    any |= counts[c] != 0;
                }
                t->p1_mismatch_no_cause += !any;
            }
        }
    }
    // Per program: how many distinct SPIR-V each variant gives across the program's pipelines
    struct ProgramVariants {
        u8 type{};
        std::array<std::unordered_set<u64>, 6> hashes;
        size_t pipelines{};
        bool all_p1{true};
        bool all_p3{true};
    };
    std::unordered_map<u64, ProgramVariants> programs;
    for (const PredictStage& r : results) {
        ProgramVariants& p = programs[r.program];
        p.type = r.type;
        ++p.pipelines;
        for (size_t v = 0; v < variants.size(); ++v) {
            p.hashes[v].insert(r.hashes[v]);
        }
        p.all_p1 &= r.hashes[0] > PredictFailed && r.hashes[1] == r.hashes[0];
        p.all_p3 &= r.hashes[0] > PredictFailed && r.hashes[5] == r.hashes[0];
    }
    struct ProgramTotals {
        size_t programs{};
        size_t single_t{};
        size_t single_p2{};
        size_t single_p3{};
        size_t all_p1{};
        size_t all_p3{};
        size_t sum_t{};
    };
    std::array<ProgramTotals, Types + 1> program_totals{};
    for (const auto& [hash, p] : programs) {
        for (ProgramTotals* t : {&program_totals[p.type], &program_totals[Types]}) {
            ++t->programs;
            t->single_t += p.hashes[0].size() == 1;
            t->single_p2 += p.hashes[2].size() == 1;
            t->single_p3 += p.hashes[5].size() == 1;
            t->all_p1 += p.all_p1;
            t->all_p3 += p.all_p3;
            t->sum_t += p.hashes[0].size();
        }
    }
    const auto pct = [](size_t part, size_t whole) {
        return whole == 0 ? 0.0 : 100.0 * static_cast<double>(part) / static_cast<double>(whole);
    };
    for (size_t type = 0; type <= Types; ++type) {
        const Totals& t = totals[type];
        const ProgramTotals& p = program_totals[type];
        const size_t valid = t.stages - t.failed[0] - t.skipped[0];
        std::string line = fmt::format(
            "PREDICT SUMMARY type={} stages={} truth_ok={} truth_failed={} truth_skipped={}",
            type == Types ? "all" : PredictTypeNames[type], t.stages, valid, t.failed[0],
            t.skipped[0]);
        for (size_t v = 1; v < variants.size(); ++v) {
            line += fmt::format(" {}_match={} ({:.1f}%) {}_failed={} {}_skipped={}",
                                PredictVariantNames[v], t.match[v], pct(t.match[v], valid),
                                PredictVariantNames[v], t.failed[v], PredictVariantNames[v],
                                t.skipped[v]);
        }
        line += fmt::format(
            " P1_mismatch={} causes: texture_type={} pixel_format_int_float={} "
            "pixel_format_same_class={} cbuf_value={} storage_pointer={} cbuf_replacement={} "
            "viewport_transform={} unrecorded={} no_read_differs={}",
            t.p1_mismatch, t.causes[0], t.causes[1], t.causes[2], t.causes[3], t.causes[4],
            t.causes[5], t.causes[6], t.causes[7], t.p1_mismatch_no_cause);
        line += fmt::format(
            " | programs={} with_one_T={} with_one_P2={} with_one_P3={} all_pipelines_P1==T={} "
            "all_pipelines_P3==T={} distinct_T_total={}",
            p.programs, p.single_t, p.single_p2, p.single_p3, p.all_p1, p.all_p3, p.sum_t);
        LOG_INFO(Render_Vulkan, "{}", line);
    }
    for (const auto& [error, count] : errors) {
        LOG_INFO(Render_Vulkan, "PREDICT ERROR count={} {}", count, error);
    }

    // P1 ablation: which kind of read, restored alone, gives the truth
    {
        struct AblationTotals {
            size_t mismatches{};
            std::array<size_t, NumAblations> tried{};
            std::array<size_t, NumAblations> fixed{};
            std::array<size_t, NumAblations> only_kind{}; ///< The only kind (cbuf_all excepted)
            size_t fixed_by_none{};
        };
        std::array<AblationTotals, Types + 1> at{};
        // Over every stage with a valid truth and P1: stages with a differing read per consumer,
        // and how many of them still matched
        std::array<std::array<size_t, Shader::NumCbufConsumers>, Types + 1> differing{};
        std::array<std::array<size_t, Shader::NumCbufConsumers>, Types + 1> differing_matched{};
        struct Slot {
            size_t stages{};
            size_t fixed_stages{}; ///< Stages this consumer's restore alone fixes
            std::unordered_set<u32> values;
        };
        // Mismatching stages of a type: per consumer, (bank, offset) -> slot
        std::array<std::array<std::map<std::pair<u32, u32>, Slot>, Shader::NumCbufConsumers>,
                   Types + 1>
            slots{};
        for (const PredictStage& r : results) {
            if (r.hashes[0] <= PredictFailed || r.hashes[1] <= PredictFailed) {
                continue;
            }
            const bool mismatch = r.hashes[1] != r.hashes[0];
            std::array<bool, Shader::NumCbufConsumers> consumer_differs{};
            for (const auto& read : r.reads.cbuf_reads) {
                consumer_differs[static_cast<size_t>(read.consumer)] |= read.differs;
            }
            for (const size_t type : {static_cast<size_t>(r.type), Types}) {
                for (size_t c = 0; c < Shader::NumCbufConsumers; ++c) {
                    differing[type][c] += consumer_differs[c];
                    differing_matched[type][c] += consumer_differs[c] && !mismatch;
                }
            }
            if (!mismatch) {
                continue;
            }
            std::string reads_text;
            std::set<std::tuple<size_t, u32, u32>> stage_slots;
            for (const auto& read : r.reads.cbuf_reads) {
                const size_t c = static_cast<size_t>(read.consumer);
                if (!read.differs) {
                    continue;
                }
                if (stage_slots.size() < 4096 && reads_text.size() < 600) {
                    reads_text += fmt::format(" {}:c{}[{:#x}]={:#x}/{:#x}", CbufConsumerNames[c],
                                              read.bank, read.offset, read.recorded, read.guessed);
                }
                if (!stage_slots.emplace(c, read.bank, read.offset).second) {
                    continue;
                }
                for (const size_t type : {static_cast<size_t>(r.type), Types}) {
                    Slot& slot = slots[type][c][{read.bank, read.offset}];
                    ++slot.stages;
                    slot.fixed_stages += (r.ablation_fixed >> c) & 1;
                    if (slot.values.size() < 4096) {
                        slot.values.insert(read.recorded);
                    }
                }
            }
            std::string fixed_text;
            u32 kinds = 0;
            for (size_t c = 0; c < NumAblations; ++c) {
                if ((r.ablation_fixed >> c) & 1) {
                    fixed_text += fmt::format("{}{}", fixed_text.empty() ? "" : ",",
                                              PredictAblationNames[c]);
                }
                if (c != AblateAllCbuf && c != AblateEverything && ((r.ablation_tried >> c) & 1)) {
                    ++kinds;
                }
            }
            LOG_INFO(Render_Vulkan,
                     "PREDICT ABLATE type={} prog={:016x} pipe={:016x} fixed_by={} reads:{}",
                     PredictTypeNames[r.type], r.program, r.pipeline,
                     fixed_text.empty() ? "none" : fixed_text, reads_text);
            for (const size_t type : {static_cast<size_t>(r.type), Types}) {
                AblationTotals& t = at[type];
                ++t.mismatches;
                for (size_t c = 0; c < NumAblations; ++c) {
                    t.tried[c] += (r.ablation_tried >> c) & 1;
                    t.fixed[c] += (r.ablation_fixed >> c) & 1;
                    t.only_kind[c] += kinds == 1 && ((r.ablation_tried >> c) & 1) &&
                                      c != AblateAllCbuf && c != AblateEverything;
                }
                t.fixed_by_none += r.ablation_fixed == 0;
            }
        }
        for (size_t type = 0; type <= Types; ++type) {
            const AblationTotals& t = at[type];
            if (t.mismatches == 0) {
                continue;
            }
            const char* const type_name = type == Types ? "all" : PredictTypeNames[type];
            LOG_INFO(Render_Vulkan,
                     "PREDICT ABLATION SUMMARY type={} P1_mismatches={} fixed_by_no_single_kind={}",
                     type_name, t.mismatches, t.fixed_by_none);
            for (size_t c = 0; c < NumAblations; ++c) {
                LOG_INFO(Render_Vulkan,
                         "PREDICT ABLATION type={} kind={} stages_with_differing_read={} "
                         "fixed_by_restoring_it_alone={} only_differing_kind={}",
                         type_name, PredictAblationNames[c], t.tried[c], t.fixed[c],
                         t.only_kind[c]);
            }
            for (size_t c = 0; c < Shader::NumCbufConsumers; ++c) {
                LOG_INFO(Render_Vulkan,
                         "PREDICT CBUF CONSUMER type={} consumer={} stages_with_differing_read={} "
                         "of_them_P1_still_matched={}",
                         type_name, CbufConsumerNames[c], differing[type][c],
                         differing_matched[type][c]);
                std::vector<std::pair<std::pair<u32, u32>, const Slot*>> top;
                for (const auto& [where, slot] : slots[type][c]) {
                    top.emplace_back(where, &slot);
                }
                std::ranges::sort(top, [](const auto& a, const auto& b) {
                    return a.second->stages > b.second->stages;
                });
                for (size_t i = 0; i < (std::min<size_t>)(top.size(), 20); ++i) {
                    LOG_INFO(Render_Vulkan,
                             "PREDICT CBUF TOP type={} consumer={} rank={} c{}[{:#x}] "
                             "mismatching_stages={} fixed_by_consumer={} distinct_values={}",
                             type_name, CbufConsumerNames[c], i + 1, top[i].first.first,
                             top[i].first.second, top[i].second->stages,
                             top[i].second->fixed_stages, top[i].second->values.size());
                }
                if (!top.empty()) {
                    LOG_INFO(Render_Vulkan, "PREDICT CBUF SLOTS type={} consumer={} slots={}",
                             type_name, CbufConsumerNames[c], top.size());
                }
            }
        }
    }
    // State ablation and the values each fixed state field takes
    {
        struct StateTotals {
            size_t ablated{};
            std::array<size_t, NumPredictStateFields> breaks{};
            std::array<size_t, NumPredictStateFields> restores{};
            std::array<size_t, NumPredictStateFields> only_break{};
            size_t no_single{};
        };
        std::array<StateTotals, Types + 1> st{};
        for (const PredictStage& r : results) {
            if (!r.state_ablated) {
                continue;
            }
            std::string breaks;
            std::string restores;
            for (u32 f = 0; f < NumPredictStateFields; ++f) {
                if ((r.state_breaks >> f) & 1) {
                    breaks += fmt::format("{}{}={}", breaks.empty() ? "" : ",",
                                          PredictStateFieldNames[f], r.state[f]);
                }
                if ((r.state_restores >> f) & 1) {
                    restores += fmt::format("{}{}", restores.empty() ? "" : ",",
                                            PredictStateFieldNames[f]);
                }
            }
            LOG_INFO(Render_Vulkan,
                     "PREDICT STATE type={} prog={:016x} pipe={:016x} breaks_alone={} "
                     "restores_alone={}",
                     PredictTypeNames[r.type], r.program, r.pipeline,
                     breaks.empty() ? "none" : breaks, restores.empty() ? "none" : restores);
            for (const size_t type : {static_cast<size_t>(r.type), Types}) {
                StateTotals& t = st[type];
                ++t.ablated;
                for (u32 f = 0; f < NumPredictStateFields; ++f) {
                    t.breaks[f] += (r.state_breaks >> f) & 1;
                    t.restores[f] += (r.state_restores >> f) & 1;
                    t.only_break[f] += r.state_breaks == (1U << f);
                }
                t.no_single += r.state_breaks == 0;
            }
        }
        for (size_t type = 0; type <= Types; ++type) {
            const StateTotals& t = st[type];
            if (t.ablated == 0) {
                continue;
            }
            const char* const type_name = type == Types ? "all" : PredictTypeNames[type];
            LOG_INFO(Render_Vulkan,
                     "PREDICT STATE SUMMARY type={} P1_match_P2s_mismatch={} no_field_breaks_alone={}",
                     type_name, t.ablated, t.no_single);
            for (u32 f = 0; f < NumPredictStateFields; ++f) {
                LOG_INFO(Render_Vulkan,
                         "PREDICT STATE FIELD type={} field={} breaks_alone={} only_field_that_breaks={} "
                         "restores_alone={}",
                         type_name, PredictStateFieldNames[f], t.breaks[f], t.only_break[f],
                         t.restores[f]);
            }
        }
        // Vertex: P2s with inferred attribute types
        {
            size_t valid{};
            size_t p2s{};
            size_t inferred{};
            size_t fixed{};
            size_t broken{};
            std::map<std::string, size_t> remaining;
            for (const PredictStage& r : results) {
                if (r.type != 0 || r.hashes[0] <= PredictFailed) {
                    continue;
                }
                ++valid;
                const bool p2s_match = r.hashes[4] == r.hashes[0];
                const bool inferred_match = r.p2s_inferred == r.hashes[0];
                p2s += p2s_match;
                inferred += inferred_match;
                fixed += inferred_match && !p2s_match;
                broken += p2s_match && !inferred_match;
                if (!inferred_match && r.state_ablated) {
                    ++remaining[r.state[StateAttributes]];
                }
            }
            LOG_INFO(Render_Vulkan,
                     "PREDICT ATTRIBUTE INFERENCE vertex truth_ok={} P2s_match={} "
                     "P2s_inferred_types_match={} fixed={} broken={}",
                     valid, p2s, inferred, fixed, broken);
            for (const auto& [types, count] : remaining) {
                LOG_INFO(Render_Vulkan, "PREDICT ATTRIBUTE INFERENCE miss types={} stages={}",
                         types, count);
            }
        }
        // Distinct truth values per field, over every stage with a valid truth, by type
        for (size_t type = 0; type < Types; ++type) {
            for (u32 f = 0; f < NumPredictStateFields; ++f) {
                std::map<std::string, size_t> values;
                std::unordered_map<u64, std::unordered_set<std::string>> per_program;
                // Distinct SPIR-V-relevant values: of the stages P2s ablation flagged
                std::map<std::string, size_t> breaking_values;
                for (const PredictStage& r : results) {
                    if (r.type != type || r.hashes[0] <= PredictFailed) {
                        continue;
                    }
                    ++values[r.state[f]];
                    per_program[r.program].insert(r.state[f]);
                    if (r.state_ablated && ((r.state_breaks >> f) & 1)) {
                        ++breaking_values[r.state[f]];
                    }
                }
                if (values.empty()) {
                    continue;
                }
                size_t multi = 0;
                size_t most = 0;
                for (const auto& [program, set] : per_program) {
                    multi += set.size() > 1;
                    most = (std::max)(most, set.size());
                }
                std::vector<std::pair<size_t, std::string>> sorted;
                for (const auto& [value, count] : values) {
                    sorted.emplace_back(count, value);
                }
                std::ranges::sort(sorted, std::greater{});
                std::string top;
                for (size_t i = 0; i < (std::min<size_t>)(sorted.size(), 6); ++i) {
                    top += fmt::format(" [{}]x{}", sorted[i].second, sorted[i].first);
                }
                std::string breaking;
                for (const auto& [value, count] : breaking_values) {
                    if (breaking.size() < 400) {
                        breaking += fmt::format(" [{}]x{}", value, count);
                    }
                }
                LOG_INFO(Render_Vulkan,
                         "PREDICT STATE VALUES type={} field={} distinct={} programs={} "
                         "programs_with_several={} max_per_program={} top:{} | breaking_values:{}",
                         PredictTypeNames[type], PredictStateFieldNames[f], values.size(),
                         per_program.size(), multi, most, top, breaking);
            }
        }
    }

    // Inventory: the game files' graphics programs against the records
    std::unordered_set<u64> record_hashes;
    for (const auto& [record, key] : work) {
        for (const u64 hash : key.unique_hashes) {
            if (hash != 0) {
                record_hashes.insert(hash);
            }
        }
    }
    std::unordered_set<u64> program_unique;
    std::unordered_map<u64, u32> program_native; // native key -> stage
    for (const CacheV2::LogRecord& record : log.parsed.live) {
        if (record.kind != CacheV2::RecordKind::Program) {
            continue;
        }
        if (auto program = CacheV2::DecodeProgram(record.payload);
            program && program->source == CacheV2::ProgramSource::NativeGraphics) {
            program_unique.insert(program->unique_hash);
            program_native.emplace(Shader::Ampere::NativeProgramKey(program->native),
                                   program->stage);
        }
    }
    const auto* const inventory = VideoCommon::ShaderWarm::PredictInventory();
    if (!inventory) {
        LOG_INFO(Render_Vulkan, "PREDICT INVENTORY not built");
    } else {
        constexpr std::array stage_names{"vertex", "tess_control", "tess_eval", "geometry",
                                         "fragment", "compute", "task", "mesh", "other"};
        struct InventoryTotals {
            size_t programs{};
            size_t hashed{};
            size_t in_pipeline_records{};
            size_t in_program_records_unique{};
            size_t in_program_records_native{};
            size_t native_without_unique{};
        };
        std::array<InventoryTotals, stage_names.size()> inv{};
        std::map<std::string, size_t> inv_errors;
        std::unordered_set<u64> inventory_native;
        std::unordered_set<u64> inventory_unique;
        for (const auto& program : *inventory) {
            InventoryTotals& t = inv[(std::min<size_t>)(program.stage, stage_names.size() - 1)];
            ++t.programs;
            if (!program.hashed) {
                ++inv_errors[program.error];
                continue;
            }
            ++t.hashed;
            inventory_native.insert(program.native_key);
            inventory_unique.insert(program.unique_hash);
            const bool unique_in = program_unique.contains(program.unique_hash);
            const bool native_in = program_native.contains(program.native_key);
            t.in_pipeline_records += record_hashes.contains(program.unique_hash);
            t.in_program_records_unique += unique_in;
            t.in_program_records_native += native_in;
            t.native_without_unique += native_in && !unique_in;
        }
        for (size_t stage = 0; stage < stage_names.size(); ++stage) {
            const InventoryTotals& t = inv[stage];
            if (t.programs == 0) {
                continue;
            }
            LOG_INFO(Render_Vulkan,
                     "PREDICT INVENTORY stage={} game_file_programs={} hashed={} "
                     "in_pipeline_records={} not_in_pipeline_records={} "
                     "in_program_records_by_hash={} in_program_records_by_native_key={} "
                     "native_key_match_but_hash_differs={}",
                     stage_names[stage], t.programs, t.hashed, t.in_pipeline_records,
                     t.hashed - t.in_pipeline_records, t.in_program_records_unique,
                     t.in_program_records_native, t.native_without_unique);
        }
        for (const auto& [error, count] : inv_errors) {
            LOG_INFO(Render_Vulkan, "PREDICT INVENTORY not hashed: {} x{}", error, count);
        }
        // Mesh and task programs: RefreshStages XORs ShaderCache::MeshStateHash into their key
        // hash. Undo it with the hash computed from the recorded registers and header.
        for (const u8 type : {u8{2}, u8{3}}) {
            size_t stages{};
            size_t key_in_inventory{};
            size_t with_header_in_inventory{};
            size_t without_header_in_inventory{};
            size_t with_header_in_program_records{};
            size_t either{};
            std::unordered_map<u64, std::unordered_set<u64>> states_per_program;
            for (const PredictStage& r : results) {
                if (r.type != type) {
                    continue;
                }
                ++stages;
                key_in_inventory += inventory_unique.contains(r.program);
                const u64 with = r.program ^ r.mesh_state[0];
                const u64 without = r.program ^ r.mesh_state[1];
                const bool w = inventory_unique.contains(with);
                const bool wo = inventory_unique.contains(without);
                with_header_in_inventory += w;
                without_header_in_inventory += wo;
                with_header_in_program_records += program_unique.contains(with);
                either += w || wo;
                if (w || wo) {
                    states_per_program[w ? with : without].insert(r.program);
                }
            }
            size_t max_states{};
            size_t several{};
            for (const auto& [program, keys] : states_per_program) {
                max_states = (std::max)(max_states, keys.size());
                several += keys.size() > 1;
            }
            LOG_INFO(Render_Vulkan,
                     "PREDICT MESH HASH type={} stages={} key_hash_in_game_files={} "
                     "key_xor_mesh_state_in_game_files={} (without_header={}, either={}) "
                     "key_xor_mesh_state_in_program_records={} programs={} "
                     "programs_with_several_mesh_states={} max_mesh_states_per_program={}",
                     PredictTypeNames[type], stages, key_in_inventory, with_header_in_inventory,
                     without_header_in_inventory, either, with_header_in_program_records,
                     states_per_program.size(), several, max_states);
        }
        // Branch tables (BRX): are the recorded table words a property of the program, and are
        // they in its game-file code or control section?
        {
            std::unordered_map<u64, const VideoCommon::ShaderWarm::InventoryProgram*> by_hash;
            // Game-file programs with the same key hash but other constant sections
            std::unordered_map<u64, std::vector<const VideoCommon::ShaderWarm::InventoryProgram*>>
                all_by_hash;
            for (const auto& program : *inventory) {
                if (program.hashed) {
                    by_hash.emplace(program.unique_hash, &program);
                    all_by_hash[program.unique_hash].push_back(&program);
                }
            }
            const auto tail = [](const VideoCommon::ShaderWarm::InventoryProgram& p) {
                return std::span<const u8>{p.code}.last((std::min<size_t>)(p.code.size(), 0x100));
            };
            size_t hashes_several_tails{};
            for (const auto& [hash, list] : all_by_hash) {
                for (const auto* other : list) {
                    if (!std::ranges::equal(tail(*other), tail(*list.front()))) {
                        ++hashes_several_tails;
                        break;
                    }
                }
            }
            LOG_INFO(Render_Vulkan,
                     "PREDICT BANK1 key_hashes={} with_several_game_file_entries_whose_last_0x100_"
                     "bytes_differ={}",
                     all_by_hash.size(), hashes_several_tails);
            using Table = std::vector<std::pair<u32, u32>>; // ((bank << 24) | offset, value)
            std::unordered_map<u64, std::set<Table>> tables;
            size_t stages_with_brx{};
            for (const PredictStage& r : results) {
                std::map<u32, u32> words;
                for (const auto& read : r.reads.cbuf_reads) {
                    if (read.consumer == Shader::CbufConsumer::BranchTable) {
                        words[(read.bank << 24) | read.offset] = read.recorded;
                    }
                }
                if (words.empty()) {
                    continue;
                }
                ++stages_with_brx;
                tables[r.program].insert(Table(words.begin(), words.end()));
            }
            size_t several{};
            size_t not_in_inventory{};
            size_t in_code{};
            size_t in_control{};
            size_t nowhere{};
            size_t too_short{};
            std::map<std::string, size_t> placements;
            size_t logged{};
            for (const auto& [program, set] : tables) {
                several += set.size() > 1;
                const auto it = by_hash.find(program);
                if (it == by_hash.end()) {
                    ++not_in_inventory;
                    continue;
                }
                const Table& table = *set.begin();
                std::vector<u8> bytes;
                for (size_t i = 0; i < table.size(); ++i) {
                    if (i > 0 && table[i].first != table[i - 1].first + 4) {
                        break;
                    }
                    for (u32 b = 0; b < 4; ++b) {
                        bytes.push_back(static_cast<u8>(table[i].second >> (b * 8)));
                    }
                }
                if (bytes.size() < 8) {
                    ++too_short;
                    continue;
                }
                const u32 first_offset = table.front().first & 0xffffff;
                const auto find = [&bytes](const std::vector<u8>& hay) -> std::optional<size_t> {
                    const auto pos = std::search(hay.begin(), hay.end(), bytes.begin(), bytes.end());
                    if (pos == hay.end()) {
                        return std::nullopt;
                    }
                    return static_cast<size_t>(pos - hay.begin());
                };
                const auto& p = *it->second;
                std::string where;
                if (const auto pos = find(p.code)) {
                    ++in_code;
                    const size_t base = *pos - first_offset;
                    where = fmt::format("code from_end={:#x} base_mod_256={:#x}",
                                        p.code.size() - base, base % 256);
                } else if (const auto cpos = find(p.control)) {
                    ++in_control;
                    where = fmt::format("control base={:#x} control_size={:#x}",
                                        *cpos - first_offset, p.control.size());
                } else {
                    ++nowhere;
                    where = "nowhere";
                    size_t entries_found{};
                    for (const auto* other : all_by_hash[program]) {
                        entries_found += find(other->code).has_value();
                    }
                    LOG_INFO(Render_Vulkan,
                             "PREDICT BRX NOWHERE prog={:016x} game_file_entries={} "
                             "entries_holding_the_table={}",
                             program, all_by_hash[program].size(), entries_found);
                }
                ++placements[where];
                if (logged++ < 40) {
                    std::string words;
                    for (const auto& [slot, value] : table) {
                        words += fmt::format(" c{}[{:#x}]={:#x}", slot >> 24, slot & 0xffffff, value);
                    }
                    LOG_INFO(Render_Vulkan,
                             "PREDICT BRX prog={:016x} tables={} code_size={:#x} control_size={:#x} "
                             "{} words:{}",
                             program, set.size(), p.code.size(), p.control.size(), where, words);
                }
            }
            LOG_INFO(Render_Vulkan,
                     "PREDICT BRX SUMMARY stages_with_branch_table={} programs={} "
                     "programs_with_several_tables={} not_in_game_files={} table_too_short={} "
                     "found_in_code={} found_in_control={} found_nowhere={}",
                     stages_with_brx, tables.size(), several, not_in_inventory, too_short, in_code,
                     in_control, nowhere);
            std::vector<std::pair<size_t, std::string>> sorted;
            for (const auto& [where, count] : placements) {
                sorted.emplace_back(count, where);
            }
            std::ranges::sort(sorted, std::greater{});
            for (size_t i = 0; i < (std::min<size_t>)(sorted.size(), 15); ++i) {
                LOG_INFO(Render_Vulkan, "PREDICT BRX PLACEMENT count={} {}", sorted[i].first,
                         sorted[i].second);
            }
        }
        size_t missing{};
        for (const auto& [native, stage] : program_native) {
            missing += !inventory_native.contains(native);
        }
        LOG_INFO(Render_Vulkan,
                 "PREDICT INVENTORY program_records={} (native graphics) not_found_in_game_files={} "
                 "pipeline_record_program_hashes={}",
                 program_native.size(), missing, record_hashes.size());
    }
    LOG_INFO(Render_Vulkan,
             "PREDICT GAME CONSTANTS enabled={} programs_with_constants={} "
             "predicted_translations_with_game_bank1={} without={}",
             game_constants, program_constants.size(), constants_found.load(),
             constants_missing.load());
    LOG_INFO(Render_Vulkan, "PREDICT DONE {} pipelines, {} stages, {} threads, {:.1f} s",
             work.size(), results.size(), thread_count,
             std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
}

namespace {
/// EDEN_NX2_GRAPHICS_PRECOMPILE: what the precompile leaves for the measurement
struct PrecompileShared {
    std::mutex mutex;
    /// SPIR-V hashes handed to the driver (this boot, or read from the precompile's hash file)
    std::unordered_set<u64> compiled;
    /// SPIR-V hashes each variant produced (EDEN_NX2_PRECOMPILE_VARIANT_STATS), compiled or not
    std::array<std::unordered_set<u64>, 5> variant_spirv;
    /// Game-file program key hash -> ProgramStage
    std::unordered_map<u64, u8> inventory_stage;
    /// Each unit's game-file program hashes by key slot (mesh and task without the mesh state)
    std::set<std::array<u64, Maxwell::MaxShaderProgram>> units;
    /// Programs of a unit whose translation failed, with the first error
    std::unordered_map<u64, std::string> failed_programs;
    /// Mesh programs the records hold no mesh state for (their units were not translated)
    std::unordered_set<u64> mesh_without_state;
    /// The fixed states the units were built with: plain, mesh with task, mesh alone
    std::array<std::optional<FixedPipelineState>, 3> templates;
    /// EDEN_NX2_PRECOMPILE_PRE_LAYOUT: pre-rasterization SPIR-V set x pipeline layout built
    std::unordered_set<u64> pre_layout;
    /// Library classes (PrecompileClass): every library an unfiltered precompile would build,
    /// classified the first time it is met (pre-rasterization key ^ 1, fragment SPIR-V ^ 2)
    std::unordered_map<u64, u8> library_class;
    /// Of those, the ones built
    std::unordered_set<u64> library_built;
    /// SPIR-V hashes met (what an unfiltered precompile would have compiled)
    std::unordered_set<u64> seen_spirv;
    bool ran{};
};
PrecompileShared& Precompiled() {
    static PrecompileShared shared;
    return shared;
}

constexpr std::array PrecompileVariantNames{"base", "inferred_attributes", "early_z",
                                            "point_size", "convert_depth"};

/// EDEN_NX2_PRECOMPILE_PHASES: what a precompile library is. Pre-rasterization: vN = a new
/// SPIR-V set from variant N (plain vertex), vl = a known set for a new pipeline layout, m / ml the
/// same for mesh units (task + mesh or mesh). Fragment: fN = a new SPIR-V from variant N, fm = of
/// a mesh unit.
enum PrecompileClass : u8 {
    ClassNone,
    ClassV0, ClassV1, ClassV2, ClassV3, ClassV4,
    ClassVL,
    ClassM,
    ClassML,
    ClassF0, ClassF1, ClassF2, ClassF3, ClassF4,
    ClassFM,
    NumPrecompileClasses,
};
constexpr std::array<const char*, NumPrecompileClasses> PrecompileClassNames{
    "-", "v0", "v1", "v2", "v3", "v4", "vl", "m", "ml", "f0", "f1", "f2", "f3", "f4", "fm"};
using PrecompileClassSet = std::bitset<NumPrecompileClasses>;

/// "v0+f0+m+fm,vl+ml,v1,f1": one class set per phase; "all" = every class. Unset: one phase, all.
std::vector<PrecompileClassSet> PrecompilePhases(const char* spec,
                                                 std::vector<u64>* caps_mib = nullptr) {
    PrecompileClassSet all;
    all.set();
    all.reset(ClassNone);
    if (spec == nullptr) {
        return {all};
    }
    std::vector<PrecompileClassSet> phases;
    PrecompileClassSet current;
    u64 cap = 0;
    std::string token;
    const auto flush_token = [&] {
        // "<class>@<MiB>": the phase stops once the driver cache file grew by that much
        if (const auto at = token.find('@'); at != std::string::npos) {
            cap = std::strtoull(token.c_str() + at + 1, nullptr, 10);
            token.resize(at);
        }
        if (token == "all") {
            current |= all;
        }
        for (u8 c = 1; c < NumPrecompileClasses; ++c) {
            if (token == PrecompileClassNames[c]) {
                current.set(c);
            }
        }
        token.clear();
    };
    for (const char* c = spec;; ++c) {
        const bool end = *c == '\0';
        if (*c == '+' || *c == ',' || end) {
            flush_token();
            if ((*c == ',' || end) && current.any()) {
                phases.push_back(current);
                if (caps_mib != nullptr) {
                    caps_mib->push_back(cap);
                }
                current.reset();
                cap = 0;
            }
            if (end) {
                break;
            }
        } else if (*c != ' ') {
            token += *c;
        }
    }
    return phases;
}

std::string PrecompileClassText(const PrecompileClassSet& set) {
    std::string text;
    for (u8 c = 1; c < NumPrecompileClasses; ++c) {
        if (set.test(c)) {
            text += fmt::format("{}{}", text.empty() ? "" : "+", PrecompileClassNames[c]);
        }
    }
    return text.empty() ? std::string{"none"} : text;
}

/// EDEN_NX2_PRECOMPILE_TRAIN_ONLY / EDEN_NX2_PRECOMPILE_MEASURE_HALF: a fixed half of the recorded
/// graphics pipelines, by the lowest bit of splitmix64(GraphicsPipelineCacheKey::Hash()):
/// false = train half, true = test half.
/// EDEN_NX2_PRECOMPILE_MESH_STATES=files: the mesh registers as the game sets them, read from the
/// programs' control sections (found in round 9 against every recorded mesh pipeline of OoT).
/// Control word +0x58: threads (5:0), payload lines (31:23); +0x5c: output topology (31:24:
/// 1 points, 2 lines, 3 triangles); +0x60: max vertices (15:0), max primitives (31:16).
std::optional<u32> ControlWord(std::span<const u8> control, size_t offset) {
    if (control.size() < offset + 4) {
        return std::nullopt;
    }
    u32 value;
    std::memcpy(&value, control.data() + offset, sizeof(value));
    return value;
}

/// SET_MESH_SHADER_A and SET_MESH_SHADER_B of a mesh program
std::optional<std::array<u32, 2>> MeshShaderRegistersFromControl(std::span<const u8> mesh) {
    const auto threads = ControlWord(mesh, 0x58);
    const auto topology = ControlWord(mesh, 0x5c);
    const auto sizes = ControlWord(mesh, 0x60);
    if (!threads || !topology || !sizes) {
        return std::nullopt;
    }
    u32 topology_value;
    switch (*topology >> 24) {
    case 1:
        topology_value = 0;
        break;
    case 2:
        topology_value = 1;
        break;
    case 3:
        topology_value = 4;
        break;
    default:
        return std::nullopt;
    }
    const u32 vertices = *sizes & 0xffff;
    const u32 primitives = *sizes >> 16;
    if (vertices > 0x1ff || primitives > 0x3ff) {
        return std::nullopt;
    }
    return std::array<u32, 2>{topology_value | (vertices << 4) | (primitives << 13),
                              (*threads & 0x3f) << 20};
}

/// SET_MESH_INIT_SHADER of a task program: its threads and payload lines
std::optional<u32> MeshInitRegisterFromControl(std::span<const u8> task) {
    const auto word = ControlWord(task, 0x58);
    if (!word) {
        return std::nullopt;
    }
    const u32 lines = (*word >> 23) & 0x1ff;
    return (lines << 22) | (lines << 12) | (*word & 0x3f);
}

bool IsTestRecord(u64 key_hash) {
    u64 z = key_hash + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= z >> 31;
    return (z & 1) != 0;
}

/// ShaderCache::MeshStateHash of a recorded mesh or task environment, with its recorded
/// pass-through header or with none
u64 RecordedMeshStateHash(const std::array<u32, 3>& registers,
                          const Shader::ProgramHeader& header, bool with_header) {
    std::array<u32, 3 + 20> state{};
    std::ranges::copy(registers, state.begin());
    if (with_header) {
        std::memcpy(state.data() + 3, &header,
                    (std::min)(sizeof(Shader::ProgramHeader), size_t{20 * sizeof(u32)}));
    }
    return Common::CityHash64(reinterpret_cast<const char*>(state.data()), sizeof(state)) | 1;
}

void ReadGraphicsEnvs(std::span<const u8> payload, std::vector<FileEnvironment>& envs) {
    Common::UniqueFunction<void, std::istream&, FileEnvironment> read_compute{
        [](std::istream&, FileEnvironment) {
            throw std::ios_base::failure("Compute pipeline in another kind of record");
        }};
    Common::UniqueFunction<void, std::istream&, std::vector<FileEnvironment>> read_graphics{
        [&](std::istream& file, std::vector<FileEnvironment> read) {
            GraphicsPipelineCacheKey read_key;
            file.read(reinterpret_cast<char*>(&read_key), sizeof(read_key));
            VideoCommon::CheckGraphicsRecord(read_key.unique_hashes, read.size());
            envs = std::move(read);
        }};
    VideoCommon::ReadPipelinePayload(payload, read_compute, read_graphics);
}

struct MsStats {
    size_t count{};
    double median{};
    double p90{};
    double max{};
    double total{};
    size_t over_50{};
};
MsStats Summarize(std::vector<double> values) {
    MsStats s;
    s.count = values.size();
    if (values.empty()) {
        return s;
    }
    std::ranges::sort(values);
    s.median = values[values.size() / 2];
    s.p90 = values[(std::min)(values.size() - 1, values.size() * 9 / 10)];
    s.max = values.back();
    for (const double v : values) {
        s.total += v;
        s.over_50 += v > 50.0;
    }
    return s;
}
std::string ShowStats(const MsStats& s) {
    return fmt::format("n={} med={:.2f} p90={:.2f} max={:.2f} total={:.1f}s over50ms={}", s.count,
                       s.median, s.p90, s.max, s.total / 1000.0, s.over_50);
}

std::filesystem::path PrecompileDir(u64 title_id) {
    return Common::FS::GetEdenPath(Common::FS::EdenPath::ShaderDir) /
           fmt::format("{:016x}", title_id);
}

std::string ReadTextFile(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
}

std::set<u32> PrecompileVariantList(const char* name, const char* fallback) {
    const char* value = std::getenv(name);
    const std::string text = value ? value : fallback;
    std::set<u32> list;
    for (const char c : text) {
        if (c >= '0' && c <= '4') {
            list.insert(static_cast<u32>(c - '0'));
        }
    }
    return list;
}

using ProgramTuple = std::array<u64, Maxwell::MaxShaderProgram>;
} // Anonymous namespace

void PipelineCache::GraphicsPrecompile(
    u64 title_id, std::span<const VideoCommon::ShaderCacheV2::LogRecord* const> plan,
    std::stop_token stop) {
    namespace CacheV2 = VideoCommon::ShaderCacheV2;
    namespace ShaderWarm = VideoCommon::ShaderWarm;
    using ShaderWarm::InventoryProgram;
    const auto begin = std::chrono::steady_clock::now();
    const auto seconds_since = [](std::chrono::steady_clock::time_point since) {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - since).count();
    };
    PrecompileShared& shared = Precompiled();
    const bool gpl = std::getenv("EDEN_NX2_PRECOMPILE_GPL") != nullptr &&
                     device.IsExtGraphicsPipelineLibraryEnabled();
    const std::set<u32> compile_variants =
        PrecompileVariantList("EDEN_NX2_PRECOMPILE_VARIANTS", "0");
    const bool variant_stats = std::getenv("EDEN_NX2_PRECOMPILE_VARIANT_STATS") != nullptr;
    // EDEN_NX2_PRECOMPILE_GPL_NO_RETAIN: libraries with the flags of the session's fast link
    // (BuildFastLinkedGraphicsPipeline), without RETAIN_LINK_TIME_OPTIMIZATION_INFO.
    const bool retain_lto = std::getenv("EDEN_NX2_PRECOMPILE_GPL_NO_RETAIN") == nullptr;
    // EDEN_NX2_PRECOMPILE_APP_CACHE_OUT=<file>: every precompile build goes into one
    // VkPipelineCache, whose driver data is written to <file> at the end.
    const char* const app_cache_out = std::getenv("EDEN_NX2_PRECOMPILE_APP_CACHE_OUT");
    // EDEN_NX2_PRECOMPILE_PRE_LAYOUT: a pre-rasterization library per (pre-rasterization SPIR-V,
    // pipeline layout) of the units, not per SPIR-V alone. The AMD driver keys the library on the
    // whole layout, the fragment program's bindings included (round 8).
    const bool pre_layout = gpl && std::getenv("EDEN_NX2_PRECOMPILE_PRE_LAYOUT") != nullptr;
    // EDEN_NX2_PRECOMPILE_MESH_STATES=files: a mesh program's states come from the game files
    // (MeshStatesFromFiles) instead of the records.
    const char* const mesh_states_env = std::getenv("EDEN_NX2_PRECOMPILE_MESH_STATES");
    const bool mesh_states_from_files =
        mesh_states_env != nullptr && std::string_view{mesh_states_env} == "files";
    // EDEN_NX2_PRECOMPILE_RECORDED_READS (on; =0 off): a game-file program some record has reads
    // what the records answered for it (constant buffer words, texture types and formats,
    // storage pointers) and guesses only the rest, so its SPIR-V is the one the game's draws give
    const char* const recorded_reads_env = std::getenv("EDEN_NX2_PRECOMPILE_RECORDED_READS");
    const bool recorded_reads =
        recorded_reads_env == nullptr || std::string_view{recorded_reads_env} != "0";
    // EDEN_NX2_PRECOMPILE_PHASES: build only these library classes, one pass over the units per
    // phase, the driver cache files' sizes logged after each (round 11 size breakdown).
    const char* const phases_env = std::getenv("EDEN_NX2_PRECOMPILE_PHASES");
    std::vector<u64> phase_caps_mib;
    const std::vector<PrecompileClassSet> phases = PrecompilePhases(phases_env, &phase_caps_mib);
    std::string variants_text;
    for (const u32 v : compile_variants) {
        variants_text += fmt::format("{}{}", variants_text.empty() ? "" : "+",
                                     PrecompileVariantNames[v]);
    }
    // Per-title marker: game files, this build's SPIR-V emission, the driver and how it was fed.
    const auto dir = PrecompileDir(title_id);
    const auto marker_path = dir / "graphics-precompile.done";
    const auto hashes_path = dir / "graphics-precompile.spirv";
    const std::string stamp = fmt::format(
        "graphics-precompile v1\ngame={}\nemission={:016x}\ndriver={:08x}\ndevice={:08x}\n"
        "cache={}\nmode={}\nvariants={}\n",
        ShaderWarm::InventoryGameIdentity(), ShaderWarm::EmissionStamp(),
        device.GetDriverVersion(), device.GetDeviceID(), CACHE_VERSION, gpl ? "gpl" : "full",
        variants_text) + (pre_layout ? "pre_layout=1\n" : "") +
        (std::getenv("EDEN_NX2_PRECOMPILE_TRAIN_ONLY") != nullptr ? "train_only=1\n" : "") +
        (mesh_states_from_files ? "mesh_states=files\n" : "") +
        (recorded_reads ? "recorded_reads=1\n" : "") +
        (phases_env != nullptr ? fmt::format("phases={}\n", phases_env) : std::string{});
    // Driver cache-size guard (DriverCacheFiles; EDEN_NX2_DRIVER_CACHE_GUARD=0 turns it off): a
    // precompile whose driver cache file wrapped since counts as evicted and runs again.
    const char* const guard_env = std::getenv("EDEN_NX2_DRIVER_CACHE_GUARD");
    const bool guard = guard_env == nullptr || std::string_view{guard_env} != "0";
    const auto sidecar_path = dir / "graphics-precompile.drivercache";
    std::vector<DriverCacheFiles::File> cache_before;
    if (guard) {
        cache_before = DriverCacheFiles::Scan();
        const auto sidecar = DriverCacheFiles::ReadSidecar(sidecar_path);
        if (sidecar && ReadTextFile(marker_path) == stamp) {
            const DriverCacheFiles::File* const f =
                DriverCacheFiles::Find(cache_before, sidecar->file);
            // Sealed: the precompile left its file full (padded to the wrap size), so the driver
            // writes everything later into a _N sibling and never into this file again.
            const bool sealed = sidecar->size_after >= DriverCacheFiles::WrapBytes;
            const bool wrapped = f == nullptr || (f->size >= DriverCacheFiles::WrapBytes &&
                                                  sidecar->size_after < DriverCacheFiles::WrapBytes);
            const u64 headroom =
                sealed ? ~0ULL
                : f != nullptr && !wrapped && f->used < DriverCacheFiles::WrapBytes
                    ? DriverCacheFiles::WrapBytes - f->used
                    : 0;
            if (!sealed) {
                DriverCacheFiles::GuardedFile() = sidecar->file;
            }
            const char* const verdict = wrapped ? "evicted"
                                        : sealed ? "sealed"
                                        : headroom < DriverCacheFiles::ReserveBytes() ? "low"
                                                                                      : "ok";
            LOG_INFO(Render_Vulkan,
                     "DRIVER CACHE GUARD title load: file={} present={} used={} size={} | at "
                     "precompile end used={} size={} | headroom={} MiB reserve={} MiB -> {} |{}",
                     sidecar->file, f != nullptr, f ? f->used : 0, f ? f->size : 0,
                     sidecar->used_after, sidecar->size_after, sealed ? 0 : headroom >> 20,
                     DriverCacheFiles::ReserveBytes() >> 20, verdict,
                     DriverCacheFiles::Text(cache_before));
            if (wrapped) {
                std::error_code ec;
                std::filesystem::rename(marker_path, dir / "graphics-precompile.done.evicted", ec);
                LOG_WARNING(Render_Vulkan,
                            "DRIVER CACHE GUARD: driver cache file {} is gone or wrapped since the "
                            "precompile (its oldest entries, the precompile's, are overwritten); "
                            "precompiling again (marker moved aside: {})",
                            sidecar->file, ec ? ec.message() : std::string{"ok"});
            } else if (headroom < DriverCacheFiles::ReserveBytes()) {
                DriverCacheFiles::LowHeadroomFlag() = true;
                LOG_WARNING(Render_Vulkan,
                            "DRIVER CACHE GUARD: {} MiB left in {} before the driver wraps it; "
                            "optional driver cache writers stop",
                            headroom >> 20, sidecar->file);
            }
        }
    }
    // EDEN_NX2_PRECOMPILE_LABEL: with a matching marker, the units are still made and translated
    // (no driver call, no build) so that the measurement can name why a stage missed.
    bool dry = false;
    if (std::getenv("EDEN_NX2_PRECOMPILE_FORCE") == nullptr &&
        ReadTextFile(marker_path) == stamp) {
        std::ifstream file(hashes_path, std::ios::binary);
        u64 hash;
        std::scoped_lock lock{shared.mutex};
        while (file.read(reinterpret_cast<char*>(&hash), sizeof(hash))) {
            shared.compiled.insert(hash);
        }
        LOG_INFO(Render_Vulkan,
                 "GRAPHICS PRECOMPILE skipped: marker matches ({} SPIR-V hashes listed), {:.3f} s",
                 shared.compiled.size(), seconds_since(begin));
        if (std::getenv("EDEN_NX2_PRECOMPILE_LABEL") == nullptr) {
            return;
        }
        dry = true;
        LOG_INFO(Render_Vulkan, "GRAPHICS PRECOMPILE LABEL: units translated without builds");
    }
    LOG_INFO(Render_Vulkan,
             "GRAPHICS PRECOMPILE start: mode={} variants={} stats={} retain_lto={} app_cache={}",
             gpl ? "gpl" : "full", variants_text, variant_stats, retain_lto,
             app_cache_out ? app_cache_out : "none");
    vk::PipelineCache app_cache;
    if (app_cache_out != nullptr) {
        app_cache = MeasurementPipelineCache(nullptr);
    }
    if (!ShaderWarm::EnsurePredictInventory()) {
        LOG_WARNING(Render_Vulkan, "GRAPHICS PRECOMPILE: no game-file inventory");
        return;
    }
    const auto inventory_done = std::chrono::steady_clock::now();
    const std::vector<InventoryProgram>& inventory = *ShaderWarm::PredictInventory();
    const std::vector<std::vector<u32>>& groups = *ShaderWarm::PredictGroups();
    std::unordered_map<u64, u32> by_hash;
    for (u32 i = 0; i < inventory.size(); ++i) {
        if (inventory[i].hashed) {
            by_hash.emplace(inventory[i].unique_hash, i);
            shared.inventory_stage.emplace(inventory[i].unique_hash, inventory[i].stage);
        }
    }

    // What the records say: the most common fixed state of plain and of mesh pipelines, the
    // environment values the game-file programs can't tell, and the mesh states.
    struct MeshState {
        std::array<u32, 3> registers{};
        Shader::ProgramHeader header{};
        bool operator<(const MeshState& other) const {
            return std::memcmp(this, &other, sizeof(*this)) < 0;
        }
    };
    std::map<u64, std::pair<size_t, GraphicsPipelineCacheKey>> plain_states;
    std::map<u64, std::pair<size_t, GraphicsPipelineCacheKey>> mesh_states_by_key;
    std::map<std::pair<u32, u32>, size_t> start_addresses; // (stage, start) -> count
    std::map<u32, size_t> texture_bounds;
    std::map<u32, size_t> viewport_states;
    std::unordered_map<u64, std::set<MeshState>> mesh_states;
    std::vector<ProgramTuple> recorded_tuples;
    // EDEN_NX2_PRECOMPILE_RECORDED_READS: game-file program hash -> what its records answered
    std::unordered_map<u64, FileEnvironment::RecordedAnswers> recorded_answers;
    // EDEN_NX2_STAGE_STORE=write: the recorded vertex + pixel pipelines, stored first
    std::vector<std::pair<const CacheV2::LogRecord*, GraphicsPipelineCacheKey>> storable_records;
    std::unordered_set<u64> seen;
    size_t mesh_unmapped{};
    /// EDEN_NX2_PRECOMPILE_MESH_DIAG: (task program or 0, mesh program, registers) as recorded
    std::set<std::tuple<u64, u64, std::array<u32, 3>>> recorded_mesh_pairs;
    for (const CacheV2::LogRecord* const record : plan) {
        if (record->kind != CacheV2::RecordKind::Graphics) {
            continue;
        }
        const auto key = PipelineRecordKey<GraphicsPipelineCacheKey>(record->payload);
        if (!key || !KeyFitsDevice(*key) || !seen.insert(key->Hash()).second) {
            continue;
        }
        std::vector<FileEnvironment> envs;
        try {
            ReadGraphicsEnvs(record->payload, envs);
        } catch (const std::exception&) {
            continue;
        }
        ProgramTuple tuple{};
        bool mesh = false;
        for (size_t index = 0, env = 0; index < Maxwell::MaxShaderProgram; ++index) {
            if (key->unique_hashes[index] == 0 || env >= envs.size()) {
                continue;
            }
            FileEnvironment& stage_env = envs[env++];
            const Shader::Stage stage = stage_env.ShaderStage();
            ++start_addresses[{static_cast<u32>(stage), stage_env.StartAddress()}];
            ++texture_bounds[stage_env.TextureBoundBuffer()];
            ++viewport_states[stage_env.ReadViewportTransformState()];
            u64 game_hash = key->unique_hashes[index];
            if (stage == Shader::Stage::Task || stage == Shader::Stage::Mesh) {
                mesh = true;
                const u64 with =
                    game_hash ^ RecordedMeshStateHash(stage_env.MeshRegisters(),
                                                      stage_env.MeshPrimitiveHeader(), true);
                const u64 without =
                    game_hash ^ RecordedMeshStateHash(stage_env.MeshRegisters(),
                                                      stage_env.MeshPrimitiveHeader(), false);
                game_hash = by_hash.contains(with)      ? with
                            : by_hash.contains(without) ? without
                                                        : 0;
                if (game_hash == 0) {
                    ++mesh_unmapped;
                } else if (stage == Shader::Stage::Mesh) {
                    MeshState state;
                    state.registers = stage_env.MeshRegisters();
                    state.header = stage_env.MeshPrimitiveHeader();
                    mesh_states[game_hash].insert(state);
                }
            }
            if (recorded_reads && game_hash != 0) {
                stage_env.AddAnswersTo(recorded_answers[game_hash]);
            }
            tuple[index] = game_hash;
        }
        recorded_tuples.push_back(tuple);
        if (IsStorablePair(*key)) {
            storable_records.emplace_back(record, *key);
        }
        if (mesh && !envs.empty()) {
            const bool has_task = key->unique_hashes[3] != 0;
            const u64 mesh_program = has_task ? tuple[3] : tuple[1];
            const FileEnvironment& mesh_env = envs[has_task ? 1 : 0];
            if (mesh_program != 0 && envs.size() >= (has_task ? 2U : 1U)) {
                recorded_mesh_pairs.emplace(has_task ? tuple[1] : 0, mesh_program,
                                            mesh_env.MeshRegisters());
            }
        }
        const bool plain = key->unique_hashes[1] != 0 && key->unique_hashes[5] != 0 &&
                           key->unique_hashes[0] == 0 && key->unique_hashes[2] == 0 &&
                           key->unique_hashes[3] == 0 && key->unique_hashes[4] == 0;
        if (mesh || plain) {
            auto& states = mesh ? mesh_states_by_key : plain_states;
            auto& entry = states[key->state.Hash() ^ (key->unique_hashes[3] != 0 ? 1 : 0)];
            ++entry.first;
            entry.second = *key;
        }
    }
    if (plain_states.empty()) {
        LOG_WARNING(Render_Vulkan,
                    "GRAPHICS PRECOMPILE: no recorded plain pipeline for a template state");
        return;
    }
    const auto most_state = [](const auto& states,
                               int task) -> std::optional<GraphicsPipelineCacheKey> {
        std::optional<GraphicsPipelineCacheKey> best;
        size_t count = 0;
        for (const auto& [hash, entry] : states) {
            const bool has_task = entry.second.unique_hashes[3] != 0;
            if ((task < 0 || has_task == (task == 1)) && entry.first > count) {
                count = entry.first;
                best = entry.second;
            }
        }
        return best;
    };
    const auto most_value = [](const std::map<u32, size_t>& counts, u32 fallback) {
        u32 value = fallback;
        size_t count = 0;
        for (const auto& [v, n] : counts) {
            if (n > count) {
                value = v;
                count = n;
            }
        }
        return value;
    };
    const GraphicsPipelineCacheKey plain_template = *most_state(plain_states, -1);
    const auto mesh_task_template = most_state(mesh_states_by_key, 1);
    const auto mesh_only_template = most_state(mesh_states_by_key, 0);
    shared.templates[0] = plain_template.state;
    if (mesh_task_template) {
        shared.templates[1] = mesh_task_template->state;
    }
    if (mesh_only_template) {
        shared.templates[2] = mesh_only_template->state;
    }
    const u32 texture_bound_default = most_value(texture_bounds, 2);
    const u32 viewport_default = most_value(viewport_states, 1);
    std::array<u32, 16> start_by_stage{};
    {
        std::array<size_t, 16> best{};
        for (const auto& [where, n] : start_addresses) {
            if (where.first < 16 && n > best[where.first]) {
                best[where.first] = n;
                start_by_stage[where.first] = where.second;
            }
        }
        std::string starts;
        for (const auto& [where, n] : start_addresses) {
            starts += fmt::format(" stage{}:{:#x}x{}", where.first, where.second, n);
        }
        std::string bounds;
        for (const auto& [value, n] : texture_bounds) {
            bounds += fmt::format(" {}x{}", value, n);
        }
        std::string viewports;
        for (const auto& [value, n] : viewport_states) {
            viewports += fmt::format(" {}x{}", value, n);
        }
        size_t template_uses = 0;
        for (const auto& [hash, entry] : plain_states) {
            template_uses = (std::max)(template_uses, entry.first);
        }
        LOG_INFO(Render_Vulkan,
                 "GRAPHICS PRECOMPILE records: pipelines={} plain_states={} (template used by {}) "
                 "mesh_states={} mesh_programs_with_state={} mesh_stages_unmapped={} | "
                 "start_address:{} | texture_bound:{} | viewport:{}",
                 recorded_tuples.size(), plain_states.size(), template_uses,
                 mesh_states_by_key.size(), mesh_states.size(), mesh_unmapped, starts, bounds,
                 viewports);
    }

    // Units: the game files' groups as pipelines (vertex + pixel; task + mesh + pixel; mesh +
    // pixel), keyed by their game-file program hashes per slot.
    std::set<ProgramTuple> unit_tuples;
    std::set<std::pair<u64, u64>> pairs; // (pre-raster program before the pixel one, pixel)
    for (const std::vector<u32>& group : groups) {
        std::vector<u32> vs, fs, task, mesh;
        for (const u32 member : group) {
            const InventoryProgram& program = inventory[member];
            if (!program.hashed) {
                continue;
            }
            switch (static_cast<ShaderWarm::ProgramStage>(program.stage)) {
            case ShaderWarm::ProgramStage::Vertex:
                vs.push_back(member);
                break;
            case ShaderWarm::ProgramStage::Fragment:
                fs.push_back(member);
                break;
            case ShaderWarm::ProgramStage::Task:
                task.push_back(member);
                break;
            case ShaderWarm::ProgramStage::Mesh:
                mesh.push_back(member);
                break;
            default:
                break;
            }
        }
        for (const u32 f : fs) {
            const u64 fh = inventory[f].unique_hash;
            for (const u32 v : vs) {
                ProgramTuple t{};
                t[1] = inventory[v].unique_hash;
                t[5] = fh;
                unit_tuples.insert(t);
                pairs.emplace(t[1], fh);
            }
            for (const u32 m : mesh) {
                pairs.emplace(inventory[m].unique_hash, fh);
                if (task.empty()) {
                    ProgramTuple t{};
                    t[1] = inventory[m].unique_hash;
                    t[5] = fh;
                    unit_tuples.insert(t);
                }
                for (const u32 k : task) {
                    ProgramTuple t{};
                    t[1] = inventory[k].unique_hash;
                    t[3] = inventory[m].unique_hash;
                    t[5] = fh;
                    unit_tuples.insert(t);
                }
            }
        }
    }
    // Pairing coverage of the records
    {
        size_t plain_total{}, plain_exact{}, plain_pair{}, plain_known{};
        size_t mesh_total{}, mesh_exact{}, mesh_pair{}, mesh_known{};
        std::set<std::pair<u64, u64>> recorded_pairs, recorded_pairs_found;
        std::set<std::pair<u64, u64>> recorded_pairs_known;
        for (const ProgramTuple& t : recorded_tuples) {
            const bool is_mesh = std::ranges::any_of(t, [&](u64 h) {
                const auto it = shared.inventory_stage.find(h);
                return it != shared.inventory_stage.end() &&
                       (it->second == static_cast<u8>(ShaderWarm::ProgramStage::Mesh) ||
                        it->second == static_cast<u8>(ShaderWarm::ProgramStage::Task));
            });
            const bool known = std::ranges::all_of(
                t, [&](u64 h) { return h == 0 || by_hash.contains(h); });
            const u64 pre = t[3] != 0 ? t[3] : t[1];
            const bool exact = unit_tuples.contains(t);
            const bool pair = pairs.contains({pre, t[5]});
            if (pre != 0 && t[5] != 0) {
                recorded_pairs.emplace(pre, t[5]);
                if (known) {
                    recorded_pairs_known.emplace(pre, t[5]);
                }
                if (pair) {
                    recorded_pairs_found.emplace(pre, t[5]);
                }
            }
            (is_mesh ? mesh_total : plain_total) += 1;
            (is_mesh ? mesh_known : plain_known) += known;
            (is_mesh ? mesh_exact : plain_exact) += exact;
            (is_mesh ? mesh_pair : plain_pair) += pair;
        }
        LOG_INFO(Render_Vulkan,
                 "GRAPHICS PRECOMPILE PAIRING groups={} units={} game_pairs={} | plain "
                 "pipelines={} all_programs_in_game_files={} (vertex,pixel)_in_game_groups={} "
                 "exact_tuple={} | mesh pipelines={} all_programs_in_game_files={} "
                 "(mesh,pixel)_in_game_groups={} exact_tuple={} | distinct recorded pairs={} "
                 "with_known_programs={} found={}",
                 groups.size(), unit_tuples.size(), pairs.size(), plain_total, plain_known,
                 plain_pair, plain_exact, mesh_total, mesh_known, mesh_pair, mesh_exact,
                 recorded_pairs.size(), recorded_pairs_known.size(),
                 recorded_pairs_found.size());
    }
    // EDEN_NX2_PRECOMPILE_MESH_DIAG: where each recorded mesh state could come from in the game
    // files: the registers' words in the program's control section or header, the pass-through
    // header among the programs' first 0x50 bytes.
    if (std::getenv("EDEN_NX2_PRECOMPILE_MESH_DIAG") != nullptr) {
        std::unordered_map<u64, std::vector<u32>> by_header;
        for (u32 i = 0; i < inventory.size(); ++i) {
            const std::vector<u8>& code = inventory[i].code;
            if (code.size() >= sizeof(Shader::ProgramHeader)) {
                by_header[Common::CityHash64(reinterpret_cast<const char*>(code.data()),
                                             sizeof(Shader::ProgramHeader))]
                    .push_back(i);
            }
        }
        std::unordered_map<u32, std::vector<u32>> groups_of;
        for (u32 g = 0; g < groups.size(); ++g) {
            for (const u32 m : groups[g]) {
                groups_of[m].push_back(g);
            }
        }
        const auto find_u32 = [](std::span<const u8> bytes, u32 value) {
            std::string offsets;
            for (size_t o = 0; o + 4 <= bytes.size(); o += 4) {
                u32 v;
                std::memcpy(&v, bytes.data() + o, 4);
                if (v == value) {
                    offsets += fmt::format("{}{:x}", offsets.empty() ? "" : ",", o);
                }
            }
            return offsets.empty() ? std::string{"-"} : offsets;
        };
        const auto hex = [](std::span<const u8> bytes) {
            std::string text;
            for (size_t o = 0; o + 4 <= bytes.size(); o += 4) {
                u32 v;
                std::memcpy(&v, bytes.data() + o, 4);
                text += fmt::format("{}{:08x}", text.empty() ? "" : ".", v);
            }
            return text;
        };
        const auto group_stages = [&](u32 index) {
            std::string text;
            for (const u32 g : groups_of[index]) {
                text += "[";
                for (const u32 m : groups[g]) {
                    text += fmt::format("{}", inventory[m].stage);
                }
                text += "]";
                if (text.size() > 40) {
                    break;
                }
            }
            return text;
        };
        size_t with_state = 0;
        for (const auto& [hash, states] : mesh_states) {
            const u32 index = by_hash.at(hash);
            const InventoryProgram& program = inventory[index];
            ++with_state;
            for (const MeshState& state : states) {
                const u64 header_hash = Common::CityHash64(
                    reinterpret_cast<const char*>(&state.header), sizeof(state.header));
                bool header_zero = true;
                for (size_t b = 0; b < sizeof(state.header); ++b) {
                    header_zero &= reinterpret_cast<const u8*>(&state.header)[b] == 0;
                }
                std::string header_source;
                if (const auto it = by_header.find(header_hash); it != by_header.end()) {
                    for (const u32 other : it->second) {
                        bool same_group = false;
                        for (const u32 g : groups_of[other]) {
                            same_group |= std::ranges::find(groups_of[index], g) !=
                                          groups_of[index].end();
                        }
                        header_source += fmt::format("{}{}{}", header_source.empty() ? "" : ",",
                                                     inventory[other].stage,
                                                     same_group ? "g" : "o");
                        if (header_source.size() > 30) {
                            break;
                        }
                    }
                }
                const std::span<const u8> control{program.control};
                const std::span<const u8> sph =
                    std::span<const u8>{program.code}.first(sizeof(Shader::ProgramHeader));
                LOG_INFO(Render_Vulkan,
                         "MESH DIAG prog={:016x} stage={} states={} regs={:08x},{:08x},{:08x} "
                         "hdr_zero={} hdr_src={} group={} | ctrl={}B a@{} b@{} i@{} | sph a@{} "
                         "b@{} i@{} | ctrl_hex={} | hdr_hex={}",
                         hash, program.stage, states.size(), state.registers[0],
                         state.registers[1], state.registers[2], header_zero,
                         header_source.empty() ? "-" : header_source, group_stages(index),
                         control.size(), find_u32(control, state.registers[0]),
                         find_u32(control, state.registers[1]),
                         find_u32(control, state.registers[2]), find_u32(sph, state.registers[0]),
                         find_u32(sph, state.registers[1]), find_u32(sph, state.registers[2]),
                         hex(control), header_zero ? std::string{"0"} :
                         hex({reinterpret_cast<const u8*>(&state.header), sizeof(state.header)}));
            }
        }
        size_t without = 0;
        for (u32 i = 0; i < inventory.size(); ++i) {
            const InventoryProgram& program = inventory[i];
            if (!program.hashed ||
                program.stage != static_cast<u8>(ShaderWarm::ProgramStage::Mesh) ||
                mesh_states.contains(program.unique_hash)) {
                continue;
            }
            if (++without <= 60) {
                LOG_INFO(Render_Vulkan,
                         "MESH DIAG unrecorded prog={:016x} group={} ctrl={}B ctrl_hex={}",
                         program.unique_hash, group_stages(i), program.control.size(),
                         hex(program.control));
            }
        }
        LOG_INFO(Render_Vulkan, "MESH DIAG mesh programs with recorded state={} without={}",
                 with_state, without);
        std::set<u32> file_inits;
        for (const InventoryProgram& program : inventory) {
            if (program.hashed && program.stage == static_cast<u8>(ShaderWarm::ProgramStage::Task)) {
                if (const auto init = MeshInitRegisterFromControl(program.control)) {
                    file_inits.insert(*init);
                }
            }
        }
        std::string inits_text;
        for (const u32 init : file_inits) {
            inits_text += fmt::format(" {:08x}", init);
        }
        std::array<size_t, 6> check{}; // task pairs: n, exact; mesh-only: n, a+b, init in set
        for (const auto& [task, mesh, registers] : recorded_mesh_pairs) {
            const auto mesh_it = by_hash.find(mesh);
            const auto ab = mesh_it != by_hash.end()
                                ? MeshShaderRegistersFromControl(inventory[mesh_it->second].control)
                                : std::nullopt;
            if (task != 0) {
                const auto task_it = by_hash.find(task);
                const auto init = task_it != by_hash.end()
                                      ? MeshInitRegisterFromControl(
                                            inventory[task_it->second].control)
                                      : std::nullopt;
                ++check[0];
                check[1] += ab && init && (*ab)[0] == registers[0] && (*ab)[1] == registers[1] &&
                                    *init == registers[2]
                                ? 1
                                : 0;
            } else {
                ++check[2];
                check[3] += ab && (*ab)[0] == registers[0] && (*ab)[1] == registers[1] ? 1 : 0;
                check[4] += file_inits.contains(registers[2]) ? 1 : 0;
            }
        }
        LOG_INFO(Render_Vulkan,
                 "MESH DIAG derivation: task+mesh pairs {} of {} exact | mesh-only pairs: shader "
                 "a+b {} of {}, init among the game files' task inits {} of {} | task inits in "
                 "the game files:{}",
                 check[1], check[0], check[3], check[2], check[4], check[2], inits_text);
        for (const auto& [task, mesh, registers] : recorded_mesh_pairs) {
            const auto task_it = by_hash.find(task);
            const auto mesh_it = by_hash.find(mesh);
            LOG_INFO(Render_Vulkan,
                     "MESH DIAG pair task={:016x} mesh={:016x} regs={:08x},{:08x},{:08x} | "
                     "task_ctrl={} | mesh_ctrl={}",
                     task, mesh, registers[0], registers[1], registers[2],
                     task_it != by_hash.end() ? hex(inventory[task_it->second].control)
                                              : std::string{"-"},
                     mesh_it != by_hash.end() ? hex(inventory[mesh_it->second].control)
                                              : std::string{"-"});
        }
    }
    if (std::getenv("EDEN_NX2_PRECOMPILE_PAIRING_ONLY") != nullptr) {
        return;
    }

    // EDEN_NX2_PRECOMPILE_MESH_STATES=files: every task program's init register in the game files
    std::set<u32> file_task_inits;
    if (mesh_states_from_files) {
        for (const InventoryProgram& program : inventory) {
            if (program.hashed && program.stage == static_cast<u8>(ShaderWarm::ProgramStage::Task)) {
                if (const auto init = MeshInitRegisterFromControl(program.control)) {
                    file_task_inits.insert(*init);
                }
            }
        }
    }
    // Expanded units: mesh units once per recorded mesh state of their mesh program.
    struct Unit {
        ProgramTuple programs{}; ///< Game-file hashes per slot
        bool mesh{};
        bool has_task{};
        MeshState state{};
    };
    std::vector<Unit> units;
    size_t mesh_units_without_state{};
    for (const ProgramTuple& t : unit_tuples) {
        shared.units.insert(t);
        const u8 first_stage = inventory[by_hash.at(t[1])].stage;
        const bool mesh = first_stage == static_cast<u8>(ShaderWarm::ProgramStage::Mesh) ||
                          first_stage == static_cast<u8>(ShaderWarm::ProgramStage::Task);
        if (!mesh) {
            units.push_back({.programs = t});
            continue;
        }
        const bool has_task = t[3] != 0;
        const u64 mesh_hash = has_task ? t[3] : t[1];
        std::set<MeshState> file_states;
        if (mesh_states_from_files) {
            const auto ab =
                MeshShaderRegistersFromControl(inventory[by_hash.at(mesh_hash)].control);
            const auto task_init =
                has_task ? MeshInitRegisterFromControl(inventory[by_hash.at(t[1])].control)
                         : std::nullopt;
            if (ab && (!has_task || task_init)) {
                // Without a task program the init register is whatever an earlier task
                // pipeline left: each task program's value in the game files.
                for (const u32 init : has_task ? std::set<u32>{*task_init} : file_task_inits) {
                    MeshState state;
                    state.registers = {(*ab)[0], (*ab)[1], init};
                    file_states.insert(state);
                }
            }
        }
        const auto it = mesh_states.find(mesh_hash);
        const std::set<MeshState>* const states =
            mesh_states_from_files ? (file_states.empty() ? nullptr : &file_states)
            : it != mesh_states.end() ? &it->second
                                      : nullptr;
        if (states == nullptr || (has_task ? !mesh_task_template : !mesh_only_template)) {
            ++mesh_units_without_state;
            shared.mesh_without_state.insert(mesh_hash);
            continue;
        }
        for (const MeshState& state : *states) {
            units.push_back({.programs = t, .mesh = true, .has_task = has_task, .state = state});
        }
    }
    // Priority, for the driver cache budget: units the records (the route's own pipelines) use
    // as they are first, then units with a recorded pixel program and pre-rasterization program,
    // then units with one recorded program, then the rest. A cut by the budget drops the last.
    std::array<size_t, 4> rank_units{};
    {
        const std::set<ProgramTuple> recorded_exact(recorded_tuples.begin(),
                                                    recorded_tuples.end());
        std::unordered_set<u64> recorded_pixel, recorded_pre;
        for (const ProgramTuple& t : recorded_tuples) {
            for (size_t slot = 0; slot < t.size(); ++slot) {
                if (t[slot] != 0) {
                    (slot == 5 ? recorded_pixel : recorded_pre).insert(t[slot]);
                }
            }
        }
        const auto rank = [&](const Unit& unit) -> size_t {
            if (recorded_exact.contains(unit.programs)) {
                return 0;
            }
            bool pre = false;
            for (size_t slot = 0; slot < 5; ++slot) {
                pre |= unit.programs[slot] != 0 && recorded_pre.contains(unit.programs[slot]);
            }
            const bool pixel = recorded_pixel.contains(unit.programs[5]);
            return pre && pixel ? 1 : pre || pixel ? 2 : 3;
        };
        std::vector<std::pair<size_t, Unit>> ranked;
        ranked.reserve(units.size());
        for (const Unit& unit : units) {
            const size_t r = rank(unit);
            ++rank_units[r];
            ranked.emplace_back(r, unit);
        }
        std::ranges::stable_sort(ranked, {}, &std::pair<size_t, Unit>::first);
        for (size_t i = 0; i < units.size(); ++i) {
            units[i] = ranked[i].second;
        }
        LOG_INFO(Render_Vulkan,
                 "GRAPHICS PRECOMPILE priority: units recorded as they are {}, recorded pre and "
                 "pixel programs {}, one recorded program {}, other {}",
                 rank_units[0], rank_units[1], rank_units[2], rank_units[3]);
    }
    if (mesh_states_from_files) {
        LOG_INFO(Render_Vulkan,
                 "GRAPHICS PRECOMPILE mesh states from the game files: {} task inits, {} mesh "
                 "units (records would give {} mesh programs a state)",
                 file_task_inits.size(),
                 std::ranges::count_if(units, [](const Unit& unit) { return unit.mesh; }),
                 mesh_states.size());
    }

    // Lowered code per inventory program, shared by its units
    struct Lowered {
        std::vector<u64> code;
        u32 texture_bound{~0U};
        std::string error;
    };
    std::mutex lowered_mutex;
    std::unordered_map<u32, std::shared_ptr<const Lowered>> lowered_cache;
    const auto lower = [&](u32 index) -> std::shared_ptr<const Lowered> {
        {
            std::scoped_lock lock{lowered_mutex};
            if (const auto it = lowered_cache.find(index); it != lowered_cache.end()) {
                return it->second;
            }
        }
        auto result = std::make_shared<Lowered>();
        ShaderWarm::GraphicsProgramHashes hashes;
        try {
            if (auto error = ShaderWarm::LowerGraphicsProgram(
                    inventory[index].code, false, 0, hashes, &result->code,
                    &result->texture_bound)) {
                result->error = *error;
            }
        } catch (const std::exception& e) {
            result->error = e.what();
        }
        std::scoped_lock lock{lowered_mutex};
        return lowered_cache.emplace(index, std::move(result)).first->second;
    };
    static const VideoCommon::GuessMissing guess{};

    struct Totals {
        size_t translations{};
        size_t translate_failed{};
        size_t skipped_all_seen{};
        size_t builds{};
        size_t build_failed{};
        size_t pre_libraries{};
        size_t fragment_libraries{};
        size_t pre_layout_only{}; ///< Pre-rasterization libraries built for a new layout alone
        double driver_ms{};
        std::array<size_t, 5> variant_new{};
        std::map<std::string, size_t> errors;
        std::vector<double> build_ms;
    } totals;
    std::atomic<size_t> next{};
    std::atomic<size_t> done{};
    const size_t thread_count =
        std::clamp<size_t>(std::thread::hardware_concurrency(), 3, 64) - 2;
    const auto work_begin = std::chrono::steady_clock::now();
    LOG_INFO(Render_Vulkan, "GRAPHICS PRECOMPILE units={} threads={}", units.size(), thread_count);
    if (phases_env != nullptr) {
        LOG_INFO(Render_Vulkan, "GRAPHICS PRECOMPILE DRIVER CACHE before:{}",
                 DriverCacheFiles::Text(DriverCacheFiles::Scan()));
    }
    // EDEN_NX2_STAGE_STORE=write: every vertex + pixel unit's reads, programs and emitted
    // variants, for draws of pipelines no record has (PipelineCache::CreateStoredGraphicsPipeline)
    std::unique_ptr<StageStore::Store> stage_writer;
    if (StageStore::GetMode() == StageStore::Mode::Write) {
        stage_writer = std::make_unique<StageStore::Store>();
        if (!stage_writer->OpenForWrite(
                dir / "graphics-stages.bin",
                StageStoreStamp(device.GetDriverVersion(), device.GetDeviceID(),
                                ProfileHash(profile)))) {
            LOG_WARNING(Render_Vulkan, "STAGE STORE: {} can't be written",
                        Common::FS::PathToUTF8String(dir / "graphics-stages.bin"));
            stage_writer.reset();
        }
    }
    // Driver cache budget (DriverCacheFiles::Budget): the precompile stops before the driver
    // would wrap its file or prune its folder
    const DriverCacheFiles::Budget budget = DriverCacheFiles::Budget::Start();
    std::atomic<bool> budget_full{};
    std::atomic<size_t> budget_stop_item{~size_t{0}};
    std::atomic<u64> budget_left_hint{~0ULL};
    if (budget.enabled) {
        LOG_INFO(Render_Vulkan,
                 "GRAPHICS PRECOMPILE DRIVER BUDGET start: folder {} MiB of {} MiB -> {} MiB may "
                 "be added; a grown cache file stops at {} MiB",
                 budget.folder_before >> 20, budget.folder_limit >> 20,
                 budget.FolderSpace() >> 20, budget.file_limit >> 20);
    }
    // Next check: every 64 units, and every 8 once less than 256 MiB is left
    const auto budget_check = [&](size_t item) {
        if (!budget.enabled || budget_full) {
            return;
        }
        const char* limited_by = "";
        u64 left = 0;
        const bool exhausted = budget.Exhausted(&limited_by, &left);
        budget_left_hint.store(left, std::memory_order_relaxed);
        if (exhausted) {
            bool expected = false;
            if (budget_full.compare_exchange_strong(expected, true)) {
                budget_stop_item = item;
                LOG_WARNING(Render_Vulkan,
                            "GRAPHICS PRECOMPILE DRIVER BUDGET reached at unit {} of {} ({} MiB "
                            "left, limited by the {}): the remaining units are not precompiled, "
                            "so the driver neither wraps its cache file nor prunes its folder; "
                            "the precompile is not marked done",
                            item, units.size(), left >> 20, limited_by);
                // The background whole-pipeline replacements would add to it as well
                DriverCacheFiles::LowHeadroomFlag() = true;
            }
        }
    };
    // EDEN_NX2_STAGE_STORE=write: the recorded vertex + pixel pipelines first, read as the game
    // drew them, with their own fixed state and the canonical variants the units store. The
    // store tries a pair's read sets in the order written, so a draw like a recorded one finds
    // the recorded reads before the units' guesses.
    if (stage_writer && !stop.stop_requested()) {
        const auto records_begin = std::chrono::steady_clock::now();
        std::atomic<size_t> next_record{};
        std::atomic<size_t> record_entries{};
        std::atomic<size_t> record_failed{};
        {
            std::vector<std::jthread> workers;
            for (size_t t = 0; t < thread_count; ++t) {
                workers.emplace_back([&] {
                    for (size_t item = next_record++;
                         item < storable_records.size() && !stop.stop_requested();
                         item = next_record++) {
                        const auto& [record, record_key] = storable_records[item];
                        std::vector<FileEnvironment> envs;
                        try {
                            ReadGraphicsEnvs(record->payload, envs);
                        } catch (const std::exception&) {
                            ++record_failed;
                            continue;
                        }
                        if (envs.size() != 2) {
                            ++record_failed;
                            continue;
                        }
                        StageStore::RecordingEnvironment vertex_recorder{envs[0]};
                        StageStore::RecordingEnvironment pixel_recorder{envs[1]};
                        boost::container::static_vector<Shader::Environment*,
                                                        Maxwell::MaxShaderProgram>
                            env_ptrs;
                        env_ptrs.push_back(&vertex_recorder);
                        env_ptrs.push_back(&pixel_recorder);
                        StageStore::Entry entry;
                        // -1: the record's own state; then the canonical variants
                        for (int variant = -1; variant < 5; ++variant) {
                            if (variant >= 0 &&
                                !compile_variants.contains(static_cast<u32>(variant))) {
                                continue;
                            }
                            PrecompileCapture capture;
                            capture.canonical = variant >= 0;
                            capture.infer_attributes = variant == 1 || variant == 4;
                            capture.early_z = variant == 2;
                            capture.point_size = variant == 3;
                            capture.convert_depth = variant == 4;
                            StageStore::Capture stage_capture;
                            std::unique_ptr<GraphicsPipeline> pipeline;
                            try {
                                ShaderPools pools;
                                t_precompile = &capture;
                                t_stage_capture = &stage_capture;
                                SCOPE_EXIT {
                                    t_precompile = nullptr;
                                    t_stage_capture = nullptr;
                                };
                                pipeline = CreateGraphicsPipeline(pools, record_key,
                                                                  MakeSpan(env_ptrs), nullptr,
                                                                  false);
                            } catch (const std::exception&) {
                            }
                            if (!pipeline || !stage_capture.has_skeletons ||
                                !stage_capture.emitted[0] || !stage_capture.emitted[1]) {
                                continue;
                            }
                            if (entry.variants.empty()) {
                                entry.skeletons = std::move(stage_capture.skeletons);
                            }
                            const bool known = std::ranges::any_of(
                                entry.variants, [&](const StageStore::Variant& v) {
                                    return v.runtime_info == stage_capture.variant.runtime_info;
                                });
                            if (!known) {
                                entry.variants.push_back(std::move(stage_capture.variant));
                            }
                        }
                        if (entry.variants.empty()) {
                            ++record_failed;
                            continue;
                        }
                        entry.vertex = record_key.unique_hashes[1];
                        entry.pixel = record_key.unique_hashes[5];
                        entry.reads[0] = vertex_recorder.Log();
                        entry.reads[1] = pixel_recorder.Log();
                        stage_writer->Append(entry);
                        ++record_entries;
                    }
                });
            }
        } // joins
        LOG_INFO(Render_Vulkan,
                 "STAGE STORE records: {} of {} recorded vertex + pixel pipelines stored ({} "
                 "failed), {:.1f} s; the units' guessed read sets follow",
                 record_entries.load(), storable_records.size(), record_failed.load(),
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - records_begin)
                     .count());
    }
    for (size_t phase = 0; phase < phases.size() && !stop.stop_requested() && !budget_full;
         ++phase) {
        const PrecompileClassSet& phase_classes = phases[phase];
        // "<classes>@<MiB>" (padding): stop the phase once the driver cache grew by that much
        const u64 phase_cap =
            phase < phase_caps_mib.size() ? phase_caps_mib[phase] << 20 : 0;
        const auto cache_bytes = [] {
            // File sizes only (64 MiB steps), cheap enough to poll
            u64 total = 0;
            std::error_code size_ec;
            for (const auto& entry :
                 std::filesystem::directory_iterator(DriverCacheFiles::Directory(), size_ec)) {
                total += entry.path().extension() == ".parc" ? entry.file_size(size_ec) : 0;
            }
            return total;
        };
        const u64 phase_cache_before = phase_cap != 0 ? cache_bytes() : 0;
        std::atomic<bool> phase_full{};
        const auto phase_begin = std::chrono::steady_clock::now();
        const size_t builds_before = totals.builds;
        const double driver_before = totals.driver_ms;
        next = 0;
        done = 0;
        std::vector<std::jthread> threads;
        for (size_t t = 0; t < thread_count; ++t) {
            threads.emplace_back([&] {
                Totals local;
                const auto fail_unit = [&](const Unit& unit, const std::string& error) {
                    ++local.translate_failed;
                    ++local.errors[error.substr(0, 100)];
                    std::scoped_lock lock{shared.mutex};
                    for (const u64 h : unit.programs) {
                        if (h != 0) {
                            shared.failed_programs.emplace(h, error);
                        }
                    }
                };
                // EDEN_NX2_STAGE_STORE=write: past the driver budget the first phase still
                // translates every unit for the store (disk, not driver cache); it builds nothing
                const bool store_past_budget = stage_writer != nullptr && phase == 0;
                for (size_t item = next++; item < units.size() && !stop.stop_requested() &&
                                           !phase_full && (!budget_full || store_past_budget);
                     item = next++) {
                    if (budget.enabled && !budget_full &&
                        item % (budget_left_hint.load(std::memory_order_relaxed) < (256ULL << 20)
                                    ? 8
                                    : 64) ==
                            0) {
                        budget_check(item);
                        if (budget_full && !store_past_budget) {
                            break;
                        }
                    }
                    if (phase_cap != 0 && item % 64 == 0) {
                        if (cache_bytes() - phase_cache_before >= phase_cap) {
                            phase_full = true;
                            break;
                        }
                    }
                    const Unit& unit = units[item];
                    GraphicsPipelineCacheKey key = !unit.mesh       ? plain_template
                                                   : unit.has_task ? *mesh_task_template
                                                                   : *mesh_only_template;
                    key.unique_hashes = {};
                    std::vector<FileEnvironment> envs;
                    envs.reserve(Maxwell::MaxShaderProgram);
                    std::string error;
                    const u64 mesh_state_hash =
                        unit.mesh ? RecordedMeshStateHash(unit.state.registers, unit.state.header,
                                                          true)
                                  : 0;
                    for (size_t slot = 0; slot < Maxwell::MaxShaderProgram && error.empty();
                         ++slot) {
                        const u64 h = unit.programs[slot];
                        if (h == 0) {
                            continue;
                        }
                        const u32 index = by_hash.at(h);
                        const InventoryProgram& program = inventory[index];
                        const auto lowered = lower(index);
                        if (!lowered->error.empty()) {
                            error = "lowering: " + lowered->error;
                            break;
                        }
                        Shader::Stage stage{};
                        switch (static_cast<ShaderWarm::ProgramStage>(program.stage)) {
                        case ShaderWarm::ProgramStage::Vertex:
                            stage = Shader::Stage::VertexB;
                            break;
                        case ShaderWarm::ProgramStage::Fragment:
                            stage = Shader::Stage::Fragment;
                            break;
                        case ShaderWarm::ProgramStage::Task:
                            stage = Shader::Stage::Task;
                            break;
                        case ShaderWarm::ProgramStage::Mesh:
                            stage = Shader::Stage::Mesh;
                            break;
                        default:
                            error = "unsupported stage";
                            break;
                        }
                        if (!error.empty()) {
                            break;
                        }
                        Shader::ProgramHeader sph;
                        std::memcpy(&sph, program.code.data(), sizeof(sph));
                        const auto tail = std::span<const u8>{program.code}.last(
                            (std::min<size_t>)(program.code.size(), 0x100));
                        FileEnvironment& env = envs.emplace_back();
                        env.InitGameFileProgram(
                            lowered->code, stage, sph,
                            lowered->texture_bound != ~0U ? lowered->texture_bound
                                                          : texture_bound_default,
                            start_by_stage[static_cast<u32>(stage) & 15], viewport_default,
                            unit.state.registers, unit.state.header, tail, &guess);
                        if (const auto answers = recorded_answers.find(h);
                            answers != recorded_answers.end()) {
                            env.AdoptAnswers(answers->second);
                        }
                        key.unique_hashes[slot] =
                            (stage == Shader::Stage::Task || stage == Shader::Stage::Mesh)
                                ? h ^ mesh_state_hash
                                : h;
                    }
                    if (!error.empty()) {
                        fail_unit(unit, error);
                        ++done;
                        continue;
                    }
                    boost::container::static_vector<Shader::Environment*,
                                                    Maxwell::MaxShaderProgram>
                        env_ptrs;
                    for (auto& env : envs) {
                        env_ptrs.push_back(&env);
                    }
                    // Stage store: the programs answer through recorders, which keep the reads
                    const bool store_unit = stage_writer && phase == 0 && IsStorablePair(key);
                    std::vector<std::unique_ptr<StageStore::RecordingEnvironment>> recorders;
                    StageStore::Entry store_entry;
                    if (store_unit) {
                        env_ptrs.clear();
                        for (auto& env : envs) {
                            env_ptrs.push_back(
                                recorders
                                    .emplace_back(
                                        std::make_unique<StageStore::RecordingEnvironment>(env))
                                    .get());
                        }
                    }
                    const bool has_vertex = !unit.mesh;
                    for (u32 variant = 0; variant < 5; ++variant) {
                        const bool compile = compile_variants.contains(variant);
                        if (!compile && !variant_stats) {
                            continue;
                        }
                        if ((variant == 1 || variant == 3) && !has_vertex) {
                            continue;
                        }
                        PrecompileCapture capture;
                        capture.canonical = true;
                        capture.infer_attributes = variant == 1;
                        capture.early_z = variant == 2;
                        capture.point_size = variant == 3;
                        // Variant 4: inferred attributes and the depth converted from -1..1
                        capture.infer_attributes |= variant == 4;
                        capture.convert_depth = variant == 4;
                        std::unique_ptr<GraphicsPipeline> pipeline;
                        std::string translate_error;
                        StageStore::Capture stage_capture;
                        try {
                            ShaderPools pools;
                            t_precompile = &capture;
                            t_stage_capture = store_unit ? &stage_capture : nullptr;
                            SCOPE_EXIT {
                                t_precompile = nullptr;
                                t_stage_capture = nullptr;
                            };
                            pipeline = CreateGraphicsPipeline(pools, key, MakeSpan(env_ptrs),
                                                              nullptr, false);
                        } catch (const std::exception& e) {
                            translate_error = e.what();
                        }
                        if (pipeline && stage_capture.has_skeletons &&
                            stage_capture.emitted[0] && stage_capture.emitted[1]) {
                            if (store_entry.variants.empty()) {
                                store_entry.skeletons = std::move(stage_capture.skeletons);
                            }
                            const bool known = std::ranges::any_of(
                                store_entry.variants, [&](const StageStore::Variant& v) {
                                    return v.runtime_info == stage_capture.variant.runtime_info;
                                });
                            if (!known) {
                                store_entry.variants.push_back(std::move(stage_capture.variant));
                            }
                        }
                        ++local.translations;
                        if (!pipeline) {
                            if (variant == 0) {
                                fail_unit(unit, translate_error.empty()
                                                    ? std::string{"no pipeline (see log)"}
                                                    : translate_error);
                            }
                            continue;
                        }
                        bool pre_new = false;
                        bool fragment_new = false;
                        u8 pre_class = ClassNone;
                        u8 fragment_class = ClassNone;
                        {
                            std::scoped_lock lock{shared.mutex};
                            u64 pre_set = 0;
                            for (size_t slot = 1; slot < Maxwell::MaxShaderProgram; ++slot) {
                                const u64 h = capture.spirv[slot];
                                if (h == 0) {
                                    continue;
                                }
                                if (slot != 5) {
                                    pre_set = pre_set * 0x9e3779b97f4a7c15ULL + h;
                                }
                                shared.variant_spirv[variant].insert(h);
                            }
                            if (compile && !dry && !budget_full) {
                                // Classify each library the first time it is met, as an
                                // unfiltered precompile would build it; build it when its class
                                // is in this phase and it was not built yet.
                                const u64 layout =
                                    pre_layout ? reinterpret_cast<u64>(
                                                     pipeline->PipelineLayoutHandle())
                                               : 0;
                                const u64 pre_key =
                                    (pre_set ^ (layout * 0xff51afd7ed558ccdULL)) ^ 1;
                                const u64 fragment_key = capture.spirv[5] ^ 2;
                                bool spirv_pre_new = false;
                                bool spirv_fragment_new = false;
                                for (size_t slot = 1; slot < Maxwell::MaxShaderProgram;
                                     ++slot) {
                                    const u64 h = capture.spirv[slot];
                                    if (h != 0 && shared.seen_spirv.insert(h).second) {
                                        (slot == 5 ? spirv_fragment_new : spirv_pre_new) = true;
                                        ++local.variant_new[variant];
                                    }
                                }
                                if (pre_set != 0) {
                                    auto [it, fresh] =
                                        shared.library_class.try_emplace(pre_key, ClassNone);
                                    if (fresh) {
                                        const bool layout_new =
                                            pre_layout &&
                                            shared.pre_layout
                                                .insert(pre_set ^
                                                        (layout * 0xff51afd7ed558ccdULL))
                                                .second;
                                        it->second = static_cast<u8>(
                                            spirv_pre_new
                                                ? (unit.mesh ? ClassM : ClassV0 + variant)
                                            : layout_new ? (unit.mesh ? ClassML : ClassVL)
                                                         : ClassNone);
                                    }
                                    pre_class = it->second;
                                }
                                if (capture.spirv[5] != 0) {
                                    auto [it, fresh] =
                                        shared.library_class.try_emplace(fragment_key, ClassNone);
                                    if (fresh) {
                                        it->second = static_cast<u8>(
                                            spirv_fragment_new
                                                ? (unit.mesh ? ClassFM : ClassF0 + variant)
                                                : ClassNone);
                                    }
                                    fragment_class = it->second;
                                }
                                pre_new = pre_class != ClassNone &&
                                          phase_classes.test(pre_class) &&
                                          shared.library_built.insert(pre_key).second;
                                fragment_new = fragment_class != ClassNone &&
                                               phase_classes.test(fragment_class) &&
                                               shared.library_built.insert(fragment_key).second;
                                for (size_t slot = 1; slot < Maxwell::MaxShaderProgram;
                                     ++slot) {
                                    const u64 h = capture.spirv[slot];
                                    if (h != 0 && (slot == 5 ? fragment_new : pre_new)) {
                                        shared.compiled.insert(h);
                                    }
                                }
                                if (pre_new &&
                                    (pre_class == ClassVL || pre_class == ClassML)) {
                                    ++local.pre_layout_only;
                                }
                            }
                        }
                        if (!pre_new && !fragment_new) {
                            local.skipped_all_seen += compile ? 1 : 0;
                            continue;
                        }
                        PrecompileBuild::Override o;
                        o.mode = gpl ? PrecompileBuild::Mode::Libraries
                                     : PrecompileBuild::Mode::Full;
                        o.build_pre_raster = pre_new;
                        o.build_fragment = fragment_new;
                        o.retain_lto = retain_lto;
                        o.cache = app_cache ? *app_cache : VK_NULL_HANDLE;
                        PrecompileBuild::t_override = &o;
                        try {
                            pipeline->Build();
                        } catch (const std::exception&) {
                        }
                        PrecompileBuild::t_override = nullptr;
                        ++local.builds;
                        if (!o.ran || o.ms < 0.0) {
                            ++local.build_failed;
                        } else {
                            local.driver_ms += o.ms;
                            local.build_ms.push_back(o.ms);
                            local.pre_libraries += gpl && pre_new ? 1 : 0;
                            local.fragment_libraries += gpl && fragment_new ? 1 : 0;
                        }
                        if (PreRasterLog::Enabled()) {
                            LOG_INFO(Render_Vulkan,
                                     "PRECOMPILE LIBCLASS phase={} v={} mesh={} pre={} frag={} "
                                     "spv={:016x},{:016x},{:016x},{:016x} layout={:016x} "
                                     "fprog={:016x} ms={:.2f} fctx={}",
                                     phase, variant, unit.mesh,
                                     pre_new ? PrecompileClassNames[pre_class] : "-",
                                     fragment_new ? PrecompileClassNames[fragment_class] : "-",
                                     capture.spirv[1], capture.spirv[3], capture.spirv[4],
                                     capture.spirv[5],
                                     PreRasterLog::Content(
                                         reinterpret_cast<u64>(pipeline->PipelineLayoutHandle())),
                                     unit.programs[5], o.ms,
                                     fragment_new ? capture.fragment_context : std::string{"-"});
                        }
                    }
                    if (store_unit && !store_entry.variants.empty()) {
                        store_entry.vertex = key.unique_hashes[1];
                        store_entry.pixel = key.unique_hashes[5];
                        store_entry.reads[0] = recorders[0]->Log();
                        store_entry.reads[1] = recorders[1]->Log();
                        stage_writer->Append(store_entry);
                    }
                    const size_t finished = ++done;
                    if (finished % 2000 == 0) {
                        LOG_INFO(Render_Vulkan,
                                 "GRAPHICS PRECOMPILE progress {}/{} units, {:.1f} s", finished,
                                 units.size(),
                                 std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                                               work_begin)
                                     .count());
                    }
                }
                std::scoped_lock lock{shared.mutex};
                totals.translations += local.translations;
                totals.translate_failed += local.translate_failed;
                totals.skipped_all_seen += local.skipped_all_seen;
                totals.builds += local.builds;
                totals.build_failed += local.build_failed;
                totals.pre_libraries += local.pre_libraries;
                totals.fragment_libraries += local.fragment_libraries;
                totals.pre_layout_only += local.pre_layout_only;
                totals.driver_ms += local.driver_ms;
                for (size_t v = 0; v < 5; ++v) {
                    totals.variant_new[v] += local.variant_new[v];
                }
                for (const auto& [error, count] : local.errors) {
                    totals.errors[error] += count;
                }
                totals.build_ms.insert(totals.build_ms.end(), local.build_ms.begin(),
                                       local.build_ms.end());
            });
        }
        threads.clear(); // joins
        if (stage_writer && phase == 0) {
            // Every unit was translated in the first phase
            stage_writer->Finish();
        }
        if (phases_env != nullptr) {
            LOG_INFO(Render_Vulkan,
                     "GRAPHICS PRECOMPILE PHASE {} classes={} cap_mib={}{} builds={} "
                     "driver_ms_sum={:.1f}s wall={:.1f}s | DRIVER CACHE after:{}",
                     phase, PrecompileClassText(phase_classes), phase_cap >> 20,
                     phase_full ? " (cap reached)" : "", totals.builds - builds_before,
                     (totals.driver_ms - driver_before) / 1000.0, seconds_since(phase_begin),
                     DriverCacheFiles::Text(DriverCacheFiles::Scan()));
        }
    }
    shared.ran = true;
    if (!dry) {
        std::array<size_t, NumPrecompileClasses> classified{};
        std::array<size_t, NumPrecompileClasses> built{};
        for (const auto& [key, cls] : shared.library_class) {
            ++classified[cls];
            built[cls] += shared.library_built.contains(key) ? 1 : 0;
        }
        std::string text;
        for (u8 c = 1; c < NumPrecompileClasses; ++c) {
            if (classified[c] != 0) {
                text += fmt::format(" {}={}/{}", PrecompileClassNames[c], built[c], classified[c]);
            }
        }
        LOG_INFO(Render_Vulkan, "GRAPHICS PRECOMPILE CLASSES built/met:{} | none={}", text,
                 classified[ClassNone]);
    }
    const double work_seconds = seconds_since(work_begin);
    if (dry) {
        LOG_INFO(Render_Vulkan,
                 "GRAPHICS PRECOMPILE LABEL DONE units={} translations={} translate_failed={} "
                 "{:.1f} s",
                 units.size(), totals.translations, totals.translate_failed, work_seconds);
        return;
    }
    SaveMeasurementPipelineCache(app_cache, app_cache_out);
    std::vector<std::pair<size_t, std::string>> errors;
    for (const auto& [error, count] : totals.errors) {
        errors.emplace_back(count, error);
    }
    std::ranges::sort(errors, std::greater{});
    for (size_t i = 0; i < (std::min<size_t>)(errors.size(), 20); ++i) {
        LOG_INFO(Render_Vulkan, "GRAPHICS PRECOMPILE ERROR count={} {}", errors[i].first,
                 errors[i].second);
    }
    std::string variant_counts;
    for (size_t v = 0; v < 5; ++v) {
        variant_counts += fmt::format(" {}:distinct={}/new_compiled={}", PrecompileVariantNames[v],
                                      shared.variant_spirv[v].size(), totals.variant_new[v]);
    }
    if (budget.enabled) {
        const char* limited_by = "";
        u64 grown = 0;
        const u64 left = budget.Left(&limited_by, &grown);
        const size_t stop_item = budget_stop_item.load();
        LOG_INFO(Render_Vulkan,
                 "GRAPHICS PRECOMPILE DRIVER BUDGET end: {} | grown {} MiB, {} MiB left (limited "
                 "by the {}) | units by priority: recorded {}, pre and pixel {}, one program {}, "
                 "other {}",
                 budget_full ? fmt::format("stopped at unit {} of {}", stop_item, units.size())
                             : std::string{"every unit fitted"},
                 grown >> 20, left >> 20, limited_by, rank_units[0], rank_units[1],
                 rank_units[2], rank_units[3]);
    }
    if (DriverCacheFiles::Redirected() && totals.builds != 0 && DriverCacheFiles::Scan().empty()) {
        LOG_WARNING(Render_Vulkan,
                    "DRIVER CACHE: {} builds but no cache file in {}: the driver ignored "
                    "AMD_VK_PIPELINE_CACHE_PATH (EDEN_NX2_DRIVER_CACHE_DIR)",
                    totals.builds,
                    Common::FS::PathToUTF8String(DriverCacheFiles::Directory()));
    }
    LOG_INFO(Render_Vulkan,
             "GRAPHICS PRECOMPILE DONE{} mode={} units={} (mesh units without recorded state {}) "
             "translations={} translate_failed={} builds={} build_failed={} skipped_all_seen={} "
             "pre_libs={} (for a new layout alone {}) frag_libs={} compiled_spirv={} |{} | "
             "build ms {} | "
             "driver_ms_sum={:.1f}s threads={} inventory={:.1f}s work={:.1f}s total={:.1f}s",
             stop.stop_requested() ? " (stopped)" : "", gpl ? "gpl" : "full", units.size(),
             mesh_units_without_state, totals.translations, totals.translate_failed,
             totals.builds, totals.build_failed, totals.skipped_all_seen, totals.pre_libraries,
             totals.pre_layout_only, totals.fragment_libraries, shared.compiled.size(), variant_counts,
             ShowStats(Summarize(totals.build_ms)), totals.driver_ms / 1000.0, thread_count,
             std::chrono::duration<double>(inventory_done - begin).count(), work_seconds,
             seconds_since(begin));
    if (stop.stop_requested()) {
        return;
    }
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (guard) {
        const auto cache_after = DriverCacheFiles::Scan();
        u64 grown = 0;
        if (const auto f = DriverCacheFiles::Grown(cache_before, cache_after, grown)) {
            const DriverCacheFiles::File* const old = DriverCacheFiles::Find(cache_before, f->name);
            DriverCacheFiles::WriteSidecar(sidecar_path,
                                           {f->name, old ? old->used : 0, f->used, f->size});
            const bool sealed = f->size >= DriverCacheFiles::WrapBytes;
            if (!sealed) {
                DriverCacheFiles::GuardedFile() = f->name;
            }
            const u64 headroom = f->used < DriverCacheFiles::WrapBytes
                                     ? DriverCacheFiles::WrapBytes - f->used
                                     : 0;
            LOG_INFO(Render_Vulkan,
                     "DRIVER CACHE GUARD precompile wrote {} B ({} MiB) into {}: used {} size {} "
                     "-> headroom {} MiB (reserve {} MiB){}",
                     grown, grown >> 20, f->name, f->used, f->size, headroom >> 20,
                     DriverCacheFiles::ReserveBytes() >> 20,
                     sealed ? " | file full (wrapped during the precompile): sealed, later writes "
                              "go to a new _N file from the next process on"
                            : "");
            if (!sealed && headroom < DriverCacheFiles::ReserveBytes()) {
                DriverCacheFiles::LowHeadroomFlag() = true;
            }
        }
    }
    {
        std::ofstream file(hashes_path, std::ios::binary | std::ios::trunc);
        for (const u64 hash : shared.compiled) {
            file.write(reinterpret_cast<const char*>(&hash), sizeof(hash));
        }
    }
    if (budget_full) {
        // Incomplete: the next boot precompiles again (what is in the driver cache adds nothing)
        LOG_WARNING(Render_Vulkan,
                    "GRAPHICS PRECOMPILE not marked done: the driver cache budget stopped it");
        return;
    }
    std::ofstream marker(marker_path, std::ios::binary | std::ios::trunc);
    marker << stamp;
}

namespace {
/// n, median, p90, max, total and the counts over 2 ms and over 50 ms
std::string ShowStatsWide(std::vector<double> values) {
    if (values.empty()) {
        return "n=0";
    }
    std::ranges::sort(values);
    double total = 0.0;
    size_t over_2 = 0;
    size_t over_50 = 0;
    for (const double v : values) {
        total += v;
        over_2 += v > 2.0 ? 1 : 0;
        over_50 += v > 50.0 ? 1 : 0;
    }
    return fmt::format("n={} med={:.3f} p90={:.3f} max={:.2f} total={:.1f}s over2ms={} "
                       "over50ms={}",
                       values.size(), values[values.size() / 2],
                       values[(std::min)(values.size() - 1, values.size() * 9 / 10)],
                       values.back(), total / 1000.0, over_2, over_50);
}

double NsToMs(u64 ns) {
    return static_cast<double>(ns) / 1'000'000.0;
}
} // Anonymous namespace

/// EDEN_NX2_PRECOMPILE_APP_CACHE_OUT / EDEN_NX2_PRECOMPILE_MEASURE_CACHE_IN/_OUT: a VkPipelineCache
/// of the precompile or the measurement, as the driver's raw data in a file of its own.
vk::PipelineCache PipelineCache::MeasurementPipelineCache(const char* path) {
    std::vector<char> data;
    double read_ms = 0.0;
    if (path != nullptr) {
        const auto begin = std::chrono::steady_clock::now();
        std::ifstream file(path, std::ios::binary);
        data.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
        read_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                            begin)
                      .count();
    }
    const auto begin = std::chrono::steady_clock::now();
    vk::PipelineCache cache = device.GetLogical().CreatePipelineCache({
        .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .initialDataSize = data.size(),
        .pInitialData = data.empty() ? nullptr : data.data(),
    });
    LOG_INFO(Render_Vulkan,
             "PRECOMPILE APP CACHE created from {} ({} bytes, file read {:.1f} ms, "
             "vkCreatePipelineCache {:.1f} ms)",
             path ? path : "nothing", data.size(), read_ms,
             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin)
                 .count());
    return cache;
}

void PipelineCache::SaveMeasurementPipelineCache(const vk::PipelineCache& cache,
                                                 const char* path) {
    if (!cache || path == nullptr) {
        return;
    }
    const auto begin = std::chrono::steady_clock::now();
    size_t size = 0;
    VkResult result = cache.Read(&size, nullptr);
    std::vector<char> data(size);
    if (result == VK_SUCCESS && size != 0) {
        result = cache.Read(&size, data.data());
        data.resize(size);
    }
    if (result != VK_SUCCESS && result != VK_INCOMPLETE) {
        LOG_WARNING(Render_Vulkan, "PRECOMPILE APP CACHE not saved: {}", string_VkResult(result));
        return;
    }
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(data.data(), static_cast<std::streamsize>(data.size()));
    LOG_INFO(Render_Vulkan, "PRECOMPILE APP CACHE saved to {}: {} bytes ({}), {:.1f} ms", path,
             data.size(), string_VkResult(result),
             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin)
                 .count());
}

void PipelineCache::PrecompileRecordPipelines(
    u64 title_id, std::span<const VideoCommon::ShaderCacheV2::LogRecord* const> plan,
    std::stop_token stop) {
    namespace CacheV2 = VideoCommon::ShaderCacheV2;
    if (pipeline_binaries == nullptr) {
        LOG_INFO(Render_Vulkan, "PRECOMPILE RECORDS skipped: no VK_KHR_pipeline_binary store");
        return;
    }
    const auto begin = std::chrono::steady_clock::now();
    const auto dir = PrecompileDir(title_id);
    const auto stamp_path = dir / "graphics-records.done";
    const auto keys_path = dir / "graphics-records.keys";
    const std::string stamp = fmt::format(
        "graphics-records v1\nemission={:016x}\ndriver={:08x}\ndevice={:08x}\ncache={}\n"
        "profile={:016x}\n",
        VideoCommon::ShaderWarm::EmissionStamp(), device.GetDriverVersion(), device.GetDeviceID(),
        CACHE_VERSION, ProfileHash(profile));
    std::unordered_set<u64> done;
    if (ReadTextFile(stamp_path) == stamp) {
        std::ifstream file(keys_path, std::ios::binary);
        u64 key;
        while (file.read(reinterpret_cast<char*>(&key), sizeof(key))) {
            done.insert(key);
        }
    }
    struct Job {
        GraphicsPipelineCacheKey key;
        const CacheV2::LogRecord* record;
    };
    std::vector<Job> jobs;
    std::unordered_set<u64> seen;
    size_t already{};
    for (const CacheV2::LogRecord* const record : plan) {
        if (record->kind != CacheV2::RecordKind::Graphics) {
            continue;
        }
        const auto key = PipelineRecordKey<GraphicsPipelineCacheKey>(record->payload);
        if (!key || !KeyFitsDevice(*key) || !seen.insert(key->Hash()).second) {
            continue;
        }
        if (done.contains(GraphicsRecordKey(*key))) {
            ++already;
            continue;
        }
        jobs.push_back({*key, record});
    }
    LOG_INFO(Render_Vulkan, "PRECOMPILE RECORDS start: {} recorded pipelines, {} built before",
             jobs.size(), already);
    if (jobs.empty()) {
        return;
    }
    const CacheV2::DriverBlobCounts before = pipeline_binaries->Counts();
    std::atomic<size_t> next{};
    std::atomic<size_t> compiled{};
    std::atomic<size_t> from_stored{};
    std::atomic<size_t> rejected{};
    std::atomic<size_t> failed{};
    std::atomic<size_t> not_stored{};
    std::mutex built_mutex;
    std::vector<u64> built;
    const size_t thread_count = std::min<size_t>(
        std::clamp<size_t>(std::thread::hardware_concurrency(), 3, 64) - 2, jobs.size());
    // The AMD driver keeps these pipelines in its own cache file as well: the same byte budget
    // as the library precompile (DriverCacheFiles::Budget)
    const DriverCacheFiles::Budget budget = DriverCacheFiles::Budget::Start();
    std::atomic<bool> budget_full{};
    {
        std::vector<std::jthread> threads;
        for (size_t t = 0; t < thread_count; ++t) {
            threads.emplace_back([&] {
                for (size_t item = next++;
                     item < jobs.size() && !stop.stop_requested() && !budget_full;
                     item = next++) {
                    if (budget.enabled && item % 64 == 0) {
                        const char* limited_by = "";
                        u64 left = 0;
                        if (budget.Exhausted(&limited_by, &left)) {
                            if (!budget_full.exchange(true)) {
                                LOG_WARNING(Render_Vulkan,
                                            "PRECOMPILE RECORDS DRIVER BUDGET reached at {} of {} "
                                            "({} MiB left, limited by the {}): the rest are built "
                                            "when drawn",
                                            item, jobs.size(), left >> 20, limited_by);
                            }
                            break;
                        }
                    }
                    const Job& job = jobs[item];
                    std::unique_ptr<GraphicsPipeline> pipeline;
                    try {
                        std::vector<FileEnvironment> envs;
                        ReadGraphicsEnvs(job.record->payload, envs);
                        boost::container::static_vector<Shader::Environment*,
                                                        Maxwell::MaxShaderProgram>
                            env_ptrs;
                        for (auto& env : envs) {
                            env_ptrs.push_back(&env);
                        }
                        ShaderPools pools;
                        pipeline = CreateGraphicsPipeline(pools, job.key, MakeSpan(env_ptrs),
                                                          nullptr, false);
                    } catch (const std::exception&) {
                    }
                    if (!pipeline) {
                        ++failed;
                        continue;
                    }
                    // The session's own whole-pipeline build, through the binary store
                    PrecompileBuild::Override o;
                    o.mode = PrecompileBuild::Mode::Binary;
                    PrecompileBuild::t_override = &o;
                    try {
                        pipeline->Build();
                    } catch (const std::exception&) {
                    }
                    PrecompileBuild::t_override = nullptr;
                    pipeline.reset();
                    if (!o.ran || o.ms < 0.0) {
                        ++failed;
                        continue;
                    }
                    (o.binary_result == 1   ? from_stored
                     : o.binary_result == 2 ? rejected
                                            : compiled)++;
                    // Listed as done only with its binary in the store: one the store didn't
                    // take (session cap, ceiling) is built again at the next boot
                    const u64 record_key = GraphicsRecordKey(job.key);
                    if (!pipeline_binaries->HoldsGraphics(record_key)) {
                        ++not_stored;
                        continue;
                    }
                    std::scoped_lock lock{built_mutex};
                    built.push_back(record_key);
                }
            });
        }
    }
    // Listed for the next boot; a rejected one was compiled again and stored
    {
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        const bool fresh = ReadTextFile(stamp_path) != stamp;
        std::ofstream keys(keys_path, std::ios::binary | (fresh ? std::ios::trunc : std::ios::app));
        keys.write(reinterpret_cast<const char*>(built.data()),
                   static_cast<std::streamsize>(built.size() * sizeof(u64)));
        if (fresh && keys) {
            std::ofstream marker(stamp_path, std::ios::binary | std::ios::trunc);
            marker << stamp;
        }
    }
    const CacheV2::DriverBlobCounts after = pipeline_binaries->Counts();
    const u64 written = after.written - before.written;
    const u64 written_bytes = after.written_bytes - before.written_bytes;
    LOG_INFO(Render_Vulkan,
             "PRECOMPILE RECORDS done: {} pipelines built ({} compiled, {} from stored binaries, "
             "{} stored ones rejected and compiled), {} failed, {} built but not stored (not "
             "listed) | {} binaries stored, {} bytes, {} bytes per pipeline | {:.1f} s on {} "
             "threads",
             built.size(), compiled.load(), from_stored.load(), rejected.load(), failed.load(),
             not_stored.load(),
             written, written_bytes, written != 0 ? written_bytes / written : 0,
             std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count(),
             thread_count);
    pipeline_binaries->LogCounts("after the recorded pipelines");
}

void PipelineCache::MeasureRecordedBuilds(
    std::span<const VideoCommon::ShaderCacheV2::LogRecord* const> plan, std::stop_token stop) {
    namespace CacheV2 = VideoCommon::ShaderCacheV2;
    const char* const limit_text = std::getenv("EDEN_NX2_PRECOMPILE_MEASURE");
    const u64 limit_value = limit_text ? std::strtoull(limit_text, nullptr, 10) : 0;
    const size_t limit = limit_value != 0 ? static_cast<size_t>(limit_value)
                                          : std::numeric_limits<size_t>::max();
    // EDEN_NX2_PRECOMPILE_MEASURE_MODE: full (default, a whole pipeline), fastlink (four GPL
    // libraries and a fast link) or binary (the session's pipeline binary path).
    const char* const mode_env = std::getenv("EDEN_NX2_PRECOMPILE_MEASURE_MODE");
    const std::string mode_name = mode_env ? mode_env : "full";
    const PrecompileBuild::Mode mode = mode_name == "fastlink" ? PrecompileBuild::Mode::FastLink
                                       : mode_name == "binary" ? PrecompileBuild::Mode::Binary
                                                               : PrecompileBuild::Mode::Measure;
    // EDEN_NX2_PRECOMPILE_MEASURE_PASSES: every record built this many times, pass after pass
    const char* const passes_env = std::getenv("EDEN_NX2_PRECOMPILE_MEASURE_PASSES");
    const u32 passes = std::clamp<u32>(
        passes_env ? static_cast<u32>(std::strtoul(passes_env, nullptr, 10)) : 1U, 1U, 4U);
    const char* const cache_in = std::getenv("EDEN_NX2_PRECOMPILE_MEASURE_CACHE_IN");
    const char* const cache_out = std::getenv("EDEN_NX2_PRECOMPILE_MEASURE_CACHE_OUT");
    vk::PipelineCache app_cache;
    if (cache_in != nullptr || cache_out != nullptr) {
        app_cache = MeasurementPipelineCache(cache_in);
    }
    std::unique_ptr<Common::ThreadWorker> fast_link_workers;
    if (mode == PrecompileBuild::Mode::FastLink) {
        fast_link_workers.reset(new Common::ThreadWorker{1, "VkFastLinkMeasure", {},
                                                         Common::ThreadPlacement::Background});
    }
    LOG_INFO(Render_Vulkan,
             "PRECOMPILE MEASURE start: mode={} passes={} app_cache={} gpl={} binaries={}",
             mode_name, passes, cache_in ? cache_in : (cache_out ? "empty" : "none"),
             device.IsExtGraphicsPipelineLibraryEnabled(), pipeline_binaries != nullptr);
    PrecompileShared& shared = Precompiled();
    const bool know_units = !shared.units.empty();
    const auto begin = std::chrono::steady_clock::now();
    struct Measured {
        bool mesh{};
        bool all_hit{};
        double ms{};
        double wall{};
        PrecompileBuild::Times times{};
        std::array<double, 5> parts{};
        double serial{};
        bool real_path{};
        int binary_result{-1};
    };
    // Fragment output interfaces (step 4): render pass formats, samples and blend attachments as
    // the driver gets them, with the fragment programs and SPIR-V built under each.
    struct OutputCombo {
        std::string text;
        size_t pipelines{};
        size_t mesh_pipelines{};
        std::set<u64> fragment_programs;
        std::set<u64> fragment_spirv;
        std::set<u64> pipelines_by_hash;
    };
    std::map<u64, OutputCombo> combos;
    std::map<u64, std::set<u64>> combos_by_fragment_program;
    std::map<std::string, size_t> render_pass_texts;
    std::map<std::string, size_t> blend_texts;
    size_t failed_total{};
    size_t measured_total{};
    for (u32 pass = 0; pass < passes && !stop.stop_requested(); ++pass) {
        std::unordered_set<u64> seen;
        std::vector<Measured> measured;
        std::map<std::string, size_t> miss_reasons;
        // Stage type (PredictTypeNames: 0 vertex, 1 fragment, 2 mesh, 3 task): stages, hits
        std::array<std::array<size_t, 2>, 4> stage_hits{};
        std::array<std::array<size_t, 5>, 4> variant_hits{};
        size_t failed{};
        const auto pass_begin = std::chrono::steady_clock::now();
        for (const CacheV2::LogRecord* const record : plan) {
            if (stop.stop_requested() || measured.size() >= limit) {
                break;
            }
            if (record->kind != CacheV2::RecordKind::Graphics) {
                continue;
            }
            const auto key = PipelineRecordKey<GraphicsPipelineCacheKey>(record->payload);
            if (!key || !KeyFitsDevice(*key) || !seen.insert(key->Hash()).second) {
                continue;
            }
            PrecompileBuild::Times times;
            PrecompileBuild::t_times = &times;
            SCOPE_EXIT {
                PrecompileBuild::t_times = nullptr;
            };
            const auto record_begin = std::chrono::steady_clock::now();
            std::vector<FileEnvironment> envs;
            PrecompileCapture capture;
            capture.record_fields = know_units;
            std::unique_ptr<GraphicsPipeline> pipeline;
            std::array<Shader::Stage, Maxwell::MaxShaderProgram> stages{};
            ProgramTuple game{};
            try {
                {
                    const PrecompileBuild::ScopedTime timed{&PrecompileBuild::Times::read_envs};
                    ReadGraphicsEnvs(record->payload, envs);
                }
                for (size_t index = 0, env = 0; index < Maxwell::MaxShaderProgram; ++index) {
                    if (key->unique_hashes[index] == 0 || env >= envs.size()) {
                        continue;
                    }
                    FileEnvironment& e = envs[env++];
                    stages[index] = e.ShaderStage();
                    game[index] = key->unique_hashes[index];
                    if (stages[index] == Shader::Stage::Task ||
                        stages[index] == Shader::Stage::Mesh) {
                        const u64 with =
                            game[index] ^ RecordedMeshStateHash(e.MeshRegisters(),
                                                                e.MeshPrimitiveHeader(), true);
                        const u64 without =
                            game[index] ^ RecordedMeshStateHash(e.MeshRegisters(),
                                                                e.MeshPrimitiveHeader(), false);
                        game[index] = shared.inventory_stage.contains(with) ? with : without;
                    }
                }
                boost::container::static_vector<Shader::Environment*, Maxwell::MaxShaderProgram>
                    env_ptrs;
                for (auto& env : envs) {
                    env_ptrs.push_back(&env);
                }
                ShaderPools pools;
                t_precompile = &capture;
                SCOPE_EXIT {
                    t_precompile = nullptr;
                };
                pipeline = CreateGraphicsPipeline(pools, *key, MakeSpan(env_ptrs), nullptr, false);
            } catch (const std::exception&) {
            }
            if (!pipeline) {
                ++failed;
                continue;
            }
            PrecompileBuild::Override o;
            o.mode = mode;
            o.cache = app_cache ? *app_cache : VK_NULL_HANDLE;
            o.fragment_workers = fast_link_workers.get();
            PrecompileBuild::t_override = &o;
            try {
                pipeline->Build();
            } catch (const std::exception&) {
            }
            PrecompileBuild::t_override = nullptr;
            {
                const PrecompileBuild::ScopedTime timed{&PrecompileBuild::Times::destroy};
                pipeline.reset();
            }
            const double wall = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - record_begin)
                                    .count();
            PrecompileBuild::t_times = nullptr;
            if (!o.ran || o.ms < 0.0) {
                ++failed;
                continue;
            }
            bool mesh = false;
            bool all_hit = true;
            std::string stage_text;
            ProgramTuple tuple = game;
            tuple[0] = 0;
            for (size_t index = 1; index < Maxwell::MaxShaderProgram; ++index) {
                const u64 h = capture.spirv[index];
                if (h == 0) {
                    continue;
                }
                const Shader::Stage stage = stages[index];
                const size_t type = stage == Shader::Stage::Fragment ? 1
                                    : stage == Shader::Stage::Mesh   ? 2
                                    : stage == Shader::Stage::Task   ? 3
                                                                     : 0;
                mesh |= type >= 2;
                bool hit;
                std::string variant;
                {
                    std::scoped_lock lock{shared.mutex};
                    hit = shared.compiled.contains(h);
                    for (size_t v = 0; v < 5; ++v) {
                        const bool in = shared.variant_spirv[v].contains(h);
                        variant_hits[type][v] += in ? 1 : 0;
                        if (in && v != 0 && variant.empty()) {
                            variant = PrecompileVariantNames[v];
                        }
                    }
                }
                ++stage_hits[type][0];
                stage_hits[type][1] += hit ? 1 : 0;
                all_hit &= hit;
                std::string reason;
                if (!hit && know_units) {
                    const u64 g = game[index];
                    if (!shared.inventory_stage.contains(g)) {
                        reason = "not_in_game_files";
                    } else if (!shared.units.contains(tuple)) {
                        reason = "combination_not_in_game_groups";
                    } else if (shared.mesh_without_state.contains(g)) {
                        reason = "mesh_state_unrecorded";
                    } else if (const auto it = shared.failed_programs.find(g);
                               it != shared.failed_programs.end()) {
                        reason = "precompile_failed: " + it->second.substr(0, 60);
                    } else if (!variant.empty()) {
                        reason = "variant_" + variant;
                    } else {
                        std::string names;
                        std::string values;
                        for (size_t f = 0; f < NumPredictStateFields; ++f) {
                            if (capture.fields[index][f] != capture.canonical_fields[index][f]) {
                                names += fmt::format("{}{}", names.empty() ? "" : ",",
                                                     PredictStateFieldNames[f]);
                                values += fmt::format("{}{}={}", values.empty() ? "" : ",",
                                                      PredictStateFieldNames[f],
                                                      capture.fields[index][f]);
                            }
                        }
                        reason = names.empty() ? std::string{"other(texture_type/partner/env)"}
                                               : "state:" + names;
                        if (!values.empty()) {
                            stage_text += fmt::format(" [{}]", values);
                        }
                    }
                    ++miss_reasons[fmt::format("{} {}", PredictTypeNames[type], reason)];
                }
                stage_text += fmt::format(" s{}:{:016x}:{}{}", index, game[index],
                                          hit ? "hit" : "miss",
                                          reason.empty() ? std::string{} : "(" + reason + ")");
            }
            if (PreRasterLog::Enabled()) {
                // The stages' SPIR-V hashes, to match the precompile's PRECOMPILE LIBCLASS lines
                stage_text += " spirv=";
                for (size_t index = 1; index < Maxwell::MaxShaderProgram; ++index) {
                    if (capture.spirv[index] != 0) {
                        stage_text += fmt::format("{}:{:016x},", index, capture.spirv[index]);
                    }
                }
            }
            // How the pipeline's fixed state differs from the state its units were built with
            std::string state_diff = "unknown";
            if (const auto& t =
                    shared.templates[!mesh ? 0 : key->unique_hashes[3] != 0 ? 1 : 2]) {
                const FixedPipelineState& a = key->state;
                const FixedPipelineState& b = *t;
                state_diff.clear();
                const auto add = [&state_diff](bool differs, const char* name) {
                    if (differs) {
                        state_diff += fmt::format("{}{}", state_diff.empty() ? "" : ",", name);
                    }
                };
                add(a.color_formats != b.color_formats, "rt");
                add(a.depth_format != b.depth_format || a.depth_enabled != b.depth_enabled,
                    "depth");
                add(a.msaa_mode != b.msaa_mode, "msaa");
                add(a.attribute_types != b.attribute_types ||
                        std::memcmp(&a.attributes, &b.attributes, sizeof(a.attributes)) != 0 ||
                        a.vertex_strides != b.vertex_strides ||
                        a.binding_divisors != b.binding_divisors,
                    "vi");
                add(std::memcmp(&a.attachments, &b.attachments, sizeof(a.attachments)) != 0,
                    "blend");
                add(a.topology != b.topology, "topology");
                add(std::memcmp(&a.dynamic_state, &b.dynamic_state, sizeof(a.dynamic_state)) !=
                        0,
                    "dyn");
                add(a.raw1 != b.raw1, "raw1");
                add(a.raw2 != b.raw2, "raw2");
                if (state_diff.empty()) {
                    state_diff = a == b ? "same" : "other";
                }
            }
            if (pass == 0) {
                // The render pass as RenderPassKey makes it from the key: colour formats (raw
                // Maxwell render target formats), depth and samples
                std::string rp = "rt=";
                for (size_t rt = 0; rt < key->state.color_formats.size(); ++rt) {
                    rp += fmt::format("{}{:02x}", rt == 0 ? "" : ",", key->state.color_formats[rt]);
                }
                rp += fmt::format(" depth={} msaa={}",
                                  key->state.depth_enabled != 0
                                      ? fmt::format("{:02x}", key->state.depth_format.Value())
                                      : std::string{"none"},
                                  static_cast<u32>(key->state.msaa_mode.Value()));
                OutputCombo& combo = combos[o.output_combo];
                if (combo.text.empty()) {
                    combo.text = rp + " | " + o.output_text;
                }
                ++combo.pipelines;
                combo.mesh_pipelines += mesh ? 1 : 0;
                combo.pipelines_by_hash.insert(key->Hash());
                if (key->unique_hashes[5] != 0) {
                    combo.fragment_programs.insert(key->unique_hashes[5]);
                    combos_by_fragment_program[key->unique_hashes[5]].insert(o.output_combo);
                }
                if (capture.spirv[5] != 0) {
                    combo.fragment_spirv.insert(capture.spirv[5]);
                }
                ++render_pass_texts[rp];
                ++blend_texts[o.output_text];
            }
            const PrecompileBuild::Times& t = times;
            const double named = NsToMs(t.read_envs + t.translate + t.emit + t.ctor + t.modules +
                                        t.render_pass + t.make_pipeline + t.keep + t.destroy);
            std::string parts_text;
            if (mode == PrecompileBuild::Mode::FastLink) {
                parts_text =
                    fmt::format(" fast={} vi={:.3f} pre={:.3f} frag={:.3f} out={:.3f} link={:.3f} "
                                "serial={:.3f}",
                                o.real_path ? "real" : "serial", o.parts[0], o.parts[1],
                                o.parts[2], o.parts[3], o.parts[4], o.serial_ms);
            } else if (mode == PrecompileBuild::Mode::Binary) {
                parts_text = fmt::format(" binary={}", o.binary_result == 1   ? "stored"
                                                       : o.binary_result == 2 ? "rejected"
                                                                              : "compiled");
            }
            LOG_INFO(Render_Vulkan,
                     "PRECOMPILE MEASURE pass={} #{} pipe={:016x} half={} mesh={} ms={:.3f} "
                     "all_hit={} state={} | wall={:.3f} read={:.3f} translate={:.3f} emit={:.3f} "
                     "ctor={:.3f} modules={:.3f} rp={:.3f} prepare={:.3f} driver={:.3f} "
                     "keep={:.3f} destroy={:.3f} other={:.3f}{}{}",
                     pass, measured.size(), key->Hash(),
                     IsTestRecord(key->Hash()) ? "test" : "train", mesh, o.ms, all_hit,
                     state_diff, wall,
                     NsToMs(t.read_envs), NsToMs(t.translate), NsToMs(t.emit), NsToMs(t.ctor),
                     NsToMs(t.modules), NsToMs(t.render_pass),
                     NsToMs(t.make_pipeline) - NsToMs(t.driver), NsToMs(t.driver),
                     NsToMs(t.keep), NsToMs(t.destroy), wall - named, parts_text, stage_text);
            measured.push_back({mesh, all_hit, o.ms, wall, times, o.parts, o.serial_ms,
                                o.real_path, o.binary_result});
        }
        for (const bool mesh : {false, true}) {
            std::vector<double> all, hit, miss;
            std::array<std::vector<double>, 13> component;
            std::array<std::vector<double>, 6> parts;
            std::array<std::vector<double>, 3> binary;
            size_t real_paths = 0;
            for (const Measured& m : measured) {
                if (m.mesh != mesh) {
                    continue;
                }
                all.push_back(m.ms);
                (m.all_hit ? hit : miss).push_back(m.ms);
                const PrecompileBuild::Times& t = m.times;
                const double named =
                    NsToMs(t.read_envs + t.translate + t.emit + t.ctor + t.modules +
                           t.render_pass + t.make_pipeline + t.keep + t.destroy);
                const std::array<double, 13> values{
                    m.wall,
                    NsToMs(t.read_envs),
                    NsToMs(t.translate),
                    NsToMs(t.emit),
                    NsToMs(t.ctor),
                    NsToMs(t.modules),
                    NsToMs(t.render_pass),
                    NsToMs(t.make_pipeline) - NsToMs(t.driver),
                    NsToMs(t.driver),
                    NsToMs(t.keep),
                    NsToMs(t.destroy),
                    m.wall - named,
                    m.wall - NsToMs(t.driver),
                };
                for (size_t c = 0; c < values.size(); ++c) {
                    component[c].push_back(values[c]);
                }
                if (mode == PrecompileBuild::Mode::FastLink) {
                    for (size_t p = 0; p < 5; ++p) {
                        if (m.parts[p] >= 0.0) {
                            parts[p].push_back(m.parts[p]);
                        }
                    }
                    parts[5].push_back(m.serial);
                    real_paths += m.real_path ? 1 : 0;
                }
                if (mode == PrecompileBuild::Mode::Binary && m.binary_result >= 0) {
                    binary[static_cast<size_t>(m.binary_result)].push_back(m.ms);
                }
            }
            LOG_INFO(Render_Vulkan,
                     "PRECOMPILE MEASURE SUMMARY pass={} mode={} {} all: {} | all stages "
                     "precompiled: {} | some stage not: {}",
                     pass, mode_name, mesh ? "mesh" : "non-mesh", ShowStatsWide(all),
                     ShowStatsWide(hit), ShowStatsWide(miss));
            static constexpr std::array<const char*, 13> ComponentNames{
                "wall",   "read_envs", "translate", "emit_spirv", "pipeline_ctor",
                "shader_modules", "render_pass", "prepare", "driver_create", "keep_spirv",
                "destroy", "other", "cpu_not_driver"};
            for (size_t c = 0; c < component.size(); ++c) {
                LOG_INFO(Render_Vulkan, "PRECOMPILE MEASURE COMPONENT pass={} {} {}: {}", pass,
                         mesh ? "mesh" : "non-mesh", ComponentNames[c],
                         ShowStatsWide(component[c]));
            }
            if (mode == PrecompileBuild::Mode::FastLink) {
                static constexpr std::array<const char*, 6> PartNames{
                    "vertex_input_lib", "pre_raster_lib", "fragment_lib", "fragment_output_lib",
                    "fast_link", "serial_sum"};
                for (size_t p = 0; p < parts.size(); ++p) {
                    LOG_INFO(Render_Vulkan, "PRECOMPILE MEASURE FASTLINK pass={} {} {}: {}", pass,
                             mesh ? "mesh" : "non-mesh", PartNames[p], ShowStatsWide(parts[p]));
                }
                LOG_INFO(Render_Vulkan,
                         "PRECOMPILE MEASURE FASTLINK pass={} {} real_path={} of {} (critical "
                         "path = 'all' above)",
                         pass, mesh ? "mesh" : "non-mesh", real_paths, all.size());
            }
            if (mode == PrecompileBuild::Mode::Binary) {
                static constexpr std::array<const char*, 3> BinaryNames{"compiled", "stored",
                                                                        "rejected"};
                for (size_t b = 0; b < binary.size(); ++b) {
                    LOG_INFO(Render_Vulkan, "PRECOMPILE MEASURE BINARY pass={} {} {}: {}", pass,
                             mesh ? "mesh" : "non-mesh", BinaryNames[b],
                             ShowStatsWide(binary[b]));
                }
            }
        }
        for (size_t type = 0; type < 4; ++type) {
            if (stage_hits[type][0] == 0) {
                continue;
            }
            LOG_INFO(Render_Vulkan,
                     "PRECOMPILE MEASURE HITS pass={} type={} stages={} hit={} ({:.1f}%) | in "
                     "variant sets: base={} inferred_attributes={} early_z={} point_size={}",
                     pass, PredictTypeNames[type], stage_hits[type][0], stage_hits[type][1],
                     100.0 * static_cast<double>(stage_hits[type][1]) /
                         static_cast<double>(stage_hits[type][0]),
                     variant_hits[type][0], variant_hits[type][1], variant_hits[type][2],
                     variant_hits[type][3]);
        }
        std::vector<std::pair<size_t, std::string>> reasons;
        for (const auto& [reason, count] : miss_reasons) {
            reasons.emplace_back(count, reason);
        }
        std::ranges::sort(reasons, std::greater{});
        for (size_t i = 0; i < (std::min<size_t>)(reasons.size(), 25); ++i) {
            LOG_INFO(Render_Vulkan, "PRECOMPILE MEASURE MISS pass={} count={} {}", pass,
                     reasons[i].first, reasons[i].second);
        }
        LOG_INFO(Render_Vulkan, "PRECOMPILE MEASURE PASS DONE pass={} pipelines={} failed={} "
                                "{:.1f} s",
                 pass, measured.size(), failed,
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - pass_begin)
                     .count());
        measured_total += measured.size();
        failed_total += failed;
    }
    // Step 4: the fragment output interfaces of the recorded pipelines
    {
        std::vector<const OutputCombo*> sorted;
        size_t pairs = 0;
        std::set<u64> all_fragment_programs;
        std::set<u64> all_fragment_spirv;
        for (const auto& [hash, combo] : combos) {
            sorted.push_back(&combo);
            pairs += combo.fragment_programs.size();
            all_fragment_programs.insert(combo.fragment_programs.begin(),
                                         combo.fragment_programs.end());
            all_fragment_spirv.insert(combo.fragment_spirv.begin(), combo.fragment_spirv.end());
        }
        std::ranges::sort(sorted, [](const OutputCombo* a, const OutputCombo* b) {
            return a->pipelines > b->pipelines;
        });
        std::map<size_t, size_t> per_program; // combos a fragment program is built under -> programs
        for (const auto& [program, set] : combos_by_fragment_program) {
            ++per_program[set.size()];
        }
        std::string per_program_text;
        for (const auto& [count, programs] : per_program) {
            per_program_text += fmt::format(" {}:{}", count, programs);
        }
        LOG_INFO(Render_Vulkan,
                 "OUTPUT COMBOS distinct={} (render pass + samples + blend/write masks as given "
                 "to the driver) render_passes={} blend_states={} fragment_programs={} "
                 "fragment_spirv={} recorded (program, combo) pairs={} every program x every "
                 "combo={} | combos per fragment program:{}",
                 combos.size(), render_pass_texts.size(), blend_texts.size(),
                 all_fragment_programs.size(), all_fragment_spirv.size(), pairs,
                 all_fragment_programs.size() * combos.size(), per_program_text);
        for (size_t i = 0; i < sorted.size(); ++i) {
            LOG_INFO(Render_Vulkan,
                     "OUTPUT COMBO #{} pipelines={} mesh={} fragment_programs={} "
                     "fragment_spirv={} {}",
                     i, sorted[i]->pipelines, sorted[i]->mesh_pipelines,
                     sorted[i]->fragment_programs.size(), sorted[i]->fragment_spirv.size(),
                     sorted[i]->text);
        }
        for (const auto& [text, count] : render_pass_texts) {
            LOG_INFO(Render_Vulkan, "OUTPUT RENDER PASS pipelines={} {}", count, text);
        }
    }
    SaveMeasurementPipelineCache(app_cache, cache_out);
    LOG_INFO(Render_Vulkan,
             "PRECOMPILE MEASURE DONE mode={} passes={} pipelines={} failed={} precompile_ran={} "
             "known_spirv={} {:.1f} s",
             mode_name, passes, measured_total, failed_total, shared.ran, shared.compiled.size(),
             std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
}

void PipelineCache::LoadPipelinesV2(u64 title_id,
                                    std::shared_ptr<const VideoCommon::ShaderCacheV2::LogFile> log,
                                    std::stop_token stop_loading,
                                    const VideoCore::DiskResourceLoadCallback& callback,
                                    std::chrono::steady_clock::time_point load_begin, bool precache,
                                    bool build_at_boot) {
    namespace CacheV2 = VideoCommon::ShaderCacheV2;
    namespace StutterTrace = VideoCommon::StutterTrace;
    using CacheV2::RecordKind;
    using VideoCommon::ShaderJobPriority;
    auto& jobs = *shader_jobs;
    if (const StageStore::Mode mode = StageStore::GetMode();
        mode == StageStore::Mode::Use || mode == StageStore::Mode::Verify) {
        auto store = std::make_unique<StageStore::Store>();
        const auto path = PrecompileDir(title_id) / "graphics-stages.bin";
        const std::string stamp = StageStoreStamp(device.GetDriverVersion(),
                                                  device.GetDeviceID(), ProfileHash(profile));
        if (store->OpenForRead(path, stamp)) {
            LOG_INFO(Render_Vulkan, "STAGE STORE {}: {} vertex + pixel pipelines",
                     mode == StageStore::Mode::Use ? "use" : "verify", store->Size());
            stage_store = std::move(store);
        } else {
            LOG_WARNING(Render_Vulkan, "STAGE STORE: no usable {}",
                        Common::FS::PathToUTF8String(path));
        }
    }
    // EDEN_NX2_NO_V2_PREBUILD: no cached pipeline is built at boot or in the background, and no
    // compute precache runs (the precompile measurement's clean driver).
    if (std::getenv("EDEN_NX2_NO_V2_PREBUILD") != nullptr) {
        LOG_INFO(Render_Vulkan, "EDEN_NX2_NO_V2_PREBUILD: no cached pipeline built at boot");
        build_at_boot = false;
        precache = false;
    }
    const u32 read_properties = host_info.EnvironmentReadProperties();

    // The boot builds (Soon), which Loading Shaders waits for, and the background prebuild. A
    // stopped load cancels both; the workers stay for the game.
    const VideoCommon::ShaderJobBatch boot = jobs.CreateBatch();
    scheduled_prebuild.emplace(jobs);
    prebuild_load_begin.reset();
    const std::stop_callback cancel_load{
        stop_loading, [&jobs, boot, prebuild = scheduled_prebuild->Batch()] {
            jobs.Cancel(boot);
            jobs.Cancel(prebuild);
        }};

    struct {
        std::mutex mutex;
        size_t total{};
        size_t built{};
        size_t compute_layouts{};
        size_t compute_built{};
        size_t graphics_built{};
        /// Older sessions' used pipelines in the prebuild, shown in the load's progress
        size_t older_used{};
        bool has_loaded{};
        DriverBuildTimes driver_builds;
        std::unique_ptr<PipelineStatistics> statistics;
        /// Records the load never chooses, as in the old cache; begin is the index in records
        std::vector<VideoCommon::PipelineRecord> incomplete;
        std::vector<std::pair<u64, VideoCommon::PipelineRecord>> incomplete_graphics;
        std::vector<VideoCommon::PipelineRecord> copies;
    } state;
    if (device.IsKhrPipelineExecutablePropertiesEnabled()) {
        state.statistics = std::make_unique<PipelineStatistics>(device);
    }
    // Under state.mutex
    const auto built_one = [&state, &callback] {
        ++state.built;
        if (state.has_loaded) {
            callback(VideoCore::LoadCallbackStage::Build, state.built,
                     state.total + state.older_used);
        }
    };
    // The graphics and compute records read, by the index a PipelineRecord's begin stands for
    std::vector<const CacheV2::LogRecord*> records;
    const auto pipeline_record = [&records](size_t index) {
        return VideoCommon::PipelineRecord{.begin = index, .end = index + 1, .hash = records[index]->key};
    };
    // Intact, but not a record this build reads: it goes.
    const auto unreadable = [this](const CacheV2::LogRecord& record, const char* reason) {
        LOG_ERROR(Common_Filesystem, "Shader cache v2 record {:016x}: {}", record.key, reason);
        cache_v2->Writer().Append(RecordKind::Tombstone, record.key,
                                  CacheV2::TombstonePayload(record.kind));
    };

    // One pass over the records without reading them, which the jobs do in parallel: all
    // translations of a compute key go to one job, which selects candidates by layout.
    ::Common::unordered_map<ComputePipelineCacheKey, std::vector<size_t>> compute_keys;
    std::vector<std::pair<size_t, GraphicsPipelineCacheKey>> boot_graphics;
    std::vector<std::pair<size_t, GraphicsPipelineCacheKey>> skipped_graphics;
    struct OlderUsed {
        size_t index;
        GraphicsPipelineCacheKey key;
        u8 age;
    };
    std::vector<OlderUsed> older_used;
    std::vector<CacheV2::ProgramRecord> stale_programs;
    for (const CacheV2::LogRecord& record : log->parsed.live) {
        if (record.kind != RecordKind::Program) {
            continue;
        }
        const auto stamp = CacheV2::ProgramStamp(record.payload);
        if (!stamp) {
            continue;
        }
        cache_v2->AddProgram(record.key, *stamp);
        if (*stamp != CacheV2::LoweringStamp()) {
            if (auto program = CacheV2::DecodeProgram(record.payload);
                program && CacheV2::ProgramKey(*program) == record.key) {
                stale_programs.push_back(std::move(*program));
            }
        }
    }
    // Programs another build recorded are lowered again before any of their pipelines is built:
    // the records of those whose code or texture bound buffer changed move to this build's code
    // (a pipeline key holds the code's hash alone, so one built from the old record would be hit
    // with the new texture bound buffer). Their own records follow last, so that a load cut short
    // does this again at the next boot.
    std::vector<CacheV2::LogAppend> relinked_appends;
    std::vector<CacheV2::LogRecord> relinked_records;
    std::unordered_set<u64> replaced_records;
    if (build_at_boot && !stale_programs.empty() && !stop_loading.stop_requested()) {
        const size_t stale_count = stale_programs.size();
        CacheV2::ForEach for_each = [&jobs](size_t count, const std::function<void(size_t)>& task) {
            VideoCommon::ParallelFor(jobs, count, task);
        };
        RevalidatedPrograms revalidated =
            RevalidateProgramRecords(std::move(stale_programs), for_each);
        relinked_appends =
            RelinkPipelineRecords(log->parsed.live, revalidated.relinked,
                                  [&stop_loading] { return stop_loading.stop_requested(); });
        if (!stop_loading.stop_requested()) {
            for (const CacheV2::LogAppend& append : relinked_appends) {
                cache_v2->Writer().Append(append.kind, append.key, append.payload);
                replaced_records.insert(append.key);
                if (append.kind == RecordKind::Tombstone) {
                    continue;
                }
                relinked_records.push_back({.kind = append.kind,
                                            .flags = 0,
                                            .key = append.key,
                                            .offset = 0,
                                            .payload = append.payload});
            }
            for (const CacheV2::LogAppend& append :
                 RelinkUsedPipelines(log->parsed.live, relinked_appends, MaxUsedPipelineAge(device),
                                     used_pipelines)) {
                cache_v2->Writer().Append(append.kind, append.key, append.payload);
            }
            for (const CacheV2::ProgramRecord& program : revalidated.unchanged) {
                cache_v2->RecordProgram(program);
            }
            for (const auto& [hash, relinked] : revalidated.relinked) {
                cache_v2->RecordProgram(relinked.program);
            }
            for (const u64 key : revalidated.superseded_program_keys) {
                cache_v2->Writer().Append(RecordKind::Tombstone, key,
                                          CacheV2::TombstonePayload(RecordKind::Program));
            }
            LOG_INFO(Render_Vulkan,
                     "Shader cache v2: {} programs of another build lowered again, {} to other "
                     "code or texture bound buffer, {} pipeline records moved to it",
                     stale_count, revalidated.relinked.size(), relinked_records.size());
        }
    }
    std::vector<const CacheV2::LogRecord*> plan;
    plan.reserve(log->parsed.live.size() + relinked_records.size());
    for (const CacheV2::LogRecord& record : log->parsed.live) {
        if (record.kind == RecordKind::Program ||
            ((record.kind == RecordKind::Graphics || record.kind == RecordKind::Compute) &&
             replaced_records.contains(record.key))) {
            continue;
        }
        plan.push_back(&record);
    }
    for (const CacheV2::LogRecord& record : relinked_records) {
        plan.push_back(&record);
    }
    // EDEN_NX2_IMPORT_RECORDS=<log>[;<log>...] (experiment): the graphics and compute records of
    // other sessions' v2 logs of this title that this log lacks are written to it and planned as
    // its own, and their graphics pipelines are built at boot like the used ones: a record set
    // from other play covers the states a first visit would otherwise build at its first draw.
    // The jobs below read the payloads from imported_logs, which outlive them.
    std::vector<CacheV2::LogFile> imported_logs;
    std::vector<CacheV2::LogRecord> imported_records;
    std::unordered_set<u64> imported_graphics;
    if (const char* const import = std::getenv("EDEN_NX2_IMPORT_RECORDS");
        import != nullptr && !stop_loading.stop_requested()) {
        std::unordered_set<u64> present;
        for (const CacheV2::LogRecord& record : log->parsed.live) {
            present.insert(record.key ^ (static_cast<u64>(record.kind) << 56));
        }
        const std::string_view list{import};
        size_t begin = 0;
        while (begin <= list.size()) {
            const size_t end = std::min(list.find(';', begin), list.size());
            const std::filesystem::path path{std::string{list.substr(begin, end - begin)}};
            begin = end + 1;
            if (path.empty()) {
                continue;
            }
            CacheV2::LogFile& file = imported_logs.emplace_back(CacheV2::ReadLogFile(path));
            size_t graphics = 0;
            size_t compute = 0;
            for (const CacheV2::LogRecord& record : file.parsed.live) {
                if (record.kind != RecordKind::Graphics && record.kind != RecordKind::Compute) {
                    continue;
                }
                if (!present.insert(record.key ^ (static_cast<u64>(record.kind) << 56)).second) {
                    continue;
                }
                cache_v2->Writer().Append(record.kind, record.key, record.payload);
                // Offset 0: a prebuild job takes the payload with it instead of reading the file
                imported_records.push_back({.kind = record.kind,
                                            .flags = 0,
                                            .key = record.key,
                                            .offset = 0,
                                            .payload = record.payload});
                if (record.kind == RecordKind::Graphics) {
                    imported_graphics.insert(record.key);
                    ++graphics;
                } else {
                    ++compute;
                }
            }
            LOG_INFO(Render_Vulkan,
                     "IMPORT RECORDS {}: {} live records, {} graphics and {} compute records new "
                     "to this log",
                     path.string(), file.parsed.live.size(), graphics, compute);
        }
    }
    for (const CacheV2::LogRecord& record : imported_records) {
        plan.push_back(&record);
    }
    if (std::getenv("EDEN_NX2_PREDICT_SPIRV") != nullptr && !stop_loading.stop_requested()) {
        PredictGraphicsSpirv(plan, *log);
    }
    // EDEN_NX2_GRAPHICS_PRECOMPILE: the game files' graphics programs, compiled by the driver
    // before the game starts. EDEN_NX2_PRECOMPILE_MEASURE=<count> then builds the recorded
    // pipelines (all with 0) one at a time and logs each build's time.
    // EDEN_NX2_PRECOMPILE_TRAIN_ONLY: the precompile reads the train half of the graphics records
    // only (IsTestRecord). EDEN_NX2_PRECOMPILE_MEASURE_HALF=test: the measurement builds the test
    // half only; =test_first: the test half, then the train half.
    std::vector<const CacheV2::LogRecord*> precompile_plan;
    std::vector<const CacheV2::LogRecord*> measure_plan;
    const bool train_only = std::getenv("EDEN_NX2_PRECOMPILE_TRAIN_ONLY") != nullptr;
    const char* const measure_half = std::getenv("EDEN_NX2_PRECOMPILE_MEASURE_HALF");
    if (train_only || measure_half != nullptr) {
        std::vector<const CacheV2::LogRecord*> train;
        std::vector<const CacheV2::LogRecord*> test;
        for (const CacheV2::LogRecord* const record : plan) {
            if (record->kind != RecordKind::Graphics) {
                continue;
            }
            const auto key = PipelineRecordKey<GraphicsPipelineCacheKey>(record->payload);
            if (key) {
                (IsTestRecord(key->Hash()) ? test : train).push_back(record);
            }
        }
        precompile_plan = train_only ? train : plan;
        if (measure_half != nullptr && std::string_view{measure_half} == "test") {
            measure_plan = test;
        } else if (measure_half != nullptr && std::string_view{measure_half} == "test_first") {
            measure_plan = test;
            measure_plan.insert(measure_plan.end(), train.begin(), train.end());
        } else {
            measure_plan = plan;
        }
        LOG_INFO(Render_Vulkan,
                 "PRECOMPILE SPLIT graphics records train={} test={} | precompile reads {} "
                 "records, measurement {} ({})",
                 train.size(), test.size(), precompile_plan.size(), measure_plan.size(),
                 measure_half ? measure_half : "all");
    } else {
        precompile_plan = plan;
        measure_plan = plan;
    }
    if (std::getenv("EDEN_NX2_GRAPHICS_PRECOMPILE") != nullptr && !stop_loading.stop_requested()) {
        GraphicsPrecompile(title_id, precompile_plan, stop_loading);
        // EDEN_NX2_PRECOMPILE_RECORDS=0 leaves the recorded pipelines to the boot and the game
        if (const char* const records_env = std::getenv("EDEN_NX2_PRECOMPILE_RECORDS");
            (records_env == nullptr || std::string_view{records_env} != "0") &&
            !stop_loading.stop_requested()) {
            PrecompileRecordPipelines(title_id, precompile_plan, stop_loading);
        }
    }
    // EDEN_NX2_COMPUTE_PRECOMPILE: the game files' compute programs, compiled by the driver
    // before the game starts (and before EDEN_NX2_PRECOMPILE_HOLD).
    if (std::getenv("EDEN_NX2_COMPUTE_PRECOMPILE") != nullptr && !stop_loading.stop_requested()) {
        ComputePrecompile(title_id, plan, stop_loading);
    }
    if (std::getenv("EDEN_NX2_PRECOMPILE_MEASURE") != nullptr && !stop_loading.stop_requested()) {
        MeasureRecordedBuilds(measure_plan, stop_loading);
    }
    LibraryBinaries::Save();
    // EDEN_NX2_PRECOMPILE_HOLD: the load waits here after the precompile and the measurement,
    // so that no game pipeline reaches the driver's cache before the process is ended.
    if (std::getenv("EDEN_NX2_PRECOMPILE_HOLD") != nullptr) {
        LOG_INFO(Render_Vulkan, "PRECOMPILE HOLD: the load waits until it is stopped");
        while (!stop_loading.stop_requested()) {
            std::this_thread::sleep_for(std::chrono::milliseconds{100});
        }
    }

    size_t graphics_records = 0;
    size_t compute_records = 0;
    size_t skipped_pipelines = 0;
    size_t queued_graphics = 0;
    // build_all_cached_shaders, or a game whose shaders the user asked to precompile: the rest
    // too, in the room the recent sessions' pipelines leave under the pipelines kept built
    const bool build_all =
        Settings::values.build_all_cached_shaders.GetValue() ||
        VideoCommon::ShaderWarm::WarmRequested(VideoCommon::ShaderWarm::ComputeWarmPath(title_id));
    const size_t kept_pipelines = KeptPipelines();
    const size_t boot_used =
        used_pipelines.empty() ? MaxPipelinesWithoutUsedList : used_pipelines.size();
    const size_t spare_pipelines = kept_pipelines == 0
                                       ? std::numeric_limits<size_t>::max()
                                       : kept_pipelines - std::min(kept_pipelines, boot_used);
    size_t queued_spare = 0;
    for (const CacheV2::LogRecord* const planned : plan) {
        const CacheV2::LogRecord& record = *planned;
        if (stop_loading.stop_requested()) {
            break;
        }
        if (record.kind == RecordKind::Compute) {
            ++compute_records;
            const auto key = PipelineRecordKey<ComputePipelineCacheKey>(record.payload);
            if (!key) {
                unreadable(record, "Compute pipeline record without a key");
                continue;
            }
            if (!build_at_boot) {
                continue;
            }
            compute_keys[*key].push_back(records.size());
            records.push_back(&record);
            continue;
        }
        if (record.kind != RecordKind::Graphics) {
            continue;
        }
        ++graphics_records;
        const auto key = PipelineRecordKey<GraphicsPipelineCacheKey>(record.payload);
        if (!key) {
            unreadable(record, "Graphics pipeline record without a key");
            continue;
        }
        const size_t index = records.size();
        records.push_back(&record);
        if (!KeyFitsDevice(*key)) {
            continue;
        }
        const u64 hash = key->Hash();
        if (!disk_pipelines.insert(hash).second) {
            continue;
        }
        if (!build_at_boot) {
            ++skipped_pipelines;
            continue;
        }
        if (imported_graphics.contains(record.key)) {
            ++queued_graphics;
            boot_graphics.emplace_back(index, *key);
            continue;
        }
        const auto used_age = used_pipelines.find(hash);
        if (!build_all && used_age != used_pipelines.end() &&
            used_age->second >= AwaitedUsedSessions) {
            older_used.push_back({index, *key, used_age->second});
            continue;
        }
        const bool used = used_pipelines.empty() ? queued_graphics < MaxPipelinesWithoutUsedList
                                                 : used_age != used_pipelines.end();
        const bool spare = !used && build_all && queued_spare < spare_pipelines;
        if (used || spare) {
            queued_spare += spare ? 1 : 0;
            ++queued_graphics;
            boot_graphics.emplace_back(index, *key);
            continue;
        }
        ++skipped_pipelines;
        skipped_graphics.emplace_back(index, *key);
    }

    // Older sessions' used pipelines and the skipped records go to the background prebuild, which
    // holds each built until a draw takes it: as many as the kept limit leaves past the boot
    // builds, the used ones first (most recent session first), the rest left for their first draw.
    // A job reads its record again from the file, except one this boot wrote again (relinked),
    // which isn't there yet (offset 0).
    struct PrebuildRecord {
        GraphicsPipelineCacheKey key;
        u64 record_key;
        u64 offset;
        u64 payload_size;
        std::vector<u8> payload;
    };
    const auto prebuild_record = [&records](size_t index, const GraphicsPipelineCacheKey& key) {
        const CacheV2::LogRecord& record = *records[index];
        return PrebuildRecord{
            .key = key,
            .record_key = record.key,
            .offset = record.offset,
            .payload_size = record.payload.size(),
            .payload = record.offset == 0 ? std::vector<u8>(record.payload.begin(),
                                                            record.payload.end())
                                          : std::vector<u8>{},
        };
    };
    std::ranges::reverse(older_used);
    std::ranges::stable_sort(older_used, {}, &OlderUsed::age);
    const size_t prebuild_limit = PrebuildLimit(kept_pipelines, queued_graphics);
    const size_t older_admitted = std::min(older_used.size(), prebuild_limit);
    const size_t older_left = older_used.size() - older_admitted;
    std::vector<PrebuildRecord> prebuild;
    for (size_t older = 0; older < older_admitted; ++older) {
        prebuild.push_back(prebuild_record(older_used[older].index, older_used[older].key));
    }
    older_used.clear();
    for (const auto& [index, key] :
         NewestFirst(std::move(skipped_graphics), prebuild_limit - older_admitted)) {
        prebuild.push_back(prebuild_record(index, key));
    }

    for (auto& [key, indices] : compute_keys) {
        ++state.total;
        u64 largest_payload = 0;
        u64 payload_bytes = 0;
        for (const size_t index : indices) {
            const u64 size = records[index]->payload.size();
            largest_payload = std::max(largest_payload, size);
            payload_bytes += size;
        }
        jobs.Submit(
            {
                .priority = ShaderJobPriority::Soon,
                .cpu_bytes = TranslationBytes(largest_payload) + payload_bytes,
                .driver_bytes = DriverCompileBytes,
                .cpu = [this, &state, &built_one, &records, &pipeline_record, &unreadable, key,
                        job_indices = std::move(indices), stop_loading,
                        read_properties](VideoCommon::ShaderJobContext& context)
                    -> VideoCommon::ShaderDriverStage {
                    std::vector<CachedComputeTranslation> candidates;
                    candidates.reserve(job_indices.size());
                    for (const size_t index : job_indices) {
                        const CacheV2::LogRecord& record = *records[index];
                        try {
                            candidates.push_back(ReadCachedComputeTranslation(
                                record.payload, pipeline_record(index), key));
                        } catch (const std::ios_base::failure& e) {
                            unreadable(record, e.what());
                        }
                    }
                    ShaderPools pools;
                    std::vector<std::pair<ComputePipelineLookupKey, ComputePipelineCacheEntry>> entries;
                    auto load = RestoreCachedComputeLayouts(
                        key, std::move(candidates), read_properties,
                        [&](const ComputePipelineLookupKey& lookup, FileEnvironment& env,
                            CachedComputeScope scope) {
                            if (context.StopRequested()) {
                                return CachedComputeResult::Cancelled;
                            }
                            pools.ReleaseContents();
                            const bool probe = scope == CachedComputeScope::AnyLayoutOnly;
                            t_compute_spirv_tag = "boot";
                            SCOPE_EXIT {
                                t_compute_spirv_tag = "run";
                            };
                            auto entry = CreateComputePipeline(pools, lookup, env,
                                                               state.statistics.get(), false,
                                                               nullptr, probe);
                            if (!entry.pipeline) {
                                return entry.depends_on_local_memory_layout
                                           ? CachedComputeResult::ExactLayout
                                           : CachedComputeResult::Failed;
                            }
                            const bool layout_dependent = scope == CachedComputeScope::ExactLayoutOnly ||
                                                          entry.depends_on_local_memory_layout;
                            entries.emplace_back(TranslatedComputeKey(lookup, layout_dependent),
                                                 std::move(entry));
                            return layout_dependent ? CachedComputeResult::ExactLayout
                                                    : CachedComputeResult::AnyLayout;
                        });
                    std::scoped_lock lock{state.mutex};
                    state.compute_layouts += std::max<size_t>(1, load.layouts);
                    state.incomplete.insert(state.incomplete.end(), load.incomplete.begin(),
                                            load.incomplete.end());
                    state.copies.insert(state.copies.end(), load.copies.begin(), load.copies.end());
                    if (entries.empty()) {
                        built_one();
                        return {};
                    }
                    return [this, &state, &built_one, stop_loading,
                            entries = std::move(entries)]() mutable {
                        for (auto& [lookup, entry] : entries) {
                            if (stop_loading.stop_requested()) {
                                break;
                            }
                            const auto begin = std::chrono::steady_clock::now();
                            entry.pipeline->Build();
                            const auto elapsed = std::chrono::steady_clock::now() - begin;
                            std::scoped_lock driver_lock{state.mutex};
                            state.driver_builds.Add(elapsed);
                            if (CacheBuiltComputePipeline(compute_cache, lookup,
                                                          std::move(entry))) {
                                ++state.compute_built;
                            }
                        }
                        std::scoped_lock driver_lock{state.mutex};
                        built_one();
                    };
                },
            },
            &boot);
    }
    compute_keys.clear();
    for (const auto& [index, key] : boot_graphics) {
        ++state.total;
        const CacheV2::LogRecord& record = *records[index];
        jobs.Submit(
            {
                .priority = ShaderJobPriority::Soon,
                .cpu_bytes = TranslationBytes(record.payload.size()),
                .driver_bytes = DriverCompileBytes,
                .cpu = [this, &state, &built_one, &pipeline_record, &unreadable, &record, index,
                        key](VideoCommon::ShaderJobContext& context)
                    -> VideoCommon::ShaderDriverStage {
                    std::unique_ptr<GraphicsPipeline> pipeline;
                    bool incomplete{};
                    if (!context.StopRequested()) {
                        try {
                            pipeline = TranslateCachedGraphics(record.payload, key,
                                                               state.statistics.get(), incomplete);
                        } catch (const std::ios_base::failure& e) {
                            unreadable(record, e.what());
                        }
                    }
                    if (!pipeline) {
                        std::scoped_lock lock{state.mutex};
                        if (incomplete) {
                            state.incomplete_graphics.emplace_back(key.Hash(),
                                                                   pipeline_record(index));
                        }
                        built_one();
                        return {};
                    }
                    return [this, &state, &built_one, key,
                            pipeline = std::move(pipeline)]() mutable {
                        const auto begin = std::chrono::steady_clock::now();
                        pipeline->Build();
                        const auto elapsed = std::chrono::steady_clock::now() - begin;
                        std::scoped_lock lock{state.mutex};
                        state.driver_builds.Add(elapsed);
                        state.graphics_built += pipeline->Failed() ? 0 : 1;
                        graphics_cache.emplace(key, std::move(pipeline));
                        built_one();
                    };
                },
            },
            &boot);
    }
    boot_graphics.clear();

    const auto add_to_prebuild = [this](PrebuildRecord& record,
                                        VideoCommon::ShaderJobHandle* job = nullptr) {
        const GraphicsPipelineCacheKey key = record.key;
        const u64 cpu_bytes = TranslationBytes(record.payload_size);
        scheduled_prebuild->Add(
            key, cpu_bytes, DriverCompileBytes,
            [this, record = std::move(record)]() mutable {
                if (record.payload.empty()) {
                    auto read = CacheV2::ReadRecordPayload(cache_v2->Writer().File(),
                                                           RecordKind::Graphics, record.record_key,
                                                           record.offset, record.payload_size);
                    if (!read) {
                        return std::unique_ptr<GraphicsPipeline>{};
                    }
                    record.payload = std::move(*read);
                }
                bool incomplete{};
                try {
                    auto pipeline = TranslateCachedGraphics(record.payload, record.key, nullptr,
                                                            incomplete);
                    if (incomplete) {
                        std::scoped_lock lock{incomplete_prebuilds_mutex};
                        incomplete_prebuilds.insert(record.key.Hash());
                    }
                    return pipeline;
                } catch (const std::ios_base::failure&) {
                    return std::unique_ptr<GraphicsPipeline>{};
                }
            },
            job);
    };
    // See PrebuildStartsWithBootBuilds. The older sessions' pipelines come first.
    const bool prebuild_with_boot = PrebuildStartsWithBootBuilds(
        precache, use_vulkan_pipeline_cache && !device.CanReadPipelineCacheDuringBuilds());
    const size_t deferred_pipelines = prebuild.size();
    std::vector<VideoCommon::ShaderJobHandle> older_jobs;
    const auto start_prebuild = [&] {
        for (size_t index = 0; index < prebuild.size(); ++index) {
            VideoCommon::ShaderJobHandle job;
            add_to_prebuild(prebuild[index], index < older_admitted ? &job : nullptr);
            if (job) {
                older_jobs.push_back(std::move(job));
            }
        }
        prebuild.clear();
        if (deferred_pipelines != 0) {
            prebuild_load_begin = load_begin;
        }
    };
    // Loading Shaders goes on while the older sessions' pipelines build, until the load has run
    // OlderUsedPipelinesWait.
    const auto await_older = [&] {
        if (older_jobs.empty()) {
            return;
        }
        size_t older_built = 0;
        while (!stop_loading.stop_requested()) {
            older_built = static_cast<size_t>(std::ranges::count_if(
                older_jobs, [](const VideoCommon::ShaderJobHandle& job) { return job.Ready(); }));
            callback(VideoCore::LoadCallbackStage::Build, state.built + older_built,
                     state.total + older_jobs.size());
            if (older_built == older_jobs.size() ||
                std::chrono::steady_clock::now() - load_begin >= OlderUsedPipelinesWait) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds{100});
        }
        LOG_INFO(Render_Vulkan,
                 "Shader cache v2: {} of the {} pipelines only older sessions used built before "
                 "the game started, {:.1f} s into the load; the rest keep building in the "
                 "background",
                 older_built, older_jobs.size(),
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - load_begin)
                     .count());
    };
    if (prebuild_with_boot) {
        start_prebuild();
    }

    LOG_INFO(Render_Vulkan, "Total Pipeline Count: {}", state.total);
    if (kept_pipelines != 0) {
        LOG_INFO(Render_Vulkan,
                 "Unused graphics pipelines are destroyed only past {} built{}", kept_pipelines,
                 build_all ? "; all cached ones are built at boot up to that" : "");
    }
    {
        std::scoped_lock lock{state.mutex};
        state.older_used = older_jobs.size();
        callback(VideoCore::LoadCallbackStage::Build, state.built, state.total + state.older_used);
        state.has_loaded = true;
    }
    boot.Wait();
    if (prebuild_with_boot) {
        await_older();
    }
    {
        const size_t used_sessions = std::min<size_t>(
            static_cast<size_t>(std::ranges::count_if(
                log->parsed.live,
                [](const CacheV2::LogRecord& record) { return record.kind == RecordKind::Used; })),
            MaxUsedPipelineAge(device));
        const std::string chosen =
            used_pipelines.empty() ? fmt::format("no used list: the first {} graphics records",
                                                 MaxPipelinesWithoutUsedList)
                                   : fmt::format("the used list of {} pipelines from {} sessions",
                                                 used_pipelines.size(), used_sessions);
        LOG_INFO(
            Render_Vulkan,
            "Shader cache v2 boot load{}: {:.1f} s, {} of {} compute and {} of {} graphics "
            "pipelines built ({}{}), {} only older sessions used and {} more cached graphics "
            "pipelines skipped at boot, {} admitted for background prebuild (older sessions' "
            "first, then newest first), {} left for their first draw (prebuild limit {}); driver "
            "build times: {}",
            stop_loading.stop_requested() ? " stopped" : "",
            std::chrono::duration<double>(std::chrono::steady_clock::now() - load_begin).count(),
            state.compute_built, state.compute_layouts, state.graphics_built,
            queued_graphics, chosen,
            build_all ? fmt::format(", {} more by build_all_cached_shaders", queued_spare) : "",
            older_admitted + older_left, skipped_pipelines, deferred_pipelines,
            older_left + skipped_pipelines - (deferred_pipelines - older_admitted),
            prebuild_limit, state.driver_builds.Summary());
    }

    std::vector<DuplicateGraphicsRecord> no_duplicates;
    AddIncompleteGraphics(state.incomplete_graphics, no_duplicates, disk_pipelines,
                          state.incomplete);
    // The records the load never chooses go by tombstones, and the log is compacted once a
    // quarter of it is records no load reads: once the prebuild read its records by offset.
    bool compact = false;
    if (!stop_loading.stop_requested()) {
        for (const auto* removed : {&state.incomplete, &state.copies}) {
            for (const VideoCommon::PipelineRecord& record : *removed) {
                const CacheV2::LogRecord& read = *records[record.begin];
                cache_v2->Writer().Append(RecordKind::Tombstone, read.key,
                                          CacheV2::TombstonePayload(read.kind));
            }
        }
        const CacheV2::LogStats& stats = log->parsed.stats;
        compact = stats.dead_bytes != 0 && stats.dead_bytes >= stats.file_size / 4;
    }
    records.clear();
    log.reset();

    // The boot builds have all ended (boot.Wait), and where reading the driver cache during a
    // build crashes the prebuild has not started yet (see PrebuildStartsWithBootBuilds).
    if (use_vulkan_pipeline_cache) {
        SerializeVulkanPipelineCache(vulkan_pipeline_cache_filename, vulkan_pipeline_cache,
                                     CACHE_VERSION);
        size_t size = 0;
        vulkan_pipeline_cache.Read(&size, nullptr);
        last_cache_size.store(size, std::memory_order_relaxed);
        last_flush = std::chrono::steady_clock::now();
    }
    if (state.statistics) {
        state.statistics->Report();
    }
    if (StutterTrace::Enabled()) {
        const auto bytes = [](const std::filesystem::path& path) {
            std::error_code error;
            const auto size = std::filesystem::file_size(path, error);
            return error ? std::uintmax_t{0} : size;
        };
        StutterTrace::SetCacheFile(Common::FS::PathToUTF8String(pipeline_cache_filename));
        StutterTrace::BootMarker(
            "shader_load_end",
            fmt::format("seconds={:.3f} graphics_records={} compute_records={} queued={} skipped={} "
                        "deferred={} older_used={} cache_bytes={} driver_cache_bytes={}",
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - load_begin)
                            .count(),
                        graphics_records, compute_records, state.total, skipped_pipelines,
                        deferred_pipelines, older_admitted + older_left,
                        bytes(pipeline_cache_filename), bytes(vulkan_pipeline_cache_filename)));
    }
    if (precache && !stop_loading.stop_requested()) {
        PrecacheShaders(title_id, stop_loading, callback);
    }
    if (stop_loading.stop_requested()) {
        scheduled_prebuild.reset();
        return;
    }
    if (!prebuild_with_boot) {
        start_prebuild();
        await_older();
    }
    if (compact) {
        scheduled_prebuild->AfterTranslations([this] { cache_v2->Writer().Compact(); });
    }
}

namespace {
/// The precache marker's variant: the build's SPIR-V emission stamp and the settings that change
/// what the driver gets for a precache build. Resolution scaling bakes the scale into the
/// rescaling code of the shaders; the loop safety checks and the bloom fix change the SPIR-V; the
/// debug setting adds a create flag. `persisted`: whether the builds outlive the run, so neither
/// the marker nor the progress of a run whose builds were dropped is taken by one that keeps them.
u64 WarmVariant(bool persisted) {
    const auto& resolution = Settings::values.resolution_info;
    const std::array<u64, 8> inputs{
        VideoCommon::ShaderWarm::EmissionStamp(),
        resolution.active ? 1ULL : 0ULL,
        resolution.up_scale,
        resolution.down_shift,
        Settings::values.disable_shader_loop_safety_checks.GetValue() ? 1ULL : 0ULL,
        Settings::values.fix_bloom_effects.GetValue() ? 1ULL : 0ULL,
        Settings::values.renderer_debug.GetValue() ? 1ULL : 0ULL,
        persisted ? 1ULL : 0ULL,
    };
    return Common::CityHash64(reinterpret_cast<const char*>(inputs.data()), sizeof(inputs));
}
} // Anonymous namespace

void PipelineCache::ComputePrecompile(
    u64 title_id, std::span<const VideoCommon::ShaderCacheV2::LogRecord* const> plan,
    std::stop_token stop_loading) {
    namespace ShaderWarm = VideoCommon::ShaderWarm;
    namespace CacheV2 = VideoCommon::ShaderCacheV2;
    const auto begin = std::chrono::steady_clock::now();
    // A program from the game files records no reads. Its storage pointer slots get the answers
    // the title's recorded compute pipelines gave for the same slots (the most common one), so a
    // program of a family whose other members were recorded reads its pointers as they did.
    std::unordered_map<u64, std::array<u32, 2>> slot_votes;
    size_t template_records = 0;
    for (const CacheV2::LogRecord* const record : plan) {
        if (record->kind != CacheV2::RecordKind::Compute) {
            continue;
        }
        Common::UniqueFunction<void, std::istream&, FileEnvironment> read_compute{
            [&](std::istream& file, FileEnvironment env) {
                ComputePipelineCacheKey key;
                file.read(reinterpret_cast<char*>(&key), sizeof(key));
                for (const auto& [slot, mapped] : env.StoragePointerTypes()) {
                    ++slot_votes[slot][mapped != 0 ? 1 : 0];
                }
                ++template_records;
            }};
        Common::UniqueFunction<void, std::istream&, std::vector<FileEnvironment>> read_graphics{
            [](std::istream&, std::vector<FileEnvironment>) {
                throw std::ios_base::failure("Graphics pipeline in a compute record");
            }};
        try {
            VideoCommon::ReadPipelinePayload(record->payload, read_compute, read_graphics);
        } catch (const std::exception&) {
            // A damaged record gives no answers
        }
    }
    Common::unordered_map<u64, u8> pointer_slots;
    for (const auto& [slot, votes] : slot_votes) {
        if (votes[0] != votes[1]) {
            pointer_slots.emplace(slot, votes[1] > votes[0] ? u8{1} : u8{0});
        }
    }
    GuessMissing guess{};
    guess.storage_pointer_slots = &pointer_slots;
    LOG_INFO(Render_Vulkan,
             "COMPUTE PRECOMPILE: storage pointer answers for {} slots from {} compute records",
             pointer_slots.size(), template_records);
    const std::filesystem::path warm_file = ShaderWarm::ComputeWarmPath(title_id);
    // The precache file of the compute programs comes from the inventory pass over the game files
    // (BuildPredictInventory), which writes it with this switch on. Built again only when it is
    // missing or of another cache or builder version; its marker then says whether this driver
    // and build compiled it already.
    if (const auto stale = ShaderWarm::WarmFilesStale(warm_file)) {
        LOG_INFO(Render_Vulkan, "COMPUTE PRECOMPILE: precache file {}, reading the game files",
                 *stale);
        if (!ShaderWarm::EnsurePredictInventory() || ShaderWarm::WarmFilesStale(warm_file)) {
            LOG_WARNING(Render_Vulkan, "COMPUTE PRECOMPILE: no precache file from the game files");
            return;
        }
    }
    // The same builds as the precache before the game starts (precache_shaders), whatever that
    // setting says: each program translated with the guessed environment and compiled once, so
    // the driver's cache (and the pipeline binaries) hold it.
    PrecacheShaders(title_id, stop_loading, {}, &guess);
    LOG_INFO(Render_Vulkan, "COMPUTE PRECOMPILE done in {:.1f} s",
             std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
}

void PipelineCache::PrecacheShaders(u64 title_id, std::stop_token stop_loading,
                                    const VideoCore::DiskResourceLoadCallback& callback,
                                    const GuessMissing* guess_override) {
    namespace ShaderWarm = VideoCommon::ShaderWarm;
    std::vector<PrecacheJob> jobs;
    std::atomic<size_t> no_layout{};
    const std::filesystem::path warm_file = ShaderWarm::ComputeWarmPath(title_id);
    const std::string path = Common::FS::PathToUTF8String(warm_file);
    // The pipelines built here outlive the run only in the driver's own cache or in the Vulkan
    // pipeline cache saved below; progress is recorded and reused only then. Progress kept in the
    // Vulkan pipeline cache is written once that cache is saved, and read only when this boot's
    // cache was read back from the file.
    const bool driver_cache = device.DriverCachesPipelines();
    const bool vulkan_cache = use_vulkan_pipeline_cache && !vulkan_pipeline_cache_filename.empty();
    const bool persisted = driver_cache || vulkan_cache;
    const bool progress_kept = driver_cache || (vulkan_cache && vulkan_pipeline_cache_restored);
    const auto stamp = [&](u64 entries) {
        return ShaderWarm::CurrentWarmStamp(warm_file, entries, device.GetDriverVersion(),
                                            device.GetDeviceID(), CACHE_VERSION,
                                            WarmVariant(persisted));
    };
    // Compute programs of the precache file, unless a matching marker says they were built.
    size_t file_entries = 0;
    bool compute_pending = false;
    std::error_code ec;
    const auto current = stamp(0);
    const auto marker = ShaderWarm::ReadWarmMarker(warm_file);
    // Built by a precache of the same file and driver that was skipped or stopped
    std::unordered_set<u64> built_before;
    std::vector<u64> job_keys;
    // Entries whose exact key the title's cache already holds: the warm hits of earlier play
    size_t in_cache = 0;
    if (!std::filesystem::exists(warm_file, ec)) {
        LOG_INFO(Render_Vulkan, "Shader precache: no precache file at {}", path);
    } else if (current && marker && marker->Matches(*current)) {
        LOG_INFO(Render_Vulkan, "Shader precache: compute programs already done for this driver");
    } else {
        if (current && progress_kept) {
            built_before = ShaderWarm::ReadWarmProgress(warm_file, *current);
        }
        // Read the whole file here (its own reader: the disk cache loader deletes files it rejects).
        try {
            std::ifstream file(warm_file, std::ios::binary | std::ios::ate);
            file.exceptions(std::ifstream::failbit);
            const auto end{file.tellg()};
            file.seekg(0, std::ios::beg);
            std::array<char, 8> magic;
            u32 version{};
            file.read(magic.data(), magic.size())
                .read(reinterpret_cast<char*>(&version), sizeof(version));
            constexpr std::array<char, 8> expected_magic{'y', 'u', 'z', 'u', 'c', 'a', 'c', 'h'};
            // The file holds environments only, which read the same in every compatible version:
            // one from an older version is built again under this one (the marker carries it).
            const auto& compatible = VideoCommon::CompatibleVulkanPipelineCacheVersions;
            if (magic != expected_magic ||
                (version != CACHE_VERSION &&
                 std::ranges::find(compatible, version) == compatible.end())) {
                LOG_WARNING(Render_Vulkan,
                            "Shader precache: {} is a version {} file, not {} or a compatible "
                            "one; pre-compile the game's shaders again",
                            path, version, CACHE_VERSION);
                throw std::runtime_error("wrong version");
            }
            while (file.tellg() != end) {
                u32 num_envs{};
                file.read(reinterpret_cast<char*>(&num_envs), sizeof(num_envs));
                FileEnvironment env;
                env.Deserialize(file, end);
                if (num_envs != 1 || env.ShaderStage() != Shader::Stage::Compute) {
                    LOG_WARNING(Render_Vulkan, "Shader precache: unexpected entry in {}", path);
                    throw std::runtime_error("unexpected entry");
                }
                ComputePipelineCacheKey key;
                file.read(reinterpret_cast<char*>(&key), sizeof(key));
                ++file_entries;
                // Programs already in the disk cache were built above, and those an earlier
                // precache built before it was skipped are in the driver's cache; leave them out.
                const auto lookup = RecordLookupKey(key, env);
                if (FindComputePipeline(compute_cache, lookup) != compute_cache.end()) {
                    ++in_cache;
                    continue;
                }
                // Two layouts of one key are two programs (old progress entries match neither)
                const u64 progress_key{lookup.Hash()};
                if (built_before.contains(progress_key)) {
                    continue;
                }
                job_keys.push_back(progress_key);
                const u64 cpu_bytes = TranslationBytes(env.MemorySize());
                jobs.push_back({
                    .translate = [this, lookup, &no_layout, guess_override,
                                  env = std::move(env)]() mutable -> Common::UniqueFunction<bool> {
                        static const GuessMissing guess{};
                        env.SetGuessMissing(guess_override != nullptr ? guess_override : &guess);
                        ShaderPools pools;
                        t_compute_spirv_tag = "pre";
                        SCOPE_EXIT {
                            t_compute_spirv_tag = "run";
                        };
                        const auto translate_begin = std::chrono::steady_clock::now();
                        auto entry = CreateComputePipeline(pools, lookup, env, nullptr, false);
                        const bool log = ComputeSpirvLogFile() != nullptr;
                        if (log) {
                            const auto wg = env.WorkgroupSize();
                            LogComputeLine(fmt::format(
                                "preenv shader={:016x} ok={} translate_ms={:.1f} lm={} sm={} "
                                "wg={},{},{} tb={} failure={}",
                                lookup.key.unique_hash, entry.pipeline != nullptr,
                                std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - translate_begin)
                                    .count(),
                                env.LocalMemorySize(), env.SharedMemorySize(), wg[0], wg[1],
                                wg[2], env.TextureBoundBuffer(), entry.failure));
                        }
                        auto pipeline = std::move(entry.pipeline);
                        if (!pipeline) {
                            no_layout += env.LacksLocalMemoryLayout() ? 1 : 0;
                            return {};
                        }
                        return [pipeline = std::move(pipeline), log,
                                hash = lookup.key.unique_hash] {
                            const auto build_begin = std::chrono::steady_clock::now();
                            pipeline->Build();
                            if (log) {
                                LogComputeLine(fmt::format(
                                    "prebuild shader={:016x} bound={} driver_ms={:.1f}", hash,
                                    pipeline->IsBound(),
                                    std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() - build_begin)
                                        .count()));
                            }
                            return pipeline->IsBound();
                        };
                    },
                    .cpu_bytes = cpu_bytes,
                });
            }
            compute_pending = true;
        } catch (const std::exception& e) {
            LOG_WARNING(Render_Vulkan, "Shader precache: reading {} failed: {}", path, e.what());
            jobs.clear();
            job_keys.clear();
            file_entries = 0;
        }
    }
    if (jobs.empty() && !compute_pending) {
        LOG_INFO(Render_Vulkan, "Shader precache: nothing to precache");
        return;
    }

    const auto begin = std::chrono::steady_clock::now();
    const size_t num_threads = GetTotalPipelineWorkers();
    std::vector<u8> built(jobs.size());
    std::atomic<size_t> done{};
    bool skipped = false;
    LOG_INFO(Render_Vulkan,
             "Shader precache: {} of {} compute programs to build on {} threads ({} of the "
             "title's {} cached compute pipelines in the file, {} built by an earlier precache)",
             jobs.size(), file_entries, num_threads, in_cache, compute_cache.size(),
             built_before.size());
    VideoCommon::StutterTrace::BootMarker("precache_begin", fmt::format("jobs={}", jobs.size()));
    if (!jobs.empty()) {
        // Background jobs of the shader workers, each built and destroyed: only the driver's
        // cache keeps it.
        const VideoCommon::ShaderJobBatch batch = shader_jobs->CreateBatch();
        for (size_t index = 0; index < jobs.size(); ++index) {
            shader_jobs->Submit(
                {
                    .priority = VideoCommon::ShaderJobPriority::Background,
                    .cpu_bytes = jobs[index].cpu_bytes,
                    .driver_bytes = DriverCompileBytes,
                    .cpu = [&built, &done, index, translate = std::move(jobs[index].translate)](
                               VideoCommon::ShaderJobContext& context) mutable
                    -> VideoCommon::ShaderDriverStage {
                        Common::UniqueFunction<bool> build;
                        if (!context.StopRequested()) {
                            try {
                                build = translate();
                            } catch (const std::exception& e) {
                                LOG_DEBUG(Render_Vulkan, "Shader precache: {}", e.what());
                            }
                        }
                        translate = {};
                        if (!build) {
                            done.fetch_add(1);
                            return {};
                        }
                        return [&built, &done, index, build = std::move(build)]() mutable {
                            try {
                                built[index] = build();
                            } catch (const std::exception& e) {
                                LOG_DEBUG(Render_Vulkan, "Shader precache: {}", e.what());
                            }
                            done.fetch_add(1);
                        };
                    },
                },
                &batch);
        }
        while (!batch.Idle()) {
            if (stop_loading.stop_requested() || ShaderWarm::TakeSkipWarm()) {
                // The builds not started are dropped; the running ones end first.
                shader_jobs->Cancel(batch);
                skipped = true;
                break;
            }
            if (callback) {
                callback(VideoCore::LoadCallbackStage::Warm, done, jobs.size());
            }
            std::this_thread::sleep_for(std::chrono::milliseconds{100});
        }
        batch.Wait();
    }
    const size_t total_built = static_cast<size_t>(std::count(built.begin(), built.end(), u8{1}));
    if (compute_pending && !skipped) {
        // Programs without a local memory layout count as done: the file records none, so no
        // later precache translates them either.
        if (const auto stamp_done = stamp(file_entries)) {
            ShaderWarm::WriteWarmMarker(warm_file, *stamp_done);
        }
        std::filesystem::remove(ShaderWarm::WarmProgressPath(warm_file), ec);
    }
    std::function<void()> commit_progress;
    if (compute_pending && skipped && current && persisted && total_built != 0 &&
        !stop_loading.stop_requested()) {
        // A closed load saves no Vulkan pipeline cache below.
        for (size_t index = 0; index < jobs.size(); ++index) {
            if (built[index]) {
                built_before.insert(job_keys[index]);
            }
        }
        commit_progress = [warm_file, at = *current, keys = std::move(built_before)] {
            ShaderWarm::WriteWarmProgress(warm_file, at, keys);
        };
        if (!vulkan_cache) {
            commit_progress();
            commit_progress = {};
        }
    }
    if (!stop_loading.stop_requested() && total_built != 0) {
        // Without this, the builds reach the file only at the next boot, game change or clean
        // close, and are lost if the app ends otherwise.
        QueueVulkanPipelineCacheSave(std::move(commit_progress));
    }
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    LOG_INFO(Render_Vulkan,
             "Shader precache: {}, {} built, {} failed ({} without a local memory layout, left "
             "for their first dispatch), {} not reached, {:.1f} s",
             stop_loading.stop_requested() ? "stopped" : (skipped ? "skipped" : "finished"),
             total_built, done - total_built, no_layout.load(),
             jobs.size() - std::min(jobs.size(), done.load()), seconds);
    VideoCommon::StutterTrace::BootMarker(
        "precache_end", fmt::format("built={} seconds={:.3f}", total_built, seconds));
}

void PipelineCache::QueueVulkanPipelineCacheFlush() {
    if (!use_vulkan_pipeline_cache || vulkan_pipeline_cache_filename.empty() ||
        !device.CanReadPipelineCacheDuringBuilds()) {
        return;
    }
    if (++pipelines_since_flush < VULKAN_CACHE_FLUSH_PIPELINES) {
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    const auto megabytes = last_cache_size.load(std::memory_order_relaxed) / (1024 * 1024);
    const std::chrono::seconds interval{
        std::max<size_t>(VULKAN_CACHE_FLUSH_MIN_SECONDS, megabytes)};
    if (last_flush.time_since_epoch().count() != 0 && now - last_flush < interval) {
        return;
    }
    if (flush_in_flight.exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    pipelines_since_flush = 0;
    last_flush = now;
    serialization_thread.QueueWork([this] {
        SerializeVulkanPipelineCache(vulkan_pipeline_cache_filename, vulkan_pipeline_cache,
                                     CACHE_VERSION);
        size_t size = 0;
        vulkan_pipeline_cache.Read(&size, nullptr);
        last_cache_size.store(size, std::memory_order_relaxed);
        flush_in_flight.store(false, std::memory_order_release);
    });
}

void PipelineCache::QueueVulkanPipelineCacheSave(std::function<void()> after_save) {
    if (!use_vulkan_pipeline_cache || vulkan_pipeline_cache_filename.empty()) {
        return;
    }
    const auto save = [this, after_save = std::move(after_save)] {
        bool whole = false;
        if (!SerializeVulkanPipelineCache(vulkan_pipeline_cache_filename, vulkan_pipeline_cache,
                                          CACHE_VERSION, &whole)) {
            return;
        }
        // What the precache recorded vouches for its builds: only a whole save holds them all.
        if (after_save && whole) {
            after_save();
        }
        size_t size = 0;
        vulkan_pipeline_cache.Read(&size, nullptr);
        last_cache_size.store(size, std::memory_order_relaxed);
        LOG_INFO(Render_Vulkan, "Driver pipeline cache saved after the shader precache, {} bytes",
                 size);
    };
    // Here the precache's builds have ended and the prebuild has not started (see
    // PrebuildStartsWithBootBuilds), so no build runs while this thread reads the cache.
    if (!device.CanReadPipelineCacheDuringBuilds()) {
        save();
        return;
    }
    // Not skipped when a timed flush is in flight: that one may have read the cache before the
    // stage's last builds. The serialization thread runs the two one after the other.
    serialization_thread.QueueWork(save);
}

namespace {
// EDEN_NX2_PIPELINE_DIFF=1: for a new graphics pipeline whose shaders an earlier one uses too,
// log which parts of the fixed state differ from that one (finds state that splits the same
// draws into many pipelines, each translated on the GPU thread).
void ReportNewPipelineKey(const GraphicsPipelineCacheKey& key) {
    static const bool enabled = std::getenv("EDEN_NX2_PIPELINE_DIFF") != nullptr;
    if (!enabled) {
        return;
    }
    static std::mutex mutex;
    std::scoped_lock lock{mutex};
    static std::unordered_map<u64, GraphicsPipelineCacheKey> last_by_shaders;
    static u32 logged{};
    const u64 shaders = Common::CityHash64(reinterpret_cast<const char*>(key.unique_hashes.data()),
                                           sizeof(key.unique_hashes));
    const auto [it, first] = last_by_shaders.try_emplace(shaders, key);
    if (first) {
        return;
    }
    const FixedPipelineState& now = key.state;
    const FixedPipelineState& before = it->second.state;
    std::string diffs;
    if (now.raw1 != before.raw1) diffs += fmt::format(" raw1^{:#x}", now.raw1 ^ before.raw1);
    if (now.raw2 != before.raw2) diffs += fmt::format(" raw2^{:#x}", now.raw2 ^ before.raw2);
    if (now.color_formats != before.color_formats) {
        diffs += fmt::format(" color_formats {:02x} -> {:02x}", fmt::join(before.color_formats, ""),
                             fmt::join(now.color_formats, ""));
    }
    if (now.alpha_test_ref != before.alpha_test_ref) {
        diffs += fmt::format(" alpha_test_ref {:#x} -> {:#x} (func {})", before.alpha_test_ref,
                             now.alpha_test_ref, now.alpha_test_func.Value());
    }
    if (now.point_size != before.point_size) {
        diffs += fmt::format(" point_size {:#x} -> {:#x}", before.point_size, now.point_size);
    }
    if (now.viewport_swizzles != before.viewport_swizzles) diffs += " viewport_swizzles";
    if (now.attribute_types != before.attribute_types) {
        diffs += fmt::format(" attribute_types^{:#x}", now.attribute_types ^ before.attribute_types);
    }
    if (std::memcmp(&now.dynamic_state, &before.dynamic_state, sizeof(now.dynamic_state)) != 0) {
        diffs += " dynamic_state";
    }
    if (now.driver_id != before.driver_id || now.driver_version != before.driver_version) {
        diffs += " driver";
    }
    const size_t size = now.Size();
    if (diffs.empty() && size > offsetof(FixedPipelineState, attachments)) {
        diffs = fmt::format(" past attachments (key size {})", size);
    }
    it->second = key;
    if (logged++ < 400) {
        LOG_INFO(Render_Vulkan, "New pipeline for known shaders {:016x} differs in:{}", shaders,
                 diffs.empty() ? std::string{" nothing in the key prefix"} : diffs);
    }
}

// Without VK_EXT_mesh_shader: logs, once per shader set, what a skipped task/mesh pipeline would
// need from an emulation (task stage, per-primitive outputs, topology, output sizes).
template <typename Programs>
void ReportUnsupportedMeshPipeline(const GraphicsPipelineCacheKey& key, const Programs& programs) {
    static std::mutex mutex;
    static std::unordered_set<u64> seen;
    static u32 with_task{}, per_primitive{}, non_triangle{}, total{};
    u64 shaders{};
    for (const u64 hash : key.unique_hashes) {
        shaders = shaders * 31 + hash;
    }
    std::scoped_lock lock{mutex};
    if (!seen.insert(shaders).second) {
        return;
    }
    const Shader::IR::Program* task{};
    const Shader::IR::Program* mesh{};
    bool has_pixel{};
    for (size_t index = 0; index < programs.size(); ++index) {
        if (key.unique_hashes[index] == 0) {
            continue;
        }
        const auto& program{programs[index]};
        if (program.stage == Shader::Stage::Task) {
            task = &program;
        } else if (program.stage == Shader::Stage::Mesh) {
            mesh = &program;
        } else if (program.stage == Shader::Stage::Fragment) {
            has_pixel = true;
        }
    }
    ++total;
    if (mesh == nullptr) {
        LOG_WARNING(Render_Vulkan, "Mesh emulation survey: pipeline {:016x} without a mesh stage",
                    shaders);
        return;
    }
    const auto& info{mesh->mesh};
    u32 position{}, generic{}, other{};
    std::string others;
    for (const u32 line : info.vertex_lines) {
        const auto attribute{static_cast<Shader::IR::Attribute>(line)};
        if (attribute >= Shader::IR::Attribute::PositionX &&
            attribute <= Shader::IR::Attribute::PositionW) {
            ++position;
        } else if (Shader::IR::IsGeneric(attribute)) {
            ++generic;
        } else {
            ++other;
            others += fmt::format(" {}", line);
        }
    }
    std::string primitive_attributes;
    for (const u32 line : info.primitive_lines) {
        primitive_attributes += fmt::format(" {}", line);
    }
    with_task += task != nullptr;
    per_primitive += !info.primitive_lines.empty();
    non_triangle += info.topology != 4;
    LOG_WARNING(Render_Vulkan,
                "Mesh emulation survey #{}: task={} (payload {} words, wg {}x{}x{}) mesh wg "
                "{}x{}x{} max_vertices={} max_primitives={} topology={} vertex_lines={} "
                "(position {} generic {} other {}:{}) primitive_lines={}:{} pixel={} | totals: "
                "task {} per-primitive {} non-triangle {}",
                total, task != nullptr, info.payload_words, task ? task->workgroup_size[0] : 0,
                task ? task->workgroup_size[1] : 0, task ? task->workgroup_size[2] : 0,
                mesh->workgroup_size[0], mesh->workgroup_size[1], mesh->workgroup_size[2],
                info.max_vertices, info.max_primitives, info.topology, info.vertex_lines.size(),
                position, generic, other, others, info.primitive_lines.size(), primitive_attributes,
                has_pixel, with_task, per_primitive, non_triangle);
}

void LogSkippedPipelineLookup(bool mesh) {
    if (mesh) {
        static std::atomic<u64> mesh_skipped{};
        if ((mesh_skipped.fetch_add(1, std::memory_order_relaxed) & 255) == 0) {
            LOG_INFO(Render_Vulkan, "Async shaders: {} mesh pipeline lookups skipped",
                     mesh_skipped.load(std::memory_order_relaxed));
        }
    }
    static std::atomic<u64> skipped{};
    if ((skipped.fetch_add(1, std::memory_order_relaxed) & 255) == 0) {
        // Counts lookups, not draws: a draw state can look its pipeline up more than once.
        LOG_INFO(Render_Vulkan, "Async shaders: {} pipeline lookups skipped for unbuilt pipelines",
                 skipped.load(std::memory_order_relaxed));
    }
}
} // Anonymous namespace

GraphicsPipeline* PipelineCache::CurrentGraphicsPipelineSlowPath() {
    namespace StutterTrace = VideoCommon::StutterTrace;
    const auto [pair, is_new]{graphics_cache.try_emplace(graphics_key)};
    auto& pipeline{pair->second};
    if (is_new) {
        const bool skip_mesh = scheduled_prebuild && SkipPendingMeshDraw();
        if (skip_mesh) {
            auto prebuilt = scheduled_prebuild->TryTakeReady(graphics_key);
            if (!prebuilt) {
                graphics_cache.erase(pair);
                LogSkippedPipelineLookup(true);
                return nullptr;
            }
            pipeline = std::move(*prebuilt);
        }
        ReportNewPipelineKey(graphics_key);
        if (scheduled_prebuild && !skip_mesh) {
            std::optional<std::chrono::steady_clock::duration> waited;
            pipeline = scheduled_prebuild->Take(graphics_key, &waited);
            if (waited) {
                ReportRuntimePipeline(RuntimeBuild::Prebuild, *waited);
            }
        }
        if (StutterTrace::Enabled()) {
            StutterTrace::CountLookup(pipeline ? StutterTrace::Lookup::GraphicsBackground
                                      : disk_pipelines.contains(graphics_key.Hash())
                                          ? StutterTrace::Lookup::GraphicsRecorded
                                          : StutterTrace::Lookup::GraphicsNew);
        }
        if (!pipeline) {
            const auto keep = evicted_pointer_slots.Take(graphics_key.Hash());
            const bool evicted = evicted_hashes.erase(graphics_key.Hash()) != 0;
            if (auto kept = kept_stages.Take(graphics_key)) {
                const auto begin = std::chrono::steady_clock::now();
                pipeline = RebuildGraphicsPipeline(std::move(*kept));
                ReportRuntimePipeline(RuntimeBuild::Kept, std::chrono::steady_clock::now() - begin);
                ++rebuilt_from_kept;
            } else {
                translated_again += evicted ? 1 : 0;
                pipeline = CreateGraphicsPipeline(keep ? &*keep : nullptr, evicted);
            }
        }
    } else if (StutterTrace::Enabled() && pipeline && !pipeline->WasUsed()) {
        StutterTrace::CountLookup(StutterTrace::Lookup::GraphicsPrebuilt);
    }
    if (!pipeline) {
        return nullptr;
    }
    constexpr auto save_interval = std::chrono::seconds{15};
    if (used_this_session.insert(pipeline.get()).second &&
        std::chrono::steady_clock::now() - used_pipelines_saved > save_interval) {
        SaveUsedPipelines();
    }
    if (current_pipeline) {
        current_pipeline->AddTransition(pipeline.get());
    }
    current_pipeline = pipeline.get();
    current_pipeline->MarkUsed(frame_count);
    return BuiltPipeline(current_pipeline);
}

void PipelineCache::TickFrame(bool allow_evict) {
    ++frame_count;
    native_wait_budget_us =
        static_cast<s64>(Settings::values.native_pipeline_wait_ms.GetValue()) * 1000;
    while (!evicted_pipelines.empty() && scheduler.IsFree(evicted_pipelines.front().first)) {
        evicted_pipelines.pop_front();
    }
    while (!retired_compute_pipelines.empty() &&
           scheduler.IsFree(retired_compute_pipelines.front().first) &&
           retired_compute_pipelines.front().second->IsBuildTaskDone()) {
        retired_compute_pipelines.pop_front();
    }
    constexpr u64 EvictCheckFrames = 600;
    if (allow_evict && frame_count % EvictCheckFrames == 0) {
        EvictUnusedPipelines();
    }
    constexpr u64 PrebuildCheckFrames = 60;
    if (prebuild_load_begin && scheduled_prebuild && frame_count % PrebuildCheckFrames == 0) {
        if (const auto outcome = scheduled_prebuild->Finished()) {
            LOG_INFO(Render_Vulkan,
                     "Background prebuild done {:.1f} s after the boot load began: {} built, {} "
                     "failed, {} taken by draws before they finished, {} built ones no draw has "
                     "taken yet; driver build times: {}",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                                   *prebuild_load_begin)
                         .count(),
                     outcome->built, outcome->failed, outcome->taken_unfinished,
                     outcome->unclaimed, outcome->driver_builds.Summary());
            prebuild_load_begin.reset();
        }
    }
}

void PipelineCache::EvictUnusedPipelines() {
    // Building a pipeline again on MoltenVK means a Metal compile mid-game, far dearer than the
    // rebuild cost below, so none are evicted there.
    if (device.IsMoltenVK() || frame_count <= EvictAfterFrames) {
        return;
    }
    // An evicted pipeline used again is translated again on the GPU thread (~8.5 ms) and built
    // from the driver's pipeline cache (2-3 ms on NVIDIA, a full compile on some AMD drivers), and
    // a place visited again after a few minutes needs hundreds of them at once (OoT: 8,158
    // rebuilt in 80 min, multi-second freezes). So they go only past the kept limit, least
    // recently used first; a prebuilt one no draw has used counts as used at boot.
    const u64 cutoff = frame_count - EvictAfterFrames;
    std::vector<GraphicsPipelineCacheKey> evict;
    if (const size_t kept = KeptPipelines(); kept != 0) {
        const size_t built = static_cast<size_t>(
            std::ranges::count_if(graphics_cache, [](const auto& entry) {
                return entry.second != nullptr && entry.second->IsBuilt();
            }));
        if (built <= kept) {
            return;
        }
        std::vector<GraphicsPipelineCacheKey> keys;
        std::vector<u64> last_uses;
        for (const auto& [key, pipeline] : graphics_cache) {
            if (pipeline != nullptr && pipeline.get() != current_pipeline && pipeline->IsBuilt() &&
                pipeline->LastUse() < cutoff) {
                keys.push_back(key);
                last_uses.push_back(pipeline->WasUsed() ? pipeline->LastUse() : 0);
            }
        }
        for (const size_t index : PipelinesToEvict(last_uses, built, kept)) {
            evict.push_back(keys[index]);
        }
    } else if (!Settings::values.build_all_cached_shaders.GetValue()) {
        size_t kept_prebuilt = 0;
        for (const auto& [key, pipeline] : graphics_cache) {
            if (pipeline == nullptr || pipeline.get() == current_pipeline ||
                !pipeline->IsBuilt() || pipeline->LastUse() >= cutoff) {
                continue;
            }
            if (!pipeline->WasUsed() && kept_prebuilt < MaxUnusedPrebuiltPipelines) {
                ++kept_prebuilt;
                continue;
            }
            evict.push_back(key);
        }
    }
    if (evict.empty()) {
        return;
    }
    const u64 tick = scheduler.CurrentTick();
    for (const GraphicsPipelineCacheKey& key : evict) {
        const auto it = graphics_cache.find(key);
        if (used_this_session.erase(it->second.get()) != 0) {
            used_and_evicted.insert(it->first.Hash());
        }
        evicted_hashes.insert(it->first.Hash());
        evicted_pointer_slots.Remember(it->first.Hash(), it->second->MappedPointers());
        KeptGraphicsStages kept = it->second->TakeKeptStages();
        const u64 bytes = kept.Bytes();
        kept_stages.Add(it->first, std::move(kept), bytes);
        evicted_pipelines.emplace_back(tick, std::move(it->second));
        graphics_cache.erase(it);
    }
    for (auto& [key, pipeline] : graphics_cache) {
        if (pipeline) {
            pipeline->ClearTransitions();
        }
    }
    LOG_INFO(Render_Vulkan,
             "Evicted {} graphics pipelines unused for {} frames, {} left; {} evicted ones kept "
             "for a rebuild ({} KiB), {} rebuilt from them and {} translated again since the last",
             evict.size(), EvictAfterFrames, graphics_cache.size(), kept_stages.Size(),
             kept_stages.Bytes() >> 10, rebuilt_from_kept, translated_again);
    rebuilt_from_kept = 0;
    translated_again = 0;
}

NativePendingMode PipelineCache::NativeMode() const {
    // EDEN_NX2_ASYNC_DISCARD=1: skip native work whose pipeline is still building instead of
    // waiting for it (experimental; the draw may be missing for a frame or more).
    /// Reads EDEN_NX2_ASYNC_DISCARD once and logs when it is on.
    static const bool discard_native = [] {
        const char* value = std::getenv("EDEN_NX2_ASYNC_DISCARD");
        const bool enabled = value != nullptr && value[0] == '1';
        if (enabled) {
            LOG_INFO(Render_Vulkan, "EDEN_NX2_ASYNC_DISCARD: native draws skip unbuilt pipelines");
        }
        return enabled;
    }();
    // The environment variable wins over the setting; the setting is read per call.
    if (discard_native) {
        return NativePendingMode::Skip;
    }
    switch (Settings::values.native_async_draws.GetValue()) {
    case Settings::NativeAsyncDraws::Bounded:
        return NativePendingMode::Bounded;
    case Settings::NativeAsyncDraws::Skip:
        return NativePendingMode::Skip;
    default:
        return NativePendingMode::Wait;
    }
}

void PipelineCache::LogBoundedWaits() {
    static auto window = std::chrono::steady_clock::now();
    if (std::chrono::steady_clock::now() - window <= std::chrono::seconds{10}) {
        return;
    }
    LOG_INFO(Render_Vulkan,
             "Bounded pipeline wait: {:.1f} ms spent in the last 10 s (budget {} ms per frame)",
             static_cast<double>(native_wait_used_us) / 1000.0,
             Settings::values.native_pipeline_wait_ms.GetValue());
    native_wait_used_us = 0;
    window = std::chrono::steady_clock::now();
}

bool PipelineCache::SkipPendingMeshDraw() const {
    return use_asynchronous_shaders && Settings::values.skip_unbuilt_mesh_draws.GetValue() &&
           maxwell3d->GetNativeMacroEngine().native_turing && maxwell3d->regs.IsMeshEnabled();
}

/// Returns `pipeline` when it is built or the current draw must wait for it, and nullptr when the
/// draw may be skipped while it builds. Each nullptr returned for an unbuilt pipeline is counted
/// for the log.
GraphicsPipeline* PipelineCache::BuiltPipeline(GraphicsPipeline* pipeline) noexcept {
    if (pipeline->IsBuilt()) {
        return pipeline;
    }
    if (!use_asynchronous_shaders) {
        return pipeline;
    }
    if (SkipPendingMeshDraw()) {
        LogSkippedPipelineLookup(true);
        return nullptr;
    }
    const auto& draw_state = maxwell3d->draw_manager.draw_state;
    const bool native = maxwell3d->GetNativeMacroEngine().native_turing;
    const NativePendingMode mode = native ? NativeMode() : NativePendingMode::Wait;
    const auto& regs = maxwell3d->regs;
    const bool mesh = regs.IsMeshEnabled();
    if (native && mesh && mode != NativePendingMode::Wait) {
        const bool emulated_mesh = pipeline->IsEmulatedMesh();
        const bool writes_storage = pipeline->WritesStorage();
        const bool counts_samples = regs.zpass_pixel_count_enable != 0;
        if (!NativeMeshAllowsSkip(emulated_mesh, writes_storage, counts_samples)) {
            if (!emulated_mesh) {
                static std::atomic<u32> logged{};
                if (logged.fetch_add(1, std::memory_order_relaxed) < 16) {
                    LOG_INFO(Render_Vulkan,
                             "Mesh pipeline {:016x} is still building and {}: its draw waits",
                             pipeline->Key().Hash(),
                             writes_storage ? "writes storage" : "the Z-pass counter is on");
                }
            }
            return pipeline;
        }
    }
    // A native draw counts as depth-tested only when every render target it writes color into
    // was first written in an earlier frame, which the title redraws every frame: Mario Kart World
    // bakes terrain once with depth-tested draws (b7980efd7), and a bound depth buffer alone
    // doesn't test (Eglantine #874).
    const auto writes_color = [&regs](u32 rt_index) {
        return rt_index < Maxwell::NumRenderTargets &&
               regs.rt[rt_index].format != Tegra::RenderTargetFormat::NONE &&
               regs.color_mask[regs.color_mask_common ? 0 : rt_index].raw != 0;
    };
    const bool depth_tested =
        native
            ? mode != NativePendingMode::Wait && regs.zeta_enable != 0 &&
                  regs.depth_test_enable != 0 &&
                  ColorWritesHaveHistory(
                      std::min<u32>(regs.rt_control.count,
                                    static_cast<u32>(Maxwell::NumRenderTargets)),
                      [&regs](u32 i) { return regs.rt_control.Map(i); }, writes_color,
                      [this](u32 rt_index) {
                          if (!VideoCommon::GpuSplit::LendsToRender()) {
                              return texture_cache.ColorTargetWrittenBeforeThisFrame(rt_index);
                          }
                          // An unlent draw's lookup asks GPURender's texture cache.
                          auto& split = VideoCommon::GpuSplit::Get();
                          split.NoteLookupLend();
                          bool written{};
                          split.LendRender([&] {
                              written = texture_cache.ColorTargetWrittenBeforeThisFrame(rt_index);
                          });
                          return written;
                      })
            : regs.zeta_enable != 0;
    // Native draws are judged by the heuristic only when a mode other than Wait is chosen.
    const bool can_discard = CanDiscardPendingDraw(
        native, depth_tested, draw_state.draw_element_count, draw_state.draw_element_count,
        native && mode != NativePendingMode::Wait);
    bool discard = can_discard;
    if (native) {
        switch (DecideNativePending(mode, can_discard, native_wait_budget_us)) {
        case NativeDrawAction::Wait:
            discard = false;
            break;
        case NativeDrawAction::Skip:
            discard = true;
            break;
        case NativeDrawAction::WaitTimed: {
            const bool built =
                WaitWithinBudget(native_wait_budget_us, native_wait_used_us,
                                 [&](std::chrono::microseconds timeout) {
                                     return pipeline->WaitBuilt(timeout);
                                 });
            LogBoundedWaits();
            if (built) {
                return pipeline;
            }
            discard = true;
            break;
        }
        }
    }
    if (discard) {
        LogSkippedPipelineLookup(mesh);
        return nullptr;
    }
    return pipeline;
}

bool PipelineCache::SkipUnbuiltDispatch(ComputePipeline& pipeline, bool outputs_hold_gpu_data) {
    if (!use_asynchronous_shaders) {
        return false;
    }
    // A skipped dispatch leaves its outputs as an earlier dispatch wrote them, and the frame reads
    // them: an older particle, skinning or culling result is a different picture, not a delay. So
    // a dispatch waits for its pipeline unless skipping was asked for by name (the Skip setting or
    // EDEN_NX2_ASYNC_DISCARD); the default Bounded wait applies to draws only.
    NativePendingMode mode = NativeMode();
    if (mode == NativePendingMode::Bounded) {
        mode = NativePendingMode::Wait;
    }
    switch (DecideNativePending(mode, outputs_hold_gpu_data, native_wait_budget_us)) {
    case NativeDrawAction::Wait:
        if (mode != NativePendingMode::Wait && pipeline.FirstWaitForBuild()) {
            LOG_INFO(Render_Vulkan,
                     "Compute pipeline {:016x} is still building: its dispatch waits, its outputs "
                     "hold no earlier shader results",
                     pipeline.ShaderHash());
        }
        return false;
    case NativeDrawAction::WaitTimed: {
        const bool built = WaitWithinBudget(native_wait_budget_us, native_wait_used_us,
                                            [&](std::chrono::microseconds timeout) {
                                                return pipeline.WaitBuilt(timeout);
                                            });
        LogBoundedWaits();
        if (built) {
            return false;
        }
        break;
    }
    case NativeDrawAction::Skip:
        break;
    }
    static std::atomic<u64> skipped{};
    if ((skipped.fetch_add(1, std::memory_order_relaxed) & 255) == 0) {
        LOG_INFO(Render_Vulkan, "Async shaders: {} compute dispatches skipped for unbuilt pipelines",
                 skipped.load(std::memory_order_relaxed));
    }
    return true;
}

std::unique_ptr<GraphicsPipeline> PipelineCache::RebuildGraphicsPipeline(KeptGraphicsStages kept) {
    std::array<const Shader::Info*, Maxwell::MaxShaderStage> infos{};
    for (size_t stage = 0; stage < infos.size(); ++stage) {
        infos[stage] = kept.infos[stage].get();
    }
    const u64 bytes = kept.Bytes();
    auto emit = [spirv = std::move(kept.spirv)] {
        std::array<std::vector<u32>, Maxwell::MaxShaderStage> code;
        for (size_t stage = 0; stage < code.size(); ++stage) {
            if (spirv[stage].empty()) {
                continue;
            }
            const std::vector<u8> data = Common::Compression::DecompressDataZSTD(spirv[stage]);
            code[stage].resize(data.size() / sizeof(u32));
            std::memcpy(code[stage].data(), data.data(), code[stage].size() * sizeof(u32));
        }
        return code;
    };
    auto pipeline = std::make_unique<GraphicsPipeline>(
        scheduler, buffer_cache, texture_cache, vulkan_pipeline_cache, pipeline_binaries.get(),
        &shader_notify, device, descriptor_pool, guest_descriptor_queue, descriptor_buffer_ring,
        BuildQueue(true, bytes), fragment_library_workers.get(), nullptr, render_pass_cache,
        graphics_key,
        std::array<std::vector<u32>, Maxwell::MaxShaderStage>{}, infos, std::move(emit),
        std::move(kept.mesh_emulation));
    pipeline->SetMappedPointers(std::move(kept.mapped_pointers));
    return pipeline;
}

std::unique_ptr<GraphicsPipeline> PipelineCache::CreateStoredGraphicsPipeline(
    std::span<Shader::Environment* const> envs, bool build, bool& hit,
    std::array<std::vector<u32>, 2>* stages, std::array<Shader::Info, 2>* stage_infos) {
    hit = false;
    const GraphicsPipelineCacheKey& key = graphics_key;
    const u64 hash = key.Hash();
    const std::string programs_text =
        fmt::format("s1:{:016x} s5:{:016x}", key.unique_hashes[1], key.unique_hashes[5]);
    const std::vector<StageStore::Entry> entries =
        stage_store->Find(key.unique_hashes[1], key.unique_hashes[5]);
    if (entries.empty()) {
        stage_store_counts.Add(StageStoreCounts::NotStored, hash, programs_text);
        return nullptr;
    }
    // Each stored read set in turn (recorded draws first, then the precompile's guesses); the
    // miss reported is the one that got furthest: reads, then the fixed state
    StageStoreCounts::Outcome miss = StageStoreCounts::ReadsDiffer;
    std::string miss_text;
    const auto note_miss = [&](StageStoreCounts::Outcome outcome, std::string text) {
        const auto rank = [](StageStoreCounts::Outcome o) {
            return o == StageStoreCounts::StateDiffers  ? 2
                   : o == StageStoreCounts::ReadsDiffer ? 1
                                                        : 0;
        };
        if (miss_text.empty() || rank(outcome) > rank(miss)) {
            miss = outcome;
            miss_text = std::move(text);
        }
    };
    const StageStore::Variant* match = nullptr;
    std::array<Shader::IR::Program, Maxwell::MaxShaderProgram> programs;
    Shader::Info vertex_info;
    Shader::Info pixel_info;
    for (size_t set = 0; set < entries.size() && match == nullptr; ++set) {
        const StageStore::Entry& candidate = entries[set];
        const std::string set_text = fmt::format("set {}/{}", set + 1, entries.size());
        // The live environments answer every read the precompile's translation made; the
        // answers stay in them for this pipeline's record
        bool replayed = true;
        try {
            for (size_t stage = 0; stage < 2 && replayed; ++stage) {
                std::string why;
                if (!candidate.reads[stage].Replay(*envs[stage], &why)) {
                    replayed = false;
                    note_miss(StageStoreCounts::ReadsDiffer,
                              fmt::format("{} {} {}: {}", programs_text,
                                          stage == 0 ? "vertex" : "pixel", set_text, why));
                }
            }
        } catch (const std::exception& e) {
            replayed = false;
            note_miss(StageStoreCounts::ReadsFailed,
                      fmt::format("{} {}: {}", programs_text, set_text, e.what()));
        }
        if (!replayed) {
            continue;
        }
        programs = {};
        candidate.skeletons[0].FillProgram(programs[1]);
        candidate.skeletons[1].FillProgram(programs[5]);
        if (const u32 set_limit = host_info.max_descriptor_set_storage_buffers; set_limit != 0) {
            const size_t storage_buffers =
                Shader::NumDescriptors(programs[1].info.storage_buffers_descriptors) +
                Shader::NumDescriptors(programs[5].info.storage_buffers_descriptors);
            if (!FitsStorageBufferSetLimit(storage_buffers, 0, set_limit)) {
                stage_store_counts.Add(StageStoreCounts::SetLimit, hash, programs_text);
                return nullptr;
            }
        }
        // This state's runtime info, made as CreateGraphicsPipeline makes it: the vertex stage's
        // from the programs as translated, the pixel stage's after the vertex stage was emitted
        size_t vertex_matches = 0;
        try {
            const std::vector<u8> vertex_runtime = StageStore::EncodeRuntimeInfo(
                MakeRuntimeInfo(programs, key, programs[1], nullptr, device));
            for (const StageStore::Variant& variant : candidate.variants) {
                if (variant.runtime_info[0] != vertex_runtime) {
                    continue;
                }
                ++vertex_matches;
                programs[1].info = StageStore::DecodeInfo(variant.final_info[0]);
                const std::vector<u8> pixel_runtime = StageStore::EncodeRuntimeInfo(
                    MakeRuntimeInfo(programs, key, programs[5], &programs[1], device));
                if (variant.runtime_info[1] != pixel_runtime) {
                    continue;
                }
                vertex_info = std::move(programs[1].info);
                pixel_info = StageStore::DecodeInfo(variant.final_info[1]);
                match = &variant;
                break;
            }
        } catch (const std::exception& e) {
            note_miss(StageStoreCounts::ReadsFailed,
                      fmt::format("{} {}: {}", programs_text, set_text, e.what()));
            continue;
        }
        if (match == nullptr) {
            // Which runtime info no stored variant has: the vertex stage's (attribute types,
            // point size, depth range) or, with a vertex match, the pixel stage's (early Z,
            // outputs)
            note_miss(StageStoreCounts::StateDiffers,
                      fmt::format("{} {}: {} variants, {} differs", programs_text, set_text,
                                  candidate.variants.size(),
                                  vertex_matches == 0 ? "vertex" : "pixel"));
        }
    }
    if (match == nullptr) {
        stage_store_counts.Add(miss, hash, miss_text);
        return nullptr;
    }
    hit = true;
    stage_store_counts.Add(StageStoreCounts::Hit, hash);
    if (!build) {
        if (stages != nullptr) {
            *stages = match->spirv;
        }
        if (stage_infos != nullptr) {
            *stage_infos = {std::move(vertex_info), std::move(pixel_info)};
        }
        return nullptr;
    }
    std::array<const Shader::Info*, Maxwell::MaxShaderStage> infos{};
    infos[0] = &vertex_info;
    infos[4] = &pixel_info;
    std::array<std::vector<u32>, Maxwell::MaxShaderStage> stage_spirv;
    stage_spirv[0] = match->spirv[0];
    stage_spirv[4] = match->spirv[1];
    VideoCommon::EvictedPointerSlots::Slots mapped_pointers;
    mapped_pointers[1] = envs[0]->MappedStoragePointerKeys();
    mapped_pointers[5] = envs[1]->MappedStoragePointerKeys();
    auto pipeline = std::make_unique<GraphicsPipeline>(
        scheduler, buffer_cache, texture_cache, vulkan_pipeline_cache, pipeline_binaries.get(),
        &shader_notify, device, descriptor_pool, guest_descriptor_queue, descriptor_buffer_ring,
        BuildQueue(true, 0), fragment_library_workers.get(), nullptr, render_pass_cache, key,
        std::move(stage_spirv), infos,
        std::function<std::array<std::vector<u32>, Maxwell::MaxShaderStage>()>{}, std::nullopt);
    pipeline->SetMappedPointers(std::move(mapped_pointers));
    return pipeline;
}

std::unique_ptr<GraphicsPipeline> PipelineCache::CreateGraphicsPipeline(
    ShaderPools& pools, const GraphicsPipelineCacheKey& key,
    std::span<Shader::Environment* const> envs, PipelineStatistics* statistics,
    bool build_in_parallel, std::shared_ptr<ShaderPools> emit_pools,
    ParallelTranslation* parallel) try {
    auto hash = key.Hash();
    LOG_DEBUG(Render_Vulkan, "{:#016x}", hash);
    // Declared before the programs, whose IR they hold
    std::vector<std::shared_ptr<ShaderPools>> stage_pools;
    SCOPE_EXIT {
        for (std::shared_ptr<ShaderPools>& stage : stage_pools) {
            ReturnPools(std::move(stage));
        }
    };
    std::vector<VideoCommon::StageTranslation> translations;
    std::array<VideoCommon::StageTranslation*, Maxwell::MaxShaderProgram> translated{};
    if (parallel) {
        translations.reserve(envs.size());
        size_t stage_env{};
        for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
            if (key.unique_hashes[index] == 0) {
                continue;
            }
            Shader::Environment& env{*envs[stage_env++]};
            if (index == static_cast<size_t>(Maxwell::ShaderType::Geometry) &&
                !device.IsGeometryShaderSupported() && env.IsNativeProgram()) {
                continue; // The pipeline is skipped below before this stage is needed
            }
            translations.push_back({
                .env = &env,
                .pools = stage_pools.emplace_back(TakeSparePools()).get(),
                .cfg_offset = static_cast<u32>(env.StartAddress() + sizeof(Shader::ProgramHeader)),
                .exits_to_dispatcher = index == 0,
            });
            translated[index] = &translations.back();
        }
        const auto begin = std::chrono::steady_clock::now();
        VideoCommon::TranslateStages(*shader_jobs, translations, host_info);
        parallel->wait += std::chrono::steady_clock::now() - begin;
        for (const VideoCommon::StageTranslation& translation : translations) {
            parallel->stages += translation.time;
        }
        parallel->count = translations.size();
    }
    size_t env_index{0};
    std::array<Shader::IR::Program, Maxwell::MaxShaderProgram> programs;
    const bool uses_vertex_a{key.unique_hashes[0] != 0};
    const bool uses_vertex_b{key.unique_hashes[1] != 0};

    // Layer passthrough generation for devices without VK_EXT_shader_viewport_index_layer
    Shader::IR::Program* layer_source_program{};
    bool mesh_unsupported{};

    for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
        const bool is_emulated_stage = layer_source_program != nullptr &&
                                       index == static_cast<u32>(Maxwell::ShaderType::Geometry);
        if (key.unique_hashes[index] == 0 && is_emulated_stage) {
            auto topology = MaxwellToOutputTopology(key.state.topology);
            programs[index] = GenerateGeometryPassthrough(pools.inst, pools.block, host_info,
                                                          *layer_source_program, topology);
            continue;
        }
        if (key.unique_hashes[index] == 0) {
            continue;
        }
        Shader::Environment& env{*envs[env_index]};
        ++env_index;
        if (index == static_cast<size_t>(Maxwell::ShaderType::Geometry) &&
            !device.IsGeometryShaderSupported() && env.IsNativeProgram()) {
            // A native (Switch 2) geometry program on a device without geometry shaders: the
            // pipeline cannot run it, so its draws are skipped.
            static std::atomic<bool> logged{};
            if (!logged.exchange(true)) {
                LOG_WARNING(Render_Vulkan, "Skipping native geometry shader pipelines: the device has no geometry shaders");
            }
            return nullptr;
        }
        // Without VK_EXT_mesh_shader the driver cannot build a task/mesh pipeline; the draw is
        // skipped (see the pipeline check in the rasterizer). The stages are still translated
        // so the skipped pipeline's needs can be reported below.
        if ((env.ShaderStage() == Shader::Stage::Task ||
             env.ShaderStage() == Shader::Stage::Mesh) &&
            !device.IsExtMeshShaderSupported()) {
            static std::atomic<bool> logged{};
            if (!logged.exchange(true, std::memory_order_relaxed)) {
                LOG_WARNING(Render_Vulkan,
                            "{} has no VK_EXT_mesh_shader: pipelines with task/mesh shaders are "
                            "skipped, so the geometry they draw (such as foliage and props) will "
                            "be missing",
                            device.GetModelName());
            }
            mesh_unsupported = true;
        }

        const auto translate = [&] {
            if (translated[index]) {
                return translated[index]->Take();
            }
            const u32 cfg_offset{
                static_cast<u32>(env.StartAddress() + sizeof(Shader::ProgramHeader))};
            Shader::Maxwell::Flow::CFG cfg(env, pools.flow_block, cfg_offset, index == 0);
            return TranslateProgram(pools.inst, pools.block, env, cfg, host_info);
        };
        std::optional<PrecompileBuild::ScopedTime> timed_translate;
        timed_translate.emplace(&PrecompileBuild::Times::translate);
        if (!uses_vertex_a || index != 1) {
            // Normal path
            programs[index] = translate();
        } else {
            // VertexB path when VertexA is present.
            auto& program_va{programs[0]};
            auto program_vb{translate()};
            programs[index] = MergeDualVertexPrograms(program_va, program_vb, env, host_info);
            // Each half fit its texture arrays to the stage limits on its own; joined, they are
            // one stage.
            Shader::Optimization::LimitSampledTextureArrays(programs[index], host_info);
        }
        timed_translate.reset();

        if (device.GetDriverID() != VK_DRIVER_ID_NVIDIA_PROPRIETARY && Shader::Optimization::HasBrokenPattern(programs[index])) {
            LOG_WARNING(Render_Vulkan, "0x{:016x}: Skipping shader with known issues", key.unique_hashes[index]);
            return nullptr;
        }

        if (Settings::values.dump_guest_shaders) {
            env.Dump(hash, key.unique_hashes[index]);
        }

        if (programs[index].info.requires_layer_emulation) {
            layer_source_program = &programs[index];
        }
    }
    {
        // Fit the set before mesh fallback chooses its auxiliary buffer bindings: cutting arrays
        // can merge descriptors, so both their element counts and their binding counts can change.
        std::array<Shader::IR::Program*, Maxwell::MaxShaderProgram> stages{};
        size_t num_stages{};
        for (size_t index = uses_vertex_a && uses_vertex_b ? 1 : 0;
             index < Maxwell::MaxShaderProgram; ++index) {
            const bool is_emulated_stage = layer_source_program != nullptr &&
                                           index == static_cast<u32>(Maxwell::ShaderType::Geometry);
            if (key.unique_hashes[index] != 0 || is_emulated_stage) {
                stages[num_stages++] = &programs[index];
            }
        }
        Shader::Optimization::LimitPipelineSampledTextureArrays(
            std::span{stages.data(), num_stages}, host_info);
    }
    // Mesh emulation without VK_EXT_mesh_shader (prototype): a mesh program, after an optional
    // task program, before a pixel program only.
    std::optional<MeshEmulationSetup> mesh_emulation;
    size_t mesh_index{};
    if (mesh_unsupported) {
        ReportUnsupportedMeshPipeline(key, programs);
        const bool has_task{key.unique_hashes[1] != 0 &&
                            programs[1].stage == Shader::Stage::Task};
        for (size_t index = 1; index < Maxwell::MaxShaderProgram; ++index) {
            if (key.unique_hashes[index] != 0 && programs[index].stage == Shader::Stage::Mesh) {
                mesh_index = index;
                break;
            }
        }
        bool eligible{mesh_index != 0 && (mesh_index == 1 || has_task) &&
                      layer_source_program == nullptr};
        const Shader::IR::Program& mesh{programs[mesh_index]};
        // Points (0), lines (1) and triangles (4).
        const u32 topology{mesh.mesh.topology};
        eligible = eligible && (topology == 0 || topology == 1 || topology == 4) &&
                   !mesh.mesh.vertex_lines.empty() && mesh.mesh.max_vertices != 0 &&
                   mesh.mesh.max_primitives != 0;
        for (size_t index = 1; index < Maxwell::MaxShaderProgram && eligible; ++index) {
            const bool emulated{index == mesh_index || (has_task && index == 1)};
            eligible = emulated || key.unique_hashes[index] == 0 ||
                       programs[index].stage == Shader::Stage::Fragment;
        }
        if (!eligible) {
            return nullptr;
        }
        // Per-primitive outputs reach the pixel program flat through the vertex shader. A vertex
        // shader writes Layer and ViewportIndex only with VK_EXT_shader_viewport_index_layer, and
        // PrimitiveId goes through a generic location nothing else uses.
        std::bitset<Shader::IR::NUM_GENERICS> vertex_generics, primitive_generics;
        for (const u32 line : mesh.mesh.vertex_lines) {
            const auto attribute{static_cast<Shader::IR::Attribute>(line)};
            if (Shader::IR::IsGeneric(attribute)) {
                vertex_generics.set(Shader::IR::GenericAttributeIndex(attribute));
            }
        }
        bool writes_primitive_id{};
        const char* primitive_reason{};
        for (const u32 line : mesh.mesh.primitive_lines) {
            const auto attribute{static_cast<Shader::IR::Attribute>(line)};
            if (Shader::IR::IsGeneric(attribute)) {
                primitive_generics.set(Shader::IR::GenericAttributeIndex(attribute));
            } else if (attribute == Shader::IR::Attribute::PrimitiveId) {
                writes_primitive_id = true;
            } else if ((attribute == Shader::IR::Attribute::Layer ||
                        attribute == Shader::IR::Attribute::ViewportIndex) &&
                       !profile.support_viewport_index_layer_non_geometry) {
                primitive_reason =
                    "Layer or ViewportIndex without VK_EXT_shader_viewport_index_layer";
            }
        }
        if ((vertex_generics & primitive_generics).any()) {
            primitive_reason = "a generic written both per vertex and per primitive";
        }
        const size_t pixel_index{static_cast<size_t>(Maxwell::ShaderType::Pixel)};
        const Shader::Info* const pixel{
            key.unique_hashes[pixel_index] != 0 ? &programs[pixel_index].info : nullptr};
        u32 primitive_id_location{~0U};
        if (writes_primitive_id && pixel && pixel->loads[Shader::IR::Attribute::PrimitiveId]) {
            const auto used{vertex_generics | primitive_generics};
            for (u32 index = 0; index < Shader::IR::NUM_GENERICS && !pixel->loads.Legacy();
                 ++index) {
                if (!used[index] && !pixel->loads.Generic(index)) {
                    primitive_id_location = index;
                    break;
                }
            }
            if (primitive_id_location == ~0U) {
                primitive_reason = "no free generic location for PrimitiveId";
            }
        }
        if (primitive_reason) {
            LOG_WARNING(Render_Vulkan, "Mesh emulation skipped for pipeline {:016x}: {}", hash,
                        primitive_reason);
            return nullptr;
        }
        // Task and mesh share the compute stage, including the fallback's storage buffers.
        // Shrink their arrays before counting resources and assigning auxiliary bindings.
        std::array<Shader::IR::Program*, 2> compute_programs{&programs[mesh_index], &programs[1]};
        Shader::Optimization::LimitSharedStageSampledTextureArrays(
            std::span{compute_programs.data(), has_task ? size_t{2} : size_t{1}}, host_info,
            has_task ? 4U : 1U);
        // Descriptor arrays occupy one binding, just as in DefineTextures and the layout builder.
        u32 output_binding{};
        u32 compute_storage_buffers{has_task ? 4U : 1U};
        u32 compute_sampled_images{};
        u32 compute_samplers{};
        u32 compute_resources{compute_storage_buffers};
        for (size_t index = 1; index < Maxwell::MaxShaderProgram; ++index) {
            if (key.unique_hashes[index] == 0) {
                continue;
            }
            const Shader::Info& info{programs[index].info};
            const bool emulated{index == mesh_index || (has_task && index == 1)};
            const auto add = [&](const auto& descriptors, u32* category) {
                const u32 count{Shader::NumDescriptors(descriptors)};
                output_binding += static_cast<u32>(descriptors.size());
                if (emulated) {
                    compute_resources += count;
                    if (category) {
                        *category += count;
                    }
                }
            };
            add(info.constant_buffer_descriptors, nullptr);
            add(info.storage_buffers_descriptors, &compute_storage_buffers);
            add(info.texture_buffer_descriptors, &compute_sampled_images);
            add(info.image_buffer_descriptors, nullptr);
            add(info.texture_descriptors, &compute_sampled_images);
            add(info.image_descriptors, nullptr);
            if (emulated) {
                compute_samplers += Shader::NumDescriptors(info.texture_descriptors);
            }
        }
        if (compute_storage_buffers > device.GetMaxPerStageDescriptorStorageBuffers() ||
            compute_sampled_images > host_info.max_per_stage_descriptor_sampled_images ||
            compute_samplers > host_info.max_per_stage_descriptor_samplers ||
            compute_resources > host_info.max_per_stage_resources) {
            LOG_WARNING(
                Render_Vulkan,
                "Mesh emulation skipped: {} storage buffers, {} sampled images, {} samplers "
                "and {} resources exceed the compute stage limits",
                compute_storage_buffers, compute_sampled_images, compute_samplers,
                compute_resources);
            return nullptr;
        }
        mesh_emulation.emplace();
        mesh_emulation->output_binding = output_binding;
        mesh_emulation->primitive_id_location = primitive_id_location;
        mesh_emulation->primitive_id_base = !has_task && !writes_primitive_id && pixel &&
                                            pixel->loads[Shader::IR::Attribute::PrimitiveId];
        if (has_task) {
            // After the output: the task payload, offset and argument buffers.
            mesh_emulation->has_task = true;
            mesh_emulation->mesh_stage = static_cast<u32>(mesh_index - 1);
            mesh_emulation->payload_stride = (std::max)(programs[1].mesh.payload_words, 2U);
            mesh_emulation->payload_binding = output_binding + 1;
            mesh_emulation->offsets_binding = output_binding + 2;
            mesh_emulation->args_binding = output_binding + 3;
            mesh_emulation->distribution_spirv =
                Shader::Backend::SPIRV::EmitMeshEmulationDistribution(profile);
        }
        mesh_emulation->block_words = Shader::Backend::SPIRV::MeshEmulationBlockWords(mesh.mesh);
        mesh_emulation->max_primitives = mesh.mesh.max_primitives;
        mesh_emulation->primitive_vertices = mesh.mesh.PrimitiveVertices();
        mesh_emulation->max_vertices = mesh.mesh.max_vertices;
        mesh_emulation->vertex_lines = static_cast<u32>(mesh.mesh.vertex_lines.size());
        for (u32 line = 0; line < mesh.mesh.vertex_lines.size(); ++line) {
            const u32 attribute{mesh.mesh.vertex_lines[line]};
            const u32 position_x{static_cast<u32>(Shader::IR::Attribute::PositionX)};
            if (attribute >= position_x && attribute < position_x + 4) {
                mesh_emulation->position_lines[attribute - position_x] = line;
            }
        }
        static std::atomic<u32> emulated{};
        if (const u32 count{++emulated}; count <= 64) {
            // The input region addresses the mesh program reads (0 is its workgroup index).
            std::string reads;
            for (const Shader::IR::Block* block : mesh.blocks) {
                for (const Shader::IR::Inst& inst : block->Instructions()) {
                    if (inst.GetOpcode() != Shader::IR::Opcode::IsbeRead) {
                        continue;
                    }
                    const Shader::IR::Value address{inst.Arg(0)};
                    reads += address.IsImmediate() ? fmt::format(" {:#x}", address.U32())
                                                   : std::string{" dynamic"};
                }
            }
            LOG_INFO(Render_Vulkan,
                     "Mesh emulation #{}: pipeline {:016x}, {} vertices x {} lines, {} triangles "
                     "per workgroup, output binding {}, task {} (payload {} words), input "
                     "reads:{}",
                     count, hash, mesh.mesh.max_vertices, mesh.mesh.vertex_lines.size(),
                     mesh.mesh.max_primitives, output_binding, has_task,
                     mesh_emulation->payload_stride, reads.empty() ? " none" : reads);
        }
    }
    // A tessellation pipeline the driver would refuse is skipped like a missing mesh pipeline:
    // the draw is dropped (see the pipeline check in the rasterizer) instead of failing the build.
    {
        const Shader::IR::Program* control{};
        const Shader::IR::Program* evaluation{};
        for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
            if (key.unique_hashes[index] == 0) {
                continue;
            }
            if (programs[index].stage == Shader::Stage::TessellationControl) {
                control = &programs[index];
            } else if (programs[index].stage == Shader::Stage::TessellationEval) {
                evaluation = &programs[index];
            }
        }
        if (control != nullptr || evaluation != nullptr) {
            const u32 max_patch_size = device.GetMaxTessellationPatchSize();
            const char* reason = nullptr;
            if (!device.IsTessellationSupported()) {
                reason = "the device has no tessellation shaders";
            } else if (control == nullptr || evaluation == nullptr) {
                reason = "it has only one of the control and evaluation stages";
            } else if (control->invocations == 0 || control->invocations > max_patch_size) {
                reason = "the control shader's output vertex count is out of range";
            }
            if (reason != nullptr) {
                LOG_WARNING(Render_Vulkan,
                            "Skipping tessellation pipeline: {} (tcs={} tes={}, tcs output "
                            "vertices {}, patch control points {}, device max patch size {})",
                            reason, control != nullptr, evaluation != nullptr,
                            control != nullptr ? control->invocations : 0,
                            key.state.patch_control_points_minus_one.Value() + 1, max_patch_size);
                return nullptr;
            }
        }
    }
    // Each stage stays within the limit on its own; together they share one descriptor set.
    if (const u32 set_limit = host_info.max_descriptor_set_storage_buffers; set_limit != 0) {
        size_t storage_buffers{};
        for (size_t index = uses_vertex_a && uses_vertex_b ? 1 : 0;
             index < Maxwell::MaxShaderProgram; ++index) {
            if (key.unique_hashes[index] != 0) {
                storage_buffers +=
                    Shader::NumDescriptors(programs[index].info.storage_buffers_descriptors);
            }
        }
        // The fallback binds its output buffer (and, for task draws, payload,
        // offsets and indirect arguments) into the same descriptor set.
        const size_t auxiliary_buffers{
            mesh_emulation ? (mesh_emulation->has_task ? 4U : 1U) : 0U};
        if (!FitsStorageBufferSetLimit(storage_buffers, auxiliary_buffers, set_limit)) {
            throw Shader::NotImplementedException(
                "Binding {} storage buffers ({} for mesh fallback) to a descriptor set limited to {}",
                storage_buffers + auxiliary_buffers, auxiliary_buffers, set_limit);
        }
    }
    // A pixel program whose demote can't wait for its epilogue keeps its pipelines whole: a
    // fast link would draw its demoted invocations on such a driver
    if (const size_t pixel = static_cast<size_t>(Maxwell::ShaderType::Pixel);
        key.unique_hashes[pixel] != 0 && programs[pixel].stage == Shader::Stage::Fragment) {
        Shader::IR::Program& fragment = programs[pixel];
        fragment.info.demote_needs_whole_pipeline =
            fragment.info.uses_demote_to_helper_invocation &&
            profile.has_broken_demote_in_pipeline_libraries &&
            profile.support_demote_to_helper_invocation &&
            Shader::Backend::SPIRV::DeferredDemoteBlocker(profile, fragment) != nullptr;
    }
    // Stage store capture: a vertex + pixel pipeline as translated, before emission
    StageStore::Capture* const stage_capture =
        t_stage_capture != nullptr && t_predict == nullptr && layer_source_program == nullptr &&
                !mesh_emulation && IsStorablePair(key) &&
                programs[1].stage == Shader::Stage::VertexB &&
                programs[5].stage == Shader::Stage::Fragment
            ? t_stage_capture
            : nullptr;
    if (stage_capture != nullptr) {
        stage_capture->has_skeletons = true;
        stage_capture->skeletons[0] = StageStore::Skeleton::Of(programs[1]);
        stage_capture->skeletons[1] = StageStore::Skeleton::Of(programs[5]);
    }
    u64 deferred_ir_bytes = 0;
    std::unique_ptr<QueuedIrBudget::Reservation> ir_reservation;
    if (emit_pools && stage_capture == nullptr) {
        deferred_ir_bytes = IrBytes(programs);
        ir_reservation = queued_ir.TryReserve(deferred_ir_bytes);
    }
    const bool defer_emission = ir_reservation != nullptr;
    std::array<const Shader::Info*, Maxwell::MaxShaderStage> infos{};
    std::array<std::vector<u32>, Maxwell::MaxShaderStage> stage_spirv;
    std::array<std::optional<Shader::RuntimeInfo>, Maxwell::MaxShaderStage> deferred_runtime_infos;
    std::array<std::vector<u32>, Maxwell::MaxShaderStage> reference_spirv;

    const Shader::IR::Program* previous_stage{};
    Shader::Backend::Bindings binding;
    for (size_t index = uses_vertex_a && uses_vertex_b ? 1 : 0; index < Maxwell::MaxShaderProgram;
         ++index) {
        const bool is_emulated_stage = layer_source_program != nullptr &&
                                       index == static_cast<u32>(Maxwell::ShaderType::Geometry);
        if (key.unique_hashes[index] == 0 && !is_emulated_stage) {
            continue;
        }
        UNIMPLEMENTED_IF(index == 0);

        Shader::IR::Program& program{programs[index]};
        const size_t stage_index{index - 1};
        infos[stage_index] = &program.info;
        if (t_dropped_unmapped_pointer_word != nullptr &&
            program.info.binds_unmapped_pointer_word) {
            *t_dropped_unmapped_pointer_word = true;
            return nullptr;
        }

        if (program.is_geometry_passthrough && previous_stage != nullptr &&
            !host_info.support_geometry_shader_passthrough) {
            // Emulated passthrough: only the previous stage's outputs can pass through. Copying all
            // 32 generics exceeds AMD's 128 output components, and amdvlk fail-fasts instead of
            // returning an error. The previous stage's legacy outputs are generics by now, so the
            // ones they were mapped to are kept.
            Shader::Maxwell::TrimGeometryPassthrough(program, previous_stage->info.stores);
        }
        auto runtime_info{MakeRuntimeInfo(programs, key, program, previous_stage, device)};
        if (mesh_emulation && (program.stage == Shader::Stage::Mesh ||
                               program.stage == Shader::Stage::Task)) {
            runtime_info.mesh_as_compute = true;
            runtime_info.mesh_output_binding = mesh_emulation->output_binding;
            if (mesh_emulation->has_task) {
                runtime_info.mesh_task_payload_binding = mesh_emulation->payload_binding;
                runtime_info.mesh_task_offsets_binding = mesh_emulation->offsets_binding;
                runtime_info.mesh_task_args_binding = mesh_emulation->args_binding;
                runtime_info.mesh_task_payload_stride = mesh_emulation->payload_stride;
            }
            if (program.stage == Shader::Stage::Mesh) {
                mesh_emulation->vertex_spirv = Shader::Backend::SPIRV::EmitMeshEmulationVertex(
                    profile, program.mesh, mesh_emulation->output_binding,
                    mesh_emulation->has_task ? mesh_emulation->args_binding : ~0U,
                    runtime_info.convert_depth_mode && !profile.support_native_ndc,
                    runtime_info.fixed_state_point_size.value_or(1.0f),
                    mesh_emulation->primitive_id_location);
            }
        }
        if (mesh_emulation && program.stage == Shader::Stage::Fragment) {
            runtime_info.per_primitive_flat = true;
            runtime_info.primitive_id_location = mesh_emulation->primitive_id_location;
            runtime_info.mesh_primitive_id_base = mesh_emulation->primitive_id_base;
        }
        const bool predict_target = t_predict != nullptr && index == t_predict->target;
        if (t_predict != nullptr && t_predict->record_fields) {
            t_predict->fields[index] = StateFieldText(runtime_info, program);
        }
        if (predict_target) {
            CanonicalRuntimeInfo(runtime_info, program, *t_predict);
        }
        if (t_precompile != nullptr) {
            PredictCapture canonical_capture;
            canonical_capture.canonical_state = true;
            canonical_capture.infer_attributes = t_precompile->infer_attributes;
            if (t_precompile->record_fields) {
                t_precompile->fields[index] = StateFieldText(runtime_info, program);
                Shader::RuntimeInfo canonical_info = runtime_info;
                CanonicalRuntimeInfo(canonical_info, program, canonical_capture);
                t_precompile->canonical_fields[index] = StateFieldText(canonical_info, program);
            }
            if (t_precompile->canonical) {
                CanonicalRuntimeInfo(runtime_info, program, canonical_capture);
                runtime_info.force_early_z = t_precompile->early_z;
                if (t_precompile->point_size && program.stage == Shader::Stage::VertexB) {
                    runtime_info.fixed_state_point_size = 1.0f;
                }
                if (t_precompile->convert_depth && (program.stage == Shader::Stage::VertexB ||
                                                    program.stage == Shader::Stage::Mesh)) {
                    runtime_info.convert_depth_mode = true;
                }
            }
        }
        if (stage_capture != nullptr) {
            stage_capture->variant.runtime_info[index == 1 ? 0 : 1] =
                StageStore::EncodeRuntimeInfo(runtime_info);
        }
        ConvertLegacyToGeneric(program, runtime_info);
        if (t_precompile != nullptr && program.stage == Shader::Stage::Fragment &&
            PreRasterLog::Enabled()) {
            t_precompile->fragment_context = FragmentContextText(runtime_info, program, binding);
        }
        if (index == static_cast<size_t>(Maxwell::ShaderType::Geometry)) {
            PruneUnreadGeometryOutputs(
                program, programs[static_cast<size_t>(Maxwell::ShaderType::Pixel)], key,
                device.IsNvGeometryShaderPassthroughSupported());
        }
        // EDEN_NX2_MESH_EMULATION_DUMP=<dir>: write the emulation's vertex shader for spirv-val.
        // (Emitting the mesh program a second time here to dump its compute shader crashed the
        // build that followed, so only the vertex shader is written.)
        if (mesh_emulation && program.stage == Shader::Stage::Mesh) {
            if (const char* const dump{std::getenv("EDEN_NX2_MESH_EMULATION_DUMP")}) {
                const auto& code{mesh_emulation->vertex_spirv};
                std::ofstream file{fmt::format("{}/{:016x}.vert.spv", dump, hash),
                                   std::ios::binary};
                file.write(reinterpret_cast<const char*>(code.data()),
                           static_cast<std::streamsize>(code.size() * sizeof(u32)));
            }
        }
        if (defer_emission) {
            deferred_runtime_infos[stage_index] = runtime_info;
            if (VideoCommon::Nx2Perf::Verify()) {
                reference_spirv[stage_index] = EmitSPIRV(profile, runtime_info, program, binding);
            }
        } else if (t_predict != nullptr) {
            // Without a pipeline: the SPIR-V alone, kept for the diagnostic.
            Shader::Backend::Bindings fresh;
            Shader::Backend::Bindings& used =
                predict_target && t_predict->fresh_bindings ? fresh : binding;
            stage_spirv[stage_index] = EmitPipelineShader(profile, runtime_info, program, used,
                                                          key.unique_hashes[index]);
            t_predict->spirv[index] = stage_spirv[stage_index];
        } else {
            const auto begin = std::chrono::steady_clock::now();
            std::optional<PrecompileBuild::ScopedTime> timed_emit;
            timed_emit.emplace(&PrecompileBuild::Times::emit);
            stage_spirv[stage_index] = EmitStageSpirv(device, profile, runtime_info, program,
                                                      binding, key.unique_hashes[index],
                                                      stage_index);
            timed_emit.reset();
            if (build_in_parallel) {
                AddRuntimeSpirvTime(0, begin);
            }
            if (t_precompile != nullptr) {
                t_precompile->spirv[index] = SpirvHash(stage_spirv[stage_index]);
            }
            if (stage_capture != nullptr) {
                const size_t slot = index == 1 ? 0 : 1;
                stage_capture->variant.final_info[slot] = StageStore::EncodeInfo(program.info);
                stage_capture->variant.spirv[slot] = stage_spirv[stage_index];
                stage_capture->emitted[slot] = true;
            }
        }
        previous_stage = &program;
    }
    std::function<std::array<std::vector<u32>, Maxwell::MaxShaderStage>()> emit_stages;
    if (defer_emission) {
        auto job = std::make_shared<DeferredStages>();
        job->reservation = std::move(ir_reservation);
        job->pools = emit_pools;
        job->stage_pools = std::move(stage_pools);
        stage_pools.clear();
        job->programs = std::move(programs);
        job->runtime_infos = std::move(deferred_runtime_infos);
        job->reference_spirv = std::move(reference_spirv);
        for (size_t stage = 0; stage < infos.size(); ++stage) {
            if (infos[stage]) {
                infos[stage] = &job->programs[stage + 1].info;
            }
        }
        emit_stages = [this, job = std::move(job), hashes = key.unique_hashes]() mutable {
            const auto begin = std::chrono::steady_clock::now();
            std::array<std::vector<u32>, Maxwell::MaxShaderStage> spirv;
            Shader::Backend::Bindings stage_binding;
            for (size_t stage = 0; stage < spirv.size(); ++stage) {
                if (job->runtime_infos[stage]) {
                    spirv[stage] =
                        EmitStageSpirv(device, profile, *job->runtime_infos[stage],
                                       job->programs[stage + 1], stage_binding, hashes[stage + 1],
                                       stage, job->reference_spirv[stage]);
                }
            }
            auto completed_pools = std::move(job->pools);
            auto completed_stages = std::move(job->stage_pools);
            job.reset();
            ReturnPools(std::move(completed_pools));
            for (std::shared_ptr<ShaderPools>& stage : completed_stages) {
                ReturnPools(std::move(stage));
            }
            AddRuntimeSpirvTime(1, begin);
            return spirv;
        };
    }
    if (t_predict != nullptr) {
        return nullptr;
    }
    static_assert(VideoCommon::EvictedPointerSlots::NumPrograms == Maxwell::MaxShaderProgram);
    VideoCommon::EvictedPointerSlots::Slots mapped_pointers;
    for (size_t index = 0, mapped_env = 0; index < Maxwell::MaxShaderProgram; ++index) {
        if (key.unique_hashes[index] != 0) {
            mapped_pointers[index] = envs[mapped_env++]->MappedStoragePointerKeys();
        }
    }
    std::optional<PrecompileBuild::ScopedTime> timed_ctor;
    timed_ctor.emplace(&PrecompileBuild::Times::ctor);
    auto pipeline = std::make_unique<GraphicsPipeline>(
        scheduler, buffer_cache, texture_cache, vulkan_pipeline_cache, pipeline_binaries.get(),
        &shader_notify, device, descriptor_pool, guest_descriptor_queue, descriptor_buffer_ring,
        BuildQueue(build_in_parallel, defer_emission ? deferred_ir_bytes : 0),
        fragment_library_workers.get(), statistics, render_pass_cache, key, std::move(stage_spirv),
        infos, std::move(emit_stages),
        std::move(mesh_emulation));
    timed_ctor.reset();
    pipeline->SetMappedPointers(std::move(mapped_pointers));
    return pipeline;

} catch (const Shader::Exception& exception) {
    if (t_predict != nullptr) {
        t_predict->failed = true;
        t_predict->error = exception.what();
        return nullptr;
    }
    auto hash = key.Hash();
    size_t env_index{0};
    for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
        if (key.unique_hashes[index] == 0) {
            continue;
        }
        Shader::Environment& env{*envs[env_index]};
        ++env_index;

        const u32 cfg_offset{static_cast<u32>(env.StartAddress() + sizeof(Shader::ProgramHeader))};
        try {
            // Walks the program for the dump; the one that failed may fail here again, and an
            // exception leaving this handler would end the process.
            Shader::Maxwell::Flow::CFG cfg(env, pools.flow_block, cfg_offset, index == 0);
        } catch (const Shader::Exception&) {
        }
        env.Dump(hash, key.unique_hashes[index]);
    }
    LOG_ERROR(Render_Vulkan, "{}", exception.what());
    return nullptr;
}

namespace {
constexpr std::array RuntimeBuildNames{
    "recorded but not built at boot",  "new",
    "translated again after eviction", "compute",
    "rebuilt from kept SPIR-V",        "draws took a prebuild entry still queued or building",
};
/// The classes before it are translated on the GPU thread
constexpr size_t TranslatedBuilds = static_cast<size_t>(RuntimeBuild::Kept);

struct RuntimeBuildCounts {
    std::array<u32, RuntimeBuildNames.size()> count{};
    std::array<std::chrono::steady_clock::duration, RuntimeBuildNames.size()> time{};
};

struct {
    std::mutex mutex;
    RuntimeBuildCounts window;
    RuntimeBuildCounts session;
    std::chrono::nanoseconds translation_wait{};
    std::chrono::nanoseconds stage_translation{};
    std::chrono::steady_clock::time_point window_begin = std::chrono::steady_clock::now();
    u32 logged{};
    u32 slow{}; ///< Over 100 ms this session
    std::chrono::steady_clock::duration longest{};
} runtime_builds;

double Ms(std::chrono::steady_clock::duration duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
}

std::string FormatRuntimeBuilds(const RuntimeBuildCounts& counts) {
    std::string text;
    for (size_t index = 0; index < RuntimeBuildNames.size(); ++index) {
        text += fmt::format("{}{} {} ({:.1f} ms)", index == 0 ? "" : ", ", counts.count[index],
                            RuntimeBuildNames[index], Ms(counts.time[index]));
    }
    return text;
}

// What draws and dispatches waited for on the GPU thread at run time: shader translation and the
// SPIR-V unless a worker emits it (the driver compile is on workers), a rebuild from kept SPIR-V,
// and a prebuild entry still queued (built here) or building. The first 400 translations over 2 ms
// and every one over 100 ms are logged, and the totals by class every 10 s and for the session, to
// tell what still builds mid-game and why.
void ReportRuntimePipeline(RuntimeBuild kind, std::chrono::steady_clock::duration elapsed,
                           std::string_view shaders, std::chrono::nanoseconds translation_wait,
                           std::chrono::nanoseconds stage_translation) try {
    // EDEN_NX2_HITCH_LOG: the GPU thread was busy with this build until now
    if (VideoCommon::HitchLog::Enabled()) {
        using HitchKind = VideoCommon::HitchLog::Kind;
        constexpr std::array<HitchKind, 6> hitch_kinds{
            HitchKind::GpuRecorded, HitchKind::GpuNew,  HitchKind::GpuEvicted,
            HitchKind::GpuCompute,  HitchKind::GpuKept, HitchKind::GpuPrebuild,
        };
        u64 hash = 0;
        constexpr std::string_view prefix = "pipeline=";
        if (shaders.starts_with(prefix)) {
            hash = std::strtoull(std::string{shaders.substr(prefix.size(), 16)}.c_str(), nullptr,
                                 16);
        }
        const auto end = std::chrono::steady_clock::now();
        VideoCommon::HitchLog::AddBlock(hitch_kinds[static_cast<size_t>(kind)], hash, -1,
                                        end - elapsed, end);
    }
    auto& builds = runtime_builds;
    std::scoped_lock lock{builds.mutex};
    const size_t index = static_cast<size_t>(kind);
    for (RuntimeBuildCounts* const counts : {&builds.window, &builds.session}) {
        ++counts->count[index];
        counts->time[index] += elapsed;
    }
    builds.slow += elapsed > std::chrono::milliseconds{100} ? 1 : 0;
    builds.longest = std::max(builds.longest, elapsed);
    builds.translation_wait += translation_wait;
    builds.stage_translation += stage_translation;
    // Slow builds are always logged with their shaders, to find the programs that are slow to
    // translate.
    if (!shaders.empty() && (elapsed > std::chrono::milliseconds{100} ||
                             (elapsed > std::chrono::milliseconds{2} && builds.logged < 400))) {
        ++builds.logged;
        LOG_INFO(Render_Vulkan, "{} pipeline built on the GPU thread in {:.1f} ms: {}",
                 kind == RuntimeBuild::Compute ? "Compute" : "Graphics", Ms(elapsed), shaders);
    }
    const auto now = std::chrono::steady_clock::now();
    if (now - builds.window_begin <= std::chrono::seconds{10}) {
        return;
    }
    u32 count = 0;
    std::chrono::steady_clock::duration total{};
    for (size_t translated = 0; translated < TranslatedBuilds; ++translated) {
        count += builds.window.count[translated];
        total += builds.window.time[translated];
    }
    const auto take = [](auto& counter) {
        return std::chrono::nanoseconds{counter.exchange(0, std::memory_order::relaxed)};
    };
    // Shader cache v2: the GPU thread's wait for graphics stages translated at once on
    // workers, the translation time they took together, and compute SPIR-V on workers
    const std::string v2 = fmt::format(
        ", {:.1f} ms on the GPU thread waiting for {:.1f} ms of graphics "
        "stage translation on workers, {:.1f} ms compute SPIR-V on workers",
        Ms(builds.translation_wait), Ms(builds.stage_translation), Ms(take(runtime_spirv_ns[2])));
    LOG_INFO(Render_Vulkan,
             "Runtime pipelines in the last 10 s: {} built, {:.1f} ms on the GPU thread "
             "({:.1f} ms of it graphics SPIR-V), {:.1f} ms graphics SPIR-V on workers, "
             "{:.1f} ms of draws held for unbuilt pipelines{}; by class: {}",
             count, Ms(total), Ms(take(runtime_spirv_ns[0])), Ms(take(runtime_spirv_ns[1])),
             Ms(GraphicsPipeline::TakeHoldTime()), v2, FormatRuntimeBuilds(builds.window));
    builds.window = {};
    builds.translation_wait = {};
    builds.stage_translation = {};
    builds.window_begin = now;
} catch (const std::bad_alloc&) {
}

void LogRuntimePipelineTotals() {
    auto& builds = runtime_builds;
    std::scoped_lock lock{builds.mutex};
    u32 count = 0;
    std::chrono::steady_clock::duration total{};
    for (size_t index = 0; index < RuntimeBuildNames.size(); ++index) {
        count += builds.session.count[index];
        total += builds.session.time[index];
    }
    if (count != 0) {
        LOG_INFO(Render_Vulkan,
                 "Runtime pipelines this session: {} on the GPU thread for {:.1f} ms, {} over "
                 "100 ms, the longest {:.1f} ms; by class: {}",
                 count, Ms(total), builds.slow, Ms(builds.longest),
                 FormatRuntimeBuilds(builds.session));
    }
    builds.window = {};
    builds.session = {};
    builds.translation_wait = {};
    builds.stage_translation = {};
    builds.window_begin = std::chrono::steady_clock::now();
    builds.logged = 0;
    builds.slow = 0;
    builds.longest = {};
}
} // Anonymous namespace

void PipelineCache::WarnKeptPointer(size_t program, u64 slot) const {
    if ((slot >> 63) != 0) {
        return;
    }
    const u32 index = static_cast<u32>(slot >> 32);
    const u32 offset = static_cast<u32>(slot);
    const size_t stage = program == 0 ? 0 : program - 1;
    const auto& cbufs = maxwell3d->state.shader_stages[stage].const_buffers;
    GPUVAddr value = 0;
    const char* reason = nullptr;
    if (index >= cbufs.size() || !cbufs[index].enabled ||
        offset + sizeof(u64) > cbufs[index].size ||
        !gpu_memory->IsFullyMappedRange(cbufs[index].address + offset, sizeof(u64))) {
        reason = "constant buffer not bound";
    } else {
        value = gpu_memory->Read<u64>(cbufs[index].address + offset);
        if (value == 0) {
            reason = "null";
        } else if (!gpu_memory->IsWithinGPUAddressRange(value)) {
            reason = "outside the GPU address range";
        } else if (!gpu_memory->IsFullyMappedRange(value, 1)) {
            reason = "unmapped";
        }
    }
    if (!reason) {
        return;
    }
    static std::atomic<u64> kept{};
    const u64 count = kept.fetch_add(1, std::memory_order_relaxed) + 1;
    if (count <= 32 || count % 1000 == 0) {
        LOG_WARNING(Render_Vulkan,
                    "Graphics pipeline {:016x} translated again after eviction: s{}:c{}[{:#x}] "
                    "holds {:#x} ({}), kept as the storage buffer pointer it was ({} so far)",
                    graphics_key.Hash(), program, index, offset, value, reason, count);
    }
}

std::unique_ptr<GraphicsPipeline> PipelineCache::CreateGraphicsPipeline(
    const VideoCommon::EvictedPointerSlots::Slots* keep_pointers, bool evicted) {
    const VideoCommon::Nx2Profile::Scope profile_scope{
        VideoCommon::Nx2Profile::Zone::GraphicsPipelineMiss};
    const auto begin = std::chrono::steady_clock::now();
    const RuntimeBuild kind = evicted ? RuntimeBuild::Evicted
                              : disk_pipelines.contains(graphics_key.Hash())
                                  ? RuntimeBuild::Recorded
                                  : RuntimeBuild::New;
    std::optional<ParallelTranslation> parallel;
    const auto report = MakeRuntimePipelineReportGuard([&] {
        const auto elapsed = std::chrono::steady_clock::now() - begin;
        std::string shaders = fmt::format("pipeline={:016x}", graphics_key.Hash());
        for (size_t stage = 0; stage < graphics_key.unique_hashes.size(); ++stage) {
            if (graphics_key.unique_hashes[stage] != 0) {
                shaders += fmt::format(" s{}:{:016x}", stage, graphics_key.unique_hashes[stage]);
            }
        }
        if (!parallel) {
            ReportRuntimePipeline(kind, elapsed, shaders);
            return;
        }
        const auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
        shaders += fmt::format(" translate_wait_ms={:.1f} stage_translate_ms={:.1f} stages={}",
                               ms(parallel->wait), ms(parallel->stages), parallel->count);
        ReportRuntimePipeline(kind, elapsed, shaders, parallel->wait, parallel->stages);
    });
    GraphicsEnvironments environments;
    GetGraphicsEnvironments(environments, graphics_key.unique_hashes);
    if (keep_pointers) {
        for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
            if (graphics_key.unique_hashes[index] == 0) {
                continue;
            }
            environments.envs[index].KeepStoragePointers((*keep_pointers)[index]);
            for (const u64 slot : (*keep_pointers)[index]) {
                WarnKeptPointer(index, slot);
            }
        }
    }

    // Shader cache v2: two or more stages translate at once on the shader jobs' CPU workers while
    // this thread waits. Only this thread may flush guest memory, as reading a texture descriptor
    // does, so the descriptor pool is flushed here first; with this thread waiting nothing can
    // make it dirty again. A pool too large to flush on every miss translates here as before
    // (VideoCommon::MaxFlushedTexturePoolBytes), as does one running past the GPU address space,
    // which FlushRegion would skip whole.
    if (std::ranges::count_if(graphics_key.unique_hashes, [](u64 hash) { return hash != 0; }) >=
        2) {
        static_assert(sizeof(Tegra::Texture::TICEntry) == VideoCommon::TextureDescriptorBytes);
        const auto& tex_header = maxwell3d->regs.tex_header;
        const u64 pool_bytes = VideoCommon::TexturePoolBytes(tex_header.limit);
        const std::optional<u64> pool_last =
            VideoCommon::TexturePoolLastAddress(tex_header.Address(), tex_header.limit);
        if (VideoCommon::CanFlushTexturePool(tex_header.limit) && pool_last &&
            gpu_memory->IsWithinGPUAddressRange(*pool_last)) {
            gpu_memory->FlushRegion(tex_header.Address(), pool_bytes);
            for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
                if (graphics_key.unique_hashes[index] != 0) {
                    environments.envs[index].SetTexturePoolFlushed();
                }
            }
            parallel.emplace();
        } else {
            static std::atomic<bool> logged{};
            if (!logged.exchange(true, std::memory_order_relaxed)) {
                LOG_INFO(Render_Vulkan,
                         "Texture descriptor pool of {} bytes: pipelines that use it translate "
                         "on the GPU thread",
                         pool_bytes);
            }
        }
    }

    // EDEN_NX2_STAGE_STORE=use: the precompile's stages when they fit; verify: translated as
    // before and compared with what the store would have given
    const StageStore::Mode store_mode = stage_store ? StageStore::GetMode() : StageStore::Mode::Off;
    // A mesh pipeline (mesh + pixel fills the same two slots as vertex + pixel) is not stored
    const bool mesh_key = maxwell3d->regs.IsMeshEnabled();
    const bool store_pair = store_mode != StageStore::Mode::Off && !mesh_key &&
                            IsStorablePair(graphics_key) &&
                            t_dropped_unmapped_pointer_word == nullptr;
    std::unique_ptr<GraphicsPipeline> pipeline;
    bool stored_hit = false;
    std::array<std::vector<u32>, 2> stored_spirv;
    std::array<Shader::Info, 2> stored_infos;
    if (store_mode != StageStore::Mode::Off && mesh_key) {
        // The store keeps vertex + pixel pairs only: the hitch log's mesh waits get a line too
        // (s3 is 0 without a task program: s1 is then the mesh program)
        stage_store_counts.Add(StageStoreCounts::NotStorable, graphics_key.Hash(),
                               fmt::format("mesh s1:{:016x} s3:{:016x} s5:{:016x}",
                                           graphics_key.unique_hashes[1],
                                           graphics_key.unique_hashes[3],
                                           graphics_key.unique_hashes[5]));
    }
    if (store_pair) {
        const bool use = store_mode == StageStore::Mode::Use;
        pipeline = CreateStoredGraphicsPipeline(environments.Span(), use, stored_hit,
                                                use ? nullptr : &stored_spirv,
                                                use ? nullptr : &stored_infos);
        if (pipeline) {
            parallel.reset();
        }
    }
    StageStore::Capture verify_capture;
    if (!pipeline) {
        // Native programs emit their SPIR-V in the pipeline's job instead of here
        std::shared_ptr<ShaderPools> emit_pools;
        if (maxwell3d->GetNativeMacroEngine().native_turing) {
            emit_pools = TakeSparePools();
        } else {
            main_pools.ReleaseContents();
        }
        ShaderPools& pools = emit_pools ? *emit_pools : main_pools;
        t_stage_capture = store_pair && stored_hit && store_mode == StageStore::Mode::Verify
                              ? &verify_capture
                              : nullptr;
        SCOPE_EXIT {
            t_stage_capture = nullptr;
        };
        pipeline = CreateGraphicsPipeline(pools, graphics_key, environments.Span(), nullptr, true,
                                          std::move(emit_pools), parallel ? &*parallel : nullptr);
    }
    if (store_pair && stored_hit && store_mode == StageStore::Mode::Verify) {
        VerifyStoredStages(graphics_key.Hash(), verify_capture, stored_spirv, stored_infos);
    }
    if (!pipeline || pipeline_cache_filename.empty()) {
        return pipeline;
    }
    const bool incomplete_record = [&] {
        std::scoped_lock lock{incomplete_prebuilds_mutex};
        return incomplete_prebuilds.erase(graphics_key.Hash()) != 0;
    }();
    if (disk_pipelines.contains(graphics_key.Hash()) && !incomplete_record) {
        // In the disk cache already, only not built at boot.
        QueueVulkanPipelineCacheFlush();
        return pipeline;
    }
    disk_pipelines.insert(graphics_key.Hash());
    serialization_thread.QueueWork([this, key = graphics_key, envs = std::move(environments.envs)] {
        boost::container::static_vector<const GenericEnvironment*, Maxwell::MaxShaderProgram>
            env_ptrs;
        for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
            if (key.unique_hashes[index] != 0) {
                env_ptrs.push_back(&envs[index]);
            }
        }
        const std::vector<u8> payload{VideoCommon::SerializePipelinePayload(
            std::span(reinterpret_cast<const char*>(&key), sizeof(key)), env_ptrs,
            host_info.EnvironmentReadProperties())};
        if (!payload.empty()) {
            cache_v2->Writer().Append(VideoCommon::ShaderCacheV2::RecordKind::Graphics,
                                      GraphicsRecordKey(key), payload);
        }
    });
    QueueVulkanPipelineCacheFlush();
    return pipeline;
}

ComputePipelineCacheEntry PipelineCache::CreateComputePipeline(const ComputePipelineCacheKey& key,
                                                               const ShaderInfo* shader,
                                                               std::span<const u64> keep_pointers) {
    const VideoCommon::Nx2Profile::Scope profile_scope{
        VideoCommon::Nx2Profile::Zone::ComputePipelineMiss};
    const auto begin = std::chrono::steady_clock::now();
    const auto report = MakeRuntimePipelineReportGuard([&] {
        ReportRuntimePipeline(RuntimeBuild::Compute, std::chrono::steady_clock::now() - begin,
                              fmt::format("pipeline={:016x} s6:{:016x} address={:#x}", key.Hash(),
                                          key.unique_hash,
                                          kepler_compute->regs.code_loc.Address() +
                                              kepler_compute->launch_description.program_start));
    });
    const GPUVAddr program_base{kepler_compute->regs.code_loc.Address()};
    const auto& qmd{kepler_compute->launch_description};
    ComputeEnvironment env{*kepler_compute, *gpu_memory, program_base, qmd.program_start,
                           shader->lowered_native};
    env.SetCachedSize(shader->size_bytes);
    env.KeepStoragePointers(keep_pointers);

    // The SPIR-V is emitted by the pipeline's job instead of here
    std::shared_ptr<ShaderPools> emit_pools = TakeSparePools();
    ShaderPools& pools = *emit_pools;
    const auto lookup = DispatchLookupKey(key);
    auto entry{CreateComputePipeline(pools, lookup, env, nullptr, true, std::move(emit_pools))};
    entry.dispatch_key = lookup;
    if (ComputeSpirvLogFile() != nullptr) {
        LogComputeLine(fmt::format("runenv shader={:016x} ok={} translate_ms={:.1f} {}",
                                   key.unique_hash, entry.pipeline != nullptr,
                                   std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - begin)
                                       .count(),
                                   env.DescribeReads()));
    }
    if (const char* directory = std::getenv("EDEN_NX2_SHADER_DUMP");
        directory && !entry.pipeline && env.CanBeSerialized()) {
        const auto path = std::filesystem::path{directory} /
                          fmt::format("failed-compute-{:016x}-v{}.env", key.unique_hash, CACHE_VERSION);
        std::ofstream file{path, std::ios::binary};
        if (file) {
            env.Serialize(file, host_info.EnvironmentReadProperties());
            LOG_INFO(Render_Vulkan, "Captured failed compute environment: {} written={}",
                     path.string(), file.good());
        }
    }
    if (!entry.pipeline || pipeline_cache_filename.empty()) {
        return entry;
    }
    serialization_thread.QueueWork([this, key, env_ = std::move(env)] {
        const std::array<const GenericEnvironment*, 1> envs{&env_};
        const std::vector<u8> payload{VideoCommon::SerializePipelinePayload(
            std::span(reinterpret_cast<const char*>(&key), sizeof(key)), envs,
            host_info.EnvironmentReadProperties())};
        if (!payload.empty()) {
            cache_v2->Writer().Append(VideoCommon::ShaderCacheV2::RecordKind::Compute,
                                      ComputeRecordKey(payload), payload);
        }
    });
    QueueVulkanPipelineCacheFlush();
    return entry;
}

ComputePipelineCacheEntry PipelineCache::CreateComputePipeline(
    ShaderPools& pools, const ComputePipelineLookupKey& lookup, Shader::Environment& env,
    PipelineStatistics* statistics, bool build_in_parallel,
    std::shared_ptr<ShaderPools> emit_pools, bool defer_local_memory) try {
    SCOPE_EXIT {
        if (emit_pools) {
            ReturnPools(std::move(emit_pools));
        }
    };
    const auto& key = lookup.key;
    const auto hash = key.Hash();
    if (device.HasBrokenCompute()) {
        LOG_ERROR(Render_Vulkan, "Skipping {:#016x}", hash);
        return {.failure = "Device reports broken compute support"};
    }

    LOG_DEBUG(Render_Vulkan, "{:#016x}", hash);

    Shader::Maxwell::Flow::CFG cfg{env, pools.flow_block, env.StartAddress()};
    const bool depends_on_local_memory_layout = cfg.HasLocalMemoryAccesses();
    if (defer_local_memory && depends_on_local_memory_layout) {
        return {.depends_on_local_memory_layout = true};
    }
    const u64 binary_key =
        TranslatedComputeKey(lookup, depends_on_local_memory_layout).DriverBinaryKey();

    // Dump it before error.
    if (Settings::values.dump_guest_shaders) {
        env.Dump(hash, key.unique_hash);
    }

    auto program{TranslateProgram(pools.inst, pools.block, env, cfg, host_info)};
    // Compute has eight constant buffers. The Ampere lowering reads NVN2's root tables (banks
    // 24-31) from bank 17, which only the 3D engine provides.
    if (program.info.constant_buffer_mask >> Tegra::Engines::KeplerCompute::NumConstBuffers) {
        throw Shader::RuntimeError("Compute program reads constant buffer mask {:#x}",
                                   program.info.constant_buffer_mask);
    }
    // VK_DRIVER_ID_AURORA_BOREALIS (Vulkan-Docs #2841), not yet in a tagged Vulkan-Headers.
    constexpr auto driver_id_aurora_borealis = static_cast<VkDriverIdKHR>(35);
    const VkDriverIdKHR driver_id = device.GetDriverID();
    // The Apple GPU drivers have the same 32 KiB limit as MoltenVK on the same hardware.
    const bool needs_shared_mem_clamp =
        driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY ||
        driver_id == VK_DRIVER_ID_ARM_PROPRIETARY || driver_id == VK_DRIVER_ID_MOLTENVK ||
        driver_id == VK_DRIVER_ID_MESA_HONEYKRISP || driver_id == VK_DRIVER_ID_MESA_KOSMICKRISP ||
        driver_id == driver_id_aurora_borealis;
    const u32 max_shared_memory = device.GetMaxComputeSharedMemorySize();
    if (needs_shared_mem_clamp && program.shared_memory_size > max_shared_memory) {
        LOG_WARNING(Render_Vulkan,
                    "Compute shader {:#016x} requests {}KB shared memory but device max is {}KB - clamping",
                    key.unique_hash,
                    program.shared_memory_size / 1024,
                    max_shared_memory / 1024);
        Shader::Optimization::SharedMemoryBoundsPass(program, max_shared_memory);
        program.shared_memory_size = max_shared_memory;
    }
    std::unique_ptr<ComputePipeline> pipeline;
    const u64 ir_bytes = emit_pools ? IrBytes(std::span(&program, 1)) : 0;
    if (auto ir_reservation = emit_pools ? queued_ir.TryReserve(ir_bytes) : nullptr) {
        auto job = std::make_shared<DeferredCompute>();
        if (VideoCommon::Nx2Perf::Verify()) {
            job->reference_spirv = EmitComputeShader(profile, program, key.unique_hash);
            job->reference_info = program.info;
        }
        job->reservation = std::move(ir_reservation);
        job->pools = std::move(emit_pools);
        job->program = std::move(program);
        // Copied by the pipeline before its job can run
        const Shader::Info& info = job->program.info;
        auto emit = [this, job, shader_hash = key.unique_hash](
                        std::vector<u8>& kept_spirv, bool& uses_cooperative_matrix) mutable {
            const auto begin = std::chrono::steady_clock::now();
            const std::vector<u32> code{EmitDeferredComputeShader(
                profile, job->program, shader_hash, uses_cooperative_matrix, job->reference_spirv,
                job->reference_info ? &*job->reference_info : nullptr)};
            vk::ShaderModule module{MakeComputeModule(device, code, shader_hash, kept_spirv)};
            auto completed_pools = std::move(job->pools);
            job.reset();
            ReturnPools(std::move(completed_pools));
            AddRuntimeSpirvTime(2, begin);
            if (ComputeSpirvLogFile() != nullptr) {
                LogComputeLine(fmt::format("runemit shader={:016x} emit_ms={:.1f}", shader_hash,
                                           std::chrono::duration<double, std::milli>(
                                               std::chrono::steady_clock::now() - begin)
                                               .count()));
            }
            return module;
        };
        pipeline = std::make_unique<ComputePipeline>(
            device, scheduler, vulkan_pipeline_cache, pipeline_binaries.get(), binary_key,
            descriptor_pool, guest_descriptor_queue, descriptor_buffer_ring,
            BuildQueue(build_in_parallel, ir_bytes), statistics,
            &shader_notify, info, vk::ShaderModule{}, key.unique_hash, std::vector<u8>{},
            std::move(emit));
    } else {
        std::vector<u8> kept_spirv;
        vk::ShaderModule module{
            EmitComputeModule(device, profile, program, key.unique_hash, kept_spirv)};
        const Shader::Info info{std::move(program.info)};
        if (!build_in_parallel) {
            // The driver compiles on this thread. Precache and boot workers would otherwise hold their
            // IR through the compile, up to hundreds of MiB for one large shader.
            program = {};
            pools.block.Free();
            pools.inst.Free();
        }
        pipeline = std::make_unique<ComputePipeline>(
            device, scheduler, vulkan_pipeline_cache, pipeline_binaries.get(), binary_key,
            descriptor_pool, guest_descriptor_queue, descriptor_buffer_ring,
            BuildQueue(build_in_parallel), statistics, &shader_notify, info, std::move(module),
            key.unique_hash, std::move(kept_spirv));
    }
    return {.pipeline = std::move(pipeline),
            .null_pointer_slots = env.IsNativeProgram() ? env.NullStoragePointerSlots()
                                                        : std::vector<std::pair<u32, u32>>{},
            .mapped_pointers =
                env.IsNativeProgram() ? env.MappedStoragePointerKeys() : std::vector<u64>{},
            .depends_on_local_memory_layout = depends_on_local_memory_layout};

} catch (const VideoCommon::MissingLocalMemoryLayout& exception) {
    LOG_INFO(Render_Vulkan,
             "Compute pipeline record shader={:#016x} pipeline={:#016x} has no native local memory "
             "layout; the program is translated when the game dispatches it",
             lookup.key.unique_hash, lookup.key.Hash());
    return {.failure = exception.what()};
} catch (const Shader::Exception& exception) {
    LOG_ERROR(Render_Vulkan, "Compute pipeline compilation failed shader={:#016x} pipeline={:#016x}: {}",
              lookup.key.unique_hash, lookup.key.Hash(), exception.what());
    return {.failure = exception.what()};
}

bool PipelineCache::SerializeVulkanPipelineCache(const std::filesystem::path& filename,
                                                 const vk::PipelineCache& pipeline_cache,
                                                 u32 cache_version, bool* whole) {
    // Read before the file is opened: a cache read that failed, or that gave less than a cache
    // header, leaves the file as it was instead of replacing it with a cache no driver can use.
    if (whole != nullptr) {
        *whole = false;
    }
    if (!pipeline_cache) {
        // No cache to read: writing the file's header alone would replace a good one.
        return false;
    }
    size_t cache_size = 0;
    std::vector<char> cache_data;
    const VkResult result = TryReadVulkanPipelineCacheData(
        [&](size_t* size, void* data) { return pipeline_cache.Read(size, data); }, cache_size,
        cache_data);
    if (!UsableVulkanPipelineCacheData(result, cache_size)) {
        // A driver that keeps giving less than a header would say so at every timed flush: once a
        // process is enough. The message is dropped if it can't be made (as LOG_WARNING_NOTHROW in
        // common/thread.cpp does), as often as not right after the cache's own allocation failed:
        // ~PipelineCache saves through here, where an exception ends the process.
        static std::atomic_bool warned_short{};
        const bool short_read = result == VK_SUCCESS || result == VK_INCOMPLETE;
        if (!short_read || !warned_short.exchange(true, std::memory_order_relaxed)) {
            try {
                LOG_WARNING(Render_Vulkan,
                            "Vulkan driver pipeline cache not saved ({}, {} bytes{}); {} is kept "
                            "as it was",
                            string_VkResult(result), cache_size,
                            result == VK_ERROR_OUT_OF_HOST_MEMORY ? " asked for" : "",
                            Common::FS::PathToUTF8String(filename));
            } catch (...) {
            }
        }
        return false;
    }
    if (result == VK_INCOMPLETE) {
        LOG_INFO(Render_Vulkan,
                 "Saving part of the Vulkan driver pipeline cache ({} bytes): pipelines were "
                 "built into it while it was read",
                 cache_size);
    }
    Common::NoteShutdownProgress();
    // Written beside the cache and renamed over it: the emulator stopped mid-write left the cache
    // empty, and every later boot failed to read it.
    auto temporary = filename;
    temporary += ".tmp";
    std::ofstream file(temporary, std::ios::binary);
    if (!file.is_open()) {
        LOG_ERROR(Common_Filesystem, "Failed to open Vulkan driver pipeline cache file {}",
                  Common::FS::PathToUTF8String(temporary));
        return false;
    }
    const auto discard_temporary = [&] {
        file.exceptions(std::ios::goodbit);
        file.close();
        std::error_code remove_error;
        std::filesystem::remove(temporary, remove_error);
    };
    try {
        // In pieces: a cache of tens of thousands of pipelines is gigabytes, and a shutdown
        // waiting on it is told the write still moves.
        WriteVulkanPipelineCacheFile(file, VULKAN_CACHE_MAGIC_NUMBER, cache_version,
                                     std::span<const char>{cache_data.data(), cache_size},
                                     size_t{64} << 20, [] { Common::NoteShutdownProgress(); });
        file.close();
    } catch (const std::ios_base::failure& e) {
        // The cache stays as it was: only the file being written goes.
        LOG_ERROR(Common_Filesystem, "{}", e.what());
        discard_temporary();
        return false;
    }
    std::error_code error;
    std::filesystem::rename(temporary, filename, error);
    if (error) {
        LOG_ERROR(Common_Filesystem, "Failed to replace Vulkan driver pipeline cache file {}: {}",
                  Common::FS::PathToUTF8String(filename), error.message());
        std::filesystem::remove(temporary, error);
        return false;
    }

    LOG_INFO(Render_Vulkan, "Vulkan driver pipelines cached at: {}",
             Common::FS::PathToUTF8String(filename));
    if (whole != nullptr) {
        *whole = result == VK_SUCCESS;
    }
    return true;
}

vk::PipelineCache PipelineCache::LoadVulkanPipelineCache(const std::filesystem::path& filename,
                                                         u32 expected_cache_version) {
    const auto create_pipeline_cache = [this](size_t data_size, const void* data) {
        VkPipelineCacheCreateInfo pipeline_cache_ci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .initialDataSize = data_size,
            .pInitialData = data};
        return device.GetLogical().CreatePipelineCache(pipeline_cache_ci);
    };
    vulkan_pipeline_cache_restored = false;
    try {
        std::ifstream file(filename, std::ios::binary | std::ios::ate);
        if (!file.is_open()) {
            return create_pipeline_cache(0, nullptr);
        }
        file.exceptions(std::ifstream::failbit);
        const auto end{file.tellg()};
        file.seekg(0, std::ios::beg);

        std::array<char, 8> magic_number;
        u32 cache_version;
        // A file cut short (the emulator stopped while writing it) would throw from the reads
        // below, and macOS's libc++ throws an ios_base::failure the handler doesn't match.
        if (static_cast<size_t>(end) < magic_number.size() + sizeof(cache_version)) {
            file.close();
            LOG_ERROR(Common_Filesystem, "Truncated Vulkan driver pipeline cache file, deleting it");
            Common::FS::RemoveFile(filename);
            return create_pipeline_cache(0, nullptr);
        }
        file.read(magic_number.data(), magic_number.size())
            .read(reinterpret_cast<char*>(&cache_version), sizeof(cache_version));
        if (magic_number != VULKAN_CACHE_MAGIC_NUMBER || cache_version != expected_cache_version) {
            file.close();
            if (Common::FS::RemoveFile(filename)) {
                if (magic_number != VULKAN_CACHE_MAGIC_NUMBER) {
                    LOG_ERROR(Common_Filesystem, "Invalid Vulkan driver pipeline cache file");
                }
                if (cache_version != expected_cache_version) {
                    LOG_INFO(Common_Filesystem, "Deleting old Vulkan driver pipeline cache");
                }
            } else {
                LOG_ERROR(Common_Filesystem,
                          "Invalid Vulkan pipeline cache file and failed to delete it in \"{}\"",
                          Common::FS::PathToUTF8String(filename));
            }
            return create_pipeline_cache(0, nullptr);
        }

        static constexpr size_t header_size = magic_number.size() + sizeof(cache_version);
        const size_t cache_size = static_cast<size_t>(end) - header_size;
        std::vector<char> cache_data(cache_size);
        file.read(cache_data.data(), cache_size);

        LOG_INFO(Render_Vulkan,
                 "Loaded Vulkan driver pipeline cache: {}", Common::FS::PathToUTF8String(filename));

        try {
            auto restored = create_pipeline_cache(cache_size, cache_data.data());
            vulkan_pipeline_cache_restored = true;
            return restored;
        } catch (const vk::Exception& e) {
            // The blob came from another driver or driver version (e.g. switching between
            // MoltenVK and KosmicKrisp on macOS): the driver rejects it. Start empty instead of
            // aborting, and drop the stale file so the next run doesn't retry it.
            LOG_ERROR(Render_Vulkan,
                      "Driver rejected the Vulkan pipeline cache file ({}), starting with an empty "
                      "cache and deleting it",
                      e.what());
            Common::FS::RemoveFile(filename);
            return create_pipeline_cache(0, nullptr);
        }

    } catch (const std::ios_base::failure& e) {
        LOG_ERROR(Common_Filesystem, "{}", e.what());
        if (!Common::FS::RemoveFile(filename)) {
            LOG_ERROR(Common_Filesystem, "Failed to delete Vulkan driver pipeline cache file {}",
                      Common::FS::PathToUTF8String(filename));
        }

        return create_pipeline_cache(0, nullptr);
    }
}

} // namespace Vulkan
