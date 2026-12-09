// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <bitset>
#include <compare>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <type_traits>

#include <fmt/format.h>

#include "common/logging.h"
#include "common/zstd_compression.h"
#include "video_core/renderer_vulkan/stage_store.h"

namespace Vulkan::StageStore {
namespace {

constexpr std::array<char, 8> FileMagic{'L', 'X', 'S', 'T', 'A', 'G', 'E', 'S'};
constexpr std::array<char, 8> IndexMagic{'L', 'X', 'S', 'T', 'I', 'D', 'X', '1'};
constexpr u32 FileVersion = 2;
/// A larger entry is taken for a damaged size
constexpr u32 MaxEntryBytes = 64u << 20;

// Archives: Field(ar, value) writes or reads one value the same way, so the encoder and the
// decoder can't drift apart. Containers and optionals carry their sizes; bitsets go as words.
struct Writer {
    std::vector<u8>& out;

    template <typename T>
    void Raw(const T& value) {
        static_assert(std::is_trivially_copyable_v<T>);
        const auto* bytes = reinterpret_cast<const u8*>(&value);
        out.insert(out.end(), bytes, bytes + sizeof(T));
    }
    void Bytes(const void* data, size_t size) {
        const auto* bytes = static_cast<const u8*>(data);
        out.insert(out.end(), bytes, bytes + size);
    }
    static constexpr bool reading = false;
};

struct Reader {
    std::span<const u8> in;
    size_t pos{};

    template <typename T>
    void Raw(T& value) {
        static_assert(std::is_trivially_copyable_v<T>);
        if (in.size() - pos < sizeof(T)) {
            throw std::runtime_error("stage store: entry cut short");
        }
        std::memcpy(&value, in.data() + pos, sizeof(T));
        pos += sizeof(T);
    }
    void Bytes(void* data, size_t size) {
        if (in.size() - pos < size) {
            throw std::runtime_error("stage store: entry cut short");
        }
        std::memcpy(data, in.data() + pos, size);
        pos += size;
    }
    [[nodiscard]] size_t Left() const noexcept {
        return in.size() - pos;
    }
    static constexpr bool reading = true;
};

template <typename T>
concept Resizable = requires(T c) {
    c.resize(size_t{});
    c.size();
    c.begin();
    typename T::value_type;
};

template <typename Ar, typename T>
void Field(Ar& ar, T& value);

// Descriptors field by field: their padding would make equal descriptors compare unequal
template <typename Ar>
void StructFields(Ar& ar, Shader::StorageWriteExtent& d) {
    Field(ar, d.bounded);
    Field(ar, d.guarded);
    Field(ar, d.const_end);
    Field(ar, d.local_stride);
    Field(ar, d.group_stride);
    Field(ar, d.guard_const);
    Field(ar, d.guard_local_stride);
    Field(ar, d.guard_group_stride);
}
template <typename Ar>
void StructFields(Ar& ar, Shader::ConstantBufferDescriptor& d) {
    Field(ar, d.index);
    Field(ar, d.count);
}
template <typename Ar>
void StructFields(Ar& ar, Shader::StorageBufferDescriptor& d) {
    Field(ar, d.cbuf_index);
    Field(ar, d.cbuf_offset);
    Field(ar, d.count);
    Field(ar, d.is_written);
    Field(ar, d.indirect_offset);
    StructFields(ar, d.write_extent);
}
template <typename Ar>
void StructFields(Ar& ar, Shader::TextureBufferDescriptor& d) {
    Field(ar, d.has_secondary);
    Field(ar, d.cbuf_index);
    Field(ar, d.cbuf_offset);
    Field(ar, d.shift_left);
    Field(ar, d.secondary_cbuf_index);
    Field(ar, d.secondary_cbuf_offset);
    Field(ar, d.secondary_shift_left);
    Field(ar, d.count);
    Field(ar, d.size_shift);
    Field(ar, d.handle_program);
}
template <typename Ar>
void StructFields(Ar& ar, Shader::ImageBufferDescriptor& d) {
    Field(ar, d.format);
    Field(ar, d.is_written);
    Field(ar, d.is_read);
    Field(ar, d.is_integer);
    Field(ar, d.cbuf_index);
    Field(ar, d.cbuf_offset);
    Field(ar, d.count);
    Field(ar, d.size_shift);
    Field(ar, d.handle_program);
}
template <typename Ar>
void StructFields(Ar& ar, Shader::TextureDescriptor& d) {
    Field(ar, d.type);
    Field(ar, d.is_depth);
    Field(ar, d.is_multisample);
    Field(ar, d.is_integer);
    Field(ar, d.has_secondary);
    Field(ar, d.cbuf_index);
    Field(ar, d.cbuf_offset);
    Field(ar, d.shift_left);
    Field(ar, d.secondary_cbuf_index);
    Field(ar, d.secondary_cbuf_offset);
    Field(ar, d.secondary_shift_left);
    Field(ar, d.count);
    Field(ar, d.size_shift);
    Field(ar, d.handle_program);
    Field(ar, d.is_descriptor_array);
    Field(ar, d.handle_is_pointer_word);
}
template <typename Ar>
void StructFields(Ar& ar, Shader::ImageDescriptor& d) {
    Field(ar, d.type);
    Field(ar, d.format);
    Field(ar, d.is_written);
    Field(ar, d.is_read);
    Field(ar, d.is_integer);
    Field(ar, d.cbuf_index);
    Field(ar, d.cbuf_offset);
    Field(ar, d.count);
    Field(ar, d.size_shift);
    Field(ar, d.is_byte_addressed);
    Field(ar, d.handle_program);
    Field(ar, d.read_format);
}

template <typename Ar, typename T>
concept HasStructFields = requires(Ar& ar, T& value) { StructFields(ar, value); };

template <typename Ar, size_t N>
void FieldBits(Ar& ar, std::bitset<N>& bits) {
    for (size_t word_index = 0; word_index < (N + 63) / 64; ++word_index) {
        u64 word = 0;
        if constexpr (!Ar::reading) {
            for (size_t bit = 0; bit < 64 && word_index * 64 + bit < N; ++bit) {
                word |= bits[word_index * 64 + bit] ? (u64{1} << bit) : 0;
            }
        }
        ar.Raw(word);
        if constexpr (Ar::reading) {
            for (size_t bit = 0; bit < 64 && word_index * 64 + bit < N; ++bit) {
                bits[word_index * 64 + bit] = ((word >> bit) & 1) != 0;
            }
        }
    }
}

template <typename Ar, typename C>
void FieldSize(Ar& ar, C& container) {
    u32 size = static_cast<u32>(container.size());
    ar.Raw(size);
    if constexpr (Ar::reading) {
        if (size > ar.Left() || size > container.max_size()) {
            throw std::runtime_error("stage store: damaged size");
        }
        container.resize(size);
    }
}

template <typename T>
struct IsStdArray : std::false_type {};
template <typename T, size_t N>
struct IsStdArray<std::array<T, N>> : std::true_type {};
template <typename T>
struct IsBitset : std::false_type {};
template <size_t N>
struct IsBitset<std::bitset<N>> : std::true_type {};
template <typename T>
struct IsOptional : std::false_type {};
template <typename T>
struct IsOptional<std::optional<T>> : std::true_type {};
template <typename T>
struct IsMap : std::false_type {};
template <typename K, typename V, typename Cmp, typename A>
struct IsMap<std::map<K, V, Cmp, A>> : std::true_type {};

template <typename Ar, typename T>
void Field(Ar& ar, T& value) {
    if constexpr (IsStdArray<T>::value) {
        for (auto& element : value) {
            Field(ar, element);
        }
    } else if constexpr (IsBitset<T>::value) {
        FieldBits(ar, value);
    } else if constexpr (IsOptional<T>::value) {
        bool has = value.has_value();
        ar.Raw(has);
        if constexpr (Ar::reading) {
            if (has) {
                value.emplace();
            } else {
                value.reset();
            }
        }
        if (has) {
            Field(ar, *value);
        }
    } else if constexpr (IsMap<T>::value) {
        u32 size = static_cast<u32>(value.size());
        ar.Raw(size);
        if constexpr (Ar::reading) {
            if (size > ar.Left()) {
                throw std::runtime_error("stage store: damaged map size");
            }
            value.clear();
            for (u32 i = 0; i < size; ++i) {
                typename T::key_type key{};
                typename T::mapped_type mapped{};
                Field(ar, key);
                Field(ar, mapped);
                value.emplace(key, mapped);
            }
        } else {
            for (auto& [key, mapped] : value) {
                auto key_copy = key;
                Field(ar, key_copy);
                Field(ar, mapped);
            }
        }
    } else if constexpr (std::is_same_v<T, Shader::VaryingState>) {
        FieldBits(ar, value.mask);
    } else if constexpr (std::is_same_v<T, bool>) {
        u8 byte = static_cast<u8>(value ? 1 : 0);
        ar.Raw(byte);
        if constexpr (Ar::reading) {
            value = byte != 0;
        }
    } else if constexpr (std::is_same_v<T, float>) {
        u32 bits{};
        std::memcpy(&bits, &value, sizeof(bits));
        ar.Raw(bits);
        if constexpr (Ar::reading) {
            std::memcpy(&value, &bits, sizeof(bits));
        }
    } else if constexpr (std::is_arithmetic_v<T> || std::is_enum_v<T>) {
        ar.Raw(value);
    } else if constexpr (std::is_same_v<T, std::vector<u8>> || std::is_same_v<T, std::vector<u32>>) {
        // Whole: SPIR-V and encodings
        u32 size = static_cast<u32>(value.size());
        ar.Raw(size);
        if constexpr (Ar::reading) {
            if (size > ar.Left() / sizeof(typename T::value_type)) {
                throw std::runtime_error("stage store: damaged size");
            }
            value.resize(size);
            ar.Bytes(value.data(), value.size() * sizeof(typename T::value_type));
        } else {
            ar.Bytes(value.data(), value.size() * sizeof(typename T::value_type));
        }
    } else if constexpr (Resizable<T>) {
        FieldSize(ar, value);
        for (auto& element : value) {
            Field(ar, element);
        }
    } else {
        static_assert(HasStructFields<Ar, T>, "no serializer for this type");
        StructFields(ar, value);
    }
}

template <typename Ar>
void RuntimeInfoFields(Ar& ar, Shader::RuntimeInfo& info) {
    Field(ar, info.generic_input_types);
    Field(ar, info.previous_stage_stores);
    Field(ar, info.per_primitive_generics);
    Field(ar, info.per_primitive_flat);
    Field(ar, info.primitive_id_location);
    Field(ar, info.mesh_primitive_id_base);
    Field(ar, info.noperspective_outputs);
    Field(ar, info.scaled_noperspective_inputs);
    Field(ar, info.previous_stage_legacy_stores_mapping);
    Field(ar, info.convert_depth_mode);
    Field(ar, info.force_early_z);
    Field(ar, info.quantize_frag_depth_d24);
    Field(ar, info.tess_primitive);
    Field(ar, info.tess_spacing);
    Field(ar, info.tess_clockwise);
    Field(ar, info.input_topology);
    Field(ar, info.fixed_state_point_size);
    Field(ar, info.alpha_test_func);
    Field(ar, info.alpha_test_reference);
    Field(ar, info.y_negate);
    Field(ar, info.glasm_use_storage_buffers);
    for (Shader::TransformFeedbackVarying& varying : info.xfb_varyings) {
        Field(ar, varying.buffer);
        Field(ar, varying.stream);
        Field(ar, varying.stride);
        Field(ar, varying.offset);
        Field(ar, varying.components);
    }
    Field(ar, info.xfb_count);
    Field(ar, info.color_output_types);
    Field(ar, info.dual_source_blend);
    Field(ar, info.mesh_as_compute);
    Field(ar, info.mesh_output_binding);
    Field(ar, info.mesh_task_payload_binding);
    Field(ar, info.mesh_task_offsets_binding);
    Field(ar, info.mesh_task_args_binding);
    Field(ar, info.mesh_task_payload_stride);
}

template <typename Ar>
void InfoFields(Ar& ar, Shader::Info& info) {
    Field(ar, info.is_task);
    Field(ar, info.is_mesh);
    Field(ar, info.uses_workgroup_id);
    Field(ar, info.uses_local_invocation_id);
    Field(ar, info.uses_invocation_id);
    Field(ar, info.uses_invocation_info);
    Field(ar, info.uses_sample_id);
    Field(ar, info.uses_is_helper_invocation);
    Field(ar, info.uses_subgroup_invocation_id);
    Field(ar, info.uses_subgroup_shuffles);
    Field(ar, info.uses_quad_shuffles);
    Field(ar, info.uses_patches);
    Field(ar, info.interpolation);
    Field(ar, info.loads);
    Field(ar, info.stores);
    Field(ar, info.passthrough);
    Field(ar, info.legacy_stores_mapping);
    Field(ar, info.loads_indexed_attributes);
    Field(ar, info.stores_frag_color);
    Field(ar, info.frag_color_components);
    Field(ar, info.stores_sample_mask);
    Field(ar, info.stores_frag_depth);
    Field(ar, info.stores_tess_level_outer);
    Field(ar, info.stores_tess_level_inner);
    Field(ar, info.stores_indexed_attributes);
    Field(ar, info.position_on_far_plane);
    Field(ar, info.stores_global_memory);
    Field(ar, info.uses_local_memory);
    Field(ar, info.uses_fp16);
    Field(ar, info.uses_fp64);
    Field(ar, info.uses_fp16_denorms_flush);
    Field(ar, info.uses_fp16_denorms_preserve);
    Field(ar, info.uses_fp32_denorms_flush);
    Field(ar, info.uses_fp32_denorms_preserve);
    Field(ar, info.uses_int8);
    Field(ar, info.uses_int16);
    Field(ar, info.uses_int64);
    Field(ar, info.uses_image_1d);
    Field(ar, info.uses_sampled_1d);
    Field(ar, info.uses_sparse_residency);
    Field(ar, info.uses_demote_to_helper_invocation);
    Field(ar, info.demote_needs_whole_pipeline);
    Field(ar, info.uses_subgroup_vote);
    Field(ar, info.demoted_conditional_barrier);
    Field(ar, info.orders_warp_shared_memory);
    Field(ar, info.uses_barrier_vote);
    Field(ar, info.uses_subgroup_mask);
    Field(ar, info.uses_fswzadd);
    Field(ar, info.uses_derivatives);
    Field(ar, info.uses_typeless_image_reads);
    Field(ar, info.uses_typeless_image_writes);
    Field(ar, info.uses_image_buffers);
    Field(ar, info.uses_shared_increment);
    Field(ar, info.uses_shared_decrement);
    Field(ar, info.uses_global_increment);
    Field(ar, info.uses_global_decrement);
    Field(ar, info.uses_atomic_f32_add);
    Field(ar, info.uses_atomic_f16x2_add);
    Field(ar, info.uses_atomic_f16x2_min);
    Field(ar, info.uses_atomic_f16x2_max);
    Field(ar, info.uses_atomic_f32x2_add);
    Field(ar, info.uses_atomic_f32x2_min);
    Field(ar, info.uses_atomic_f32x2_max);
    Field(ar, info.uses_atomic_s32_min);
    Field(ar, info.uses_atomic_s32_max);
    Field(ar, info.uses_int64_bit_atomics);
    Field(ar, info.uses_global_memory);
    Field(ar, info.requires_coherent_global_memory);
    Field(ar, info.requires_coherent_image_memory);
    Field(ar, info.binds_unmapped_pointer_word);
    Field(ar, info.uses_cooperative_matrix);
    Field(ar, info.native_global_bounds);
    Field(ar, info.uses_atomic_image_u32);
    Field(ar, info.uses_shadow_lod);
    Field(ar, info.uses_rescaling_uniform);
    Field(ar, info.uses_cbuf_indirect);
    Field(ar, info.uses_render_area);
    Field(ar, info.used_constant_buffer_types);
    Field(ar, info.used_storage_buffer_types);
    Field(ar, info.used_indirect_cbuf_types);
    Field(ar, info.constant_buffer_mask);
    Field(ar, info.constant_buffer_used_sizes);
    Field(ar, info.nvn_buffer_base);
    Field(ar, info.nvn_buffer_used);
    Field(ar, info.requires_layer_emulation);
    Field(ar, info.emulated_layer);
    Field(ar, info.used_clip_distances);
    Field(ar, info.constant_buffer_descriptors);
    Field(ar, info.storage_buffers_descriptors);
    Field(ar, info.texture_buffer_descriptors);
    Field(ar, info.image_buffer_descriptors);
    Field(ar, info.texture_descriptors);
    Field(ar, info.handle_programs);
    Field(ar, info.image_descriptors);
}

template <typename Ar>
void ReadLogFields(Ar& ar, ReadLog& log) {
    Field(ar, log.sph);
    Field(ar, log.gp_passthrough_mask);
    Field(ar, log.mesh_registers);
    Field(ar, log.mesh_primitive_header);
    Field(ar, log.stage);
    Field(ar, log.start_address);
    Field(ar, log.proprietary_driver);
    Field(ar, log.read_code);
    Field(ar, log.code_lowest);
    Field(ar, log.code_highest);
    u32 size = static_cast<u32>(log.reads.size());
    ar.Raw(size);
    if constexpr (Ar::reading) {
        if (size > ar.Left()) {
            throw std::runtime_error("stage store: damaged read count");
        }
        log.reads.clear();
        for (u32 i = 0; i < size; ++i) {
            ReadLog::Key key{};
            u64 value{};
            Field(ar, key.op);
            Field(ar, key.a);
            Field(ar, key.b);
            Field(ar, key.c);
            Field(ar, value);
            log.reads.emplace(key, value);
        }
    } else {
        for (const auto& [key, value] : log.reads) {
            ReadLog::Key k = key;
            u64 v = value;
            Field(ar, k.op);
            Field(ar, k.a);
            Field(ar, k.b);
            Field(ar, k.c);
            Field(ar, v);
        }
    }
}

template <typename Ar>
void SkeletonFields(Ar& ar, Skeleton& skeleton) {
    Field(ar, skeleton.stage);
    Field(ar, skeleton.workgroup_size);
    Field(ar, skeleton.output_topology);
    Field(ar, skeleton.output_vertices);
    Field(ar, skeleton.invocations);
    Field(ar, skeleton.local_memory_size);
    Field(ar, skeleton.shared_memory_size);
    Field(ar, skeleton.is_geometry_passthrough);
    InfoFields(ar, skeleton.info);
}

template <typename Ar>
void EntryFields(Ar& ar, Entry& entry) {
    Field(ar, entry.vertex);
    Field(ar, entry.pixel);
    for (ReadLog& log : entry.reads) {
        ReadLogFields(ar, log);
    }
    for (Skeleton& skeleton : entry.skeletons) {
        SkeletonFields(ar, skeleton);
    }
    FieldSize(ar, entry.variants);
    for (Variant& variant : entry.variants) {
        Field(ar, variant.runtime_info);
        Field(ar, variant.final_info);
        Field(ar, variant.spirv);
    }
}

u64 HashWords(std::span<const u64> words) {
    u64 hash = 0xcbf29ce484222325ULL;
    for (const u64 word : words) {
        hash = (hash ^ word) * 0x100000001b3ULL;
    }
    return hash;
}

constexpr std::array<const char*, 19> ReadOpNames{
    "cbuf",          "texture_type",    "pixel_format",     "pixel_format_integer",
    "viewport",      "storage_pointer", "indirect_storage", "replace_constant",
    "translate_address", "local_memory_high", "is_native",  "has_native_instructions",
    "has_hle_macro_state", "texture_bound_buffer", "local_memory", "shared_memory",
    "workgroup_size", "null_storage_slots", "mapped_storage_keys"};

const char* ReadOpName(ReadOp op) {
    const size_t index = static_cast<size_t>(op);
    return index < ReadOpNames.size() ? ReadOpNames[index] : "unknown";
}

/// Identifies an entry's reads: two entries of a pair with the same hash read the same
u64 ReadsHash(const std::array<ReadLog, 2>& reads) {
    std::vector<u64> words;
    for (const ReadLog& log : reads) {
        for (size_t i = 0; i < log.sph.size(); i += 8) {
            u64 word = 0;
            std::memcpy(&word, log.sph.data() + i, (std::min<size_t>)(8, log.sph.size() - i));
            words.push_back(word);
        }
        for (const u32 mask : log.gp_passthrough_mask) {
            words.push_back(mask);
        }
        for (const u32 reg : log.mesh_registers) {
            words.push_back(reg);
        }
        words.push_back((u64{log.stage} << 32) | log.start_address);
        words.push_back((log.proprietary_driver ? 1U : 0U) | (log.read_code ? 2U : 0U));
        words.push_back((u64{log.code_lowest} << 32) | log.code_highest);
        words.push_back(log.reads.size());
        for (const auto& [key, value] : log.reads) {
            words.push_back((u64{static_cast<u32>(key.op)} << 32) | key.a);
            words.push_back((u64{key.b} << 32) | key.c);
            words.push_back(value);
        }
    }
    return HashWords(words);
}

int Seek(std::FILE* file, s64 offset, int origin) {
#ifdef _WIN32
    return _fseeki64(file, offset, origin);
#else
    return fseeko(file, static_cast<off_t>(offset), origin);
#endif
}

bool WriteAll(std::FILE* file, const void* data, size_t size) {
    return size == 0 || std::fwrite(data, 1, size, file) == size;
}

bool ReadAll(std::FILE* file, void* data, size_t size) {
    return size == 0 || std::fread(data, 1, size, file) == size;
}

} // Anonymous namespace

Mode GetMode() {
    static const Mode mode = [] {
        const char* const value = std::getenv("EDEN_NX2_STAGE_STORE");
        if (value == nullptr) {
            return Mode::Off;
        }
        const std::string_view text{value};
        return text == "write"    ? Mode::Write
               : text == "use"    ? Mode::Use
               : text == "verify" ? Mode::Verify
                                  : Mode::Off;
    }();
    return mode;
}

// ReadLog

bool ReadLog::Replay(Shader::Environment& live, std::string* why) const {
    const auto differs = [why](std::string text) {
        if (why != nullptr) {
            *why = std::move(text);
        }
        return false;
    };
    if (std::memcmp(sph.data(), &live.SPH(), sph.size()) != 0) {
        return differs("sph");
    }
    if (gp_passthrough_mask != live.GpPassthroughMask()) {
        return differs("gp_passthrough_mask");
    }
    if (mesh_registers != live.MeshRegisters()) {
        return differs(fmt::format("mesh_registers stored={:08x},{:08x},{:08x} live={:08x},"
                                   "{:08x},{:08x}",
                                   mesh_registers[0], mesh_registers[1], mesh_registers[2],
                                   live.MeshRegisters()[0], live.MeshRegisters()[1],
                                   live.MeshRegisters()[2]));
    }
    if (std::memcmp(mesh_primitive_header.data(), &live.MeshPrimitiveHeader(),
                    mesh_primitive_header.size()) != 0) {
        return differs("mesh_primitive_header");
    }
    if (stage != static_cast<u32>(live.ShaderStage())) {
        return differs("stage");
    }
    if (start_address != live.StartAddress()) {
        return differs(fmt::format("start_address stored={:#x} live={:#x}", start_address,
                                   live.StartAddress()));
    }
    if (proprietary_driver != live.IsProprietaryDriver()) {
        return differs("proprietary_driver");
    }
    for (const auto& [key, value] : reads) {
        u64 answer = 0;
        switch (key.op) {
        case ReadOp::CbufValue:
            answer = live.ReadCbufValue(key.a, key.b);
            break;
        case ReadOp::TextureType:
            answer = static_cast<u64>(live.ReadTextureType(key.a));
            break;
        case ReadOp::PixelFormat:
            answer = static_cast<u64>(live.ReadTexturePixelFormat(key.a));
            break;
        case ReadOp::PixelFormatInteger:
            answer = live.IsTexturePixelFormatInteger(key.a) ? 1 : 0;
            break;
        case ReadOp::ViewportTransform:
            answer = live.ReadViewportTransformState();
            break;
        case ReadOp::StoragePointer:
            answer = live.IsCbufStorageBufferPointer(key.a, key.b) ? 1 : 0;
            break;
        case ReadOp::IndirectStoragePointer:
            answer = live.IsCbufIndirectStorageBufferPointer(key.a, key.b, key.c) ? 1 : 0;
            break;
        case ReadOp::ReplaceConstant: {
            const auto replacement = live.GetReplaceConstBuffer(key.a, key.b);
            answer = replacement ? (u64{1} << 32) | static_cast<u32>(*replacement) : 0;
            break;
        }
        case ReadOp::TranslateAddress:
            try {
                answer = live.TranslateProgramAddress(key.a);
            } catch (...) {
                answer = u64{1} << 32;
            }
            break;
        case ReadOp::LocalMemoryHighSize:
            answer = live.LocalMemoryHighSize();
            break;
        case ReadOp::IsNativeProgram:
            answer = live.IsNativeProgram() ? 1 : 0;
            break;
        case ReadOp::HasNativeInstructions:
            answer = live.HasNativeInstructions() ? 1 : 0;
            break;
        case ReadOp::HasHleMacroState:
            answer = live.HasHLEMacroState() ? 1 : 0;
            break;
        case ReadOp::TextureBoundBuffer:
            answer = live.TextureBoundBuffer();
            break;
        case ReadOp::LocalMemorySize:
            answer = live.LocalMemorySize();
            break;
        case ReadOp::SharedMemorySize:
            answer = live.SharedMemorySize();
            break;
        case ReadOp::WorkgroupSize: {
            const auto size = live.WorkgroupSize();
            answer = key.a < size.size() ? size[key.a] : 0;
            break;
        }
        case ReadOp::NullStoragePointerSlots: {
            std::vector<u64> words;
            for (const auto& [index, offset] : live.NullStoragePointerSlots()) {
                words.push_back((u64{index} << 32) | offset);
            }
            answer = HashWords(words);
            break;
        }
        case ReadOp::MappedStoragePointerKeys:
            answer = HashWords(live.MappedStoragePointerKeys());
            break;
        default:
            return differs(fmt::format("unknown op {}", static_cast<u32>(key.op)));
        }
        if (answer != value) {
            // e.g. "cbuf a=0 b=0x130 c=0 stored=0x... live=0x..." (a bank, b offset; for
            // textures a is the raw handle)
            return differs(fmt::format("{} a={:#x} b={:#x} c={:#x} stored={:#x} live={:#x} "
                                       "({} reads)",
                                       ReadOpName(key.op), key.a, key.b, key.c, value, answer,
                                       reads.size()));
        }
    }
    if (read_code) {
        // The code is the program's unique hash; these reads give its pipeline record the range
        // a translation reads
        static_cast<void>(live.ReadInstruction(code_lowest));
        static_cast<void>(live.ReadInstruction(code_highest));
    }
    return true;
}

// RecordingEnvironment

RecordingEnvironment::RecordingEnvironment(Shader::Environment& inner_) : inner{inner_} {
    sph = inner.SPH();
    gp_passthrough_mask = inner.GpPassthroughMask();
    mesh_registers = inner.MeshRegisters();
    mesh_primitive_header = inner.MeshPrimitiveHeader();
    stage = inner.ShaderStage();
    start_address = inner.StartAddress();
    is_proprietary_driver = inner.IsProprietaryDriver();
    cbuf_consumer = inner.cbuf_consumer;
    uncached_cbuf_reads = inner.uncached_cbuf_reads;

    std::memcpy(log.sph.data(), &sph, log.sph.size());
    log.gp_passthrough_mask = gp_passthrough_mask;
    log.mesh_registers = mesh_registers;
    std::memcpy(log.mesh_primitive_header.data(), &mesh_primitive_header,
                log.mesh_primitive_header.size());
    log.stage = static_cast<u32>(stage);
    log.start_address = start_address;
    log.proprietary_driver = is_proprietary_driver;
}

void RecordingEnvironment::Note(ReadOp op, u32 a, u32 b, u32 c, u64 value) const {
    log.reads.insert_or_assign(ReadLog::Key{op, a, b, c}, value);
}

u64 RecordingEnvironment::ReadInstruction(u32 address) {
    log.read_code = true;
    log.code_lowest = (std::min)(log.code_lowest, address);
    log.code_highest = (std::max)(log.code_highest, address);
    return inner.ReadInstruction(address);
}

u32 RecordingEnvironment::TranslateProgramAddress(u32 address) const {
    try {
        const u32 translated = inner.TranslateProgramAddress(address);
        Note(ReadOp::TranslateAddress, address, 0, 0, translated);
        return translated;
    } catch (...) {
        Note(ReadOp::TranslateAddress, address, 0, 0, u64{1} << 32);
        throw;
    }
}

bool RecordingEnvironment::IsNativeProgram() const {
    const bool answer = inner.IsNativeProgram();
    Note(ReadOp::IsNativeProgram, 0, 0, 0, answer ? 1 : 0);
    return answer;
}

bool RecordingEnvironment::IsCbufStorageBufferPointer(u32 index, u32 offset) {
    const bool answer = inner.IsCbufStorageBufferPointer(index, offset);
    Note(ReadOp::StoragePointer, index, offset, 0, answer ? 1 : 0);
    return answer;
}

bool RecordingEnvironment::IsCbufIndirectStorageBufferPointer(u32 index, u32 offset,
                                                              u32 indirect) {
    const bool answer = inner.IsCbufIndirectStorageBufferPointer(index, offset, indirect);
    Note(ReadOp::IndirectStoragePointer, index, offset, indirect, answer ? 1 : 0);
    return answer;
}

// Neither is read by a translation, only by the pipeline afterwards (and the live environment
// answers those itself), so neither is a condition
std::vector<std::pair<u32, u32>> RecordingEnvironment::NullStoragePointerSlots() const {
    return inner.NullStoragePointerSlots();
}

std::vector<u64> RecordingEnvironment::MappedStoragePointerKeys() const {
    return inner.MappedStoragePointerKeys();
}

u32 RecordingEnvironment::ReadCbufValue(u32 cbuf_index, u32 cbuf_offset) {
    inner.cbuf_consumer = cbuf_consumer;
    const u32 answer = inner.ReadCbufValue(cbuf_index, cbuf_offset);
    Note(ReadOp::CbufValue, cbuf_index, cbuf_offset, 0, answer);
    return answer;
}

Shader::TextureType RecordingEnvironment::ReadTextureType(u32 raw_handle) {
    const Shader::TextureType answer = inner.ReadTextureType(raw_handle);
    Note(ReadOp::TextureType, raw_handle, 0, 0, static_cast<u64>(answer));
    return answer;
}

Shader::TexturePixelFormat RecordingEnvironment::ReadTexturePixelFormat(u32 raw_handle) {
    const Shader::TexturePixelFormat answer = inner.ReadTexturePixelFormat(raw_handle);
    Note(ReadOp::PixelFormat, raw_handle, 0, 0, static_cast<u64>(answer));
    return answer;
}

bool RecordingEnvironment::IsTexturePixelFormatInteger(u32 raw_handle) {
    const bool answer = inner.IsTexturePixelFormatInteger(raw_handle);
    Note(ReadOp::PixelFormatInteger, raw_handle, 0, 0, answer ? 1 : 0);
    return answer;
}

u32 RecordingEnvironment::ReadViewportTransformState() {
    const u32 answer = inner.ReadViewportTransformState();
    Note(ReadOp::ViewportTransform, 0, 0, 0, answer);
    return answer;
}

u32 RecordingEnvironment::TextureBoundBuffer() const {
    const u32 answer = inner.TextureBoundBuffer();
    Note(ReadOp::TextureBoundBuffer, 0, 0, 0, answer);
    return answer;
}

u32 RecordingEnvironment::LocalMemorySize() const {
    const u32 answer = inner.LocalMemorySize();
    Note(ReadOp::LocalMemorySize, 0, 0, 0, answer);
    return answer;
}

u32 RecordingEnvironment::LocalMemoryHighSize() {
    const u32 answer = inner.LocalMemoryHighSize();
    Note(ReadOp::LocalMemoryHighSize, 0, 0, 0, answer);
    return answer;
}

u32 RecordingEnvironment::SharedMemorySize() const {
    const u32 answer = inner.SharedMemorySize();
    Note(ReadOp::SharedMemorySize, 0, 0, 0, answer);
    return answer;
}

std::array<u32, 3> RecordingEnvironment::WorkgroupSize() const {
    const std::array<u32, 3> answer = inner.WorkgroupSize();
    for (u32 i = 0; i < 3; ++i) {
        Note(ReadOp::WorkgroupSize, i, 0, 0, answer[i]);
    }
    return answer;
}

bool RecordingEnvironment::HasHLEMacroState() const {
    const bool answer = inner.HasHLEMacroState();
    Note(ReadOp::HasHleMacroState, 0, 0, 0, answer ? 1 : 0);
    return answer;
}

bool RecordingEnvironment::HasNativeInstructions() const {
    const bool answer = inner.HasNativeInstructions();
    Note(ReadOp::HasNativeInstructions, 0, 0, 0, answer ? 1 : 0);
    return answer;
}

std::optional<Shader::ReplaceConstant> RecordingEnvironment::GetReplaceConstBuffer(u32 bank,
                                                                                   u32 offset) {
    const auto answer = inner.GetReplaceConstBuffer(bank, offset);
    Note(ReadOp::ReplaceConstant, bank, offset, 0,
         answer ? (u64{1} << 32) | static_cast<u32>(*answer) : 0);
    return answer;
}

void RecordingEnvironment::Dump(u64 pipeline_hash, u64 shader_hash) {
    inner.Dump(pipeline_hash, shader_hash);
}

// Skeleton

Skeleton Skeleton::Of(const Shader::IR::Program& program) {
    Skeleton skeleton;
    skeleton.stage = program.stage;
    skeleton.workgroup_size = program.workgroup_size;
    skeleton.output_topology = program.output_topology;
    skeleton.output_vertices = program.output_vertices;
    skeleton.invocations = program.invocations;
    skeleton.local_memory_size = program.local_memory_size;
    skeleton.shared_memory_size = program.shared_memory_size;
    skeleton.is_geometry_passthrough = program.is_geometry_passthrough;
    skeleton.info = program.info;
    return skeleton;
}

void Skeleton::FillProgram(Shader::IR::Program& program) const {
    program.stage = stage;
    program.workgroup_size = workgroup_size;
    program.output_topology = output_topology;
    program.output_vertices = output_vertices;
    program.invocations = invocations;
    program.local_memory_size = local_memory_size;
    program.shared_memory_size = shared_memory_size;
    program.is_geometry_passthrough = is_geometry_passthrough;
    program.info = info;
}

// Encodings

std::vector<u8> EncodeRuntimeInfo(const Shader::RuntimeInfo& info) {
    std::vector<u8> out;
    Writer writer{out};
    RuntimeInfoFields(writer, const_cast<Shader::RuntimeInfo&>(info));
    return out;
}

std::vector<u8> EncodeInfo(const Shader::Info& info) {
    std::vector<u8> out;
    Writer writer{out};
    InfoFields(writer, const_cast<Shader::Info&>(info));
    return out;
}

Shader::Info DecodeInfo(std::span<const u8> bytes) {
    Shader::Info info;
    Reader reader{bytes};
    InfoFields(reader, info);
    if (reader.Left() != 0) {
        throw std::runtime_error("stage store: bytes after an info");
    }
    return info;
}

std::vector<u8> EncodeEntry(const Entry& entry) {
    std::vector<u8> out;
    Writer writer{out};
    EntryFields(writer, const_cast<Entry&>(entry));
    return out;
}

Entry DecodeEntry(std::span<const u8> bytes) {
    Entry entry;
    Reader reader{bytes};
    EntryFields(reader, entry);
    if (reader.Left() != 0) {
        throw std::runtime_error("stage store: bytes after an entry");
    }
    return entry;
}

// Store

Store::~Store() {
    if (writing) {
        Finish();
    } else if (file != nullptr) {
        std::fclose(file);
    }
}

bool Store::OpenForWrite(const std::filesystem::path& path, const std::string& stamp) {
    std::scoped_lock lock{mutex};
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
#ifdef _WIN32
    file = _wfopen(path.c_str(), L"wb");
#else
    file = std::fopen(path.c_str(), "wb");
#endif
    if (file == nullptr) {
        return false;
    }
    writing = true;
    const u32 stamp_size = static_cast<u32>(stamp.size());
    if (!WriteAll(file, FileMagic.data(), FileMagic.size()) ||
        !WriteAll(file, &FileVersion, sizeof(FileVersion)) ||
        !WriteAll(file, &stamp_size, sizeof(stamp_size)) ||
        !WriteAll(file, stamp.data(), stamp.size())) {
        std::fclose(file);
        file = nullptr;
        writing = false;
        return false;
    }
    bytes_written = FileMagic.size() + sizeof(FileVersion) + sizeof(stamp_size) + stamp.size();
    return true;
}

bool Store::OpenForRead(const std::filesystem::path& path, const std::string& stamp) {
    std::scoped_lock lock{mutex};
#ifdef _WIN32
    file = _wfopen(path.c_str(), L"rb");
#else
    file = std::fopen(path.c_str(), "rb");
#endif
    if (file == nullptr) {
        return false;
    }
    const auto fail = [this](const char* reason) {
        LOG_WARNING(Render_Vulkan, "STAGE STORE not used: {}", reason);
        std::fclose(file);
        file = nullptr;
        index.clear();
        return false;
    };
    std::array<char, 8> magic{};
    u32 version{};
    u32 stamp_size{};
    if (!ReadAll(file, magic.data(), magic.size()) || magic != FileMagic ||
        !ReadAll(file, &version, sizeof(version)) || version != FileVersion ||
        !ReadAll(file, &stamp_size, sizeof(stamp_size)) || stamp_size > (1u << 20)) {
        return fail("not a stage store of this version");
    }
    std::string file_stamp(stamp_size, '\0');
    if (!ReadAll(file, file_stamp.data(), file_stamp.size()) || file_stamp != stamp) {
        return fail("made by another build, driver or game version");
    }
    std::array<char, 8> tail_magic{};
    u64 index_offset{};
    if (Seek(file, -static_cast<s64>(sizeof(index_offset) + tail_magic.size()), SEEK_END) !=
            0 ||
        !ReadAll(file, &index_offset, sizeof(index_offset)) ||
        !ReadAll(file, tail_magic.data(), tail_magic.size()) || tail_magic != IndexMagic) {
        return fail("unfinished (no index)");
    }
    if (Seek(file, static_cast<s64>(index_offset), SEEK_SET) != 0) {
        return fail("damaged index offset");
    }
    u64 count{};
    if (!ReadAll(file, &count, sizeof(count)) || count > (u64{1} << 28)) {
        return fail("damaged index");
    }
    index.reserve(static_cast<size_t>(count));
    entries = static_cast<size_t>(count);
    for (u64 i = 0; i < count; ++i) {
        std::array<u64, 3> item{};
        if (!ReadAll(file, item.data(), sizeof(item))) {
            return fail("index cut short");
        }
        index[std::pair{item[0], item[1]}].push_back(item[2]);
    }
    return true;
}

void Store::Append(const Entry& entry) {
    const std::vector<u8> raw = EncodeEntry(entry);
    const std::vector<u8> compressed = Common::Compression::CompressDataZSTDDefault(raw.data(),
                                                                                    raw.size());
    std::scoped_lock lock{mutex};
    if (file == nullptr || !writing || compressed.size() > MaxEntryBytes ||
        raw.size() > MaxEntryBytes) {
        return;
    }
    const std::pair key{entry.vertex, entry.pixel};
    const u64 reads_hash = ReadsHash(entry.reads);
    std::vector<u64>& pair_reads = written_reads[key];
    if (pair_reads.size() >= MaxReadSets ||
        std::ranges::find(pair_reads, reads_hash) != pair_reads.end()) {
        return;
    }
    const u32 compressed_size = static_cast<u32>(compressed.size());
    const u32 raw_size = static_cast<u32>(raw.size());
    const u64 offset = bytes_written;
    if (!WriteAll(file, &compressed_size, sizeof(compressed_size)) ||
        !WriteAll(file, &raw_size, sizeof(raw_size)) ||
        !WriteAll(file, compressed.data(), compressed.size())) {
        return;
    }
    bytes_written += sizeof(compressed_size) + sizeof(raw_size) + compressed.size();
    index[key].push_back(offset);
    pair_reads.push_back(reads_hash);
    ++entries;
}

void Store::Finish() {
    std::scoped_lock lock{mutex};
    if (file == nullptr || !writing) {
        return;
    }
    const u64 index_offset = bytes_written;
    const u64 count = entries;
    bool ok = WriteAll(file, &count, sizeof(count));
    for (const auto& [key, offsets] : index) {
        for (const u64 offset : offsets) {
            const std::array<u64, 3> item{key.first, key.second, offset};
            ok = ok && WriteAll(file, item.data(), sizeof(item));
        }
    }
    ok = ok && WriteAll(file, &index_offset, sizeof(index_offset)) &&
         WriteAll(file, IndexMagic.data(), IndexMagic.size());
    std::fclose(file);
    file = nullptr;
    writing = false;
    LOG_INFO(Render_Vulkan, "STAGE STORE written: {} pipelines ({} read sets), {} bytes{}",
             index.size(), count, index_offset, ok ? "" : " (index write failed)");
    written_reads.clear();
}

std::vector<Entry> Store::Find(u64 vertex, u64 pixel) const {
    std::vector<Entry> found;
    std::vector<std::pair<std::vector<u8>, u32>> blobs; // compressed, raw size
    {
        std::scoped_lock lock{mutex};
        if (file == nullptr || writing) {
            return found;
        }
        const auto it = index.find(std::pair{vertex, pixel});
        if (it == index.end()) {
            return found;
        }
        for (const u64 offset : it->second) {
            u32 compressed_size{};
            u32 raw_size{};
            if (Seek(file, static_cast<s64>(offset), SEEK_SET) != 0 ||
                !ReadAll(file, &compressed_size, sizeof(compressed_size)) ||
                !ReadAll(file, &raw_size, sizeof(raw_size)) || compressed_size > MaxEntryBytes ||
                raw_size > MaxEntryBytes) {
                continue;
            }
            std::vector<u8> compressed(compressed_size);
            if (!ReadAll(file, compressed.data(), compressed.size())) {
                continue;
            }
            blobs.emplace_back(std::move(compressed), raw_size);
        }
    }
    for (const auto& [compressed, raw_size] : blobs) {
        try {
            const std::vector<u8> raw = Common::Compression::DecompressDataZSTD(compressed);
            if (raw.size() != raw_size) {
                continue;
            }
            Entry entry = DecodeEntry(raw);
            if (entry.vertex == vertex && entry.pixel == pixel) {
                found.push_back(std::move(entry));
            }
        } catch (const std::exception& e) {
            LOG_WARNING(Render_Vulkan, "STAGE STORE entry {:016x}/{:016x} unreadable: {}",
                        vertex, pixel, e.what());
        }
    }
    return found;
}

size_t Store::Size() const {
    std::scoped_lock lock{mutex};
    return index.size();
}

} // namespace Vulkan::StageStore
