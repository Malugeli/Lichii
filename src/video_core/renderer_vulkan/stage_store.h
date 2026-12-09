// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <compare>
#include <cstdio>
#include <filesystem>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/runtime_info.h"
#include "shader_recompiler/shader_info.h"

/// EDEN_NX2_STAGE_STORE=write|use|verify (experiment, off by default): the translated stages of
/// the graphics precompile, kept on disk so that a pipeline nobody recorded still skips the
/// translation the GPU thread waits for at its first draw.
///
/// A pipeline of a vertex and a pixel program (no other stage) translates the same way wherever
/// its programs read the same values: the code (its unique hash), the environment's answers
/// (constant buffer words, texture types, pointer classes, start address, header...) and the
/// pipeline's fixed state as each stage's RuntimeInfo. The precompile records what each program
/// read (RecordingEnvironment), the programs as translated before emission (Skeleton) and, per
/// state variant it emitted, both stages' RuntimeInfo, final Info and SPIR-V.
///
/// At a draw, a stored pipeline is taken only when the live environments answer every recorded
/// read the same (ReadLog::Replay) and MakeRuntimeInfo gives both stages' RuntimeInfo byte for
/// byte; anything else translates as before.
///   write:  the graphics precompile writes graphics-stages.bin beside its marker
///   use:    new pipelines take stored stages
///   verify: new pipelines translate as before and are compared with what the store would give
namespace Vulkan::StageStore {

enum class Mode : u8 { Off, Write, Use, Verify };

[[nodiscard]] Mode GetMode();

/// Shader::Environment calls whose answers a translation depends on
enum class ReadOp : u32 {
    CbufValue,
    TextureType,
    PixelFormat,
    PixelFormatInteger,
    ViewportTransform,
    StoragePointer,
    IndirectStoragePointer,
    ReplaceConstant,
    TranslateAddress,
    LocalMemoryHighSize,
    IsNativeProgram,
    HasNativeInstructions,
    HasHleMacroState,
    TextureBoundBuffer,
    LocalMemorySize,
    SharedMemorySize,
    WorkgroupSize,
    NullStoragePointerSlots,
    MappedStoragePointerKeys,
};

/// What one program's translation read from its environment
struct ReadLog {
    struct Key {
        ReadOp op{};
        u32 a{};
        u32 b{};
        u32 c{};
        auto operator<=>(const Key&) const = default;
    };

    std::array<u8, sizeof(Shader::ProgramHeader)> sph{};
    std::array<u32, 8> gp_passthrough_mask{};
    std::array<u32, 3> mesh_registers{};
    std::array<u8, sizeof(Shader::ProgramHeader)> mesh_primitive_header{};
    u32 stage{};
    u32 start_address{};
    bool proprietary_driver{};
    bool read_code{};
    u32 code_lowest{~0U};
    u32 code_highest{};
    std::map<Key, u64> reads;

    /// Whether `live` answers every read as recorded. The reads reach `live`, which memoizes them
    /// for its pipeline record as a translation would. On a mismatch, `why` (when given) gets the
    /// first read that differs, with the stored and the live answer.
    [[nodiscard]] bool Replay(Shader::Environment& live, std::string* why = nullptr) const;
};

/// Forwards every call to the environment it wraps and records the answers
class RecordingEnvironment final : public Shader::Environment {
public:
    explicit RecordingEnvironment(Shader::Environment& inner_);

    [[nodiscard]] const ReadLog& Log() const noexcept {
        return log;
    }

    u64 ReadInstruction(u32 address) override;
    u32 TranslateProgramAddress(u32 address) const override;
    bool IsNativeProgram() const override;
    bool IsCbufStorageBufferPointer(u32 index, u32 offset) override;
    bool IsCbufIndirectStorageBufferPointer(u32 index, u32 offset, u32 indirect) override;
    std::vector<std::pair<u32, u32>> NullStoragePointerSlots() const override;
    std::vector<u64> MappedStoragePointerKeys() const override;
    u32 ReadCbufValue(u32 cbuf_index, u32 cbuf_offset) override;
    Shader::TextureType ReadTextureType(u32 raw_handle) override;
    Shader::TexturePixelFormat ReadTexturePixelFormat(u32 raw_handle) override;
    bool IsTexturePixelFormatInteger(u32 raw_handle) override;
    u32 ReadViewportTransformState() override;
    u32 TextureBoundBuffer() const override;
    u32 LocalMemorySize() const override;
    u32 LocalMemoryHighSize() override;
    u32 SharedMemorySize() const override;
    std::array<u32, 3> WorkgroupSize() const override;
    bool HasHLEMacroState() const override;
    bool HasNativeInstructions() const override;
    std::optional<Shader::ReplaceConstant> GetReplaceConstBuffer(u32 bank, u32 offset) override;
    void Dump(u64 pipeline_hash, u64 shader_hash) override;

private:
    void Note(ReadOp op, u32 a, u32 b, u32 c, u64 value) const;

    Shader::Environment& inner;
    mutable ReadLog log;
};

/// A translated program before emission: what MakeRuntimeInfo and the pipeline need of it
struct Skeleton {
    Shader::Stage stage{};
    std::array<u32, 3> workgroup_size{};
    Shader::OutputTopology output_topology{};
    u32 output_vertices{};
    u32 invocations{};
    u32 local_memory_size{};
    u32 shared_memory_size{};
    bool is_geometry_passthrough{};
    Shader::Info info;

    [[nodiscard]] static Skeleton Of(const Shader::IR::Program& program);
    /// Sets these fields of `program`, which has no code
    void FillProgram(Shader::IR::Program& program) const;
};

/// One state variant of a stored pipeline (index 0 vertex, 1 pixel)
struct Variant {
    std::array<std::vector<u8>, 2> runtime_info; ///< EncodeRuntimeInfo, before ConvertLegacyToGeneric
    std::array<std::vector<u8>, 2> final_info;   ///< EncodeInfo, after emission
    std::array<std::vector<u32>, 2> spirv;
};

struct Entry {
    u64 vertex{};
    u64 pixel{};
    std::array<ReadLog, 2> reads;
    std::array<Skeleton, 2> skeletons;
    std::vector<Variant> variants;
};

/// What CreateGraphicsPipeline fills for a vertex + pixel pipeline while a capture is set
struct Capture {
    bool has_skeletons{};
    std::array<Skeleton, 2> skeletons;
    Variant variant;
    std::array<bool, 2> emitted{};
};

/// Deterministic bytes (no padding) of everything in `info`, to compare
[[nodiscard]] std::vector<u8> EncodeRuntimeInfo(const Shader::RuntimeInfo& info);
[[nodiscard]] std::vector<u8> EncodeInfo(const Shader::Info& info);
/// Throws std::runtime_error on a damaged encoding
[[nodiscard]] Shader::Info DecodeInfo(std::span<const u8> bytes);

[[nodiscard]] std::vector<u8> EncodeEntry(const Entry& entry);
/// Throws std::runtime_error on a damaged encoding
[[nodiscard]] Entry DecodeEntry(std::span<const u8> bytes);

/// graphics-stages.bin: a header with the stamp, zstd entries, an index at the end
class Store {
public:
    Store() = default;
    ~Store();
    Store(const Store&) = delete;
    Store& operator=(const Store&) = delete;

    /// Starts a new file (Finish writes its index); false when it can't be written
    bool OpenForWrite(const std::filesystem::path& path, const std::string& stamp);
    /// Reads the index of a finished file made with the same stamp
    bool OpenForRead(const std::filesystem::path& path, const std::string& stamp);

    /// Thread-safe. A pair keeps up to MaxReadSets entries, one per set of reads (the same
    /// programs drawn with other constant buffer words or textures); an entry whose reads the
    /// pair already has, or past that, is dropped. The first written is tried first.
    void Append(const Entry& entry);
    /// Writes the index and closes the file
    void Finish();

    /// Thread-safe: the pair's readable entries in the order they were written; none when the
    /// pair isn't stored
    [[nodiscard]] std::vector<Entry> Find(u64 vertex, u64 pixel) const;

    static constexpr size_t MaxReadSets = 8;

    [[nodiscard]] size_t Size() const;
    [[nodiscard]] bool IsOpen() const noexcept {
        return file != nullptr;
    }

private:
    struct PairHash {
        size_t operator()(const std::pair<u64, u64>& p) const noexcept {
            return static_cast<size_t>(p.first * 0x9e3779b97f4a7c15ULL ^ p.second);
        }
    };

    mutable std::mutex mutex;
    std::FILE* file{};
    bool writing{};
    u64 bytes_written{};
    /// pair -> its entries' offsets, in the order written (the file's index lists a pair once
    /// per entry, so a file with one entry per pair reads the same)
    std::unordered_map<std::pair<u64, u64>, std::vector<u64>, PairHash> index;
    /// While writing: pair -> ReadsHash of each entry written
    std::unordered_map<std::pair<u64, u64>, std::vector<u64>, PairHash> written_reads;
    size_t entries{};
};

} // namespace Vulkan::StageStore
