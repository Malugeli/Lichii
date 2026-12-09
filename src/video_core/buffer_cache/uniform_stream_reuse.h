// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <span>
#include <type_traits>
#ifdef ARCHITECTURE_x86_64
#include <emmintrin.h>
#endif

#include "common/common_types.h"

namespace VideoCommon {

/// What a buffer cache runtime offers for stream uniform reuse.
///  - StreamUniformRef: a small trivially copyable description of one stream allocation (the
///    host buffer, its offset and whatever else the runtime needs to add it to a descriptor
///    payload again, e.g. the device address of the descriptor buffer path).
///  - LastStreamUniformRef(): the allocation made by the latest BindMappedUniformBuffer call.
///  - RebindStreamUniform(ref, size): adds `ref` to the descriptor payload exactly as
///    BindMappedUniformBuffer added the allocation the first time.
template <class R>
concept StreamUniformReusable = requires(R& runtime, u32 size) {
    typename R::StreamUniformRef;
    requires std::is_trivially_copyable_v<typename R::StreamUniformRef>;
    { runtime.LastStreamUniformRef() } -> std::same_as<typename R::StreamUniformRef>;
    runtime.RebindStreamUniform(runtime.LastStreamUniformRef(), size);
    { runtime.CurrentTick() } -> std::convertible_to<u64>;
};

/// EDEN_NX2_UBOREUSE=0 turns the reuse off (every small uniform buffer is copied, as before).
[[nodiscard]] inline bool UniformStreamReuseEnabled() noexcept {
    static const bool enabled = [] {
        const char* const value = std::getenv("EDEN_NX2_UBOREUSE");
        return value == nullptr || value[0] != '0';
    }();
    return enabled;
}

template <class Ref>
class UniformStreamReuse {
public:
    static constexpr u32 MaxBytes = 4096; // BufferCache's DEFAULT_SKIP_CACHE_SIZE
    static constexpr size_t NumStages = 5;
    static constexpr size_t NumSlots = 18; // Maxwell constant buffers per stage
    /// After this many binds in a row with other bytes than the slot's last, the slot's next
    /// direct burst skips the compare (per-draw matrices change every bind), backing off from
    /// DirectBinds up to DirectBindsMax on consecutive miss streaks until a reuse hit resets it.
    static constexpr u16 MissStreak = 3;
    static constexpr u16 DirectBinds = 128;
    static constexpr u16 DirectBindsMax = 1024;

    struct Slot {
        Ref ref{};
        u64 tick{};
        u64 device_addr{}; ///< Where `bytes` were last read
        u32 size{};        // 0: nothing streamed yet
        u16 misses{};      ///< Binds in a row whose bytes differed from the slot's last
        u16 direct{};      ///< Binds left that copy without comparing
        u16 direct_cap{DirectBinds};
        /// The 64-byte blocks of `ref`'s allocation that hold the range's bytes (all ones: every
        /// block). EDEN_NX2_UBO_READ_RANGES copies only the blocks the shader reads; a later
        /// bind reuses the allocation only if it holds every block that bind's shader reads.
        u64 copied{~u64{0}};
        std::array<u8, MaxBytes> bytes{};
    };

    void Reset() noexcept {
        for (auto& stage : slots) {
            for (Slot& slot : stage) {
                slot.size = 0;
                slot.tick = 0;
                slot.misses = 0;
                slot.direct = 0;
                slot.direct_cap = DirectBinds;
                slot.copied = ~u64{0};
            }
        }
    }

    std::array<std::array<Slot, NumSlots>, NumStages> slots{};
    std::array<u8, MaxBytes> scratch{};
    u64 partial_copies{}; ///< EDEN_NX2_UBO_READ_RANGES: binds that copied only the read blocks
    u64 skipped_bytes{};  ///< and the bytes they left out
};

template <class Ref>
[[nodiscard]] inline UniformStreamReuse<Ref>& UniformStreamReuseState() noexcept {
    static UniformStreamReuse<Ref> state;
    return state;
}

/// Forgets every slot. Call it when a buffer cache (and so its runtime, scheduler and stream
/// buffer) is created: ticks restart with a new scheduler and the old references are dead.
template <class Runtime>
inline void ResetUniformStreamReuse() noexcept {
    if constexpr (StreamUniformReusable<Runtime>) {
        UniformStreamReuseState<typename Runtime::StreamUniformRef>().Reset();
    }
}

namespace uniform_reuse_detail {

template <class DeviceMemory>
[[nodiscard]] inline const u8* DirectUniformPointer(DeviceMemory& device_memory, u64 device_addr,
                                                    u32 size) {
    if constexpr (requires { device_memory.template GetPointer<u8>(device_addr); }) {
        constexpr u64 PageSize = 0x1000ULL;
        const u64 page_off = device_addr & (PageSize - 1);
        if (page_off + size <= PageSize) [[likely]] {
            return device_memory.template GetPointer<u8>(device_addr);
        }
        if (const u8* const p0 = device_memory.template GetPointer<u8>(device_addr)) {
            const u64 first_chunk = PageSize - page_off;
            if (size - first_chunk <= PageSize &&
                device_memory.template GetPointer<u8>(device_addr + first_chunk) ==
                    p0 + first_chunk) [[likely]] {
                return p0;
            }
        }
    }
    if constexpr (requires { device_memory.GetSpan(device_addr, size); }) {
        return device_memory.GetSpan(device_addr, size);
    }
    return nullptr;
}

[[nodiscard]] inline bool SmallBytesEqual(const u8* a, const u8* b, u32 size) noexcept {
    if (size >= 8) {
        u64 x0, y0;
        std::memcpy(&x0, a, sizeof(u64));
        std::memcpy(&y0, b, sizeof(u64));
        if (x0 != y0) {
            return false;
        }
    }
#ifdef ARCHITECTURE_x86_64
    if (size <= 256) [[likely]] {
        if (size >= 16) [[likely]] {
            u32 off = 0;
            while (off + 16 < size) {
                const __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + off));
                const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + off));
                if (_mm_movemask_epi8(_mm_cmpeq_epi8(va, vb)) != 0xFFFF) {
                    return false;
                }
                off += 16;
            }
            const __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + size - 16));
            const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + size - 16));
            return _mm_movemask_epi8(_mm_cmpeq_epi8(va, vb)) == 0xFFFF;
        }
        if (size >= 8) {
            u64 x1, y1;
            std::memcpy(&x1, a + size - 8, sizeof(u64));
            std::memcpy(&y1, b + size - 8, sizeof(u64));
            return x1 == y1;
        }
        for (u32 i = 0; i < size; ++i) {
            if (a[i] != b[i]) {
                return false;
            }
        }
        return true;
    }
#endif
    return std::memcmp(a, b, size) == 0;
}

/// The blocks of a `size`-byte range (bit n: bytes [64n, 64n + 64)).
[[nodiscard]] inline u64 RangeBlocks(u32 size) noexcept {
    const u32 blocks = (size + 63) / 64;
    return blocks >= 64 ? ~u64{0} : (u64{1} << blocks) - 1;
}

inline void SmallBytesCopy(u8* dst, const u8* src, u32 size) noexcept;

/// Copies the blocks of `need` (EDEN_NX2_UBO_READ_RANGES) or, when they are every block of the
/// range, all of it. `poison` fills the blocks left out with 0xff (the verify: a read of one
/// shows). Returns what the destination holds, for Slot::copied.
template <class Reuse>
u64 CopyReadBlocks(Reuse& reuse, u8* dst, const u8* src, u32 size, u64 need, bool poison) {
    const u64 all = RangeBlocks(size);
    need &= all;
    if (need == all) {
        SmallBytesCopy(dst, src, size);
        return ~u64{0};
    }
    ++reuse.partial_copies;
    for (u64 left = all; left != 0;) {
        const u32 first = static_cast<u32>(std::countr_zero(left));
        const bool read = ((need >> first) & 1) != 0;
        // The run of blocks from `first` with the same answer
        const u64 run_bits = (read ? ~need : need) & left & ~((u64{1} << first) - 1);
        const u32 end_block = run_bits == 0 ? 64 : static_cast<u32>(std::countr_zero(run_bits));
        const u32 begin = first * 64;
        const u32 end = (std::min)(end_block * 64, size);
        if (read) {
            std::memcpy(dst + begin, src + begin, end - begin);
        } else {
            reuse.skipped_bytes += end - begin;
            if (poison) {
                std::memset(dst + begin, 0xff, end - begin);
            }
        }
        left &= end_block >= 64 ? 0 : ~((u64{1} << end_block) - 1);
    }
    return need;
}

inline void SmallBytesCopy(u8* dst, const u8* src, u32 size) noexcept {
#ifdef ARCHITECTURE_x86_64
    if (size <= 256) [[likely]] {
        if (size >= 16) [[likely]] {
            u32 off = 0;
            while (off + 16 < size) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + off),
                                 _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off)));
                off += 16;
            }
            _mm_storeu_si128(
                reinterpret_cast<__m128i*>(dst + size - 16),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + size - 16)));
            return;
        }
        if (size >= 8) {
            u64 a, b;
            std::memcpy(&a, src, 8);
            std::memcpy(&b, src + size - 8, 8);
            std::memcpy(dst, &a, 8);
            std::memcpy(dst + size - 8, &b, 8);
            return;
        }
        if (size >= 4) {
            u32 a, b;
            std::memcpy(&a, src, 4);
            std::memcpy(&b, src + size - 4, 4);
            std::memcpy(dst, &a, 4);
            std::memcpy(dst + size - 4, &b, 4);
            return;
        }
        for (u32 i = 0; i < size; ++i) {
            dst[i] = src[i];
        }
        return;
    }
#endif
    std::memcpy(dst, src, size);
}

template <class Runtime, class DeviceMemory, class Reuse>
[[nodiscard]] bool BindUniformSlotReusing(Reuse& reuse, typename Reuse::Slot& slot,
                                          Runtime& runtime, DeviceMemory& device_memory,
                                          size_t bind_stage, u32 binding_index, u64 device_addr,
                                          u32 size, bool verify_keeps, u32* kept_size, u64 need,
                                          bool poison) {
    need &= RangeBlocks(size);
    const u8* const direct_ptr = DirectUniformPointer(device_memory, device_addr, size);
    if (slot.direct != 0) {
        // Keeps use the allocation, not its CPU copy. The next comparison and the verifier
        // still need the previous bind's bytes. Never read back from `span` (write-combined BAR).
        const bool snapshot = --slot.direct == 0 || verify_keeps;
        if (snapshot) {
            if (direct_ptr != nullptr) [[likely]] {
                SmallBytesCopy(slot.bytes.data(), direct_ptr, size);
            } else {
                device_memory.ReadBlockUnsafe(device_addr, slot.bytes.data(), size);
            }
        }
        slot.device_addr = device_addr;
        slot.size = size;
        const std::span<u8> span = runtime.BindMappedUniformBuffer(bind_stage, binding_index, size);
        if (direct_ptr != nullptr) [[likely]] {
            slot.copied = CopyReadBlocks(reuse, span.data(), direct_ptr, size, need, poison);
        } else if (snapshot) {
            slot.copied = CopyReadBlocks(reuse, span.data(), slot.bytes.data(), size, need, poison);
        } else {
            device_memory.ReadBlockUnsafe(device_addr, span.data(), size);
            slot.copied = ~u64{0};
        }
        slot.ref = runtime.LastStreamUniformRef();
        slot.tick = runtime.CurrentTick();
        if (kept_size != nullptr) {
            *kept_size = size;
        }
        return true;
    }
    if (direct_ptr != nullptr) [[likely]] {
        const bool same_bytes =
            slot.size >= size && SmallBytesEqual(slot.bytes.data(), direct_ptr, size);
        if (same_bytes && slot.tick == runtime.CurrentTick() && (slot.copied & need) == need) {
            slot.misses = 0;
            slot.direct_cap = Reuse::DirectBinds;
            if (slot.device_addr != device_addr) {
                slot.device_addr = device_addr;
                slot.size = size;
            }
            runtime.RebindStreamUniform(slot.ref, size);
            if (kept_size != nullptr) {
                *kept_size = size;
            }
            return true;
        }
        const bool enter_direct = !same_bytes && !verify_keeps &&
                                  (slot.misses + 1 >= Reuse::MissStreak);
        if (!same_bytes && !enter_direct) {
            SmallBytesCopy(slot.bytes.data(), direct_ptr, size);
        }
        const std::span<u8> span = runtime.BindMappedUniformBuffer(bind_stage, binding_index, size);
        slot.copied = CopyReadBlocks(reuse, span.data(), direct_ptr, size, need, poison);
        slot.ref = runtime.LastStreamUniformRef();
        slot.tick = runtime.CurrentTick();
        slot.device_addr = device_addr;
        slot.size = size;
        if (same_bytes) {
            slot.misses = 0;
            slot.direct_cap = Reuse::DirectBinds;
        } else if (enter_direct || ++slot.misses >= Reuse::MissStreak) {
            slot.misses = 0;
            slot.direct = slot.direct_cap;
            if (slot.direct_cap < Reuse::DirectBindsMax) {
                slot.direct_cap = static_cast<u16>(
                    (std::min<u32>)(u32{slot.direct_cap} * 2, Reuse::DirectBindsMax));
            }
        }
        if (kept_size != nullptr) {
            *kept_size = size;
        }
        return true;
    }

    u8* const scratch = reuse.scratch.data();
    device_memory.ReadBlockUnsafe(device_addr, scratch, size);

    const bool same_bytes =
        slot.size >= size && std::memcmp(slot.bytes.data(), scratch, size) == 0;
    if (same_bytes && slot.tick == runtime.CurrentTick() && (slot.copied & need) == need) {
        slot.misses = 0;
        slot.direct_cap = Reuse::DirectBinds;
        if (slot.device_addr != device_addr) {
            slot.device_addr = device_addr;
            slot.size = size;
        }
        runtime.RebindStreamUniform(slot.ref, size);
        if (kept_size != nullptr) {
            *kept_size = size;
        }
        return true;
    }
    const std::span<u8> span = runtime.BindMappedUniformBuffer(bind_stage, binding_index, size);
    slot.copied = CopyReadBlocks(reuse, span.data(), scratch, size, need, poison);
    slot.ref = runtime.LastStreamUniformRef();
    // After the allocation: the tick the stream region is tagged with is the one current now.
    slot.tick = runtime.CurrentTick();
    slot.device_addr = device_addr;
    slot.size = size;
    if (same_bytes) {
        slot.misses = 0;
        slot.direct_cap = Reuse::DirectBinds;
    } else {
        const bool enter_direct = !verify_keeps && (slot.misses + 1 >= Reuse::MissStreak);
        if (!enter_direct) {
            std::memcpy(slot.bytes.data(), scratch, size);
        }
        if (enter_direct || ++slot.misses >= Reuse::MissStreak) {
            slot.misses = 0;
            slot.direct = slot.direct_cap;
            if (slot.direct_cap < Reuse::DirectBindsMax) {
                slot.direct_cap = static_cast<u16>(
                    (std::min<u32>)(u32{slot.direct_cap} * 2, Reuse::DirectBindsMax));
            }
        }
    }
    if (kept_size != nullptr) {
        *kept_size = size;
    }
    return true;
}

} // namespace uniform_reuse_detail

/// Binds the small uniform buffer at `device_addr` for (stage, cbuf `index`) through the stream
/// buffer, reusing the slot's previous allocation when the bytes and the command buffer are the
/// same. Returns false (nothing bound) when the buffer does not qualify, so the caller binds it
/// the classic way.
template <class Runtime, class DeviceMemory>
[[nodiscard]] bool BindSmallUniformReusing(
    UniformStreamReuse<typename Runtime::StreamUniformRef>& reuse, Runtime& runtime,
    DeviceMemory& device_memory, size_t stage, u32 index, u32 binding_index, u64 device_addr,
    u32 size, bool verify_keeps, u32* kept_size = nullptr, u64 need = ~u64{0},
    bool poison = false) {
    using Reuse = UniformStreamReuse<typename Runtime::StreamUniformRef>;
    if (size == 0 || size > Reuse::MaxBytes || stage >= Reuse::NumStages ||
        index >= Reuse::NumSlots) {
        return false;
    }
    return uniform_reuse_detail::BindUniformSlotReusing(
        reuse, reuse.slots[stage][index], runtime, device_memory, stage, binding_index, device_addr,
        size, verify_keeps, kept_size, need, poison);
}

template <class Runtime, class DeviceMemory>
[[nodiscard]] bool BindSmallUniformReusing(Runtime& runtime, DeviceMemory& device_memory,
                                           size_t stage, u32 index, u32 binding_index,
                                           u64 device_addr, u32 size, bool verify_keeps = true) {
    return BindSmallUniformReusing(UniformStreamReuseState<typename Runtime::StreamUniformRef>(),
                                   runtime, device_memory, stage, index, binding_index, device_addr,
                                   size, verify_keeps);
}

/// Whether RebindKeptUniform binds the slot's last allocation again for this range: the slot's
/// last bind read the same range (or a larger prefix of it) in the command buffer that is current.
template <class Runtime>
[[nodiscard]] bool KeptUniformMatches(
    const UniformStreamReuse<typename Runtime::StreamUniformRef>& reuse, Runtime& runtime,
    size_t stage, u32 index, u64 device_addr, u32 size, u64 need = ~u64{0}) {
    using Reuse = UniformStreamReuse<typename Runtime::StreamUniformRef>;
    if (size == 0 || size > Reuse::MaxBytes || stage >= Reuse::NumStages ||
        index >= Reuse::NumSlots) {
        return false;
    }
    const typename Reuse::Slot& slot = reuse.slots[stage][index];
    need &= uniform_reuse_detail::RangeBlocks(size);
    return slot.size >= size && slot.device_addr == device_addr &&
           slot.tick == runtime.CurrentTick() && (slot.copied & need) == need;
}

template <class Runtime>
[[nodiscard]] bool KeptUniformMatches(Runtime& runtime, size_t stage, u32 index, u64 device_addr,
                                      u32 size) {
    return KeptUniformMatches(UniformStreamReuseState<typename Runtime::StreamUniformRef>(),
                              runtime, stage, index, device_addr, size);
}

/// Uniform keeps: binds the slot's last allocation again without reading guest memory,
/// when that bind read the same range (or a larger prefix) in this command buffer.
template <class Runtime>
[[nodiscard]] bool RebindKeptUniform(
    const UniformStreamReuse<typename Runtime::StreamUniformRef>& reuse, Runtime& runtime,
    size_t stage, u32 index, u64 device_addr, u32 size, u64 need = ~u64{0}) {
    if (!KeptUniformMatches(reuse, runtime, stage, index, device_addr, size, need)) {
        return false;
    }
    const auto& slot = reuse.slots[stage][index];
    runtime.RebindStreamUniform(slot.ref, size);
    return true;
}

template <class Runtime>
[[nodiscard]] bool RebindKeptUniform(Runtime& runtime, size_t stage, u32 index, u64 device_addr,
                                     u32 size) {
    return RebindKeptUniform(UniformStreamReuseState<typename Runtime::StreamUniformRef>(), runtime,
                             stage, index, device_addr, size);
}

/// FNV-1a of a uniform range's bytes: EDEN_NX2_UBO_KEEP_VERIFY's check of a keep way.
[[nodiscard]] inline u64 KeptBytesHash(const u8* bytes, u32 size) noexcept {
    u64 hash = 0xcbf29ce484222325ULL;
    for (u32 i = 0; i < size; ++i) {
        hash = (hash ^ bytes[i]) * 0x100000001b3ULL;
    }
    return hash;
}

/// The bytes guest memory holds at a range (a pointer to them, or to `scratch` they were read to).
template <class DeviceMemory, size_t N>
[[nodiscard]] const u8* GuestUniformBytes(DeviceMemory& device_memory, u64 device_addr, u32 size,
                                          std::array<u8, N>& scratch) {
    if (const u8* const direct =
            uniform_reuse_detail::DirectUniformPointer(device_memory, device_addr, size)) {
        return direct;
    }
    device_memory.ReadBlockUnsafe(device_addr, scratch.data(), size);
    return scratch.data();
}

/// EDEN_NX2_UBO_KEEP_VERIFY: whether guest memory still holds the bytes the slot's last
/// bind read from the range RebindKeptUniform would reuse, with `verify_keeps` enabled.
template <class Runtime, class DeviceMemory>
[[nodiscard]] bool KeptUniformHolds(
    UniformStreamReuse<typename Runtime::StreamUniformRef>& reuse, DeviceMemory& device_memory,
    size_t stage, u32 index, u64 device_addr, u32 size) {
    using Reuse = UniformStreamReuse<typename Runtime::StreamUniformRef>;
    if (size == 0 || size > Reuse::MaxBytes || stage >= Reuse::NumStages ||
        index >= Reuse::NumSlots) {
        return false;
    }
    const typename Reuse::Slot& slot = reuse.slots[stage][index];
    if (slot.size < size || slot.device_addr != device_addr) {
        return false;
    }
    if (const u8* const direct_ptr =
            uniform_reuse_detail::DirectUniformPointer(device_memory, device_addr, size)) {
        return std::memcmp(slot.bytes.data(), direct_ptr, size) == 0;
    }
    device_memory.ReadBlockUnsafe(device_addr, reuse.scratch.data(), size);
    return std::memcmp(slot.bytes.data(), reuse.scratch.data(), size) == 0;
}

template <class Runtime, class DeviceMemory>
[[nodiscard]] bool KeptUniformHolds(DeviceMemory& device_memory, size_t stage, u32 index,
                                    u64 device_addr, u32 size) {
    return KeptUniformHolds<Runtime>(UniformStreamReuseState<typename Runtime::StreamUniformRef>(),
                                     device_memory, stage, index, device_addr, size);
}

} // namespace VideoCommon
