// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2013 Dolphin Emulator Project / 2015 Citra Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <atomic>
#include <optional>
#include <string_view>
#include <chrono>
#include <memory>
#include <ratio>

#include "common/common_types.h"

namespace Common {

class Event;

class WallClock {
public:
    static constexpr u64 CNTFRQ = 19'200'000;         // CNTPCT_EL0 Frequency = 19.2 MHz
    static constexpr u64 Switch2CNTFRQ = 31'250'000;  // Switch 2 CNTPCT_EL0 Frequency = 31.25 MHz
    static constexpr u64 GPUTickFreq = 614'400'000;   // GM20B GPU Tick Frequency = 614.4 MHz
    static constexpr u64 CPUTickFreq = 1'020'000'000; // T210/4 A57 CPU Tick Frequency = 1020.0 MHz

    explicit WallClock(bool invariant, u64 rdtsc_frequency_) noexcept;

    /// Sets the guest counter's frequency: CNTFRQ, or Switch2CNTFRQ for Switch 2 titles (their SDK
    /// converts ticks with a constant 31.25 MHz). Called at boot, before guest code runs.
    void SetGuestCNTFRQ(u64 frequency);

    /// @returns The guest counter's frequency (CNTFRQ_EL0).
    [[nodiscard]] u64 GetGuestCNTFRQ() const {
        return guest_cntfrq.load(std::memory_order_relaxed);
    }

    /// @returns Emulated CPU ticks (single core timing) as guest CNTPCT ticks.
    [[nodiscard]] u64 CPUTickToGuestCNTPCT(u64 cpu_tick) const;

    /// @returns The time in nanoseconds since the construction of this clock.
    std::chrono::nanoseconds GetTimeNS() const;

    /// @returns The time in microseconds since the construction of this clock.
    std::chrono::microseconds GetTimeUS() const;

    /// @returns The time in milliseconds since the construction of this clock.
    std::chrono::milliseconds GetTimeMS() const;

    /// @returns The guest CNTPCT ticks (at GetGuestCNTFRQ()) since the construction of this clock.
    s64 GetCNTPCT() const;

    /// @returns The guest GPU ticks since the construction of this clock.
    s64 GetGPUTick() const;

    /// @returns The raw host timer ticks since an indeterminate epoch.
    s64 GetUptime() const;

    /// @returns Whether the clock directly uses the host's hardware clock.
    bool IsNative() const;

    // @returns Nanoseconds to native ticks
    u64 NsToTicks(std::chrono::nanoseconds ns) const;

    static inline u64 NSToCNTPCT(u64 ns) {
        return ns * NsToCNTPCTRatio::num / NsToCNTPCTRatio::den;
    }

    static inline u64 NSToGPUTick(u64 ns) {
        return ns * NsToGPUTickRatio::num / NsToGPUTickRatio::den;
    }

    // Cycle Timing

    static inline u64 CPUTickToNS(u64 cpu_tick) {
        return cpu_tick * CPUTickToNsRatio::num / CPUTickToNsRatio::den;
    }

    static inline u64 CPUTickToUS(u64 cpu_tick) {
        return cpu_tick * CPUTickToUsRatio::num / CPUTickToUsRatio::den;
    }

    static inline u64 CPUTickToCNTPCT(u64 cpu_tick) {
        return cpu_tick * CPUTickToCNTPCTRatio::num / CPUTickToCNTPCTRatio::den;
    }

    static inline u64 CPUTickToGPUTick(u64 cpu_tick) {
        return cpu_tick * CPUTickToGPUTickRatio::num / CPUTickToGPUTickRatio::den;
    }

    using NsRatio = std::nano;
    using UsRatio = std::micro;
    using MsRatio = std::milli;

    using NsToUsRatio = std::ratio_divide<std::nano, std::micro>;
    using NsToMsRatio = std::ratio_divide<std::nano, std::milli>;
    using NsToCNTPCTRatio = std::ratio<CNTFRQ, std::nano::den>;
    using NsToGPUTickRatio = std::ratio<GPUTickFreq, std::nano::den>;

    // Cycle Timing

    using CPUTickToNsRatio = std::ratio<std::nano::den, CPUTickFreq>;
    using CPUTickToUsRatio = std::ratio<std::micro::den, CPUTickFreq>;
    using CPUTickToCNTPCTRatio = std::ratio<CNTFRQ, CPUTickFreq>;
    using CPUTickToGPUTickRatio = std::ratio<GPUTickFreq, CPUTickFreq>;

    std::atomic<u64> guest_cntfrq{CNTFRQ};
#if defined(ARCHITECTURE_x86_64)
    u64 rdtsc_frequency;
    u64 ns_rdtsc_factor;
    u64 us_rdtsc_factor;
    u64 ms_rdtsc_factor;
    u64 rdtsc_ns_integer;
    u64 rdtsc_ns_factor;
    std::atomic<u64> cntpct_rdtsc_factor;
    u64 gputick_rdtsc_factor;
    bool invariant;
#elif defined(HAS_NCE)
    using FactorType = unsigned __int128;
    [[nodiscard]] inline FactorType GetGuestCNTFRQFactor() const {
        return guest_cntfrq_factor;
    }
    u64 host_cntfrq;
    FactorType ns_cntfrq_factor;
    FactorType us_cntfrq_factor;
    FactorType ms_cntfrq_factor;
    FactorType cntfrq_ns_factor;
    FactorType guest_cntfrq_factor;
    FactorType gputick_cntfrq_factor;
#endif
};

#ifdef ARCHITECTURE_x86_64
/// x86/x64 CPU capabilities that may be detected by this module
struct CPUCaps {
    enum class Manufacturer : u8 {
        Unknown = 0,
        Intel = 1,
        AMD = 2,
        Hygon = 3,
    };

    static Manufacturer ParseManufacturer(std::string_view brand_string);

    Manufacturer manufacturer;
    char brand_string[13];

    char cpu_string[48];

    u32 base_frequency;
    u32 max_frequency;
    u32 bus_frequency;

    u32 tsc_crystal_ratio_denominator;
    u32 tsc_crystal_ratio_numerator;
    u32 crystal_frequency;
    u64 tsc_frequency; // Derived from the above three values

    bool sse3 : 1;
    bool ssse3 : 1;
    bool sse4_1 : 1;
    bool sse4_2 : 1;

    bool avx : 1;
    bool avx2 : 1;
    bool avx512f : 1;
    bool avx512dq : 1;
    bool avx512cd : 1;
    bool avx512bw : 1;
    bool avx512vl : 1;
    bool avx512vbmi : 1;
    bool avx512bitalg : 1;

    bool aes : 1;
    bool bmi1 : 1;
    bool bmi2 : 1;
    bool f16c : 1;
    bool fma : 1;
    bool gfni : 1;
    bool invariant_tsc : 1;
    bool lzcnt : 1;
    bool monitorx : 1;
    bool movbe : 1;
    bool pclmulqdq : 1;
    bool popcnt : 1;
    bool sha : 1;
    bool waitpkg : 1;
};
#else
struct CPUCaps {
    bool padding;
};
#endif

/// Detects CPU core count
std::optional<int> GetProcessorCount();

/// @brief Global cpu caps
extern const CPUCaps g_cpu_caps;
/// @brief Global wall clock
extern WallClock g_wall_clock;

/// EDEN_NX2_GUEST_TIME_FREEZE=1 (gameplay harness): the guest clock (g_wall_clock, x64) stands
/// still while the host blocks on the GPU (pipeline builds, the split front waiting for the back),
/// so a replayed input script sees the same game time per frame however slow the host is, and the
/// route stays the same from run to run. Begin/End nest across threads; the clock stays monotonic.
namespace GuestTimeFreeze {
[[nodiscard]] bool Enabled();
void Begin();
void End();
/// EDEN_NX2_GUEST_TIME_LOCK=1: a guest present lets the guest clock run one more frame period
/// (EDEN_NX2_GUEST_TIME_LOCK_FPS, default 60). Called from Core::RecordGuestPresent.
void OnGuestPresent();
/// Total guest time held back so far, in host ticks (for the log).
[[nodiscard]] s64 HeldTicks();

/// EDEN_NX2_GUEST_TIME_LOCK=2 (gameplay harness, multicore): a virtual guest clock, so a replayed
/// route sees the same guest time at every guest frame whatever the host's speed. Guest time
/// never follows the host clock:
///  - each guest core has its own time, which the JIT moves on by the instructions it retires
///    (EDEN_NX2_GUEST_TIME_LOCK_TICK_PS picoseconds each, default 400); guest time is the
///    earliest busy core's, never past the next timing event. A core stops at the next event,
///    and EDEN_NX2_GUEST_TIME_LOCK_WINDOW_US (default 100) ahead of the slowest other core in
///    guest code, until the others catch up; it notices interrupts at slices of EDEN_NX2_GUEST_TIME_LOCK_SLICE_US (default
///    10) of its time. Clock reads on a core return its own time. TICK_PS=0 turns the counting
///    off: guest time then stands still while any core runs, except for the moves below;
///  - each guest read of the clock on a guest core moves it on by
///    EDEN_NX2_GUEST_TIME_LOCK_READ_NS (default 50), never past the next timing event (a game
///    spinning on the clock still gets there);
///  - when every guest core is idle, no hitch scope is open and the GPU has no queued work, the
///    timing thread moves it to the next timing event (vsync, timer, thread wake-up), no sooner
///    than the host's own clock gets there, so the game still runs in real time on a fast host.
/// A 60 fps game thus sees exactly one vsync period per guest present. Host stalls (pipeline
/// builds, GPU waits, service work) cost no guest time. If time stood still for
/// EDEN_NX2_GUEST_TIME_LOCK_STUCK_MS (default 1000) of host time with no hitch scope open, it moves
/// on to the next event anyway and logs it ("forced"): that is the one host-dependent step left.
[[nodiscard]] bool Virtual();
/// Marks the calling thread as guest core `core`'s host thread (CpuManager), whose clock reads
/// move virtual time on.
void MarkGuestCoreThread(size_t core);
/// Virtual mode with the JIT counting instructions (TICK_PS != 0).
[[nodiscard]] bool Ticking();
/// The JIT's cycle counter on a guest core thread: `ticks` instructions retired; how many it may
/// run before it returns (0: none, at its next event or window).
void GuestTicks(u64 ticks);
[[nodiscard]] u64 GuestTicksRemaining();
/// Before a core enters guest code (ticking): waits until it may run again, or `interrupted`.
void WaitForBudget(const std::atomic<bool>& interrupted);
/// The calling guest core enters / leaves the JIT (ticking): only cores in guest code bound how
/// far the others may run ahead.
void GuestCode(bool inside);
/// Wakes cores in WaitForBudget to look at `interrupted` again.
void NotifyBudgetWaiters();
/// The calling guest core runs a thread that last ran at `thread_ns` of guest time: the core's
/// time catches up, so a thread never sees time go back when it moves between cores.
void EnterThread(s64 thread_ns);
/// The calling guest core's own time (ticking), otherwise guest time.
[[nodiscard]] s64 CoreNow();
/// Guest work that stands for time passing without a clock read. Each moves virtual time on by
/// its quantum, as a read does (never past the next event), so a core that polls a flag through
/// SVCs, yields or spin hints still gets to the event that sets it:
///  - GuestSvc: any SVC (EDEN_NX2_GUEST_TIME_LOCK_SVC_NS, default 100);
///  - Spin::Yield: svcSleepThread with 0 or a negative yield type (..._YIELD_NS, default 1000);
///  - Spin::Hint: a WFE, WFI or YIELD instruction (..._HINT_NS, default 1000).
/// Only on guest core threads, in virtual mode.
enum class Spin : u8 { Yield, Hint };
void GuestSvc(u32 svc);
void GuestSpin(Spin kind);
/// Logs what each guest core is doing when guest time is stuck (the kernel); `dump_stacks` asks
/// for the guest threads' stacks too. nullptr to clear.
using CoreReporter = void (*)(void* context, bool dump_stacks);
void SetCoreReporter(CoreReporter reporter, void* context);
/// Guest core `core` went idle / was woken (PhysicalCore), by a waker at `wake_ns` (CoreNow).
void IdleEnter(size_t core);
void IdleExit(size_t core, s64 wake_ns);
/// The timing thread's event, woken when the last guest core goes idle (nullptr to clear).
void SetVirtualTimer(Event* event);
/// Clock reads on guest cores stop at `ns`, the next timing event (the timing thread, under its
/// queue lock); LowerVirtualLimit when an earlier event is scheduled.
void SetVirtualLimit(s64 ns);
void LowerVirtualLimit(s64 ns);
/// The timing thread's wait for guest time to reach `next_ns`; it returns early whenever the
/// caller should look at its queue again.
void VirtualWait(s64 next_ns);
/// Whether the GPU still has guest work queued (video_core); nullptr to clear. `progress` gets a
/// value that changes whenever the GPU moves on: queued work that stops moving for
/// EDEN_NX2_GUEST_TIME_LOCK_GPU_STALL_MS (default 250) waits on the guest and holds no more.
using GpuPendingProbe = bool (*)(void* context, u64& progress);
void SetGpuPendingProbe(GpuPendingProbe probe, void* context);
/// The real-time clock the guest sees, in seconds since 1970: in virtual mode a fixed start
/// (EDEN_NX2_GUEST_TIME_LOCK_RTC, default 2026-01-01) plus the guest time since boot.
[[nodiscard]] std::optional<s64> VirtualRtcSeconds();

class Scope {
public:
    Scope() : active{Enabled()} {
        if (active) {
            Begin();
        }
    }
    ~Scope() {
        if (active) {
            End();
        }
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

private:
    bool active;
};
} // namespace GuestTimeFreeze

} // namespace Common
