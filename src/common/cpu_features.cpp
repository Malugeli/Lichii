// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2013 Dolphin Emulator Project / 2015 Citra Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <cstring>
#include <fstream>
#include <iterator>
#include <optional>
#include <algorithm>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#include <fmt/format.h>
#ifdef _WIN32
#include <windows.h>
#elif defined(__DragonFly__) || defined(__FreeBSD__)
#include <sys/types.h>
#include <machine/cpufunc.h>
#elif defined(__ANDROID__)
#include <sys/system_properties.h>
#endif

#include "common/steady_clock.h"
#include "common/uint128.h"
#include "common/bit_util.h"
#include "common/common_types.h"
#include "common/cpu_features.h"
#include "common/logging.h"
#include "common/thread.h"

#ifdef ARCHITECTURE_x86_64
#include "common/x64/rdtsc.h"
#ifdef _MSC_VER
#include <intrin.h>
static inline u64 xgetbv(u32 index) { return _xgetbv(index); }
#else
static inline void __cpuidex(int info[4], u32 function_id, u32 subfunction_id) {
#if defined(__DragonFly__) || defined(__FreeBSD__)
    // Despite the name, this is just do_cpuid() with ECX as second input.
    cpuid_count((u_int)function_id, (u_int)subfunction_id, (u_int*)info);
#else
    info[0] = function_id;    // eax
    info[2] = subfunction_id; // ecx
    __asm__("cpuid"
            : "=a"(info[0]), "=b"(info[1]), "=c"(info[2]), "=d"(info[3])
            : "a"(function_id), "c"(subfunction_id));
#endif
}
static inline void __cpuid(int info[4], u32 function_id) { return __cpuidex(info, function_id, 0); }
#define _XCR_XFEATURE_ENABLED_MASK 0
static inline u64 xgetbv(u32 index) {
    u32 eax, edx;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(index));
    return ((u64)edx << 32) | eax;
}
#endif // _MSC_VER
#endif

namespace Common {
#ifdef ARCHITECTURE_x86_64
CPUCaps::Manufacturer CPUCaps::ParseManufacturer(std::string_view brand_string) {
    if (brand_string == "GenuineIntel") {
        return Manufacturer::Intel;
    } else if (brand_string == "AuthenticAMD") {
        return Manufacturer::AMD;
    } else if (brand_string == "HygonGenuine") {
        return Manufacturer::Hygon;
    }
    return Manufacturer::Unknown;
}

std::optional<int> GetProcessorCount() {
#if defined(_WIN32)
    // Get the buffer length.
    DWORD length = 0;
    GetLogicalProcessorInformation(nullptr, &length);
    if (GetLastError() != ERROR_INSUFFICIENT_BUFFER) {
        LOG_ERROR(Frontend, "Failed to query core count.");
        return std::nullopt;
    }
    std::vector<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> buffer(
        length / sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION));
    // Now query the core count.
    if (!GetLogicalProcessorInformation(buffer.data(), &length)) {
        LOG_ERROR(Frontend, "Failed to query core count.");
        return std::nullopt;
    }
    return static_cast<int>(
        std::count_if(buffer.cbegin(), buffer.cend(), [](const auto& proc_info) {
            return proc_info.Relationship == RelationProcessorCore;
        }));
#elif defined(__unix__)
    const int thread_count = std::thread::hardware_concurrency();
    std::ifstream smt("/sys/devices/system/cpu/smt/active");
    char state = '0';
    if (smt) {
        smt.read(&state, sizeof(state));
    }
    switch (state) {
    case '0':
        return thread_count;
    case '1':
        return thread_count / 2;
    default:
        return std::nullopt;
    }
#else
    // Shame on you
    return std::nullopt;
#endif
}

/// @brief Detects the various CPU features
const CPUCaps g_cpu_caps = [] {
    CPUCaps caps = {};

    // Assumes the CPU supports the CPUID instruction. Those that don't would likely not support
    // Lichii at all anyway
    int cpu_id[4];

    // Detect CPU's CPUID capabilities and grab manufacturer string
    __cpuid(cpu_id, 0x00000000);
    const u32 max_std_fn = cpu_id[0]; // EAX

    std::memset(caps.brand_string, 0, std::size(caps.brand_string));
    std::memcpy(&caps.brand_string[0], &cpu_id[1], sizeof(u32));
    std::memcpy(&caps.brand_string[4], &cpu_id[3], sizeof(u32));
    std::memcpy(&caps.brand_string[8], &cpu_id[2], sizeof(u32));

    caps.manufacturer = CPUCaps::ParseManufacturer(caps.brand_string);

    // Set reasonable default cpu string even if brand string not available
    std::strncpy(caps.cpu_string, caps.brand_string, std::size(caps.brand_string));

    __cpuid(cpu_id, 0x80000000);

    const u32 max_ex_fn = cpu_id[0];

    // Detect family and other miscellaneous features
    if (max_std_fn >= 1) {
        __cpuid(cpu_id, 0x00000001);
        caps.sse3 = Common::Bit<0>(cpu_id[2]);
        caps.pclmulqdq = Common::Bit<1>(cpu_id[2]);
        caps.ssse3 = Common::Bit<9>(cpu_id[2]);
        caps.sse4_1 = Common::Bit<19>(cpu_id[2]);
        caps.sse4_2 = Common::Bit<20>(cpu_id[2]);
        caps.movbe = Common::Bit<22>(cpu_id[2]);
        caps.popcnt = Common::Bit<23>(cpu_id[2]);
        caps.aes = Common::Bit<25>(cpu_id[2]);
        caps.f16c = Common::Bit<29>(cpu_id[2]);

        // AVX support requires 3 separate checks:
        //  - Is the AVX bit set in CPUID?
        //  - Is the XSAVE bit set in CPUID?
        //  - XGETBV result has the XCR bit set.
        if (Common::Bit<28>(cpu_id[2]) && Common::Bit<27>(cpu_id[2])) {
            if ((xgetbv(_XCR_XFEATURE_ENABLED_MASK) & 0x6) == 0x6) {
                caps.avx = true;
                if (Common::Bit<12>(cpu_id[2]))
                    caps.fma = true;
            }
        }

        if (max_std_fn >= 7) {
            __cpuidex(cpu_id, 0x00000007, 0x00000000);
            // Can't enable AVX{2,512} unless the XSAVE/XGETBV checks above passed
            if (caps.avx) {
                caps.avx2 = Common::Bit<5>(cpu_id[1]);
                caps.avx512f = Common::Bit<16>(cpu_id[1]);
                caps.avx512dq = Common::Bit<17>(cpu_id[1]);
                caps.avx512cd = Common::Bit<28>(cpu_id[1]);
                caps.avx512bw = Common::Bit<30>(cpu_id[1]);
                caps.avx512vl = Common::Bit<31>(cpu_id[1]);
                caps.avx512vbmi = Common::Bit<1>(cpu_id[2]);
                caps.avx512bitalg = Common::Bit<12>(cpu_id[2]);
            }

            caps.bmi1 = Common::Bit<3>(cpu_id[1]);
            caps.bmi2 = Common::Bit<8>(cpu_id[1]);
            caps.sha = Common::Bit<29>(cpu_id[1]);

            caps.waitpkg = Common::Bit<5>(cpu_id[2]);
            caps.gfni = Common::Bit<8>(cpu_id[2]);
        }
    }

    if (max_ex_fn >= 0x80000004) {
        // Extract CPU model string
        __cpuid(cpu_id, 0x80000002);
        std::memcpy(caps.cpu_string, cpu_id, sizeof(cpu_id));
        __cpuid(cpu_id, 0x80000003);
        std::memcpy(caps.cpu_string + 16, cpu_id, sizeof(cpu_id));
        __cpuid(cpu_id, 0x80000004);
        std::memcpy(caps.cpu_string + 32, cpu_id, sizeof(cpu_id));
    }

    if (max_ex_fn >= 0x80000001) {
        // Check for more features
        __cpuid(cpu_id, 0x80000001);
        caps.lzcnt = Common::Bit<5>(cpu_id[2]);
        caps.monitorx = Common::Bit<29>(cpu_id[2]);
    }

    if (max_ex_fn >= 0x80000007) {
        __cpuid(cpu_id, 0x80000007);
        caps.invariant_tsc = Common::Bit<8>(cpu_id[3]);
    }

    if (max_std_fn >= 0x15) {
        __cpuid(cpu_id, 0x15);
        caps.tsc_crystal_ratio_denominator = cpu_id[0];
        caps.tsc_crystal_ratio_numerator = cpu_id[1];
        caps.crystal_frequency = cpu_id[2];
        // Some CPU models might not return a crystal frequency.
        // The CPU model can be detected to use the values from turbostat
        // https://github.com/torvalds/linux/blob/master/tools/power/x86/turbostat/turbostat.c#L5569
        // but it's easier to just estimate the TSC tick rate for these cases.
        if (caps.tsc_crystal_ratio_denominator) {
            caps.tsc_frequency = u64(caps.crystal_frequency)
                * caps.tsc_crystal_ratio_numerator / caps.tsc_crystal_ratio_denominator;
        } else {
            caps.tsc_frequency = X64::EstimateRDTSCFrequency();
        }
    }

    // AMD CPUs have no leaf 0x15 (Zen 4 stops at 0x10): measure their invariant TSC too, or every
    // guest clock read (CNTPCT, which games read thousands of times a frame) goes through the
    // host's much slower QueryPerformanceCounter. Intel CPUs that have the leaf but report no
    // crystal frequency (e.g. Coffee Lake) keep the OS clock: an i5-9400F crashed at launch on the
    // measured RDTSC clock.
    if (max_std_fn < 0x15 && caps.invariant_tsc && caps.tsc_frequency == 0) {
        caps.tsc_frequency = X64::EstimateRDTSCFrequency();
    }

    if (max_std_fn >= 0x16) {
        __cpuid(cpu_id, 0x16);
        caps.base_frequency = cpu_id[0];
        caps.max_frequency = cpu_id[1];
        caps.bus_frequency = cpu_id[2];
    }
    return caps;
}();

#else

#endif

#if defined(ARCHITECTURE_x86_64)
WallClock::WallClock(bool invariant_, u64 rdtsc_frequency_) noexcept
    : rdtsc_frequency{rdtsc_frequency_}
    , ns_rdtsc_factor{invariant_ ? GetFixedPoint64Factor(NsRatio::den, rdtsc_frequency_) : 0}
    , us_rdtsc_factor{invariant_ ? GetFixedPoint64Factor(UsRatio::den, rdtsc_frequency_) : 0}
    , ms_rdtsc_factor{invariant_ ? GetFixedPoint64Factor(MsRatio::den, rdtsc_frequency_) : 0}
    , rdtsc_ns_integer{invariant_ ? rdtsc_frequency_ / NsRatio::den : 1}
    , rdtsc_ns_factor{invariant_ ? GetFixedPoint64Factor(rdtsc_frequency_ % NsRatio::den, NsRatio::den) : 0}
    , cntpct_rdtsc_factor{invariant_ ? GetFixedPoint64Factor(CNTFRQ, rdtsc_frequency_) : 0}
    , gputick_rdtsc_factor{invariant_ ? GetFixedPoint64Factor(GPUTickFreq, rdtsc_frequency_) : 0}
    , invariant{invariant_}
{}

namespace {
bool VirtualMode();
s64 ReadVirtual();
} // namespace

std::chrono::nanoseconds WallClock::GetTimeNS() const {
    if (VirtualMode())
        return std::chrono::nanoseconds{ReadVirtual()};
    if (!invariant)
        return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch());
    return std::chrono::nanoseconds{MultiplyHigh(GetUptime(), ns_rdtsc_factor)};
}

std::chrono::microseconds WallClock::GetTimeUS() const {
    if (VirtualMode())
        return std::chrono::microseconds{ReadVirtual() / 1'000};
    if (!invariant)
        return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch());
    return std::chrono::microseconds{MultiplyHigh(GetUptime(), us_rdtsc_factor)};
}

std::chrono::milliseconds WallClock::GetTimeMS() const {
    if (VirtualMode())
        return std::chrono::milliseconds{ReadVirtual() / 1'000'000};
    if (!invariant)
        return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch());
    return std::chrono::milliseconds{MultiplyHigh(GetUptime(), ms_rdtsc_factor)};
}

s64 WallClock::GetCNTPCT() const {
    if (VirtualMode())
        return static_cast<s64>(MultiplyAndDivide64(static_cast<u64>(ReadVirtual()),
                                                    GetGuestCNTFRQ(), NsRatio::den));
    if (!invariant)
        return MultiplyAndDivide64(GetUptime(), GetGuestCNTFRQ(), NsRatio::den);
    return MultiplyHigh(GetUptime(), cntpct_rdtsc_factor.load(std::memory_order_relaxed));
}

void WallClock::SetGuestCNTFRQ(u64 frequency) {
    guest_cntfrq.store(frequency, std::memory_order_relaxed);
    if (invariant) {
        cntpct_rdtsc_factor.store(GetFixedPoint64Factor(frequency, rdtsc_frequency),
                                  std::memory_order_relaxed);
    }
}

s64 WallClock::GetGPUTick() const {
    if (VirtualMode())
        return static_cast<s64>(
            MultiplyAndDivide64(static_cast<u64>(ReadVirtual()), GPUTickFreq, NsRatio::den));
    if (!invariant)
        return GetUptime() * NsToGPUTickRatio::num / NsToGPUTickRatio::den;
    return MultiplyHigh(GetUptime(), gputick_rdtsc_factor);
}

namespace {
// Guest time for replayed gameplay runs (EDEN_NX2_GUEST_TIME_FREEZE=1 or EDEN_NX2_GUEST_TIME_LOCK=1).
// Lock: the guest clock may run at most one frame period past the guest time of the last present,
// so every guest frame sees the same game time however slow the host is (shader builds, a GPU-bound
// frame). Freeze (older): the clock stands still only while the host waits on the GPU.
struct GuestTimeState {
    std::mutex mutex;
    int depth{};                  // host GPU waits in progress (guarded by mutex)
    std::atomic<int> busy{};      // same, readable without the mutex
    std::atomic<bool> frozen{};
    std::atomic<s64> offset{};    // guest uptime = raw - offset (before the cap)
    std::atomic<s64> frozen_at{};
    std::atomic<s64> high_water{};
    std::atomic<s64> held{};
    std::atomic<s64> cap{std::numeric_limits<s64>::max()};
    std::atomic<s64> capped_since{}; // raw time the clock first hit the cap (0: not capped)
    s64 frame_ticks{};
    s64 idle_ticks{};
};
GuestTimeState& State() {
    static GuestTimeState state;
    return state;
}
s64 RawUptime(bool invariant) {
    if (!invariant)
        return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    return s64(Common::X64::FencedRDTSC());
}
bool EnvOn(const char* name) {
    const char* const value = std::getenv(name);
    return value != nullptr && value[0] == '1';
}
bool LockMode() {
    static const bool lock = EnvOn("EDEN_NX2_GUEST_TIME_LOCK");
    return lock;
}
bool VirtualMode() {
    static const bool on = [] {
        const char* const value = std::getenv("EDEN_NX2_GUEST_TIME_LOCK");
        return value != nullptr && value[0] == '2';
    }();
    return on;
}
bool FreezeMode() {
    static const bool freeze =
        EnvOn("EDEN_NX2_GUEST_TIME_FREEZE") && !LockMode() && !VirtualMode();
    return freeze;
}
// Guest uptime now, before the monotonic clamp (lock mode: capped at one frame past the present).
s64 GuestNow(GuestTimeState& s, s64 raw) {
    const s64 value = raw - s.offset.load(std::memory_order_acquire);
    const s64 cap = s.cap.load(std::memory_order_acquire);
    return value < cap ? value : cap;
}
// Lock mode: the next frame may run one frame period past now. Caller holds the mutex.
void AdvanceCap(GuestTimeState& s, s64 raw) {
    const s64 now = std::max(GuestNow(s, raw), s.high_water.load(std::memory_order_acquire));
    const s64 old_offset = s.offset.load(std::memory_order_relaxed);
    if (raw - old_offset > now) {
        // The clock sat at the cap: it continues from there instead of jumping ahead.
        s.held.fetch_add((raw - now) - old_offset, std::memory_order_relaxed);
        s.offset.store(raw - now, std::memory_order_release);
    }
    s.capped_since.store(0, std::memory_order_relaxed);
    s.cap.store(now + s.frame_ticks, std::memory_order_release);
}

// EDEN_NX2_GUEST_TIME_LOCK=2 (GuestTimeFreeze::Virtual): guest time in ns, moved only by guest
// clock reads on guest cores and by the timing thread when the guest waits for its next event.
constexpr s64 VirtualStartNs = 10'000'000'000; // Guest time at boot, the same in every run
s64 EnvNumber(const char* name, s64 fallback) {
    const char* const text = std::getenv(name);
    return text != nullptr && text[0] != '\0' ? std::strtoll(text, nullptr, 10) : fallback;
}
s64 HostNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
// What keeps the timing thread from moving guest time on to the next event.
enum class Hold { None, Cores, Scope, Gpu };
constexpr size_t MaxVirtualCores = 8;
constexpr u8 CoreAbsent = 0; // not a running guest core (yet)
constexpr u8 CoreBusy = 1;
constexpr u8 CoreIdle = 2;
// A guest core: what it did that moved virtual time on (written only by its host thread) and,
// when ticking, its own time.
struct alignas(64) VirtualCoreCounters {
    std::atomic<u64> reads{};
    std::atomic<u64> svcs{};
    std::atomic<u64> yields{};
    std::atomic<u64> hints{};
    std::atomic<u32> last_svc{~0U};
    std::atomic<u8> state{CoreAbsent};
    std::atomic<bool> in_guest{}; // ticking: in the JIT's Run (PhysicalCore::RunThread)
    // Only moves on: the core's host thread adds to it, others raise it (RaiseTo).
    std::atomic<s64> local{VirtualStartNs};
    u64 rem_ps{}; // the core's host thread: picoseconds of ticks not yet a whole ns
};
void RaiseTo(std::atomic<s64>& value, s64 to) {
    s64 current = value.load(std::memory_order_acquire);
    while (current < to &&
           !value.compare_exchange_weak(current, to, std::memory_order_acq_rel,
                                        std::memory_order_acquire)) {
    }
}
void Bump(std::atomic<u64>& counter) {
    counter.store(counter.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
}
struct VirtualClock {
    std::atomic<s64> now{VirtualStartNs};
    std::atomic<s64> limit{std::numeric_limits<s64>::max()}; // reads stop here: the next event
    std::atomic<int> cores{};       // guest core threads
    std::atomic<int> idle{};        // of them in PhysicalCore::Idle and not interrupted
    std::atomic<u64> idle_exits{};  // wake-ups, to see one that raced a check
    std::atomic<Event*> timer{};
    std::mutex probe_mutex;
    GuestTimeFreeze::GpuPendingProbe probe{}; // guarded by probe_mutex
    void* probe_context{};
    GuestTimeFreeze::CoreReporter reporter{}; // guarded by probe_mutex
    void* reporter_context{};
    std::array<VirtualCoreCounters, MaxVirtualCores> per_core{};
    std::array<std::array<u64, 4>, MaxVirtualCores> reported{}; // timing thread: at the last step
    const s64 quantum = std::max<s64>(0, EnvNumber("EDEN_NX2_GUEST_TIME_LOCK_READ_NS", 50));
    const s64 svc_ns = std::max<s64>(0, EnvNumber("EDEN_NX2_GUEST_TIME_LOCK_SVC_NS", 100));
    const s64 yield_ns = std::max<s64>(0, EnvNumber("EDEN_NX2_GUEST_TIME_LOCK_YIELD_NS", 1000));
    const s64 hint_ns = std::max<s64>(0, EnvNumber("EDEN_NX2_GUEST_TIME_LOCK_HINT_NS", 1000));
    const s64 tick_ps = std::max<s64>(0, EnvNumber("EDEN_NX2_GUEST_TIME_LOCK_TICK_PS", 400));
    const bool ticking = tick_ps != 0;
    const s64 slice_ns =
        std::max<s64>(1, EnvNumber("EDEN_NX2_GUEST_TIME_LOCK_SLICE_US", 10)) * 1'000;
    const s64 window_ns = std::max<s64>(
        slice_ns, EnvNumber("EDEN_NX2_GUEST_TIME_LOCK_WINDOW_US", 100) * 1'000);
    std::mutex budget_mutex;
    std::condition_variable budget_cv;
    std::atomic<int> budget_waiters{};
    const s64 stuck_ns =
        std::max<s64>(1, EnvNumber("EDEN_NX2_GUEST_TIME_LOCK_STUCK_MS", 1000)) * 1'000'000;
    const u64 log_every =
        static_cast<u64>(std::max<s64>(1, EnvNumber("EDEN_NX2_GUEST_TIME_LOCK_LOG", 500)));
    const s64 gpu_stall_ns =
        std::max<s64>(1, EnvNumber("EDEN_NX2_GUEST_TIME_LOCK_GPU_STALL_MS", 250)) * 1'000'000;
    // Timing thread only.
    bool paced{};
    bool gpu_pending{};     // at the last check
    bool gpu_stalled{};     // ...and its queued work stopped moving
    u64 gpu_progress{};     // the probe's progress value then
    s64 gpu_progress_host{}; // host time it last changed
    s64 host_offset{}; // guest time t is due at host time t + host_offset
    s64 seen{};        // guest time at the last check, and the host time it last changed
    s64 seen_host{};
    // For the log.
    std::atomic<s64> jumped_ns{};
    std::atomic<s64> forced_ns{};
    std::atomic<s64> lag_ns{}; // host time the guest clock fell behind and did not make up
    std::atomic<u64> jumps{};
    std::atomic<u64> forced{};
    std::atomic<s64> wait_cores_ns{};
    std::atomic<s64> wait_scope_ns{};
    std::atomic<s64> wait_gpu_ns{};
    std::atomic<u64> gpu_stalls{};
    std::atomic<u64> presents{};
    std::atomic<s64> ticked_ns{};      // all cores' time from retired instructions
    std::atomic<s64> budget_wait_ns{}; // host time cores waited at their event or window
};
VirtualClock& VClock() {
    static VirtualClock clock;
    return clock;
}
thread_local bool t_guest_core{};
thread_local size_t t_guest_core_index{MaxVirtualCores};

void WakeVirtualTimer(VirtualClock& c) {
    if (Event* const timer = c.timer.load(std::memory_order_acquire)) {
        timer->Set();
    }
}

// Moves guest time on by `quantum`, up to the next event, and returns it.
s64 Creep(VirtualClock& c, s64 quantum) {
    s64 v = c.now.load(std::memory_order_acquire);
    if (quantum == 0) {
        return v;
    }
    while (true) {
        const s64 limit = c.limit.load(std::memory_order_acquire);
        if (v >= limit) {
            return v;
        }
        const s64 next = std::min(v + quantum, limit);
        if (c.now.compare_exchange_weak(v, next, std::memory_order_acq_rel,
                                        std::memory_order_acquire)) {
            if (next == limit) {
                WakeVirtualTimer(c); // the next event is due
            }
            return next;
        }
    }
}

// The calling thread's guest core, when it is one.
VirtualCoreCounters* MyCore(VirtualClock& c) {
    return t_guest_core && t_guest_core_index < MaxVirtualCores ? &c.per_core[t_guest_core_index]
                                                                 : nullptr;
}

void NotifyWaiters(VirtualClock& c) {
    if (c.budget_waiters.load(std::memory_order_seq_cst) != 0) {
        std::scoped_lock lock{c.budget_mutex};
        c.budget_cv.notify_all();
    }
}

// Ticking: guest time is the earliest busy core's time, never past the next event. With no busy
// core the timing thread moves it.
void AdvanceGlobal(VirtualClock& c) {
    s64 earliest = std::numeric_limits<s64>::max();
    bool any = false;
    for (VirtualCoreCounters& core : c.per_core) {
        if (core.state.load(std::memory_order_seq_cst) == CoreBusy) {
            any = true;
            earliest = std::min(earliest, core.local.load(std::memory_order_acquire));
        }
    }
    if (!any) {
        return;
    }
    const s64 limit = c.limit.load(std::memory_order_acquire);
    const s64 target = std::min(earliest, limit);
    s64 v = c.now.load(std::memory_order_acquire);
    while (true) {
        if (v >= target) {
            return;
        }
        if (c.now.compare_exchange_weak(v, target, std::memory_order_acq_rel,
                                        std::memory_order_acquire)) {
            break;
        }
    }
    if (target >= limit) {
        WakeVirtualTimer(c); // the next event is due
    }
    NotifyWaiters(c);
}

// Where core `self`'s time must stop: the next event, the window ahead of the other cores that
// run guest code, or the end of its slice (on a fixed grid of its own time, where it looks at
// interrupts). Only cores in guest code bound the window: one waiting here, or busy outside
// guest code (a long HLE call, a host wait), holds guest time but not the others, so the core
// furthest behind in guest code can always run, and no two cores wait for each other.
s64 BudgetEnd(VirtualClock& c, const VirtualCoreCounters& self, s64 local) {
    s64 behind = std::numeric_limits<s64>::max();
    for (const VirtualCoreCounters& core : c.per_core) {
        if (&core != &self && core.in_guest.load(std::memory_order_seq_cst) &&
            core.state.load(std::memory_order_seq_cst) == CoreBusy) {
            behind = std::min(behind, core.local.load(std::memory_order_acquire));
        }
    }
    const s64 window_end = behind == std::numeric_limits<s64>::max()
                               ? std::numeric_limits<s64>::max()
                               : behind + c.window_ns;
    const s64 grid = (local / c.slice_ns + 1) * c.slice_ns;
    return std::min({c.limit.load(std::memory_order_acquire), window_end, grid});
}

// Moves the calling guest core's time on by `quantum` (ticking: its own; otherwise guest time),
// up to the next event, and returns it.
s64 CoreCreep(VirtualClock& c, s64 quantum) {
    VirtualCoreCounters* const core = c.ticking ? MyCore(c) : nullptr;
    if (core == nullptr) {
        return Creep(c, quantum);
    }
    const s64 local = core->local.load(std::memory_order_acquire);
    const s64 limit = c.limit.load(std::memory_order_acquire);
    if (quantum == 0 || local >= limit) {
        return local;
    }
    const s64 next = std::min(local + quantum, limit);
    RaiseTo(core->local, next);
    if (next == limit) {
        AdvanceGlobal(c);
    }
    return core->local.load(std::memory_order_acquire);
}

// Guest time now. A read on a guest core moves it on by the read quantum, up to the next event;
// ticking, it reads the core's own time.
s64 ReadVirtual() {
    VirtualClock& c = VClock();
    if (!t_guest_core) {
        return c.now.load(std::memory_order_acquire);
    }
    if (t_guest_core_index < MaxVirtualCores) {
        Bump(c.per_core[t_guest_core_index].reads);
    }
    return CoreCreep(c, c.quantum);
}

// Forced step `forced`: what each guest core did since the previous one, and, when it is logged,
// what the kernel says the cores run.
void ReportStuckCores(VirtualClock& c, u64 forced, bool log) {
    std::string line;
    const size_t cores =
        std::min<size_t>(static_cast<size_t>(std::max(0, c.cores.load())), MaxVirtualCores);
    for (size_t i = 0; i < cores; ++i) {
        VirtualCoreCounters& counters = c.per_core[i];
        const std::array<u64, 4> now{counters.reads.load(std::memory_order_relaxed),
                                     counters.svcs.load(std::memory_order_relaxed),
                                     counters.yields.load(std::memory_order_relaxed),
                                     counters.hints.load(std::memory_order_relaxed)};
        std::array<u64, 4>& before = c.reported[i];
        if (log) {
            const u8 state = counters.state.load(std::memory_order_relaxed);
            fmt::format_to(std::back_inserter(line),
                           " core{}: {} at {:+.3f} ms reads={} svcs={} yields={} hints={} "
                           "last_svc={:#x};",
                           i,
                           state == CoreBusy   ? "busy"
                           : state == CoreIdle ? "idle"
                                               : "absent",
                           static_cast<double>(counters.local.load(std::memory_order_relaxed) -
                                               c.now.load(std::memory_order_relaxed)) /
                               1e6,
                           now[0] - before[0], now[1] - before[1], now[2] - before[2],
                           now[3] - before[3], counters.last_svc.load(std::memory_order_relaxed));
        }
        before = now;
    }
    if (!log) {
        return;
    }
    LOG_WARNING(Common, "GUEST TIME stuck #{}, per guest core since the last step:{}", forced, line);
    std::scoped_lock lock{c.probe_mutex};
    if (c.reporter != nullptr) {
        c.reporter(c.reporter_context, forced == 1 || forced == 4 || forced == 16);
    }
}

Hold Holding(VirtualClock& c, s64 host) {
    const u64 exits = c.idle_exits.load(std::memory_order_acquire);
    const int cores = c.cores.load(std::memory_order_acquire);
    if (cores == 0 || c.idle.load(std::memory_order_acquire) < cores) {
        return Hold::Cores;
    }
    if (State().busy.load(std::memory_order_acquire) != 0) {
        return Hold::Scope;
    }
    u64 progress = 0;
    bool gpu_pending;
    {
        std::scoped_lock lock{c.probe_mutex};
        gpu_pending = c.probe != nullptr && c.probe(c.probe_context, progress);
    }
    if (!gpu_pending) {
        c.gpu_pending = false;
    } else if (!c.gpu_pending || progress != c.gpu_progress) {
        c.gpu_pending = true;
        c.gpu_stalled = false;
        c.gpu_progress = progress;
        c.gpu_progress_host = host;
        return Hold::Gpu;
    } else if (host - c.gpu_progress_host < c.gpu_stall_ns) {
        return Hold::Gpu;
    } else if (!c.gpu_stalled) {
        // Queued work that does not move waits on the guest (a fence hold only a later list
        // releases, a wait the probe can't see): holding guest time for it would hang.
        c.gpu_stalled = true;
        const u64 stalls = c.gpu_stalls.fetch_add(1, std::memory_order_relaxed) + 1;
        if (stalls <= 16 || stalls % 256 == 0) {
            LOG_WARNING(Common,
                        "GUEST TIME GPU stall #{}: queued GPU work made no progress for {} ms; "
                        "guest time goes on without it",
                        stalls, (host - c.gpu_progress_host) / 1'000'000);
        }
    }
    // A core woken meanwhile (the GPU finishing signals the guest before it reports idle) runs
    // at the time it woke at.
    if (c.idle_exits.load(std::memory_order_acquire) != exits ||
        c.idle.load(std::memory_order_acquire) < cores) {
        return Hold::Cores;
    }
    return Hold::None;
}

// Timing thread: moves guest time from v to target, late_ns after the host time it was due at.
void AdvanceVirtual(VirtualClock& c, s64 v, s64 target, s64 host, s64 late_ns, bool forced) {
    if (!c.now.compare_exchange_strong(v, target, std::memory_order_acq_rel)) {
        return; // a read moved it meanwhile: the caller looks again
    }
    (forced ? c.forced_ns : c.jumped_ns).fetch_add(target - v, std::memory_order_relaxed);
    (forced ? c.forced : c.jumps).fetch_add(1, std::memory_order_relaxed);
    if (forced && c.ticking) {
        // The busy cores that held it (outside guest code) go on from there.
        for (VirtualCoreCounters& core : c.per_core) {
            if (core.state.load(std::memory_order_seq_cst) == CoreBusy) {
                RaiseTo(core.local, target);
            }
        }
        NotifyWaiters(c);
    }
    if (late_ns > 0) {
        // The host fell behind (the guest computed, the host stalled): go on from now.
        c.host_offset += late_ns;
        c.lag_ns.fetch_add(late_ns, std::memory_order_relaxed);
    }
    c.seen = target;
    c.seen_host = host;
}

void LogVirtualPresent(VirtualClock& c) {
    const u64 present = c.presents.fetch_add(1, std::memory_order_relaxed) + 1;
    if (present > 3 && present % c.log_every != 0) {
        return;
    }
    const auto ms = [](s64 ns) { return static_cast<double>(ns) / 1e6; };
    const s64 guest = c.now.load(std::memory_order_acquire) - VirtualStartNs;
    const s64 jumped = c.jumped_ns.load(std::memory_order_relaxed);
    const s64 forced = c.forced_ns.load(std::memory_order_relaxed);
    LOG_INFO(Common,
             "GUEST TIME present {} guest_ms={:.3f} event_ms={:.3f} run_ms={:.3f} forced={} "
             "forced_ms={:.3f} jumps={} held_ms={:.1f} waited_ms cores/scope/gpu={:.1f}/{:.1f}/{:.1f} "
             "gpu_stalls={} ticked_ms={:.1f} ahead_wait_ms={:.1f}",
             present, ms(guest), ms(jumped), ms(guest - jumped - forced),
             c.forced.load(std::memory_order_relaxed), ms(forced),
             c.jumps.load(std::memory_order_relaxed), ms(c.lag_ns.load(std::memory_order_relaxed)),
             ms(c.wait_cores_ns.load(std::memory_order_relaxed)),
             ms(c.wait_scope_ns.load(std::memory_order_relaxed)),
             ms(c.wait_gpu_ns.load(std::memory_order_relaxed)),
             c.gpu_stalls.load(std::memory_order_relaxed),
             ms(c.ticked_ns.load(std::memory_order_relaxed)),
             ms(c.budget_wait_ns.load(std::memory_order_relaxed)));
}
} // namespace

namespace GuestTimeFreeze {
bool Enabled() {
    return FreezeMode() || LockMode() || VirtualMode();
}

void Begin() {
    GuestTimeState& s = State();
    std::scoped_lock lock{s.mutex};
    s.busy.fetch_add(1, std::memory_order_relaxed);
    if (s.depth++ != 0 || !FreezeMode()) {
        return;
    }
    const s64 now = RawUptime(g_wall_clock.IsNative()) - s.offset.load(std::memory_order_relaxed);
    s.frozen_at.store(std::max(now, s.high_water.load(std::memory_order_acquire)),
                      std::memory_order_relaxed);
    s.frozen.store(true, std::memory_order_release);
}

void End() {
    GuestTimeState& s = State();
    std::scoped_lock lock{s.mutex};
    if (s.busy.fetch_sub(1, std::memory_order_relaxed) == 1 && VirtualMode()) {
        WakeVirtualTimer(VClock());
    }
    if (--s.depth != 0 || !FreezeMode()) {
        return;
    }
    const s64 raw = RawUptime(g_wall_clock.IsNative());
    const s64 resume = std::max(s.frozen_at.load(std::memory_order_relaxed),
                                s.high_water.load(std::memory_order_acquire));
    const s64 old_offset = s.offset.load(std::memory_order_relaxed);
    s.held.fetch_add((raw - resume) - old_offset, std::memory_order_relaxed);
    s.offset.store(raw - resume, std::memory_order_relaxed);
    s.frozen.store(false, std::memory_order_release);
}

void OnGuestPresent() {
    if (VirtualMode()) {
        LogVirtualPresent(VClock());
        return;
    }
    if (!LockMode()) {
        return;
    }
    GuestTimeState& s = State();
    std::scoped_lock lock{s.mutex};
    if (s.frame_ticks == 0) {
        const char* const fps_text = std::getenv("EDEN_NX2_GUEST_TIME_LOCK_FPS");
        const s64 fps = fps_text != nullptr ? std::max<s64>(1, std::strtoll(fps_text, nullptr, 10)) : 60;
        const s64 second = static_cast<s64>(g_wall_clock.NsToTicks(std::chrono::seconds{1}));
        s.frame_ticks = second / fps;
        // At the cap with no host stall for this long, time may run one more frame: games that
        // wait several vsyncs between presents (or load) must not crawl. Host stalls hold it.
        const char* const idle_text = std::getenv("EDEN_NX2_GUEST_TIME_LOCK_IDLE_MS");
        const s64 idle_ms = idle_text != nullptr ? std::max<s64>(1, std::strtoll(idle_text, nullptr, 10)) : 0;
        s.idle_ticks = idle_ms != 0 ? second * idle_ms / 1000 : s.frame_ticks;
    }
    AdvanceCap(s, RawUptime(g_wall_clock.IsNative()));
}

s64 HeldTicks() {
    if (VirtualMode()) {
        return static_cast<s64>(g_wall_clock.NsToTicks(
            std::chrono::nanoseconds{VClock().lag_ns.load(std::memory_order_relaxed)}));
    }
    return State().held.load(std::memory_order_relaxed);
}

bool Virtual() {
    return VirtualMode();
}

void MarkGuestCoreThread(size_t core) {
    t_guest_core = true;
    t_guest_core_index = std::min(core, MaxVirtualCores);
    VirtualClock& c = VClock();
    if (VirtualCoreCounters* const mine = MyCore(c)) {
        RaiseTo(mine->local, c.now.load(std::memory_order_acquire));
        mine->state.store(CoreBusy, std::memory_order_seq_cst);
    }
    c.cores.fetch_add(1, std::memory_order_acq_rel);
}

bool Ticking() {
    return VirtualMode() && VClock().ticking;
}

void GuestTicks(u64 ticks) {
    VirtualClock& c = VClock();
    VirtualCoreCounters* const core = MyCore(c);
    if (core == nullptr) {
        return;
    }
    const u64 ps = ticks * static_cast<u64>(c.tick_ps) + core->rem_ps;
    const s64 ns = static_cast<s64>(ps / 1'000);
    core->rem_ps = ps % 1'000;
    if (ns != 0) {
        core->local.fetch_add(ns, std::memory_order_acq_rel);
        c.ticked_ns.fetch_add(ns, std::memory_order_relaxed);
    }
    AdvanceGlobal(c);
    // A core waiting at its window may go on, even where guest time did not move.
    NotifyWaiters(c);
}

void GuestCode(bool inside) {
    VirtualClock& c = VClock();
    if (VirtualCoreCounters* const core = c.ticking ? MyCore(c) : nullptr) {
        core->in_guest.store(inside, std::memory_order_seq_cst);
        if (!inside) {
            NotifyWaiters(c); // no longer bounds the others' window
        }
    }
}

u64 GuestTicksRemaining() {
    VirtualClock& c = VClock();
    VirtualCoreCounters* const core = MyCore(c);
    if (core == nullptr) {
        return 1'000;
    }
    const s64 local = core->local.load(std::memory_order_acquire);
    const s64 end = BudgetEnd(c, *core, local);
    if (end <= local) {
        return 0;
    }
    const u64 ps = static_cast<u64>(end - local) * 1'000;
    if (ps <= core->rem_ps) {
        return 1;
    }
    const u64 tick_ps = static_cast<u64>(c.tick_ps);
    return (ps - core->rem_ps + tick_ps - 1) / tick_ps;
}

void WaitForBudget(const std::atomic<bool>& interrupted) {
    VirtualClock& c = VClock();
    VirtualCoreCounters* const core = c.ticking ? MyCore(c) : nullptr;
    if (core == nullptr) {
        return;
    }
    // With no timing thread (before it starts, at shutdown) nothing would move guest time on.
    const auto may_run = [&] {
        const s64 local = core->local.load(std::memory_order_acquire);
        return BudgetEnd(c, *core, local) > local ||
               c.timer.load(std::memory_order_acquire) == nullptr;
    };
    if (may_run()) {
        return;
    }
    // All busy cores may be at the next event: guest time gets there and the event runs.
    AdvanceGlobal(c);
    if (may_run() || interrupted.load(std::memory_order_acquire)) {
        return;
    }
    const s64 start = HostNs();
    {
        std::unique_lock lock{c.budget_mutex};
        c.budget_waiters.fetch_add(1, std::memory_order_seq_cst);
        while (!may_run() && !interrupted.load(std::memory_order_seq_cst)) {
            c.budget_cv.wait_for(lock, std::chrono::microseconds{200});
        }
        c.budget_waiters.fetch_sub(1, std::memory_order_seq_cst);
    }
    c.budget_wait_ns.fetch_add(HostNs() - start, std::memory_order_relaxed);
}

void NotifyBudgetWaiters() {
    NotifyWaiters(VClock());
}

void EnterThread(s64 thread_ns) {
    VirtualClock& c = VClock();
    if (VirtualCoreCounters* const core = c.ticking ? MyCore(c) : nullptr) {
        RaiseTo(core->local, thread_ns);
    }
}

s64 CoreNow() {
    VirtualClock& c = VClock();
    if (VirtualCoreCounters* const core = c.ticking ? MyCore(c) : nullptr) {
        return core->local.load(std::memory_order_acquire);
    }
    return c.now.load(std::memory_order_acquire);
}

void GuestSvc(u32 svc) {
    if (!VirtualMode() || !t_guest_core) {
        return;
    }
    VirtualClock& c = VClock();
    if (t_guest_core_index < MaxVirtualCores) {
        VirtualCoreCounters& counters = c.per_core[t_guest_core_index];
        Bump(counters.svcs);
        counters.last_svc.store(svc, std::memory_order_relaxed);
    }
    CoreCreep(c, c.svc_ns);
}

void GuestSpin(Spin kind) {
    if (!VirtualMode() || !t_guest_core) {
        return;
    }
    VirtualClock& c = VClock();
    if (t_guest_core_index < MaxVirtualCores) {
        VirtualCoreCounters& counters = c.per_core[t_guest_core_index];
        Bump(kind == Spin::Yield ? counters.yields : counters.hints);
    }
    CoreCreep(c, kind == Spin::Yield ? c.yield_ns : c.hint_ns);
}

void SetCoreReporter(CoreReporter reporter, void* context) {
    VirtualClock& c = VClock();
    std::scoped_lock lock{c.probe_mutex};
    c.reporter = reporter;
    c.reporter_context = context;
}

void IdleEnter(size_t core) {
    VirtualClock& c = VClock();
    if (c.ticking && core < MaxVirtualCores) {
        // Out of the earliest-core set: guest time may move on to the next busy core.
        c.per_core[core].state.store(CoreIdle, std::memory_order_seq_cst);
        AdvanceGlobal(c);
    }
    if (c.idle.fetch_add(1, std::memory_order_acq_rel) + 1 >=
        c.cores.load(std::memory_order_acquire)) {
        WakeVirtualTimer(c);
    }
}

void IdleExit(size_t core, s64 wake_ns) {
    VirtualClock& c = VClock();
    if (c.ticking && core < MaxVirtualCores) {
        // Busy first, so guest time can't move past it; then it runs from when it was woken.
        VirtualCoreCounters& woken = c.per_core[core];
        woken.state.store(CoreBusy, std::memory_order_seq_cst);
        RaiseTo(woken.local, std::max(wake_ns, c.now.load(std::memory_order_acquire)));
    }
    // Counted before the core leaves the idle count, so a check that read both sees one of them.
    c.idle_exits.fetch_add(1, std::memory_order_acq_rel);
    c.idle.fetch_sub(1, std::memory_order_acq_rel);
}

void SetVirtualTimer(Event* event) {
    VClock().timer.store(event, std::memory_order_release);
}

void SetVirtualLimit(s64 ns) {
    VirtualClock& c = VClock();
    c.limit.store(ns, std::memory_order_release);
    // Cores that stopped at the event that just ran go on.
    NotifyWaiters(c);
}

void LowerVirtualLimit(s64 ns) {
    std::atomic<s64>& limit = VClock().limit;
    s64 current = limit.load(std::memory_order_acquire);
    while (ns < current &&
           !limit.compare_exchange_weak(current, ns, std::memory_order_acq_rel)) {
    }
}

void VirtualWait(s64 next_ns) {
    VirtualClock& c = VClock();
    Event* const timer = c.timer.load(std::memory_order_acquire);
    if (timer == nullptr) {
        std::this_thread::sleep_for(std::chrono::milliseconds{1});
        return;
    }
    const s64 v = c.now.load(std::memory_order_acquire);
    if (v >= next_ns) {
        return;
    }
    const s64 host = HostNs();
    if (!c.paced) {
        c.paced = true;
        c.host_offset = host - v;
        c.seen = v;
        c.seen_host = host;
    }
    if (v != c.seen) {
        c.seen = v;
        c.seen_host = host;
    }
    // An event scheduled since the caller read its queue lowered the limit.
    const s64 target = std::min(next_ns, c.limit.load(std::memory_order_acquire));
    if (target <= v) {
        return;
    }
    const Hold hold = Holding(c, host);
    if (hold == Hold::None) {
        // The guest waits for the event: it gets there no sooner than the host's clock does.
        const s64 due = target + c.host_offset;
        if (host < due) {
            timer->WaitFor(std::chrono::nanoseconds{std::min<s64>(due - host, 2'000'000)});
            return;
        }
        AdvanceVirtual(c, v, target, host, host - due, false);
        return;
    }
    // Before the guest cores run (cores == 0) guest time waits for them. A scope (a GPU drain, a
    // hitch) ends with host work alone: it gets ten times as long, so only a hang steps it.
    const s64 stuck_after = hold == Hold::Scope ? c.stuck_ns * 10 : c.stuck_ns;
    if (c.cores.load(std::memory_order_acquire) != 0 && host - c.seen_host >= stuck_after) {
        const u64 forced = c.forced.load(std::memory_order_relaxed) + 1;
        const bool log = forced <= 16 || forced % 256 == 0;
        if (log) {
            LOG_WARNING(Common,
                        "GUEST TIME forced step #{} of {:.3f} ms to the next event: no guest time "
                        "for {} ms of host time ({})",
                        forced, static_cast<double>(target - v) / 1e6,
                        (host - c.seen_host) / 1'000'000,
                        hold == Hold::Gpu     ? "the GPU has queued work"
                        : hold == Hold::Scope ? "a GPU drain or hitch scope is open"
                        : c.ticking ? "a busy guest core's time does not move: it waits outside "
                                      "guest code"
                                    : "guest cores run without reading the clock");
        }
        ReportStuckCores(c, forced, log);
        AdvanceVirtual(c, v, target, host, std::max<s64>(0, host - (target + c.host_offset)),
                       true);
        return;
    }
    timer->WaitFor(std::chrono::microseconds{hold == Hold::Cores ? 500 : 100});
    const s64 waited = HostNs() - host;
    (hold == Hold::Gpu ? c.wait_gpu_ns : hold == Hold::Scope ? c.wait_scope_ns : c.wait_cores_ns)
        .fetch_add(waited, std::memory_order_relaxed);
}

void SetGpuPendingProbe(GpuPendingProbe probe, void* context) {
    VirtualClock& c = VClock();
    std::scoped_lock lock{c.probe_mutex};
    c.probe = probe;
    c.probe_context = context;
}

std::optional<s64> VirtualRtcSeconds() {
    if (!VirtualMode()) {
        return std::nullopt;
    }
    static const s64 start = EnvNumber("EDEN_NX2_GUEST_TIME_LOCK_RTC", 1'767'225'600);
    return start + (VClock().now.load(std::memory_order_acquire) - VirtualStartNs) / 1'000'000'000;
}
} // namespace GuestTimeFreeze

s64 WallClock::GetUptime() const {
    if (VirtualMode())
        return static_cast<s64>(NsToTicks(std::chrono::nanoseconds{ReadVirtual()}));
    if (!FreezeMode() && !LockMode())
        return RawUptime(invariant);
    GuestTimeState& s = State();
    const s64 raw = RawUptime(invariant);
    s64 value;
    if (s.frozen.load(std::memory_order_acquire)) {
        value = s.frozen_at.load(std::memory_order_relaxed);
    } else {
        value = GuestNow(s, raw);
        if (LockMode() && value == s.cap.load(std::memory_order_relaxed)) {
            // At the cap with no present: after idle_ticks at the cap while the host waits on
            // nothing (no hitch scope open), allow one more frame.
            s64 since = s.capped_since.load(std::memory_order_relaxed);
            if (since == 0) {
                s.capped_since.compare_exchange_strong(since, raw, std::memory_order_relaxed);
            } else if (s.frame_ticks != 0 && raw - since > s.idle_ticks &&
                       s.busy.load(std::memory_order_relaxed) == 0 && s.mutex.try_lock()) {
                if (s.capped_since.load(std::memory_order_relaxed) == since) {
                    AdvanceCap(s, raw);
                }
                s.mutex.unlock();
            }
        }
    }
    // Monotonic for every reader: a read that raced a change never goes back in time.
    s64 seen = s.high_water.load(std::memory_order_relaxed);
    while (value > seen && !s.high_water.compare_exchange_weak(seen, value, std::memory_order_acq_rel)) {
    }
    return std::max(value, seen);
}

bool WallClock::IsNative() const {
    return invariant;
}

u64 WallClock::NsToTicks(std::chrono::nanoseconds ns) const {
    return ns.count() * rdtsc_ns_integer + MultiplyHigh(ns.count(), rdtsc_ns_factor);
}
#elif defined(HAS_NCE)
namespace {
[[nodiscard]] Common::WallClock::FactorType GetFixedPointFactor(u64 num, u64 den) noexcept {
    return (Common::WallClock::FactorType(num) << 64) / den;
}
[[nodiscard]] u64 MultiplyHigh(u64 m, Common::WallClock::FactorType factor) noexcept {
    return static_cast<u64>((m * factor) >> 64);
}
[[nodiscard]] s64 GetHostCNTFRQ() noexcept {
    u64 cntfrq_el0 = 0;
#ifdef __ANDROID__
    std::string_view board{""};
    char buffer[PROP_VALUE_MAX];
    int len{__system_property_get("ro.product.board", buffer)};
    board = std::string_view(buffer, static_cast<size_t>(len));
    if (board == "s5e9925") { // Exynos 2200
        cntfrq_el0 = 25600000;
    } else if (board == "exynos2100") { // Exynos 2100
        cntfrq_el0 = 26000000;
    } else if (board == "exynos9810") { // Exynos 9810
        cntfrq_el0 = 26000000;
    } else if (board == "s5e8825") { // Exynos 1280
        cntfrq_el0 = 26000000;
    } else {
        asm volatile("mrs %[cntfrq_el0], cntfrq_el0" : [cntfrq_el0] "=r"(cntfrq_el0));
    }
    return cntfrq_el0;
#else
    asm volatile("mrs %[cntfrq_el0], cntfrq_el0" : [cntfrq_el0] "=r"(cntfrq_el0));
    return cntfrq_el0;
#endif
}
} // namespace

WallClock::WallClock(bool invariant_, u64 rdtsc_frequency_) noexcept {
    host_cntfrq = std::max<u64>(GetHostCNTFRQ(), 1);
    ns_cntfrq_factor = GetFixedPointFactor(NsRatio::den, host_cntfrq);
    us_cntfrq_factor = GetFixedPointFactor(UsRatio::den, host_cntfrq);
    ms_cntfrq_factor = GetFixedPointFactor(MsRatio::den, host_cntfrq);
    cntfrq_ns_factor = GetFixedPointFactor(host_cntfrq, NsRatio::den);
    guest_cntfrq_factor = GetFixedPointFactor(CNTFRQ, host_cntfrq);
    gputick_cntfrq_factor = GetFixedPointFactor(GPUTickFreq, host_cntfrq);
}

std::chrono::nanoseconds WallClock::GetTimeNS() const {
    return std::chrono::nanoseconds{MultiplyHigh(GetUptime(), ns_cntfrq_factor)};
}

std::chrono::microseconds WallClock::GetTimeUS() const {
    return std::chrono::microseconds{MultiplyHigh(GetUptime(), us_cntfrq_factor)};
}

std::chrono::milliseconds WallClock::GetTimeMS() const {
    return std::chrono::milliseconds{MultiplyHigh(GetUptime(), ms_cntfrq_factor)};
}

s64 WallClock::GetCNTPCT() const {
    return MultiplyHigh(GetUptime(), guest_cntfrq_factor);
}

void WallClock::SetGuestCNTFRQ(u64 frequency) {
    guest_cntfrq.store(frequency, std::memory_order_relaxed);
    guest_cntfrq_factor = GetFixedPointFactor(frequency, host_cntfrq);
}

s64 WallClock::GetGPUTick() const {
    return MultiplyHigh(GetUptime(), gputick_cntfrq_factor);
}

s64 WallClock::GetUptime() const {
    s64 cntvct_el0 = 0;
    asm volatile(
        "dsb ish\n\t"
        "mrs %[cntvct_el0], cntvct_el0\n\t"
        "dsb ish\n\t"
        : [cntvct_el0] "=r"(cntvct_el0)
    );
    return cntvct_el0;
}

bool WallClock::IsNative() const {
    return true;
}

u64 WallClock::NsToTicks(std::chrono::nanoseconds ns) const {
    return MultiplyHigh(ns.count(), cntfrq_ns_factor);
}
#else
WallClock::WallClock(bool invariant_, u64 rdtsc_frequency_) noexcept {}

std::chrono::nanoseconds WallClock::GetTimeNS() const {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch());
}

std::chrono::microseconds WallClock::GetTimeUS() const {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch());
}

std::chrono::milliseconds WallClock::GetTimeMS() const {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch());
}

s64 WallClock::GetCNTPCT() const {
    return MultiplyAndDivide64(GetUptime(), GetGuestCNTFRQ(), NsRatio::den);
}

void WallClock::SetGuestCNTFRQ(u64 frequency) {
    guest_cntfrq.store(frequency, std::memory_order_relaxed);
}

s64 WallClock::GetGPUTick() const {
    return GetUptime() * NsToGPUTickRatio::num / NsToGPUTickRatio::den;
}

s64 WallClock::GetUptime() const {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool WallClock::IsNative() const {
    return false;
}

u64 WallClock::NsToTicks(std::chrono::nanoseconds ns) const {
    return ns.count();
}
#endif

u64 WallClock::CPUTickToGuestCNTPCT(u64 cpu_tick) const {
    return MultiplyAndDivide64(cpu_tick, GetGuestCNTFRQ(), CPUTickFreq);
}

// Wall clock MUST be initialized AFTER g_cpu_caps
// C++ only guarantees ctor init in the order they appear in TU
WallClock g_wall_clock = [] {
#if defined(ARCHITECTURE_x86_64)
    auto const& caps = Common::g_cpu_caps;
    return WallClock(caps.invariant_tsc && caps.tsc_frequency > std::nano::den, caps.tsc_frequency);
#elif defined(HAS_NCE)
    return WallClock(false, 1);
#else
    return WallClock(true, 1);
#endif
}();
} // namespace Common
