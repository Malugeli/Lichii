// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <mutex>

#include "common/common_types.h"

// One callback run at every guest present (Core::RecordGuestPresent), on the guest thread that
// presents, before the present waits for its fence. The gameplay harness (EDEN_NX2_TAS_RECORD /
// EDEN_NX2_TAS_PLAY, input_common/drivers/tas_input.cpp) steps its input script here, so a script
// line belongs to a guest frame and not to a host frame.
namespace Common::GuestPresentHook {

using Callback = void (*)(void* context, u64 present);

struct State {
    std::mutex mutex;
    Callback callback{};
    void* context{};
};

inline State g_state;

/// Sets (or, with nullptr, clears) the callback. Clearing waits for a running call to return.
inline void Set(Callback callback, void* context) {
    std::scoped_lock lock{g_state.mutex};
    g_state.callback = callback;
    g_state.context = context;
}

/// present: the 1-based guest present count.
inline void Notify(u64 present) {
    std::scoped_lock lock{g_state.mutex};
    if (g_state.callback != nullptr) {
        g_state.callback(g_state.context, present);
    }
}

} // namespace Common::GuestPresentHook

namespace Common::TasHarness {

/// Set while the gameplay harness plays a script (EDEN_NX2_TAS_PLAY): input engines other than
/// the TAS one drop their updates, so a key or controller touched in the test window can't steer
/// the route.
inline std::atomic<bool> g_playing{};

[[nodiscard]] inline bool Playing() {
    return g_playing.load(std::memory_order_relaxed);
}

/// Writes the guest's controller state now instead of at the next HID update (hid_core sets it;
/// EDEN_NX2_GUEST_TIME_LOCK=2 calls it after each script line), so the line the guest reads in a
/// frame does not depend on when the HID timer runs.
struct InputFlush {
    std::mutex mutex;
    void (*callback)(void* context){};
    void* context{};
};

inline InputFlush g_input_flush;

inline void SetInputFlush(void (*callback)(void* context), void* context) {
    std::scoped_lock lock{g_input_flush.mutex};
    g_input_flush.callback = callback;
    g_input_flush.context = context;
}

inline void FlushInput() {
    std::scoped_lock lock{g_input_flush.mutex};
    if (g_input_flush.callback != nullptr) {
        g_input_flush.callback(g_input_flush.context);
    }
}

} // namespace Common::TasHarness
