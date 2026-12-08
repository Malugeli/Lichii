// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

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
