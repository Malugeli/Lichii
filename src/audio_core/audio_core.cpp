// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#include <cstdlib>
#include "audio_core/audio_core.h"
#include "audio_core/sink/sink_details.h"
#include "common/logging.h"
#include "common/settings.h"
#include "core/core.h"

namespace AudioCore {

AudioCore::AudioCore(Core::System& system) {
    audio_manager.emplace();
    CreateSinks();
    // Must be created after the sinks
    adsp.emplace(system, *output_sink);
}

AudioCore ::~AudioCore() {
    Shutdown();
}

void AudioCore::CreateSinks() {
    const auto& sink_id{Settings::values.sink_id};
    const auto& audio_output_device_id{Settings::values.audio_output_device_id};
    const auto& audio_input_device_id{Settings::values.audio_input_device_id};

    // EDEN_NX2_NO_AUDIO=1 (gameplay harness runs): the null sink whatever the config says
    const char* const no_audio = std::getenv("EDEN_NX2_NO_AUDIO");
    const bool force_null = no_audio != nullptr && no_audio[0] == '1';
    const Settings::AudioEngine engine =
        force_null ? Settings::AudioEngine::Null : sink_id.GetValue();
    if (force_null) {
        LOG_INFO(Service_Audio, "EDEN_NX2_NO_AUDIO: using the null audio sink");
    }
    output_sink = Sink::CreateSinkFromID(engine, audio_output_device_id.GetValue());
    input_sink = Sink::CreateSinkFromID(engine, audio_input_device_id.GetValue());
    input_sink->SetDeviceVolume(Settings::values.microphone_volume.GetValue() / 100.0f);
}

void AudioCore::Shutdown() {
    audio_manager->Shutdown();
}

AudioManager& AudioCore::GetAudioManager() {
    return *audio_manager;
}

Sink::Sink& AudioCore::GetOutputSink() {
    return *output_sink;
}

Sink::Sink& AudioCore::GetInputSink() {
    return *input_sink;
}

ADSP::ADSP& AudioCore::ADSP() {
    return *adsp;
}

} // namespace AudioCore
