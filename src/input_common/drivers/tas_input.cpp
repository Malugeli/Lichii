// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string_view>
#include <fmt/ranges.h>

#include "common/cpu_features.h"
#include "common/fs/file.h"
#include "common/fs/fs_types.h"
#include "common/fs/path_util.h"
#include "common/guest_present_hook.h"
#include "common/logging.h"
#include "common/settings.h"
#include "input_common/drivers/tas_input.h"

namespace InputCommon::TasInput {

enum class Tas::TasAxis : u8 {
    StickX,
    StickY,
    SubstickX,
    SubstickY,
    Undefined,
};

// Supported keywords and buttons from a TAS file
constexpr std::array<std::pair<std::string_view, TasButton>, 18> text_to_tas_button = {
    std::pair{"KEY_A", TasButton::BUTTON_A},
    {"KEY_B", TasButton::BUTTON_B},
    {"KEY_X", TasButton::BUTTON_X},
    {"KEY_Y", TasButton::BUTTON_Y},
    {"KEY_LSTICK", TasButton::STICK_L},
    {"KEY_RSTICK", TasButton::STICK_R},
    {"KEY_L", TasButton::TRIGGER_L},
    {"KEY_R", TasButton::TRIGGER_R},
    {"KEY_PLUS", TasButton::BUTTON_PLUS},
    {"KEY_MINUS", TasButton::BUTTON_MINUS},
    {"KEY_DLEFT", TasButton::BUTTON_LEFT},
    {"KEY_DUP", TasButton::BUTTON_UP},
    {"KEY_DRIGHT", TasButton::BUTTON_RIGHT},
    {"KEY_DDOWN", TasButton::BUTTON_DOWN},
    {"KEY_SL", TasButton::BUTTON_SL},
    {"KEY_SR", TasButton::BUTTON_SR},
    // These buttons are disabled to avoid TAS input from activating hotkeys
    // {"KEY_CAPTURE", TasButton::BUTTON_CAPTURE},
    // {"KEY_HOME", TasButton::BUTTON_HOME},
    {"KEY_ZL", TasButton::TRIGGER_ZL},
    {"KEY_ZR", TasButton::TRIGGER_ZR},
};

Tas::Tas(std::string input_engine_) : InputEngine(std::move(input_engine_)) {
    for (size_t player_index = 0; player_index < PLAYER_NUMBER; player_index++) {
        PadIdentifier identifier{
            .guid = Common::UUID{},
            .port = player_index,
            .pad = 0,
        };
        PreSetController(identifier);
    }
    ClearInput();
    StartHarness();
    if (!Settings::values.tas_enable) {
        needs_reset = true;
        return;
    }
    LoadTasFiles();
}

Tas::~Tas() {
    if (harness_record || harness_play) {
        Common::GuestPresentHook::Set(nullptr, nullptr);
    }
    if (harness_record_file != nullptr) {
        std::fclose(harness_record_file);
        LOG_INFO(Input, "TAS HARNESS record closed: {} frames", harness_recorded);
    }
    Stop();
}

// EDEN_NX2_TAS_RECORD=<file>: player 1's controller state is written to <file> at every guest
// present, from the first one (line N = the state at present N+1, which the guest reads in its
// next frame). EDEN_NX2_TAS_PLAY=<file>: line N is applied to player 1 (and handheld) at guest
// present N+1. Both step on guest presents (Common::GuestPresentHook), not on presented host
// frames, so a frame held by a pipeline build delays the script with the game instead of letting
// it run ahead. Both force tas_enable and disable the hotkeys; the script format is the TAS one.
void Tas::StartHarness() {
    const char* const record = std::getenv("EDEN_NX2_TAS_RECORD");
    const char* const play = std::getenv("EDEN_NX2_TAS_PLAY");
    if (play != nullptr && play[0] != '\0') {
        const std::string text =
            Common::FS::ReadStringFromFile(std::string{play}, Common::FS::FileType::BinaryFile);
        harness_script = ParseTasText(text);
        harness_play = true;
        // Scripts were recorded at nx2_frame_rate_limit=60, a line per present of at least 1/60 s
        // of guest time. EDEN_NX2_TAS_PACE=guest (default): the next line at the first present
        // 1/EDEN_NX2_TAS_PACE_HZ (60) s of guest time after the line before was due, one line
        // per present at most; =present: one line per guest present.
        const char* const pace = std::getenv("EDEN_NX2_TAS_PACE");
        harness_pace_guest = pace == nullptr || std::string_view{pace} != "present";
        const char* const hz_text = std::getenv("EDEN_NX2_TAS_PACE_HZ");
        const long long hz = hz_text != nullptr ? std::strtoll(hz_text, nullptr, 10) : 60;
        harness_period_ns = 1'000'000'000LL / (hz > 0 ? hz : 60);
        if (harness_pace_guest) {
            LOG_INFO(Input,
                     "TAS HARNESS pacing: one line per {:.3f} ms of guest time, at most one per "
                     "present",
                     static_cast<double>(harness_period_ns) / 1e6);
        } else {
            LOG_INFO(Input, "TAS HARNESS pacing: one line per guest present");
        }
        LOG_INFO(Input, "TAS HARNESS play: {} frames from {}", harness_script.size(), play);
        if (harness_script.empty()) {
            LOG_ERROR(Input, "TAS HARNESS play: script {} is empty or missing", play);
        }
    } else if (record != nullptr && record[0] != '\0') {
        harness_record_file = std::fopen(record, "wb");
        if (harness_record_file == nullptr) {
            LOG_ERROR(Input, "TAS HARNESS record: cannot open {}", record);
            return;
        }
        harness_record = true;
        LOG_INFO(Input, "TAS HARNESS record to {}", record);
    } else {
        return;
    }
    Settings::values.tas_enable = true;
    Common::GuestPresentHook::Set(&Tas::OnGuestPresentThunk, this);
}

void Tas::OnGuestPresentThunk(void* context, u64 present) {
    static_cast<Tas*>(context)->OnGuestPresent(present);
}

void Tas::OnGuestPresent(u64 present) {
    if (harness_base == ~0ULL) {
        harness_base = present - 1; // The first present seen is frame 0
    }
    const u64 frame = present - 1 - harness_base;
    if (harness_record) {
        TASCommand input;
        {
            std::scoped_lock lock{last_input_mutex};
            input = last_input;
        }
        const std::string line =
            fmt::format("{} {} {} {}\n", frame, WriteCommandButtons(input.buttons),
                        WriteCommandAxis(input.l_axis), WriteCommandAxis(input.r_axis));
        std::fwrite(line.data(), 1, line.size(), harness_record_file);
        ++harness_recorded;
        current_command = static_cast<size_t>(harness_recorded);
        if (harness_recorded % 60 == 0) {
            std::fflush(harness_record_file);
        }
        if (harness_recorded == 1 || harness_recorded % 3600 == 0) {
            LOG_INFO(Input, "TAS HARNESS recorded {} frames (guest present {})",
                     harness_recorded, present);
        }
        return;
    }
    if (!harness_play || harness_play_done) {
        return;
    }
    // The guest's clock (CoreTiming::GetGlobalTimeNs, multicore)
    const s64 guest_ns = Common::g_wall_clock.GetTimeNS().count();
    ++harness_presents;
    bool advanced = harness_presents == 1;
    if (harness_presents == 1) {
        harness_line = 0;
        harness_next_due_ns = guest_ns + harness_period_ns;
    } else if (!harness_pace_guest) {
        harness_line = frame;
        advanced = true;
    } else if (guest_ns >= harness_next_due_ns) {
        // One line per present at most: a line held for a short tap is never skipped
        ++harness_line;
        advanced = true;
        harness_next_due_ns += harness_period_ns;
        // Presents slower than the line rate: a line each, with no burst of lines afterwards
        if (guest_ns - harness_next_due_ns > harness_period_ns) {
            harness_next_due_ns = guest_ns;
        }
    }
    const double guest_ms = static_cast<double>(guest_ns) / 1e6;
    if (harness_line < harness_script.size()) {
        const TASCommand& command = harness_script[harness_line];
        ApplyCommand(0, command); // Player 1
        ApplyCommand(8, command); // Handheld
        current_command = static_cast<size_t>(harness_line + 1);
        if (advanced && (harness_line == 0 || (harness_line + 1) % 3600 == 0)) {
            LOG_INFO(Input,
                     "TAS HARNESS pacing: line {}/{} at guest_ms {:.3f} presents {} (guest "
                     "present {})",
                     harness_line + 1, harness_script.size(), guest_ms, harness_presents,
                     present);
        }
        return;
    }
    harness_play_done = true;
    ClearInput();
    LOG_INFO(Input,
             "TAS HARNESS play finished: {} frames (guest present {}) at guest_ms {:.3f} presents "
             "{}",
             harness_script.size(), present, guest_ms, harness_presents);
}

void Tas::ApplyCommand(size_t port, const TASCommand& command) {
    const PadIdentifier identifier{
        .guid = Common::UUID{},
        .port = port,
        .pad = 0,
    };
    for (std::size_t i = 0; i < sizeof(command.buttons) * 8; ++i) {
        SetButton(identifier, static_cast<int>(i), (command.buttons & (1LLU << i)) != 0);
    }
    SetTasAxis(identifier, TasAxis::StickX, command.l_axis.x);
    SetTasAxis(identifier, TasAxis::StickY, command.l_axis.y);
    SetTasAxis(identifier, TasAxis::SubstickX, command.r_axis.x);
    SetTasAxis(identifier, TasAxis::SubstickY, command.r_axis.y);
}

void Tas::LoadTasFiles() {
    script_length = 0;
    for (size_t i = 0; i < commands.size(); i++) {
        LoadTasFile(i, 0);
        if (commands[i].size() > script_length) {
            script_length = commands[i].size();
        }
    }
}

void Tas::LoadTasFile(size_t player_index, size_t file_index) {
    const std::string file = Common::FS::ReadStringFromFile(
        Common::FS::GetEdenPath(Common::FS::EdenPath::TASDir) /
            fmt::format("script{}-{}.txt", file_index, player_index + 1),
        Common::FS::FileType::BinaryFile);
    commands[player_index] = ParseTasText(file);
    LOG_INFO(Input, "TAS file loaded! {} frames", commands[player_index].size());
}

std::vector<Tas::TASCommand> Tas::ParseTasText(const std::string& file) const {
    std::vector<TASCommand> parsed;
    std::istringstream command_line(file);
    std::string line;
    int frame_no = 0;
    while (std::getline(command_line, line, '\n')) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }

        std::vector<std::string> seg_list;
        {
            std::istringstream line_stream(line);
            std::string segment;
            while (std::getline(line_stream, segment, ' ')) {
                seg_list.push_back(std::move(segment));
            }
        }

        if (seg_list.size() < 4) {
            continue;
        }

        try {
            const auto num_frames = std::stoi(seg_list[0]);
            while (frame_no < num_frames) {
                parsed.emplace_back();
                frame_no++;
            }
        } catch (const std::invalid_argument&) {
            LOG_ERROR(Input, "Invalid argument: '{}' at command {}", seg_list[0], frame_no);
        } catch (const std::out_of_range&) {
            LOG_ERROR(Input, "Out of range: '{}' at command {}", seg_list[0], frame_no);
        }

        TASCommand command = {
            .buttons = ReadCommandButtons(seg_list[1]),
            .l_axis = ReadCommandAxis(seg_list[2]),
            .r_axis = ReadCommandAxis(seg_list[3]),
        };
        parsed.push_back(command);
        frame_no++;
    }
    return parsed;
}

void Tas::WriteTasFile(std::u8string_view file_name) {
    std::string output_text;
    for (size_t frame = 0; frame < record_commands.size(); frame++) {
        const TASCommand& line = record_commands[frame];
        output_text += fmt::format("{} {} {} {}\n", frame, WriteCommandButtons(line.buttons),
                                   WriteCommandAxis(line.l_axis), WriteCommandAxis(line.r_axis));
    }

    const auto tas_file_name = Common::FS::GetEdenPath(Common::FS::EdenPath::TASDir) / file_name;
    const auto bytes_written =
        Common::FS::WriteStringToFile(tas_file_name, Common::FS::FileType::TextFile, output_text);
    if (bytes_written == output_text.size()) {
        LOG_INFO(Input, "TAS file written to file!");
    } else {
        LOG_ERROR(Input, "Writing the TAS-file has failed! {} / {} bytes written", bytes_written,
                  output_text.size());
    }
}

void Tas::RecordInput(u64 buttons, TasAnalog left_axis, TasAnalog right_axis) {
    std::scoped_lock lock{last_input_mutex};
    last_input = {
        .buttons = buttons,
        .l_axis = left_axis,
        .r_axis = right_axis,
    };
}

std::tuple<TasState, size_t, std::array<size_t, PLAYER_NUMBER>> Tas::GetStatus() const {
    TasState state;
    std::array<size_t, PLAYER_NUMBER> lengths{0};
    if (harness_record) {
        lengths[0] = current_command;
        return {TasState::Recording, current_command, lengths};
    }
    if (harness_play) {
        lengths[0] = harness_script.size();
        return {harness_play_done ? TasState::Stopped : TasState::Running, current_command,
                lengths};
    }
    if (is_recording) {
        lengths[0] = record_commands.size();
        return {TasState::Recording, record_commands.size(), lengths};
    }

    if (is_running) {
        state = TasState::Running;
    } else {
        state = TasState::Stopped;
    }

    for (size_t i = 0; i < PLAYER_NUMBER; i++) {
        lengths[i] = commands[i].size();
    }

    return {state, current_command, lengths};
}

void Tas::UpdateThread() {
    if (harness_record || harness_play) {
        return; // Stepped by OnGuestPresent
    }
    if (!Settings::values.tas_enable) {
        if (is_running) {
            Stop();
        }
        return;
    }

    if (is_recording) {
        record_commands.push_back(last_input);
    }
    if (needs_reset) {
        current_command = 0;
        needs_reset = false;
        LoadTasFiles();
        LOG_DEBUG(Input, "tas_reset done");
    }

    if (!is_running) {
        ClearInput();
        return;
    }
    if (current_command < script_length) {
        LOG_DEBUG(Input, "Playing TAS {}/{}", current_command, script_length);
        const size_t frame = current_command++;
        for (size_t player_index = 0; player_index < commands.size(); player_index++) {
            TASCommand command{};
            if (frame < commands[player_index].size()) {
                command = commands[player_index][frame];
            }

            PadIdentifier identifier{
                .guid = Common::UUID{},
                .port = player_index,
                .pad = 0,
            };
            for (std::size_t i = 0; i < sizeof(command.buttons) * 8; ++i) {
                const bool button_status = (command.buttons & (1LLU << i)) != 0;
                const int button = static_cast<int>(i);
                SetButton(identifier, button, button_status);
            }
            SetTasAxis(identifier, TasAxis::StickX, command.l_axis.x);
            SetTasAxis(identifier, TasAxis::StickY, command.l_axis.y);
            SetTasAxis(identifier, TasAxis::SubstickX, command.r_axis.x);
            SetTasAxis(identifier, TasAxis::SubstickY, command.r_axis.y);
        }
    } else {
        is_running = Settings::values.tas_loop.GetValue();
        LoadTasFiles();
        current_command = 0;
        ClearInput();
    }
}

void Tas::ClearInput() {
    ResetButtonState();
    ResetAnalogState();
}

TasAnalog Tas::ReadCommandAxis(const std::string& line) const {
    std::vector<std::string> seg_list;
    {
        std::istringstream line_stream(line);
        std::string segment;
        while (std::getline(line_stream, segment, ';')) {
            seg_list.push_back(std::move(segment));
        }
    }

    if (seg_list.size() < 2) {
        LOG_ERROR(Input, "Invalid axis data: '{}'", line);
        return {};
    }

    try {
        const float x = std::stof(seg_list.at(0)) / 32767.0f;
        const float y = std::stof(seg_list.at(1)) / 32767.0f;
        return {x, y};
    } catch (const std::invalid_argument&) {
        LOG_ERROR(Input, "Invalid argument: '{}'", line);
    } catch (const std::out_of_range&) {
        LOG_ERROR(Input, "Out of range: '{}'", line);
    }
    return {};
}

u64 Tas::ReadCommandButtons(const std::string& line) const {
    std::istringstream button_text(line);
    std::string button_line;
    u64 buttons = 0;
    while (std::getline(button_text, button_line, ';')) {
        for (const auto& [text, tas_button] : text_to_tas_button) {
            if (text == button_line) {
                buttons |= static_cast<u64>(tas_button);
                break;
            }
        }
    }
    return buttons;
}

std::string Tas::WriteCommandButtons(u64 buttons) const {
    std::string returns;
    for (const auto& [text_button, tas_button] : text_to_tas_button) {
        if ((buttons & static_cast<u64>(tas_button)) != 0) {
            returns += fmt::format("{};", text_button);
        }
    }
    return returns.empty() ? "NONE" : returns;
}

std::string Tas::WriteCommandAxis(TasAnalog analog) const {
    return fmt::format("{};{}", analog.x * 32767, analog.y * 32767);
}

void Tas::SetTasAxis(const PadIdentifier& identifier, TasAxis axis, f32 value) {
    SetAxis(identifier, static_cast<int>(axis), value);
}

void Tas::StartStop() {
    if (!Settings::values.tas_enable || harness_record || harness_play) {
        return;
    }
    if (is_running) {
        Stop();
    } else {
        is_running = true;
    }
}

void Tas::Stop() {
    is_running = false;
}

void Tas::Reset() {
    if (!Settings::values.tas_enable || harness_record || harness_play) {
        return;
    }
    needs_reset = true;
}

bool Tas::Record() {
    if (!Settings::values.tas_enable) {
        return true;
    }
    if (harness_record || harness_play) {
        return harness_record;
    }
    is_recording = !is_recording;
    return is_recording;
}

void Tas::SaveRecording(bool overwrite_file) {
    if (is_recording) {
        return;
    }
    if (record_commands.empty()) {
        return;
    }
    WriteTasFile(u8"record.txt");
    if (overwrite_file) {
        WriteTasFile(u8"script0-1.txt");
    }
    needs_reset = true;
    record_commands.clear();
}

} // namespace InputCommon::TasInput
