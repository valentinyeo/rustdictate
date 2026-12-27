#![cfg_attr(windows, windows_subsystem = "windows")]

use std::env;
use std::fs;
use std::process::ExitCode;

use rustdictate::core::aec::{synthesize_speech_like_signal, EchoCanceller, AEC_FRAME_SAMPLES};
use rustdictate::core::audio::{chunk_rms, encode_wav_16khz_mono, HighPassFilter};
use rustdictate::core::config::{AppConfig, NoiseMode, SttProvider, VadConfig};
use rustdictate::core::stt::{
    build_cohere_multipart, extract_cohere_text, extract_deepgram_text, transcribe_wav,
};
use rustdictate::core::vad::{UtteranceAccumulator, VadEvent, VoiceActivityDetector};

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn run_self_test() -> Result<String, String> {
    let samples = vec![5000i16; 1600];
    let wav = encode_wav_16khz_mono(&samples);
    if &wav[0..4] != b"RIFF" || wav.len() != 44 + 3200 {
        return Err("wav encoding check failed".to_string());
    }
    let mut hpf = HighPassFilter::new(16_000, 120.0);
    let mut dc = vec![8000i16; 1600];
    hpf.process_in_place(&mut dc);
    if dc.last().copied().unwrap_or(8000).abs() > 100 {
        return Err("high-pass DC attenuation failed".to_string());
    }

    let mut vad = VoiceActivityDetector::new(VadConfig::default(), 300);
    let mut acc = UtteranceAccumulator::new(2, 16_000 * 30);
    let quiet = vec![10i16; 1600];
    let loud = vec![7000i16; 1600];
    let _ = acc.push_event(vad.process_chunk(&quiet, 100), &quiet);
    let _ = acc.push_event(vad.process_chunk(&loud, 100), &loud);
    let ev = vad.process_chunk(&loud, 100);
    if ev != VadEvent::SpeechStarted {
        return Err("VAD speech start failed".to_string());
    }
    let _ = acc.push_event(ev, &loud);
    let mut got = None;
    for _ in 0..4 {
        let e = vad.process_chunk(&quiet, 100);
        if let Some(u) = acc.push_event(e, &quiet) {
            got = Some(u);
        }
    }
    if got.map(|v| v.len()).unwrap_or(0) < 3200 {
        return Err("utterance accumulation failed".to_string());
    }

    let mp = build_cohere_multipart("TESTB", "cohere-transcribe-2.0", "en", &wav);
    if !mp.ends_with(b"--TESTB--\r\n") {
        return Err("cohere multipart framing failed".to_string());
    }
    if extract_cohere_text(r#"{"text":"ok"}"#)? != "ok" {
        return Err("cohere JSON parse failed".to_string());
    }
    if extract_deepgram_text(
        r#"{"results":{"channels":[{"alternatives":[{"transcript":"ok"}]}]}}"#,
    )? != "ok"
    {
        return Err("deepgram JSON parse failed".to_string());
    }
    let mut cfg = AppConfig::default();
    cfg.vad.noise_mode = NoiseMode::Train;
    if cfg.vad.effective().speech_start_chunks < 4 {
        return Err("train noise mode tightening failed".to_string());
    }

    // Verify real WebRTC AEC3 cancels simulated delayed speaker bleed
    let mut aec = EchoCanceller::new(30)?;
    let render_all = synthesize_speech_like_signal(220 * AEC_FRAME_SAMPLES);
    let delay = 480usize;
    let mut raw_tail = Vec::new();
    let mut clean_tail = Vec::new();
    for f in 0..220usize {
        let s = f * AEC_FRAME_SAMPLES;
        let mut r = [0i16; AEC_FRAME_SAMPLES];
        let mut c = [0i16; AEC_FRAME_SAMPLES];
        r.copy_from_slice(&render_all[s..s + AEC_FRAME_SAMPLES]);
        for (i, slot) in c.iter_mut().enumerate() {
            let idx = s + i;
            if idx >= delay {
                *slot = (f64::from(render_all[idx - delay]) * 0.65) as i16;
            }
        }
        let mut out = [0i16; AEC_FRAME_SAMPLES];
        let _ = aec.process_10ms_i16(&r, &c, &mut out);
        if f >= 140 {
            raw_tail.extend_from_slice(&c);
            clean_tail.extend_from_slice(&out);
        }
    }
    let sup_db = 20.0 * (chunk_rms(&raw_tail) / chunk_rms(&clean_tail).max(1e-7)).log10();
    if sup_db <= 12.0 {
        return Err(format!("AEC3 echo suppression too low: {sup_db:.1} dB"));
    }

    Ok(format!(
        "self-test ok version={VERSION} provider={} model={} aec3_db={sup_db:.1}",
        cfg.stt.provider.as_str(),
        cfg.cohere.model
    ))
}

fn run_cli_transcribe(args: &[String]) -> Result<(), String> {
    let wav_path = args
        .get(1)
        .ok_or("Usage: rustdictate --transcribe <wav_file> [--provider cohere|deepgram] [--model <id>] [--lang <code|auto>]")?;
    let wav_bytes = fs::read(wav_path).map_err(|e| format!("read wav failed: {e}"))?;
    let mut cfg = AppConfig::load();
    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "--provider" if i + 1 < args.len() => {
                cfg.stt.provider = SttProvider::parse_loose(&args[i + 1]);
                i += 2;
            }
            "--model" if i + 1 < args.len() => {
                match cfg.stt.provider {
                    SttProvider::Cohere => cfg.cohere.model = args[i + 1].clone(),
                    SttProvider::Deepgram => cfg.deepgram.model = args[i + 1].clone(),
                }
                i += 2;
            }
            "--lang" if i + 1 < args.len() => {
                cfg.set_language_both(&args[i + 1]);
                i += 2;
            }
            _ => i += 1,
        }
    }
    let text = transcribe_wav(&cfg, &wav_bytes)?;
    println!("{text}");
    Ok(())
}

fn handle_cli_flags(args: &[String]) -> Option<ExitCode> {
    let first = args.first().map(String::as_str)?;
    match first {
        "--version" | "-V" => {
            println!("rustdictate {VERSION}");
            Some(ExitCode::SUCCESS)
        }
        "--help" | "-h" => {
            println!(
                "rustdictate {VERSION}\n\n\
                 Lightweight Windows dictation tray app and CLI (Cohere Transcribe 2 + Deepgram Nova-3).\n\n\
                 Hotkeys: Ctrl+Alt+X (Pause/Resume), Ctrl+Alt+L (EN/DE), Ctrl+Alt+M (Cycle Mic), Ctrl+Alt+P (Switch Engine).\n\
                 Flags:\n  --version\n  --help\n  --doctor\n  --self-test\n  \
                 --probe-aec [secs]\n  \
                 --transcribe <wav> [--provider cohere|deepgram] [--model <id>] [--lang <code|auto>]"
            );
            Some(ExitCode::SUCCESS)
        }
        "--doctor" => {
            let cfg = AppConfig::load();
            let platform = if cfg!(windows) {
                "windows"
            } else {
                "non-windows"
            };
            println!(
                "ok version={VERSION} platform={platform} provider={} cohere_key={} deepgram_key={} aec3_echo_cancel=true ignore_system_audio={} hook_free=true",
                cfg.stt.provider.as_str(),
                !cfg.cohere.api_key.is_empty(),
                !cfg.deepgram.api_key.is_empty(),
                cfg.audio.ignore_system_audio
            );
            Some(ExitCode::SUCCESS)
        }
        "--self-test" => match run_self_test() {
            Ok(msg) => {
                println!("{msg}");
                Some(ExitCode::SUCCESS)
            }
            Err(err) => {
                eprintln!("rustdictate self-test failed: {err}");
                Some(ExitCode::from(1))
            }
        },
        "--transcribe" => match run_cli_transcribe(args) {
            Ok(()) => Some(ExitCode::SUCCESS),
            Err(err) => {
                eprintln!("rustdictate transcribe error: {err}");
                Some(ExitCode::from(1))
            }
        },
        #[cfg(windows)]
        "--probe-aec" => {
            let secs = args
                .get(1)
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(2)
                .clamp(1, 10);
            match win_app::probe_loopback(secs) {
                Ok(report) => {
                    println!("{report}");
                    Some(ExitCode::SUCCESS)
                }
                Err(err) => {
                    eprintln!("probe-aec failed: {err}");
                    Some(ExitCode::from(1))
                }
            }
        }
        _ => None,
    }
}

#[cfg(not(windows))]
fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if let Some(code) = handle_cli_flags(&args) {
        return code;
    }
    eprintln!(
        "rustdictate tray GUI runs on Windows. Use --transcribe, --self-test, or --doctor on Linux."
    );
    ExitCode::from(1)
}

#[cfg(windows)]
fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if let Some(code) = handle_cli_flags(&args) {
        return code;
    }
    win_app::run();
    ExitCode::SUCCESS
}

#[cfg(windows)]
mod win_app {
    use std::cell::RefCell;
    use std::collections::VecDeque;
    use std::ffi::c_void;
    use std::mem::size_of;
    use std::path::PathBuf;
    use std::ptr::{null, null_mut};
    use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
    use std::sync::{mpsc, Arc, Condvar, Mutex};
    use std::thread;
    use std::time::Duration;

    use rustdictate::core::aec::{EchoCanceller, AEC_FRAME_SAMPLES};
    use rustdictate::core::audio::{
        chunk_rms, encode_wav_16khz_mono, HighPassFilter, LoopbackResampler, BITS_PER_SAMPLE,
        CHANNELS, SAMPLE_RATE,
    };
    use rustdictate::core::config::{
        AppConfig, NoiseMode, SttProvider, COHERE_MODEL_NANO, COHERE_MODEL_STANDARD,
    };
    use rustdictate::core::stt::transcribe_wav;
    use rustdictate::core::vad::{UtteranceAccumulator, VadEvent, VoiceActivityDetector};

    use windows_sys::core::GUID;
    use windows_sys::Win32::Foundation::{
        CloseHandle, GetLastError, ERROR_ALREADY_EXISTS, HANDLE, HINSTANCE, HWND, LPARAM, LRESULT,
        MAX_PATH, POINT, WPARAM,
    };
    use windows_sys::Win32::Graphics::Gdi::{
        CreateBitmap, CreateCompatibleDC, CreateDIBSection, DeleteDC, DeleteObject, GetDC,
        ReleaseDC, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, DIB_RGB_COLORS,
    };
    use windows_sys::Win32::Media::Audio::{
        waveInAddBuffer, waveInClose, waveInGetDevCapsW, waveInGetNumDevs, waveInOpen,
        waveInPrepareHeader, waveInReset, waveInStart, waveInUnprepareHeader, CALLBACK_EVENT,
        HWAVEIN, WAVEFORMATEX, WAVEHDR, WAVEINCAPSW, WAVE_FORMAT_PCM, WAVE_MAPPER, WHDR_DONE,
    };
    use windows_sys::Win32::System::DataExchange::{
        CloseClipboard, EmptyClipboard, GetClipboardData, OpenClipboard, SetClipboardData,
    };
    use windows_sys::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW};
    use windows_sys::Win32::System::Memory::{
        GlobalAlloc, GlobalLock, GlobalUnlock, GMEM_MOVEABLE,
    };
    use windows_sys::Win32::System::Power::{
        RegisterPowerSettingNotification, UnregisterPowerSettingNotification, HPOWERNOTIFY,
        POWERBROADCAST_SETTING,
    };
    use windows_sys::Win32::System::Registry::{
        RegCloseKey, RegDeleteValueW, RegOpenKeyExW, RegQueryValueExW, RegSetValueExW, HKEY,
        HKEY_CURRENT_USER, KEY_READ, KEY_SET_VALUE, REG_SZ,
    };
    use windows_sys::Win32::System::Threading::{
        CreateEventW, CreateMutexW, Sleep, WaitForSingleObject,
    };
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        GetAsyncKeyState, RegisterHotKey, SendInput, UnregisterHotKey, INPUT, INPUT_0,
        INPUT_KEYBOARD, KEYBDINPUT, KEYEVENTF_KEYUP, KEYEVENTF_UNICODE, MOD_ALT, MOD_CONTROL,
        MOD_NOREPEAT, VK_CONTROL, VK_L, VK_LWIN, VK_M, VK_MENU, VK_P, VK_RWIN, VK_SHIFT, VK_SPACE,
        VK_V, VK_X,
    };
    use windows_sys::Win32::UI::Shell::{
        ShellExecuteW, Shell_NotifyIconW, NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE,
        NIM_MODIFY, NOTIFYICONDATAW,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        AppendMenuW, CreateIconIndirect, CreatePopupMenu, CreateWindowExW, DefWindowProcW,
        DestroyIcon, DestroyMenu, DispatchMessageW, FindWindowW, GetClassNameW, GetCursorPos,
        GetForegroundWindow, GetMessageW, LoadIconW, PostMessageW, PostQuitMessage,
        RegisterClassExW, SetForegroundWindow, TrackPopupMenu, TranslateMessage, HICON, ICONINFO,
        MF_CHECKED, MF_GRAYED, MF_POPUP, MF_SEPARATOR, MF_STRING, MSG, PBT_APMRESUMEAUTOMATIC,
        PBT_APMSUSPEND, PBT_POWERSETTINGCHANGE, SW_SHOWNORMAL, TPM_BOTTOMALIGN, TPM_RIGHTBUTTON,
        WM_APP, WM_COMMAND, WM_DESTROY, WM_HOTKEY, WM_LBUTTONUP, WM_POWERBROADCAST, WM_RBUTTONUP,
        WNDCLASSEXW,
    };

    const GUID_CONSOLE_DISPLAY_STATE: GUID = GUID {
        data1: 0x6FE6_9556,
        data2: 0x704A,
        data3: 0x47A0,
        data4: [0x8F, 0x24, 0xC2, 0x8D, 0x93, 0x6F, 0xDA, 0x47],
    };

    const CF_UNICODETEXT: u32 = 13;
    const TRAY_ID: u32 = 1;
    const WM_TRAYICON: u32 = WM_APP + 1;
    const WM_STATE_REFRESH: u32 = WM_APP + 2;
    const WM_TOGGLE_PAUSE: u32 = WM_APP + 3;

    const HK_PAUSE: i32 = 1;
    const HK_LANG: i32 = 2;
    const HK_MIC: i32 = 3;
    const HK_ENGINE: i32 = 4;
    const HK_PTT: i32 = 5;

    const IDM_ENGINE_COHERE: usize = 1001;
    const IDM_ENGINE_COHERE_NANO: usize = 1002;
    const IDM_ENGINE_DEEPGRAM: usize = 1003;
    const IDM_MODE_VAD: usize = 1010;
    const IDM_MODE_PTT: usize = 1011;
    const IDM_LANG_EN: usize = 1020;
    const IDM_LANG_DE: usize = 1021;
    const IDM_LANG_AUTO: usize = 1022;
    const IDM_NOISE_NORMAL: usize = 1030;
    const IDM_NOISE_TRAIN: usize = 1031;
    const IDM_IGNORE_SYSTEM_AUDIO: usize = 1035;
    const IDM_AUTOSTART: usize = 1040;
    const IDM_OPEN_CONFIG: usize = 1041;
    const IDM_PAUSE: usize = 1042;
    const IDM_RESTART: usize = 1043;
    const IDM_QUIT: usize = 1044;
    const IDM_MIC_BASE: usize = 2000;

    const STATUS_LISTENING: u8 = 0;
    const STATUS_SPEAKING: u8 = 1;
    const STATUS_PAUSED: u8 = 2;

    const RUN_KEY: &str = "Software\\Microsoft\\Windows\\CurrentVersion\\Run";
    const RUN_VALUE: &str = "RustDictate";

    fn to_wide(s: &str) -> Vec<u16> {
        let mut out: Vec<u16> = s.encode_utf16().collect();
        out.push(0);
        out
    }

    fn from_wide_nul(buf: &[u16]) -> String {
        let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        String::from_utf16_lossy(&buf[..len])
    }

    fn list_microphones() -> Vec<String> {
        let mut out = Vec::new();
        unsafe {
            let count = waveInGetNumDevs();
            for idx in 0..count {
                let mut caps: WAVEINCAPSW = std::mem::zeroed();
                if waveInGetDevCapsW(idx as usize, &mut caps, size_of::<WAVEINCAPSW>() as u32) == 0
                {
                    let pname = caps.szPname;
                    let name = from_wide_nul(&pname).trim().to_string();
                    if !name.is_empty() {
                        out.push(name);
                    }
                }
            }
        }
        out
    }

    fn resolve_device_id(wanted: &str) -> u32 {
        let trimmed = wanted.trim();
        if trimmed.is_empty() {
            return WAVE_MAPPER;
        }
        let lower = trimmed.to_ascii_lowercase();
        let mics = list_microphones();
        for (i, name) in mics.iter().enumerate() {
            let nl = name.to_ascii_lowercase();
            if nl == lower || nl.contains(&lower) || lower.contains(&nl) {
                return i as u32;
            }
        }
        WAVE_MAPPER
    }

    unsafe fn make_status_icon(r: u8, g: u8, b: u8) -> HICON {
        let size = 32i32;
        let hdc = GetDC(null_mut());
        let mem_dc = CreateCompatibleDC(hdc);
        let bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: size,
                biHeight: -size,
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB,
                biSizeImage: 0,
                biXPelsPerMeter: 0,
                biYPelsPerMeter: 0,
                biClrUsed: 0,
                biClrImportant: 0,
            },
            bmiColors: [std::mem::zeroed()],
        };
        let mut bits: *mut c_void = null_mut();
        let hbm_color = CreateDIBSection(mem_dc, &bmi, DIB_RGB_COLORS, &mut bits, null_mut(), 0);
        if !bits.is_null() {
            let pixels = std::slice::from_raw_parts_mut(bits.cast::<u32>(), (size * size) as usize);
            let cx = 15.5f32;
            let cy = 15.5f32;
            for y in 0..size {
                for x in 0..size {
                    let dx = x as f32 - cx;
                    let dy = y as f32 - cy;
                    let dist = (dx * dx + dy * dy).sqrt();
                    let px = if dist <= 13.0 {
                        // Draw crisp dark mic silhouette inside colored disc
                        let in_cap = (13..=18).contains(&x) && (7..=17).contains(&y);
                        let in_stem = (15..=16).contains(&x) && (19..=23).contains(&y);
                        let in_base = (11..=20).contains(&x) && (23..=24).contains(&y);
                        let in_arc = (dist_arc(x, y, 15.5, 15.0) - 5.2).abs() <= 1.1 && y >= 14;
                        if in_cap || in_stem || in_base || in_arc {
                            0xFF18_181B
                        } else {
                            (0xFFu32 << 24)
                                | (u32::from(r) << 16)
                                | (u32::from(g) << 8)
                                | u32::from(b)
                        }
                    } else {
                        0x0000_0000
                    };
                    pixels[(y * size + x) as usize] = px;
                }
            }
        }
        let hbm_mask = CreateBitmap(size, size, 1, 1, null());
        let ii = ICONINFO {
            fIcon: 1,
            xHotspot: 0,
            yHotspot: 0,
            hbmMask: hbm_mask,
            hbmColor: hbm_color,
        };
        let icon = CreateIconIndirect(&ii);
        DeleteObject(hbm_color as _);
        DeleteObject(hbm_mask as _);
        DeleteDC(mem_dc);
        ReleaseDC(null_mut(), hdc);
        icon
    }

    fn dist_arc(x: i32, y: i32, cx: f32, cy: f32) -> f32 {
        let dx = x as f32 - cx;
        let dy = y as f32 - cy;
        (dx * dx + dy * dy).sqrt()
    }

    unsafe fn clipboard_get_text() -> Option<String> {
        if OpenClipboard(null_mut()) == 0 {
            return None;
        }
        let mut result = None;
        let h = GetClipboardData(CF_UNICODETEXT);
        if !h.is_null() {
            let ptr = GlobalLock(h) as *const u16;
            if !ptr.is_null() {
                let mut len = 0usize;
                while *ptr.add(len) != 0 {
                    len += 1;
                }
                result = Some(String::from_utf16_lossy(std::slice::from_raw_parts(
                    ptr, len,
                )));
                GlobalUnlock(h);
            }
        }
        CloseClipboard();
        result
    }

    unsafe fn clipboard_set_text(text: &str) -> bool {
        let wide = to_wide(text);
        let bytes = wide.len() * 2;
        if OpenClipboard(null_mut()) == 0 {
            return false;
        }
        EmptyClipboard();
        let h = GlobalAlloc(GMEM_MOVEABLE, bytes);
        if h.is_null() {
            CloseClipboard();
            return false;
        }
        let ptr = GlobalLock(h) as *mut u16;
        if ptr.is_null() {
            CloseClipboard();
            return false;
        }
        std::ptr::copy_nonoverlapping(wide.as_ptr(), ptr, wide.len());
        GlobalUnlock(h);
        let ok = !SetClipboardData(CF_UNICODETEXT, h).is_null();
        CloseClipboard();
        ok
    }

    fn key_down(vk: u16) -> bool {
        (unsafe { GetAsyncKeyState(i32::from(vk)) } as u16 & 0x8000) != 0
    }

    fn wait_modifiers_released() {
        for _ in 0..100 {
            if !key_down(VK_CONTROL)
                && !key_down(VK_MENU)
                && !key_down(VK_SHIFT)
                && !key_down(VK_LWIN)
                && !key_down(VK_RWIN)
            {
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
    }

    unsafe fn send_paste_shortcut() {
        let make = |vk: u16, flags: u32| INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: vk,
                    wScan: 0,
                    dwFlags: flags,
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        };
        let inputs = [
            make(VK_CONTROL, 0),
            make(VK_V, 0),
            make(VK_V, KEYEVENTF_KEYUP),
            make(VK_CONTROL, KEYEVENTF_KEYUP),
        ];
        SendInput(
            inputs.len() as u32,
            inputs.as_ptr(),
            size_of::<INPUT>() as i32,
        );
    }

    unsafe fn is_legacy_console_foreground() -> bool {
        let fg = GetForegroundWindow();
        if fg.is_null() {
            return false;
        }
        let mut buf = [0u16; 64];
        let len = GetClassNameW(fg, buf.as_mut_ptr(), buf.len() as i32) as usize;
        if len == 0 {
            return false;
        }
        let cls = String::from_utf16_lossy(&buf[..len]);
        cls.eq_ignore_ascii_case("ConsoleWindowClass")
    }

    unsafe fn send_unicode_text(text: &str) {
        let units: Vec<u16> = text.encode_utf16().filter(|&u| u != 0x000D).collect();
        for chunk in units.chunks(32) {
            let mut inputs = Vec::with_capacity(chunk.len() * 2);
            for &unit in chunk {
                inputs.push(INPUT {
                    r#type: INPUT_KEYBOARD,
                    Anonymous: INPUT_0 {
                        ki: KEYBDINPUT {
                            wVk: 0,
                            wScan: unit,
                            dwFlags: KEYEVENTF_UNICODE,
                            time: 0,
                            dwExtraInfo: 0,
                        },
                    },
                });
                inputs.push(INPUT {
                    r#type: INPUT_KEYBOARD,
                    Anonymous: INPUT_0 {
                        ki: KEYBDINPUT {
                            wVk: 0,
                            wScan: unit,
                            dwFlags: KEYEVENTF_UNICODE | KEYEVENTF_KEYUP,
                            time: 0,
                            dwExtraInfo: 0,
                        },
                    },
                });
            }
            if !inputs.is_empty() {
                SendInput(
                    inputs.len() as u32,
                    inputs.as_ptr(),
                    size_of::<INPUT>() as i32,
                );
            }
            if units.len() > 32 {
                Sleep(2);
            }
        }
    }

    fn inject_transcript(text: &str, injection_mode: &str) {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        let payload = format!("{trimmed} ");
        wait_modifiers_released();
        unsafe {
            if injection_mode != "paste" || is_legacy_console_foreground() {
                send_unicode_text(&payload);
                return;
            }
            let backup = clipboard_get_text();
            if clipboard_set_text(&payload) {
                Sleep(25);
                send_paste_shortcut();
                if let Some(prev) = backup {
                    Sleep(150);
                    let _ = clipboard_set_text(&prev);
                }
            }
        }
    }

    unsafe fn is_autostart_enabled() -> bool {
        let sub = to_wide(RUN_KEY);
        let val = to_wide(RUN_VALUE);
        let mut hkey: HKEY = null_mut();
        if RegOpenKeyExW(HKEY_CURRENT_USER, sub.as_ptr(), 0, KEY_READ, &mut hkey) != 0 {
            return false;
        }
        let mut ty: u32 = 0;
        let mut sz: u32 = 0;
        let ok = RegQueryValueExW(hkey, val.as_ptr(), null(), &mut ty, null_mut(), &mut sz) == 0;
        RegCloseKey(hkey);
        ok
    }

    unsafe fn set_autostart(enable: bool) {
        let sub = to_wide(RUN_KEY);
        let val = to_wide(RUN_VALUE);
        let mut hkey: HKEY = null_mut();
        if RegOpenKeyExW(HKEY_CURRENT_USER, sub.as_ptr(), 0, KEY_SET_VALUE, &mut hkey) != 0 {
            return;
        }
        if enable {
            let mut buf = [0u16; MAX_PATH as usize];
            let len = GetModuleFileNameW(null_mut(), buf.as_mut_ptr(), buf.len() as u32) as usize;
            if len > 0 {
                let exe = String::from_utf16_lossy(&buf[..len]);
                let quoted = to_wide(&format!("\"{exe}\""));
                RegSetValueExW(
                    hkey,
                    val.as_ptr(),
                    0,
                    REG_SZ,
                    quoted.as_ptr().cast::<u8>(),
                    (quoted.len() * 2) as u32,
                );
            }
        } else {
            RegDeleteValueW(hkey, val.as_ptr());
        }
        RegCloseKey(hkey);
    }

    struct SharedRuntime {
        cfg: Mutex<AppConfig>,
        cfg_path: PathBuf,
        paused: AtomicBool,
        display_off: AtomicBool,
        ptt_active: AtomicBool,
        restart_audio: AtomicBool,
        stop: AtomicBool,
        status: AtomicU8,
        hwnd_addr: usize,
        wake_lock: Mutex<()>,
        wake_cv: Condvar,
    }

    impl SharedRuntime {
        fn set_status(&self, s: u8) {
            let prev = self.status.swap(s, Ordering::SeqCst);
            if prev != s && self.hwnd_addr != 0 {
                unsafe {
                    PostMessageW(self.hwnd_addr as HWND, WM_STATE_REFRESH, 0, 0);
                }
            }
        }

        fn notify_workers(&self) {
            let _g = self.wake_lock.lock().unwrap();
            self.wake_cv.notify_all();
        }

        fn wait_until_woken(&self) {
            let g = self.wake_lock.lock().unwrap();
            drop(self.wake_cv.wait(g));
        }

        fn should_capture_mic(&self) -> bool {
            if self.stop.load(Ordering::SeqCst)
                || self.paused.load(Ordering::SeqCst)
                || self.display_off.load(Ordering::SeqCst)
            {
                return false;
            }
            let ptt_mode = self.cfg.lock().unwrap().audio.push_to_talk;
            if ptt_mode {
                self.ptt_active.load(Ordering::SeqCst)
            } else {
                true
            }
        }

        fn should_capture_loopback(&self) -> bool {
            if !self.should_capture_mic() {
                return false;
            }
            self.cfg.lock().unwrap().audio.ignore_system_audio
        }
    }

    struct TrayApp {
        hwnd: HWND,
        icon_green: HICON,
        icon_red: HICON,
        icon_gray: HICON,
        tray_added: bool,
        mics: Vec<String>,
        shared: Arc<SharedRuntime>,
    }

    thread_local! {
        static APP: RefCell<Option<TrayApp>> = const { RefCell::new(None) };
    }

    fn with_app<R>(f: impl FnOnce(&mut TrayApp) -> R) -> Option<R> {
        APP.with(|cell| {
            let mut b = cell.try_borrow_mut().ok()?;
            b.as_mut().map(f)
        })
    }

    impl TrayApp {
        fn current_icon(&self) -> HICON {
            match self.shared.status.load(Ordering::SeqCst) {
                STATUS_SPEAKING => self.icon_red,
                STATUS_PAUSED => self.icon_gray,
                _ => self.icon_green,
            }
        }

        fn tooltip_text(&self) -> String {
            let cfg = self.shared.cfg.lock().unwrap().clone();
            let engine = match cfg.stt.provider {
                SttProvider::Cohere => {
                    if cfg.cohere.model == COHERE_MODEL_NANO {
                        "Cohere Nano"
                    } else {
                        "Cohere 2"
                    }
                }
                SttProvider::Deepgram => "Deepgram Nova-3",
            };
            let state_str = match self.shared.status.load(Ordering::SeqCst) {
                STATUS_SPEAKING => "Recording",
                STATUS_PAUSED => "Paused",
                _ => {
                    if cfg.audio.push_to_talk {
                        "PTT Ready"
                    } else {
                        "Listening"
                    }
                }
            };
            format!(
                "RustDictate - {state_str} ({engine}, {})",
                cfg.active_language().to_uppercase()
            )
        }

        unsafe fn update_tray(&mut self, add: bool) {
            let mut nid: NOTIFYICONDATAW = std::mem::zeroed();
            nid.cbSize = size_of::<NOTIFYICONDATAW>() as u32;
            nid.hWnd = self.hwnd;
            nid.uID = TRAY_ID;
            nid.uFlags = NIF_ICON | NIF_MESSAGE | NIF_TIP;
            nid.uCallbackMessage = WM_TRAYICON;
            nid.hIcon = self.current_icon();
            let tip = to_wide(&self.tooltip_text());
            let n = tip.len().min(nid.szTip.len());
            nid.szTip[..n].copy_from_slice(&tip[..n]);
            Shell_NotifyIconW(if add { NIM_ADD } else { NIM_MODIFY }, &nid);
            if add {
                self.tray_added = true;
            }
        }

        unsafe fn remove_tray(&mut self) {
            if !self.tray_added {
                return;
            }
            let mut nid: NOTIFYICONDATAW = std::mem::zeroed();
            nid.cbSize = size_of::<NOTIFYICONDATAW>() as u32;
            nid.hWnd = self.hwnd;
            nid.uID = TRAY_ID;
            Shell_NotifyIconW(NIM_DELETE, &nid);
            self.tray_added = false;
        }
    }

    enum MenuEffect {
        None,
        OpenConfig(PathBuf),
        Restart,
        Quit(HWND),
    }

    unsafe fn show_tray_menu_outer() {
        let Some((hwnd, cfg, mics, paused)) = with_app(|app| {
            app.mics = list_microphones();
            (
                app.hwnd,
                app.shared.cfg.lock().unwrap().clone(),
                app.mics.clone(),
                app.shared.paused.load(Ordering::SeqCst),
            )
        }) else {
            return;
        };

        let menu = CreatePopupMenu();
        if menu.is_null() {
            return;
        }
        let hdr = to_wide(&format!("RustDictate v{}", env!("CARGO_PKG_VERSION")));
        AppendMenuW(menu, MF_STRING | MF_GRAYED, 0, hdr.as_ptr());
        AppendMenuW(menu, MF_SEPARATOR, 0, null());

        // Engine submenu
        let eng_menu = CreatePopupMenu();
        if !eng_menu.is_null() {
            let is_cohere_std =
                cfg.stt.provider == SttProvider::Cohere && cfg.cohere.model != COHERE_MODEL_NANO;
            let is_cohere_nano =
                cfg.stt.provider == SttProvider::Cohere && cfg.cohere.model == COHERE_MODEL_NANO;
            let is_dg = cfg.stt.provider == SttProvider::Deepgram;

            let c1 = to_wide("Cohere Transcribe 2 (Default)");
            let c2 = to_wide("Cohere Transcribe 2 Nano (Fast)");
            let c3 = to_wide("Deepgram Nova-3");
            AppendMenuW(
                eng_menu,
                MF_STRING | if is_cohere_std { MF_CHECKED } else { 0 },
                IDM_ENGINE_COHERE,
                c1.as_ptr(),
            );
            AppendMenuW(
                eng_menu,
                MF_STRING | if is_cohere_nano { MF_CHECKED } else { 0 },
                IDM_ENGINE_COHERE_NANO,
                c2.as_ptr(),
            );
            AppendMenuW(
                eng_menu,
                MF_STRING | if is_dg { MF_CHECKED } else { 0 },
                IDM_ENGINE_DEEPGRAM,
                c3.as_ptr(),
            );
            let eng_lbl = to_wide(&format!("Engine: {}", cfg.stt.provider.as_str()));
            AppendMenuW(
                menu,
                MF_POPUP | MF_STRING,
                eng_menu as usize,
                eng_lbl.as_ptr(),
            );
        }

        // Mode items
        let vad_lbl = to_wide("Always On (VAD)");
        let ptt_lbl = to_wide("Push to Talk (Ctrl+Alt+Space)");
        AppendMenuW(
            menu,
            MF_STRING
                | if !cfg.audio.push_to_talk {
                    MF_CHECKED
                } else {
                    0
                },
            IDM_MODE_VAD,
            vad_lbl.as_ptr(),
        );
        AppendMenuW(
            menu,
            MF_STRING
                | if cfg.audio.push_to_talk {
                    MF_CHECKED
                } else {
                    0
                },
            IDM_MODE_PTT,
            ptt_lbl.as_ptr(),
        );
        AppendMenuW(menu, MF_SEPARATOR, 0, null());

        // Language submenu
        let lang_menu = CreatePopupMenu();
        if !lang_menu.is_null() {
            let cur = cfg.active_language();
            for (id, label, code) in [
                (IDM_LANG_EN, "English (en)", "en"),
                (IDM_LANG_DE, "German (de)", "de"),
                (IDM_LANG_AUTO, "Auto Detect", "auto"),
            ] {
                let w = to_wide(label);
                AppendMenuW(
                    lang_menu,
                    MF_STRING | if cur == code { MF_CHECKED } else { 0 },
                    id,
                    w.as_ptr(),
                );
            }
            let ll = to_wide(&format!("Language: {}", cur.to_uppercase()));
            AppendMenuW(menu, MF_POPUP | MF_STRING, lang_menu as usize, ll.as_ptr());
        }

        // Microphone submenu
        let mic_menu = CreatePopupMenu();
        if !mic_menu.is_null() {
            let def_w = to_wide("System Default");
            AppendMenuW(
                mic_menu,
                MF_STRING
                    | if cfg.audio.device_name.is_empty() {
                        MF_CHECKED
                    } else {
                        0
                    },
                IDM_MIC_BASE,
                def_w.as_ptr(),
            );
            for (idx, name) in mics.iter().enumerate() {
                let w = to_wide(name);
                let chk = if cfg.audio.device_name == *name {
                    MF_CHECKED
                } else {
                    0
                };
                AppendMenuW(
                    mic_menu,
                    MF_STRING | chk,
                    IDM_MIC_BASE + 1 + idx,
                    w.as_ptr(),
                );
            }
            let cur_mic = if cfg.audio.device_name.is_empty() {
                "System Default"
            } else {
                &cfg.audio.device_name
            };
            let ml = to_wide(&format!("Microphone: {cur_mic}"));
            AppendMenuW(menu, MF_POPUP | MF_STRING, mic_menu as usize, ml.as_ptr());
        }

        // Noise mode submenu
        let nm_menu = CreatePopupMenu();
        if !nm_menu.is_null() {
            let n1 = to_wide("Normal");
            let n2 = to_wide("Train / Noisy Travel");
            AppendMenuW(
                nm_menu,
                MF_STRING
                    | if cfg.vad.noise_mode == NoiseMode::Normal {
                        MF_CHECKED
                    } else {
                        0
                    },
                IDM_NOISE_NORMAL,
                n1.as_ptr(),
            );
            AppendMenuW(
                nm_menu,
                MF_STRING
                    | if cfg.vad.noise_mode == NoiseMode::Train {
                        MF_CHECKED
                    } else {
                        0
                    },
                IDM_NOISE_TRAIN,
                n2.as_ptr(),
            );
            let nl = to_wide("Noise Mode");
            AppendMenuW(menu, MF_POPUP | MF_STRING, nm_menu as usize, nl.as_ptr());
        }

        AppendMenuW(menu, MF_SEPARATOR, 0, null());
        let aec_w = to_wide("Ignore System Audio (AEC3)");
        AppendMenuW(
            menu,
            MF_STRING
                | if cfg.audio.ignore_system_audio {
                    MF_CHECKED
                } else {
                    0
                },
            IDM_IGNORE_SYSTEM_AUDIO,
            aec_w.as_ptr(),
        );
        let auto_w = to_wide("Start on Boot");
        AppendMenuW(
            menu,
            MF_STRING
                | if is_autostart_enabled() {
                    MF_CHECKED
                } else {
                    0
                },
            IDM_AUTOSTART,
            auto_w.as_ptr(),
        );
        let cfg_w = to_wide("Open Config File");
        AppendMenuW(menu, MF_STRING, IDM_OPEN_CONFIG, cfg_w.as_ptr());
        AppendMenuW(menu, MF_SEPARATOR, 0, null());

        let pause_w = to_wide(if paused {
            "Resume Dictation (Ctrl+Alt+X)"
        } else {
            "Pause Dictation (Ctrl+Alt+X)"
        });
        AppendMenuW(menu, MF_STRING, IDM_PAUSE, pause_w.as_ptr());
        let restart_w = to_wide("Restart");
        AppendMenuW(menu, MF_STRING, IDM_RESTART, restart_w.as_ptr());
        let quit_w = to_wide("Exit");
        AppendMenuW(menu, MF_STRING, IDM_QUIT, quit_w.as_ptr());

        let mut pt = POINT { x: 0, y: 0 };
        GetCursorPos(&mut pt);
        SetForegroundWindow(hwnd);
        TrackPopupMenu(
            menu,
            TPM_RIGHTBUTTON | TPM_BOTTOMALIGN,
            pt.x,
            pt.y,
            0,
            hwnd,
            null(),
        );
        DestroyMenu(menu);
    }

    fn toggle_pause(shared: &SharedRuntime) {
        let now_paused = !shared.paused.load(Ordering::SeqCst);
        shared.paused.store(now_paused, Ordering::SeqCst);
        shared.set_status(if now_paused {
            STATUS_PAUSED
        } else {
            STATUS_LISTENING
        });
        shared.notify_workers();
    }

    unsafe fn apply_menu_effect(eff: MenuEffect) {
        match eff {
            MenuEffect::None => {}
            MenuEffect::OpenConfig(path) => {
                let verb = to_wide("open");
                let file = to_wide(&path.to_string_lossy());
                ShellExecuteW(
                    null_mut(),
                    verb.as_ptr(),
                    file.as_ptr(),
                    null(),
                    null(),
                    SW_SHOWNORMAL,
                );
            }
            MenuEffect::Restart => {
                let mut buf = [0u16; MAX_PATH as usize];
                let len =
                    GetModuleFileNameW(null_mut(), buf.as_mut_ptr(), buf.len() as u32) as usize;
                if len > 0 {
                    let verb = to_wide("open");
                    ShellExecuteW(
                        null_mut(),
                        verb.as_ptr(),
                        buf.as_ptr(),
                        null(),
                        null(),
                        SW_SHOWNORMAL,
                    );
                }
                PostQuitMessage(0);
            }
            MenuEffect::Quit(hwnd) => {
                PostMessageW(hwnd, WM_DESTROY, 0, 0);
            }
        }
    }

    unsafe extern "system" fn wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        match msg {
            WM_TRAYICON => {
                let ev = (lparam as usize & 0xFFFF) as u32;
                match ev {
                    WM_LBUTTONUP => {
                        with_app(|app| {
                            toggle_pause(&app.shared);
                            app.update_tray(false);
                        });
                    }
                    WM_RBUTTONUP => show_tray_menu_outer(),
                    _ => {}
                }
                return 0;
            }
            WM_STATE_REFRESH => {
                with_app(|app| app.update_tray(false));
                return 0;
            }
            WM_TOGGLE_PAUSE => {
                with_app(|app| {
                    toggle_pause(&app.shared);
                    app.update_tray(false);
                });
                return 0;
            }
            WM_HOTKEY => {
                let id = wparam as i32;
                with_app(|app| match id {
                    HK_PAUSE => {
                        toggle_pause(&app.shared);
                        app.update_tray(false);
                    }
                    HK_LANG => {
                        let mut cfg = app.shared.cfg.lock().unwrap();
                        cfg.toggle_en_de();
                        let _ = cfg.save_atomic(&app.shared.cfg_path);
                        drop(cfg);
                        app.update_tray(false);
                    }
                    HK_ENGINE => {
                        let mut cfg = app.shared.cfg.lock().unwrap();
                        cfg.stt.provider = match cfg.stt.provider {
                            SttProvider::Cohere => SttProvider::Deepgram,
                            SttProvider::Deepgram => SttProvider::Cohere,
                        };
                        let _ = cfg.save_atomic(&app.shared.cfg_path);
                        drop(cfg);
                        app.update_tray(false);
                    }
                    HK_MIC => {
                        app.mics = list_microphones();
                        let mut cfg = app.shared.cfg.lock().unwrap();
                        if !app.mics.is_empty() {
                            let cur_idx = app.mics.iter().position(|m| m == &cfg.audio.device_name);
                            cfg.audio.device_name = match cur_idx {
                                None => app.mics[0].clone(),
                                Some(i) if i + 1 < app.mics.len() => app.mics[i + 1].clone(),
                                Some(_) => String::new(),
                            };
                            let _ = cfg.save_atomic(&app.shared.cfg_path);
                            app.shared.restart_audio.store(true, Ordering::SeqCst);
                        }
                        drop(cfg);
                        app.update_tray(false);
                    }
                    HK_PTT => {
                        let ptt_enabled = app.shared.cfg.lock().unwrap().audio.push_to_talk;
                        if ptt_enabled && !app.shared.ptt_active.swap(true, Ordering::SeqCst) {
                            app.shared.notify_workers();
                            let shared = Arc::clone(&app.shared);
                            thread::spawn(move || {
                                while key_down(VK_SPACE)
                                    && key_down(VK_CONTROL)
                                    && key_down(VK_MENU)
                                {
                                    thread::sleep(Duration::from_millis(25));
                                }
                                shared.ptt_active.store(false, Ordering::SeqCst);
                                shared.notify_workers();
                            });
                        }
                    }
                    _ => {}
                });
                return 0;
            }
            WM_COMMAND => {
                let id = wparam & 0xFFFF;
                let eff = with_app(|app| {
                    let mut cfg = app.shared.cfg.lock().unwrap();
                    let mut save = false;
                    let mut out = MenuEffect::None;
                    match id {
                        IDM_ENGINE_COHERE => {
                            cfg.stt.provider = SttProvider::Cohere;
                            cfg.cohere.model = COHERE_MODEL_STANDARD.to_string();
                            save = true;
                        }
                        IDM_ENGINE_COHERE_NANO => {
                            cfg.stt.provider = SttProvider::Cohere;
                            cfg.cohere.model = COHERE_MODEL_NANO.to_string();
                            save = true;
                        }
                        IDM_ENGINE_DEEPGRAM => {
                            cfg.stt.provider = SttProvider::Deepgram;
                            save = true;
                        }
                        IDM_MODE_VAD => {
                            cfg.audio.push_to_talk = false;
                            app.shared.restart_audio.store(true, Ordering::SeqCst);
                            save = true;
                        }
                        IDM_MODE_PTT => {
                            cfg.audio.push_to_talk = true;
                            app.shared.restart_audio.store(true, Ordering::SeqCst);
                            save = true;
                        }
                        IDM_LANG_EN => {
                            cfg.set_language_both("en");
                            save = true;
                        }
                        IDM_LANG_DE => {
                            cfg.set_language_both("de");
                            save = true;
                        }
                        IDM_LANG_AUTO => {
                            cfg.set_language_both("auto");
                            save = true;
                        }
                        IDM_NOISE_NORMAL => {
                            cfg.vad.noise_mode = NoiseMode::Normal;
                            app.shared.restart_audio.store(true, Ordering::SeqCst);
                            save = true;
                        }
                        IDM_NOISE_TRAIN => {
                            cfg.vad.noise_mode = NoiseMode::Train;
                            app.shared.restart_audio.store(true, Ordering::SeqCst);
                            save = true;
                        }
                        IDM_IGNORE_SYSTEM_AUDIO => {
                            cfg.audio.ignore_system_audio = !cfg.audio.ignore_system_audio;
                            save = true;
                        }
                        IDM_AUTOSTART => {
                            set_autostart(!is_autostart_enabled());
                        }
                        IDM_OPEN_CONFIG => {
                            out = MenuEffect::OpenConfig(app.shared.cfg_path.clone());
                        }
                        IDM_PAUSE => {
                            toggle_pause(&app.shared);
                        }
                        IDM_RESTART => {
                            app.shared.stop.store(true, Ordering::SeqCst);
                            out = MenuEffect::Restart;
                        }
                        IDM_QUIT => {
                            app.shared.stop.store(true, Ordering::SeqCst);
                            out = MenuEffect::Quit(app.hwnd);
                        }
                        x if x >= IDM_MIC_BASE => {
                            let idx = x - IDM_MIC_BASE;
                            if idx == 0 {
                                cfg.audio.device_name.clear();
                            } else if let Some(name) = app.mics.get(idx - 1) {
                                cfg.audio.device_name = name.clone();
                            }
                            app.shared.restart_audio.store(true, Ordering::SeqCst);
                            save = true;
                        }
                        _ => {}
                    }
                    if save {
                        let _ = cfg.save_atomic(&app.shared.cfg_path);
                    }
                    drop(cfg);
                    app.shared.notify_workers();
                    app.update_tray(false);
                    out
                })
                .unwrap_or(MenuEffect::None);
                apply_menu_effect(eff);
                return 0;
            }
            WM_POWERBROADCAST => {
                let ev = wparam as u32;
                if ev == PBT_POWERSETTINGCHANGE && lparam != 0 {
                    let setting = &*(lparam as *const POWERBROADCAST_SETTING);
                    if setting.PowerSetting.data1 == GUID_CONSOLE_DISPLAY_STATE.data1 {
                        let off = setting.Data[0] == 0;
                        with_app(|app| {
                            if app.shared.display_off.swap(off, Ordering::SeqCst) != off {
                                append_diag_log(&format!("power: display_off={off}"));
                                app.shared.notify_workers();
                            }
                        });
                    }
                    return 1;
                } else if ev == PBT_APMSUSPEND {
                    with_app(|app| {
                        app.shared.display_off.store(true, Ordering::SeqCst);
                        append_diag_log("power: suspend");
                        app.shared.notify_workers();
                    });
                    return 1;
                } else if ev == PBT_APMRESUMEAUTOMATIC {
                    with_app(|app| {
                        app.shared.display_off.store(false, Ordering::SeqCst);
                        append_diag_log("power: resume");
                        app.shared.notify_workers();
                    });
                    return 1;
                }
            }
            WM_DESTROY => {
                with_app(|app| {
                    app.shared.stop.store(true, Ordering::SeqCst);
                    app.shared.notify_workers();
                    app.remove_tray();
                });
                PostQuitMessage(0);
                return 0;
            }
            _ => {}
        }
        DefWindowProcW(hwnd, msg, wparam, lparam)
    }

    fn append_diag_log(line: &str) {
        if let Some(parent) = AppConfig::default_config_path().parent() {
            let log_path = parent.join("rustdictate.log");
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(log_path)
            {
                use std::io::Write;
                let _ = writeln!(f, "{line}");
            }
        }
    }

    fn decode_native_packet_to_f32(
        raw_bytes: &mut VecDeque<u8>,
        bits: u16,
        is_float: bool,
        out_f32: &mut Vec<f32>,
    ) {
        out_f32.clear();
        if is_float && bits == 32 {
            while raw_bytes.len() >= 4 {
                let b0 = raw_bytes.pop_front().unwrap();
                let b1 = raw_bytes.pop_front().unwrap();
                let b2 = raw_bytes.pop_front().unwrap();
                let b3 = raw_bytes.pop_front().unwrap();
                out_f32.push(f32::from_le_bytes([b0, b1, b2, b3]));
            }
        } else if !is_float && bits == 16 {
            while raw_bytes.len() >= 2 {
                let b0 = raw_bytes.pop_front().unwrap();
                let b1 = raw_bytes.pop_front().unwrap();
                let s = i16::from_le_bytes([b0, b1]);
                out_f32.push(f32::from(s) / 32768.0);
            }
        } else if !is_float && bits == 32 {
            while raw_bytes.len() >= 4 {
                let b0 = raw_bytes.pop_front().unwrap();
                let b1 = raw_bytes.pop_front().unwrap();
                let b2 = raw_bytes.pop_front().unwrap();
                let b3 = raw_bytes.pop_front().unwrap();
                let s = i32::from_le_bytes([b0, b1, b2, b3]);
                out_f32.push((s as f32) / 2_147_483_648.0);
            }
        } else {
            raw_bytes.clear();
        }
    }

    pub fn probe_loopback(secs: u64) -> Result<String, String> {
        use wasapi::{DeviceEnumerator, Direction, SampleType, StreamMode};

        let _ = wasapi::initialize_mta();
        let enumerator = DeviceEnumerator::new().map_err(|e| format!("enumerator: {e}"))?;
        let device = enumerator
            .get_default_device(Direction::Render)
            .map_err(|e| format!("default render device: {e}"))?;
        let dev_name = device
            .get_friendlyname()
            .unwrap_or_else(|_| "unknown".to_string());
        let mut client = device
            .get_iaudioclient()
            .map_err(|e| format!("audio client: {e}"))?;
        let mix_fmt = client
            .get_mixformat()
            .map_err(|e| format!("get_mixformat: {e}"))?;
        let src_rate = mix_fmt.get_samplespersec();
        let src_ch = mix_fmt.get_nchannels();
        let src_bits = mix_fmt.get_bitspersample();
        let is_float = matches!(mix_fmt.get_subformat(), Ok(SampleType::Float));
        let mode = StreamMode::PollingShared {
            autoconvert: false,
            buffer_duration_hns: 400_000,
        };
        client
            .initialize_client(&mix_fmt, Direction::Capture, mode, None)
            .map_err(|e| format!("init native loopback: {e}"))?;
        let capture = client
            .get_audiocaptureclient()
            .map_err(|e| format!("capture client: {e}"))?;
        client
            .start_stream()
            .map_err(|e| format!("start loopback: {e}"))?;

        let mut raw_bytes: VecDeque<u8> = VecDeque::with_capacity(32_768);
        let mut scratch_f32: Vec<f32> = Vec::with_capacity(4096);
        let mut resampler = LoopbackResampler::new(src_rate, src_ch);
        let mut all_16k: Vec<i16> = Vec::new();
        let mut packets = 0u64;
        let deadline = std::time::Instant::now() + Duration::from_secs(secs);

        while std::time::Instant::now() < deadline {
            match capture.get_next_packet_size() {
                Ok(Some(frames)) if frames > 0 => {
                    capture
                        .read_from_device_to_deque(&mut raw_bytes)
                        .map_err(|e| format!("read loopback: {e}"))?;
                    decode_native_packet_to_f32(
                        &mut raw_bytes,
                        src_bits,
                        is_float,
                        &mut scratch_f32,
                    );
                    resampler.push_interleaved_f32(&scratch_f32, &mut all_16k);
                    packets += 1;
                }
                Ok(_) => thread::sleep(Duration::from_millis(10)),
                Err(e) => {
                    let _ = client.stop_stream();
                    return Err(format!("packet size: {e}"));
                }
            }
        }
        let _ = client.stop_stream();
        let rms = chunk_rms(&all_16k);
        Ok(format!(
            "probe ok device=\"{dev_name}\" native={src_rate}Hz/{src_ch}ch/{src_bits}bit/float={is_float} packets={packets} samples_16k={} rms={rms:.5}",
            all_16k.len()
        ))
    }

    fn run_wasapi_loopback_session(
        shared: &Arc<SharedRuntime>,
        ring: &Arc<Mutex<VecDeque<i16>>>,
    ) -> Result<(), String> {
        use wasapi::{DeviceEnumerator, Direction, SampleType, StreamMode};

        let enumerator = DeviceEnumerator::new().map_err(|e| format!("enumerator: {e}"))?;
        let device = enumerator
            .get_default_device(Direction::Render)
            .map_err(|e| format!("default render device: {e}"))?;
        let dev_name = device
            .get_friendlyname()
            .unwrap_or_else(|_| "unknown".to_string());
        let mut client = device
            .get_iaudioclient()
            .map_err(|e| format!("audio client: {e}"))?;
        // Windows forbids AUTOCONVERTPCM combined with LOOPBACK; always open native mix format
        // and resample to 16 kHz mono in Rust.
        let mix_fmt = client
            .get_mixformat()
            .map_err(|e| format!("get_mixformat: {e}"))?;
        let src_rate = mix_fmt.get_samplespersec();
        let src_ch = mix_fmt.get_nchannels();
        let src_bits = mix_fmt.get_bitspersample();
        let is_float = matches!(mix_fmt.get_subformat(), Ok(SampleType::Float));
        let mode = StreamMode::PollingShared {
            autoconvert: false,
            buffer_duration_hns: 400_000,
        };
        client
            .initialize_client(&mix_fmt, Direction::Capture, mode, None)
            .map_err(|e| format!("init loopback: {e}"))?;
        let capture = client
            .get_audiocaptureclient()
            .map_err(|e| format!("capture client: {e}"))?;
        client
            .start_stream()
            .map_err(|e| format!("start loopback: {e}"))?;

        append_diag_log(&format!(
            "loopback started: device=\"{dev_name}\" rate={src_rate} ch={src_ch} bits={src_bits} float={is_float}"
        ));

        let max_ring = (SAMPLE_RATE as usize) / 4; // 250 ms cap to prevent drift
        let mut raw_bytes: VecDeque<u8> = VecDeque::with_capacity(32_768);
        let mut scratch_f32: Vec<f32> = Vec::with_capacity(4096);
        let mut scratch_16k: Vec<i16> = Vec::with_capacity(1024);
        let mut resampler = LoopbackResampler::new(src_rate, src_ch);
        let mut stalled_reads: u32 = 0;

        while shared.should_capture_loopback() {
            const MAX_PACKETS_PER_TICK: usize = 4;
            let mut drained = 0usize;
            while drained < MAX_PACKETS_PER_TICK && shared.should_capture_loopback() {
                match capture.get_next_packet_size() {
                    Ok(Some(frames)) if frames > 0 => {
                        let before = raw_bytes.len();
                        if let Err(e) = capture.read_from_device_to_deque(&mut raw_bytes) {
                            let _ = client.stop_stream();
                            return Err(format!("read loopback: {e}"));
                        }
                        if raw_bytes.len() == before {
                            stalled_reads = stalled_reads.saturating_add(1);
                            if stalled_reads >= 20 {
                                let _ = client.stop_stream();
                                return Err(
                                    "loopback stalled (zero bytes on ready packet)".to_string()
                                );
                            }
                            break;
                        }
                        stalled_reads = 0;
                        decode_native_packet_to_f32(
                            &mut raw_bytes,
                            src_bits,
                            is_float,
                            &mut scratch_f32,
                        );
                        scratch_16k.clear();
                        resampler.push_interleaved_f32(&scratch_f32, &mut scratch_16k);
                        if !scratch_16k.is_empty() {
                            let mut guard = ring.lock().unwrap();
                            guard.extend(scratch_16k.iter().copied());
                            while guard.len() > max_ring {
                                guard.pop_front();
                            }
                        }
                        drained += 1;
                    }
                    Ok(_) => {
                        stalled_reads = 0;
                        break;
                    }
                    Err(e) => {
                        let _ = client.stop_stream();
                        return Err(format!("loopback packet size: {e}"));
                    }
                }
            }
            // Mandatory pacing sleep so a stalled WASAPI endpoint can never spin a CPU core.
            thread::sleep(Duration::from_millis(10));
        }
        let _ = client.stop_stream();
        ring.lock().unwrap().clear();
        Ok(())
    }

    fn loopback_worker(shared: Arc<SharedRuntime>, ring: Arc<Mutex<VecDeque<i16>>>) {
        let _ = wasapi::initialize_mta();
        while !shared.stop.load(Ordering::SeqCst) {
            if !shared.should_capture_loopback() {
                ring.lock().unwrap().clear();
                shared.wait_until_woken();
                continue;
            }
            if let Err(err) = run_wasapi_loopback_session(&shared, &ring) {
                append_diag_log(&format!("loopback error: {err}"));
            }
            ring.lock().unwrap().clear();
            if shared.should_capture_loopback() {
                thread::sleep(Duration::from_millis(500));
            }
        }
    }

    fn pop_loopback_frame(ring: &Mutex<VecDeque<i16>>, out: &mut [i16; AEC_FRAME_SAMPLES]) {
        let mut guard = ring.lock().unwrap();
        let avail = guard.len().min(AEC_FRAME_SAMPLES);
        for slot in out.iter_mut().take(avail) {
            *slot = guard.pop_front().unwrap_or(0);
        }
        if avail < AEC_FRAME_SAMPLES {
            out[avail..].fill(0);
        }
    }

    fn audio_worker(
        shared: Arc<SharedRuntime>,
        loopback_ring: Arc<Mutex<VecDeque<i16>>>,
        tx_utt: mpsc::Sender<Vec<i16>>,
    ) {
        const CHUNK_SAMPLES: usize = (SAMPLE_RATE as usize) / 50; // 20 ms = 2 x 10 ms AEC3 frames
        const NUM_BUFS: usize = 8;

        while !shared.stop.load(Ordering::SeqCst) {
            if !shared.should_capture_mic() {
                shared.set_status(if shared.paused.load(Ordering::SeqCst) {
                    STATUS_PAUSED
                } else {
                    STATUS_LISTENING
                });
                shared.wait_until_woken();
                continue;
            }

            let cfg_snap = shared.cfg.lock().unwrap().clone();
            shared.restart_audio.store(false, Ordering::SeqCst);
            let dev_id = resolve_device_id(&cfg_snap.audio.device_name);
            let mut vad =
                VoiceActivityDetector::new(cfg_snap.vad.clone(), cfg_snap.audio.phrase_pause_ms);
            let mut acc = UtteranceAccumulator::new(15, (SAMPLE_RATE as usize) * 90);
            let mut hpf = (cfg_snap.vad.noise_mode == NoiseMode::Train)
                .then(|| HighPassFilter::new(SAMPLE_RATE, 120.0));
            let mut aec = EchoCanceller::new(40).ok();
            let mut ptt_samples: Vec<i16> = Vec::new();
            let mut was_ptt = false;

            unsafe {
                let ev: HANDLE = CreateEventW(null(), 0, 0, null());
                if ev.is_null() {
                    thread::sleep(Duration::from_secs(1));
                    continue;
                }
                let fmt = WAVEFORMATEX {
                    wFormatTag: WAVE_FORMAT_PCM as u16,
                    nChannels: CHANNELS,
                    nSamplesPerSec: SAMPLE_RATE,
                    nAvgBytesPerSec: SAMPLE_RATE
                        * u32::from(CHANNELS)
                        * u32::from(BITS_PER_SAMPLE / 8),
                    nBlockAlign: CHANNELS * (BITS_PER_SAMPLE / 8),
                    wBitsPerSample: BITS_PER_SAMPLE,
                    cbSize: 0,
                };
                let mut hwi: HWAVEIN = null_mut();
                if waveInOpen(&mut hwi, dev_id, &fmt, ev as usize, 0, CALLBACK_EVENT) != 0 {
                    CloseHandle(ev);
                    thread::sleep(Duration::from_secs(2));
                    continue;
                }

                let mut bufs: Vec<Vec<i16>> =
                    (0..NUM_BUFS).map(|_| vec![0i16; CHUNK_SAMPLES]).collect();
                let mut hdrs: Vec<WAVEHDR> = (0..NUM_BUFS)
                    .map(|i| WAVEHDR {
                        lpData: bufs[i].as_mut_ptr().cast(),
                        dwBufferLength: (CHUNK_SAMPLES * 2) as u32,
                        dwBytesRecorded: 0,
                        dwUser: 0,
                        dwFlags: 0,
                        dwLoops: 0,
                        lpNext: null_mut(),
                        reserved: 0,
                    })
                    .collect();

                for hdr in &mut hdrs {
                    waveInPrepareHeader(hwi, hdr, size_of::<WAVEHDR>() as u32);
                    waveInAddBuffer(hwi, hdr, size_of::<WAVEHDR>() as u32);
                }
                waveInStart(hwi);
                shared.set_status(STATUS_LISTENING);

                while shared.should_capture_mic() && !shared.restart_audio.load(Ordering::SeqCst) {
                    WaitForSingleObject(ev, 80);
                    let (ptt_mode, ignore_sys) = {
                        let g = shared.cfg.lock().unwrap();
                        (g.audio.push_to_talk, g.audio.ignore_system_audio)
                    };
                    let ptt_now = shared.ptt_active.load(Ordering::SeqCst);

                    for i in 0..NUM_BUFS {
                        if (hdrs[i].dwFlags & WHDR_DONE) == 0 {
                            continue;
                        }
                        let count = (hdrs[i].dwBytesRecorded as usize) / 2;
                        if count > 0 {
                            let mut chunk = bufs[i][..count.min(CHUNK_SAMPLES)].to_vec();
                            if ignore_sys {
                                if let Some(canceller) = aec.as_mut() {
                                    let mut render_frame = [0i16; AEC_FRAME_SAMPLES];
                                    let mut clean_frame = [0i16; AEC_FRAME_SAMPLES];
                                    for sub in chunk.as_chunks_mut::<AEC_FRAME_SAMPLES>().0 {
                                        pop_loopback_frame(&loopback_ring, &mut render_frame);
                                        let _ = canceller.process_10ms_i16(
                                            &render_frame,
                                            sub,
                                            &mut clean_frame,
                                        );
                                        *sub = clean_frame;
                                    }
                                }
                            } else if let Some(f) = hpf.as_mut() {
                                f.process_in_place(&mut chunk);
                            }
                            let chunk_ms =
                                ((chunk.len() as u64) * 1000 / u64::from(SAMPLE_RATE)).max(10);
                            if ptt_mode {
                                if ptt_now {
                                    was_ptt = true;
                                    shared.set_status(STATUS_SPEAKING);
                                    if ptt_samples.len() < (SAMPLE_RATE as usize) * 180 {
                                        ptt_samples.extend_from_slice(&chunk);
                                    }
                                } else if was_ptt {
                                    was_ptt = false;
                                    shared.set_status(STATUS_LISTENING);
                                    if ptt_samples.len() >= 3200 {
                                        let _ = tx_utt.send(std::mem::take(&mut ptt_samples));
                                    } else {
                                        ptt_samples.clear();
                                    }
                                }
                            } else {
                                let ev_vad = vad.process_chunk(&chunk, chunk_ms);
                                if matches!(ev_vad, VadEvent::SpeechStarted | VadEvent::Speaking) {
                                    shared.set_status(STATUS_SPEAKING);
                                }
                                if let Some(utt) = acc.push_event(ev_vad, &chunk) {
                                    shared.set_status(STATUS_LISTENING);
                                    if utt.len() >= 3200 {
                                        let _ = tx_utt.send(utt);
                                    }
                                }
                            }
                        }
                        hdrs[i].dwFlags &= !WHDR_DONE;
                        waveInAddBuffer(hwi, &mut hdrs[i], size_of::<WAVEHDR>() as u32);
                    }
                }

                if was_ptt && ptt_samples.len() >= 3200 {
                    let _ = tx_utt.send(std::mem::take(&mut ptt_samples));
                } else if let Some(utt) = acc.flush().filter(|u| u.len() >= 3200) {
                    let _ = tx_utt.send(utt);
                }
                waveInReset(hwi);
                for hdr in &mut hdrs {
                    waveInUnprepareHeader(hwi, hdr, size_of::<WAVEHDR>() as u32);
                }
                waveInClose(hwi);
                CloseHandle(ev);
            }
        }
    }

    fn stt_worker(shared: Arc<SharedRuntime>, rx_utt: mpsc::Receiver<Vec<i16>>) {
        while let Ok(samples) = rx_utt.recv() {
            if shared.stop.load(Ordering::SeqCst) {
                break;
            }
            let cfg = shared.cfg.lock().unwrap().clone();
            if !cfg.has_active_key() {
                continue;
            }
            shared.set_status(STATUS_SPEAKING);
            let wav = encode_wav_16khz_mono(&samples);
            match transcribe_wav(&cfg, &wav) {
                Ok(text) => {
                    inject_transcript(&text, &cfg.keyboard.injection);
                }
                Err(err) => {
                    append_diag_log(&format!("stt error ({}): {err}", cfg.stt.provider.as_str()));
                }
            }
            shared.set_status(if shared.paused.load(Ordering::SeqCst) {
                STATUS_PAUSED
            } else {
                STATUS_LISTENING
            });
        }
    }

    pub fn run() {
        unsafe {
            let hinst: HINSTANCE = GetModuleHandleW(null());
            let cls = to_wide("RustDictateTrayWindow");
            let mutex_name = to_wide("Global\\rustdictate_single_instance");
            let mutex = CreateMutexW(null(), 0, mutex_name.as_ptr());
            if GetLastError() == ERROR_ALREADY_EXISTS {
                let existing = FindWindowW(cls.as_ptr(), null());
                if !existing.is_null() {
                    PostMessageW(existing, WM_TOGGLE_PAUSE, 0, 0);
                }
                if !mutex.is_null() {
                    CloseHandle(mutex);
                }
                return;
            }

            let cfg_path = AppConfig::default_config_path();
            let cfg = AppConfig::load_from_path(&cfg_path);
            let app_icon = LoadIconW(hinst, std::ptr::without_provenance::<u16>(1));

            let wc = WNDCLASSEXW {
                cbSize: size_of::<WNDCLASSEXW>() as u32,
                style: 0,
                lpfnWndProc: Some(wnd_proc),
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: hinst,
                hIcon: app_icon,
                hCursor: null_mut(),
                hbrBackground: null_mut(),
                lpszMenuName: null(),
                lpszClassName: cls.as_ptr(),
                hIconSm: app_icon,
            };
            if RegisterClassExW(&wc) == 0 {
                return;
            }
            let title = to_wide("RustDictate");
            let hwnd = CreateWindowExW(
                0,
                cls.as_ptr(),
                title.as_ptr(),
                0,
                0,
                0,
                0,
                0,
                null_mut(),
                null_mut(),
                hinst,
                null(),
            );
            if hwnd.is_null() {
                return;
            }

            RegisterHotKey(
                hwnd,
                HK_PAUSE,
                MOD_CONTROL | MOD_ALT | MOD_NOREPEAT,
                u32::from(VK_X),
            );
            RegisterHotKey(
                hwnd,
                HK_LANG,
                MOD_CONTROL | MOD_ALT | MOD_NOREPEAT,
                u32::from(VK_L),
            );
            RegisterHotKey(
                hwnd,
                HK_MIC,
                MOD_CONTROL | MOD_ALT | MOD_NOREPEAT,
                u32::from(VK_M),
            );
            RegisterHotKey(
                hwnd,
                HK_ENGINE,
                MOD_CONTROL | MOD_ALT | MOD_NOREPEAT,
                u32::from(VK_P),
            );
            RegisterHotKey(
                hwnd,
                HK_PTT,
                MOD_CONTROL | MOD_ALT | MOD_NOREPEAT,
                u32::from(VK_SPACE),
            );

            let shared = Arc::new(SharedRuntime {
                cfg: Mutex::new(cfg),
                cfg_path,
                paused: AtomicBool::new(false),
                display_off: AtomicBool::new(false),
                ptt_active: AtomicBool::new(false),
                restart_audio: AtomicBool::new(false),
                stop: AtomicBool::new(false),
                status: AtomicU8::new(STATUS_LISTENING),
                hwnd_addr: hwnd as usize,
                wake_lock: Mutex::new(()),
                wake_cv: Condvar::new(),
            });

            let p_disp: HPOWERNOTIFY =
                RegisterPowerSettingNotification(hwnd, &GUID_CONSOLE_DISPLAY_STATE, 0);

            let icon_green = make_status_icon(52, 211, 153);
            let icon_red = make_status_icon(244, 63, 94);
            let icon_gray = make_status_icon(144, 144, 144);
            let mut app = TrayApp {
                hwnd,
                icon_green,
                icon_red,
                icon_gray,
                tray_added: false,
                mics: list_microphones(),
                shared: Arc::clone(&shared),
            };
            app.update_tray(true);

            APP.with(|cell| {
                *cell.borrow_mut() = Some(app);
            });

            let (tx_utt, rx_utt) = mpsc::channel::<Vec<i16>>();
            let loopback_ring = Arc::new(Mutex::new(VecDeque::<i16>::with_capacity(4096)));
            let shared_lb = Arc::clone(&shared);
            let ring_lb = Arc::clone(&loopback_ring);
            let shared_audio = Arc::clone(&shared);
            let ring_audio = Arc::clone(&loopback_ring);
            let shared_stt = Arc::clone(&shared);
            thread::spawn(move || loopback_worker(shared_lb, ring_lb));
            thread::spawn(move || audio_worker(shared_audio, ring_audio, tx_utt));
            thread::spawn(move || stt_worker(shared_stt, rx_utt));

            let mut msg: MSG = std::mem::zeroed();
            while GetMessageW(&mut msg, null_mut(), 0, 0) > 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }

            shared.stop.store(true, Ordering::SeqCst);
            shared.notify_workers();
            if p_disp != 0 {
                UnregisterPowerSettingNotification(p_disp);
            }
            for hk in [HK_PAUSE, HK_LANG, HK_MIC, HK_ENGINE, HK_PTT] {
                UnregisterHotKey(hwnd, hk);
            }
            with_app(|a| {
                a.remove_tray();
                DestroyIcon(a.icon_green);
                DestroyIcon(a.icon_red);
                DestroyIcon(a.icon_gray);
            });
            if !mutex.is_null() {
                CloseHandle(mutex);
            }
        }
    }
}
