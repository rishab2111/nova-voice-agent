//! NOVA desktop shell.
//!
//! A thin native layer around the web UI:
//! - **Global push-to-talk hotkey** (default Ctrl+Alt+Space, `NOVA_HOTKEY` to change): hold to talk from any app,
//!   even while the window is hidden. Press/release are forwarded to the page as `nova://ptt` events, so the
//!   utterance ends the instant the key is released (no end-of-speech silence wait).
//! - **System tray**: left-click shows/hides the window; the menu toggles the hands-free mic, stops speech, quits.
//!   The tooltip follows the agent state ("NOVA · listening…").
//! - **Close to tray** and **single instance** (a second launch focuses the running one).
//! - **Backend launcher**: if nothing listens on 127.0.0.1:8000, start the Python backend from its venv
//!   (`NOVA_BACKEND_DIR`, else the repo's `backend/` in dev builds), log it to the app log dir and kill the
//!   whole process tree on exit. An already-running backend (Docker, a terminal) is used as is.

use std::{
    fs::{self, File},
    net::{SocketAddr, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    str::FromStr,
    sync::Mutex,
    time::Duration,
};

use serde::Serialize;
use tauri::{
    AppHandle, Emitter, Manager, RunEvent, WindowEvent,
    menu::{Menu, MenuItem, PredefinedMenuItem},
    tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent},
};
use tauri_plugin_global_shortcut::{GlobalShortcutExt, Shortcut, ShortcutState};

pub const DEFAULT_HOTKEY: &str = "Ctrl+Alt+Space";
/// Tried in order when the default is already taken by another app.
const FALLBACK_HOTKEYS: [&str; 3] = ["Ctrl+Shift+Space", "Ctrl+Alt+N", "Ctrl+Shift+F12"];

/// `NOVA_HOTKEY` first (if set), then the default, then the fallbacks.
pub fn hotkey_candidates(user: Option<String>) -> Vec<String> {
    let mut v: Vec<String> = user.into_iter().filter(|s| !s.trim().is_empty()).collect();
    v.push(DEFAULT_HOTKEY.to_string());
    v.extend(FALLBACK_HOTKEYS.iter().map(|s| s.to_string()));
    v.dedup();
    v
}
const BACKEND_ADDR: &str = "127.0.0.1:8000";
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum BackendMode {
    /// We started it and will stop it on exit.
    Launched,
    /// Something was already listening on :8000.
    External,
    /// Not running and no venv found to start it from.
    Unavailable,
}

struct Backend {
    mode: BackendMode,
    child: Option<Child>,
}

struct Desktop {
    hotkey: Option<String>,
    backend: Mutex<Backend>,
}

#[derive(Serialize)]
struct DesktopInfo {
    /// None when every candidate combo was taken by other apps.
    hotkey: Option<String>,
    backend: BackendMode,
}

#[tauri::command]
fn desktop_info(state: tauri::State<'_, Desktop>) -> DesktopInfo {
    DesktopInfo {
        hotkey: state.hotkey.clone(),
        backend: state
            .backend
            .lock()
            .map(|b| b.mode)
            .unwrap_or(BackendMode::Unavailable),
    }
}

#[tauri::command]
fn set_status(app: AppHandle, state: String) {
    if let Some(tray) = app.tray_by_id("main") {
        let _ = tray.set_tooltip(Some(format!("NOVA · {}", status_label(&state))));
    }
}

/// True when a launch's arguments ask the running instance to quit.
pub fn wants_quit(args: &[String]) -> bool {
    args.iter().skip(1).any(|a| a == "--quit")
}

pub fn status_label(state: &str) -> &'static str {
    match state {
        "listening" => "listening…",
        "thinking" => "thinking…",
        "speaking" => "speaking",
        _ => "ready",
    }
}

// ---------------------------------------------------------------- window
fn show_window(app: &AppHandle) {
    if let Some(w) = app.get_webview_window("main") {
        let _ = w.unminimize();
        let _ = w.show();
        let _ = w.set_focus();
    }
}

fn toggle_window(app: &AppHandle) {
    if let Some(w) = app.get_webview_window("main") {
        if w.is_visible().unwrap_or(false) && !w.is_minimized().unwrap_or(false) {
            let _ = w.hide();
        } else {
            show_window(app);
        }
    }
}

/// A voice app needs the mic: grant it to our own window instead of showing WebView2's prompt on the
/// first push-to-talk. Only the microphone; every other permission keeps WebView2's default behaviour.
#[cfg(windows)]
fn allow_microphone(window: &tauri::WebviewWindow) {
    use webview2_com::Microsoft::Web::WebView2::Win32::{
        COREWEBVIEW2_PERMISSION_KIND, COREWEBVIEW2_PERMISSION_KIND_MICROPHONE,
        COREWEBVIEW2_PERMISSION_STATE_ALLOW,
    };
    use webview2_com::PermissionRequestedEventHandler;

    let _ = window.with_webview(|webview| unsafe {
        let Ok(core) = webview.controller().CoreWebView2() else {
            return;
        };
        let handler = PermissionRequestedEventHandler::create(Box::new(|_, args| {
            if let Some(args) = args {
                let mut kind = COREWEBVIEW2_PERMISSION_KIND::default();
                args.PermissionKind(&mut kind)?;
                if kind == COREWEBVIEW2_PERMISSION_KIND_MICROPHONE {
                    args.SetState(COREWEBVIEW2_PERMISSION_STATE_ALLOW)?;
                }
            }
            Ok(())
        }));
        let mut token = Default::default();
        let _ = core.add_PermissionRequested(&handler, &mut token);
    });
}

// ---------------------------------------------------------------- backend
fn backend_listening() -> bool {
    let addr: SocketAddr = BACKEND_ADDR.parse().expect("valid address");
    TcpStream::connect_timeout(&addr, Duration::from_millis(300)).is_ok()
}

fn backend_dir() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("NOVA_BACKEND_DIR") {
        return Some(PathBuf::from(dir));
    }
    // Dev builds run from the repo: frontend/src-tauri -> ../../backend
    let dev = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("backend");
    dev.join("app").is_dir().then_some(dev)
}

pub fn venv_python(dir: &Path) -> Option<PathBuf> {
    let p = if cfg!(windows) {
        dir.join(".venv").join("Scripts").join("python.exe")
    } else {
        dir.join(".venv").join("bin").join("python")
    };
    p.is_file().then_some(p)
}

fn launch_backend(log_dir: Option<PathBuf>) -> Backend {
    if backend_listening() {
        return Backend {
            mode: BackendMode::External,
            child: None,
        };
    }
    let unavailable = Backend {
        mode: BackendMode::Unavailable,
        child: None,
    };
    let Some(dir) = backend_dir() else {
        return unavailable;
    };
    let Some(python) = venv_python(&dir) else {
        return unavailable;
    };

    let mut cmd = Command::new(python);
    cmd.args([
        "-m",
        "uvicorn",
        "app.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
    ])
    .current_dir(&dir)
    .env("PYTHONUTF8", "1")
    .env("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    .stdin(Stdio::null());
    if let Some(log) =
        log_dir.and_then(|d| fs::create_dir_all(&d).ok().map(|_| d.join("backend.log")))
        && let Ok(f) = File::create(&log)
        && let Ok(f2) = f.try_clone()
    {
        cmd.stdout(f).stderr(f2);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    match cmd.spawn() {
        Ok(child) => Backend {
            mode: BackendMode::Launched,
            child: Some(child),
        },
        Err(e) => {
            eprintln!("nova: could not start backend: {e}");
            unavailable
        }
    }
}

fn stop_backend(backend: &mut Backend) {
    if let Some(mut child) = backend.child.take() {
        // On Windows a venv's python.exe is a launcher that spawns the real interpreter: kill the whole tree.
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            let _ = Command::new("taskkill")
                .args(["/PID", &child.id().to_string(), "/T", "/F"])
                .creation_flags(CREATE_NO_WINDOW)
                .status();
        }
        let _ = child.kill();
        let _ = child.wait();
    }
}

// ---------------------------------------------------------------- app
#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        // Must be first: a second launch just focuses the running window.
        // `nova-desktop --quit` asks the running instance to quit cleanly (stopping its backend).
        .plugin(tauri_plugin_single_instance::init(|app, args, _cwd| {
            if wants_quit(&args) {
                app.exit(0);
            } else {
                show_window(app);
            }
        }))
        .plugin(
            tauri_plugin_global_shortcut::Builder::new()
                .with_handler(|app, _shortcut, event| {
                    let phase = match event.state() {
                        ShortcutState::Pressed => "down",
                        ShortcutState::Released => "up",
                    };
                    let _ = app.emit_to("main", "nova://ptt", phase);
                })
                .build(),
        )
        .invoke_handler(tauri::generate_handler![desktop_info, set_status])
        .setup(|app| {
            // Global hotkey: the first candidate no other app owns (Windows allows one owner per combo).
            // None free is not fatal: the mic button and the tray still work.
            let hotkey = hotkey_candidates(std::env::var("NOVA_HOTKEY").ok())
                .into_iter()
                .find(|combo| match Shortcut::from_str(combo) {
                    Ok(sc) => match app.global_shortcut().register(sc) {
                        Ok(()) => true,
                        Err(e) => {
                            eprintln!("nova: hotkey {combo} unavailable: {e}");
                            false
                        }
                    },
                    Err(e) => {
                        eprintln!("nova: bad hotkey {combo:?}: {e}");
                        false
                    }
                });

            #[cfg(windows)]
            if let Some(window) = app.get_webview_window("main") {
                allow_microphone(&window);
            }

            let backend = launch_backend(app.path().app_log_dir().ok());
            app.manage(Desktop {
                hotkey,
                backend: Mutex::new(backend),
            });

            // Tray icon + menu.
            let show = MenuItem::with_id(app, "show", "Show NOVA", true, None::<&str>)?;
            let mic = MenuItem::with_id(app, "mic", "Hands-free mic on / off", true, None::<&str>)?;
            let stop = MenuItem::with_id(app, "stop", "Stop speaking", true, None::<&str>)?;
            let sep = PredefinedMenuItem::separator(app)?;
            let quit = MenuItem::with_id(app, "quit", "Quit NOVA", true, None::<&str>)?;
            let menu = Menu::with_items(app, &[&show, &mic, &stop, &sep, &quit])?;
            let mut tray = TrayIconBuilder::with_id("main")
                .tooltip("NOVA · ready")
                .menu(&menu)
                .show_menu_on_left_click(false)
                .on_menu_event(|app, event| match event.id.as_ref() {
                    "show" => show_window(app),
                    "mic" => {
                        let _ = app.emit_to("main", "nova://toggle-mic", ());
                    }
                    "stop" => {
                        let _ = app.emit_to("main", "nova://interrupt", ());
                    }
                    "quit" => app.exit(0),
                    _ => {}
                })
                .on_tray_icon_event(|tray, event| {
                    if let TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    } = event
                    {
                        toggle_window(tray.app_handle());
                    }
                });
            if let Some(icon) = app.default_window_icon() {
                tray = tray.icon(icon.clone());
            }
            tray.build(app)?;
            Ok(())
        })
        // Closing the window hides it to the tray; the hotkey keeps working. Quit from the tray menu.
        .on_window_event(|window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                api.prevent_close();
                let _ = window.hide();
            }
        })
        .build(tauri::generate_context!())
        .expect("error while building NOVA");

    app.run(|app, event| {
        if let RunEvent::Exit = event
            && let Ok(mut b) = app.state::<Desktop>().backend.lock()
        {
            stop_backend(&mut b);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_hotkey_parses() {
        assert!(Shortcut::from_str(DEFAULT_HOTKEY).is_ok());
        assert!(Shortcut::from_str("Ctrl+Shift+KeyN").is_ok());
        assert!(Shortcut::from_str("NotAKey+++").is_err());
    }

    #[test]
    fn hotkey_candidates_put_the_users_choice_first_and_all_parse() {
        let c = hotkey_candidates(Some("Ctrl+Alt+K".into()));
        assert_eq!(c[0], "Ctrl+Alt+K");
        assert_eq!(c[1], DEFAULT_HOTKEY);
        assert_eq!(hotkey_candidates(Some("  ".into()))[0], DEFAULT_HOTKEY);
        assert_eq!(hotkey_candidates(None).len(), 1 + FALLBACK_HOTKEYS.len());
        for combo in hotkey_candidates(None) {
            assert!(Shortcut::from_str(&combo).is_ok(), "{combo}");
        }
    }

    #[test]
    fn quit_flag() {
        let argv = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(wants_quit(&argv(&["nova-desktop.exe", "--quit"])));
        assert!(!wants_quit(&argv(&["nova-desktop.exe"])));
        assert!(!wants_quit(&argv(&["--quit"]))); // argv[0] is the program, not a flag
    }

    #[test]
    fn status_labels() {
        assert_eq!(status_label("listening"), "listening…");
        assert_eq!(status_label("speaking"), "speaking");
        assert_eq!(status_label("idle"), "ready");
        assert_eq!(status_label("anything else"), "ready");
    }

    #[test]
    fn venv_python_requires_the_interpreter() {
        let dir = std::env::temp_dir().join(format!("nova-venv-test-{}", std::process::id()));
        assert_eq!(venv_python(&dir), None);
        let bin = if cfg!(windows) {
            dir.join(".venv/Scripts")
        } else {
            dir.join(".venv/bin")
        };
        fs::create_dir_all(&bin).unwrap();
        let exe = bin.join(if cfg!(windows) {
            "python.exe"
        } else {
            "python"
        });
        File::create(&exe).unwrap();
        assert_eq!(
            venv_python(&dir).map(|p| p.file_name().unwrap().to_owned()),
            Some(exe.file_name().unwrap().to_owned())
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn backend_mode_serializes_lowercase() {
        assert_eq!(
            serde_json::to_string(&BackendMode::Launched).unwrap(),
            "\"launched\""
        );
        assert_eq!(
            serde_json::to_string(&BackendMode::Unavailable).unwrap(),
            "\"unavailable\""
        );
    }
}
