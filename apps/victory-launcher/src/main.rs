//! VIctory's launcher: a small native window (console, ray tracing, frame
//! generation, game folder) that starts `Play-VIctory.cmd` with those choices
//! as environment variables, then closes. Replaces the former PowerShell
//! launcher. No downloads, no DLL loading.
//!
//! Build: `cargo build --release -p victory-launcher`
//! (gives `target\release\VIctory-Launcher.exe`; `VIctory.cmd` starts it).

#![cfg_attr(windows, windows_subsystem = "windows")]

mod state;

#[cfg(not(windows))]
fn main() {
    eprintln!("VIctory-Launcher is a Windows program.");
    std::process::exit(1);
}

#[cfg(windows)]
fn main() {
    gui::run();
}

#[cfg(windows)]
mod gui {
    use crate::state::{self, State};
    use std::cell::RefCell;
    use std::ffi::{OsStr, c_void};
    use std::os::windows::ffi::{OsStrExt, OsStringExt};
    use std::path::{Path, PathBuf};
    use std::ptr::{null, null_mut};

    use windows_sys::Win32::Foundation::*;
    use windows_sys::Win32::Graphics::Gdi::*;
    use windows_sys::Win32::System::Com::{
        COINIT_APARTMENTTHREADED, CoInitializeEx, CoTaskMemFree,
    };
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::System::Threading::{
        AttachThreadInput, CREATE_NEW_CONSOLE, CreateMutexW, CreateProcessW, GetCurrentThreadId,
        PROCESS_INFORMATION, STARTUPINFOW,
    };
    use windows_sys::Win32::UI::Controls::BST_CHECKED;
    use windows_sys::Win32::UI::HiDpi::{
        AdjustWindowRectExForDpi, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, GetDpiForWindow,
        SetProcessDpiAwarenessContext,
    };
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{EnableWindow, GetFocus, SetFocus};
    use windows_sys::Win32::UI::Shell::{
        BFFM_INITIALIZED, BFFM_SETSELECTIONW, BIF_NEWDIALOGSTYLE, BIF_RETURNONLYFSDIRS,
        BROWSEINFOW, SHBrowseForFolderW, SHGetPathFromIDListW,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::*;

    const CLASS: &str = "VIctoryLauncherWindow";
    const TITLE: &str = "VIctory";
    const MUTEX: &str = "Local\\VIctory-Launcher-SingleInstance";
    const CLIENT_W: i32 = 420;
    const CLIENT_H: i32 = 480;

    // IDOK / IDCANCEL come from IsDialogMessage (Enter, Esc).
    const ID_PLAY: i32 = IDOK;
    const ID_TITLE: i32 = 100;
    const ID_LBL_CONSOLE: i32 = 101;
    const ID_CON_S: i32 = 102;
    const ID_CON_X: i32 = 103;
    const ID_LBL_RT: i32 = 104;
    const ID_RT_NO: i32 = 105;
    const ID_RT_YES: i32 = 106;
    const ID_RT_NOTE: i32 = 107;
    const ID_LBL_FG: i32 = 108;
    const ID_FG_NO: i32 = 109;
    const ID_FG_YES: i32 = 110;
    const ID_FG_NOTE: i32 = 111;
    const ID_LBL_GAME: i32 = 112;
    const ID_GAME_PATH: i32 = 113;
    const ID_GAME_STATUS: i32 = 114;
    const ID_CHOOSE: i32 = 115;
    const ID_LBL_FSR: i32 = 116;
    const ID_FSR: i32 = 117;
    const ID_FSR_NOTE: i32 = 118;
    const ID_LBL_SHARP: i32 = 119;
    const ID_SHARP: i32 = 120;
    const ID_LBL_RES: i32 = 121;
    const ID_RES: i32 = 122;
    const ID_RES_NOTE: i32 = 123;
    const ID_LBL_KBM: i32 = 124;
    const ID_KBM_NO: i32 = 125;
    const ID_KBM_YES: i32 = 126;

    #[derive(Clone, Copy)]
    enum Font {
        Title,
        Normal,
        Bold,
        Small,
        Big,
    }

    struct Spec {
        id: i32,
        class: &'static str,
        text: &'static str,
        style: u32,
        rect: (i32, i32, i32, i32),
        font: Font,
    }

    const SS_NOPREFIX_: u32 = 0x80;
    const SS_PATHELLIPSIS_: u32 = 0x8000;
    const CBS_DROPDOWNLIST_: u32 = 0x0003;
    const RADIO: u32 = BS_AUTORADIOBUTTON as u32;
    const GROUP_FIRST: u32 = WS_GROUP | WS_TABSTOP;

    #[rustfmt::skip]
    const SPECS: &[Spec] = &[
        Spec { id: ID_TITLE, class: "STATIC", text: "VIctory", style: SS_NOPREFIX_, rect: (20, 8, 380, 44), font: Font::Title },
        Spec { id: ID_LBL_CONSOLE, class: "STATIC", text: "Console", style: WS_GROUP, rect: (20, 63, 145, 22), font: Font::Bold },
        Spec { id: ID_CON_S, class: "BUTTON", text: "Xbox Series S", style: RADIO | GROUP_FIRST, rect: (170, 60, 118, 26), font: Font::Normal },
        Spec { id: ID_CON_X, class: "BUTTON", text: "Xbox Series X", style: RADIO, rect: (292, 60, 118, 26), font: Font::Normal },
        Spec { id: ID_LBL_RT, class: "STATIC", text: "Ray tracing", style: WS_GROUP, rect: (20, 101, 145, 22), font: Font::Bold },
        Spec { id: ID_RT_NO, class: "BUTTON", text: "Off", style: RADIO | GROUP_FIRST, rect: (170, 98, 118, 26), font: Font::Normal },
        Spec { id: ID_RT_YES, class: "BUTTON", text: "On", style: RADIO, rect: (292, 98, 118, 26), font: Font::Normal },
        Spec { id: ID_RT_NOTE, class: "STATIC", text: "On: better lighting, slower", style: WS_GROUP, rect: (170, 124, 240, 18), font: Font::Small },
        Spec { id: ID_LBL_FG, class: "STATIC", text: "Frame generation", style: WS_GROUP, rect: (20, 155, 145, 22), font: Font::Bold },
        Spec { id: ID_FG_NO, class: "BUTTON", text: "Off", style: RADIO | GROUP_FIRST, rect: (170, 152, 118, 26), font: Font::Normal },
        Spec { id: ID_FG_YES, class: "BUTTON", text: "On", style: RADIO, rect: (292, 152, 118, 26), font: Font::Normal },
        Spec { id: ID_FG_NOTE, class: "STATIC", text: "", style: WS_GROUP | SS_NOPREFIX_, rect: (170, 178, 240, 18), font: Font::Small },
        Spec { id: ID_LBL_FSR, class: "STATIC", text: "FSR 4", style: WS_GROUP, rect: (20, 205, 145, 22), font: Font::Bold },
        Spec { id: ID_FSR, class: "COMBOBOX", text: "", style: CBS_DROPDOWNLIST_ | WS_VSCROLL | GROUP_FIRST, rect: (170, 202, 240, 200), font: Font::Normal },
        Spec { id: ID_FSR_NOTE, class: "STATIC", text: "", style: WS_GROUP | SS_NOPREFIX_, rect: (170, 228, 240, 18), font: Font::Small },
        Spec { id: ID_LBL_SHARP, class: "STATIC", text: "FSR sharpness", style: WS_GROUP, rect: (20, 253, 145, 22), font: Font::Bold },
        Spec { id: ID_SHARP, class: "COMBOBOX", text: "", style: CBS_DROPDOWNLIST_ | WS_VSCROLL | GROUP_FIRST, rect: (170, 250, 240, 200), font: Font::Normal },
        Spec { id: ID_LBL_RES, class: "STATIC", text: "Resolution", style: WS_GROUP, rect: (20, 289, 145, 22), font: Font::Bold },
        Spec { id: ID_RES, class: "COMBOBOX", text: "", style: CBS_DROPDOWNLIST_ | WS_VSCROLL | GROUP_FIRST, rect: (170, 286, 240, 200), font: Font::Normal },
        Spec { id: ID_RES_NOTE, class: "STATIC", text: "", style: WS_GROUP | SS_NOPREFIX_, rect: (170, 312, 240, 18), font: Font::Small },
        Spec { id: ID_LBL_KBM, class: "STATIC", text: "Keyboard and mouse", style: WS_GROUP, rect: (20, 337, 145, 22), font: Font::Bold },
        Spec { id: ID_KBM_NO, class: "BUTTON", text: "Off", style: RADIO | GROUP_FIRST, rect: (170, 334, 118, 26), font: Font::Normal },
        Spec { id: ID_KBM_YES, class: "BUTTON", text: "On", style: RADIO, rect: (292, 334, 118, 26), font: Font::Normal },
        Spec { id: ID_LBL_GAME, class: "STATIC", text: "Game folder", style: WS_GROUP, rect: (20, 370, 145, 22), font: Font::Bold },
        Spec { id: ID_CHOOSE, class: "BUTTON", text: "Browse…", style: BS_PUSHBUTTON as u32 | GROUP_FIRST, rect: (310, 365, 90, 28), font: Font::Normal },
        Spec { id: ID_GAME_PATH, class: "STATIC", text: "", style: WS_GROUP | SS_NOPREFIX_ | SS_PATHELLIPSIS_, rect: (20, 396, 380, 18), font: Font::Small },
        Spec { id: ID_GAME_STATUS, class: "STATIC", text: "", style: SS_NOPREFIX_, rect: (20, 413, 380, 18), font: Font::Small },
        Spec { id: ID_PLAY, class: "BUTTON", text: "Play", style: BS_DEFPUSHBUTTON as u32 | GROUP_FIRST, rect: (20, 436, 380, 36), font: Font::Big },
    ];

    struct App {
        repo: PathBuf,
        state: State,
        ffx_ok: bool,
        fsr_ok: bool,
        game_found: bool,
        fonts: Vec<HFONT>,
        saved_focus: HWND,
    }

    thread_local! {
        static APP: RefCell<Option<App>> = const { RefCell::new(None) };
    }

    fn with_app<R>(f: impl FnOnce(&mut App) -> R) -> Option<R> {
        APP.with(|a| a.try_borrow_mut().ok().and_then(|mut a| a.as_mut().map(f)))
    }

    fn wide(s: impl AsRef<OsStr>) -> Vec<u16> {
        s.as_ref().encode_wide().chain(Some(0)).collect()
    }

    fn message(owner: HWND, text: &str, flags: u32) -> i32 {
        let (t, c) = (wide(text), wide(TITLE));
        unsafe { MessageBoxW(owner, t.as_ptr(), c.as_ptr(), flags | MB_SETFOREGROUND) }
    }

    fn error(owner: HWND, text: &str) {
        message(owner, text, MB_OK | MB_ICONERROR);
    }

    fn state_path() -> Option<PathBuf> {
        std::env::var_os("LOCALAPPDATA")
            .map(|d| PathBuf::from(d).join("VIctory").join("launcher.json"))
    }

    fn load_state() -> State {
        state_path()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .map(|t| State::parse(&t))
            .unwrap_or_default()
    }

    fn save_state(state: &State) {
        if let Some(p) = state_path() {
            if let Some(dir) = p.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            let _ = std::fs::write(p, state.to_json());
        }
    }

    fn display_path(p: &Path) -> PathBuf {
        std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf())
    }

    fn current_game_dir(app: &App) -> PathBuf {
        let env = std::env::var("VICTORY_GAME_DIR").ok();
        state::game_dir(&app.state, env.as_deref(), &app.repo)
    }

    fn ctrl(hwnd: HWND, id: i32) -> HWND {
        unsafe { GetDlgItem(hwnd, id) }
    }

    fn set_text(hwnd: HWND, id: i32, text: &str) {
        let w = wide(text);
        unsafe { SetWindowTextW(ctrl(hwnd, id), w.as_ptr()) };
    }

    fn checked(hwnd: HWND, id: i32) -> bool {
        unsafe { SendMessageW(ctrl(hwnd, id), BM_GETCHECK, 0, 0) as u32 == BST_CHECKED }
    }

    fn check(hwnd: HWND, id: i32) {
        unsafe { SendMessageW(ctrl(hwnd, id), BM_SETCHECK, BST_CHECKED as usize, 0) };
    }

    pub fn run() {
        unsafe {
            SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        }

        // Single instance: a second launch brings the first window forward.
        let mutex_name = wide(MUTEX);
        let mutex = unsafe { CreateMutexW(null(), 0, mutex_name.as_ptr()) };
        if !mutex.is_null() && unsafe { GetLastError() } == ERROR_ALREADY_EXISTS {
            let class = wide(CLASS);
            for _ in 0..20 {
                let other = unsafe { FindWindowW(class.as_ptr(), null()) };
                if !other.is_null() {
                    bring_to_front(other);
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
            return;
        }

        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf));
        let Some(repo) = exe_dir.as_deref().and_then(state::find_repo) else {
            error(
                null_mut(),
                &format!(
                    "{} not found next to the launcher or in its parent folders:\n{}\n\nPut VIctory-Launcher.exe in the VIctory folder.",
                    state::PLAY_SCRIPT,
                    exe_dir.map(|d| d.display().to_string()).unwrap_or_default()
                ),
            );
            return;
        };

        unsafe { CoInitializeEx(null(), COINIT_APARTMENTTHREADED as u32) };

        let mut st = load_state();
        let ffx_ok = repo
            .join("fidelityfx")
            .join(state::FFX_FRAMEGEN_DLL)
            .is_file();
        if !ffx_ok {
            st.frame_gen = false;
        }
        let fsr_ok = repo
            .join("fidelityfx")
            .join(state::FFX_UPSCALER_DLL)
            .is_file();

        let hwnd = match create_window() {
            Ok(h) => h,
            Err(e) => {
                error(
                    null_mut(),
                    &format!("Could not create the launcher window:\n{e}"),
                );
                return;
            }
        };

        APP.with(|a| {
            *a.borrow_mut() = Some(App {
                repo,
                state: st.clone(),
                ffx_ok,
                fsr_ok,
                game_found: false,
                fonts: Vec::new(),
                saved_focus: null_mut(),
            })
        });

        let hinst = unsafe { GetModuleHandleW(null()) };
        for s in SPECS {
            let (class, text) = (wide(s.class), wide(s.text));
            let c = unsafe {
                CreateWindowExW(
                    0,
                    class.as_ptr(),
                    text.as_ptr(),
                    WS_CHILD | WS_VISIBLE | s.style,
                    0,
                    0,
                    10,
                    10,
                    hwnd,
                    s.id as usize as HMENU,
                    hinst,
                    null(),
                )
            };
            if c.is_null() {
                error(hwnd, "Could not create the launcher controls.");
                return;
            }
        }

        // Initial state.
        check(hwnd, if st.series_x() { ID_CON_X } else { ID_CON_S });
        check(hwnd, if st.ray_tracing { ID_RT_YES } else { ID_RT_NO });
        check(hwnd, if st.frame_gen { ID_FG_YES } else { ID_FG_NO });
        check(hwnd, if st.kbm { ID_KBM_YES } else { ID_KBM_NO });
        if ffx_ok {
            set_text(hwnd, ID_FG_NOTE, "FidelityFX DLLs found");
        } else {
            set_text(
                hwnd,
                ID_FG_NOTE,
                "Unavailable: DLL missing from fidelityfx\\",
            );
            unsafe { EnableWindow(ctrl(hwnd, ID_FG_YES), 0) };
        }
        let combo = ctrl(hwnd, ID_FSR);
        for (_, label) in state::FSR_CHOICES {
            let w = wide(label);
            unsafe { SendMessageW(combo, CB_ADDSTRING, 0, w.as_ptr() as LPARAM) };
        }
        let index = if fsr_ok { st.fsr_index() } else { 0 };
        unsafe { SendMessageW(combo, CB_SETCURSEL, index, 0) };
        let fill = |id: i32, labels: &[&str], index: usize| {
            let combo = ctrl(hwnd, id);
            for label in labels {
                let w = wide(label);
                unsafe { SendMessageW(combo, CB_ADDSTRING, 0, w.as_ptr() as LPARAM) };
            }
            unsafe { SendMessageW(combo, CB_SETCURSEL, index, 0) };
        };
        let sharp_labels: Vec<&str> = state::SHARPNESS_CHOICES.iter().map(|(_, l)| *l).collect();
        fill(ID_SHARP, &sharp_labels, st.sharpness_index());
        let (sw, sh) = screen_size();
        let (aw, ah) = state::output_for_screen(sw, sh);
        let auto_label = format!("Auto (screen: {aw} x {ah})");
        let mut res_labels: Vec<&str> = state::RESOLUTION_CHOICES.iter().map(|(_, l)| *l).collect();
        res_labels[0] = &auto_label;
        fill(ID_RES, &res_labels, st.resolution_index());
        update_fsr_line(hwnd);
        update_game_line(hwnd);

        place_window(hwnd);

        unsafe {
            ShowWindow(hwnd, SW_SHOWNORMAL);
            UpdateWindow(hwnd);
            SetFocus(ctrl(hwnd, ID_PLAY));
        }
        bring_to_front(hwnd);

        let mut msg: MSG = unsafe { std::mem::zeroed() };
        loop {
            let r = unsafe { GetMessageW(&mut msg, null_mut(), 0, 0) };
            if r == 0 || r == -1 {
                break;
            }
            unsafe {
                if IsDialogMessageW(hwnd, &msg) == 0 {
                    TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
            }
        }
        unsafe { CloseHandle(mutex) };
    }

    fn create_window() -> Result<HWND, String> {
        unsafe {
            let hinst = GetModuleHandleW(null());
            let class = wide(CLASS);
            let wc = WNDCLASSEXW {
                cbSize: size_of::<WNDCLASSEXW>() as u32,
                style: CS_HREDRAW | CS_VREDRAW,
                lpfnWndProc: Some(wndproc),
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: hinst,
                hIcon: LoadIconW(null_mut(), IDI_APPLICATION),
                hCursor: LoadCursorW(null_mut(), IDC_ARROW),
                hbrBackground: GetSysColorBrush(COLOR_WINDOW),
                lpszMenuName: null(),
                lpszClassName: class.as_ptr(),
                hIconSm: null_mut(),
            };
            if RegisterClassExW(&wc) == 0 {
                return Err(format!("RegisterClassExW: error {}", GetLastError()));
            }
            let title = wide(TITLE);
            let hwnd = CreateWindowExW(
                WS_EX_CONTROLPARENT,
                class.as_ptr(),
                title.as_ptr(),
                WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX,
                CW_USEDEFAULT,
                CW_USEDEFAULT,
                CLIENT_W,
                CLIENT_H,
                null_mut(),
                null_mut(),
                hinst,
                null(),
            );
            if hwnd.is_null() {
                return Err(format!("CreateWindowExW: error {}", GetLastError()));
            }
            Ok(hwnd)
        }
    }

    fn scale(v: i32, dpi: u32) -> i32 {
        (v as i64 * dpi as i64 / 96) as i32
    }

    fn make_font(face: &str, points_x10: i32, weight: i32, dpi: u32) -> HFONT {
        let face = wide(face);
        let height = -((points_x10 as i64 * dpi as i64) / 720) as i32;
        unsafe {
            CreateFontW(
                height,
                0,
                0,
                0,
                weight,
                0,
                0,
                0,
                DEFAULT_CHARSET as u32,
                OUT_DEFAULT_PRECIS as u32,
                CLIP_DEFAULT_PRECIS as u32,
                CLEARTYPE_QUALITY as u32,
                (DEFAULT_PITCH as u32) | (FF_DONTCARE as u32),
                face.as_ptr(),
            )
        }
    }

    /// Fonts and control positions for `dpi` (on start and on WM_DPICHANGED).
    fn layout(hwnd: HWND, dpi: u32) {
        let fonts = vec![
            make_font("Segoe UI Light", 200, 300, dpi),
            make_font("Segoe UI", 90, 400, dpi),
            make_font("Segoe UI Semibold", 90, 600, dpi),
            make_font("Segoe UI", 80, 400, dpi),
            make_font("Segoe UI Semibold", 120, 600, dpi),
        ];
        for s in SPECS {
            let c = ctrl(hwnd, s.id);
            let (x, y, w, h) = s.rect;
            unsafe {
                SetWindowPos(
                    c,
                    null_mut(),
                    scale(x, dpi),
                    scale(y, dpi),
                    scale(w, dpi),
                    scale(h, dpi),
                    SWP_NOZORDER | SWP_NOACTIVATE,
                );
                SendMessageW(c, WM_SETFONT, fonts[s.font as usize] as usize, 1);
            }
        }
        let old = with_app(|a| std::mem::replace(&mut a.fonts, fonts)).unwrap_or_default();
        for f in old {
            unsafe { DeleteObject(f as HGDIOBJ) };
        }
    }

    fn window_size(dpi: u32) -> (i32, i32) {
        let mut r = RECT {
            left: 0,
            top: 0,
            right: scale(CLIENT_W, dpi),
            bottom: scale(CLIENT_H, dpi),
        };
        unsafe {
            AdjustWindowRectExForDpi(
                &mut r,
                WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX,
                0,
                WS_EX_CONTROLPARENT,
                dpi,
            )
        };
        (r.right - r.left, r.bottom - r.top)
    }

    /// Centred on the work area of the monitor under the mouse.
    fn place_window(hwnd: HWND) {
        unsafe {
            let mut pt = POINT { x: 0, y: 0 };
            GetCursorPos(&mut pt);
            let mon = MonitorFromPoint(pt, MONITOR_DEFAULTTOPRIMARY);
            let mut mi: MONITORINFO = std::mem::zeroed();
            mi.cbSize = size_of::<MONITORINFO>() as u32;
            GetMonitorInfoW(mon, &mut mi);
            let wa = mi.rcWork;
            // Size for the target monitor's DPI: move there first so the
            // window takes that DPI, then size and centre.
            SetWindowPos(
                hwnd,
                null_mut(),
                wa.left,
                wa.top,
                0,
                0,
                SWP_NOZORDER | SWP_NOACTIVATE | SWP_NOSIZE,
            );
            let dpi = GetDpiForWindow(hwnd).max(96);
            layout(hwnd, dpi);
            let (w, h) = window_size(dpi);
            let x = wa.left + ((wa.right - wa.left) - w) / 2;
            let y = wa.top + ((wa.bottom - wa.top) - h) / 2;
            SetWindowPos(hwnd, null_mut(), x, y, w, h, SWP_NOZORDER | SWP_NOACTIVATE);
        }
    }

    fn bring_to_front(hwnd: HWND) {
        unsafe {
            if IsIconic(hwnd) != 0 {
                ShowWindow(hwnd, SW_RESTORE);
            } else {
                ShowWindow(hwnd, SW_SHOW);
            }
            if SetForegroundWindow(hwnd) != 0 && GetForegroundWindow() == hwnd {
                return;
            }
            // Started from a console or Explorer that kept the foreground:
            // borrow its input queue for the switch.
            let fg = GetForegroundWindow();
            let fg_thread = if fg.is_null() {
                0
            } else {
                GetWindowThreadProcessId(fg, null_mut())
            };
            let me = GetCurrentThreadId();
            let attached =
                fg_thread != 0 && fg_thread != me && AttachThreadInput(me, fg_thread, 1) != 0;
            SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE);
            SetWindowPos(hwnd, HWND_NOTOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE);
            BringWindowToTop(hwnd);
            SetForegroundWindow(hwnd);
            if attached {
                AttachThreadInput(me, fg_thread, 0);
            }
        }
    }

    /// FSR 4 needs the Series X profile and AMD's upscaler DLL.
    /// The primary screen's size in pixels (the game opens there).
    fn screen_size() -> (u32, u32) {
        unsafe {
            let mon = MonitorFromPoint(POINT { x: 0, y: 0 }, MONITOR_DEFAULTTOPRIMARY);
            let mut mi: MONITORINFO = std::mem::zeroed();
            mi.cbSize = size_of::<MONITORINFO>() as u32;
            if GetMonitorInfoW(mon, &mut mi) == 0 {
                return (1920, 1080);
            }
            let r = mi.rcMonitor;
            ((r.right - r.left).max(0) as u32, (r.bottom - r.top).max(0) as u32)
        }
    }

    /// The output size the game gets: `VICTORY_OUTPUT` if set, else the
    /// title's mode that fits the screen.
    fn output_size(hwnd: HWND) -> (u32, u32) {
        if let Some(size) = std::env::var("VICTORY_OUTPUT").ok().and_then(|v| state::parse_size(&v)) {
            return size;
        }
        if let Some(size) = state::RESOLUTION_CHOICES
            .get(selected(hwnd, ID_RES))
            .and_then(|(v, _)| state::parse_size(v))
        {
            return size;
        }
        let (w, h) = screen_size();
        state::output_for_screen(w, h)
    }

    /// The index chosen in a list (0 if none).
    fn selected(hwnd: HWND, id: i32) -> usize {
        let i = unsafe { SendMessageW(ctrl(hwnd, id), CB_GETCURSEL, 0, 0) };
        usize::try_from(i).unwrap_or(0)
    }

    fn update_fsr_line(hwnd: HWND) {
        let fsr_ok = with_app(|a| a.fsr_ok).unwrap_or(false);
        let series_x = checked(hwnd, ID_CON_X);
        unsafe { EnableWindow(ctrl(hwnd, ID_FSR), (fsr_ok && series_x) as i32) };
        let fsr_chosen = fsr_ok && series_x && selected(hwnd, ID_FSR) != 0;
        unsafe { EnableWindow(ctrl(hwnd, ID_SHARP), fsr_chosen as i32) };
        let (w, h) = output_size(hwnd);
        let (sw, sh) = screen_size();
        set_text(
            hwnd,
            ID_RES_NOTE,
            &if w > sw || h > sh {
                format!("Above the screen ({sw}x{sh}): sharper, slower")
            } else if !fsr_chosen {
                let scale = state::own_render_scale(h);
                let (rw, rh) = ((w as f32 * scale) as u32, (h as f32 * scale) as u32);
                format!("Renders at {rw}x{rh}")
            } else {
                "Render size set by the FSR level".to_string()
            },
        );
        set_text(
            hwnd,
            ID_FSR_NOTE,
            &if !fsr_ok {
                "Unavailable: DLL missing from fidelityfx\\".to_string()
            } else if !series_x {
                "Xbox Series X only".to_string()
            } else {
                let (w, h) = output_size(hwnd);
                format!("Output {w}x{h}, rendered lower")
            },
        );
        unsafe { InvalidateRect(hwnd, null(), 1) };
    }

    fn update_game_line(hwnd: HWND) {
        let Some((dir, found)) = with_app(|a| {
            let dir = current_game_dir(a);
            a.game_found = state::has_game(&dir);
            (dir, a.game_found)
        }) else {
            return;
        };
        set_text(
            hwnd,
            ID_GAME_PATH,
            &display_path(&dir).display().to_string(),
        );
        set_text(
            hwnd,
            ID_GAME_STATUS,
            if found {
                "game_scarlett_master.exe found"
            } else {
                "game_scarlett_master.exe not found: choose the folder of your copy"
            },
        );
        unsafe { InvalidateRect(hwnd, null(), 1) };
    }

    unsafe extern "system" fn browse_callback(
        hwnd: HWND,
        msg: u32,
        _lp: LPARAM,
        data: LPARAM,
    ) -> i32 {
        if msg == BFFM_INITIALIZED && data != 0 {
            unsafe { SendMessageW(hwnd, BFFM_SETSELECTIONW, 1, data) };
        }
        0
    }

    /// Folder picker; true when a folder holding the game was chosen and saved.
    fn choose_game_dir(hwnd: HWND) -> bool {
        let Some(current) = with_app(|a| display_path(&current_game_dir(a))) else {
            return false;
        };
        let initial = if current.is_dir() {
            wide(&current)
        } else {
            vec![0]
        };
        let prompt = wide(
            "Choose the folder of your copy of the game (the one with game_scarlett_master.exe).",
        );
        let bi = BROWSEINFOW {
            hwndOwner: hwnd,
            pidlRoot: null_mut(),
            pszDisplayName: null_mut(),
            lpszTitle: prompt.as_ptr(),
            ulFlags: BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE,
            lpfn: Some(browse_callback),
            lParam: if initial.len() > 1 {
                initial.as_ptr() as LPARAM
            } else {
                0
            },
            iImage: 0,
        };
        let pidl = unsafe { SHBrowseForFolderW(&bi) };
        if pidl.is_null() {
            return false;
        }
        let mut buf = vec![0u16; 32768];
        let ok = unsafe { SHGetPathFromIDListW(pidl, buf.as_mut_ptr()) } != 0;
        unsafe { CoTaskMemFree(pidl as *const c_void) };
        if !ok {
            error(hwnd, "This is not a folder on a disk.");
            return false;
        }
        let len = buf.iter().position(|&c| c == 0).unwrap_or(0);
        let chosen = PathBuf::from(std::ffi::OsString::from_wide(&buf[..len]));
        if !state::has_game(&chosen) {
            message(
                hwnd,
                &format!(
                    "This folder has no game_scarlett_master.exe:\n{}",
                    chosen.display()
                ),
                MB_OK | MB_ICONWARNING,
            );
            return false;
        }
        with_app(|a| {
            a.state.game_dir = chosen.display().to_string();
            save_state(&a.state);
        });
        update_game_line(hwnd);
        true
    }

    fn play(hwnd: HWND) {
        let Some((repo, ffx_ok, found)) = with_app(|a| (a.repo.clone(), a.ffx_ok, a.game_found))
        else {
            return;
        };
        let play = repo.join(state::PLAY_SCRIPT);
        if !play.is_file() {
            error(
                hwnd,
                &format!("Play-VIctory.cmd not found:\n{}", play.display()),
            );
            return;
        }
        if !found {
            let dir = with_app(|a| display_path(&current_game_dir(a))).unwrap_or_default();
            let answer = message(
                hwnd,
                &format!(
                    "The game folder was not found:\n{}\n\nIt must contain game_scarlett_master.exe (your own copy). Choose it now?",
                    dir.display()
                ),
                MB_YESNO | MB_ICONWARNING,
            );
            if answer != IDYES || !choose_game_dir(hwnd) {
                return;
            }
        }

        let series_x = checked(hwnd, ID_CON_X);
        let rt = checked(hwnd, ID_RT_YES);
        let fg = checked(hwnd, ID_FG_YES) && ffx_ok;
        let kbm = checked(hwnd, ID_KBM_YES);
        let fsr_index = unsafe { SendMessageW(ctrl(hwnd, ID_FSR), CB_GETCURSEL, 0, 0) };
        let fsr = state::FSR_CHOICES
            .get(usize::try_from(fsr_index).unwrap_or(0))
            .map_or("off", |(v, _)| *v);
        let sharpness = state::SHARPNESS_CHOICES[selected(hwnd, ID_SHARP).min(state::SHARPNESS_CHOICES.len() - 1)].0;
        let resolution = state::RESOLUTION_CHOICES[selected(hwnd, ID_RES).min(state::RESOLUTION_CHOICES.len() - 1)].0;
        let output = output_size(hwnd);
        let Some(st) = with_app(|a| {
            a.state.console = if series_x { "series-x" } else { "series-s" }.into();
            a.state.ray_tracing = rt;
            a.state.frame_gen = fg;
            a.state.fsr = fsr.into();
            a.state.sharpness = sharpness.into();
            a.state.resolution = resolution.into();
            a.state.kbm = kbm;
            save_state(&a.state);
            a.state.clone()
        }) else {
            return;
        };

        // SAFETY: the launcher is single-threaded; the variables are read by
        // the child through CreateProcessW's inherited environment.
        unsafe {
            std::env::set_var("VICTORY_CONSOLE", &st.console);
            if !st.game_dir.is_empty() {
                std::env::set_var("VICTORY_GAME_DIR", &st.game_dir);
            }
            // The ray-tracing structure builder; without it the ray passes are
            // skipped and VICTORY_AMBIENT (Play-VIctory.cmd) stands in.
            std::env::set_var(
                "VICTORY_BVH_BUILDER",
                if st.ray_tracing { "1" } else { "0" },
            );
            // FSR 4 (VICTORY_FSR_4K): Series X and AMD's upscaler DLL; the
            // title's own upscaler otherwise.
            let fsr_on = st.fsr != "off" && st.series_x() && with_app(|a| a.fsr_ok).unwrap_or(false);
            // (Off is said as 0: Play-VIctory.cmd's default is performance.)
            std::env::set_var("VICTORY_FSR_4K", if fsr_on { st.fsr.as_str() } else { "0" });
            // The output follows the screen (VICTORY_OUTPUT, unless set
            // already); without FSR the title's own upscaler renders native
            // up to 1440 lines (VICTORY_RENDER_SCALE, unless set already).
            // Keyboard and mouse as a pad (eikkapine/victory-amd's controls:
            // a click in the window locks the mouse, F toggles vehicle keys).
            if st.kbm {
                std::env::set_var("VICTORY_KBM_PC", "1");
            } else {
                std::env::remove_var("VICTORY_KBM_PC");
            }
            if fsr_on && st.sharpness != "game" {
                std::env::set_var("VICTORY_FSR_SHARPNESS", &st.sharpness);
            } else {
                std::env::remove_var("VICTORY_FSR_SHARPNESS");
            }
            if std::env::var_os("VICTORY_OUTPUT").is_none() {
                let (w, h) = output;
                std::env::set_var("VICTORY_OUTPUT", format!("{w}x{h}"));
                // Not on a Series S: the render scale patch is the Series X one, and
                // at 1.0 a Series S title stops at its first frames.
                if !fsr_on && st.series_x() && std::env::var_os("VICTORY_RENDER_SCALE").is_none() {
                    std::env::set_var("VICTORY_RENDER_SCALE", format!("{}", state::own_render_scale(h)));
                }
            }
            if fsr_on || st.frame_gen {
                std::env::set_var("VICTORY_FIDELITYFX_DIR", repo.join("fidelityfx"));
            }
            if st.frame_gen {
                std::env::set_var("VICTORY_FSR_FRAMEGEN", "1");
                std::env::set_var("VICTORY_FIDELITYFX_DIR", repo.join("fidelityfx"));
            } else {
                std::env::remove_var("VICTORY_FSR_FRAMEGEN");
            }
        }

        let comspec = std::env::var_os("ComSpec")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("cmd.exe"));
        // The console stays open (pause) if Play-VIctory.cmd fails.
        let mut cmdline = wide(format!(
            "\"{}\" /s /c \"\"{}\" || pause\"",
            comspec.display(),
            play.display()
        ));
        let app_name = wide(&comspec);
        let cwd = wide(&repo);
        let mut si: STARTUPINFOW = unsafe { std::mem::zeroed() };
        si.cb = size_of::<STARTUPINFOW>() as u32;
        let mut pi: PROCESS_INFORMATION = unsafe { std::mem::zeroed() };
        let ok = unsafe {
            CreateProcessW(
                app_name.as_ptr(),
                cmdline.as_mut_ptr(),
                null(),
                null(),
                0,
                CREATE_NEW_CONSOLE,
                null(),
                cwd.as_ptr(),
                &si,
                &mut pi,
            )
        };
        if ok == 0 {
            let e = std::io::Error::last_os_error();
            error(hwnd, &format!("Could not start the game:\n{e}"));
            return;
        }
        unsafe {
            CloseHandle(pi.hThread);
            CloseHandle(pi.hProcess);
            DestroyWindow(hwnd);
        }
    }

    fn rgb(r: u8, g: u8, b: u8) -> COLORREF {
        r as u32 | (g as u32) << 8 | (b as u32) << 16
    }

    unsafe extern "system" fn wndproc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
        match msg {
            WM_COMMAND => {
                let id = (wp & 0xFFFF) as i32;
                let code = ((wp >> 16) & 0xFFFF) as u32;
                match id {
                    ID_PLAY if code == BN_CLICKED => play(hwnd),
                    IDCANCEL => unsafe {
                        DestroyWindow(hwnd);
                    },
                    ID_CON_S | ID_CON_X if code == BN_CLICKED => update_fsr_line(hwnd),
                    ID_FSR | ID_RES if code == CBN_SELCHANGE => update_fsr_line(hwnd),
                    ID_CHOOSE if code == BN_CLICKED => {
                        choose_game_dir(hwnd);
                    }
                    _ => {}
                }
                0
            }
            WM_CTLCOLORSTATIC => {
                let hdc = wp as HDC;
                let id = unsafe { GetDlgCtrlID(lp as HWND) };
                let (ffx_ok, found) =
                    with_app(|a| (a.ffx_ok, a.game_found)).unwrap_or((true, true));
                let warn = rgb(178, 98, 0);
                let color = match id {
                    ID_RT_NOTE => Some(warn),
                    ID_FG_NOTE if !ffx_ok => Some(warn),
                    ID_FSR_NOTE | ID_RES_NOTE => Some(rgb(100, 104, 112)),
                    ID_FG_NOTE | ID_GAME_PATH => Some(rgb(100, 104, 112)),
                    ID_GAME_STATUS if found => Some(rgb(16, 124, 16)),
                    ID_GAME_STATUS => Some(rgb(196, 43, 28)),
                    _ => None,
                };
                unsafe {
                    SetTextColor(hdc, color.unwrap_or_else(|| GetSysColor(COLOR_WINDOWTEXT)));
                    SetBkMode(hdc, TRANSPARENT as _);
                    GetSysColorBrush(COLOR_WINDOW) as LRESULT
                }
            }
            WM_ACTIVATE => {
                if (wp & 0xFFFF) as u32 == WA_INACTIVE {
                    let f = unsafe { GetFocus() };
                    with_app(|a| a.saved_focus = f);
                } else {
                    let f = with_app(|a| a.saved_focus).unwrap_or(null_mut());
                    let target = if f.is_null() { ctrl(hwnd, ID_PLAY) } else { f };
                    unsafe { SetFocus(target) };
                }
                0
            }
            WM_DPICHANGED => {
                let dpi = ((wp >> 16) & 0xFFFF) as u32;
                layout(hwnd, dpi.max(96));
                let r = unsafe { &*(lp as *const RECT) };
                unsafe {
                    SetWindowPos(
                        hwnd,
                        null_mut(),
                        r.left,
                        r.top,
                        r.right - r.left,
                        r.bottom - r.top,
                        SWP_NOZORDER | SWP_NOACTIVATE,
                    )
                };
                0
            }
            WM_DESTROY => {
                let fonts = with_app(|a| std::mem::take(&mut a.fonts)).unwrap_or_default();
                for f in fonts {
                    unsafe { DeleteObject(f as HGDIOBJ) };
                }
                unsafe { PostQuitMessage(0) };
                0
            }
            _ => unsafe { DefWindowProcW(hwnd, msg, wp, lp) },
        }
    }
}
