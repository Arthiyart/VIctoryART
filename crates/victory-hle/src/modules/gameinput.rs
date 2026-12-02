//! `gameinput.dll`: input devices from the host. Gamepads come from XInput
//! (host slots 0-3); while none is connected, the keyboard drives one
//! stand-in gamepad (`FALLBACK_BUTTONS`). The keyboard is a device of its own
//! too. With `VICTORY_GAMEPAD_MOUSE=1` a focused window also has a mouse. A
//! poll thread turns host state into readings (a new one per change) and runs
//! device callbacks on connect and disconnect.
#![allow(non_snake_case)]
// Title code calls these through the objects, passing pointers the real API
// would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::VecDeque;
use std::ffi::c_void;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicI64, AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, LazyLock, Mutex, MutexGuard, PoisonError};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use super::xasync::{E_INVALIDARG, E_NOTIMPL};
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleExport, HleModule};

/// The documented errors.
pub const DEVICE_DISCONNECTED: HRESULT = 0x838A_0001_u32 as i32;
pub const DEVICE_NOT_FOUND: HRESULT = 0x838A_0002_u32 as i32;
pub const READING_NOT_FOUND: HRESULT = 0x838A_0003_u32 as i32;
pub const REFERENCE_TOO_OLD: HRESULT = 0x838A_0004_u32 as i32;
const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;

/// Input kinds (bits) our devices have.
const KEYBOARD_KIND: u32 = 0x10;
const MOUSE_KIND: u32 = 0x20;
const GAMEPAD_KIND: u32 = 0x4_0000;
/// Device status of a connected device: connected, input enabled.
const STATUS_CONNECTED: u32 = 0x3;
const ASYNC_ENUMERATION: u32 = 1;

/// Gamepad buttons; the title maps each bit to one of its pad buttons.
const MENU: u32 = 0x1;
const VIEW: u32 = 0x2;
const A: u32 = 0x4;
const B: u32 = 0x8;
const X: u32 = 0x10;
const Y: u32 = 0x20;
const UP: u32 = 0x40;
const DOWN: u32 = 0x80;
const LEFT: u32 = 0x100;
const RIGHT: u32 = 0x200;
const LEFT_SHOULDER: u32 = 0x400;
const RIGHT_SHOULDER: u32 = 0x800;
const LEFT_STICK: u32 = 0x1000;
const RIGHT_STICK: u32 = 0x2000;

/// Devices: host pad slots, the keyboard's stand-in pad, keyboard and mouse.
const PADS: usize = 4;
const FALLBACK: usize = PADS;
const KEYBOARD: usize = PADS + 1;
const MOUSE: usize = PADS + 2;
const DEVICES: usize = MOUSE + 1;

/// Readings kept per device for next/previous lookups.
const HISTORY: usize = 256;
const POLL: Duration = Duration::from_millis(8);

/// The keyboard's stand-in gamepad (virtual key, button); README lists it.
/// Sticks: W/A/S/D left, I/J/K/L right; triggers Z and C.
const FALLBACK_BUTTONS: [(u8, u32); 14] = [
    (0x1B, MENU), // Esc
    (0x09, VIEW), // Tab
    (0x0D, A),    // Enter
    (0x08, B),    // Backspace
    (b'X', X),
    (b'Y', Y),
    (0x26, UP), // arrows
    (0x28, DOWN),
    (0x25, LEFT),
    (0x27, RIGHT),
    (b'Q', LEFT_SHOULDER),
    (b'E', RIGHT_SHOULDER),
    (b'F', LEFT_STICK),
    (b'H', RIGHT_STICK),
];

// From eikkapine/victory-amd 803a301c47 (PC keyboard and mouse stand-in pad).
/// PC-style keyboard bindings for the stand-in gamepad (`VICTORY_KBM_PC=1`).
/// Left stick stays W/A/S/D; the right stick is mouse look (a left click in
/// the window, F2 or `` ` `` / `~` turn it on) plus I/J/K/L; the triggers
/// come from the mouse (left RT, right LT). `Host::keys()` reports the
/// left/right modifiers (`0xA0..=0xA5`), never the generic `0x10..=0x12`.
const PC_BUTTONS: [(u8, u32); 26] = [
    (0x1B, MENU),           // Esc: pause (also frees the mouse)
    (b'P', MENU),           // P: pause / map (also frees the mouse)
    (b'V', VIEW),           // V: camera
    (0xA0, A),              // Left Shift: sprint
    (0xA1, A),              // Right Shift: sprint
    (0x0D, A),              // Enter: confirm (menus)
    (0x20, X),              // Space: jump / climb
    (b'X', X),              // X
    (b'R', B),              // R: reload / melee
    (0x08, B),              // Backspace: back (menus)
    (b'F', Y),              // F: enter / exit vehicle
    (0x09, LEFT_SHOULDER),  // Tab: weapon wheel (LB)
    (b'Q', RIGHT_SHOULDER), // Q: cover / handbrake (RB)
    (0xA2, LEFT_STICK),     // Left Ctrl: crouch / horn (L3)
    (0xA3, LEFT_STICK),     // Right Ctrl: crouch / horn (L3)
    (b'C', RIGHT_STICK),    // C: look behind (R3)
    (0x14, RIGHT_STICK),    // Caps Lock: R3
    (b'H', RIGHT_STICK),    // H: R3
    (b'E', RIGHT),          // E: interact (D-pad right)
    (0x27, RIGHT),          // Right arrow
    (0x26, UP),             // Up arrow: phone (D-pad up)
    (b'M', UP),             // M: phone (D-pad up)
    (0x28, DOWN),           // Down arrow: minimap (D-pad down)
    (b'Z', DOWN),           // Z: minimap (D-pad down)
    (0x25, LEFT),           // Left arrow (D-pad left)
    (b'G', LEFT),           // G: D-pad left
];

/// Whether mouse look holds the cursor; `lifecycle` hides the cursor in the
/// client area while it does.
// From eikkapine/victory-amd 803a301c47
static CURSOR_LOCKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// True while mouse look (`VICTORY_KBM_PC=1`) holds the cursor.
pub(crate) fn cursor_locked() -> bool {
    CURSOR_LOCKED.load(Ordering::Relaxed)
}

/// An opt-in flag's value: `1`, `true`, `yes`, `on` (any case, trimmed).
// From eikkapine/victory-amd 803a301c47
fn parse_env_flag(value: &str) -> bool {
    matches!(value.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on")
}

/// PC keyboard and mouse (`VICTORY_KBM_PC=1`, off by default): the
/// keyboard drives the stand-in pad by [`PC_BUTTONS`], the mouse is its right
/// stick (look), triggers (left fire, right aim), R3 (middle) and LB (wheel),
/// and F flips vehicle keys ([`in_car`]). A connected controller still feeds
/// the same pad. Off, the keyboard table is [`FALLBACK_BUTTONS`] as before
/// and the mouse is never moved. It takes the place of the GameInput mouse
/// device (`VICTORY_GAMEPAD_MOUSE`): mouse look recentres the cursor, which
/// that device would read as motion.
// From eikkapine/victory-amd 803a301c47
fn pc_kbm() -> bool {
    static ENABLED: LazyLock<bool> = LazyLock::new(|| {
        let on = std::env::var("VICTORY_KBM_PC").is_ok_and(|v| parse_env_flag(&v));
        if on {
            tracing::info!("PC keyboard and mouse: click in the window for mouse look, F2 or ~ toggles, Esc or P frees the mouse (VICTORY_KBM_PC)");
        }
        on
    });
    *ENABLED
}

/// Mouse-look sensitivity (`VICTORY_MOUSE_SENS`, default `2.0`).
// From eikkapine/victory-amd eb7ca478ec (default 2: players found 1 slow)
#[cfg(windows)]
fn mouse_sens() -> f32 {
    static SENS: LazyLock<f32> = LazyLock::new(|| {
        std::env::var("VICTORY_MOUSE_SENS")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(2.0)
    });
    *SENS
}

/// Mouse look's vertical axis inverted (`VICTORY_MOUSE_INVERT_Y=1`).
// From eikkapine/victory-amd 803a301c47
#[cfg(windows)]
fn mouse_invert_y() -> bool {
    static INVERT: LazyLock<bool> =
        LazyLock::new(|| std::env::var("VICTORY_MOUSE_INVERT_Y").is_ok_and(|v| parse_env_flag(&v)));
    *INVERT
}

/// Mouse motion to right-stick deflection, smoothed: the poll runs at
/// 125 Hz while frames may come at a few per second, and a 45 ms half-life
/// keeps a flick alive until the next frame samples it.
// From eikkapine/victory-amd 803a301c47
#[cfg(any(windows, test))]
#[derive(Default)]
struct MouseLook {
    vx: f32,
    vy: f32,
}

#[cfg(any(windows, test))]
impl MouseLook {
    const BASE_SENS: f32 = 0.022;
    const HALF_LIFE_SECS: f32 = 0.045;
    const DEADZONE: f32 = 0.015;

    fn reset(&mut self) {
        self.vx = 0.0;
        self.vy = 0.0;
    }

    fn step(&mut self, dx: i32, dy: i32, dt: Duration, sens: f32, invert_y: bool) -> (f32, f32) {
        let dt_secs = dt.as_secs_f32().clamp(0.001, 0.25);
        let decay = 0.5_f32.powf(dt_secs / Self::HALF_LIFE_SECS);
        let scale = Self::BASE_SENS * sens;
        let y_sign = if invert_y { 1.0 } else { -1.0 };
        self.vx = (self.vx * decay + dx as f32 * scale).clamp(-1.0, 1.0);
        self.vy = (self.vy * decay + dy as f32 * scale * y_sign).clamp(-1.0, 1.0);
        // Only the residue at rest snaps to zero: a slow 1-pixel move counts.
        if dx == 0 && self.vx.abs() < Self::DEADZONE {
            self.vx = 0.0;
        }
        if dy == 0 && self.vy.abs() < Self::DEADZONE {
            self.vy = 0.0;
        }
        (self.vx, self.vy)
    }
}

/// `[left, right, middle]` mouse buttons taken on a press only: one held on
/// the window's frame or in another program and dragged in fires nothing.
// From eikkapine/victory-amd 803a301c47
#[cfg(any(windows, test))]
#[derive(Default)]
struct MouseButtons {
    seeded: bool,
    prev: [bool; 3],
    captured: [bool; 3],
}

#[cfg(any(windows, test))]
impl MouseButtons {
    fn reset(&mut self) {
        *self = MouseButtons::default();
    }

    fn update(&mut self, down: [bool; 3], eligible: bool) -> [bool; 3] {
        if !self.seeded {
            self.seeded = true;
            self.prev = down;
            self.captured = [false; 3];
            return self.captured;
        }
        for ((&is_down, prev), captured) in down.iter().zip(&mut self.prev).zip(&mut self.captured) {
            if !is_down {
                *captured = false;
            } else if !*prev && eligible {
                *captured = true;
            }
            *prev = is_down;
        }
        self.captured
    }
}

/// A gamepad reading: triggers 0 to 1, sticks -1 to 1 (up positive).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct PadState {
    buttons: u32,
    left_trigger: f32,
    right_trigger: f32,
    left_x: f32,
    left_y: f32,
    right_x: f32,
    right_y: f32,
}

/// One key held down: scan code (0xE0xx when extended), character, key.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct KeyState {
    scan_code: u32,
    code_point: u32,
    virtual_key: u8,
    dead_key: bool,
}

const _: () = assert!(size_of::<KeyState>() == 12 && size_of::<PadState>() == 28);

// The mouse device is ported from github.com/rorodev6/victory-nvidia-megafork, commit 12b1d16d (superboynick), GPL-3.0-or-later.
/// What the mouse says: buttons (left 1, right 2, middle 4) and the motion
/// added up since the device appeared, in pixels. The vertical wheel is the
/// window's `WM_MOUSEWHEEL` turns added up (120 a notch, [`wheel_turned`]).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct MouseState {
    buttons: u32,
    position_x: i64,
    position_y: i64,
    wheel_x: i64,
    wheel_y: i64,
}
const _: () = assert!(size_of::<MouseState>() == 40);

/// Whether the title gets a mouse device, from `VICTORY_GAMEPAD_MOUSE`'s
/// value: off unless it is set to something other than `0` or nothing. With
/// it off no mouse device ever appears and the host cursor is never read,
/// which is what a run with a pad alone or with `VICTORY_AUTO_PRESS` had
/// before.
#[cfg(any(windows, test))]
fn mouse_enabled(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| !v.is_empty() && v != "0")
}

/// The cursor's place to measure from next time, and the motion since the
/// last sample taken with focus. `position` is the cursor in our window
/// (`None` without focus), held to the window's `size`; the first sample
/// after focus comes back moves nothing.
#[cfg(any(windows, test))]
fn mouse_delta(
    previous: Option<(i32, i32)>,
    position: Option<(i32, i32)>,
    size: (i32, i32),
) -> (Option<(i32, i32)>, (i64, i64)) {
    let current = position
        .filter(|_| size.0 > 0 && size.1 > 0)
        .map(|(x, y)| (x.clamp(0, size.0 - 1), y.clamp(0, size.1 - 1)));
    let delta = match (previous, current) {
        (Some((x, y)), Some((nx, ny))) => {
            (i64::from(nx) - i64::from(x), i64::from(ny) - i64::from(y))
        }
        _ => (0, 0),
    };
    (current, delta)
}

/// Host input, or a fake in tests.
trait Source: Send {
    /// The pad in host slot `slot`, `None` when the slot is empty.
    fn pad(&mut self, slot: usize) -> Option<PadState>;
    /// Keys held down; none while the title's window lacks focus.
    fn keys(&mut self) -> Vec<KeyState>;
    /// The mouse, `None` while the title's window lacks focus or the mouse
    /// device is switched off.
    fn mouse(&mut self) -> Option<MouseState> {
        None
    }
    /// Motor speeds: low frequency (left), high frequency (right).
    fn rumble(&mut self, slot: usize, low: u16, high: u16);
    /// The stand-in pad's share from the mouse with `VICTORY_KBM_PC=1`
    /// (look, triggers, R3, wheel). `active` false (a host pad owns a
    /// separate device) lets go of the mouse.
    // From eikkapine/victory-amd 803a301c47
    fn mouse_pad(&mut self, _active: bool) -> PadState {
        PadState::default()
    }
}

fn fallback(keys: &[KeyState]) -> PadState {
    fallback_for(keys, pc_kbm())
}

/// The stand-in pad from the keys held, by [`PC_BUTTONS`] in `pc_mode`
/// (no keyboard triggers: the mouse has them), else [`FALLBACK_BUTTONS`].
// From eikkapine/victory-amd 803a301c47
fn fallback_for(keys: &[KeyState], pc_mode: bool) -> PadState {
    let on = |vk: u8| {
        if keys.iter().any(|k| k.virtual_key == vk) {
            1.0
        } else {
            0.0
        }
    };
    let table: &[(u8, u32)] = if pc_mode { &PC_BUTTONS } else { &FALLBACK_BUTTONS };
    PadState {
        buttons: table
            .iter()
            .filter(|(vk, _)| on(*vk) != 0.0)
            .fold(0, |all, (_, bit)| all | bit),
        left_trigger: if pc_mode { 0.0 } else { on(b'Z') },
        right_trigger: if pc_mode { 0.0 } else { on(b'C') },
        left_x: on(b'D') - on(b'A'),
        left_y: on(b'W') - on(b'S'),
        right_x: on(b'L') - on(b'J'),
        right_y: on(b'I') - on(b'K'),
    }
}

/// Two pads as one: buttons of both, and of each axis and trigger the one
/// pushed further.
fn merged(a: PadState, b: PadState) -> PadState {
    let further = |x: f32, y: f32| if y.abs() > x.abs() { y } else { x };
    PadState {
        buttons: a.buttons | b.buttons,
        left_trigger: further(a.left_trigger, b.left_trigger),
        right_trigger: further(a.right_trigger, b.right_trigger),
        left_x: further(a.left_x, b.left_x),
        left_y: further(a.left_y, b.left_y),
        right_x: further(a.right_x, b.right_x),
        right_y: further(a.right_y, b.right_y),
    }
}

/// Whether the title sees one pad that is always there, fed by the keyboard
/// and by every host pad (on by default; `VICTORY_ONE_PAD=0` shows each host
/// pad as a device of its own, and the stand-in only while there is none).
/// The title keeps to the pad it started with: with the stand-in taken away
/// when a pad was switched on, it showed its controller-disconnected screen
/// until the pad was off again. It also keeps a pad the host lists twice (its
/// own slot and a remapper's) from being two players.
fn one_pad() -> bool {
    std::env::var_os("VICTORY_ONE_PAD").is_none_or(|v| v != "0")
}

/// Buttons pressed for the player at the start of a run, to get through the
/// title's opening screens without a hand on the pad:
/// `VICTORY_AUTO_PRESS=<buttons>[:<every ms>[:<for s>]]`, buttons by name
/// joined with `+` (A, B, X, Y, MENU, VIEW, UP, DOWN, LEFT, RIGHT), e.g.
/// `A` or `A:1500:90`. Each press is held 120 ms, one every 1,500 ms by
/// default, for the first 90 s of input by default. Off when unset.
#[derive(Clone, Copy, Debug, PartialEq)]
struct AutoPress {
    buttons: u32,
    every_ms: u64,
    until_ms: u64,
}

const AUTO_HOLD_MS: u64 = 120;

impl AutoPress {
    fn parse(text: &str) -> Option<AutoPress> {
        let mut parts = text.trim().split(':');
        let buttons = parts.next()?.split('+').try_fold(0, |all, name| {
            let bit = match name.trim().to_ascii_uppercase().as_str() {
                "A" => A,
                "B" => B,
                "X" => X,
                "Y" => Y,
                "MENU" | "START" => MENU,
                "VIEW" | "BACK" => VIEW,
                "UP" => UP,
                "DOWN" => DOWN,
                "LEFT" => LEFT,
                "RIGHT" => RIGHT,
                _ => return None,
            };
            Some(all | bit)
        })?;
        let number = |part: Option<&str>, default: u64| match part {
            None => Some(default),
            Some(p) => p.trim().parse().ok(),
        };
        let every_ms = number(parts.next(), 1500)?.max(AUTO_HOLD_MS * 2);
        let until_ms = number(parts.next(), 90)?.saturating_mul(1000);
        (buttons != 0).then_some(AutoPress { buttons, every_ms, until_ms })
    }

    fn from_env() -> Option<AutoPress> {
        static AUTO: LazyLock<Option<AutoPress>> = LazyLock::new(|| {
            let text = std::env::var("VICTORY_AUTO_PRESS").ok()?;
            let auto = AutoPress::parse(&text);
            match auto {
                Some(a) => tracing::info!(?a, "pressing buttons for the player at the start (VICTORY_AUTO_PRESS)"),
                None => tracing::warn!(text, "VICTORY_AUTO_PRESS not understood: <buttons>[:<every ms>[:<for s>]]"),
            }
            auto
        });
        *AUTO
    }

    /// The buttons held `elapsed_ms` after the start.
    fn held(&self, elapsed_ms: u64) -> u32 {
        if elapsed_ms >= self.until_ms || elapsed_ms % self.every_ms >= AUTO_HOLD_MS {
            0
        } else {
            self.buttons
        }
    }
}

/// The left stick held for the player for a while, for runs without a hand
/// on the pad (the prologue goes on only once the player moves):
/// `VICTORY_AUTO_STICK=<x>,<y>:<from s>[:<for s>[:<every s>]]`, each of -1
/// to 1 (y: 1 forward, -1 back), e.g. `0,-1:150:20`; for 10 s by default.
/// With `every`, a short push (400 ms) every so many seconds of that time
/// instead of a hold, e.g. `0,-1:170:40:3`; a fifth field holds each push
/// that many seconds instead, e.g. `-0.25,0:98:60:15:3` (3 s every 15 s). Off when unset. Buttons of `VICTORY_AUTO_PRESS` are not pressed while it holds.
#[derive(Clone, Copy, Debug, PartialEq)]
struct AutoStick {
    x: f32,
    y: f32,
    from_ms: u64,
    until_ms: u64,
    /// 0: held all the time.
    every_ms: u64,
    /// How long each push of `every` holds.
    push_ms: u64,
}

const STICK_PUSH_MS: u64 = 400;

impl AutoStick {
    fn parse(text: &str) -> Option<AutoStick> {
        let mut parts = text.trim().split(':');
        let (x, y) = parts.next()?.split_once(',')?;
        let axis = |a: &str| a.trim().parse::<f32>().ok().filter(|a| a.is_finite()).map(|a| a.clamp(-1.0, 1.0));
        let (x, y) = (axis(x)?, axis(y)?);
        let from_ms = parts.next()?.trim().parse::<u64>().ok()?.saturating_mul(1000);
        let for_ms = match parts.next() {
            None => 10_000,
            Some(p) => p.trim().parse::<u64>().ok()?.saturating_mul(1000),
        };
        let every_ms = match parts.next() {
            None => 0,
            Some(p) => p.trim().parse::<u64>().ok()?.saturating_mul(1000),
        };
        let push_ms = match parts.next() {
            None => STICK_PUSH_MS,
            Some(p) => (p.trim().parse::<f64>().ok().filter(|p| p.is_finite() && *p > 0.0)? * 1000.0) as u64,
        };
        Some(AutoStick { x, y, from_ms, until_ms: from_ms.saturating_add(for_ms), every_ms, push_ms })
    }

    fn from_env() -> Option<AutoStick> {
        static AUTO: LazyLock<Option<AutoStick>> = LazyLock::new(|| {
            let text = std::env::var("VICTORY_AUTO_STICK").ok()?;
            let auto = AutoStick::parse(&text);
            match auto {
                Some(a) => tracing::info!(?a, "holding the left stick for the player (VICTORY_AUTO_STICK)"),
                None => tracing::warn!(text, "VICTORY_AUTO_STICK not understood: <x>,<y>:<from s>[:<for s>]"),
            }
            auto
        });
        *AUTO
    }

    fn holds(&self, elapsed_ms: u64) -> bool {
        (self.from_ms..self.until_ms).contains(&elapsed_ms)
            && (self.every_ms == 0 || (elapsed_ms - self.from_ms) % self.every_ms < self.push_ms)
    }
}

/// The right trigger held for the player for a while, for driving runs
/// without a hand on the pad: `VICTORY_AUTO_RT=<from s>:<for s>` (ms from the
/// start, as [`AutoStick`]). Off when unset.
fn auto_right_trigger() -> Option<(u64, u64)> {
    static AUTO: LazyLock<Option<(u64, u64)>> = LazyLock::new(|| {
        let text = std::env::var("VICTORY_AUTO_RT").ok()?;
        let (from, len) = text.trim().split_once(':')?;
        let from = from.trim().parse::<u64>().ok()?.saturating_mul(1000);
        let len = len.trim().parse::<u64>().ok()?.saturating_mul(1000);
        tracing::info!(from, len, "holding the right trigger for the player (VICTORY_AUTO_RT)");
        Some((from, from.saturating_add(len)))
    });
    *AUTO
}

/// The right stick (the camera) held for the player for a while, in the
/// format of [`AutoStick`]: `VICTORY_AUTO_LOOK=<x>,<y>:<from s>[:<for s>[:<every s>]]`,
/// e.g. `0.5,0:93:36` turns the view while a walk runs. Off when unset.
fn auto_look() -> Option<AutoStick> {
    static AUTO: LazyLock<Option<AutoStick>> = LazyLock::new(|| {
        let auto = AutoStick::parse(&std::env::var("VICTORY_AUTO_LOOK").ok()?);
        tracing::info!(?auto, "holding the right stick for the player (VICTORY_AUTO_LOOK)");
        auto
    });
    *AUTO
}

/// One press of buttons for the player at a set time, for runs without a hand
/// on the pad (e.g. Y to get out of a car before [`AutoStick`] walks):
/// `VICTORY_AUTO_TAP=<buttons>:<at s>`, buttons named as [`AutoPress`]'s,
/// held 250 ms. Off when unset.
fn auto_tap() -> Option<(u32, u64)> {
    static AUTO: LazyLock<Option<(u32, u64)>> = LazyLock::new(|| {
        let text = std::env::var("VICTORY_AUTO_TAP").ok()?;
        let (names, at) = text.trim().split_once(':')?;
        let buttons = AutoPress::parse(names)?.buttons;
        let at = at.trim().parse::<u64>().ok()?.saturating_mul(1000);
        tracing::info!(buttons, at, "pressing buttons once for the player (VICTORY_AUTO_TAP)");
        Some((buttons, at))
    });
    *AUTO
}

/// The keyboard's stand-in pad with [`AutoPress`] buttons and the
/// [`AutoStick`] added.
fn fallback_now(keys: &[KeyState]) -> PadState {
    let mut pad = fallback(keys);
    let elapsed = START.elapsed().as_millis() as u64;
    if auto_right_trigger().is_some_and(|(from, until)| (from..until).contains(&elapsed)) {
        pad.right_trigger = 1.0;
    }
    if let Some(look) = auto_look().filter(|s| s.holds(elapsed)) {
        pad.right_x = look.x;
        pad.right_y = look.y;
    }
    if let Some((buttons, at)) = auto_tap() {
        if (at..at + 250).contains(&elapsed) {
            pad.buttons |= buttons;
            return pad;
        }
    }
    if let Some(stick) = AutoStick::from_env().filter(|s| s.holds(elapsed)) {
        pad.left_x = stick.x;
        pad.left_y = stick.y;
        return pad;
    }
    if let Some(auto) = AutoPress::from_env().filter(|_| !taped::playing()) {
        pad.buttons |= auto.held(elapsed);
    }
    pad
}

#[cfg(test)]
mod auto_stick_tests {
    use super::AutoStick;

    #[test]
    fn the_stick_is_held_from_a_moment_for_a_while() {
        let s = AutoStick::parse("0,-1:150:20").unwrap();
        assert_eq!((s.x, s.y, s.from_ms, s.until_ms), (0.0, -1.0, 150_000, 170_000));
        assert!(!s.holds(149_999) && s.holds(150_000) && s.holds(169_999) && !s.holds(170_000));
        assert_eq!(AutoStick::parse("2,0.5:3").map(|s| (s.x, s.y, s.until_ms)), Some((1.0, 0.5, 13_000)));
        let p = AutoStick::parse("0,-1:170:40:3").unwrap();
        assert!(p.holds(170_000) && p.holds(170_399) && !p.holds(170_400) && p.holds(173_100) && !p.holds(210_000));
        let l = AutoStick::parse("-0.25,0:98:60:15:3").unwrap();
        assert!(l.holds(98_000) && l.holds(100_999) && !l.holds(101_000) && l.holds(113_500) && !l.holds(158_000));
        assert_eq!(AutoStick::parse("0,-1"), None);
        assert_eq!(AutoStick::parse("up:3"), None);
    }
}

#[repr(C)]
struct Table<const N: usize>([*const (); N]);
// SAFETY: function addresses only.
unsafe impl<const N: usize> Sync for Table<N> {}

/// The input object; one per hub.
#[repr(C)]
pub struct Object {
    vtable: &'static Table<22>,
    hub: *const Hub,
}

#[repr(C)]
pub struct Device {
    vtable: &'static Table<21>,
    hub: *const Hub,
    index: usize,
    info: DeviceInfo,
}

/// What a device says about itself. The title reads `id` (+0x20); the rest
/// follows the public layout and is zero where we have nothing to say.
#[repr(C)]
#[derive(Default)]
#[allow(dead_code)] // read by title code
struct DeviceInfo {
    size: u32,
    vendor: u16,
    product: u16,
    revision: u16,
    interface: u8,
    collection: u8,
    usage: [u16; 2],
    versions: [u16; 8],
    id: [u8; 32],
    root_id: [u8; 32],
    family: i32,
    capabilities: u32,
    supported_input: u32,
    rumble_motors: u32,
    /// Counts and optional detail pointers.
    rest: [u64; 26],
}

const _: () = assert!(std::mem::offset_of!(DeviceInfo, id) == 0x20);

fn kind(index: usize) -> u32 {
    match index {
        KEYBOARD => KEYBOARD_KIND,
        MOUSE => MOUSE_KIND,
        _ => GAMEPAD_KIND,
    }
}

impl Device {
    fn new(index: usize) -> Device {
        let mut id = [0; 32];
        id[..7].copy_from_slice(b"victory");
        id[31] = index as u8 + 1;
        let info = DeviceInfo {
            size: size_of::<DeviceInfo>() as u32,
            id,
            root_id: id,
            supported_input: kind(index),
            // Low and high frequency.
            rumble_motors: if index <= FALLBACK { 0x3 } else { 0 },
            ..Default::default()
        };
        Device {
            vtable: &DEVICE,
            hub: std::ptr::null(),
            index,
            info,
        }
    }

    fn hub(&self) -> &'static Hub {
        // SAFETY: set by `Hub::new`; hubs are never freed.
        unsafe { &*self.hub }
    }
}

#[derive(PartialEq)]
enum Value {
    Pad(PadState),
    Keys(Vec<KeyState>),
    Mouse(MouseState),
}

#[repr(C)]
pub struct Reading {
    vtable: &'static Table<25>,
    refs: AtomicU32,
    device: *const Device,
    sequence: u64,
    timestamp: u64,
    value: Value,
}

impl Reading {
    fn kind(&self) -> u32 {
        match self.value {
            Value::Pad(_) => GAMEPAD_KIND,
            Value::Keys(_) => KEYBOARD_KIND,
            Value::Mouse(_) => MOUSE_KIND,
        }
    }
}

/// A counted reference to a reading.
struct Ref(NonNull<Reading>);

impl Ref {
    fn new(reading: Reading) -> Ref {
        Ref(NonNull::from(Box::leak(Box::new(reading))))
    }

    /// Another reference of ours.
    fn again(&self) -> Ref {
        reading_add_ref(self.0.as_ptr());
        Ref(self.0)
    }

    /// Another reference, for the title.
    fn share(&self) -> *const Reading {
        reading_add_ref(self.0.as_ptr());
        self.0.as_ptr()
    }
}

impl Deref for Ref {
    type Target = Reading;
    fn deref(&self) -> &Reading {
        // SAFETY: we hold a reference, so it is alive.
        unsafe { self.0.as_ref() }
    }
}

impl Drop for Ref {
    fn drop(&mut self) {
        reading_release(self.0.as_ptr());
    }
}

type DeviceCallback = extern "system" fn(u64, *mut c_void, *const Device, u64, u32, u32);

#[derive(Clone, Copy)]
struct Registration {
    token: u64,
    /// One device's address, or 0 for any.
    device: usize,
    kind: u32,
    status: u32,
    context: usize,
    callback: DeviceCallback,
}

impl Registration {
    fn matches(&self, devices: &[Device; DEVICES], index: usize) -> bool {
        kind(index) & self.kind != 0
            && (self.device == 0 || self.device == &devices[index] as *const Device as usize)
    }

    fn event(&self, device: usize, timestamp: u64, current: u32, previous: u32) -> Event {
        Event {
            registration: *self,
            device,
            timestamp,
            current,
            previous,
        }
    }
}

struct Event {
    registration: Registration,
    device: usize,
    timestamp: u64,
    current: u32,
    previous: u32,
}

#[derive(Default)]
struct Slot {
    connected: bool,
    sequence: u64,
    history: VecDeque<Ref>,
    /// A pad's newest reading that pressed a button the title's last
    /// `GetCurrentReading` here did not report ([`slow_reader`]).
    missed: Option<Ref>,
    /// The buttons that call answered, and when (0: never asked).
    read_buttons: u32,
    read_us: u64,
}

/// A title that reads a pad less often than this gets presses it would
/// miss ([`slow_reader`]), microseconds.
const SLOW_READER_US: u64 = 50_000;

/// Whether a press that came and went between two slow reads of a pad is
/// reported once (`VICTORY_GAMEINPUT_SLOW_READER=0`: never, as before). A
/// title that reads a pad once a frame with `GetCurrentReading`, at a few
/// frames a second (12 on a Series X profile outdoors), never saw a press
/// shorter than a frame: now a read more than [`SLOW_READER_US`] after the
/// previous one answers that press once, and the next read the pad's real
/// state.
// From ProjectLeonida/mandy 0e5e33bc4 + 045bb0fce (there from DadaCap's
// boot-prototype fa497b930, RT-GAMEINPUT-SLOW-READER).
fn slow_reader() -> bool {
    static ON: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("VICTORY_GAMEINPUT_SLOW_READER").is_none_or(|v| v != "0"));
    *ON
}

impl Slot {
    /// The reading a `GetCurrentReading` of this slot answers with, `newest`
    /// as found: a press missed since the last read if the read is slow
    /// ([`slow_reader`]), else `newest`. Notes what it answered.
    fn answer(&mut self, newest: Option<Ref>, now: u64) -> Option<Ref> {
        let missed = self.missed.take();
        let buttons = |r: &Ref| match r.value {
            Value::Pad(pad) => Some(pad.buttons),
            _ => None,
        };
        let Some(now_buttons) = newest.as_ref().and_then(buttons) else {
            return newest;
        };
        let mut answer = newest;
        let mut answered = now_buttons;
        if let Some(missed) = missed
            && slow_reader()
            && now.saturating_sub(self.read_us) > SLOW_READER_US
            && let Some(pressed) = buttons(&missed)
            && pressed & !now_buttons != 0
        {
            answer = Some(missed);
            answered = pressed;
        }
        self.read_buttons = answered;
        self.read_us = now.max(1);
        answer
    }
}

struct State {
    slots: [Slot; DEVICES],
    callbacks: Vec<Registration>,
    /// Asynchronous enumerations, delivered by the next poll.
    pending: Vec<Event>,
    /// Device callbacks running now: token and thread.
    running: Vec<(u64, ThreadId)>,
    /// PC keyboard and mouse: whether the player is taken to be in a vehicle
    /// ([`in_car`]), and whether F was down at the last poll.
    // From eikkapine/victory-amd eb7ca478ec
    car: (bool, bool),
}

/// A pad input named in `VICTORY_CAR_AIM` / `VICTORY_CAR_FIRE`: a button
/// bit, or a trigger ([`LEFT_TRIGGER_INPUT`], [`RIGHT_TRIGGER_INPUT`]).
// From eikkapine/victory-amd eb7ca478ec
fn car_input(name: &str, default: u32) -> u32 {
    car_input_from(&std::env::var(name).unwrap_or_default(), default)
}

const LEFT_TRIGGER_INPUT: u32 = u32::MAX;
const RIGHT_TRIGGER_INPUT: u32 = u32::MAX - 1;

fn car_input_from(text: &str, default: u32) -> u32 {
    match text.trim().to_ascii_uppercase().as_str() {
        "LB" => LEFT_SHOULDER,
        "RB" => RIGHT_SHOULDER,
        "LT" => LEFT_TRIGGER_INPUT,
        "RT" => RIGHT_TRIGGER_INPUT,
        "A" => A,
        "B" => B,
        "X" => X,
        "Y" => Y,
        _ => default,
    }
}

fn press(pad: &mut PadState, input: u32) {
    match input {
        LEFT_TRIGGER_INPUT => pad.left_trigger = 1.0,
        RIGHT_TRIGGER_INPUT => pad.right_trigger = 1.0,
        bit => pad.buttons |= bit,
    }
}

/// When the mouse wheel last turned (ms since `START`, plus one), from the
/// window's `WM_MOUSEWHEEL` ([`wheel_turned`]).
// From eikkapine/victory-amd eb7ca478ec
static WHEEL_AT: AtomicU64 = AtomicU64::new(0);
/// The wheel's notches added up (120 each), for the GameInput mouse device.
static WHEEL_SUM: AtomicI64 = AtomicI64::new(0);
/// How long the weapon wheel stays open after the last notch.
const WHEEL_OPEN_MS: u64 = 700;

/// The mouse wheel turned by `delta` in the game window. With
/// `VICTORY_KBM_PC=1` the weapon wheel (LB) opens and stays open while it
/// turns; the mouse picks, and it closes on its own. The GameInput mouse
/// device (`VICTORY_GAMEPAD_MOUSE=1`) reports the turn as its wheel.
// From eikkapine/victory-amd eb7ca478ec
pub(crate) fn wheel_turned(delta: i16) {
    WHEEL_AT.store(START.elapsed().as_millis() as u64 + 1, Ordering::Relaxed);
    WHEEL_SUM.fetch_add(i64::from(delta), Ordering::Relaxed);
}

#[cfg_attr(not(windows), allow(dead_code))]
fn wheel_open() -> bool {
    wheel_open_at(WHEEL_AT.load(Ordering::Relaxed), START.elapsed().as_millis() as u64 + 1)
}

fn wheel_open_at(at: u64, now: u64) -> bool {
    at != 0 && now.saturating_sub(at) < WHEEL_OPEN_MS
}

/// PC keyboard and mouse in a vehicle (`VICTORY_KBM_PC=1`). Nothing tells us
/// whether the player sits in one, so F (enter / exit) flips it. In a
/// vehicle W and S are gas and brake / reverse (RT, LT) besides the stick;
/// the right mouse button held aims (`VICTORY_CAR_AIM`, default RB: LB is
/// the weapon wheel), and the left one fires while aiming
/// (`VICTORY_CAR_FIRE`, default RT). `pad` is the keyboard's stand-in pad,
/// `mouse` the mouse's share (left trigger: right button, right trigger: left
/// button). Returns both and the new `car` state.
// From eikkapine/victory-amd eb7ca478ec
fn in_car(keys: &[KeyState], pad: PadState, mouse: PadState, car: (bool, bool)) -> (PadState, PadState, (bool, bool)) {
    static WITH: LazyLock<(u32, u32)> = LazyLock::new(|| {
        (car_input("VICTORY_CAR_AIM", RIGHT_SHOULDER), car_input("VICTORY_CAR_FIRE", RIGHT_TRIGGER_INPUT))
    });
    in_car_with(keys, pad, mouse, car, WITH.0, WITH.1)
}

fn in_car_with(
    keys: &[KeyState],
    mut pad: PadState,
    mut mouse: PadState,
    car: (bool, bool),
    aim_with: u32,
    fire_with: u32,
) -> (PadState, PadState, (bool, bool)) {
    let down = |vk: u8| keys.iter().any(|k| k.virtual_key == vk);
    let f = down(b'F');
    let inside = if f && !car.1 { !car.0 } else { car.0 };
    if inside {
        let (aim, fire) = (mouse.left_trigger > 0.0, mouse.right_trigger > 0.0);
        pad.right_trigger = if down(b'W') { 1.0 } else { pad.right_trigger };
        pad.left_trigger = if down(b'S') { 1.0 } else { pad.left_trigger };
        (mouse.left_trigger, mouse.right_trigger) = (0.0, 0.0);
        if aim {
            press(&mut mouse, aim_with);
            if fire {
                press(&mut mouse, fire_with);
            }
        }
    }
    (pad, mouse, (inside, f))
}

pub struct Hub {
    object: Object,
    devices: [Device; DEVICES],
    /// Apart from the state: XInput can be slow, and the title reads
    /// readings every frame.
    source: Mutex<Box<dyn Source>>,
    /// The title sees one pad ([`one_pad`]).
    one_pad: bool,
    state: Mutex<State>,
    /// A device callback returned.
    returned: Condvar,
}

fn lock<T: ?Sized>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

// SAFETY: the back pointers are set before the hub is shared and never
// change; what changes sits behind the mutex or is atomic.
unsafe impl Send for Hub {}
// SAFETY: as above.
unsafe impl Sync for Hub {}

static START: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Microseconds, the clock of every timestamp we hand out.
fn now() -> u64 {
    START.elapsed().as_micros() as u64
}

impl Hub {
    fn new(source: Box<dyn Source>, one_pad: bool) -> &'static Hub {
        let hub = Box::into_raw(Box::new(Hub {
            object: Object {
                vtable: &INPUT,
                hub: std::ptr::null(),
            },
            devices: std::array::from_fn(Device::new),
            source: Mutex::new(source),
            one_pad,
            state: Mutex::new(State {
                slots: Default::default(),
                callbacks: Vec::new(),
                pending: Vec::new(),
                running: Vec::new(),
                car: (false, false),
            }),
            returned: Condvar::new(),
        }));
        // SAFETY: just allocated and never freed; nothing else sees it yet.
        unsafe {
            (*hub).object.hub = hub;
            for device in &mut (*hub).devices {
                device.hub = hub;
            }
            &*hub
        }
    }

    /// A hub over the host's input, polled from now on.
    fn start(source: Box<dyn Source>) -> &'static Hub {
        let hub = Hub::new(source, one_pad());
        hub.poll();
        std::thread::spawn(move || {
            loop {
                std::thread::sleep(POLL);
                hub.poll();
            }
        });
        hub
    }

    fn state(&self) -> MutexGuard<'_, State> {
        lock(&self.state)
    }

    /// Reads the host once; device callbacks run on the calling thread.
    fn poll(&self) {
        let (pads, keys, mouse, look) = {
            let mut source = lock(&self.source);
            let pads: [_; PADS] = std::array::from_fn(|slot| source.pad(slot));
            // From eikkapine/victory-amd 803a301c47: the mouse's share of the
            // stand-in pad, let go while a host pad has its own device.
            let stand_in_active = self.one_pad || pads.iter().all(Option::is_none);
            let look = source.mouse_pad(stand_in_active && !taped::playing());
            (pads, source.keys(), source.mouse(), look)
        };
        let (pads, keys, mouse) = taped::through(pads, keys, mouse);
        let events = self
            .state()
            .poll(&self.devices, self.one_pad, pads, keys, mouse, look);
        self.deliver(events);
    }

    /// Runs callbacks, never under our lock: they call back into us. One
    /// unregistered since the event was taken does not run, and
    /// `UnregisterCallback` waits for one that runs.
    fn deliver(&self, events: Vec<Event>) {
        let me = std::thread::current().id();
        for e in events {
            let r = e.registration;
            {
                let mut state = self.state();
                if !state.callbacks.iter().any(|c| c.token == r.token) {
                    continue;
                }
                state.running.push((r.token, me));
            }
            (r.callback)(
                r.token,
                r.context as *mut c_void,
                &self.devices[e.device],
                e.timestamp,
                e.current,
                e.previous,
            );
            let mut state = self.state();
            if let Some(i) = state.running.iter().position(|&x| x == (r.token, me)) {
                state.running.swap_remove(i);
            }
            self.returned.notify_all();
        }
    }

    fn index(&self, device: *const Device) -> Option<usize> {
        self.devices.iter().position(|d| std::ptr::eq(d, device))
    }
}

impl State {
    fn poll(
        &mut self,
        devices: &[Device; DEVICES],
        one_pad: bool,
        pads: [Option<PadState>; PADS],
        keys: Vec<KeyState>,
        mouse: Option<MouseState>,
        look: PadState,
    ) -> Vec<Event> {
        let now = now();
        let mut events = std::mem::take(&mut self.pending);
        self.update(devices, MOUSE, mouse.map(Value::Mouse), now, &mut events);
        let stand_in = self.stand_in(&keys, look, pc_kbm());
        if one_pad {
            let pad = pads.into_iter().flatten().fold(stand_in, merged);
            self.update(devices, FALLBACK, Some(Value::Pad(pad)), now, &mut events);
            self.update(devices, KEYBOARD, Some(Value::Keys(keys)), now, &mut events);
            return events;
        }
        let any_pad = pads.iter().any(Option::is_some);
        for (slot, pad) in pads.into_iter().enumerate() {
            self.update(devices, slot, pad.map(Value::Pad), now, &mut events);
        }
        let fallback = (!any_pad).then_some(Value::Pad(stand_in));
        self.update(devices, FALLBACK, fallback, now, &mut events);
        self.update(devices, KEYBOARD, Some(Value::Keys(keys)), now, &mut events);
        events
    }

    /// The keyboard's stand-in pad and the mouse's share of it; with PC
    /// keyboard and mouse (`pc`), vehicle keys by [`in_car`].
    // From eikkapine/victory-amd eb7ca478ec
    fn stand_in(&mut self, keys: &[KeyState], look: PadState, pc: bool) -> PadState {
        let pad = fallback_now(keys);
        if !pc {
            return merged(pad, look);
        }
        let (pad, look, car) = in_car(keys, pad, look, self.car);
        if car.0 != self.car.0 {
            tracing::info!(in_vehicle = car.0, "keyboard: F, vehicle keys {}", if car.0 { "on" } else { "off" });
        }
        self.car = car;
        merged(pad, look)
    }

    /// Records a device's state: a reading when it changed, callbacks when
    /// the device came or went.
    fn update(
        &mut self,
        devices: &[Device; DEVICES],
        index: usize,
        value: Option<Value>,
        now: u64,
        events: &mut Vec<Event>,
    ) {
        let slot = &mut self.slots[index];
        let was = slot.connected;
        slot.connected = value.is_some();
        if let Some(value) = value
            && (!was || slot.history.back().is_none_or(|r| r.value != value))
        {
            slot.sequence += 1;
            if slot.history.len() == HISTORY {
                slot.history.pop_front();
            }
            slot.history.push_back(Ref::new(Reading {
                vtable: &READING,
                refs: AtomicU32::new(1),
                device: &devices[index],
                sequence: slot.sequence,
                timestamp: now,
                value,
            }));
            // A press the title has not been told of ([`slow_reader`]).
            if let Some(newest) = slot.history.back()
                && let Value::Pad(pad) = newest.value
                && slot.read_us != 0
                && pad.buttons & !slot.read_buttons != 0
            {
                slot.missed = Some(newest.again());
            }
        }
        if was != slot.connected {
            tracing::info!(device = index, kind = kind(index), connected = !was, "input device");
            // The mouse's motion starts from nothing each time it appears.
            if index == MOUSE && !slot.connected {
                slot.history.clear();
            }
            // A press missed before a pad went does not come back after.
            if !slot.connected {
                slot.missed = None;
                slot.read_buttons = 0;
                slot.read_us = 0;
            }
            let (current, previous) = if was {
                (0, STATUS_CONNECTED)
            } else {
                (STATUS_CONNECTED, 0)
            };
            events.extend(
                self.callbacks
                    .iter()
                    .filter(|r| r.matches(devices, index) && r.status & STATUS_CONNECTED != 0)
                    .map(|r| r.event(index, now, current, previous)),
            );
        }
    }
}

#[cfg(windows)]
fn host() -> Box<dyn Source> {
    Box::new(host::Host::default())
}

#[cfg(not(windows))]
fn host() -> Box<dyn Source> {
    struct Nothing;
    impl Source for Nothing {
        fn pad(&mut self, _: usize) -> Option<PadState> {
            None
        }
        fn keys(&mut self) -> Vec<KeyState> {
            Vec::new()
        }
        fn rumble(&mut self, _: usize, _: u16, _: u16) {}
    }
    Box::new(Nothing)
}

static HUB: LazyLock<&'static Hub> = LazyLock::new(|| Hub::start(host()));

type This = *const Object;
type Out = *mut *const c_void;

/// The DLL's only export (ordinal 1): the input object, static and shared.
pub extern "system" fn GameInputCreate(out: *mut This) -> HRESULT {
    tracing::info!("GameInputCreate");
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes room for a pointer.
    unsafe { out.write(&HUB.object) };
    S_OK
}

fn hub(this: This) -> &'static Hub {
    // SAFETY: `this` is a hub's object; hubs are never freed.
    unsafe { &*(*this).hub }
}

/// Clears a COM out pointer and returns `hr`.
fn fail(out: Out, hr: HRESULT) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(std::ptr::null()) };
    }
    hr
}

/// Gives the title a reference to `reading`, or fails as with none.
fn hand(out: Out, reading: Option<&Ref>) -> HRESULT {
    match reading {
        _ if out.is_null() => E_INVALIDARG,
        Some(reading) => {
            // SAFETY: checked non-null; the title passes room for a pointer.
            unsafe { out.write(reading.share().cast()) };
            S_OK
        }
        None => fail(out, READING_NOT_FOUND),
    }
}

extern "system" fn no_interface(_: *const c_void, _iid: *const c_void, out: Out) -> HRESULT {
    tracing::warn!("input QueryInterface not implemented");
    fail(out, E_NOINTERFACE)
}
/// The input object and devices live as long as the process.
extern "system" fn add_ref(_: *const c_void) -> u32 {
    1
}

extern "system" fn timestamp(_: This) -> u64 {
    now()
}

extern "system" fn current_reading(
    this: This,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    let hub = hub(this);
    let mut state = hub.state();
    let newest = |state: &State, i: usize| {
        state.slots[i]
            .history
            .back()
            .filter(|r| r.kind() & kind != 0)
            .map(Ref::again)
    };
    let at = if device.is_null() {
        (0..DEVICES)
            .filter(|&i| state.slots[i].connected)
            .filter_map(|i| Some((i, newest(&state, i)?.timestamp)))
            .max_by_key(|&(_, timestamp)| timestamp)
            .map(|(i, _)| i)
    } else {
        match hub.index(device) {
            None => return fail(out, E_INVALIDARG),
            Some(i) if !state.slots[i].connected => return fail(out, DEVICE_DISCONNECTED),
            Some(i) => Some(i),
        }
    };
    // (A press missed by a slow reader, once: [`slow_reader`].)
    let found = at.and_then(|i| {
        let found = newest(&state, i);
        state.slots[i].answer(found, now())
    });
    tracing::trace!(
        kind = format_args!("{kind:#x}"),
        device = ?hub.index(device),
        sequence = found.as_ref().map(|r| r.sequence),
        "current reading"
    );
    hand(out, found.as_ref())
}

/// The reading after (`forward`) or before `reference` on its device.
fn relative(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
    forward: bool,
) -> HRESULT {
    if reference.is_null() {
        return fail(out, E_INVALIDARG);
    }
    let hub = hub(this);
    // SAFETY: a reading we handed out and the title still holds.
    let reference = unsafe { &*reference };
    // shortcut: with no device given only the reference's device is walked,
    // not every device's readings in time order; the title walks
    // only keyboard readings (one device) and the current pad's previous one.
    let Some(index) = hub.index(reference.device) else {
        return fail(out, E_INVALIDARG);
    };
    if !device.is_null() && !std::ptr::eq(device, reference.device) {
        return fail(out, E_INVALIDARG);
    }
    let state = hub.state();
    let history = &state.slots[index].history;
    if history
        .front()
        .is_none_or(|oldest| reference.sequence < oldest.sequence)
    {
        return fail(out, REFERENCE_TOO_OLD);
    }
    let wanted = |r: &&Ref| r.kind() & kind != 0;
    let found = if forward {
        history
            .iter()
            .filter(|r| r.sequence > reference.sequence)
            .find(wanted)
    } else {
        history
            .iter()
            .rev()
            .filter(|r| r.sequence < reference.sequence)
            .find(wanted)
    };
    hand(out, found)
}
extern "system" fn next_reading(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    relative(this, reference, kind, device, out, true)
}
extern "system" fn previous_reading(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    relative(this, reference, kind, device, out, false)
}
/// The device's reading at `time`, among those still kept.
extern "system" fn temporal_reading(
    this: This,
    time: u64,
    device: *const Device,
    out: Out,
) -> HRESULT {
    let hub = hub(this);
    let Some(index) = hub.index(device) else {
        return fail(out, E_INVALIDARG);
    };
    let state = hub.state();
    let history = &state.slots[index].history;
    hand(out, history.iter().rev().find(|r| r.timestamp <= time))
}

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

fn token(out: *mut u64) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(NEXT_TOKEN.fetch_add(1, Ordering::Relaxed)) };
    }
    S_OK
}

// shortcut: reading callbacks never run; the title registers none
// (it polls).
extern "system" fn register_reading(
    _: This,
    _device: *const c_void,
    _kind: u32,
    _threshold: f32,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    tracing::warn!("input reading callbacks are never called");
    token(out)
}

/// Device callbacks run on our poll thread when a device comes or goes.
/// Enumeration reports the devices already there: blocking on the caller's
/// thread before we return (the title registers holding a lock its callback
/// takes again), asynchronous on the next poll.
extern "system" fn register_device(
    this: This,
    device: *const Device,
    kind: u32,
    status: u32,
    enumeration: u32,
    context: *mut c_void,
    callback: Option<DeviceCallback>,
    out: *mut u64,
) -> HRESULT {
    let Some(callback) = callback else {
        return E_INVALIDARG;
    };
    let hub = hub(this);
    let registration = Registration {
        token: NEXT_TOKEN.fetch_add(1, Ordering::Relaxed),
        device: device as usize,
        kind,
        status,
        context: context as usize,
        callback,
    };
    let mut found = Vec::new();
    {
        let mut state = hub.state();
        if enumeration != 0 && status & STATUS_CONNECTED != 0 {
            let now = now();
            found = (0..DEVICES)
                .filter(|&i| state.slots[i].connected && registration.matches(&hub.devices, i))
                .map(|i| registration.event(i, now, STATUS_CONNECTED, 0))
                .collect();
        }
        tracing::info!(
            kind = format_args!("{kind:#x}"),
            enumeration,
            devices = found.len(),
            "input device callback"
        );
        state.callbacks.push(registration);
        if enumeration == ASYNC_ENUMERATION {
            state.pending.append(&mut found);
        }
    }
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(registration.token) };
    }
    hub.deliver(found);
    S_OK
}
/// Guide button and keyboard layout callbacks: neither ever changes here.
extern "system" fn register_other(
    _: This,
    _device: *const c_void,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    token(out)
}

fn forget(this: This, token: u64) {
    let mut state = hub(this).state();
    state.callbacks.retain(|r| r.token != token);
    state.pending.retain(|e| e.registration.token != token);
}
extern "system" fn stop_callback(this: This, token: u64) {
    forget(this, token);
}
/// Stops the callback, then waits up to `timeout` µs for a call of it that
/// is running; false on time-out, or from inside that callback (it cannot
/// wait for itself), as documented. Either way it is never called again.
extern "system" fn unregister_callback(this: This, token: u64, timeout: u64) -> bool {
    forget(this, token);
    let hub = hub(this);
    let me = std::thread::current().id();
    let deadline = Instant::now().checked_add(Duration::from_micros(timeout));
    let mut state = hub.state();
    loop {
        let running = state.running.iter().filter(|r| r.0 == token);
        if running.clone().any(|r| r.1 == me) {
            return false;
        }
        if running.count() == 0 {
            return true;
        }
        state = match deadline {
            None => hub.returned.wait(state).unwrap_or_else(PoisonError::into_inner),
            Some(deadline) => {
                let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                    return false;
                };
                let waited = hub.returned.wait_timeout(state, left);
                waited.unwrap_or_else(PoisonError::into_inner).0
            }
        };
    }
}

/// Dispatcher and aggregate device: no title of ours asks for them.
extern "system" fn create_dispatcher(_: This, out: Out) -> HRESULT {
    tracing::warn!("input dispatcher not implemented");
    fail(out, E_NOTIMPL)
}
extern "system" fn create_aggregate(_: This, _kind: u32, out: Out) -> HRESULT {
    tracing::warn!("aggregate input device not implemented");
    fail(out, E_NOTIMPL)
}
extern "system" fn find_by_id(this: This, id: *const [u8; 32], out: Out) -> HRESULT {
    if id.is_null() || out.is_null() {
        return fail(out, E_INVALIDARG);
    }
    // SAFETY: checked non-null; the title passes a device id.
    let id = unsafe { &*id };
    // The mouse is found only while it is there (our window has focus).
    let hub = hub(this);
    match hub.devices.iter().find(|d| {
        d.info.id == *id && (d.index != MOUSE || hub.state().slots[MOUSE].connected)
    }) {
        Some(device) => {
            // SAFETY: checked non-null.
            unsafe { out.write((device as *const Device).cast()) };
            S_OK
        }
        None => fail(out, DEVICE_NOT_FOUND),
    }
}
/// Lookup by object, platform handle or platform string: our devices have
/// none of these.
extern "system" fn find_device(_: This, _value: *const c_void, out: Out) -> HRESULT {
    fail(out, DEVICE_NOT_FOUND)
}
extern "system" fn enable_oem_device(
    _: This,
    _vendor: u16,
    _product: u16,
    _interface: u8,
    _collection: u8,
) -> HRESULT {
    S_OK
}
extern "system" fn set_focus_policy(_: This, _policy: u32) {}

static INPUT: Table<22> = Table([
    no_interface as *const (),        // 0x00
    add_ref as *const (),             // 0x08 AddRef
    add_ref as *const (),             // 0x10 Release
    timestamp as *const (),           // 0x18
    current_reading as *const (),     // 0x20
    next_reading as *const (),        // 0x28
    previous_reading as *const (),    // 0x30
    temporal_reading as *const (),    // 0x38
    register_reading as *const (),    // 0x40
    register_device as *const (),     // 0x48
    register_other as *const (),      // 0x50 guide button
    register_other as *const (),      // 0x58 keyboard layout
    stop_callback as *const (),       // 0x60
    unregister_callback as *const (), // 0x68
    create_dispatcher as *const (),   // 0x70
    create_aggregate as *const (),    // 0x78
    find_by_id as *const (),          // 0x80
    find_device as *const (),         // 0x88 by object
    find_device as *const (),         // 0x90 by platform handle
    find_device as *const (),         // 0x98 by platform string
    enable_oem_device as *const (),   // 0xa0
    set_focus_policy as *const (),    // 0xa8
]);

extern "system" fn device_info(this: *const Device) -> *const DeviceInfo {
    // SAFETY: one of our devices.
    unsafe { &(*this).info }
}
extern "system" fn device_status(this: *const Device) -> u32 {
    // SAFETY: one of our devices.
    let device = unsafe { &*this };
    if device.hub().state().slots[device.index].connected {
        STATUS_CONNECTED
    } else {
        0
    }
}
// shortcut: trigger motors are dropped (XInput has none). The host API that
// drives them without a redistributable is Windows.Gaming.Input (WinRT
// `Gamepad.Vibration`), which needs WinRT bindings this crate lacks outside
// diagnostics builds; the title sends trigger levels in slot 0x50.
extern "system" fn set_rumble(this: *const Device, params: *const [f32; 4]) {
    // SAFETY: one of our devices.
    let device = unsafe { &*this };
    let one_pad = device.hub().one_pad;
    if device.index >= PADS && !(one_pad && device.index == FALLBACK) {
        return;
    }
    let [low, high, ..] = if params.is_null() {
        [0.0; 4]
    } else {
        // SAFETY: checked non-null; four motor levels.
        unsafe { *params }
    };
    let speed = |level: f32| (level.clamp(0.0, 1.0) * f32::from(u16::MAX)) as u16;
    let mut source = lock(&device.hub().source);
    if one_pad {
        // The one pad is every host pad.
        for slot in 0..PADS {
            if source.pad(slot).is_some() {
                source.rumble(slot, speed(low), speed(high));
            }
        }
    } else {
        source.rumble(device.index, speed(low), speed(high));
    }
}
extern "system" fn unsupported<const SLOT: usize>(_: *const c_void) -> HRESULT {
    tracing::warn!(
        slot = format_args!("{SLOT:#x}"),
        "input device method not implemented"
    );
    E_NOTIMPL
}

static DEVICE: Table<21> = Table([
    no_interface as *const (),        // 0x00
    add_ref as *const (),             // 0x08 AddRef
    add_ref as *const (),             // 0x10 Release
    device_info as *const (),         // 0x18
    device_status as *const (),       // 0x20
    unsupported::<0x28> as *const (), // battery
    unsupported::<0x30> as *const (), // force feedback
    unsupported::<0x38> as *const (), //
    unsupported::<0x40> as *const (), //
    unsupported::<0x48> as *const (), // haptics
    set_rumble as *const (),          // 0x50
    unsupported::<0x58> as *const (), // input synchronization
    unsupported::<0x60> as *const (), //
    unsupported::<0x68> as *const (), // power off
    unsupported::<0x70> as *const (), // raw device access
    unsupported::<0x78> as *const (), //
    unsupported::<0x80> as *const (), //
    unsupported::<0x88> as *const (), //
    unsupported::<0x90> as *const (), //
    unsupported::<0x98> as *const (), //
    unsupported::<0xa0> as *const (), //
]);

fn reading<'a>(this: *const Reading) -> &'a Reading {
    // SAFETY: a reading we handed out and the title still holds.
    unsafe { &*this }
}
extern "system" fn reading_add_ref(this: *const Reading) -> u32 {
    reading(this).refs.fetch_add(1, Ordering::Relaxed) + 1
}
extern "system" fn reading_release(this: *const Reading) -> u32 {
    let left = reading(this).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference is gone; `Ref::new` boxed it.
        drop(unsafe { Box::from_raw(this.cast_mut()) });
    }
    left
}
extern "system" fn input_kind(this: *const Reading) -> u32 {
    reading(this).kind()
}
extern "system" fn sequence_number(this: *const Reading, kind: u32) -> u64 {
    let reading = reading(this);
    if reading.kind() & kind != 0 {
        reading.sequence
    } else {
        0
    }
}
extern "system" fn reading_timestamp(this: *const Reading) -> u64 {
    reading(this).timestamp
}
extern "system" fn reading_device(this: *const Reading, out: *mut *const Device) {
    if !out.is_null() {
        // SAFETY: checked non-null; devices need no reference.
        unsafe { out.write(reading(this).device) };
    }
}
extern "system" fn key_count(this: *const Reading) -> u32 {
    match &reading(this).value {
        Value::Keys(keys) => keys.len() as u32,
        _ => 0,
    }
}
extern "system" fn key_state(this: *const Reading, count: u32, out: *mut KeyState) -> u32 {
    let Value::Keys(keys) = &reading(this).value else {
        return 0;
    };
    if out.is_null() {
        return 0;
    }
    let n = keys.len().min(count as usize);
    // SAFETY: the title passes room for `count` keys.
    unsafe { std::ptr::copy_nonoverlapping(keys.as_ptr(), out, n) };
    n as u32
}
extern "system" fn gamepad_state(this: *const Reading, out: *mut PadState) -> bool {
    match &reading(this).value {
        Value::Pad(state) if !out.is_null() => {
            // SAFETY: checked non-null.
            unsafe { out.write(*state) };
            true
        }
        _ => false,
    }
}
extern "system" fn mouse_state(this: *const Reading, out: *mut MouseState) -> bool {
    match &reading(this).value {
        Value::Mouse(state) if !out.is_null() => {
            // SAFETY: checked non-null; the title passes room for the state.
            unsafe { out.write(*state) };
            true
        }
        _ => false,
    }
}
/// Kinds our devices do not have: no count, no state.
extern "system" fn nothing(_: *const c_void) -> usize {
    0
}

static READING: Table<25> = Table([
    no_interface as *const (),      // 0x00
    reading_add_ref as *const (),   // 0x08
    reading_release as *const (),   // 0x10
    input_kind as *const (),        // 0x18
    sequence_number as *const (),   // 0x20
    reading_timestamp as *const (), // 0x28
    reading_device as *const (),    // 0x30
    nothing as *const (),           // 0x38 raw report
    nothing as *const (),           // 0x40 controller axes, buttons, switches
    nothing as *const (),           // 0x48
    nothing as *const (),           // 0x50
    nothing as *const (),           // 0x58
    nothing as *const (),           // 0x60
    nothing as *const (),           // 0x68
    key_count as *const (),         // 0x70
    key_state as *const (),         // 0x78
    mouse_state as *const (),       // 0x80 mouse
    nothing as *const (),           // 0x88 touch
    nothing as *const (),           // 0x90
    nothing as *const (),           // 0x98 motion
    nothing as *const (),           // 0xa0 arcade stick
    nothing as *const (),           // 0xa8 flight stick
    gamepad_state as *const (),     // 0xb0
    nothing as *const (),           // 0xb8 racing wheel
    nothing as *const (),           // 0xc0 UI navigation
]);

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "gameinput",
        dlls: &["gameinput.dll"],
        // Titles import it by ordinal only.
        exports: vec![HleExport {
            name: "#1",
            address: GameInputCreate as *const () as usize,
        }],
    }
}

/// Host input: XInput pads, and keyboard and mouse while our process has focus.
#[cfg(windows)]
mod host {
    use std::time::{Duration, Instant};

    use windows_sys::Win32::Foundation::{HWND, POINT, RECT};
    use windows_sys::Win32::Graphics::Gdi::ScreenToClient;
    use windows_sys::Win32::System::Threading::GetCurrentProcessId;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        GetAsyncKeyState, MAPVK_VK_TO_VSC_EX, MapVirtualKeyW, VK_LBUTTON, VK_MBUTTON, VK_RBUTTON,
    };
    use windows_sys::Win32::UI::Input::XboxController::{
        XINPUT_GAMEPAD, XINPUT_GAMEPAD_A, XINPUT_GAMEPAD_B, XINPUT_GAMEPAD_BACK,
        XINPUT_GAMEPAD_DPAD_DOWN, XINPUT_GAMEPAD_DPAD_LEFT, XINPUT_GAMEPAD_DPAD_RIGHT,
        XINPUT_GAMEPAD_DPAD_UP, XINPUT_GAMEPAD_LEFT_SHOULDER, XINPUT_GAMEPAD_LEFT_THUMB,
        XINPUT_GAMEPAD_RIGHT_SHOULDER, XINPUT_GAMEPAD_RIGHT_THUMB, XINPUT_GAMEPAD_START,
        XINPUT_GAMEPAD_X, XINPUT_GAMEPAD_Y, XINPUT_STATE, XINPUT_VIBRATION, XInputGetState,
        XInputSetState,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetClientRect, GetCursorPos, GetForegroundWindow, GetWindowInfo, GetWindowThreadProcessId,
        HTCLIENT, PostMessageW, SetCursorPos, WINDOWINFO, WM_MOUSEMOVE, WM_SETCURSOR,
    };

    use super::*;

    /// Asking XInput about an empty slot is slow; look again this often.
    const EMPTY_SLOT_RECHECK: Duration = Duration::from_secs(1);

    const BUTTONS: [(u16, u32); 14] = [
        (XINPUT_GAMEPAD_START, MENU),
        (XINPUT_GAMEPAD_BACK, VIEW),
        (XINPUT_GAMEPAD_A, A),
        (XINPUT_GAMEPAD_B, B),
        (XINPUT_GAMEPAD_X, X),
        (XINPUT_GAMEPAD_Y, Y),
        (XINPUT_GAMEPAD_DPAD_UP, UP),
        (XINPUT_GAMEPAD_DPAD_DOWN, DOWN),
        (XINPUT_GAMEPAD_DPAD_LEFT, LEFT),
        (XINPUT_GAMEPAD_DPAD_RIGHT, RIGHT),
        (XINPUT_GAMEPAD_LEFT_SHOULDER, LEFT_SHOULDER),
        (XINPUT_GAMEPAD_RIGHT_SHOULDER, RIGHT_SHOULDER),
        (XINPUT_GAMEPAD_LEFT_THUMB, LEFT_STICK),
        (XINPUT_GAMEPAD_RIGHT_THUMB, RIGHT_STICK),
    ];

    /// Raw values, no dead zone: titles apply their own.
    pub(super) fn convert(pad: &XINPUT_GAMEPAD) -> PadState {
        let stick = |v: i16| (f32::from(v) / 32767.0).max(-1.0);
        PadState {
            buttons: BUTTONS
                .iter()
                .filter(|(host, _)| pad.wButtons & host != 0)
                .fold(0, |all, (_, bit)| all | bit),
            left_trigger: f32::from(pad.bLeftTrigger) / 255.0,
            right_trigger: f32::from(pad.bRightTrigger) / 255.0,
            left_x: stick(pad.sThumbLX),
            left_y: stick(pad.sThumbLY),
            right_x: stick(pad.sThumbRX),
            right_y: stick(pad.sThumbRY),
        }
    }

    #[derive(Default)]
    pub(super) struct Host {
        empty_until: [Option<Instant>; PADS],
        /// The cursor in our window at the last sample taken with focus.
        previous_cursor: Option<(i32, i32)>,
        mouse: MouseState,
        // From eikkapine/victory-amd 803a301c47 / ecd57c1d38: mouse look
        // (`VICTORY_KBM_PC=1`).
        mouse_locked: bool,
        just_locked: bool,
        toggle_was_down: bool,
        click_was_down: bool,
        anchor: (i32, i32),
        mouse_last_poll: Option<Instant>,
        mouse_look: MouseLook,
        mouse_buttons: MouseButtons,
    }

    // From eikkapine/victory-amd 803a301c47
    impl Host {
        fn set_mouse_locked(&mut self, locked: bool, hwnd: Option<HWND>) {
            if self.mouse_locked == locked {
                return;
            }
            self.mouse_locked = locked;
            CURSOR_LOCKED.store(locked, Ordering::Release);
            if let Some(hwnd) = hwnd {
                // The window's thread runs WM_SETCURSOR now, so the cursor
                // hides or comes back at once, before the mouse moves.
                let lparam = (HTCLIENT as isize) | ((WM_MOUSEMOVE as isize) << 16);
                // SAFETY: an asynchronous post to our own foreground window.
                unsafe {
                    let _ = PostMessageW(hwnd, WM_SETCURSOR, hwnd as usize, lparam);
                }
            }
        }

        fn disarm_mouse(&mut self, hwnd: Option<HWND>, reason: &'static str) {
            if self.mouse_locked {
                self.set_mouse_locked(false, hwnd);
                tracing::info!(reason, "mouse look unlocked");
            }
            self.just_locked = false;
            self.mouse_look.reset();
            self.mouse_last_poll = None;
            self.toggle_was_down = false;
            self.click_was_down = false;
            self.mouse_buttons.reset();
        }
    }

    impl Source for Host {
        fn pad(&mut self, slot: usize) -> Option<PadState> {
            if self.empty_until[slot].is_some_and(|until| Instant::now() < until) {
                return None;
            }
            let mut state = XINPUT_STATE::default();
            // SAFETY: room for the state.
            if unsafe { XInputGetState(slot as u32, &mut state) } != 0 {
                self.empty_until[slot] = Some(Instant::now() + EMPTY_SLOT_RECHECK);
                return None;
            }
            self.empty_until[slot] = None;
            #[allow(unused_mut)]
            let mut pad = convert(&state.Gamepad);
            // The scripted keys (`VICTORY_KEYS`) also press the first
            // pad's buttons, by the stand-in pad's table: with a real pad
            // connected the stand-in is not there, and a title that listens
            // to the pad (the title's start screen) saw nothing.
            #[cfg(feature = "diagnostics")]
            if slot == 0 {
                for vk in scripted() {
                    if let Some(&(_, button)) = super::FALLBACK_BUTTONS.iter().find(|(key, _)| *key == vk) {
                        pad.buttons |= button;
                    }
                }
            }
            Some(pad)
        }

        fn keys(&mut self) -> Vec<KeyState> {
            #[cfg(feature = "diagnostics")]
            let mut down = scripted();
            #[cfg(not(feature = "diagnostics"))]
            let mut down = Vec::new();
            if focused_window().is_some() {
                // Left/right modifier keys only, as devices report them; no
                // mouse buttons (below 0x08).
                let held: Vec<u8> = (0x08..=0xFE_u8)
                    .filter(|vk| !(0x10..=0x12).contains(vk) && !down.contains(vk))
                    // SAFETY: plain queries.
                    .filter(|&vk| unsafe { GetAsyncKeyState(i32::from(vk)) } < 0)
                    .collect();
                down.extend(held);
            }
            down.into_iter()
                .map(|vk| KeyState {
                    // SAFETY: plain query.
                    scan_code: unsafe { MapVirtualKeyW(u32::from(vk), MAPVK_VK_TO_VSC_EX) },
                    virtual_key: vk,
                    // shortcut: no characters (code point 0);
                    // the title reads scan codes and virtual keys only.
                    ..Default::default()
                })
                .collect()
        }

        /// The host cursor's motion inside our window and the three buttons,
        /// only read, never moved, hidden or held: the cursor stays the
        /// player's, and without focus there is no mouse at all.
        fn mouse(&mut self) -> Option<MouseState> {
            static ENABLED: LazyLock<bool> = LazyLock::new(|| {
                let on = mouse_enabled(std::env::var_os("VICTORY_GAMEPAD_MOUSE").as_deref());
                // Mouse look recentres the cursor, which this device would
                // read as motion: PC keyboard and mouse takes its place.
                if on && pc_kbm() {
                    tracing::warn!("VICTORY_GAMEPAD_MOUSE ignored: VICTORY_KBM_PC drives the pad from the mouse instead");
                    return false;
                }
                if on {
                    tracing::info!("a mouse device while our window has focus (VICTORY_GAMEPAD_MOUSE)");
                }
                on
            });
            if !*ENABLED {
                return None;
            }
            let (mut point, mut rect) = (POINT::default(), RECT::default());
            let position = focused_window().and_then(|window| {
                // SAFETY: the outputs are ours, and all are of the one window.
                let sampled = unsafe {
                    GetCursorPos(&mut point) != 0
                        && ScreenToClient(window, &mut point) != 0
                        && GetClientRect(window, &mut rect) != 0
                        && GetForegroundWindow() == window
                };
                sampled.then_some((point.x, point.y))
            });
            let (cursor, (dx, dy)) =
                mouse_delta(self.previous_cursor, position, (rect.right, rect.bottom));
            self.previous_cursor = cursor;
            if cursor.is_none() {
                self.mouse = MouseState::default();
                return None;
            }
            self.mouse.position_x += dx;
            self.mouse.position_y += dy;
            // From eikkapine/victory-amd eb7ca478ec: the window sees the
            // wheel (`WM_MOUSEWHEEL`), so the device has one now.
            self.mouse.wheel_y = WHEEL_SUM.load(Ordering::Relaxed);
            self.mouse.buttons = 0;
            for (bit, vk) in [VK_LBUTTON, VK_RBUTTON, VK_MBUTTON].into_iter().enumerate() {
                // SAFETY: plain query.
                if unsafe { GetAsyncKeyState(i32::from(vk)) } < 0 {
                    self.mouse.buttons |= 1 << bit;
                }
            }
            Some(self.mouse)
        }

        fn rumble(&mut self, slot: usize, low: u16, high: u16) {
            let speeds = XINPUT_VIBRATION {
                wLeftMotorSpeed: low,
                wRightMotorSpeed: high,
            };
            // SAFETY: a valid vibration; an empty slot just fails.
            unsafe { XInputSetState(slot as u32, &speeds) };
        }

        // From eikkapine/victory-amd 803a301c47 (mouse look, F2 / ~, Esc / P),
        // ecd57c1d38 (a left click in the window turns it on) and eb7ca478ec
        // (wheel: weapon wheel).
        fn mouse_pad(&mut self, active: bool) -> PadState {
            if !pc_kbm() {
                return PadState::default();
            }
            if !active {
                self.disarm_mouse(focused_window(), "stand-in inactive");
                return PadState::default();
            }
            let Some(hwnd) = focused_window().filter(|w| !w.is_null()) else {
                self.disarm_mouse(None, "focus lost");
                return PadState::default();
            };
            let key_down = |vk: i32| {
                // SAFETY: plain query.
                unsafe { GetAsyncKeyState(vk) < 0 }
            };

            // F2 (0x71) or VK_OEM_3 (0xC0, ` / ~ on US layouts) toggles.
            let toggle_down = key_down(0x71) || key_down(0xC0);
            if toggle_down && !self.toggle_was_down {
                let next = !self.mouse_locked;
                self.set_mouse_locked(next, Some(hwnd));
                self.just_locked = next;
                self.mouse_look.reset();
                tracing::info!(locked = next, "mouse look toggled");
            }
            self.toggle_was_down = toggle_down;

            // Esc or P opens the pause menu and frees the mouse: the player
            // is never trapped in mouse look.
            if self.mouse_locked && (key_down(0x1B) || key_down(i32::from(b'P'))) {
                self.set_mouse_locked(false, Some(hwnd));
                self.just_locked = false;
                self.mouse_look.reset();
                tracing::info!("mouse look unlocked (menu key)");
            }

            let Some((c_left, c_top, c_right, c_bottom)) = client_rect_screen(hwnd) else {
                self.disarm_mouse(Some(hwnd), "client unavailable");
                return PadState::default();
            };
            let mut pos = POINT::default();
            // SAFETY: room for the point.
            if unsafe { GetCursorPos(&mut pos) } == 0 {
                self.disarm_mouse(Some(hwnd), "cursor query failed");
                return PadState::default();
            }

            let now = Instant::now();
            let dt = self
                .mouse_last_poll
                .replace(now)
                .map_or(POLL, |prev| now.saturating_duration_since(prev));

            let (right_x, right_y) = if self.mouse_locked {
                let cx = c_left + (c_right - c_left) / 2;
                let cy = c_top + (c_bottom - c_top) / 2;
                let (dx, dy) = if self.just_locked {
                    self.just_locked = false;
                    if let Some(anchor) = recenter_cursor(cx, cy) {
                        self.anchor = anchor;
                    } else {
                        self.set_mouse_locked(false, Some(hwnd));
                        tracing::warn!("mouse look unlocked (cursor warp failed)");
                    }
                    (0, 0)
                } else {
                    let (dx, dy) = (pos.x - self.anchor.0, pos.y - self.anchor.1);
                    if dx == 0 && dy == 0 {
                        (0, 0)
                    } else if let Some(anchor) = recenter_cursor(cx, cy) {
                        self.anchor = anchor;
                        (dx, dy)
                    } else {
                        self.set_mouse_locked(false, Some(hwnd));
                        tracing::warn!("mouse look unlocked (cursor warp failed)");
                        (0, 0)
                    }
                };
                if self.mouse_locked {
                    self.mouse_look.step(dx, dy, dt, mouse_sens(), mouse_invert_y())
                } else {
                    self.mouse_look.reset();
                    (0.0, 0.0)
                }
            } else {
                self.mouse_look.reset();
                (0.0, 0.0)
            };

            let in_client = (c_left..c_right).contains(&pos.x) && (c_top..c_bottom).contains(&pos.y);
            // A left click in the window turns mouse look on, as in a PC
            // game (players never found F2). That click is swallowed (the
            // buttons start over) so it fires nothing; the look starts next
            // poll from the window's centre.
            let click = key_down(0x01);
            if click && !self.click_was_down && !self.mouse_locked && in_client {
                self.set_mouse_locked(true, Some(hwnd));
                self.just_locked = true;
                self.mouse_look.reset();
                self.mouse_buttons.reset();
                tracing::info!("mouse look locked (click in window)");
            }
            self.click_was_down = click;
            let [lmb, rmb, mmb] = self
                .mouse_buttons
                .update([key_down(0x01), key_down(0x02), key_down(0x04)], self.mouse_locked || in_client);
            let mut pad = PadState { right_x, right_y, ..Default::default() };
            if lmb {
                pad.right_trigger = 1.0; // Left: shoot / attack (RT)
            }
            if rmb {
                pad.left_trigger = 1.0; // Right: aim (LT)
            }
            if mmb {
                pad.buttons |= RIGHT_STICK; // Middle: look behind (R3)
            }
            if wheel_open() {
                pad.buttons |= LEFT_SHOULDER; // Wheel: weapon wheel (LB) held open
            }
            pad
        }
    }

    /// Puts the cursor at `(cx, cy)` and reads back where it landed, so
    /// fractional DPI scaling never drifts. `None` when either call fails.
    // From eikkapine/victory-amd 803a301c47
    fn recenter_cursor(cx: i32, cy: i32) -> Option<(i32, i32)> {
        // SAFETY: moves the cursor inside our own foreground window.
        if unsafe { SetCursorPos(cx, cy) } == 0 {
            return None;
        }
        let mut settled = POINT::default();
        // SAFETY: room for the point.
        (unsafe { GetCursorPos(&mut settled) } != 0).then_some((settled.x, settled.y))
    }

    /// The client area in screen coordinates; `None` when tiny or unknown.
    // From eikkapine/victory-amd 803a301c47
    fn client_rect_screen(hwnd: HWND) -> Option<(i32, i32, i32, i32)> {
        let mut info = WINDOWINFO { cbSize: size_of::<WINDOWINFO>() as u32, ..Default::default() };
        // SAFETY: an initialised WINDOWINFO with its size set.
        if unsafe { GetWindowInfo(hwnd, &mut info) } == 0 {
            return None;
        }
        let rc = info.rcClient;
        (rc.right - rc.left >= 64 && rc.bottom - rc.top >= 64).then_some((rc.left, rc.top, rc.right, rc.bottom))
    }

    /// Debugging aid: `VICTORY_KEYS=<seconds>:<key>,...` holds each key for
    /// 0.2 s that long after input starts (`<from>-<to>:<key>`: all that
    /// time), with or without focus. A key is a
    /// letter, a digit, or `Enter`, `Esc`, `Tab`, `Back`, `Up`, `Down`,
    /// `Left`, `Right` (the stand-in pad's table maps them to buttons).
    #[cfg(feature = "diagnostics")]
    fn scripted() -> Vec<u8> {
        static SCRIPT: LazyLock<(Instant, Vec<(Duration, Duration, u8)>)> = LazyLock::new(|| {
            let list = std::env::var("VICTORY_KEYS").unwrap_or_default();
            let keys = list.split(',').filter_map(|entry| {
                let (at, key) = entry.split_once(':')?;
                let vk = match key.trim() {
                    "Enter" => 0x0D,
                    "Esc" => 0x1B,
                    "Tab" => 0x09,
                    "Back" => 0x08,
                    "Up" => 0x26,
                    "Down" => 0x28,
                    "Left" => 0x25,
                    "Right" => 0x27,
                    k if k.len() == 1 && k.as_bytes()[0].is_ascii_alphanumeric() => {
                        k.as_bytes()[0].to_ascii_uppercase()
                    }
                    _ => return None,
                };
                let time = |t: &str| Duration::try_from_secs_f64(t.trim().parse().ok()?).ok();
                let (from, to) = match at.split_once('-') {
                    Some((from, to)) => (time(from)?, time(to)?),
                    None => (time(at)?, time(at)? + Duration::from_millis(200)),
                };
                Some((from, to, vk))
            });
            (Instant::now(), keys.collect())
        });
        let (start, keys) = &*SCRIPT;
        let now = start.elapsed();
        keys.iter()
            .filter(|&&(from, to, _)| (from..to).contains(&now))
            .map(|&(_, _, vk)| vk)
            .collect()
    }

    /// The foreground window when it is one of ours (the title's or our
    /// fallback).
    fn focused_window() -> Option<HWND> {
        let mut process = 0;
        // SAFETY: plain queries; a null window gives process 0.
        unsafe {
            let window = GetForegroundWindow();
            GetWindowThreadProcessId(window, &mut process);
            (process == GetCurrentProcessId()).then_some(window)
        }
    }

    #[test]
    fn host_pads_convert_to_console_pads() {
        let pad = XINPUT_GAMEPAD {
            wButtons: XINPUT_GAMEPAD_A | XINPUT_GAMEPAD_START | XINPUT_GAMEPAD_DPAD_LEFT,
            bLeftTrigger: 255,
            sThumbLX: -32768,
            sThumbLY: 32767,
            ..Default::default()
        };
        let state = convert(&pad);
        assert_eq!(state.buttons, A | MENU | LEFT);
        assert_eq!(
            (
                state.left_trigger,
                state.left_x,
                state.left_y,
                state.right_x
            ),
            (1.0, -1.0, 1.0, 0.0)
        );
    }
}

#[cfg(test)]
mod auto_press_tests {
    use super::*;

    #[test]
    fn parses_buttons_period_and_duration() {
        assert_eq!(AutoPress::parse("A"), Some(AutoPress { buttons: A, every_ms: 1500, until_ms: 90_000 }));
        assert_eq!(AutoPress::parse("a+start:800:30"), Some(AutoPress { buttons: A | MENU, every_ms: 800, until_ms: 30_000 }));
        assert_eq!(AutoPress::parse("A:10").map(|a| a.every_ms), Some(AUTO_HOLD_MS * 2));
        assert_eq!(AutoPress::parse("Z"), None);
        assert_eq!(AutoPress::parse("A:x"), None);
    }

    #[test]
    fn presses_briefly_then_stops() {
        let auto = AutoPress::parse("A:1000:5").unwrap();
        assert_eq!(auto.held(0), A);
        assert_eq!(auto.held(AUTO_HOLD_MS - 1), A);
        assert_eq!(auto.held(AUTO_HOLD_MS), 0);
        assert_eq!(auto.held(1050), A);
        assert_eq!(auto.held(5000), 0);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::HleResolver;
    use crate::HostPolicy;
    use victory_loader::Provenance;
    use victory_pe::ImportSymbol;

    #[derive(Default)]
    struct FakeHost {
        pads: [Option<PadState>; PADS],
        keys: Vec<KeyState>,
        mouse: Option<MouseState>,
        rumble: Vec<(usize, u16, u16)>,
        look: PadState,
        look_active: Vec<bool>,
    }

    struct Fake(Arc<Mutex<FakeHost>>);

    impl Source for Fake {
        fn pad(&mut self, slot: usize) -> Option<PadState> {
            self.0.lock().unwrap().pads[slot]
        }
        fn keys(&mut self) -> Vec<KeyState> {
            self.0.lock().unwrap().keys.clone()
        }
        fn mouse(&mut self) -> Option<MouseState> {
            self.0.lock().unwrap().mouse
        }
        fn rumble(&mut self, slot: usize, low: u16, high: u16) {
            self.0.lock().unwrap().rumble.push((slot, low, high));
        }
        fn mouse_pad(&mut self, active: bool) -> PadState {
            let mut host = self.0.lock().unwrap();
            host.look_active.push(active);
            host.look
        }
    }

    fn fake() -> (&'static Hub, Arc<Mutex<FakeHost>>) {
        fake_with(false)
    }

    fn fake_with(one_pad: bool) -> (&'static Hub, Arc<Mutex<FakeHost>>) {
        let host = Arc::new(Mutex::new(FakeHost::default()));
        let hub = Hub::new(Box::new(Fake(Arc::clone(&host))), one_pad);
        hub.poll();
        (hub, host)
    }

    fn key(virtual_key: u8) -> KeyState {
        KeyState {
            scan_code: u32::from(virtual_key) + 0x100,
            virtual_key,
            ..Default::default()
        }
    }

    fn slot<F: Copy, T>(object: *const T, offset: usize) -> F {
        // SAFETY: our objects start with their table, which has the slot.
        let f = unsafe { *(*(object as *const *const *const ())).add(offset / 8) };
        // SAFETY: the caller names the slot's signature.
        unsafe { std::mem::transmute_copy(&f) }
    }

    /// Device callbacks seen: device index, current and previous status.
    type Log = Mutex<Vec<(usize, u32, u32)>>;

    extern "system" fn record(
        _token: u64,
        context: *mut c_void,
        device: *const Device,
        _timestamp: u64,
        current: u32,
        previous: u32,
    ) {
        // SAFETY: the test passes its log and one of the hub's devices.
        let (log, index) = unsafe { (&*(context as *const Log), (*device).index) };
        log.lock().unwrap().push((index, current, previous));
    }

    fn register(hub: &Hub, kind: u32, enumeration: u32, log: &Log) -> u64 {
        type Register = extern "system" fn(
            This,
            *const Device,
            u32,
            u32,
            u32,
            *mut c_void,
            Option<DeviceCallback>,
            *mut u64,
        ) -> HRESULT;
        let mut token = 0;
        let context = log as *const Log as *mut c_void;
        let register = slot::<Register, _>(&hub.object, 0x48);
        let hr = register(
            &hub.object,
            std::ptr::null(),
            kind,
            1,
            enumeration,
            context,
            Some(record),
            &mut token,
        );
        assert_eq!(hr, S_OK);
        assert_ne!(token, 0);
        token
    }

    fn result(hr: HRESULT, out: *const c_void) -> Result<*const Reading, HRESULT> {
        if hr == S_OK {
            Ok(out.cast())
        } else {
            assert!(out.is_null());
            Err(hr)
        }
    }

    fn current(hub: &Hub, kind: u32, device: usize) -> Result<*const Reading, HRESULT> {
        type Current = extern "system" fn(This, u32, *const Device, Out) -> HRESULT;
        let mut out = std::ptr::null();
        let hr = slot::<Current, _>(&hub.object, 0x20)(
            &hub.object,
            kind,
            &hub.devices[device],
            &mut out,
        );
        result(hr, out)
    }

    fn walk(hub: &Hub, offset: usize, from: *const Reading) -> Result<*const Reading, HRESULT> {
        type Walk = extern "system" fn(This, *const Reading, u32, *const Device, Out) -> HRESULT;
        let mut out = std::ptr::null();
        let device = reading(from).device;
        let hr =
            slot::<Walk, _>(&hub.object, offset)(&hub.object, from, GAMEPAD_KIND, device, &mut out);
        result(hr, out)
    }

    fn pad(reading: *const Reading) -> PadState {
        let mut state = PadState::default();
        let get =
            slot::<extern "system" fn(*const Reading, *mut PadState) -> bool, _>(reading, 0xb0);
        assert!(get(reading, &mut state));
        state
    }

    fn stamp(reading: *const Reading) -> (u64, u64) {
        let time = slot::<extern "system" fn(*const Reading) -> u64, _>(reading, 0x28);
        let sequence = slot::<extern "system" fn(*const Reading, u32) -> u64, _>(reading, 0x20);
        (time(reading), sequence(reading, GAMEPAD_KIND))
    }

    fn release(reading: *const Reading) {
        slot::<extern "system" fn(*const Reading) -> u32, _>(reading, 0x10)(reading);
    }

    /// A press that came and went between two reads more than
    /// [`SLOW_READER_US`] apart is answered once, then the pad's real
    /// state; one missed before an unplug does not come back after; each
    /// pad keeps its own.
    // From ProjectLeonida/mandy 0e5e33bc4 + 045bb0fce (sleeps of 3x the
    // bound, for slow machines).
    #[test]
    fn a_slow_reader_gets_a_missed_press_once() {
        let (hub, host) = fake();
        let slow = || std::thread::sleep(Duration::from_micros(3 * SLOW_READER_US));
        let set = |slot: usize, buttons: u32| {
            host.lock().unwrap().pads[slot] = Some(PadState { buttons, ..Default::default() });
            hub.poll();
        };
        let buttons = |slot: usize| {
            let r = current(hub, GAMEPAD_KIND, slot).unwrap();
            let b = pad(r).buttons;
            release(r);
            b
        };
        set(0, 0);
        set(1, 0);
        assert_eq!(buttons(0), 0);
        assert_eq!(buttons(1), 0);
        // A pressed and let go between two slow reads.
        set(0, A);
        set(0, 0);
        slow();
        assert_eq!(buttons(0), A, "the missed press, once");
        assert_eq!(buttons(0), 0, "then the real state");
        slow();
        assert_eq!(buttons(0), 0, "not twice");
        // A quick reader is not given it: it saw the pad often enough.
        set(0, B);
        set(0, 0);
        assert_eq!(buttons(0), 0);
        // Missed, then the pad goes and comes back: not reported after.
        set(0, X);
        set(0, 0);
        host.lock().unwrap().pads[0] = None;
        hub.poll();
        set(0, 0);
        slow();
        assert_eq!(buttons(0), 0, "a press before an unplug stays there");
        // Two pads: each its own press, once.
        assert_eq!(buttons(0), 0);
        set(0, Y);
        set(0, 0);
        set(1, MENU);
        set(1, 0);
        slow();
        assert_eq!(buttons(1), MENU);
        assert_eq!(buttons(0), Y);
        slow();
        assert_eq!((buttons(0), buttons(1)), (0, 0));
    }

    #[test]
    fn ordinal_one_resolves_to_create() {
        let r = HleResolver::new(HostPolicy::none());
        assert_eq!(
            r.classify("GameInput.dll", &ImportSymbol::Ordinal(1)),
            Some(Provenance::Hle)
        );
        assert_eq!(r.classify("GameInput.dll", &ImportSymbol::Ordinal(2)), None);
    }

    #[test]
    fn the_mouse_is_off_unless_asked_for() {
        use std::ffi::OsStr;
        assert!(!mouse_enabled(None));
        assert!(!mouse_enabled(Some(OsStr::new(""))));
        assert!(!mouse_enabled(Some(OsStr::new("0"))));
        assert!(mouse_enabled(Some(OsStr::new("1"))));
    }

    #[test]
    fn mouse_motion_clamps_to_client_and_resets_on_focus_loss() {
        let mut previous = None;
        for (point, delta) in [
            (Some((50, 40)), (0, 0)),
            (Some((30, 10)), (-20, -30)),
            (Some((200, -5)), (69, -10)),
            (Some((201, -8)), (0, 0)),
            (None, (0, 0)),
            (Some((7, 9)), (0, 0)),
        ] {
            let (cursor, motion) = mouse_delta(previous, point, (100, 80));
            assert_eq!(motion, delta);
            previous = cursor;
        }
        // A window of no size (minimised) has no mouse.
        assert_eq!(mouse_delta(Some((1, 1)), Some((2, 2)), (0, 0)), (None, (0, 0)));
    }

    #[test]
    fn mouse_readings_and_callbacks_in_both_pad_modes() {
        for one_pad in [false, true] {
            let (hub, host) = fake_with(one_pad);
            let log = Log::default();
            register(hub, MOUSE_KIND, 2, &log);
            let sample = MouseState {
                buttons: 5,
                position_x: -3,
                ..Default::default()
            };
            host.lock().unwrap().mouse = Some(sample);
            hub.poll();
            let r = current(hub, MOUSE_KIND, MOUSE).unwrap();
            let get =
                slot::<extern "system" fn(*const Reading, *mut MouseState) -> bool, _>(r, 0x80);
            let mut got = MouseState::default();
            assert!(get(r, &mut got));
            assert_eq!(got, sample);
            release(r);

            host.lock().unwrap().mouse = None;
            hub.poll();
            assert_eq!(current(hub, MOUSE_KIND, MOUSE), Err(DEVICE_DISCONNECTED));
            assert!(hub.state().slots[MOUSE].history.is_empty());
            assert_eq!(*log.lock().unwrap(), [(MOUSE, 3, 0), (MOUSE, 0, 3)]);
        }
    }

    #[test]
    fn a_mouse_changes_nothing_for_the_pads() {
        let (hub, host) = fake_with(true);
        let pad = |hub: &Hub| match &hub.state().slots[FALLBACK].history.back().unwrap().value {
            Value::Pad(p) => *p,
            _ => unreachable!(),
        };
        let held = PadState {
            buttons: A,
            right_x: 0.5,
            ..Default::default()
        };
        host.lock().unwrap().pads[0] = Some(held);
        hub.poll();
        let before = pad(hub);
        host.lock().unwrap().mouse = Some(MouseState {
            position_x: 40,
            ..Default::default()
        });
        hub.poll();
        assert_eq!(pad(hub), before);
        assert_eq!(before, held);
    }

    #[test]
    fn pads_connect_report_and_disconnect() {
        let (hub, host) = fake();
        let log = Log::default();
        register(hub, GAMEPAD_KIND, 2, &log);
        // Blocking enumeration ran before registration returned: with no
        // host pad the keyboard's stand-in is the only one.
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);

        host.lock().unwrap().pads[1] = Some(PadState {
            buttons: A,
            left_x: 0.5,
            ..Default::default()
        });
        hub.poll();
        assert_eq!(
            log.lock().unwrap()[1..],
            [(1, STATUS_CONNECTED, 0), (FALLBACK, 0, STATUS_CONNECTED)]
        );

        let first = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(pad(first).buttons, A);
        assert_eq!(pad(first).left_x, 0.5);
        // No change, no new reading.
        hub.poll();
        let again = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(again, first);
        release(again);

        std::thread::sleep(Duration::from_millis(2));
        host.lock().unwrap().pads[1].as_mut().unwrap().buttons = B;
        hub.poll();
        let second = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(pad(second).buttons, B);
        let (t1, s1) = stamp(first);
        let (t2, s2) = stamp(second);
        assert!(t2 > t1 && s2 == s1 + 1);
        assert!(t2 <= now());

        // The title's edge check: previous of current, and back again.
        assert_eq!(walk(hub, 0x30, second), Ok(first));
        assert_eq!(walk(hub, 0x28, first), Ok(second));
        assert_eq!(walk(hub, 0x28, second), Err(READING_NOT_FOUND));
        assert_eq!(walk(hub, 0x30, first), Err(READING_NOT_FOUND));
        for r in [first, first, second, second] {
            release(r);
        }

        host.lock().unwrap().pads[1] = None;
        hub.poll();
        assert_eq!(
            log.lock().unwrap()[3..],
            [(1, 0, STATUS_CONNECTED), (FALLBACK, STATUS_CONNECTED, 0)]
        );
        assert_eq!(current(hub, GAMEPAD_KIND, 1), Err(DEVICE_DISCONNECTED));
        // The stand-in is back, at rest.
        let rest = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(rest), PadState::default());
        release(rest);
    }

    #[test]
    fn keys_feed_the_keyboard_and_the_stand_in_pad() {
        let (hub, host) = fake();
        let log = Log::default();
        register(hub, KEYBOARD_KIND, 2, &log);
        assert_eq!(*log.lock().unwrap(), [(KEYBOARD, STATUS_CONNECTED, 0)]);

        let keys = vec![key(b'W'), key(0x0D), key(b'L'), key(b'C')];
        host.lock().unwrap().keys = keys.clone();
        hub.poll();
        let r = current(hub, KEYBOARD_KIND, KEYBOARD).unwrap();
        let count = slot::<extern "system" fn(*const Reading) -> u32, _>(r, 0x70);
        let state =
            slot::<extern "system" fn(*const Reading, u32, *mut KeyState) -> u32, _>(r, 0x78);
        assert_eq!(count(r), 4);
        let mut got = [KeyState::default(); 8];
        assert_eq!(state(r, 8, got.as_mut_ptr()), 4);
        assert_eq!(got[..4], keys[..]);
        release(r);

        let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(
            pad(r),
            PadState {
                buttons: A,
                left_y: 1.0,
                right_x: 1.0,
                right_trigger: 1.0,
                ..Default::default()
            }
        );
        release(r);
        // A keyboard reading is no gamepad reading.
        assert_eq!(current(hub, GAMEPAD_KIND, KEYBOARD), Err(READING_NOT_FOUND));
    }

    #[test]
    fn a_host_pad_feeds_the_one_pad_which_never_goes() {
        let (hub, host) = fake_with(true);
        let log = Log::default();
        register(hub, GAMEPAD_KIND, 2, &log);
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);
        let pad = |hub: &Hub| match &hub.state().slots[FALLBACK].history.back().unwrap().value {
            Value::Pad(p) => *p,
            _ => unreachable!(),
        };
        host.lock().unwrap().keys = vec![key(b'D')];
        hub.poll();
        assert_eq!(pad(hub).left_x, 1.0);
        // A pad is switched on, in any slot: its input arrives, beside the
        // keyboard's, and no device comes or goes.
        host.lock().unwrap().pads[2] = Some(PadState { buttons: A, left_y: -0.5, ..Default::default() });
        hub.poll();
        let p = pad(hub);
        assert_eq!((p.buttons, p.left_x, p.left_y), (A, 1.0, -0.5));
        let device: *const Device = &hub.devices[FALLBACK];
        set_rumble(device, &[1.0, 0.0, 0.0, 0.0]);
        assert_eq!(host.lock().unwrap().rumble, [(2, u16::MAX, 0)]);
        // And off again.
        host.lock().unwrap().pads[2] = None;
        host.lock().unwrap().keys.clear();
        hub.poll();
        assert_eq!(pad(hub), PadState::default());
        assert_eq!(log.lock().unwrap().len(), 1);
        assert!(!hub.state().slots[2].connected);
    }

    #[test]
    fn async_enumeration_waits_for_the_poll_and_unregistering_stops_callbacks() {
        let (hub, host) = fake();
        let log = Log::default();
        let token = register(hub, GAMEPAD_KIND, ASYNC_ENUMERATION, &log);
        assert!(log.lock().unwrap().is_empty());
        hub.poll();
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);

        let unregister = slot::<extern "system" fn(This, u64, u64) -> bool, _>(&hub.object, 0x68);
        assert!(unregister(&hub.object, token, 5000));
        host.lock().unwrap().pads[0] = Some(PadState::default());
        hub.poll();
        assert_eq!(log.lock().unwrap().len(), 1);
    }

    #[test]
    fn unregistering_waits_for_a_running_callback() {
        use std::sync::atomic::AtomicBool;
        static INSIDE: AtomicBool = AtomicBool::new(false);
        static LEAVE: AtomicBool = AtomicBool::new(false);
        static FROM_INSIDE: AtomicU32 = AtomicU32::new(0);
        extern "system" fn slow(
            token: u64,
            context: *mut c_void,
            _: *const Device,
            _: u64,
            _: u32,
            _: u32,
        ) {
            // From inside its own callback, unregistering fails at once.
            let unregister = slot::<extern "system" fn(This, u64, u64) -> bool, _>(context, 0x68);
            if !unregister(context.cast(), token, 0) {
                FROM_INSIDE.fetch_add(1, Ordering::SeqCst);
            }
            INSIDE.store(true, Ordering::SeqCst);
            while !LEAVE.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        let (hub, host) = fake();
        type Register = extern "system" fn(
            This,
            *const Device,
            u32,
            u32,
            u32,
            *mut c_void,
            Option<DeviceCallback>,
            *mut u64,
        ) -> HRESULT;
        let register = slot::<Register, _>(&hub.object, 0x48);
        let mut token = 0;
        let context = (&raw const hub.object).cast_mut().cast();
        assert_eq!(
            register(&hub.object, std::ptr::null(), GAMEPAD_KIND, 1, 0, context, Some(slow), &mut token),
            S_OK
        );
        host.lock().unwrap().pads[1] = Some(PadState::default());
        let poller = std::thread::spawn(|| hub.poll());
        while !INSIDE.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(1));
        }
        let unregister = slot::<extern "system" fn(This, u64, u64) -> bool, _>(&hub.object, 0x68);
        assert!(!unregister(&hub.object, token, 5000), "times out while it runs");
        let leave = std::thread::spawn(|| {
            std::thread::sleep(Duration::from_millis(50));
            LEAVE.store(true, Ordering::SeqCst);
        });
        let start = Instant::now();
        assert!(unregister(&hub.object, token, u64::MAX), "waits for it");
        assert!(start.elapsed() >= Duration::from_millis(40));
        assert_eq!(FROM_INSIDE.load(Ordering::SeqCst), 1);
        poller.join().unwrap();
        leave.join().unwrap();
    }

    #[test]
    fn devices_are_found_by_id_and_rumble_reaches_the_host() {
        let (hub, host) = fake();
        host.lock().unwrap().pads[2] = Some(PadState::default());
        hub.poll();
        let device = &hub.devices[2] as *const Device;
        let info = slot::<extern "system" fn(*const Device) -> *const u8, _>(device, 0x18);
        // SAFETY: the info has the id at +0x20.
        let id = unsafe { *(info(device).add(0x20) as *const [u8; 32]) };
        assert_ne!(id, [0; 32]);

        type Find = extern "system" fn(This, *const [u8; 32], Out) -> HRESULT;
        let find = slot::<Find, _>(&hub.object, 0x80);
        let mut out = std::ptr::null();
        assert_eq!(find(&hub.object, &id, &mut out), S_OK);
        assert_eq!(out, device.cast());
        assert_eq!(find(&hub.object, &[1; 32], &mut out), DEVICE_NOT_FOUND);
        assert!(out.is_null());

        type Rumble = extern "system" fn(*const Device, *const [f32; 4]);
        let rumble = slot::<Rumble, _>(device, 0x50);
        rumble(device, &[0.5, 1.0, 1.0, 1.0]);
        rumble(&hub.devices[FALLBACK], &[1.0; 4]);
        rumble(device, std::ptr::null());
        assert_eq!(host.lock().unwrap().rumble, [(2, 32767, 65535), (2, 0, 0)]);
    }

    // From eikkapine/victory-amd 803a301c47
    #[test]
    fn pc_keys_map_pc_style_and_the_old_table_stays() {
        let keys = [
            key(b'W'),
            key(0xA0), // Left Shift: A (sprint)
            key(0x20), // Space: X (jump)
            key(b'R'), // R: B (reload)
            key(b'F'), // F: Y (vehicle)
            key(0x09), // Tab: LB (weapon wheel)
            key(b'Q'), // Q: RB (cover)
            key(0xA2), // Left Ctrl: L3 (crouch)
            key(b'C'), // C: R3, not RT
            key(b'E'), // E: D-pad right (interact)
            key(b'Z'), // Z: D-pad down, not LT
            key(b'V'), // V: View (camera)
            key(0x1B), // Esc: Menu
        ];
        let pc = fallback_for(&keys, true);
        assert_eq!(
            pc.buttons,
            A | X | B | Y | LEFT_SHOULDER | RIGHT_SHOULDER | LEFT_STICK | RIGHT_STICK | RIGHT | DOWN | VIEW | MENU
        );
        assert_eq!((pc.left_y, pc.left_trigger, pc.right_trigger), (1.0, 0.0, 0.0));
        // Off, the stand-in's table is the one it always had.
        let old = fallback_for(&keys, false);
        assert_eq!(old.buttons, LEFT_SHOULDER | RIGHT_SHOULDER | LEFT_STICK | VIEW | MENU);
        assert_eq!((old.left_y, old.left_trigger, old.right_trigger), (1.0, 1.0, 1.0));
        assert_eq!(fallback(&keys), old, "VICTORY_KBM_PC is off by default");
    }

    // From eikkapine/victory-amd 803a301c47
    #[test]
    fn mouse_look_pushes_the_right_stick_and_settles() {
        let mut look = MouseLook::default();
        let (rx, ry) = look.step(20, -10, POLL, 1.0, false);
        assert!((0.3..=1.0).contains(&rx), "right: +x, got {rx}");
        assert!((0.15..=1.0).contains(&ry), "up (-dy): +y, got {ry}");
        look.reset();
        let (_, inverted) = look.step(0, -10, POLL, 1.0, true);
        assert!(inverted < -0.15, "inverted y, got {inverted}");
        for _ in 0..40 {
            look.step(0, 0, POLL, 1.0, false);
        }
        assert_eq!(look.step(0, 0, POLL, 1.0, false), (0.0, 0.0));
        let (fine, _) = look.step(1, 0, POLL, 0.3, false);
        assert!(fine > 0.0, "a slow 1-pixel move counts, got {fine}");

        assert!(parse_env_flag("1") && parse_env_flag(" true ") && parse_env_flag("YES"));
        assert!(!parse_env_flag("0") && !parse_env_flag(" 0 ") && !parse_env_flag("false") && !parse_env_flag(""));
    }

    // From eikkapine/victory-amd 803a301c47
    #[test]
    fn mouse_buttons_count_only_presses_made_in_the_window() {
        let mut buttons = MouseButtons::default();
        assert_eq!(buttons.update([true, false, false], true), [false; 3]);
        assert_eq!(buttons.update([true, false, false], true), [false; 3]);
        assert_eq!(buttons.update([false, false, false], true), [false; 3]);
        assert_eq!(buttons.update([true, false, false], false), [false; 3]);
        assert_eq!(buttons.update([true, false, false], true), [false; 3]);
        assert_eq!(buttons.update([false, false, false], true), [false; 3]);
        assert_eq!(buttons.update([true, false, true], true), [true, false, true]);
        assert_eq!(buttons.update([true, false, true], false), [true, false, true]);
        assert_eq!(buttons.update([false, false, false], false), [false; 3]);
    }

    // From eikkapine/victory-amd eb7ca478ec
    #[test]
    fn f_flips_vehicle_keys() {
        let mouse = |aim: bool, fire: bool| PadState {
            left_trigger: if aim { 1.0 } else { 0.0 },
            right_trigger: if fire { 1.0 } else { 0.0 },
            ..Default::default()
        };
        let go = |k: &[KeyState], m, c| in_car_with(k, fallback_for(k, true), m, c, RIGHT_SHOULDER, RIGHT_TRIGGER_INPUT);
        // On foot: W is the stick only; mouse buttons stay triggers.
        let (pad, m, car) = go(&[key(b'W')], mouse(true, true), (false, false));
        assert_eq!((pad.right_trigger, pad.left_y, m.left_trigger, car), (0.0, 1.0, 1.0, (false, false)));
        // F pressed: in; F held does not flip back.
        let (_, _, car) = go(&[key(b'F')], mouse(false, false), car);
        assert_eq!(car, (true, true));
        let (_, _, car) = go(&[key(b'F')], mouse(false, false), car);
        assert_eq!(car, (true, true));
        // In: W gas, S brake; right button aims (RB), left fires (RT) only while aiming.
        let (pad, m, car) = go(&[key(b'W')], mouse(false, true), car);
        assert_eq!((pad.right_trigger, pad.left_trigger, m.right_trigger, m.buttons), (1.0, 0.0, 0.0, 0));
        let (pad, m, car) = go(&[key(b'S')], mouse(true, false), car);
        assert_eq!((pad.left_trigger, m.left_trigger, m.right_trigger, m.buttons), (1.0, 0.0, 0.0, RIGHT_SHOULDER));
        let (_, m, car) = go(&[], mouse(true, true), car);
        assert_eq!((m.right_trigger, m.buttons), (1.0, RIGHT_SHOULDER));
        // F again: out.
        let (_, _, car) = go(&[key(b'F')], mouse(false, false), car);
        assert!(!car.0);
        // Aim and fire inputs by name; anything else keeps the default.
        assert_eq!(car_input_from(" lt ", A), LEFT_TRIGGER_INPUT);
        assert_eq!(car_input_from("RT", A), RIGHT_TRIGGER_INPUT);
        assert_eq!(car_input_from("lb", A), LEFT_SHOULDER);
        assert_eq!(car_input_from("", RIGHT_SHOULDER), RIGHT_SHOULDER);
        assert_eq!(car_input_from("nonsense", B), B);
    }

    // From eikkapine/victory-amd eb7ca478ec
    #[test]
    fn the_weapon_wheel_stays_open_a_moment_after_the_last_notch() {
        assert!(!wheel_open_at(0, 5_000));
        assert!(wheel_open_at(1_000, 1_000));
        assert!(wheel_open_at(1_000, 1_000 + WHEEL_OPEN_MS - 1));
        assert!(!wheel_open_at(1_000, 1_000 + WHEEL_OPEN_MS));
    }

    // From eikkapine/victory-amd 803a301c47
    #[test]
    fn the_mouse_share_joins_the_one_pad_beside_a_controller() {
        let (hub, host) = fake_with(true);
        {
            let mut h = host.lock().unwrap();
            h.keys = vec![key(b'W')];
            h.look = PadState { buttons: RIGHT_STICK, left_trigger: 1.0, right_x: 0.75, right_y: -0.25, ..Default::default() };
            h.pads[1] = Some(PadState { buttons: A, right_trigger: 0.5, left_x: -1.0, ..Default::default() });
        }
        hub.poll();
        let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        let got = pad(r);
        assert_eq!(got.buttons, A | RIGHT_STICK);
        assert_eq!(
            (got.left_x, got.left_y, got.left_trigger, got.right_trigger, got.right_x, got.right_y),
            (-1.0, 1.0, 1.0, 0.5, 0.75, -0.25)
        );
        release(r);
        assert_eq!(host.lock().unwrap().look_active.last(), Some(&true));
    }

    // From eikkapine/victory-amd 803a301c47
    #[test]
    fn a_controller_with_its_own_device_lets_go_of_the_mouse() {
        let (hub, host) = fake_with(false);
        host.lock().unwrap().pads[0] = Some(PadState { buttons: A, ..Default::default() });
        hub.poll();
        assert_eq!(host.lock().unwrap().look_active.last(), Some(&false));
        host.lock().unwrap().pads[0] = None;
        hub.poll();
        assert_eq!(host.lock().unwrap().look_active.last(), Some(&true));
    }
}

/// What the player did, kept and played again, so that a run reaches a
/// scene no fixed input gets to (behind the dormitory's door) without a
/// hand on the pad. `VICTORY_INPUT_RECORD=<file>` writes every change of
/// the host's pads, keys and mouse with the milliseconds since the first
/// poll; `VICTORY_INPUT_REPLAY=<file>` feeds that back instead of the host
/// (the host is not read while it lasts; after its last line, the last
/// state stays). Lines: `<ms>|<pad 0>|..|<pad 3>|<keys>|<mouse>`, a pad
/// `-` or `buttons,lt,rt,lx,ly,rx,ry`, keys `scan:char:vk:dead` joined by
/// `;`, the mouse `-` or `buttons,x,y`.
mod taped {
    use super::{KeyState, MouseState, PADS, PadState};
    use std::io::{BufRead, Write};
    use std::sync::{LazyLock, Mutex};
    use std::time::Instant;

    type Frame = ([Option<PadState>; PADS], Vec<KeyState>, Option<MouseState>);

    struct Recorder {
        out: std::io::BufWriter<std::fs::File>,
        last: String,
        flushed: Instant,
    }

    static FIRST: LazyLock<Instant> = LazyLock::new(Instant::now);

    static RECORD: LazyLock<Option<Mutex<Recorder>>> = LazyLock::new(|| {
        let path = std::env::var_os("VICTORY_INPUT_RECORD")?;
        match std::fs::File::create(&path) {
            Ok(f) => {
                tracing::info!(?path, "recording the player's input (VICTORY_INPUT_RECORD)");
                Some(Mutex::new(Recorder { out: std::io::BufWriter::new(f), last: String::new(), flushed: Instant::now() }))
            }
            Err(e) => {
                tracing::warn!(?path, error = %e, "VICTORY_INPUT_RECORD: cannot create the file");
                None
            }
        }
    });

    static REPLAY: LazyLock<Option<Vec<(u64, Frame)>>> = LazyLock::new(|| {
        let path = std::env::var_os("VICTORY_INPUT_REPLAY")?;
        let file = match std::fs::File::open(&path) {
            Ok(f) => f,
            Err(e) => {
                tracing::warn!(?path, error = %e, "VICTORY_INPUT_REPLAY: cannot open the file");
                return None;
            }
        };
        let tape: Vec<(u64, Frame)> = std::io::BufReader::new(file).lines().map_while(Result::ok).filter_map(|l| parse(&l)).collect();
        tracing::info!(?path, lines = tape.len(), "playing the player's input again (VICTORY_INPUT_REPLAY)");
        Some(tape)
    });

    /// `VICTORY_INPUT_REPLAY_ANCHOR=<tape ms>:<file>`: the tape waits for the
    /// file to appear (a watcher writes it when the screen shows what the
    /// recording showed at `<tape ms>`), then plays from `<tape ms>` on.
    /// Loading times differ by tens of seconds between runs, and a press
    /// that came during a load was lost: the recording's own clock left
    /// the replay elsewhere. Until then the host-less pad is fed, with
    /// `VICTORY_AUTO_PRESS` to get through the opening screens.
    static ANCHOR: LazyLock<Option<(u64, String)>> = LazyLock::new(|| {
        let text = std::env::var("VICTORY_INPUT_REPLAY_ANCHOR").ok()?;
        let (ms, file) = text.split_once(':')?;
        Some((ms.parse().ok()?, file.to_string()))
    });

    /// When the anchor was seen; when the file was last looked for.
    static ANCHORED: LazyLock<Mutex<(Option<Instant>, Instant)>> = LazyLock::new(|| Mutex::new((None, Instant::now())));

    /// Whether the tape plays now: `VICTORY_AUTO_PRESS` presses nothing then.
    pub(super) fn playing() -> bool {
        REPLAY.is_some() && (ANCHOR.is_none() || ANCHORED.lock().unwrap_or_else(std::sync::PoisonError::into_inner).0.is_some())
    }

    fn pad_text(p: &Option<PadState>) -> String {
        match p {
            None => "-".into(),
            Some(p) => format!(
                "{},{},{},{},{},{},{}",
                p.buttons, p.left_trigger, p.right_trigger, p.left_x, p.left_y, p.right_x, p.right_y
            ),
        }
    }

    fn text(frame: &Frame) -> String {
        let pads: Vec<String> = frame.0.iter().map(pad_text).collect();
        let keys: Vec<String> = frame
            .1
            .iter()
            .map(|k| format!("{}:{}:{}:{}", k.scan_code, k.code_point, k.virtual_key, u8::from(k.dead_key)))
            .collect();
        let mouse = match &frame.2 {
            None => "-".into(),
            Some(m) => format!("{},{},{}", m.buttons, m.position_x, m.position_y),
        };
        format!("{}|{}|{}", pads.join("|"), keys.join(";"), mouse)
    }

    fn parse(line: &str) -> Option<(u64, Frame)> {
        let mut parts = line.split('|');
        let ms = parts.next()?.parse().ok()?;
        let mut pads = [None; PADS];
        for pad in &mut pads {
            let t = parts.next()?;
            if t != "-" {
                let v: Vec<f32> = t.split(',').map(|x| x.parse().ok()).collect::<Option<_>>()?;
                if v.len() != 7 {
                    return None;
                }
                *pad = Some(PadState {
                    buttons: v[0] as u32,
                    left_trigger: v[1],
                    right_trigger: v[2],
                    left_x: v[3],
                    left_y: v[4],
                    right_x: v[5],
                    right_y: v[6],
                });
            }
        }
        let keys = parts
            .next()?
            .split(';')
            .filter(|k| !k.is_empty())
            .map(|k| {
                let v: Vec<u32> = k.split(':').map(|x| x.parse().ok()).collect::<Option<_>>()?;
                (v.len() == 4).then(|| KeyState {
                    scan_code: v[0],
                    code_point: v[1],
                    virtual_key: v[2] as u8,
                    dead_key: v[3] != 0,
                })
            })
            .collect::<Option<Vec<_>>>()?;
        let m = parts.next()?;
        let mouse = if m == "-" {
            None
        } else {
            let v: Vec<i64> = m.split(',').map(|x| x.parse().ok()).collect::<Option<_>>()?;
            (v.len() == 3).then(|| MouseState { buttons: v[0] as u32, position_x: v[1], position_y: v[2], ..Default::default() })?.into()
        };
        Some((ms, (pads, keys, mouse)))
    }

    /// The host's input as read, or what the tape says now; noted when recording.
    pub(super) fn through(pads: [Option<PadState>; PADS], keys: Vec<KeyState>, mouse: Option<MouseState>) -> Frame {
        let mut ms = FIRST.elapsed().as_millis() as u64;
        if let Some(tape) = REPLAY.as_ref() {
            if let Some((tape_ms, file)) = ANCHOR.as_ref() {
                let mut at = ANCHORED.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                if at.0.is_none() && at.1.elapsed().as_millis() >= 100 {
                    at.1 = Instant::now();
                    if std::path::Path::new(file).exists() {
                        tracing::info!(tape_ms, "the replay's anchor is seen: the tape plays on from there (VICTORY_INPUT_REPLAY_ANCHOR)");
                        at.0 = Some(Instant::now());
                    }
                }
                match at.0 {
                    // (Until then the host-less pad, with `VICTORY_AUTO_PRESS`.)
                    None => return ([None; PADS], Vec::new(), None),
                    Some(seen) => ms = tape_ms + seen.elapsed().as_millis() as u64,
                }
            }
            let at = tape.partition_point(|(t, _)| *t <= ms);
            if at > 0 {
                return tape[at - 1].1.clone();
            }
            return ([None; PADS], Vec::new(), None);
        }
        let frame = (pads, keys, mouse);
        if let Some(rec) = RECORD.as_ref() {
            let mut r = rec.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let line = text(&frame);
            if line != r.last {
                let _ = writeln!(r.out, "{ms}|{line}");
                r.last = line;
            }
            if r.flushed.elapsed().as_secs() >= 1 {
                let _ = r.out.flush();
                r.flushed = Instant::now();
            }
        }
        frame
    }

    #[cfg(test)]
    mod tests {
        #[test]
        fn a_line_reads_back_as_written() {
            let pad = super::PadState { buttons: 4, left_trigger: 0.5, right_trigger: 0.0, left_x: -0.25, left_y: 1.0, right_x: 0.0, right_y: -1.0 };
            let key = super::KeyState { scan_code: 0x11, code_point: 'w' as u32, virtual_key: b'W', dead_key: false };
            let mouse = super::MouseState { buttons: 1, position_x: -5, position_y: 12, ..Default::default() };
            let frame = ([Some(pad), None, None, None], vec![key, key], Some(mouse));
            let line = format!("1234|{}", super::text(&frame));
            assert_eq!(super::parse(&line), Some((1234, frame)));
            let empty = ([None; super::PADS], Vec::new(), None);
            assert_eq!(super::parse(&format!("7|{}", super::text(&empty))), Some((7, empty)));
        }
    }
}
