//! The title's startup intro video skipped (`VICTORY_SKIP_INTRO=1`, off by
//! default).
//!
//! From eikkapine/victory-amd 803a301c47 (eikkapine; GPL-3.0), its
//! `skip_intro` module in `apps/victory/src/run.rs`, as it is there: the
//! title's imports of `Bink2Scarlett.dll!BinkWait` and `BinkNextFrame` are
//! bound to wrappers. Until the title has entered its 3D world
//! ([`crate::world_entered`]), after each real `BinkNextFrame` the video's
//! frame number (+0x0C) is set to its frame count (+0x08), so the video ends
//! at once, and `BinkWait` answers 0 (show the next frame now). Once the
//! world is entered both call the DLL as before: story videos play.
//!
//! Ours on top: which `Bink2Scarlett.dll` exports the title imports is
//! recorded at binding whether the switch is on or not ([`report`]); with
//! it on, `BinkOpen`, `BinkOpenWithOptions`, `BinkDoFrame` and `BinkClose`
//! get wrappers that only log (the first call of each, and the files
//! opened), and the first call of every wrapped export is logged, so a run
//! tells what the title uses. Nothing here writes a file.

use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

use victory_loader::{ImportResolver, Provenance, Resolution};
use victory_pe::ImportSymbol;

const BINK_DLL: &str = "Bink2Scarlett.dll";
// Standard Bink 2 header layout (verified upstream against Bink2Scarlett.dll):
// +0x00 Width (u32), +0x04 Height (u32), +0x08 Frames (u32), +0x0C FrameNum (u32).
const OFF_FRAMES: usize = 0x08;
const OFF_FRAME_NUM: usize = 0x0C;
// `BinkOpen` flags under which the name is not a file name.
const BINKFILEHANDLE: u32 = 0x0080_0000;
const BINKFROMMEMORY: u32 = 0x0400_0000;
/// Opens logged by name, at most.
const OPENS_LOGGED: u32 = 32;

/// Whether `VICTORY_SKIP_INTRO=1`.
pub fn enabled() -> bool {
    std::env::var_os("VICTORY_SKIP_INTRO").is_some_and(|v| v == "1")
}

/// The wrapped exports, by index: name, the DLL's own address, first call seen.
const WRAPPED: [&str; 6] = ["BinkWait", "BinkNextFrame", "BinkOpen", "BinkOpenWithOptions", "BinkDoFrame", "BinkClose"];
const WAIT: usize = 0;
const NEXT_FRAME: usize = 1;
const OPEN: usize = 2;
const OPEN_WITH_OPTIONS: usize = 3;
const DO_FRAME: usize = 4;
const CLOSE: usize = 5;
static REAL: [AtomicUsize; 6] = [const { AtomicUsize::new(0) }; 6];
static CALLED: [AtomicBool; 6] = [const { AtomicBool::new(false) }; 6];
static OPENS: AtomicU32 = AtomicU32::new(0);

/// The title's imports of the DLL, by name (`#n` by ordinal), each once.
static IMPORTED: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn first_call(i: usize) {
    if !CALLED[i].swap(true, Ordering::Relaxed) {
        tracing::info!(
            world_entered = crate::world_entered(),
            "skip-intro: first call of {BINK_DLL}!{}",
            WRAPPED[i]
        );
    }
}

fn real(i: usize) -> usize {
    REAL[i].load(Ordering::Acquire)
}

/// What `BinkNextFrame` leaves of the video before the world: the frame
/// number moved to the frame count (`Some(from)`), or `None` if left alone.
fn fast_forward(frames: u32, frame_num: &mut u32) -> Option<u32> {
    if (2..=100_000).contains(&frames) && *frame_num < frames {
        let from = *frame_num;
        *frame_num = frames;
        Some(from)
    } else {
        None
    }
}

unsafe extern "system" fn bink_wait(bink: *mut u8) -> i32 {
    first_call(WAIT);
    if !crate::world_entered() {
        return 0;
    }
    let f = real(WAIT);
    if f == 0 {
        return 0;
    }
    // SAFETY: the DLL's own `BinkWait`.
    let real: unsafe extern "system" fn(*mut u8) -> i32 = unsafe { std::mem::transmute(f) };
    unsafe { real(bink) }
}

unsafe extern "system" fn bink_next_frame(bink: *mut u8) {
    first_call(NEXT_FRAME);
    let f = real(NEXT_FRAME);
    if f != 0 {
        // SAFETY: the DLL's own `BinkNextFrame`.
        let real: unsafe extern "system" fn(*mut u8) = unsafe { std::mem::transmute(f) };
        unsafe { real(bink) };
    }
    if crate::world_entered() || bink.is_null() {
        return;
    }
    // SAFETY: a live Bink handle whose `Frames` (+0x08) and `FrameNum`
    // (+0x0C) are u32 fields.
    unsafe {
        let frames = bink.add(OFF_FRAMES).cast::<u32>().read_unaligned();
        let at = bink.add(OFF_FRAME_NUM).cast::<u32>();
        let mut frame_num = at.read_unaligned();
        if let Some(from) = fast_forward(frames, &mut frame_num) {
            at.write_unaligned(frame_num);
            tracing::info!(frames, from, "skip-intro: fast-forwarded startup Bink video (VICTORY_SKIP_INTRO=1)");
        }
    }
}

/// `name` as text when `flags` say it is a file name (at most 260 bytes).
///
/// # Safety
/// Without those flags `name` is null or a NUL-terminated string.
unsafe fn file_name(name: *const u8, flags: u32) -> String {
    if name.is_null() || flags & (BINKFILEHANDLE | BINKFROMMEMORY) != 0 {
        return String::from("(not a file name)");
    }
    let mut len = 0;
    // SAFETY: a NUL-terminated string, read up to its NUL or 260 bytes.
    while len < 260 && unsafe { name.add(len).read() } != 0 {
        len += 1;
    }
    // SAFETY: the `len` bytes just read.
    String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(name, len) }).into_owned()
}

/// Logs an open: the file and its frame count.
///
/// # Safety
/// As [`file_name`]; `bink` is null or a live Bink handle.
unsafe fn opened(export: usize, name: *const u8, flags: u32, bink: *mut u8) {
    if OPENS.fetch_add(1, Ordering::Relaxed) >= OPENS_LOGGED {
        return;
    }
    // SAFETY: as the caller promises.
    let file = unsafe { file_name(name, flags) };
    let frames = if bink.is_null() {
        0
    } else {
        // SAFETY: a live handle's `Frames` field.
        unsafe { bink.add(OFF_FRAMES).cast::<u32>().read_unaligned() }
    };
    tracing::info!(
        world_entered = crate::world_entered(),
        flags = format_args!("{flags:#x}"),
        frames,
        opened = !bink.is_null(),
        "skip-intro: {BINK_DLL}!{} {file}",
        WRAPPED[export]
    );
}

unsafe extern "system" fn bink_open(name: *const u8, flags: u32) -> *mut u8 {
    first_call(OPEN);
    let f = real(OPEN);
    if f == 0 {
        return std::ptr::null_mut();
    }
    // SAFETY: the DLL's own `BinkOpen`.
    let real: unsafe extern "system" fn(*const u8, u32) -> *mut u8 = unsafe { std::mem::transmute(f) };
    let bink = unsafe { real(name, flags) };
    // SAFETY: the title's arguments, which the DLL just took.
    unsafe { opened(OPEN, name, flags, bink) };
    bink
}

unsafe extern "system" fn bink_open_with_options(name: *const u8, options: *const c_void, flags: u32) -> *mut u8 {
    first_call(OPEN_WITH_OPTIONS);
    let f = real(OPEN_WITH_OPTIONS);
    if f == 0 {
        return std::ptr::null_mut();
    }
    // SAFETY: the DLL's own `BinkOpenWithOptions`.
    let real: unsafe extern "system" fn(*const u8, *const c_void, u32) -> *mut u8 = unsafe { std::mem::transmute(f) };
    let bink = unsafe { real(name, options, flags) };
    // SAFETY: as in `bink_open`.
    unsafe { opened(OPEN_WITH_OPTIONS, name, flags, bink) };
    bink
}

unsafe extern "system" fn bink_do_frame(bink: *mut u8) -> i32 {
    first_call(DO_FRAME);
    let f = real(DO_FRAME);
    if f == 0 {
        return 0;
    }
    // SAFETY: the DLL's own `BinkDoFrame`.
    let real: unsafe extern "system" fn(*mut u8) -> i32 = unsafe { std::mem::transmute(f) };
    unsafe { real(bink) }
}

unsafe extern "system" fn bink_close(bink: *mut u8) {
    first_call(CLOSE);
    let f = real(CLOSE);
    if f != 0 {
        // SAFETY: the DLL's own `BinkClose`.
        let real: unsafe extern "system" fn(*mut u8) = unsafe { std::mem::transmute(f) };
        unsafe { real(bink) };
    }
}

/// The wrapper of [`WRAPPED`]`[i]`.
fn hook(i: usize) -> usize {
    match i {
        WAIT => bink_wait as *const () as usize,
        NEXT_FRAME => bink_next_frame as *const () as usize,
        OPEN => bink_open as *const () as usize,
        OPEN_WITH_OPTIONS => bink_open_with_options as *const () as usize,
        DO_FRAME => bink_do_frame as *const () as usize,
        _ => bink_close as *const () as usize,
    }
}

/// Records the title's imports of `Bink2Scarlett.dll` and, when `active`
/// (`VICTORY_SKIP_INTRO=1`), binds the exports above to their wrappers;
/// everything else binds as `inner` has it.
pub struct SkipIntroResolver<'a> {
    pub inner: &'a dyn ImportResolver,
    pub active: bool,
}

impl ImportResolver for SkipIntroResolver<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        let resolved = self.inner.resolve(dll, symbol);
        if !dll.eq_ignore_ascii_case(BINK_DLL) {
            return resolved;
        }
        let name = match symbol {
            ImportSymbol::Name { name, .. } => name.clone(),
            ImportSymbol::Ordinal(o) => format!("#{o}"),
        };
        {
            let mut imported = IMPORTED.lock().unwrap_or_else(|e| e.into_inner());
            if !imported.contains(&name) {
                imported.push(name.clone());
            }
        }
        if !self.active {
            return resolved;
        }
        let Resolution::Found { address, .. } = resolved else {
            return resolved;
        };
        let Some(i) = WRAPPED.iter().position(|w| *w == name) else {
            return resolved;
        };
        REAL[i].store(address, Ordering::Release);
        Resolution::Found {
            address: hook(i),
            provenance: Provenance::Hle,
        }
    }
}

/// After binding: says which `Bink2Scarlett.dll` exports the title imports
/// and, with the switch on, which of them are wrapped; starts the world
/// watch the switch needs.
pub fn report(active: bool) {
    let imported = IMPORTED.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if imported.is_empty() {
        println!("bink           the title imports nothing of {BINK_DLL}");
        tracing::info!("skip-intro: the title imports nothing of {BINK_DLL}");
    } else {
        println!("bink           {} imports of {BINK_DLL}: {}", imported.len(), imported.join(", "));
        tracing::info!(count = imported.len(), "skip-intro: the title imports {BINK_DLL}!{}", imported.join(", "));
    }
    if !active {
        return;
    }
    let wrapped: Vec<&str> = WRAPPED
        .iter()
        .zip(&REAL)
        .filter(|(_, r)| r.load(Ordering::Acquire) != 0)
        .map(|(w, _)| *w)
        .collect();
    tracing::info!(
        "skip-intro: enabled for startup Bink videos (VICTORY_SKIP_INTRO=1); wrapped: {}",
        if wrapped.is_empty() { "none".to_owned() } else { wrapped.join(", ") }
    );
    println!("skip intro     on; wrapped: {}", if wrapped.is_empty() { "none".to_owned() } else { wrapped.join(", ") });
    if real(NEXT_FRAME) == 0 {
        tracing::warn!(
            "skip-intro: the title does not import {BINK_DLL}!BinkNextFrame (or it did not resolve): the intro cannot be fast-forwarded this way"
        );
    }
    crate::world::watch();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_video_ends_at_once() {
        let mut n = 3;
        assert_eq!(fast_forward(300, &mut n), Some(3));
        assert_eq!(n, 300);
        // At its end already, or not a real count: left alone.
        assert_eq!(fast_forward(300, &mut n), None);
        let mut n = 0;
        assert_eq!(fast_forward(1, &mut n), None);
        assert_eq!(fast_forward(200_000, &mut n), None);
        assert_eq!(n, 0);
    }

    #[test]
    fn imports_are_recorded_and_wrapped_only_when_on() {
        struct Dll;
        impl ImportResolver for Dll {
            fn resolve(&self, _: &str, _: &ImportSymbol) -> Resolution {
                Resolution::Found {
                    address: 0x1234,
                    provenance: Provenance::Title,
                }
            }
        }
        let name = |n: &str| ImportSymbol::Name {
            hint: 0,
            name: n.to_owned(),
        };
        let off = SkipIntroResolver { inner: &Dll, active: false };
        assert!(matches!(
            off.resolve("bink2scarlett.dll", &name("BinkNextFrame")),
            Resolution::Found { address: 0x1234, .. }
        ));
        let on = SkipIntroResolver { inner: &Dll, active: true };
        assert!(matches!(
            on.resolve("Bink2Scarlett.dll", &name("BinkNextFrame")),
            Resolution::Found { address, provenance: Provenance::Hle } if address == hook(NEXT_FRAME)
        ));
        assert_eq!(real(NEXT_FRAME), 0x1234);
        assert!(matches!(
            on.resolve("Bink2Scarlett.dll", &name("BinkSetVolume")),
            Resolution::Found { address: 0x1234, .. }
        ));
        assert!(matches!(on.resolve("other.dll", &name("BinkWait")), Resolution::Found { address: 0x1234, .. }));
        let imported = IMPORTED.lock().unwrap().clone();
        assert!(imported.iter().any(|n| n == "BinkNextFrame"));
        assert!(imported.iter().any(|n| n == "BinkSetVolume"));
        assert!(!imported.iter().any(|n| n == "BinkWait"), "other DLLs' imports are not Bink's");
    }
}
