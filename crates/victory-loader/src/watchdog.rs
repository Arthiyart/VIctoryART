//! The title's watchdog (`VICTORY_NO_WATCHDOG`, on unless `=0`): two places
//! in the title's code changed at load so that a run that is merely slow is
//! not ended by the title itself.
//!
//! Brought over from github.com/rorodev6/victory-nvidia-megafork
//! (trustno1-coder, commit afd84de1, "Loader: render scale, own upscaler and
//! watchdog title patches", `crates/victory-loader/src/hooks.rs`, itself
//! from vitutu1/victory-perf and ZigZagBoi1/ScarlettPort), GPL-3.0-or-later.
//! Only the watchdog part: the offsets, the bytes compared and the bytes
//! written are that commit's. There the switch was off unless set; here it
//! is on unless `VICTORY_NO_WATCHDOG=0`.
//!
//! What the title does (game_scarlett_master.exe 1.0.2.1, image offsets): a
//! watchdog thread ends the process on purpose when the main thread has not
//! advanced for about 30 one-second ticks. At +0x2215c27 it loads a handler
//! pointer, calls it if set, and after the call (or without a handler)
//! writes 0 to address 0 at +0x2215c35 and has an `int3` at +0x2215c40; the
//! handler's own write to address 0 is at +0x23cf683. Under us a cold
//! shader or pipeline build can stall the main thread that long, and the
//! run ended with `unhandled exception 0xc0000005 at ...+0x2215c35 (write
//! 0x0)` twice and at `+0x23cf683` once.
//!
//! Here the load of the handler pointer becomes a jump to +0x2215c41, where
//! the watchdog's loop goes on, and the handler's write becomes a NOP of the
//! same length in case something else calls it. Nothing is written unless
//! the executable's BLAKE3 starts with [`BUILD`] and both places hold
//! exactly the bytes expected; otherwise the title is left as it is and one
//! warning says so.

use crate::frame_rate::Patched;
use crate::resolution::Site;

/// The switch's name.
pub const SWITCH: &str = "VICTORY_NO_WATCHDOG";

/// First 16 hex digits of the BLAKE3 of the Series X 1.0.2.1 executable,
/// the only build these offsets are for.
pub const BUILD: &str = "b99f876b74d4a77f";

/// Whether the watchdog is to be disarmed: yes unless `VICTORY_NO_WATCHDOG=0`.
pub fn asked() -> bool {
    wanted(std::env::var(SWITCH).ok().as_deref())
}

/// Unset or anything but `0`: disarm. `0`: leave the title as it is.
pub fn wanted(value: Option<&str>) -> bool {
    value.is_none_or(|v| v.trim() != "0")
}

/// The watchdog's check, at the load of its handler pointer: `mov rax,
/// [rip+disp32]`. The call of the handler and the fallback fault follow it,
/// up to +0x2215c41.
pub const CALL: Site = Site {
    at: 0x2215c27,
    what: "watchdog: the handler's call and the fallback fault",
    bytes: &[0x48, 0x8b, 0x05, 0x1a, 0x07, 0xfa, 0x04],
};

/// What goes at [`CALL`]: `jmp +0x18` (to +0x2215c41, the loop's normal
/// path), then five NOPs.
pub const CALL_CODE: [u8; 7] = [0xeb, 0x18, 0x90, 0x90, 0x90, 0x90, 0x90];

/// The handler's deliberate fault: `mov dword ptr [0], imm32`.
pub const HANDLER: Site = Site {
    at: 0x23cf683,
    what: "watchdog: the handler's deliberate fault",
    bytes: &[0xc7, 0x04, 0x25, 0x00, 0x00, 0x00, 0x00, 0x21, 0xd4, 0x8b, 0x4d],
};

/// What goes at [`HANDLER`]: one eleven-byte NOP.
pub const HANDLER_CODE: [u8; 11] = [0x66, 0x66, 0x2e, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00];

/// The places changed and what is written at each.
pub const SITES: [(&Site, &[u8]); 2] = [(&CALL, &CALL_CODE), (&HANDLER, &HANDLER_CODE)];

/// Whether `hash` (the executable's BLAKE3 in hex) is the build the offsets
/// are for.
pub fn is_build(hash: &str) -> bool {
    hash.starts_with(BUILD)
}

/// Writes each site's code if every site of `sites` holds its expected
/// bytes; if one does not, none is written. `Done` only when all are.
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped and no thread runs its
/// code yet.
#[cfg(windows)]
pub unsafe fn write_all(base: usize, size: usize, sites: &[(&Site, &[u8])]) -> Patched {
    for (site, code) in sites {
        if code.len() != site.bytes.len() {
            return Patched::Failed("replacement not as long as the bytes compared");
        }
        // SAFETY: the caller's promise.
        let found = unsafe { crate::resolution::matches(base, size, site) };
        if found != Patched::Done {
            return found;
        }
    }
    for (site, code) in sites {
        // SAFETY: the caller's promise; compared again before it is written.
        let done = unsafe { crate::resolution::write(base, size, site, code) };
        if done != Patched::Done {
            return done;
        }
    }
    Patched::Done
}

/// Disarms the title's watchdog in the image of `size` bytes mapped at
/// `base` (offsets are from `base`, wherever the image was mapped), unless
/// the switch says not to. `hash` is the executable's BLAKE3 in hex. One
/// line in the log: what was patched, or why nothing was. Whether it was
/// patched.
///
/// # Safety
/// The image stays mapped and no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize, hash: &str) -> bool {
    if !asked() {
        tracing::info!("watchdog: {SWITCH}=0, the title's watchdog left as it is");
        return false;
    }
    if !is_build(hash) {
        tracing::warn!(
            hash,
            "watchdog: not patched, the offsets are for the 1.0.2.1 executable ({BUILD}) and this is another build; the title's watchdog can end a slow run"
        );
        return false;
    }
    // SAFETY: the caller's promise.
    match unsafe { write_all(base, size, &SITES) } {
        Patched::Done => {
            tracing::info!(
                call = format_args!("{:#x}", CALL.at),
                handler = format_args!("{:#x}", HANDLER.at),
                "watchdog: patched, the title no longer ends a slow run (jump over the handler's call and the fallback fault, the handler's fault a NOP; {SWITCH}=0 leaves it)"
            );
            true
        }
        Patched::Differs => {
            tracing::warn!("watchdog: not patched, the title's bytes at +{:#x} or +{:#x} are not the ones expected; nothing written", CALL.at, HANDLER.at);
            false
        }
        Patched::Failed(why) => {
            tracing::warn!(why, "watchdog: not patched");
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_on_unless_zero() {
        assert!(wanted(None));
        assert!(wanted(Some("1")));
        assert!(wanted(Some("")));
        assert!(!wanted(Some("0")));
        assert!(!wanted(Some(" 0 ")));
    }

    #[test]
    fn only_the_retail_build() {
        assert!(is_build("b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93"));
        assert!(!is_build("c99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93"));
        assert!(!is_build(""));
    }

    /// The jump lands just past the fallback fault (an 11-byte store at
    /// +0x2215c35, the address the runs stopped at, and an `int3` after it).
    #[test]
    fn the_codes_are_as_long_and_the_jump_lands_past_the_fault() {
        for (site, code) in SITES {
            assert_eq!(site.bytes.len(), code.len());
        }
        assert_eq!(CALL_CODE[0], 0xeb);
        let lands = CALL.at + 2 + CALL_CODE[1] as usize;
        assert_eq!(lands, 0x2215c41);
        assert_eq!(lands, 0x2215c35 + 11 + 1);
        assert!((CALL.at + 2..lands).contains(&0x2215c35));
    }

    #[cfg(windows)]
    #[test]
    fn sites_are_written_only_when_all_hold_their_bytes() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect};
        const SIZE: usize = 0x1000;
        let call = Site { at: 0x100, what: "test", bytes: CALL.bytes };
        let handler = Site { at: 0x800, what: "test", bytes: HANDLER.bytes };
        let sites: [(&Site, &[u8]); 2] = [(&call, &CALL_CODE), (&handler, &HANDLER_CODE)];
        // SAFETY: fresh memory of our own, read-only to code as the image's is.
        unsafe {
            let place = VirtualAlloc(std::ptr::null(), SIZE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) as *mut u8;
            assert!(!place.is_null());
            let base = place as usize;
            let at = |offset: usize, len: usize| std::slice::from_raw_parts(place.add(offset), len).to_vec();
            let mut old = 0;

            // The second place holds other bytes: neither is written.
            std::ptr::copy_nonoverlapping(call.bytes.as_ptr(), place.add(call.at), call.bytes.len());
            std::ptr::copy_nonoverlapping(handler.bytes.as_ptr(), place.add(handler.at), handler.bytes.len());
            *place.add(handler.at + 7) ^= 1;
            let before = at(0, SIZE);
            VirtualProtect(place.cast(), SIZE, PAGE_EXECUTE_READ, &mut old);
            assert_eq!(write_all(base, SIZE, &sites), Patched::Differs);
            assert_eq!(at(0, SIZE), before);

            // Both hold their bytes: both are written, and nothing else.
            VirtualProtect(place.cast(), SIZE, PAGE_READWRITE, &mut old);
            *place.add(handler.at + 7) ^= 1;
            VirtualProtect(place.cast(), SIZE, PAGE_EXECUTE_READ, &mut old);
            assert_eq!(write_all(base, SIZE, &sites), Patched::Done);
            assert_eq!(at(call.at, CALL_CODE.len()), CALL_CODE);
            assert_eq!(at(handler.at, HANDLER_CODE.len()), HANDLER_CODE);
            let mut expected = before.clone();
            expected[call.at..call.at + CALL_CODE.len()].copy_from_slice(&CALL_CODE);
            expected[handler.at..handler.at + HANDLER_CODE.len()].copy_from_slice(&HANDLER_CODE);
            assert_eq!(at(0, SIZE), expected);

            // Already patched: the bytes differ now, nothing is written again.
            assert_eq!(write_all(base, SIZE, &sites), Patched::Differs);
            assert_eq!(at(0, SIZE), expected);

            // A site past the end of the image is refused.
            let far = Site { at: SIZE - 3, what: "test", bytes: CALL.bytes };
            assert!(matches!(write_all(base, SIZE, &[(&far, &CALL_CODE)]), Patched::Failed(_)));
            VirtualFree(place.cast(), 0, MEM_RELEASE);
        }
    }
}
