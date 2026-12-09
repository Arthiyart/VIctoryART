//! Three fixes to the title's weather code (`VICTORY_WEATHER_FIX=1`, off
//! without it), at load: weather that stays sunny for good while the
//! phone's forecast says rain, and weather that jumps from one kind to the
//! next instead of blending.
//!
//! 1. **The persist flag.** The set-weather-by-hash function (`+0x3e950f0`,
//!    the script native that sets a weather type) passes 1 for "persist"
//!    (`mov r8b, 1` at `+0x3e95141`) to the transition it starts instead of
//!    its own third argument (in `bl`). When a script asks for a weather that
//!    does not persist, with a transition, the transition's end (`+0x2371b40`)
//!    so still sets it for good and the day-by-day calendar stops. Patched to
//!    `mov r8b, bl`.
//! 2. **The fallback.** The function that finds a weather in the calendar
//!    (`+0x2370c10`) returns early, leaving the forced weather set, when the
//!    weather is not in the season's calendar and its second argument is 0;
//!    with 1 it blends back to a weather of the season over 45 s (the
//!    clear-weather native and the cutscene clips pass 1). The three places
//!    that end a weather that does not persist pass 0 (`xor edx, edx`): the
//!    transition's end (`+0x2371c06`), the set-by-hash function
//!    (`+0x3e9518b`) and the scene weather controller (`+0x334a4ab`); each is
//!    patched to `mov dl, 1`. The callee reads only `bl` (`mov ebx, edx` at
//!    its start, `test bl, bl` at `+0x2370ca8`), so the upper bytes of `edx`
//!    do not matter.
//! 3. **The hold's timebase.** The hold-until check (`+0x23710a0`) adds the
//!    calendar's day and time offsets to the game date before comparing it
//!    with the hold's end, which the transition's end computed from the date
//!    without them. With a negative day offset (half the calendar's snaps)
//!    the hold stays on for days, every calendar step blends at once (the
//!    jumping) and the calendar offset is not updated. The two calls that add
//!    the offsets (`+0x23710be`, `+0x23710da`; neither result is used: they
//!    change the date on the stack in place) become five-byte NOPs.
//!
//! Only where the bytes are those of 1.0.2.1: each place's window is
//! hash-checked (blake3) and its old instruction compared, all before any
//! byte is written; another build, or a place one of our other patches
//! changed first, is left alone (nothing written) and said in the log.
//!
//! From ReTerryDavis/ReVIctory 5aed864 `weather_fix.rs` (zeex64). Changed
//! from there: off by default (a change to how the title plays, no fps), and
//! hash-checked windows as in [`crate::tint_lookup`] instead of the bytes.

use crate::title_quiet::{Patched, Window};

/// One place: the window checked, and where in it the old instruction is
/// replaced.
#[derive(Clone, Copy, Debug)]
pub struct Site {
    pub name: &'static str,
    pub window: Window,
    /// From the window's start.
    pub at: usize,
    pub was: &'static [u8],
    pub put: &'static [u8],
}

const MOV_DL_1: &[u8] = &[0xb2, 0x01];
const XOR_EDX_EDX: &[u8] = &[0x31, 0xd2];

/// game_scarlett_master.exe 1.0.2.1 (no relocation in any window).
pub const SITES: [Site; 6] = [
    // 1. Set-by-hash: `mov r8b, 1` -> `mov r8b, bl`, before its call of the
    //    transition start.
    Site {
        name: "persist flag (set by hash)",
        window: Window {
            at: 0x3e9_5138,
            len: 17,
            hash: "541f9f5c4ae2d2219621185c36a552714fdeeb09b1b513f63a9aeca1bfd0a7e0",
        },
        at: 9,
        was: &[0x41, 0xb0, 0x01],
        put: &[0x41, 0x88, 0xd8],
    },
    // 2. The transition's end: fallback asked.
    Site {
        name: "fallback (transition end)",
        window: Window {
            at: 0x237_1c00,
            len: 16,
            hash: "629d377bec85a53725332931475405a074eefd8770473e2cac3dfece5b187b07",
        },
        at: 6,
        was: XOR_EDX_EDX,
        put: MOV_DL_1,
    },
    // 2. Set-by-hash, a weather set at once that does not persist.
    Site {
        name: "fallback (set by hash)",
        window: Window {
            at: 0x3e9_5185,
            len: 16,
            hash: "f8bc27f0053d7ebd315b22bd3fde3cb64c6838e1ece3eed688475a3dee7382d4",
        },
        at: 6,
        was: XOR_EDX_EDX,
        put: MOV_DL_1,
    },
    // 2. The scene weather controller's release.
    Site {
        name: "fallback (scene weather)",
        window: Window {
            at: 0x334_a4a2,
            len: 16,
            hash: "8868b1a56c6fa7606e1b5e041d68ab66706162be60da417960362ae62d187ddd",
        },
        at: 9,
        was: XOR_EDX_EDX,
        put: MOV_DL_1,
    },
    // 3. The hold-until check: the call that adds the day offset.
    Site {
        name: "hold timebase (days)",
        window: Window {
            at: 0x237_10b7,
            len: 16,
            hash: "c68ba59f1ec710b3a3c2117fb96c27d4babb026f71875a415aea611e01b123f7",
        },
        at: 7,
        was: &[0xe8, 0xdd, 0xbf, 0xe3, 0x02],
        put: &[0x0f, 0x1f, 0x44, 0x00, 0x00],
    },
    // 3. The hold-until check: the call that adds the time offset.
    Site {
        name: "hold timebase (time)",
        window: Window {
            at: 0x237_10d6,
            len: 16,
            hash: "9eb3e7bd0f40c6caaa641011fdcd0eff06eb64f78b3a501593ec8e45946e54c6",
        },
        at: 4,
        was: &[0xe8, 0xd1, 0xbe, 0xe3, 0x02],
        put: &[0x0f, 0x1f, 0x44, 0x00, 0x00],
    },
];

/// Whether `VICTORY_WEATHER_FIX` (its value) asks for the fixes: only `1`.
pub fn asked_of(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// Every site's window matches its hash and holds its old instruction.
fn all_match(bytes: impl Fn(&Window) -> Option<&'static [u8]>, sites: &[Site]) -> bool {
    sites.iter().all(|s| {
        s.at + s.was.len() <= s.window.len
            && s.was.len() == s.put.len()
            && bytes(&s.window).is_some_and(|b| {
                blake3::hash(b).to_hex().as_str() == s.window.hash
                    && &b[s.at..s.at + s.was.len()] == s.was
            })
    })
}

/// Writes `code` over the title's bytes at `at`.
///
/// # Safety
/// `at..at + code.len()` is code of the mapped image that no thread runs.
#[cfg(windows)]
unsafe fn write(at: usize, code: &[u8]) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut old = 0;
    // SAFETY: by the caller; the protection is put back.
    unsafe {
        if VirtualProtect(at as *const _, code.len(), PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return false;
        }
        std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, code.len());
        VirtualProtect(at as *const _, code.len(), old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), at as *const _, code.len());
    }
    true
}

/// Applies the fixes to the image of `size` bytes at `base`: all or none.
///
/// # Safety
/// The image stays mapped and no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn apply(base: usize, size: usize, sites: &[Site]) -> Patched {
    let bytes = |w: &Window| -> Option<&'static [u8]> {
        w.at.checked_add(w.len)
            .is_some_and(|end| end <= size)
            // SAFETY: inside the mapped image (checked just above).
            .then(|| unsafe { std::slice::from_raw_parts((base + w.at) as *const u8, w.len) })
    };
    if !all_match(bytes, sites) {
        return Patched::Differs;
    }
    for s in sites {
        // SAFETY: inside a hashed window, which nothing runs yet.
        if !unsafe { write(base + s.window.at + s.at, s.put) } {
            return Patched::Failed("Windows would not make it writable");
        }
    }
    Patched::Done(sites.len())
}

/// [`apply`] with `VICTORY_WEATHER_FIX`, said once in the log.
///
/// # Safety
/// As [`apply`].
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize) -> Patched {
    let asked = asked_of(std::env::var("VICTORY_WEATHER_FIX").ok().as_deref());
    let report = if asked {
        // SAFETY: by the caller.
        unsafe { apply(base, size, &SITES) }
    } else {
        Patched::Off
    };
    let said = match report {
        Patched::Off => "off".to_string(),
        Patched::Done(n) => format!("patched {n} places"),
        Patched::Differs => {
            "not the bytes expected (another build, or a patch of ours there first): left alone"
                .to_string()
        }
        Patched::Failed(why) => format!("not patched: {why}"),
    };
    let line = format!(
        "the title's weather: persist flag passed on, fallback to the season's calendar, hold checked in its own \
         timebase (weather stuck sunny, or jumping), once at load (VICTORY_WEATHER_FIX=1): {said}; from \
         ReTerryDavis/ReVIctory 5aed864"
    );
    if matches!(report, Patched::Differs | Patched::Failed(_)) {
        tracing::warn!("{line}");
    } else {
        tracing::info!("{line}");
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_off_unless_one() {
        assert!(!asked_of(None));
        assert!(!asked_of(Some("")));
        assert!(!asked_of(Some("0")));
        assert!(asked_of(Some(" 1")));
    }

    #[test]
    fn the_sites_are_consistent() {
        for s in SITES {
            assert_eq!(s.window.hash.len(), 64, "{}", s.name);
            assert_eq!(s.was.len(), s.put.len(), "{}", s.name);
            assert!(s.at + s.was.len() <= s.window.len, "{}", s.name);
            assert_ne!(s.was, s.put, "{}", s.name);
        }
        for (i, a) in SITES.iter().enumerate() {
            for b in &SITES[i + 1..] {
                let (a, b) = (a.window, b.window);
                assert!(
                    a.at + a.len <= b.at || b.at + b.len <= a.at,
                    "{a:?} and {b:?} overlap"
                );
            }
        }
    }

    /// Ours and the other patches of the title (each module's own windows):
    /// no byte in common.
    #[cfg(windows)]
    #[test]
    fn no_overlap_with_the_other_patches() {
        let ra = crate::range_allocator::TITLE;
        let tl = crate::tint_lookup::TITLE;
        let others = [
            ra.slot_fn,
            ra.take_site,
            ra.leave_site,
            ra.is_free_node,
            ra.heads_set,
            tl.lookup,
            tl.cave,
        ];
        for s in SITES {
            for b in others {
                let a = s.window;
                assert!(
                    a.at + a.len <= b.at || b.at + b.len <= a.at,
                    "{a:?} and {b:?} overlap"
                );
            }
        }
    }

    /// All checks before any write: one window that differs leaves every
    /// place alone; then all are written; then (ours now) left alone.
    #[cfg(windows)]
    #[test]
    fn all_or_none() {
        // A writable buffer standing for the image, with each site's window
        // at its own place (shifted down, kept apart).
        let originals: [&[u8]; 6] = [
            &[
                0x20, 0xca, 0x40, 0x08, 0xd7, 0x75, 0x26, 0x89, 0xc1, 0x41, 0xb0, 0x01, 0xe8, 0x67,
                0xbd, 0x4d, 0xfe,
            ],
            &[
                0xf6, 0xe9, 0x29, 0x02, 0x00, 0x00, 0x31, 0xd2, 0xe8, 0x03, 0xf0, 0xff, 0xff, 0xc5,
                0xf0, 0x57,
            ],
            &[
                0x4d, 0xfe, 0xeb, 0xc0, 0x89, 0xc1, 0x31, 0xd2, 0xe8, 0x7e, 0xba, 0x4d, 0xfe, 0xeb,
                0xb5, 0xcc,
            ],
            &[
                0x31, 0xc9, 0xe8, 0xf7, 0x7c, 0x02, 0xff, 0x89, 0xe9, 0x31, 0xd2, 0xe8, 0x5e, 0x67,
                0x02, 0xff,
            ],
            &[
                0xc5, 0xfc, 0x11, 0x06, 0xc5, 0xf8, 0x77, 0xe8, 0xdd, 0xbf, 0xe3, 0x02, 0xc5, 0xfa,
                0x10, 0x05,
            ],
            &[
                0xc5, 0xfa, 0x2c, 0xd0, 0xe8, 0xd1, 0xbe, 0xe3, 0x02, 0x8b, 0x35, 0xe3, 0x50, 0x7d,
                0x08, 0x85,
            ],
        ];
        let mut buf = vec![0xccu8; 6 * 32];
        let mut sites = SITES;
        for (i, (s, o)) in sites.iter_mut().zip(originals).enumerate() {
            assert_eq!(
                blake3::hash(o).to_hex().as_str(),
                s.window.hash,
                "{}: the kept hash is of these bytes",
                s.name
            );
            buf[i * 32..i * 32 + o.len()].copy_from_slice(o);
            s.window.at = i * 32;
        }
        let base = buf.as_mut_ptr() as usize;
        let saved = buf.clone();
        buf[5 * 32] ^= 0xff;
        // SAFETY: our buffer, which nothing runs.
        assert_eq!(unsafe { apply(base, buf.len(), &sites) }, Patched::Differs);
        buf[5 * 32] ^= 0xff;
        assert_eq!(buf, saved, "nothing written");
        // SAFETY: as above.
        assert_eq!(unsafe { apply(base, buf.len(), &sites) }, Patched::Done(6));
        for (i, s) in sites.iter().enumerate() {
            let at = i * 32 + s.at;
            assert_eq!(&buf[at..at + s.put.len()], s.put, "{}", s.name);
        }
        assert_eq!(buf[11], 0xd8, "mov r8b, bl");
        // SAFETY: as above.
        assert_eq!(
            unsafe { apply(base, buf.len(), &sites) },
            Patched::Differs,
            "ours now: left alone"
        );
    }

    /// With `VICTORY_TITLE_EXE` naming the 1.0.2.1 executable: the hashes of
    /// its windows (as mapped) are the ones kept, and the callee of the
    /// fallback places reads only `bl`.
    #[test]
    fn the_title_image_has_the_windows() {
        let Some(path) = std::env::var_os("VICTORY_TITLE_EXE") else {
            return;
        };
        let file = std::fs::read(path).expect("reading VICTORY_TITLE_EXE");
        let u32_at = |o: usize| u32::from_le_bytes(file[o..o + 4].try_into().unwrap()) as usize;
        let u16_at = |o: usize| u16::from_le_bytes(file[o..o + 2].try_into().unwrap()) as usize;
        let pe = u32_at(0x3c);
        let (sections, optional) = (u16_at(pe + 6), u16_at(pe + 20));
        let mapped = |rva: usize, len: usize| -> &[u8] {
            (0..sections)
                .map(|i| pe + 24 + optional + 40 * i)
                .find_map(|s| {
                    let (va, raw_len, raw) = (u32_at(s + 12), u32_at(s + 16), u32_at(s + 20));
                    (va <= rva && rva + len <= va + raw_len)
                        .then(|| &file[raw + rva - va..raw + rva - va + len])
                })
                .expect("inside a section")
        };
        for s in SITES {
            let b = mapped(s.window.at, s.window.len);
            let got = blake3::hash(b).to_hex().to_string();
            println!("{:#x} {} {got}", s.window.at, s.window.len);
            assert_eq!(got, s.window.hash, "{}", s.name);
            assert_eq!(&b[s.at..s.at + s.was.len()], s.was, "{}", s.name);
        }
        // The calendar function: `mov ebx, edx` at its start, `test bl, bl` where it falls back.
        assert_eq!(&mapped(0x237_0c10 + 7, 2), &[0x89, 0xd3]);
        assert_eq!(&mapped(0x237_0c10 + 0x98, 2), &[0x84, 0xdb]);
    }
}
