//! Two limits of the title's texture streaming that were sized for the
//! console, raised at load (each off without its switch):
//! the batch ring's 16 batches (`VICTORY_TITLE_STREAM_RING=<n>`) and the
//! per-frame caps of a texture level job list (`VICTORY_TITLE_TEX_JOB_CAPS=<x>`).
//!
//! What the title does (game_scarlett_master.exe 1.0.2.1, image offsets):
//!
//! - **The batch ring.** +0x28cb7d0 (`vic_InitStreamBatchRing16`) makes the
//!   ring every streaming read and page operation of the title goes through:
//!   an array of 16 pointers (`mov ecx, 80h ; call alloc`), then one batch
//!   per slot (`call [device + 210h]`, CreateBatch(0x1000, 1, 2, 0)) while
//!   the count (+0x9c3e0bf, a byte) is below 16 (`cmp cl, 10h ; jb`). A
//!   batch that cannot be made ends the loop (two at least, or `int3`).
//!   Every user of the ring wraps its indexes at that count (+0x4f8eca0
//!   `vic_StreamRingGetCurrentBatch`, +0x28c8c90 `vic_StreamRingWaitOldestBatch`,
//!   +0x65c0 `vic_StreamRingRetireCompleted`, the budget's free-slot count
//!   +0x4f2a4d0 reads +0x9c3e0c1), and the two other arrays (+0x9c3e098,
//!   +0x9c3e070) are allocated from it; the pages' busy marks (+0x71bfab0)
//!   are per page, not per slot. When all slots are in flight, the next
//!   batch waits for the oldest one in +0x28c8c90, through the batch's
//!   `+0x248` (+0xe8960, a `Sleep(1)` poll), under the ring's lock.
//!
//!   Here (run 2026-11-27 10:38, `-Fast`, the title's own streaming probe):
//!   while moving, 76-127 batches a second with "at most 16 in flight" in
//!   most 5 s windows, the 64 job lists used up ("at least 0 free of 64",
//!   up to 63 waiting), while our DirectStorage wrote a batch's status 6-22
//!   ms after its enqueue with 2-3.5 of 32 workers busy, and the title found
//!   it done 5-30 ms after that: the ring, not the reads, is full.
//!
//!   `VICTORY_TITLE_STREAM_RING=<n>` (16-64): the array is made for `n`
//!   pointers and the loop runs to `n`. If the title's allocator cannot make
//!   that many batches, the ring keeps those it made (its own path).
//!
//! - **Job list caps.** +0x3bdd9b0 (`vic_SetTexJobListCaps`) sets the caps
//!   the main thread's texture level job list builder checks
//!   (+0xfcf00): 1,024 pages of 64 KiB, 512 changes and 128 new textures a
//!   list outside loading screens, 0x100000 each in them (so a list's
//!   entries, taken from a pool that grows, +0x3bde340, hold any count).
//!   One list a frame at most; at 20-25 frames a second that is 64 MB of
//!   texture pages a frame, and the lists waiting to be issued pile up.
//!
//!   `VICTORY_TITLE_TEX_JOB_CAPS=<x>` (1-4): the three caps outside loading
//!   screens are multiplied by `x`. Kept at 4 or less so a list (at most
//!   `x` x 64 MB of pages) stays well inside the ring's in-flight budget of
//!   512 MB (+0x4f2a440), which a list must fit in to be issued at all.
//!
//! Each place's bytes (the whole function prefix) are compared before
//! anything is written; another build of the title is left alone and said so.

// From zeex64/ReVIctory 287fecd99 (GPL-3.0-or-later), ported by hand: the
// fork's `constant_ring` helpers are this tree's `resolution` ones.
use crate::frame_rate::Patched;
#[cfg(windows)]
use crate::resolution::{Site, write};

/// A field of a window: its offset in the window, its width (1 or 4 bytes)
/// and the value the title has there.
pub struct Field {
    pub at: usize,
    pub width: usize,
    pub original: u32,
}

/// A stretch of the title's code compared whole, and the immediates in it
/// that are changed.
pub struct Window {
    pub at: usize,
    pub bytes: &'static [u8],
    pub fields: &'static [Field],
}

/// +0x28cb7d0 up to the loop's `jb`: `push r14 .. ; cmp qword [ring], 0 ;
/// jnz ; mov ecx, 80h ; call alloc ; ... ; call [rax + 210h] ; ... ; inc ecx
/// ; mov [count], cl ; cmp cl, 10h ; jb`.
pub const RING: Window = Window {
    at: 0x28c_b7d0,
    bytes: &[
        0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28, 0x48, 0x83, 0x3d, 0xa7, 0x28, 0x37, 0x07, 0x00, 0x0f, 0x85, 0x14,
        0x01, 0x00, 0x00, 0xb9, 0x80, 0x00, 0x00, 0x00, 0xe8, 0x3f, 0xb9, 0x6c, 0x02, 0x48, 0x8d, 0x35, 0x88, 0xa6, 0x02, 0x05,
        0x48, 0x89, 0x05, 0x89, 0x28, 0x37, 0x07, 0xc6, 0x05, 0xb9, 0x28, 0x37, 0x07, 0x00, 0xc7, 0x05, 0xa8, 0x28, 0x37, 0x07,
        0xff, 0x0f, 0x00, 0x00, 0x48, 0x8b, 0x05, 0x69, 0xa6, 0x02, 0x05, 0x48, 0x89, 0xf1, 0xba, 0x00, 0x10, 0x00, 0x00, 0x41,
        0xb0, 0x01, 0x41, 0xb9, 0x02, 0x00, 0x00, 0x00, 0xc7, 0x44, 0x24, 0x20, 0x00, 0x00, 0x00, 0x00, 0xff, 0x90, 0x10, 0x02,
        0x00, 0x00, 0x0f, 0xb6, 0x0d, 0x82, 0x28, 0x37, 0x07, 0x48, 0x8b, 0x15, 0x44, 0x28, 0x37, 0x07, 0x41, 0x89, 0xc8, 0x41,
        0xc1, 0xe0, 0x03, 0x4a, 0x89, 0x04, 0x02, 0x48, 0x8b, 0x05, 0x32, 0x28, 0x37, 0x07, 0x4a, 0x83, 0x3c, 0x00, 0x00, 0x74,
        0x0f, 0xff, 0xc1, 0x88, 0x0d, 0x5a, 0x28, 0x37, 0x07, 0x80, 0xf9, 0x10, 0x72, 0xa6,
    ],
    fields: &[
        // mov ecx, 80h: the pointer array's bytes.
        Field { at: 0x18, width: 4, original: 0x80 },
        // cmp cl, 10h: the batches made.
        Field { at: 0x97, width: 1, original: 0x10 },
    ],
};

/// The ring's globals the window names (image offsets): the pointer array
/// and the count of batches.
pub const RING_ARRAY: usize = 0x9c3_e088;
pub const RING_COUNT: usize = 0x9c3_e0bf;

/// +0x3bdd9b0, the whole function: `cmp ecx, 1 ; mov eax, 100000h ; mov
/// r9d, 400h ; mov edx, 200h ; mov r8d, 80h ; cmovz r9d, eax ; cmovz edx,
/// eax ; cmovz r8d, eax ; mov [pages], r9d ; mov [changes], edx ; mov [new],
/// r8d ; ret`.
pub const CAPS: Window = Window {
    at: 0x3bd_d9b0,
    bytes: &[
        0x83, 0xf9, 0x01, 0xb8, 0x00, 0x00, 0x10, 0x00, 0x41, 0xb9, 0x00, 0x04, 0x00, 0x00, 0xba, 0x00, 0x02, 0x00, 0x00, 0x41,
        0xb8, 0x80, 0x00, 0x00, 0x00, 0x44, 0x0f, 0x44, 0xc8, 0x0f, 0x44, 0xd0, 0x44, 0x0f, 0x44, 0xc0, 0x44, 0x89, 0x0d, 0xed,
        0x07, 0x06, 0x06, 0x89, 0x15, 0xe3, 0x07, 0x06, 0x06, 0x44, 0x89, 0x05, 0xd8, 0x07, 0x06, 0x06, 0xc3,
    ],
    fields: &[
        // mov r9d, 400h: pages of 64 KiB.
        Field { at: 10, width: 4, original: 0x400 },
        // mov edx, 200h: level changes.
        Field { at: 15, width: 4, original: 0x200 },
        // mov r8d, 80h: new textures.
        Field { at: 21, width: 4, original: 0x80 },
    ],
};

/// The three caps' globals (image offsets): pages, changes, new textures.
pub const CAPS_GLOBALS: [usize; 3] = [0x9c3_e1c8, 0x9c3_e1c4, 0x9c3_e1c0];

/// `VICTORY_TITLE_STREAM_RING=<n>`, 16 to 64 batches. `None` otherwise.
pub fn parse_ring(spec: &str) -> Option<u32> {
    spec.trim().parse::<u32>().ok().filter(|n| (16..=64).contains(n))
}

/// `VICTORY_TITLE_TEX_JOB_CAPS=<x>`, 1 to 4 times the title's caps. `None`
/// otherwise.
pub fn parse_caps(spec: &str) -> Option<u32> {
    spec.trim().parse::<u32>().ok().filter(|x| (1..=4).contains(x))
}

/// The ring's fields for `n` batches: the pointer array's bytes, the count.
pub fn ring_values(n: u32) -> [u32; 2] {
    [n * 8, n]
}

/// The caps' fields times `x`.
pub fn caps_values(x: u32) -> [u32; 3] {
    let f = CAPS.fields;
    [f[0].original * x, f[1].original * x, f[2].original * x]
}

/// The window's bytes with its fields set to `values`; `None` if a value
/// does not fit its field or the counts differ.
pub fn with_values(window: &Window, values: &[u32]) -> Option<Vec<u8>> {
    if values.len() != window.fields.len() {
        return None;
    }
    let mut out = window.bytes.to_vec();
    for (field, &value) in window.fields.iter().zip(values) {
        let bytes = value.to_le_bytes();
        if (field.width == 1 && value > 0xff) || (field.width != 1 && field.width != 4) {
            return None;
        }
        out.get_mut(field.at..field.at + field.width)?.copy_from_slice(&bytes[..field.width]);
    }
    Some(out)
}

/// The value the title has in each field, as its bytes say.
pub fn originals(window: &Window) -> Vec<u32> {
    window
        .fields
        .iter()
        .map(|f| {
            let mut v = [0; 4];
            v[..f.width].copy_from_slice(&window.bytes[f.at..f.at + f.width]);
            u32::from_le_bytes(v)
        })
        .collect()
}

/// Sets the fields of `window` in the image of `size` bytes at `base`.
///
/// # Safety
/// The image stays mapped and no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn apply(base: usize, size: usize, window: &Window, values: &[u32]) -> Patched {
    // (Here through `resolution::write`, which compares the whole window and
    // writes it back whole: only the fields' bytes differ, each the
    // immediate of one whole instruction compared.)
    let Some(code) = with_values(window, values) else {
        return Patched::Failed("a value does not fit the title's field");
    };
    let site = Site { at: window.at, what: "texture streaming limit", bytes: window.bytes };
    // SAFETY: as the caller says.
    unsafe { write(base, size, &site, &code) }
}

#[cfg(windows)]
fn log(what: &str, offset: usize, done: Patched) {
    let site = format_args!("{offset:#x}");
    match done {
        Patched::Done => tracing::info!(%site, "texture streaming: the title's {what} at title+site patched"),
        Patched::Differs => {
            println!("texture streaming: {what} not patched (another build of the title?)");
            tracing::warn!(%site, "texture streaming: {what} not patched, the title's bytes there are not the ones expected (another build?)");
        }
        Patched::Failed(why) => {
            println!("texture streaming: {what} not patched ({why})");
            tracing::warn!(%site, why, "texture streaming: {what} not patched");
        }
    }
}

/// Reads the switches and applies what they ask for, saying what was done.
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped and no thread runs its
/// code yet.
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize) {
    if let Ok(spec) = std::env::var("VICTORY_TITLE_STREAM_RING") {
        match parse_ring(&spec) {
            None => eprintln!("VIctory: VICTORY_TITLE_STREAM_RING={spec}: expected 16 to 64 batches"),
            Some(16) => {}
            Some(n) => {
                // SAFETY: as the caller says.
                let done = unsafe { apply(base, size, &RING, &ring_values(n)) };
                log("streaming batch ring size", RING.at, done);
                if done == Patched::Done {
                    println!("texture streaming: the title's batch ring holds {n} batches (its own 16)");
                    tracing::info!(batches = n, "texture streaming: the title's batch ring made bigger (VICTORY_TITLE_STREAM_RING)");
                }
            }
        }
    }
    if let Ok(spec) = std::env::var("VICTORY_TITLE_TEX_JOB_CAPS") {
        match parse_caps(&spec) {
            None => eprintln!("VIctory: VICTORY_TITLE_TEX_JOB_CAPS={spec}: expected 1 to 4 (times the title's caps)"),
            Some(1) => {}
            Some(x) => {
                let [pages, changes, new] = caps_values(x);
                // SAFETY: as the caller says.
                let done = unsafe { apply(base, size, &CAPS, &[pages, changes, new]) };
                log("texture job list caps", CAPS.at, done);
                if done == Patched::Done {
                    println!(
                        "texture streaming: a texture job list takes up to {pages} pages, {changes} changes and {new} new textures a frame (the title's 1024, 512, 128)"
                    );
                    tracing::info!(pages, changes, new, "texture streaming: the title's job list caps raised (VICTORY_TITLE_TEX_JOB_CAPS)");
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `rel32`/`disp32` at `bytes[at..at + 4]`, from the end of the
    /// instruction ending at `end` of `window`, as an image offset.
    fn target(window: &Window, at: usize, end: usize) -> i64 {
        let d = i32::from_le_bytes(window.bytes[at..at + 4].try_into().unwrap());
        (window.at + end) as i64 + i64::from(d)
    }

    #[test]
    fn switches() {
        assert_eq!(parse_ring("32"), Some(32));
        assert_eq!(parse_ring(" 64 "), Some(64));
        assert_eq!(parse_ring("16"), Some(16));
        assert_eq!(parse_ring("15"), None);
        assert_eq!(parse_ring("65"), None);
        assert_eq!(parse_ring("lots"), None);
        assert_eq!(parse_caps("2"), Some(2));
        assert_eq!(parse_caps("4"), Some(4));
        assert_eq!(parse_caps("0"), None);
        assert_eq!(parse_caps("5"), None);
        assert_eq!(parse_caps("1.5"), None);
    }

    /// The fields are where the instructions' immediates are, with the
    /// title's values, and the window names the globals it should.
    #[test]
    fn the_title_layouts_are_consistent() {
        assert_eq!(originals(&RING), [0x80, 0x10]);
        // mov ecx, imm32 ; cmp cl, imm8.
        assert_eq!(RING.bytes[0x17], 0xb9);
        assert_eq!(&RING.bytes[0x95..0x97], &[0x80, 0xf9]);
        assert_eq!(RING.bytes[0x98], 0x72, "jb back into the loop");
        // cmp qword [ring], 0 ; mov [ring], rax ; mov byte [count], 0 ;
        // mov [count], cl.
        assert_eq!(target(&RING, 0x0c, 0x11), RING_ARRAY as i64);
        assert_eq!(target(&RING, 0x2b, 0x2f), RING_ARRAY as i64);
        assert_eq!(target(&RING, 0x31, 0x36), RING_COUNT as i64);
        assert_eq!(target(&RING, 0x91, 0x95), RING_COUNT as i64);
        // The batch is made through the device's +0x210.
        assert_eq!(&RING.bytes[0x60..0x66], &[0xff, 0x90, 0x10, 0x02, 0x00, 0x00]);

        assert_eq!(originals(&CAPS), [0x400, 0x200, 0x80]);
        assert_eq!(&CAPS.bytes[8..10], &[0x41, 0xb9]);
        assert_eq!(CAPS.bytes[14], 0xba);
        assert_eq!(&CAPS.bytes[19..21], &[0x41, 0xb8]);
        // The stores go to pages, changes, new textures in that order.
        assert_eq!(target(&CAPS, 39, 43), CAPS_GLOBALS[0] as i64);
        assert_eq!(target(&CAPS, 45, 49), CAPS_GLOBALS[1] as i64);
        assert_eq!(target(&CAPS, 52, 56), CAPS_GLOBALS[2] as i64);
        assert_eq!(*CAPS.bytes.last().unwrap(), 0xc3);
    }

    #[test]
    fn values_land_in_their_fields_only() {
        let ring = with_values(&RING, &ring_values(32)).unwrap();
        assert_eq!(&ring[0x18..0x1c], &[0x00, 0x01, 0x00, 0x00]);
        assert_eq!(ring[0x97], 32);
        let changed: Vec<usize> = (0..ring.len()).filter(|&i| ring[i] != RING.bytes[i]).collect();
        assert_eq!(changed, [0x18, 0x19, 0x97]);
        assert!(with_values(&RING, &[0x800, 0x100]).is_none(), "a count past a byte");
        assert!(with_values(&RING, &[0x100]).is_none());

        assert_eq!(caps_values(2), [0x800, 0x400, 0x100]);
        let caps = with_values(&CAPS, &caps_values(4)).unwrap();
        assert_eq!(&caps[10..14], &0x1000u32.to_le_bytes());
        assert_eq!(&caps[15..19], &0x800u32.to_le_bytes());
        assert_eq!(&caps[21..25], &0x200u32.to_le_bytes());
        assert_eq!(&caps[25..], &CAPS.bytes[25..]);
        // At 4 times, a list's pages stay well inside the 512 MB budget.
        assert!(u64::from(caps_values(4)[0]) * 0x10000 <= 0x2000_0000 / 2);
    }

    #[cfg(windows)]
    #[test]
    fn applied_to_a_fake_image() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree};
        // A fake function: mov r9d, 400h ; mov edx, 200h ; mov r8d, 80h ;
        // lea eax, [r9 + rdx] ; add eax, r8d ; ret.
        static CODE: [u8; 25] = [
            0x41, 0xb9, 0x00, 0x04, 0x00, 0x00, 0xba, 0x00, 0x02, 0x00, 0x00, 0x41, 0xb8, 0x80, 0x00, 0x00, 0x00, 0x41, 0x8d, 0x04,
            0x11, 0x44, 0x01, 0xc0, 0xc3,
        ];
        static FIELDS: [Field; 3] =
            [Field { at: 2, width: 4, original: 0x400 }, Field { at: 7, width: 4, original: 0x200 }, Field { at: 13, width: 4, original: 0x80 }];
        let window = Window { at: 0x100, bytes: &CODE, fields: &FIELDS };
        let elsewhere = Window { at: 0x200, bytes: &CODE, fields: &FIELDS };
        let outside = Window { at: 0xfff0, bytes: &CODE, fields: &FIELDS };
        // SAFETY: fresh memory of our own, written and run inside it.
        unsafe {
            let image = VirtualAlloc(std::ptr::null(), 0x10000, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as *mut u8;
            assert!(!image.is_null());
            std::ptr::copy_nonoverlapping(CODE.as_ptr(), image.add(0x100), CODE.len());
            let mut other = CODE.to_vec();
            other[3] = 0x08; // mov r9d, 800h: another build
            std::ptr::copy_nonoverlapping(other.as_ptr(), image.add(0x200), other.len());
            let f: extern "system" fn() -> u32 = std::mem::transmute(image.add(0x100));
            assert_eq!(f(), 0x680);
            assert_eq!(apply(image as usize, 0x10000, &window, &[0x800, 0x400, 0x100]), Patched::Done);
            assert_eq!(f(), 0xd00);
            assert_eq!(apply(image as usize, 0x10000, &window, &[1, 2, 3]), Patched::Differs, "already patched");
            assert_eq!(apply(image as usize, 0x10000, &elsewhere, &[1, 2, 3]), Patched::Differs);
            assert_eq!(std::slice::from_raw_parts(image.add(0x200), other.len()), &other[..], "left alone");
            assert!(matches!(apply(image as usize, 0x10000, &outside, &[1, 2, 3]), Patched::Failed(_)));
            assert!(matches!(apply(image as usize, 0x10000, &window, &[1, 2]), Patched::Failed(_)));
            VirtualFree(image.cast(), 0, MEM_RELEASE);
        }
    }
}
