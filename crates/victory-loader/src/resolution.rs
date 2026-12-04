//! The title's output size and render scale (`VICTORY_OUTPUT`,
//! `VICTORY_RENDER_SCALE`, `VICTORY_DYNAMIC_RES`, `VICTORY_FFX_SCALE`,
//! `VICTORY_UPSCALER`; each off
//! without it): places
//! in the title's code changed at load, each compared byte for byte first
//! and left alone, said so, if it differs (another build of the title).
//!
//! What the title does (game_scarlett_master.exe 1.0.2.1, image offsets):
//!
//! - **Output size.** Its settings (`settings.xml` in its storage,
//!   `video/resolutionFullscreen`, 3840x2160 as a Series X wrote it; read
//!   into the live settings at +0x204/+0x208, the defaults' 1920x1080 at
//!   +0x5b37a20 overwritten) are applied by +0x22434a0: from +0x224352b it
//!   hands them to +0x2478130, the one writer of the screen size
//!   (+0xa9438cc/+0xa9438d0), and when the height changes calls +0xd8c3a0.
//!   The back buffers (+0x247ad10, by +0x501f4a0 and +0xcc2780) take that
//!   size through the copy +0x5eb24f0 makes (+0x75e6fe0). The display mode
//!   list it matches against is its own (+0x5a38910: 1280x720, 1664x936,
//!   1920x1080, 2560x1440, 3840x2160 at 60 Hz, table +0x615c0c0), not the
//!   DXGI output's, which is why `VICTORY_DISPLAY_MODE` changes nothing.
//!   Here that block becomes: write the size asked for into the settings
//!   (+0x204/+0x208), then the title's own else-path (screen size set,
//!   +0xd8c3a0 if the height changed). Everything that reads the settings
//!   after it (the device parameters +0x1e0fb30, the render size +0x7b4e10)
//!   sees the same size. The back buffers' pool (64 MB on Series X) is
//!   checked to be used up but for 2 MB (+0x247af25, an `int3`); with
//!   `VICTORY_OUTPUT` that check is jumped over (`pool_check_always`).
//! - **Render scale.** The upscaler the title picks (+0x7e93f0: 6, its own,
//!   except on Series S with a flag, 7, AMD FidelityFX) gives the render
//!   size from the output size (+0x7e92f0 → the upscaler's +0x50 method):
//!   its own (+0x7e9440) multiplies by a scale at +0x90 of it, set to 2/3 at
//!   +0x28f1e78 (so 2560x1440 for 4K, 1280x720 for 1080p);
//!   `VICTORY_RENDER_SCALE` replaces that constant (Series X; run res-4 at
//!   1.0). That constant is the lowest scale of the title's own dynamic
//!   resolution: right after it, +0x94 = max(the title's pick, +0x90)
//!   (`vmaxss` at +0x28f1e87), so the title may render more above it, as the
//!   console does (ProjectLeonida/mandy fc48622c2, its
//!   `LEONIDA_RENDER_SCALE_MIN`, the same one patch; its pinned scale also
//!   makes that `vmaxss` a `vmovss`). `VICTORY_DYNAMIC_RES=<lines>` sets it
//!   from a lowest height instead. FidelityFX's (+0x28ef680, Series S) multiplies by 1.0 on Series X,
//!   2/3 on Series S; `VICTORY_FFX_SCALE` points its two loads at a constant
//!   in its padding (as pull request #53 did). That one is not safe: at 0.5
//!   on Series S (run res-6) FidelityFX's jitter phase count came back 0 and
//!   the title divided by it (+0x28f03e8) 49 s in.
//! - **Upscaler.** `VICTORY_UPSCALER=<kind>` makes the picker return
//!   `kind` (pull request #53): 6 the title's own, 7 FidelityFX.
//! - **Legacy UI.** With `VICTORY_OUTPUT` below 3840x2160 the settings get
//!   Series S's legacy UI flag and 4K legacy UI size, so menus and HUD are
//!   laid out at 4K and scaled onto the output (`VICTORY_LEGACY_UI=0`: off;
//!   see [`legacy_ui`]).

use crate::frame_rate::Patched;

/// Sizes the title has a display mode for (its own list, +0x615c0c0).
pub const MODES: [(u32, u32); 5] = [(1280, 720), (1664, 936), (1920, 1080), (2560, 1440), (3840, 2160)];

/// `VICTORY_OUTPUT=<w>x<h>`: one of [`MODES`]. `None` if unset or not one
/// (said why).
pub fn asked_output() -> Option<(u32, u32)> {
    let spec = std::env::var("VICTORY_OUTPUT").ok()?;
    let size = parse_output(&spec);
    if size.is_none() {
        eprintln!("VIctory: VICTORY_OUTPUT={spec}: expected one of the title's modes: 1920x1080, 2560x1440, 1280x720, 1664x936, 3840x2160");
    }
    size
}

pub fn parse_output(spec: &str) -> Option<(u32, u32)> {
    let (w, h) = spec.trim().split_once(['x', 'X'])?;
    let size = (w.trim().parse().ok()?, h.trim().parse().ok()?);
    MODES.contains(&size).then_some(size)
}

/// `VICTORY_RENDER_SCALE=<s>`, 0.5 to 1.0 (0.5: half the output's width and
/// height): the title's own upscaler's scale (Series X; 2/3 without it).
/// Tested at 1.0 (run res-4); below 2/3 the title's largest render size
/// (+0x94, max(2/3, scale)) stays at 2/3. `None` if unset or out of range
/// (said why).
pub fn asked_render_scale() -> Option<f32> {
    let spec = std::env::var("VICTORY_RENDER_SCALE").ok()?;
    let scale = parse_render_scale(&spec);
    if scale.is_none() {
        eprintln!("VIctory: VICTORY_RENDER_SCALE={spec}: expected 0.5 to 1.0");
    }
    scale
}

pub fn parse_render_scale(spec: &str) -> Option<f32> {
    spec.trim().parse::<f32>().ok().filter(|s| (0.5..=1.0).contains(s))
}

/// `VICTORY_DYNAMIC_RES=<lines>` (off unless set; `0` off): the title's own
/// dynamic resolution from this height up, as on the console: the lowest
/// scale of its own upscaler ([`OWN_SCALE`]) becomes `lines` over the
/// output's height (`VICTORY_OUTPUT`'s, else 2160, the title's Series X
/// output), and the title picks the scale above it frame by frame. With a
/// 2560x1440 output, `1080` renders 1080 to 1440 lines. It wins over
/// `VICTORY_RENDER_SCALE` (which the launcher sets to native at 1440 lines
/// and fewer). On an RTX 4060 Ti, Series X at a 1440p output, mandy's runs
/// of 2026-11-29: 57.0 and 59.6 ms a frame against 66.0 and 67.9 at a fixed
/// 1440 (the frames sat at 1080). From ProjectLeonida/mandy fc48622c2
/// (`play-X-1080-1440p.ps1`, `-Lowest 1080`). `None` if unset, `0`, or the
/// scale it gives is below 0.5 (said why).
pub fn asked_dynamic_res() -> Option<f32> {
    let spec = std::env::var("VICTORY_DYNAMIC_RES").ok()?;
    if matches!(spec.trim(), "" | "0") {
        return None;
    }
    let height = asked_output().map_or(2160, |(_, h)| h);
    let scale = parse_dynamic_res(&spec, height);
    if scale.is_none() {
        eprintln!("VIctory: VICTORY_DYNAMIC_RES={spec}: expected a lowest height of lines, at least half the output's {height}");
    }
    scale
}

/// The lowest scale for a lowest height of `spec` lines over an output of
/// `height` lines: at most 1.0, at least 0.5 (`None` below).
pub fn parse_dynamic_res(spec: &str, height: u32) -> Option<f32> {
    let lines: u32 = spec.trim().parse().ok().filter(|&l| l > 0)?;
    let scale = (lines as f32 / height.max(1) as f32).min(1.0);
    (scale >= 0.5).then_some(scale)
}

/// `VICTORY_FFX_SCALE=<s>`, 0.5 to 1.0: FidelityFX's render scale (Series
/// S). Crashed at 0.5 (run res-6); see the module's notes.
pub fn asked_ffx_scale() -> Option<f32> {
    let spec = std::env::var("VICTORY_FFX_SCALE").ok()?;
    let scale = parse_render_scale(&spec);
    if scale.is_none() {
        eprintln!("VIctory: VICTORY_FFX_SCALE={spec}: expected 0.5 to 1.0");
    }
    scale
}

/// `VICTORY_UPSCALER=<kind>`: 6 (the title's own) or 7 (FidelityFX).
pub fn asked_upscaler() -> Option<u32> {
    let spec = std::env::var("VICTORY_UPSCALER").ok()?;
    let kind = spec.trim().parse::<u32>().ok().filter(|k| matches!(k, 6 | 7));
    if kind.is_none() {
        eprintln!("VIctory: VICTORY_UPSCALER={spec}: expected 6 (the title's own) or 7 (FidelityFX)");
    }
    kind
}

/// A place to change: its offset in the image and the bytes there
/// (compared first; the replacement is at most as long).
pub struct Site {
    pub at: usize,
    pub what: &'static str,
    pub bytes: &'static [u8],
}

/// The screen size setter, its screen height, and what +0x22434a0 calls when
/// the height changed.
pub const SET_SCREEN_SIZE: usize = 0x2478130;
pub const SCREEN_HEIGHT: usize = 0xa9438d0;
pub const HEIGHT_CHANGED: usize = 0xd8c3a0;

/// +0x22434a0 from +0x224352b to +0x2243568: the settings' size handed to
/// the screen size.
pub const OUTPUT: Site = Site {
    at: 0x224352b,
    what: "settings' output size applied",
    bytes: &[
        0x8b, 0x0d, 0x9b, 0x03, 0x70, 0x08, // mov ecx, [+0xa9438cc]
        0x8b, 0x86, 0x04, 0x02, 0x00, 0x00, // mov eax, [rsi+204h]
        0x39, 0xc1, 0x75, 0x0d, // cmp ecx, eax ; jne
        0x8b, 0x96, 0x08, 0x02, 0x00, 0x00, // mov edx, [rsi+208h]
        0xe8, 0xea, 0x4b, 0x23, 0x00, 0xeb, 0x20, // call +0x2478130 ; jmp +0x2243568
        0x8b, 0xbe, 0x08, 0x02, 0x00, 0x00, // mov edi, [rsi+208h]
        0x8b, 0x2d, 0x7c, 0x03, 0x70, 0x08, // mov ebp, [+0xa9438d0]
        0x89, 0xc1, 0x89, 0xfa, // mov ecx, eax ; mov edx, edi
        0xe8, 0xd3, 0x4b, 0x23, 0x00, // call +0x2478130
        0x39, 0xfd, 0x74, 0x07, 0xb1, 0x01, // cmp ebp, edi ; je ; mov cl, 1
        0xe8, 0x38, 0x8e, 0xb4, 0xfe, // call +0xd8c3a0
    ],
};

/// +0x247ad10, after the back buffers are made in their pool (64 MB on
/// Series X, 82 MB on Series S, from +0x247ad45): `int3` unless less than
/// 2 MB of the pool is left over. Sized for 3840x2160; at 1920x1080 49 MB
/// are left (run res-1 stopped here). With another output size the check
/// becomes a jump over the `int3`; the pool stays as large.
pub const POOL_CHECK: Site = Site {
    at: 0x247af25,
    what: "back buffer pool's left-over check",
    bytes: &[0x48, 0x3d, 0xff, 0xff, 0x1f, 0x00, 0x76, 0x01, 0xcc], // cmp rax, 1FFFFFh ; jbe +1 ; int3
};

/// Whether [`POOL_CHECK`] is jumped over at every `VICTORY_OUTPUT`, 3840x2160
/// included (`VICTORY_POOL_CHECK_ALWAYS`, on unless `=0`; off: at every
/// other size only, as before). This is the assert TaynanGT/Vice-Tay
/// 0ba02ea2ef met (`int3` at +0x247af2d, every start, on monitors below 1440
/// lines or taller than 16:9): its output path sizes the pool for its
/// targets and keeps the check, so targets smaller than the pool's left more
/// than 2 MB over. Ours only ever asks for one of the title's 16:9
/// [`MODES`] (the launcher picks the largest that fits the screen) and
/// jumps over the check below 4K, so a size cannot stop there; at 4K the
/// check holds on Series X (the title's own size), and jumping over an
/// assert that holds changes nothing, while the pool's own size (82 MB on
/// Series S) is no longer a way to stop at start.
fn pool_check_always() -> bool {
    std::env::var_os("VICTORY_POOL_CHECK_ALWAYS").is_none_or(|v| v != "0")
}

/// What goes at [`POOL_CHECK`]: `jmp +1` in place of `jbe +1`.
pub fn pool_check_code() -> Vec<u8> {
    let mut c = POOL_CHECK.bytes[..8].to_vec();
    c[6] = 0xeb;
    c
}

// From TaynanGT/Vice-Tay 33e9fed293 (after DexNom/VIctory), its
// `native_1440p.rs`, the legacy UI part only.
//
// **Legacy UI.** Series S's preset sets three video settings: the legacy UI
// flag (1), the legacy UI size (3840x2160) and the output size. Every reader
// (the UI layout, the title's screen size, the pause map's target size)
// takes what it needs from them. Series X's preset has the flag at 0 and no
// legacy size, so with an output below 4K its menus and HUD are laid out on
// the output-size stage with their 4K-sized content: 2x too large at
// 1920x1080 (only the top-left quarter shows). With [`legacy_ui`] the
// settings get the flag and the 4K legacy size as Series S has them, the UI
// is laid out at 4K and scaled onto the output's targets, and the UI pool
// gets room for the two 4K legacy surfaces the title then makes.

/// The UI setup's pool size (+0x247ad10, `mov ecx, 4000000h`, Series X;
/// Series S's 0x5200000 is picked by the `cmovne` after it).
pub const UI_POOL: Site = Site { at: 0x247ad4a, what: "UI pool size", bytes: &[0xb9, 0x00, 0x00, 0x00, 0x04] };

/// The settings collection's copy (+0x1d70750, which every settings store
/// goes through: the init's apply, the runtime updates, the backups): its
/// last store of the video block and the `vzeroupper` after it. The video
/// settings start at collection +0x450: the legacy UI flag at +0x638
/// (settings +0x1e8, a byte), the legacy UI size at +0x63c/+0x640
/// (+0x1ec/+0x1f0), the output size at +0x654/+0x658 (+0x204/+0x208).
pub const SETTINGS_COPY: Site = Site {
    at: 0x1d70b98,
    what: "settings copy's last video store",
    bytes: &[
        0xc5, 0xfc, 0x11, 0x86, 0x38, 0x06, 0x00, 0x00, // vmovups [rsi+638h], ymm0
        0xc5, 0xf8, 0x77, // vzeroupper
    ],
};

/// Padding (`int3`, 60 bytes from +0x55ff284) between two functions in
/// `.text`: our code for [`SETTINGS_COPY`].
pub const SETTINGS_CAVE: Site = Site { at: 0x55ff285, what: "settings copy's cave", bytes: &[0xcc; 59] };

/// The legacy UI size (Series S's preset).
pub const LEGACY_UI: (u32, u32) = (3840, 2160);

/// Bytes of one RGBA8 surface of `w` x `h` in 64 KiB tiles (128x128 pixels).
pub const fn ui_surface_bytes(w: u32, h: u32) -> u32 {
    w.div_ceil(128) * h.div_ceil(128) * 0x10000
}

/// The UI pool for the legacy UI: two 4K legacy surfaces and two UI targets,
/// rounded to 2 MB, sized for 2560x1440 targets (our largest output below
/// 4K; Vice-Tay 33e9fed293 keeps that size at every output) = 0x5e00000.
/// (Series S's 0x5200000 is the same sum with 1920x1080 targets.) The
/// left-over check after it is jumped over below 4K ([`POOL_CHECK`]).
pub const fn legacy_ui_pool() -> u32 {
    (ui_surface_bytes(LEGACY_UI.0, LEGACY_UI.1) * 2 + ui_surface_bytes(2560, 1440) * 2).next_multiple_of(2 << 20)
}

/// Whether the legacy UI patch goes with an output of `w` x `h`: below
/// 3840x2160 (`VICTORY_LEGACY_UI`, on unless `=0`).
pub fn legacy_ui((w, h): (u32, u32)) -> bool {
    (w, h) != LEGACY_UI && std::env::var_os("VICTORY_LEGACY_UI").is_none_or(|v| v != "0")
}

/// What goes at [`UI_POOL`].
pub fn ui_pool_code() -> Vec<u8> {
    let mut c = vec![0xb9];
    c.extend(legacy_ui_pool().to_le_bytes());
    c
}

/// What goes at [`SETTINGS_CAVE`] for an output of `width` x `height`: the
/// copy's store, the legacy UI flag and size as Series S has them and the
/// output size, then back after [`SETTINGS_COPY`].
pub fn settings_cave_code(width: u32, height: u32) -> Vec<u8> {
    let pair = |w: u32, h: u32| (u64::from(h) << 32 | u64::from(w)).to_le_bytes();
    let at = SETTINGS_CAVE.at;
    let mut c = SETTINGS_COPY.bytes[..8].to_vec(); // vmovups [rsi+638h], ymm0
    c.extend([0xc6, 0x86, 0x38, 0x06, 0x00, 0x00, 0x01]); // mov byte [rsi+638h], 1
    c.extend([0x48, 0xb8]); // mov rax, legacy size
    c.extend(pair(LEGACY_UI.0, LEGACY_UI.1));
    c.extend([0x48, 0x89, 0x86, 0x3c, 0x06, 0x00, 0x00]); // mov [rsi+63ch], rax
    c.extend([0x48, 0xb8]); // mov rax, output size
    c.extend(pair(width, height));
    c.extend([0x48, 0x89, 0x86, 0x54, 0x06, 0x00, 0x00]); // mov [rsi+654h], rax
    c.extend([0xc5, 0xf8, 0x77]); // vzeroupper
    c.push(0xe9); // jmp back
    c.extend(rel(SETTINGS_COPY.at + SETTINGS_COPY.bytes.len(), at + c.len() + 4));
    debug_assert!(c.len() <= SETTINGS_CAVE.bytes.len());
    c
}

/// What goes at [`SETTINGS_COPY`]: `jmp` to the cave, NOPs.
pub fn settings_copy_code() -> Vec<u8> {
    let mut c = vec![0xe9];
    c.extend(rel(SETTINGS_CAVE.at, SETTINGS_COPY.at + 5));
    c.resize(SETTINGS_COPY.bytes.len(), 0x90);
    c
}

/// The legacy UI's three places for an output of `width` x `height`, cave
/// before the jump into it. All or none: the flag without the pool's room
/// stops the title at its allocator's assert (`int3` at +0x56a2afd).
pub fn legacy_ui_code(width: u32, height: u32) -> [(&'static Site, Vec<u8>); 3] {
    [(&UI_POOL, ui_pool_code()), (&SETTINGS_CAVE, settings_cave_code(width, height)), (&SETTINGS_COPY, settings_copy_code())]
}

/// The title's own upscaler, its method +0x28f1e70: `mov dword [rcx+90h],
/// 2/3` (the scale +0x7e9440 renders at).
pub const OWN_SCALE: Site = Site {
    at: 0x28f1e78,
    what: "the title's own upscaler's render scale",
    bytes: &[0xc7, 0x81, 0x90, 0x00, 0x00, 0x00, 0xab, 0xaa, 0x2a, 0x3f],
};

/// FidelityFX's render size method, +0x28ef680, and its padding: the scale
/// is 1.0 (+0x5fc6ed8) or, on Series S, 2/3 (+0x615d95c), loaded at +0x28
/// and +0x32.
pub const FFX_SCALE: Site = Site {
    at: 0x28ef680,
    what: "FidelityFX's render scale",
    bytes: &[
        0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28, 0x44, 0x89, 0xcb, 0x4c, 0x89, 0xc6, 0x48, 0x89, 0xd7, 0x49, 0x89,
        0xce, 0xe8, 0xa6, 0x5a, 0x78, 0xfd, 0x0f, 0xb6, 0xc0, 0x41, 0x89, 0x86, 0x90, 0x00, 0x00, 0x00, 0x84, 0xc0, 0x75, 0x0a,
        0xc5, 0xfa, 0x10, 0x05, 0x28, 0x78, 0x6d, 0x03, 0xeb, 0x08, 0xc5, 0xfa, 0x10, 0x05, 0xa2, 0xe2, 0x86, 0x03, 0xc5, 0xf2,
        0x2a, 0x54, 0x24, 0x70, 0xc5, 0xf2, 0x2a, 0xcb, 0xc5, 0xfa, 0x59, 0xc9, 0xc5, 0xfa, 0x2c, 0xc1, 0x89, 0x07, 0xc5, 0xfa,
        0x59, 0xc2, 0xc5, 0xfa, 0x2c, 0xc0, 0x89, 0x06, 0x48, 0x83, 0xc4, 0x28, 0x5b, 0x5f, 0x5e, 0x41, 0x5e, 0xc3, 0xcc, 0xcc,
        0xcc, 0xcc, 0xcc, 0xcc,
    ],
};

/// The upscaler picker, +0x7e93f0, to its first `ret`.
pub const PICKER: Site = Site {
    at: 0x7e93f0,
    what: "upscaler picker",
    bytes: &[
        0x48, 0x83, 0xec, 0x28, 0x80, 0x3d, 0x6d, 0xf0, 0x3a, 0x07, 0x00, 0x75, 0x09, 0x83, 0x3d, 0x68, 0xf0, 0x3a, 0x07, 0x00,
        0x74, 0x28, 0xe8, 0x35, 0xbd, 0x88, 0xff, 0x8a, 0x0d, 0x5b, 0xf0, 0x3a, 0x07, 0x80, 0xe1, 0x40, 0x80, 0xf9, 0x01, 0xb9,
        0x07, 0x00, 0x00, 0x00, 0x83, 0xd9, 0x00, 0x84, 0xc0, 0xb8, 0x06, 0x00, 0x00, 0x00, 0x0f, 0x45, 0xc1, 0x48, 0x83, 0xc4,
        0x28, 0xc3,
    ],
};

/// `rel32` from the end of an instruction at image offset `next` to `to`.
fn rel(to: usize, next: usize) -> [u8; 4] {
    ((to as i64 - next as i64) as i32).to_le_bytes()
}

/// What goes at [`OUTPUT`] for `width` x `height` (the same length).
pub fn output_code(width: u32, height: u32) -> Vec<u8> {
    let at = OUTPUT.at;
    let mut c = Vec::with_capacity(OUTPUT.bytes.len());
    c.push(0xb8); // mov eax, width
    c.extend(width.to_le_bytes());
    c.extend([0x89, 0x86, 0x04, 0x02, 0x00, 0x00]); // mov [rsi+204h], eax
    c.push(0xbf); // mov edi, height
    c.extend(height.to_le_bytes());
    c.extend([0x89, 0xbe, 0x08, 0x02, 0x00, 0x00]); // mov [rsi+208h], edi
    c.extend([0x8b, 0x2d]); // mov ebp, [screen height]
    c.extend(rel(SCREEN_HEIGHT, at + c.len() + 4));
    c.extend([0x89, 0xc1, 0x89, 0xfa]); // mov ecx, eax ; mov edx, edi
    c.push(0xe8); // call the setter
    c.extend(rel(SET_SCREEN_SIZE, at + c.len() + 4));
    let end = OUTPUT.bytes.len();
    c.extend([0x39, 0xfd, 0x74, (end - (c.len() + 4)) as u8]); // cmp ebp, edi ; je end
    c.extend([0xb1, 0x01, 0xe8]); // mov cl, 1 ; call
    c.extend(rel(HEIGHT_CHANGED, at + c.len() + 4));
    c.extend([0xeb, (end - (c.len() + 2)) as u8]); // jmp end
    c.resize(end, 0xcc);
    c
}

/// What goes at [`OWN_SCALE`] for `scale`.
pub fn own_scale_code(scale: f32) -> Vec<u8> {
    let mut c = OWN_SCALE.bytes[..6].to_vec();
    c.extend(scale.to_le_bytes());
    c
}

/// What goes at [`FFX_SCALE`] for `scale`: both loads read `scale`, written
/// into the padding at +0x64.
pub fn ffx_scale_code(scale: f32) -> Vec<u8> {
    const LOADS: [usize; 2] = [0x28, 0x32];
    const SLOT: usize = 0x64;
    let mut c = FFX_SCALE.bytes.to_vec();
    c[SLOT..SLOT + 4].copy_from_slice(&scale.to_le_bytes());
    for l in LOADS {
        c[l + 4..l + 8].copy_from_slice(&((SLOT - (l + 8)) as i32).to_le_bytes());
    }
    c
}

/// `mov eax, kind ; ret`.
pub fn picker_code(kind: u32) -> Vec<u8> {
    let mut c = vec![0xb8];
    c.extend(kind.to_le_bytes());
    c.push(0xc3);
    c
}

/// Compares `site`'s bytes in the image of `size` bytes at `base`.
///
/// # Safety
/// The image is mapped.
pub unsafe fn matches(base: usize, size: usize, site: &Site) -> Patched {
    if site.at.checked_add(site.bytes.len()).is_none_or(|end| end > size) {
        return Patched::Failed("outside the image");
    }
    // SAFETY: inside the mapped image (checked above).
    let there = unsafe { std::slice::from_raw_parts((base + site.at) as *const u8, site.bytes.len()) };
    if there == site.bytes { Patched::Done } else { Patched::Differs }
}

/// Writes `code` over `site` if its bytes are the expected ones.
///
/// # Safety
/// The image stays mapped and no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn write(base: usize, size: usize, site: &Site, code: &[u8]) -> Patched {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if code.len() > site.bytes.len() {
        return Patched::Failed("replacement longer than the bytes compared");
    }
    // SAFETY: the caller's promise.
    let found = unsafe { matches(base, size, site) };
    if found != Patched::Done {
        return found;
    }
    let at = base + site.at;
    let mut old = 0;
    // SAFETY: inside the image (checked); made writable for this and put
    // back; nothing runs it yet.
    unsafe {
        if VirtualProtect(at as *const _, code.len(), PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return Patched::Failed("Windows would not make it writable");
        }
        std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, code.len());
        VirtualProtect(at as *const _, code.len(), old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), at as *const _, code.len());
    }
    Patched::Done
}

/// Applies what the switches ask for; a line each in the log and on
/// standard output. `output_only`: only `VICTORY_OUTPUT` (with FSR).
/// `series_s`: the title runs as a Series S, whose render size its own
/// upscaler's scale must keep: `VICTORY_RENDER_SCALE` and
/// `VICTORY_DYNAMIC_RES` are left out there (said why). The scale patch is
/// the Series X one; at 1.0 on a Series S the title stopped at its first
/// frames on an `int3` of its own (4 Dec, launcher runs at a 1080p screen).
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped and no thread runs its
/// code yet.
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize, output_only: bool, series_s: bool) {
    let mut asked: Vec<(&Site, Vec<u8>, String)> = Vec::new();
    if let Some((w, h)) = asked_output() {
        asked.push((&OUTPUT, output_code(w, h), format!("{w}x{h}")));
        if (w, h) != (3840, 2160) || pool_check_always() {
            asked.push((&POOL_CHECK, pool_check_code(), format!("{w}x{h}")));
        }
        // From TaynanGT/Vice-Tay 33e9fed293 (after DexNom/VIctory): below
        // 4K the UI laid out at 4K and scaled onto the output (FSR or not).
        if legacy_ui((w, h)) {
            let patches = legacy_ui_code(w, h);
            // SAFETY: the caller's promise.
            let differs = patches.iter().map(|(site, _)| (site, unsafe { matches(base, size, site) })).find(|(_, m)| *m != Patched::Done);
            if let Some((site, found)) = differs {
                tracing::warn!(site = %format_args!("{:#x}", site.at), what = site.what, ?found, "resolution: legacy UI not patched (another build?); the UI stays laid out on the output");
                println!("resolution: legacy UI not patched, {} at title+{:#x}: {found:?}", site.what, site.at);
            } else {
                let value = format!("legacy UI {}x{} on a {w}x{h} output (VICTORY_LEGACY_UI)", LEGACY_UI.0, LEGACY_UI.1);
                asked.extend(patches.into_iter().map(|(site, code)| (site, code, value.clone())));
            }
        }
    }
    // With FSR (VICTORY_FSR_4K) the output size alone: FSR sets its own
    // render scale and upscaler.
    if !output_only {
        // From ProjectLeonida/mandy fc48622c2: the lowest scale of the
        // title's dynamic resolution, over VICTORY_RENDER_SCALE.
        let scale_asked = std::env::var_os("VICTORY_RENDER_SCALE").is_some() || std::env::var_os("VICTORY_DYNAMIC_RES").is_some();
        if series_s {
            if scale_asked {
                tracing::warn!("resolution: VICTORY_RENDER_SCALE / VICTORY_DYNAMIC_RES left out on a Series S (its render size stays the title's own)");
                println!("resolution: render scale left out on a Series S (the title's own render size)");
            }
        } else if let Some(s) = asked_dynamic_res() {
            asked.push((&OWN_SCALE, own_scale_code(s), format!("{s}, the title's dynamic resolution above it (VICTORY_DYNAMIC_RES)")));
        } else if let Some(s) = asked_render_scale() {
            asked.push((&OWN_SCALE, own_scale_code(s), format!("{s}")));
        }
        if let Some(s) = asked_ffx_scale() {
            asked.push((&FFX_SCALE, ffx_scale_code(s), format!("{s}")));
        }
        if let Some(kind) = asked_upscaler() {
            asked.push((&PICKER, picker_code(kind), format!("returns {kind}")));
        }
    }
    for (site, code, value) in asked {
        // SAFETY: the caller's promise.
        let done = unsafe { write(base, size, site, &code) };
        let offset = format!("{:#x}", site.at);
        match done {
            Patched::Done => tracing::info!(site = %offset, what = site.what, value, "resolution: patched"),
            Patched::Differs => tracing::warn!(site = %offset, what = site.what, "resolution: not patched, the title's bytes there are not the ones expected (another build?)"),
            Patched::Failed(why) => tracing::warn!(site = %offset, what = site.what, why, "resolution: not patched"),
        }
        println!("resolution: {} ({value}) at title+{offset}: {done:?}", site.what);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switches_parse() {
        // From ProjectLeonida/mandy fc48622c2.
        assert_eq!(parse_dynamic_res("1080", 1440), Some(0.75));
        assert_eq!(parse_dynamic_res(" 1440 ", 2160), Some(2.0 / 3.0));
        assert_eq!(parse_dynamic_res("2160", 1440), Some(1.0));
        assert_eq!(parse_dynamic_res("720", 2160), None);
        assert_eq!(parse_dynamic_res("0", 1440), None);
        assert_eq!(parse_dynamic_res("lots", 1440), None);
        assert_eq!(parse_output("1920x1080"), Some((1920, 1080)));
        assert_eq!(parse_output(" 2560X1440 "), Some((2560, 1440)));
        assert_eq!(parse_output("1600x900"), None);
        assert_eq!(parse_output("1080p"), None);
        assert_eq!(parse_render_scale("0.67"), Some(0.67));
        assert_eq!(parse_render_scale("0.5"), Some(0.5));
        assert_eq!(parse_render_scale("1"), Some(1.0));
        assert_eq!(parse_render_scale("0.4"), None);
        assert_eq!(parse_render_scale("1.5"), None);
    }

    /// The calls and loads in the bytes compared are the ones the
    /// replacement keeps.
    #[test]
    fn the_output_block_is_the_titles() {
        let b = OUTPUT.bytes;
        assert_eq!(b.len(), 61);
        let target = |op_end: usize| (OUTPUT.at + op_end) as i64 + i64::from(i32::from_le_bytes(b[op_end - 4..op_end].try_into().unwrap()));
        assert_eq!(target(27), SET_SCREEN_SIZE as i64);
        assert_eq!(target(50), SET_SCREEN_SIZE as i64);
        assert_eq!(target(61), HEIGHT_CHANGED as i64);
        assert_eq!(target(41), SCREEN_HEIGHT as i64);
        assert_eq!(target(6), (SCREEN_HEIGHT - 4) as i64, "the width before it");
        // jne to the else path at 29; jmp +0x20 and je +7 both land at the end.
        assert_eq!((b[14], 16 + b[15] as usize), (0x75, 29));
        assert_eq!((b[27], 29 + b[28] as usize), (0xeb, 61));
        assert_eq!((b[52], 54 + b[53] as usize), (0x74, 61));
    }

    #[test]
    fn the_output_code_keeps_the_titles_else_path() {
        let c = output_code(1920, 1080);
        assert_eq!(c.len(), OUTPUT.bytes.len());
        assert_eq!(c[0], 0xb8);
        assert_eq!(c[1..5], 1920u32.to_le_bytes());
        assert_eq!(c[5..11], [0x89, 0x86, 0x04, 0x02, 0x00, 0x00]);
        assert_eq!(c[12..16], 1080u32.to_le_bytes());
        assert_eq!(c[16..22], [0x89, 0xbe, 0x08, 0x02, 0x00, 0x00]);
        let target = |op_end: usize| (OUTPUT.at + op_end) as i64 + i64::from(i32::from_le_bytes(c[op_end - 4..op_end].try_into().unwrap()));
        assert_eq!(c[22..24], [0x8b, 0x2d]);
        assert_eq!(target(28), SCREEN_HEIGHT as i64);
        assert_eq!(c[32], 0xe8);
        assert_eq!(target(37), SET_SCREEN_SIZE as i64);
        assert_eq!(c[37..40], [0x39, 0xfd, 0x74]);
        assert_eq!(41 + c[40] as usize, 61, "je lands at the end");
        assert_eq!(c[43], 0xe8);
        assert_eq!(target(48), HEIGHT_CHANGED as i64);
        assert_eq!(c[48], 0xeb);
        assert_eq!(50 + c[49] as usize, 61, "jmp lands at the end");
        assert!(c[50..].iter().all(|&x| x == 0xcc));
    }

    #[test]
    fn the_scale_codes() {
        let own = own_scale_code(0.5);
        assert_eq!(own[..6], OWN_SCALE.bytes[..6]);
        assert_eq!(own[6..], 0.5f32.to_le_bytes());
        assert_eq!(OWN_SCALE.bytes[6..], (2.0f32 / 3.0).to_le_bytes());
        let ffx = ffx_scale_code(0.75);
        assert_eq!(ffx.len(), FFX_SCALE.bytes.len());
        assert_eq!(ffx[0x64..0x68], 0.75f32.to_le_bytes());
        for at in [0x28, 0x32] {
            assert_eq!(ffx[at..at + 4], [0xc5, 0xfa, 0x10, 0x05], "vmovss xmm0, [rip+d]");
            let disp = i32::from_le_bytes(ffx[at + 4..at + 8].try_into().unwrap());
            assert_eq!(at as i32 + 8 + disp, 0x64);
        }
        // Only the two displacements and the padding change.
        let changed: Vec<usize> = (0..ffx.len()).filter(|&i| ffx[i] != FFX_SCALE.bytes[i]).collect();
        assert!(changed.iter().all(|&i| (0x2c..0x30).contains(&i) || (0x36..0x3a).contains(&i) || (0x64..0x68).contains(&i)));
        assert_eq!(picker_code(7), [0xb8, 7, 0, 0, 0, 0xc3]);
        assert_eq!(pool_check_code(), [0x48, 0x3d, 0xff, 0xff, 0x1f, 0x00, 0xeb, 0x01]);
    }

    /// From TaynanGT/Vice-Tay 33e9fed293 (after DexNom/VIctory): the pool
    /// and the cave's jumps.
    #[test]
    fn the_legacy_ui_code() {
        // Two 4K legacy surfaces and two 1440p targets (Vice-Tay's value);
        // the same sum with 1080p targets is Series S's own pool.
        assert_eq!(legacy_ui_pool(), 0x5e0_0000);
        assert_eq!((ui_surface_bytes(3840, 2160) * 2 + ui_surface_bytes(1920, 1080) * 2).next_multiple_of(2 << 20), 0x520_0000);
        assert_eq!(ui_pool_code(), [0xb9, 0x00, 0x00, 0xe0, 0x05]);
        let jump = settings_copy_code();
        assert_eq!(jump.len(), SETTINGS_COPY.bytes.len());
        assert_eq!(jump[0], 0xe9);
        assert_eq!((SETTINGS_COPY.at + 5) as i64 + i64::from(i32::from_le_bytes(jump[1..5].try_into().unwrap())), SETTINGS_CAVE.at as i64);
        assert!(jump[5..].iter().all(|&b| b == 0x90));
        let cave = settings_cave_code(1920, 1080);
        assert!(cave.len() <= SETTINGS_CAVE.bytes.len());
        assert_eq!(cave[..8], SETTINGS_COPY.bytes[..8], "the copy's own store first");
        assert_eq!(cave[8..15], [0xc6, 0x86, 0x38, 0x06, 0x00, 0x00, 0x01]);
        assert_eq!(cave[17..21], 3840u32.to_le_bytes());
        assert_eq!(cave[21..25], 2160u32.to_le_bytes());
        assert_eq!(cave[34..38], 1920u32.to_le_bytes());
        assert_eq!(cave[38..42], 1080u32.to_le_bytes());
        let end = cave.len();
        assert_eq!(cave[end - 5], 0xe9);
        let back = (SETTINGS_CAVE.at + end) as i64 + i64::from(i32::from_le_bytes(cave[end - 4..].try_into().unwrap()));
        assert_eq!(back, (SETTINGS_COPY.at + SETTINGS_COPY.bytes.len()) as i64, "back right after the patched store");
        assert!(!legacy_ui((3840, 2160)));
    }

    /// With the user's own executable named by
    /// `VICTORY_DISPLAY_PROFILE_TEST_IMAGE` (not part of the repository;
    /// nothing checked without it): mapped as Windows maps it, every place
    /// the legacy UI and the output patch change holds the bytes compared,
    /// and once written a second patch is refused.
    #[test]
    fn patches_the_retail_image_for_the_legacy_ui() {
        let Some(path) = std::env::var_os("VICTORY_DISPLAY_PROFILE_TEST_IMAGE") else {
            return;
        };
        let file = std::fs::read(path).unwrap();
        let info = victory_pe::ImageInfo::parse(&file).unwrap();
        let mut image = vec![0u8; info.size_of_image as usize];
        for s in &info.sections {
            let (va, raw, len) = (s.rva as usize, s.file_offset as usize, s.file_size.min(s.virtual_size) as usize);
            image[va..va + len].copy_from_slice(&file[raw..raw + len]);
        }
        let size = image.len();
        for (w, h) in [(1920, 1080), (2560, 1440), (1280, 720), (1664, 936)] {
            let mut copy = image.clone();
            let base = copy.as_ptr() as usize;
            let mut sites: Vec<(&Site, Vec<u8>)> = legacy_ui_code(w, h).into();
            sites.push((&OUTPUT, output_code(w, h)));
            sites.push((&POOL_CHECK, pool_check_code()));
            for (site, code) in &sites {
                // SAFETY: inside our copy.
                assert_eq!(unsafe { matches(base, size, site) }, Patched::Done, "{}", site.what);
                copy[site.at..site.at + code.len()].copy_from_slice(code);
            }
            for (site, _) in &sites {
                // SAFETY: as above.
                assert_eq!(unsafe { matches(base, size, site) }, Patched::Differs, "{}", site.what);
            }
            // The cave sits in executable code, ends before the next
            // function, and the settings copy jumps into it.
            let cave_end = SETTINGS_CAVE.at + SETTINGS_CAVE.bytes.len();
            assert_eq!(copy[cave_end - 1], 0xcc);
            assert_ne!(copy[cave_end], 0xcc, "the next function starts after the padding");
            assert_eq!(copy[SETTINGS_CAVE.at - 1], 0xcc);
        }
        let text = info.sections.iter().find(|s| {
            let va = s.rva as usize;
            (va..va + s.virtual_size as usize).contains(&SETTINGS_CAVE.at)
        });
        assert!(text.is_some_and(|s| s.characteristics & 0x2000_0000 != 0), "the cave is executable");
    }

    #[cfg(windows)]
    #[test]
    fn a_site_is_written_only_over_its_bytes() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, VirtualAlloc, VirtualFree};
        // SAFETY: fresh memory of our own, read-only to code as the image's is.
        unsafe {
            let place = VirtualAlloc(std::ptr::null(), 0x1000, MEM_COMMIT | MEM_RESERVE, 0x40) as *mut u8;
            assert!(!place.is_null());
            let site = Site { at: 0x100, what: "test", bytes: OWN_SCALE.bytes };
            std::ptr::copy_nonoverlapping(site.bytes.as_ptr(), place.add(0x100), site.bytes.len());
            let mut old = 0;
            windows_sys::Win32::System::Memory::VirtualProtect(place.cast(), 0x1000, PAGE_EXECUTE_READ, &mut old);
            assert_eq!(write(place as usize, 0x1000, &site, &own_scale_code(0.5)), Patched::Done);
            assert_eq!(std::slice::from_raw_parts(place.add(0x106), 4), 0.5f32.to_le_bytes());
            // Already changed: its bytes differ now, nothing is written again.
            assert_eq!(write(place as usize, 0x1000, &site, &own_scale_code(0.75)), Patched::Differs);
            assert_eq!(std::slice::from_raw_parts(place.add(0x106), 4), 0.5f32.to_le_bytes());
            let far = Site { at: 0xffa, what: "test", bytes: OWN_SCALE.bytes };
            assert!(matches!(write(place as usize, 0x1000, &far, &own_scale_code(0.5)), Patched::Failed(_)));
            VirtualFree(place.cast(), 0, MEM_RELEASE);
        }
    }
}
