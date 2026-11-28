//! The device titles get from device creation, laid out as their inlined
//! code expects: the object header, then device fields. Its table starts
//! like the PC device interface (IUnknown, the object methods, then the
//! device methods in PC order); console additions follow. Methods we have
//! not written log their table offset and fail, so a run shows what to
//! write next.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;

use crate::object::{
    self, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, HRESULT, Iid, Object, S_FALSE, S_OK, Table, This,
    guid, guid_text,
};
use crate::{
    descriptor, dxgi, fence, frame, list, pipeline, query, queue, resource, root, signature,
};

/// What D3D returns when none of the requested feature levels is supported.
const UNSUPPORTED: HRESULT = 0x887A_0004_u32 as i32;

/// The device interface id (the same as on PC). Titles also import it as
/// data.
pub static IID: Iid = guid(
    0x189819f1,
    0x1db6,
    0x4b57,
    [0xbe, 0x54, 0x18, 0x21, 0x33, 0x9b, 0x85, 0xf7],
);

/// The levels the device answers to, as on PC: `ID3D12Device1` to
/// `ID3D12Device8`, and `ID3D12Device11`, which the title creates
/// its device as. Each level's table is the one before plus its methods.
const LEVEL_IIDS: [Iid; 9] = [
    guid(
        0x77acce80,
        0x638e,
        0x4e65,
        [0x88, 0x95, 0xc1, 0xf2, 0x33, 0x86, 0x86, 0x3e],
    ),
    guid(
        0x30baa41e,
        0xb15b,
        0x475c,
        [0xa0, 0xbb, 0x1a, 0xf5, 0xc5, 0xb6, 0x43, 0x28],
    ),
    guid(
        0x81dadc15,
        0x2bad,
        0x4392,
        [0x93, 0xc5, 0x10, 0x13, 0x45, 0xc4, 0xaa, 0x98],
    ),
    guid(
        0xe865df17,
        0xa9ee,
        0x46f9,
        [0xa4, 0x63, 0x30, 0x98, 0x31, 0x5a, 0xa2, 0xe5],
    ),
    guid(
        0x8b4f173b,
        0x2fea,
        0x4b80,
        [0x8f, 0x58, 0x43, 0x07, 0x19, 0x1a, 0xb9, 0x5d],
    ),
    guid(
        0xc70b221b,
        0x40e4,
        0x4a17,
        [0x89, 0xaf, 0x02, 0x5a, 0x07, 0x27, 0xa6, 0xdc],
    ),
    guid(
        0x5c014b53,
        0x68a1,
        0x4b9b,
        [0x8b, 0xd1, 0xdd, 0x60, 0x46, 0xb9, 0x35, 0x8b],
    ),
    guid(
        0x728f1fa2,
        0xea11,
        0x4a9f,
        [0x9b, 0x52, 0x9b, 0x42, 0xa4, 0x84, 0xd5, 0xc9],
    ),
    guid(
        0x5405c344,
        0xd457,
        0x444e,
        [0xb4, 0xdd, 0x23, 0x66, 0xe4, 0x5a, 0xee, 0x39],
    ),
];

/// Whether `iid` names the device: its first interface or a newer level.
pub(crate) fn is_device(iid: *const Iid) -> bool {
    object::is(iid, &[IID]) || object::is(iid, &LEVEL_IIDS)
}

/// The interface version these layouts were checked against (2.4). Both
/// Minecraft (March 2022) and the title (April 2026) pass it.
pub const CHECKED_VERSION: u32 = 0x0002_0004;

/// Feature level 12_2, what the console hardware supports.
const HIGHEST_FEATURE_LEVEL: u32 = 0xc200;

#[repr(C)]
pub struct Device {
    object: Object,
    /// GPU address of a null constant buffer; none yet.
    null_constant_buffer: u64,
    /// Byte 0 non-zero: calls the title would otherwise inline come to the
    /// table. The rest is reserved.
    out_of_line: [u32; 16],
}
const _: () = assert!(size_of::<Device>() == 0x58);

/// One device per process, as on the console.
pub(crate) static DEVICE: Device = Device {
    object: Object::new(&FUNCTIONS),
    null_constant_buffer: 0,
    out_of_line: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
};

pub(crate) fn device() -> This {
    (&raw const DEVICE).cast()
}

/// Device creation: `(adapter, parameters, iid, out)`. The parameters start
/// with the interface version; the rest (ring and scratch sizes, features
/// to leave out) does not matter to us yet.
pub extern "system" fn create(
    _adapter: *const c_void,
    parameters: *const u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if parameters.is_null() || iid.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes its parameters and an id.
    let (version, iid) = unsafe { (parameters.read(), &*iid) };
    tracing::info!(version = format_args!("{version:#x}"), "D3D12.X device");
    if version != CHECKED_VERSION {
        tracing::warn!(
            version = format_args!("{version:#x}"),
            "device layouts were checked against {CHECKED_VERSION:#x} only"
        );
    }
    if !is_device(iid) {
        tracing::warn!(iid = %guid_text(iid), "device created as an unknown interface");
        return E_NOINTERFACE;
    }
    if out.is_null() {
        return S_FALSE;
    }
    if *iid == LEVEL_IIDS[8] {
        NEWER.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    object::answer(object::DEVICE, iid, Some(device()), out)
}

/// Set when the title creates the device as `ID3D12Device11`. Its lists and
/// queues then have the newer layouts (two more methods each; see
/// `list` and `queue`), although the interface version stays 2.4.
/// shortcut: the creation interface is the only sign of the newer layouts
/// we have (the title, April 2026, versus Minecraft, March 2022);
/// look for a better one if a title breaks the rule.
static NEWER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn newer() -> bool {
    NEWER.load(std::sync::atomic::Ordering::Relaxed)
}

/// The device, or its DXGI side.
extern "system" fn query_interface(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = if is_device(iid) {
        Some(this)
    } else if object::is(iid, &dxgi::DEVICE_IIDS) {
        Some(dxgi::device())
    } else {
        None
    };
    object::answer(object::DEVICE, iid, found, out)
}

/// What `D3D12ConfigureVirtualMemoryX` takes and fills in.
#[repr(C)]
pub struct VirtualMemory {
    flags: u32,
    /// GPU page table size in 4 MiB pages.
    page_table_pages: u32,
    /// Memory kept across title processes for the frame buffer.
    preserved_bytes: u32,
    /// Out: the range graphics addresses fall in.
    lowest: u64,
    highest: u64,
}
const _: () = assert!(size_of::<VirtualMemory>() == 0x20);

/// `d3d12_xs!D3D12ConfigureVirtualMemoryX`, called before any graphics
/// allocation. The inputs size console structures we do not have; the
/// range out is all of user space, since GPU addresses are CPU addresses.
pub extern "system" fn configure_virtual_memory(config: *mut VirtualMemory) -> HRESULT {
    // SAFETY: the title passes its configuration (null is tolerated).
    let Some(config) = (unsafe { config.as_mut() }) else {
        return E_INVALIDARG;
    };
    tracing::info!(
        flags = config.flags,
        page_table_pages = config.page_table_pages,
        preserved_bytes = config.preserved_bytes,
        "graphics virtual memory"
    );
    (config.lowest, config.highest) = user_space();
    S_OK
}

fn user_space() -> (u64, u64) {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};
        // SAFETY: plain data, filled in by the call.
        let mut info: SYSTEM_INFO = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer.
        unsafe { GetSystemInfo(&mut info) };
        (
            info.lpMinimumApplicationAddress as u64,
            info.lpMaximumApplicationAddress as u64,
        )
    }
    #[cfg(not(windows))]
    (0x1_0000, 0x7fff_fffe_ffff)
}

extern "system" fn node_count(_: This) -> u32 {
    1
}

/// Feature query 2: the highest of the requested feature levels we support.
#[repr(C)]
struct FeatureLevels {
    count: u32,
    requested: *const u32,
    highest: u32,
}

/// Feature query 0, what an RDNA 2 GPU reports. The console's layout has
/// one field more than PC's (index 11).
const OPTIONS: [u32; 16] = [
    1,  // double-precision shader operations
    1,  // output-merger logic operations
    2,  // minimum precision: 16-bit
    3,  // tiled resources tier
    3,  // resource binding tier
    1,  // stencil reference from pixel shaders
    1,  // typed UAV loads of more formats
    1,  // rasterizer-ordered views
    3,  // conservative rasterization tier
    40, // GPU address bits per resource
    0,  // 64 KiB standard swizzle
    0,  // console-only field
    0,  // cross-node sharing tier
    0,  // cross-adapter row-major textures
    1,  // viewport and render target index from any stage
    2,  // resource heap tier
];

extern "system" fn check_feature_support(
    _: This,
    feature: u32,
    data: *mut c_void,
    size: u32,
) -> HRESULT {
    const OPTIONS_QUERY: u32 = 0;
    const ARCHITECTURE: u32 = 1;
    const FEATURE_LEVELS: u32 = 2;
    const FORMAT_SUPPORT: u32 = 3;
    const MULTISAMPLE: u32 = 4;
    let expected = match feature {
        OPTIONS_QUERY => size_of_val(&OPTIONS),
        ARCHITECTURE => 16,
        FEATURE_LEVELS => size_of::<FeatureLevels>(),
        FORMAT_SUPPORT => 12,
        MULTISAMPLE => 16,
        _ => {
            tracing::warn!(feature, size, "device feature query not implemented");
            return E_NOTIMPL;
        }
    };
    if data.is_null() || size as usize != expected {
        return E_INVALIDARG;
    }
    match feature {
        OPTIONS_QUERY => {
            // SAFETY: checked size and non-null.
            unsafe { data.cast::<[u32; 16]>().write_unaligned(OPTIONS) };
            S_OK
        }
        ARCHITECTURE => {
            // SAFETY: checked size and non-null.
            let a = unsafe { &mut *data.cast::<[u32; 4]>() };
            if a[0] != 0 {
                return E_INVALIDARG; // one node only
            }
            // Not tile-based; unified, cache-coherent memory.
            a[1..].copy_from_slice(&[0, 1, 1]);
            S_OK
        }
        FORMAT_SUPPORT => {
            // SAFETY: checked size and non-null.
            let q = unsafe { &mut *data.cast::<[u32; 3]>() };
            // shortcut: every use of every format; answer from the host
            // device once there is one.
            q[1] = 0x7fff_ffff;
            q[2] = 0xffff;
            S_OK
        }
        MULTISAMPLE => {
            // SAFETY: checked size and non-null.
            let q = unsafe { &mut *data.cast::<[u32; 4]>() };
            // Format, sample count, flags in; one quality level out for the
            // counts the hardware has.
            q[3] = u32::from(matches!(q[1], 1 | 2 | 4 | 8));
            S_OK
        }
        _ => feature_levels(data),
    }
}

fn feature_levels(data: *mut c_void) -> HRESULT {
    // SAFETY: the caller checked size and non-null.
    let query = unsafe { &mut *data.cast::<FeatureLevels>() };
    if query.requested.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes `count` levels.
    let requested = unsafe { std::slice::from_raw_parts(query.requested, query.count as usize) };
    match requested
        .iter()
        .copied()
        .filter(|&l| l <= HIGHEST_FEATURE_LEVEL)
        .max()
    {
        Some(level) => {
            query.highest = level;
            S_OK
        }
        None => UNSUPPORTED,
    }
}

/// Device methods 0x1c8 and 0x218 (`SLOT`). The title calls both
/// (title+0x2477578 and title+0x24800d5) as `(this, description, interface
/// id, out)`, asks for `ID3D12PipelineState`, and on success keeps the
/// object `out` names and draws with it; on failure it goes without that
/// pipeline, silently. What the descriptions hold is not known: the calls
/// fail as they always did, with `out` null, and the first ones log the
/// description's words and what its first word points at, so that the two
/// methods can be written.
/// shortcut: not implemented. Answering `S_OK` here without making the
/// pipeline would hand the title whatever its stack held as an object.
/// 0x218 is now `DeserializeComputePipelineStateX` ([`deserialize_compute`]);
/// it comes here only when off or when its description does not hold
/// together. 0x1c8 is the graphics counterpart ([`deserialize_graphics`]),
/// here likewise only when off or refused; it also logs its stage records
/// ([`stage_records`]) and can dump its parts ([`dump_graphics_description`]).
extern "system" fn unknown_pipeline<const SLOT: usize>(
    _: This,
    desc: *const u8,
    _iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    use std::sync::atomic::{AtomicU32, Ordering};
    static CALLS: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];
    let calls = CALLS[usize::from(SLOT == 0x218)].fetch_add(1, Ordering::Relaxed) + 1;
    if SLOT == 0x1c8 {
        dump_graphics_description(desc as usize);
    }
    if !out.is_null() {
        // SAFETY: the title's out pointer (a local of its own).
        unsafe { *out = std::ptr::null() };
    }
    if calls <= 4 || calls.is_power_of_two() {
        // Sixteen 64-bit words at `at`, read through the kernel: neither
        // pointer is known to be mapped.
        #[cfg(windows)]
        let words = |at: usize| -> Option<Vec<u64>> {
            let mut bytes = [0u8; 128];
            (at != 0 && crate::host::read_into(at as *const u8, &mut bytes)).then(|| {
                bytes
                    .as_chunks::<8>().0.iter()
                    .map(|c| c.iter().rev().fold(0u64, |v, &b| v << 8 | u64::from(b)))
                    .collect()
            })
        };
        #[cfg(not(windows))]
        let words = |_: usize| None::<Vec<u64>>;
        let description = words(desc as usize);
        let first = description
            .as_ref()
            .and_then(|w| words(w[0] as usize));
        // 0x1c8: the stage records after the root signature and two
        // pipeline-wide parts (word 5 on, 4 words each).
        let stages = if SLOT == 0x1c8 {
            stage_records(desc as usize).map(|s| s.to_string())
        } else {
            None
        };
        tracing::warn!(
            slot = format_args!("{:#x}", SLOT),
            calls,
            stages = format_args!("{}", stages.as_deref().unwrap_or("-")),
            description = format_args!("{description:x?}"),
            first_points_at = format_args!("{first:x?}"),
            "a pipeline creation method that is not implemented: the title goes without this pipeline"
        );
    }
    E_NOTIMPL
}

/// The stage records of a device method 0x1c8 description, as the
/// description logs suggest it (the graphics counterpart of 0x218's): the
/// root signature, the pipeline registers and pipeline metadata as address
/// and size, then from word 5 one record of 4 words per stage slot, (code
/// address, size, program metadata address, size), the code 256-byte
/// aligned. Records are read while they are all zero (an unused slot) or
/// look like one; the result names the slots read and the used ones with
/// their code and metadata sizes. `None` if the description is not there.
#[cfg_attr(not(windows), allow(unused_variables))]
fn stage_records(desc: usize) -> Option<StageRecords> {
    const MOST_SLOTS: usize = 16;
    let mut bytes = [0u8; 8 * (5 + 4 * MOST_SLOTS)];
    #[cfg(windows)]
    let got = crate::host::read_there(desc as *const u8, &mut bytes);
    #[cfg(not(windows))]
    let got = 0;
    if desc == 0 || got < 8 * 5 {
        return None;
    }
    let word = |i: usize| u64::from_le_bytes(bytes[8 * i..8 * i + 8].try_into().expect("8 bytes"));
    let mut records = StageRecords::default();
    for slot in 0..MOST_SLOTS {
        let at = 5 + 4 * slot;
        if 8 * (at + 4) > got {
            break;
        }
        let [code, code_len, meta, meta_len] = [word(at), word(at + 1), word(at + 2), word(at + 3)];
        if [code, code_len, meta, meta_len] == [0; 4] {
            continue;
        }
        let plausible = code != 0
            && code % 0x100 == 0
            && (1..=16 << 20).contains(&code_len)
            && meta != 0
            && (1..=1 << 20).contains(&meta_len);
        if !plausible {
            break;
        }
        records.used.push((slot, code_len, meta_len));
    }
    // Unused slots after the last used one may be past the description.
    records.slots = records.used.last().map_or(0, |u| u.0 + 1);
    Some(records)
}

/// `VICTORY_DESERIALIZE_X_DUMP=<dir>`: each distinct device method 0x1c8
/// description (the first [`DUMP_MOST`], by the hash of everything it points
/// at) into `dir`, for reading offline: `<hash>.desc` (its 17 words), then
/// `<hash>.p0` and `<hash>.p1` (the two pipeline-wide parts) and
/// `<hash>.s<slot>.code` / `.s<slot>.meta` per used stage. Title data: keep
/// the directory outside the repository.
const DUMP_MOST: usize = 256;

#[cfg_attr(not(windows), allow(unused_variables))]
fn dump_graphics_description(desc: usize) {
    use std::sync::{Mutex, OnceLock};
    static DIR: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    static SEEN: Mutex<Vec<[u8; 32]>> = Mutex::new(Vec::new());
    let Some(dir) = DIR.get_or_init(|| {
        let d = std::env::var_os("VICTORY_DESERIALIZE_X_DUMP").map(std::path::PathBuf::from)?;
        std::fs::create_dir_all(&d).ok()?;
        Some(d)
    }) else {
        return;
    };
    if SEEN.lock().unwrap_or_else(|e| e.into_inner()).len() >= DUMP_MOST {
        return;
    }
    // Up to the third stage slot's last word.
    let mut words = [0u8; 8 * 17];
    #[cfg(windows)]
    let got = desc != 0 && crate::host::read_into(desc as *const u8, &mut words);
    #[cfg(not(windows))]
    let got = false;
    if !got {
        return;
    }
    let w = |i: usize| u64::from_le_bytes(words[8 * i..8 * i + 8].try_into().expect("8 bytes"));
    let blob = |at: u64, len: u64| -> Option<Vec<u8>> {
        if at == 0 || len == 0 || len > 16 << 20 {
            return None;
        }
        let mut b = vec![0u8; len as usize];
        #[cfg(windows)]
        let ok = crate::host::read_into(at as *const u8, &mut b);
        #[cfg(not(windows))]
        let ok = false;
        ok.then_some(b)
    };
    let mut files: Vec<(String, Vec<u8>)> = vec![("desc".into(), words.to_vec())];
    for (i, at) in [1usize, 3].into_iter().enumerate() {
        if let Some(b) = blob(w(at), w(at + 1)) {
            files.push((format!("p{i}"), b));
        }
    }
    for slot in 0..3 {
        let at = 5 + 4 * slot;
        if let Some(b) = blob(w(at), w(at + 1)) {
            files.push((format!("s{slot}.code"), b));
        }
        if let Some(b) = blob(w(at + 2), w(at + 3)) {
            files.push((format!("s{slot}.meta"), b));
        }
    }
    let mut hasher = blake3::Hasher::new();
    // Not the description's words: addresses differ between equal pipelines.
    for (name, b) in &files[1..] {
        hasher.update(name.as_bytes());
        hasher.update(b);
    }
    let hash = *hasher.finalize().as_bytes();
    {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.contains(&hash) || seen.len() >= DUMP_MOST {
            return;
        }
        seen.push(hash);
    }
    let stem: String = hash[..8].iter().map(|b| format!("{b:02x}")).collect();
    for (name, b) in files {
        let _ = std::fs::write(dir.join(format!("{stem}.{name}")), b);
    }
}

#[derive(Default)]
struct StageRecords {
    /// Slots up to the last used one.
    slots: usize,
    /// Used slots: (slot, code bytes, program metadata bytes).
    used: Vec<(usize, u64, u64)>,
}

impl std::fmt::Display for StageRecords {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} slots, {} used:", self.slots, self.used.len())?;
        for (slot, code, meta) in &self.used {
            write!(f, " [{slot}] code {code:#x} metadata {meta:#x}")?;
        }
        Ok(())
    }
}

/// Device method 0x218, `DeserializeComputePipelineStateX` (see
/// [`pipeline::deserialize_compute`]). On by default for the AMD upscaler's
/// calls only: FSR4 then runs its own ACO shaders (a sharp picture in run
/// ffx of 2026-11-26), where the title's own deserialized pipelines turned
/// the frame grey or black. `VICTORY_DESERIALIZE_X=0` turns it off. Off keeps the
/// old answer (a logged failure, the title going without the pipeline), as
/// does a description that does not hold together, and a call from a
/// caller `VICTORY_DESERIALIZE_X_CALLERS` leaves out.
///
/// - `VICTORY_DESERIALIZE_X_CALLERS=title|ffx|all` (default `ffx`; with `all` the known bad title programs are left out, `KNOWN_BAD`, and the frame is not grey, but interiors come out darker and edges blockier than with `ffx`, run final of 2026-11-26): take
///   only the title executable's calls (title+0x24800d5) or only the AMD
///   upscaler's (`amd_fidelityfx_upscaler_xbox.dll`), to tell which side's
///   pipelines draw wrong.
/// - `VICTORY_DESERIALIZE_X_MAKE_NOW=0`: hand out the pipeline without
///   translating it and making its host pipeline first (see `make_now` at
///   [`pipeline::deserialize_compute`]; on by default).
///
/// - `VICTORY_DESERIALIZE_X_BISECT=<k>/<n>`, `VICTORY_DESERIALIZE_X_ONLY=<hashes>`,
///   `VICTORY_DESERIALIZE_X_DENY=<hashes>`: which title programs are taken, by
///   shader hash ([`HashFilter`]; the AMD upscaler's always are).
///
/// Every pipeline made is logged once, with its caller and program.
extern "system" fn deserialize_compute(
    this: This,
    desc: *const pipeline::DeserializeComputeDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU32, Ordering};
    static ON: OnceLock<bool> = OnceLock::new();
    static CALLERS: OnceLock<Callers> = OnceLock::new();
    static MAKE_NOW: OnceLock<bool> = OnceLock::new();
    // First, so that the frame it skips is this function's.
    let caller = return_address();
    if *ON.get_or_init(|| std::env::var_os("VICTORY_DESERIALIZE_X").is_none_or(|v| v != "0")) {
        let place = caller_place(caller);
        let callers = *CALLERS.get_or_init(|| {
            let v = std::env::var("VICTORY_DESERIALIZE_X_CALLERS").unwrap_or_default();
            match v.trim().to_ascii_lowercase().as_str() {
                "title" => Callers::Title,
                "" | "ffx" => Callers::Ffx,
                "all" => Callers::All,
                other => {
                    tracing::warn!(value = other, "VICTORY_DESERIALIZE_X_CALLERS takes title, ffx or all; ffx it is");
                    Callers::Ffx
                }
            }
        });
        let taken = match callers {
            Callers::All => true,
            Callers::Title => place.kind == CallerKind::Title,
            Callers::Ffx => place.kind == CallerKind::Ffx,
        };
        if !taken {
            static SKIPPED: AtomicU32 = AtomicU32::new(0);
            if SKIPPED.fetch_add(1, Ordering::Relaxed) < 16 {
                tracing::info!(caller = %place, "a deserialized compute pipeline left to the old answer: VICTORY_DESERIALIZE_X_CALLERS leaves its caller out");
            }
        } else {
            let make_now = *MAKE_NOW
                .get_or_init(|| std::env::var_os("VICTORY_DESERIALIZE_X_MAKE_NOW").is_none_or(|v| v != "0"));
            static FILTER: OnceLock<HashFilter> = OnceLock::new();
            let filter = FILTER.get_or_init(|| {
                let f = HashFilter::from_env(|k| std::env::var(k).ok());
                tracing::info!(filter = %f, "deserialized compute pipelines: the filter on title programs");
                f
            });
            // The AMD upscaler's always pass: the filter looks for the title's bad ones.
            let is_ffx = place.kind == CallerKind::Ffx;
            let accept = |hash: &str| is_ffx || filter.accepts(hash);
            match pipeline::deserialize_compute(desc, iid, out, make_now, &accept) {
                Ok((hr, program)) => {
                    static MADE: AtomicU32 = AtomicU32::new(0);
                    let n = MADE.fetch_add(1, Ordering::Relaxed) + 1;
                    if n <= 512 {
                        let made = if out.is_null() {
                            std::ptr::null()
                        } else {
                            // SAFETY: the title's out pointer, just written.
                            unsafe { *out }
                        };
                        tracing::info!(
                            n,
                            caller = %place,
                            hr = format_args!("{hr:#x}"),
                            pipeline = ?made,
                            program,
                            "deserialized compute pipeline made"
                        );
                    }
                    return hr;
                }
                Err(why) if why.starts_with(pipeline::LEFT_OUT) => {
                    static LEFT: AtomicU32 = AtomicU32::new(0);
                    if LEFT.fetch_add(1, Ordering::Relaxed) < 512 {
                        tracing::info!(caller = %place, why, "a deserialized compute pipeline left to the old answer");
                    }
                }
                Err(why) => {
                    static SAID: AtomicU32 = AtomicU32::new(0);
                    if SAID.fetch_add(1, Ordering::Relaxed) < 512 {
                        tracing::warn!(caller = %place, why, "a deserialized compute pipeline that does not hold together");
                    }
                }
            }
        }
    }
    unknown_pipeline::<0x218>(this, desc.cast(), iid, out)
}

/// Device method 0x1c8, the graphics counterpart of
/// `DeserializeComputePipelineStateX` (see [`pipeline::deserialize_graphics`]).
/// Off by default (`VICTORY_DESERIALIZE_X_GRAPHICS=1` turns it on): with
/// every pipeline taken the frame turned grey (run g2 of 2026-11-26). Off keeps
/// the old answer (a logged failure, the title going without the
/// pipeline), as does a description that does not hold together or uses
/// what is not read yet, and a call from a caller left out.
///
/// - `VICTORY_DESERIALIZE_X_GRAPHICS_CALLERS=title|ffx|all` (default `all`).
/// - `VICTORY_DESERIALIZE_X_GRAPHICS_MAKE_NOW=1`: translate both stages and
///   make the host pipeline (on a worker) before answering, and fail the
///   call when that does not work (off: made early or at the first draw,
///   as other pipelines; a pipeline that is not made drops its draws, as
///   the title does without the pipeline today).
/// - `VICTORY_DESERIALIZE_X_GRAPHICS_BISECT=<k>/<n>`, `_ONLY=<hashes>`,
///   `_DENY=<hashes>`: which pipelines are taken, by the pixel program's
///   shader hash (the vertex program's for depth-only ones; [`HashFilter`]).
///
/// The first pipelines made, and every reason for the old answer (up to a
/// count), are logged.
#[cfg(windows)]
extern "system" fn deserialize_graphics(this: This, desc: *const u8, iid: *const Iid, out: *mut This) -> HRESULT {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU32, Ordering};
    static ON: OnceLock<bool> = OnceLock::new();
    static CALLERS: OnceLock<Callers> = OnceLock::new();
    static MAKE_NOW: OnceLock<bool> = OnceLock::new();
    static FILTER: OnceLock<HashFilter> = OnceLock::new();
    static MADE: AtomicU32 = AtomicU32::new(0);
    static LEFT: AtomicU32 = AtomicU32::new(0);
    static REFUSED: AtomicU32 = AtomicU32::new(0);
    let caller = return_address();
    if *ON.get_or_init(|| std::env::var_os("VICTORY_DESERIALIZE_X_GRAPHICS").is_some_and(|v| v == "1")) {
        let place = caller_place(caller);
        let callers = *CALLERS.get_or_init(|| {
            match std::env::var("VICTORY_DESERIALIZE_X_GRAPHICS_CALLERS")
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
                .as_str()
            {
                "title" => Callers::Title,
                "ffx" => Callers::Ffx,
                _ => Callers::All,
            }
        });
        let taken = match callers {
            Callers::All => true,
            Callers::Title => place.kind == CallerKind::Title,
            Callers::Ffx => place.kind == CallerKind::Ffx,
        };
        if taken {
            let make_now = *MAKE_NOW
                .get_or_init(|| std::env::var_os("VICTORY_DESERIALIZE_X_GRAPHICS_MAKE_NOW").is_some_and(|v| v == "1"));
            let filter = FILTER.get_or_init(|| {
                let f = HashFilter::from_env_named("VICTORY_DESERIALIZE_X_GRAPHICS", &[], |k| std::env::var(k).ok());
                tracing::info!(filter = %f, "deserialized graphics pipelines: the filter");
                f
            });
            let accept = |hash: &str| filter.accepts(hash);
            // A panic here would end the title (no unwinding past this
            // function): it is the old answer instead.
            let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                pipeline::deserialize_graphics(desc, iid, out, make_now, &accept)
            }))
            .unwrap_or_else(|_| Err("a panic putting the pipeline together".into()));
            match made {
                Ok((hr, summary)) => {
                    let n = MADE.fetch_add(1, Ordering::Relaxed) + 1;
                    if n <= 8 || n.is_power_of_two() {
                        let made = if out.is_null() {
                            std::ptr::null()
                        } else {
                            // SAFETY: the title's out pointer, just written.
                            unsafe { *out }
                        };
                        tracing::warn!(
                            n,
                            distinct = pipeline::DISTINCT_GRAPHICS.load(Ordering::Relaxed),
                            refused = REFUSED.load(Ordering::Relaxed),
                            caller = %place,
                            hr = format_args!("{hr:#x}"),
                            pipeline = ?made,
                            summary,
                            "deserialized graphics pipeline made"
                        );
                    }
                    return hr;
                }
                Err(why) if why.starts_with(pipeline::LEFT_OUT) => {
                    if LEFT.fetch_add(1, Ordering::Relaxed) < 64 {
                        tracing::info!(caller = %place, why, "a deserialized graphics pipeline left to the old answer");
                    }
                }
                Err(why) => {
                    let n = REFUSED.fetch_add(1, Ordering::Relaxed) + 1;
                    if n <= 256 || n.is_power_of_two() {
                        tracing::warn!(
                            n,
                            made = MADE.load(Ordering::Relaxed),
                            caller = %place,
                            why,
                            "a deserialized graphics pipeline refused: the old answer"
                        );
                    }
                }
            }
        }
    }
    unknown_pipeline::<0x1c8>(this, desc, iid, out)
}

/// Which title programs `DeserializeComputePipelineStateX` takes, to find
/// the ones that draw wrong in a few runs:
/// - `VICTORY_DESERIALIZE_X_BISECT=<k>/<n>`: those whose shader hash (the
///   16 hex digits of the log, as a u64) mod n is k;
/// - `VICTORY_DESERIALIZE_X_ONLY=<hash,hash>`: only those;
/// - `VICTORY_DESERIALIZE_X_DENY=<hash,hash>`: not those.
///
/// All that are set must agree. The rest get the old answer (the call fails).
/// Title programs whose translation draws wrong, always left to the old
/// answer (`VICTORY_DESERIALIZE_X_KNOWN_BAD=0` takes them too): the colour
/// grading lookup table builder and its seven variants (ACES-style shaper,
/// 3D image stores). Found by bisection on 2026-11-26: with 9fee3732b3d43198
/// alone the frame turns uniformly grey, with these eight left out every
/// other title program draws right. Why its translation is wrong is not
/// known yet (its selects check out; ACO's exec moves are the suspects).
const KNOWN_BAD: [u64; 8] = [
    0x9fee3732b3d43198,
    0x089433914d3330f0,
    0x19b5aded0ccd81b5,
    0x9bbb63774e1c9305,
    0x9d844d4e392d6baf,
    0xb8cf89c6658970bd,
    0xd2e69666136fa0be,
    0xd484b6dd9bcc1dbb,
];

#[derive(Debug, Default, PartialEq, Eq)]
struct HashFilter {
    bisect: Option<(u64, u64)>,
    only: Option<Vec<u64>>,
    deny: Vec<u64>,
}

impl HashFilter {
    fn from_env(var: impl Fn(&str) -> Option<String>) -> HashFilter {
        HashFilter::from_env_named("VICTORY_DESERIALIZE_X", &KNOWN_BAD, var)
    }

    /// The filter of the switches `<prefix>_BISECT`, `_ONLY`, `_DENY`, and
    /// `known_bad` unless `<prefix>_KNOWN_BAD=0`.
    fn from_env_named(prefix: &str, known_bad: &[u64], var: impl Fn(&str) -> Option<String>) -> HashFilter {
        let var = |k: &str| var(&format!("{prefix}_{k}"));
        let hashes = |v: String| -> Vec<u64> {
            v.split([',', ';', ' '])
                .filter_map(|h| u64::from_str_radix(h.trim(), 16).ok())
                .collect()
        };
        let bisect = var("BISECT").and_then(|v| {
            let (k, n) = v.trim().split_once('/')?;
            let (k, n) = (k.trim().parse().ok()?, n.trim().parse().ok()?);
            (n > 0 && k < n).then_some((k, n))
        });
        HashFilter {
            bisect,
            only: var("ONLY").map(hashes).filter(|h| !h.is_empty()),
            deny: {
                let mut deny = var("DENY").map(hashes).unwrap_or_default();
                if var("KNOWN_BAD").is_none_or(|v| v != "0") {
                    deny.extend(known_bad);
                }
                deny
            },
        }
    }

    fn accepts(&self, hash: &str) -> bool {
        let Ok(h) = u64::from_str_radix(hash, 16) else {
            return self.bisect.is_none() && self.only.is_none();
        };
        self.bisect.is_none_or(|(k, n)| h % n == k)
            && self.only.as_ref().is_none_or(|o| o.contains(&h))
            && !self.deny.contains(&h)
    }
}

impl std::fmt::Display for HashFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if *self == HashFilter::default() {
            return f.write_str("none (all title programs)");
        }
        if let Some((k, n)) = self.bisect {
            write!(f, "BISECT={k}/{n} ")?;
        }
        if let Some(o) = &self.only {
            write!(f, "ONLY={} hashes ", o.len())?;
        }
        if !self.deny.is_empty() {
            write!(f, "DENY={} hashes", self.deny.len())?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Callers {
    All,
    Title,
    Ffx,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum CallerKind {
    /// The title's executable (an image without the DLL flag).
    Title,
    /// An AMD FidelityFX image (its export name says `fidelityfx`).
    Ffx,
    Other,
    /// No image found around the address.
    Unknown,
}

/// Where a call came from: the image (by its export name, or "exe"/"dll"),
/// the offset in it, and what kind of caller that is.
struct CallerPlace {
    address: usize,
    image: Option<(String, usize)>,
    kind: CallerKind,
}

impl std::fmt::Display for CallerPlace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.image {
            Some((name, base)) => write!(f, "{name}+{:#x} ({:?})", self.address - base, self.kind),
            None => write!(f, "{:#x} ({:?})", self.address, self.kind),
        }
    }
}

/// The return address of whoever called our caller (the title's call into
/// the device table, for a device method that calls this first).
#[inline(never)]
fn return_address() -> usize {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
        let mut frame = std::ptr::null_mut();
        // SAFETY: room for one frame; skips this function and its caller.
        if unsafe { RtlCaptureStackBackTrace(2, 1, &mut frame, std::ptr::null_mut()) } == 1 {
            return frame as usize;
        }
    }
    0
}

/// Where `address` is. Title images are mapped by our loader, not the
/// system's, so the system's module list does not know them: the image is
/// found by its headers ([`find_image`]). Images found are kept.
fn caller_place(address: usize) -> CallerPlace {
    use std::sync::Mutex;
    /// (base, size, name, kind)
    type Image = (usize, usize, String, CallerKind);
    static IMAGES: Mutex<Vec<Image>> = Mutex::new(Vec::new());
    let unknown = CallerPlace {
        address,
        image: None,
        kind: CallerKind::Unknown,
    };
    if address == 0 {
        return unknown;
    }
    {
        let images = IMAGES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((base, _, name, kind)) = images.iter().find(|(b, n, ..)| (*b..b + n).contains(&address)) {
            return CallerPlace {
                address,
                image: Some((name.clone(), *base)),
                kind: *kind,
            };
        }
    }
    let Some((base, size, name, kind)) = find_image(address) else {
        return unknown;
    };
    IMAGES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((base, size, name.clone(), kind));
    CallerPlace {
        address,
        image: Some((name, base)),
        kind,
    }
}

/// What kind of caller an image is, by its DLL flag and export name. The
/// title's executable has an export directory naming it
/// (`game_scarlett_master.exe`) and was taken for "Other" by the DLL flag
/// alone (2026-11-26 log: `game_scarlett_master.exe+0x24800db (Other)`):
/// an export name ending in `.exe` is the title whatever the flag says.
fn image_kind(dll: bool, name: &str) -> CallerKind {
    let name = name.to_ascii_lowercase();
    if name.contains("fidelityfx") {
        CallerKind::Ffx
    } else if !dll || name.ends_with(".exe") {
        CallerKind::Title
    } else {
        CallerKind::Other
    }
}

#[cfg(not(windows))]
fn find_image(_: usize) -> Option<(usize, usize, String, CallerKind)> {
    None
}

/// The image holding `address`, by its headers, looked for at each 64 KiB
/// boundary below the address (within 512 MiB) and read through the kernel:
/// its base, size, export name ("exe" or "dll" without one) and kind.
#[cfg(windows)]
fn find_image(address: usize) -> Option<(usize, usize, String, CallerKind)> {
    const STEP: usize = 0x1_0000;
    const FARTHEST: usize = 512 << 20;
    let read = |at: usize, dst: &mut [u8]| at != 0 && crate::host::read_into(at as *const u8, dst);
    let u16_at = |b: &[u8], at: usize| u16::from_le_bytes([b[at], b[at + 1]]);
    let u32_at = |b: &[u8], at: usize| u32::from_le_bytes(b[at..at + 4].try_into().expect("4 bytes"));
    let lowest = address.saturating_sub(FARTHEST);
    let mut base = address & !(STEP - 1);
    while base >= lowest && base != 0 {
        let mut head = [0u8; 0x400];
        if read(base, &mut head) && &head[..2] == b"MZ" {
            let pe = u32_at(&head, 0x3c) as usize;
            if pe + 0x18 + 0x78 <= head.len() && &head[pe..pe + 4] == b"PE\0\0" {
                let characteristics = u16_at(&head, pe + 0x16);
                let opt = pe + 0x18;
                let size = u32_at(&head, opt + 56) as usize;
                if !(base..base + size).contains(&address) {
                    // Another image below ours: ours has no headers we can see.
                    return None;
                }
                // The export directory's name, if it has one.
                let exports = u32_at(&head, opt + 112) as usize;
                let mut name = String::new();
                let mut dir = [0u8; 0x28];
                if exports != 0 && exports < size && read(base + exports, &mut dir) {
                    let at = u32_at(&dir, 12) as usize;
                    let mut text = [0u8; 96];
                    if at != 0 && at < size && read(base + at, &mut text) {
                        let end = text.iter().position(|&c| c == 0).unwrap_or(text.len());
                        name = String::from_utf8_lossy(&text[..end]).into_owned();
                    }
                }
                let dll = characteristics & 0x2000 != 0;
                let kind = image_kind(dll, &name);
                if name.is_empty() {
                    name = if dll { "dll" } else { "exe" }.into();
                }
                return Some((base, size, name, kind));
            }
        }
        base -= STEP;
    }
    None
}

/// The host device's state: the console's device is removed when the host's is
/// (VIctory 13185f5: the default answer, E_NOTIMPL, reads as a lost device).
extern "system" fn removed_reason(_: This) -> HRESULT {
    #[cfg(windows)]
    if let Some(host) = crate::host::host() {
        // SAFETY: a plain query.
        if let Err(e) = unsafe { host.device.GetDeviceRemovedReason() } {
            return e.code().0;
        }
    }
    S_OK
}

/// IUnknown 3, object methods 4, device methods 76 (0x18-0x290), then the
/// methods `ID3D12Device1` to `ID3D12Device8` add, in order: 3, 1, 3, 6, 9,
/// 1, 2, 9 (0x298-0x3a0, the console's own among them), then those of
/// `ID3D12Device9` to `ID3D12Device11`, whose console layout is unknown.
/// Every slot exists so that a call to one we have not written logs it.
static FUNCTIONS: Table<160> = {
    let mut f = object::d3d12_object(object::missing_table::<{ object::DEVICE }, 160>());
    f[0] = query_interface as *const (); // 0x00
    f[7] = node_count as *const (); // 0x38
    f[8] = queue::create as *const (); // 0x40
    f[9] = list::create_allocator as *const (); // 0x48
    f[12] = list::create_list as *const (); // 0x60
    f[10] = pipeline::create_graphics as *const (); // 0x50
    f[11] = pipeline::create_compute as *const (); // 0x58
    f[13] = check_feature_support as *const (); // 0x68
    f[14] = descriptor::create_heap as *const (); // 0x70
    f[15] = descriptor::increment_size as *const (); // 0x78
    f[16] = root::create as *const (); // 0x80
    f[17] = descriptor::create_cbv as *const (); // 0x88
    f[18] = descriptor::create_srv as *const (); // 0x90
    f[19] = descriptor::create_uav as *const (); // 0x98
    f[20] = descriptor::create_rtv as *const (); // 0xa0
    f[21] = descriptor::create_dsv as *const (); // 0xa8
    f[22] = descriptor::create_sampler as *const (); // 0xb0
    f[23] = descriptor::copy as *const (); // 0xb8
    f[24] = descriptor::copy_simple as *const (); // 0xc0
    f[25] = resource::allocation_info as *const (); // 0xc8
    f[26] = resource::custom_heap_properties as *const (); // 0xd0
    f[27] = resource::create_committed as *const (); // 0xd8
    f[28] = resource::create_heap as *const (); // 0xe0
    f[29] = resource::create_placed as *const (); // 0xe8
    f[36] = fence::create as *const (); // 0x120
    f[37] = removed_reason as *const (); // 0x128
    f[38] = resource::copyable_footprints as *const (); // 0x130
    f[39] = query::create as *const (); // 0x138
    f[41] = signature::create as *const (); // 0x148
    f[48] = queue::create_x as *const (); // 0x180
    #[cfg(windows)]
    {
        f[57] = deserialize_graphics as *const (); // 0x1c8, graphics DeserializePipelineStateX
    }
    #[cfg(not(windows))]
    {
        f[57] = unknown_pipeline::<0x1c8> as *const (); // 0x1c8
    }
    f[61] = descriptor::create_sampler_x as *const (); // 0x1e8
    f[62] = pipeline::create_compute_x as *const (); // 0x1f0
    f[67] = deserialize_compute as *const (); // 0x218 DeserializeComputePipelineStateX
    f[69] = object::ignore as *const (); // 0x228 debug error filter
    f[70] = descriptor::create_placed_srv as *const (); // 0x230
    f[71] = descriptor::create_placed_uav as *const (); // 0x238
    f[73] = list::create_list_x as *const (); // 0x248
    f[74] = resource::register_page_pool as *const (); // 0x250
    f[75] = resource::unregister_page_pool as *const (); // 0x258
    // CreateCommittedResourceX: its description is PC's plus DCC options,
    // which we have no use for (the AMD upscaler's, on Series S).
    f[76] = resource::create_committed as *const (); // 0x260
    f[78] = frame::set_interval as *const (); // 0x270
    f[79] = frame::schedule as *const (); // 0x278
    f[80] = frame::wait as *const (); // 0x280
    f[81] = frame::statistics as *const (); // 0x288
    f[86] = pipeline::create_stream as *const (); // 0x2b0
    f[108] = resource::allocation_info2 as *const (); // 0x360
    f[127] = resource::create_committed3 as *const (); // 0x3f8
    f[133] = resource::create_at_address as *const (); // 0x428
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    fn create_as(iid: &Iid) -> (HRESULT, This) {
        let version = CHECKED_VERSION;
        let mut device = std::ptr::null();
        let hr = create(std::ptr::null(), &version, iid, &mut device);
        (hr, device)
    }

    #[test]
    fn creation_hands_out_the_device() {
        let (hr, device) = create_as(&IID);
        assert_eq!(hr, S_OK);
        assert_eq!(device, super::device());
        // The title tests byte 0x18 before inlining a device call.
        // SAFETY: the device is 0x58 bytes.
        assert_ne!(unsafe { device.cast::<u8>().add(0x18).read() }, 0);
        assert_eq!(create_as(&[0; 16]).0, E_NOINTERFACE);
        assert_eq!(
            slot::<extern "system" fn(This) -> u32>(device, 0x38)(device),
            1
        );
        let missing = slot::<extern "system" fn() -> HRESULT>(device, 0xf0);
        assert_eq!(missing(), E_NOTIMPL);
    }

    /// A caller's image is found by its headers: this test program's own
    /// code is in an executable, and the second call is answered from the
    /// images kept.
    #[cfg(windows)]
    #[test]
    fn callers_are_placed_by_their_image() {
        let here = callers_are_placed_by_their_image as fn() as usize;
        for _ in 0..2 {
            let place = caller_place(here);
            assert_eq!(place.kind, CallerKind::Title);
            let (_, base) = place.image.clone().unwrap();
            assert!(base <= here && base % 0x1_0000 == 0);
            assert!(place.to_string().contains("+0x"), "{place}");
        }
        assert_eq!(caller_place(0).kind, CallerKind::Unknown);
    }

    /// The title's executable is the title even with the DLL flag set, by
    /// its export name; the AMD upscaler is FFX whatever its flag.
    #[test]
    fn caller_kinds_by_flag_and_export_name() {
        assert_eq!(image_kind(true, "game_scarlett_master.exe"), CallerKind::Title);
        assert_eq!(image_kind(false, "game_scarlett_master.exe"), CallerKind::Title);
        assert_eq!(image_kind(false, ""), CallerKind::Title);
        assert_eq!(image_kind(true, "amd_fidelityfx_upscaler_xbox.dll"), CallerKind::Ffx);
        assert_eq!(image_kind(true, "XboxBvhBuilder.dll"), CallerKind::Other);
        assert_eq!(image_kind(true, ""), CallerKind::Other);
    }

    /// The bisection, only and deny filters on shader hashes.
    #[test]
    fn hash_filters() {
        let env = |pairs: &'static [(&'static str, &'static str)]| {
            HashFilter::from_env(move |k| {
                pairs.iter().find(|p| p.0 == k).map(|p| p.1.to_owned()).or_else(|| {
                    // The built-in list is checked on its own below.
                    (k == "VICTORY_DESERIALIZE_X_KNOWN_BAD").then(|| "0".to_owned())
                })
            })
        };
        let known = HashFilter::from_env(|_| None);
        assert!(!known.accepts("9fee3732b3d43198") && known.accepts("baf3dc70d241570b"));
        let none = env(&[]);
        assert!(none.accepts("baf3dc70d241570b"));
        assert_eq!(none.to_string(), "none (all title programs)");
        // 0x...0b is odd, 0x...0a even.
        let odd = env(&[("VICTORY_DESERIALIZE_X_BISECT", "1/2")]);
        assert!(odd.accepts("baf3dc70d241570b") && !odd.accepts("baf3dc70d241570a"));
        assert!(env(&[("VICTORY_DESERIALIZE_X_BISECT", "0/2")]).accepts("000000000000000a"));
        assert!(env(&[("VICTORY_DESERIALIZE_X_BISECT", "3/4")]).accepts("0000000000000007"));
        // A malformed bisection is no bisection.
        assert_eq!(env(&[("VICTORY_DESERIALIZE_X_BISECT", "2/2")]), none);
        let only = env(&[("VICTORY_DESERIALIZE_X_ONLY", "baf3dc70d241570b, 0000000000000001")]);
        assert!(only.accepts("baf3dc70d241570b") && only.accepts("0000000000000001") && !only.accepts("0000000000000002"));
        let deny = env(&[("VICTORY_DESERIALIZE_X_DENY", "baf3dc70d241570b"), ("VICTORY_DESERIALIZE_X_BISECT", "1/2")]);
        assert!(!deny.accepts("baf3dc70d241570b") && deny.accepts("0000000000000001") && !deny.accepts("0000000000000002"));
        assert!(deny.to_string().contains("BISECT=1/2") && deny.to_string().contains("DENY=1"));
    }

    #[test]
    fn newer_device_levels_are_the_same_device() {
        // ID3D12Device11, as the title asks for it.
        let (hr, device) = create_as(&LEVEL_IIDS[8]);
        assert_eq!((hr, device), (S_OK, super::device()));
        let mut same = std::ptr::null();
        assert_eq!(query_interface(device, &LEVEL_IIDS[4], &mut same), S_OK);
        assert_eq!(same, device);
        // A Device8 method we have not written fails without crashing.
        let missing = slot::<extern "system" fn() -> HRESULT>(device, 0x3a0);
        assert_eq!(missing(), E_NOTIMPL);
    }

    /// A device child, and the DXGI device, hand out the device as any
    /// interface the device itself answers to.
    #[test]
    fn the_device_is_found_at_every_level_through_others() {
        type Get = extern "system" fn(This, *const Iid, *mut This) -> HRESULT;
        let fence_iid = &crate::fence::FENCE_IIDS[0];
        let mut fence = std::ptr::null();
        assert_eq!(
            crate::fence::create(std::ptr::null(), 0, 0, fence_iid, &mut fence),
            S_OK
        );
        let get_device = slot::<Get>(fence, 0x38);
        let dxgi = dxgi::device();
        let query = slot::<Get>(dxgi, 0);
        for iid in std::iter::once(&IID).chain(&LEVEL_IIDS) {
            let mut found = std::ptr::null();
            assert_eq!(get_device(fence, iid, &mut found), S_OK, "{iid:02x?}");
            assert_eq!(found, device());
            let mut found = std::ptr::null();
            assert_eq!(query(dxgi, iid, &mut found), S_OK, "{iid:02x?}");
            assert_eq!(found, device());
        }
        // What the device is not, it is not through them either.
        let mut found = device();
        assert_eq!(get_device(fence, fence_iid, &mut found), E_NOINTERFACE);
        assert!(found.is_null());
        slot::<extern "system" fn(This) -> u32>(fence, 0x10)(fence);
    }

    /// The host's: a fence's `GetDevice` for `ID3D12Device5`.
    #[cfg(windows)]
    #[test]
    fn the_hosts_children_hand_out_newer_device_levels() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_FENCE_FLAG_NONE, ID3D12Device5, ID3D12Fence,
        };
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        // SAFETY: plain calls on the host device and its fence.
        unsafe {
            let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let mut device: Option<ID3D12Device5> = None;
            assert!(fence.GetDevice(&mut device).is_ok());
            assert!(device.is_some());
        }
    }

    #[test]
    fn virtual_memory_configuration_reports_user_space() {
        let mut config = VirtualMemory {
            flags: 0,
            page_table_pages: 7,
            preserved_bytes: 0,
            lowest: 0,
            highest: 0,
        };
        assert_eq!(configure_virtual_memory(&mut config), S_OK);
        assert!(0 < config.lowest && config.lowest < config.highest);
        let heap = Box::new(0u8);
        assert!((config.lowest..=config.highest).contains(&(&raw const *heap as u64)));
        assert_eq!(configure_virtual_memory(std::ptr::null_mut()), E_INVALIDARG);
    }

    #[test]
    fn feature_levels_pick_the_highest_supported() {
        type Check = extern "system" fn(This, u32, *mut c_void, u32) -> HRESULT;
        let device = device();
        let check = slot::<Check>(device, 0x68);
        let query = |levels: &[u32], size| {
            let mut query = FeatureLevels {
                count: levels.len() as u32,
                requested: levels.as_ptr(),
                highest: 0,
            };
            let hr = check(device, 2, (&raw mut query).cast(), size);
            (hr, query.highest)
        };
        let levels = [0xb000, 0xb100, 0xc000, 0xc100, 0xd000];
        assert_eq!(query(&levels, 0x18), (S_OK, 0xc100));
        assert_eq!(query(&levels, 0x10).0, E_INVALIDARG);
        assert_eq!(query(&levels[4..], 0x18).0, UNSUPPORTED);
    }
}
