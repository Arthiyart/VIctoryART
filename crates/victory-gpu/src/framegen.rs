//! AMD FSR 3 frame generation: the FidelityFX API's frame generation and its
//! frame interpolation swap chain, one frame generated between each two the
//! title presents. Off by default; AMD's DLLs are loaded at run time from the
//! folder the user names and are never part of this repository.
//!
//! From readmet3xt-lab/foxhound 7e587454e (a port of trustno1-coder/VIctory-NVIDIA
//! 29d8dbf7, GPL-3.0); without its Streamline (DLSS) side, which this tree
//! does not have. AMD's FidelityFX SDK is MIT-licensed.
//!
//! - `VICTORY_FSR_FRAMEGEN=1`: our swap chain is FidelityFX's frame
//!   interpolation swap chain. Each present is prepared from the depth and
//!   motion vectors of the last upscaling the host's FidelityFX ran
//!   (`VICTORY_FSR_4K`, Series X) when there is one; otherwise (the title's
//!   own upscaler, `VICTORY_UPSCALER=6`, Series S) from inputs of ours that
//!   say "nothing moves, everything is far": the generated frame then comes
//!   from FidelityFX's optical flow of the pictures alone.
//! - `VICTORY_FSR_FRAMEGEN=flow`: always those inputs of ours.
//! - `VICTORY_FIDELITYFX_DIR` (or `[paths].fidelityfx_dir`): the folder of
//!   `amd_fidelityfx_framegeneration_dx12.dll` (and, if used,
//!   `amd_fidelityfx_loader_dx12.dll`), from the FidelityFX SDK's
//!   `Kits/FidelityFX/signedbin`. Never a default folder. Each DLL is
//!   loaded only if its Authenticode signature is valid and its signer is
//!   Advanced Micro Devices, by its full path, its dependencies from its
//!   own folder and System32 only.
//! - `VICTORY_FSR_FRAMEGEN_LOADER=1`: through AMD's loader DLL even when the
//!   frame generation DLL has the API itself (by default the loader is used
//!   only when it does not).
//! - `VICTORY_FSR_FRAMEGEN_DEBUG=1`: FidelityFX draws its tear and pacing
//!   lines.
//!
//! Anything missing (the folder, a signature, the swap chain, the context)
//! leaves our plain present as it was, with a warning in the log. Unset, no
//! code here runs past its first check: the swap chain, the present list and
//! the frame pacing (`VICTORY_LATE_WAIT`, `VICTORY_FRAMES_IN_FLIGHT`) are as
//! before. Set, the pacing switches are not touched either: the generated
//! frames are FidelityFX's own presents, from its own swap chain's queue.

#![cfg(windows)]

use std::ffi::{CStr, c_void};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use windows::Win32::Foundation::HWND;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::core::Interface;

macro_rules! once {
    ($level:ident, $($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::$level!($($arg)*));
    }};
}

mod fg_rect;

const LOADER: &str = "amd_fidelityfx_loader_dx12.dll";
const FRAMEGEN: &str = "amd_fidelityfx_framegeneration_dx12.dll";
/// What the signer's name must contain (case aside).
const SIGNER: &str = "advanced micro devices";

// Structure types (ffx_api.h, ffx_framegeneration.h, ffx_api_dx12.h,
// ffx_api_framegeneration_dx12.h of FidelityFX SDK 2.x).
const CREATE_BACKEND_DX12: u64 = 0x0000_0002;
const CREATE_FRAMEGENERATION: u64 = 0x0002_0001;
const CONFIGURE_FRAMEGENERATION: u64 = 0x0002_0002;
const DISPATCH_PREPARE_V2: u64 = 0x0002_000c;
const CREATE_FRAMEGENERATION_VERSION: u64 = 0x0002_000e;
/// `ffxCreateContextDescFrameGenerationHudless` (a header and one format,
/// laid out as [`Version`]).
const CREATE_FRAMEGENERATION_HUDLESS: u64 = 0x0002_0009;
const CREATE_SWAPCHAIN_FOR_HWND_DX12: u64 = 0x0003_0006;
const CREATE_SWAPCHAIN_VERSION_DX12: u64 = 0x0003_000b;
const DISPATCH_WAIT_FOR_PRESENTS_DX12: u64 = 0x0003_0007;
/// The versions our structures are those of.
const FRAMEGENERATION_VERSION: u32 = (4 << 22) | 2;
const SWAPCHAIN_VERSION: u32 = 4 << 22;

// Frame generation context creation flags (and the upscaler's, whose bits
// 1 to 4 mean the same).
const FG_DISPLAY_RESOLUTION_MV: u32 = 1 << 1;
const FG_MV_JITTER_CANCELLATION: u32 = 1 << 2;
const FG_DEPTH_INVERTED: u32 = 1 << 3;
const FG_DEPTH_INFINITE: u32 = 1 << 4;
const FG_HIGH_DYNAMIC_RANGE: u32 = 1 << 5;
/// Dispatch flags: the tear and pacing lines (`VICTORY_FSR_FRAMEGEN_DEBUG=1`).
const FG_DRAW_DEBUG_TEAR_LINES: u32 = 1 << 0;
const FG_DRAW_DEBUG_PACING_LINES: u32 = 1 << 4;

// Resource states and types.
const STATE_COMMON: u32 = 1 << 0;
const STATE_UNORDERED_ACCESS: u32 = 1 << 1;
const STATE_COMPUTE_READ: u32 = 1 << 2;
const STATE_PIXEL_READ: u32 = 1 << 3;
const STATE_COPY_SRC: u32 = 1 << 4;
const STATE_COPY_DEST: u32 = 1 << 5;
const STATE_RENDER_TARGET: u32 = 1 << 8;
const STATE_DEPTH_ATTACHMENT: u32 = 1 << 9;
const TYPE_TEXTURE2D: u32 = 2;
const USAGE_UAV: u32 = 1 << 1;
const USAGE_DEPTHTARGET: u32 = 1 << 2;
const USAGE_STENCILTARGET: u32 = 1 << 5;

const OK: u32 = 0;

/// The D3D12 state the inputs of ours rest in between presents.
const REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
/// Presents without a fresh upscaling after which the inputs of ours are used.
const UPSCALE_GONE: u64 = 8;

#[repr(C)]
struct Header {
    kind: u64,
    next: *mut Header,
}

impl Header {
    fn new(kind: u64) -> Self {
        Header { kind, next: std::ptr::null_mut() }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Dims {
    width: u32,
    height: u32,
}

impl From<[u32; 2]> for Dims {
    fn from([width, height]: [u32; 2]) -> Self {
        Dims { width, height }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Floats {
    x: f32,
    y: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Rect {
    left: i32,
    top: i32,
    width: i32,
    height: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ResourceDescription {
    kind: u32,
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    mip_count: u32,
    flags: u32,
    usage: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Resource {
    resource: *mut c_void,
    description: ResourceDescription,
    state: u32,
}

impl Resource {
    const NONE: Resource = Resource {
        resource: std::ptr::null_mut(),
        description: ResourceDescription { kind: 0, format: 0, width: 0, height: 0, depth: 0, mip_count: 0, flags: 0, usage: 0 },
        state: STATE_COMMON,
    };

    /// `ffxApiGetResourceDX12` of a 2D texture in D3D12 state `state`.
    fn texture(texture: &ID3D12Resource, state: u32) -> Resource {
        // SAFETY: a live resource.
        let desc = unsafe { texture.GetDesc() };
        let usage = match desc.Format {
            DXGI_FORMAT_D16_UNORM | DXGI_FORMAT_D32_FLOAT => USAGE_DEPTHTARGET,
            DXGI_FORMAT_D24_UNORM_S8_UINT | DXGI_FORMAT_D32_FLOAT_S8X24_UINT => USAGE_DEPTHTARGET | USAGE_STENCILTARGET,
            _ => 0,
        } | if desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) { USAGE_UAV } else { 0 };
        Resource {
            resource: texture.as_raw(),
            description: ResourceDescription {
                kind: TYPE_TEXTURE2D,
                format: surface_format(desc.Format),
                width: desc.Width as u32,
                height: desc.Height,
                depth: u32::from(desc.DepthOrArraySize),
                mip_count: u32::from(desc.MipLevels),
                flags: 0,
                usage,
            },
            state: ffx_state(state),
        }
    }
}

#[repr(C)]
struct CreateSwapChainForHwnd {
    header: Header,
    swap_chain: *mut *mut c_void,
    hwnd: HWND,
    desc: *const DXGI_SWAP_CHAIN_DESC1,
    fullscreen: *const c_void,
    factory: *mut c_void,
    queue: *mut c_void,
}

#[repr(C)]
struct Version {
    header: Header,
    version: u32,
}

#[repr(C)]
struct CreateFrameGeneration {
    header: Header,
    flags: u32,
    display_size: Dims,
    max_render_size: Dims,
    back_buffer_format: u32,
}

#[repr(C)]
struct CreateBackend {
    header: Header,
    device: *mut c_void,
}

type FrameGenerationCallback = unsafe extern "C" fn(params: *mut Header, user: *mut c_void) -> u32;

#[repr(C)]
struct ConfigureFrameGeneration {
    header: Header,
    swap_chain: *mut c_void,
    present_callback: *const c_void,
    present_callback_user: *mut c_void,
    frame_generation_callback: Option<FrameGenerationCallback>,
    frame_generation_callback_user: *mut c_void,
    frame_generation_enabled: bool,
    allow_async_workloads: bool,
    hudless_color: Resource,
    flags: u32,
    only_present_generated: bool,
    generation_rect: Rect,
    frame_id: u64,
}

#[repr(C)]
struct PrepareV2 {
    header: Header,
    frame_id: u64,
    flags: u32,
    command_list: *mut c_void,
    render_size: Dims,
    jitter_offset: Floats,
    motion_vector_scale: Floats,
    frame_time_delta: f32,
    reset: bool,
    camera_near: f32,
    camera_far: f32,
    camera_fov_angle_vertical: f32,
    view_space_to_meters_factor: f32,
    depth: Resource,
    motion_vectors: Resource,
    camera_position: [f32; 3],
    camera_up: [f32; 3],
    camera_right: [f32; 3],
    camera_forward: [f32; 3],
}

type Context = *mut c_void;
type Create = unsafe extern "C" fn(context: *mut Context, desc: *mut Header, memory: *const c_void) -> u32;
type Destroy = unsafe extern "C" fn(context: *mut Context, memory: *const c_void) -> u32;
type Configure = unsafe extern "C" fn(context: *mut Context, desc: *const Header) -> u32;
type Dispatch = unsafe extern "C" fn(context: *mut Context, desc: *const Header) -> u32;

struct Library(windows_sys::Win32::Foundation::HMODULE);

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: this owns the reference LoadLibraryExW gave.
        unsafe { windows_sys::Win32::Foundation::FreeLibrary(self.0) };
    }
}

/// The API's exports, from the frame generation DLL or AMD's loader.
struct Ffx {
    _libraries: Vec<Library>,
    create: Create,
    destroy: Destroy,
    configure: Configure,
    dispatch: Dispatch,
}

// SAFETY: module handles and code addresses.
unsafe impl Send for Ffx {}
// SAFETY: as above.
unsafe impl Sync for Ffx {}

static FFX: OnceLock<Ffx> = OnceLock::new();
/// Which inputs `VICTORY_FSR_FRAMEGEN` asked for, once the DLLs are in.
static MODE: OnceLock<Mode> = OnceLock::new();
/// Our swap chain is FidelityFX's frame interpolation swap chain.
static SWAP_CHAIN: AtomicBool = AtomicBool::new(false);
/// Frame generation ran on the last present.
static ON: AtomicBool = AtomicBool::new(false);
// Since the last line: presents with frame generation on (from the
// upscaler's inputs, from ours), off, and prepare dispatches that failed.
static PRESENTS_UPSCALED: AtomicU64 = AtomicU64::new(0);
static PRESENTS_FLOW: AtomicU64 = AtomicU64::new(0);
static PRESENTS_OFF: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);

/// The inputs `VICTORY_FSR_FRAMEGEN` asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// `1`: the host upscaler's when it runs, else ours.
    Auto,
    /// `flow`: ours (still motion, far depth) always.
    Flow,
}

/// `VICTORY_FSR_FRAMEGEN`: `None` unset, empty or `0` (off), or not
/// understood (said so).
pub fn asked() -> Option<Mode> {
    let text = std::env::var("VICTORY_FSR_FRAMEGEN").ok()?;
    let mode = parse(&text);
    if mode.is_err() {
        tracing::warn!(value = %text, "VICTORY_FSR_FRAMEGEN takes 1 or flow (0: off); frame generation stays off");
    }
    mode.ok().flatten()
}

fn parse(text: &str) -> Result<Option<Mode>, ()> {
    match text.trim().to_ascii_lowercase().as_str() {
        "" | "0" | "off" => Ok(None),
        "1" | "on" | "fsr" => Ok(Some(Mode::Auto)),
        "flow" => Ok(Some(Mode::Flow)),
        _ => Err(()),
    }
}

/// Loads AMD's DLLs from `dir` (each signature checked first) for `mode`;
/// before the swap chain is made. What was loaded, or why nothing was.
pub fn init(dir: &Path, mode: Mode) -> Result<String, String> {
    let (ffx, what) = load(dir)?;
    FFX.set(ffx).map_err(|_| String::from("already loaded"))?;
    let _ = MODE.set(mode);
    Ok(what)
}

/// Whether the DLLs are in (the host upscaler's inputs are then noted).
pub fn noting() -> bool {
    FFX.get().is_some() && MODE.get() == Some(&Mode::Auto)
}

/// Whether frame generation was asked for and its DLLs are in (the swap
/// chain is then made by FidelityFX).
pub(crate) fn wanted() -> bool {
    FFX.get().is_some()
}

/// Whether our swap chain is FidelityFX's.
pub(crate) fn active() -> bool {
    SWAP_CHAIN.load(Acquire)
}

fn wide(path: &Path) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    path.as_os_str().encode_wide().chain([0]).collect()
}

/// The file's Authenticode signature is valid (by the system's policy, no
/// revocation fetched) and its signer's name is AMD's.
fn verify_signature(path: &Path) -> Result<(), String> {
    use windows_sys::Win32::Security::Cryptography::{CERT_NAME_SIMPLE_DISPLAY_TYPE, CertGetNameStringW};
    use windows_sys::Win32::Security::WinTrust::*;
    let file = wide(path);
    let mut info = WINTRUST_FILE_INFO {
        cbStruct: size_of::<WINTRUST_FILE_INFO>() as u32,
        pcwszFilePath: file.as_ptr(),
        hFile: std::ptr::null_mut(),
        pgKnownSubject: std::ptr::null_mut(),
    };
    let mut data = WINTRUST_DATA {
        cbStruct: size_of::<WINTRUST_DATA>() as u32,
        dwUIChoice: WTD_UI_NONE,
        fdwRevocationChecks: WTD_REVOKE_NONE,
        dwUnionChoice: WTD_CHOICE_FILE,
        Anonymous: WINTRUST_DATA_0 { pFile: &mut info },
        dwStateAction: WTD_STATEACTION_VERIFY,
        dwProvFlags: WTD_CACHE_ONLY_URL_RETRIEVAL | WTD_REVOCATION_CHECK_NONE,
        ..Default::default()
    };
    let mut action = WINTRUST_ACTION_GENERIC_VERIFY_V2;
    // SAFETY: filled structures that live through the calls.
    let code = unsafe { WinVerifyTrust(std::ptr::null_mut(), &mut action, (&raw mut data).cast()) };
    let signer = (code == 0).then(|| {
        // SAFETY: the state the verification above opened, closed below; the
        // chain's first certificate is the signer's.
        unsafe {
            let provider = WTHelperProvDataFromStateData(data.hWVTStateData);
            if provider.is_null() {
                return String::new();
            }
            let signer = WTHelperGetProvSignerFromChain(provider, 0, 0, 0);
            if signer.is_null() || (*signer).csCertChain == 0 || (*signer).pasCertChain.is_null() {
                return String::new();
            }
            let cert = (*(*signer).pasCertChain).pCert;
            if cert.is_null() {
                return String::new();
            }
            let mut name = [0u16; 256];
            let n = CertGetNameStringW(cert, CERT_NAME_SIMPLE_DISPLAY_TYPE, 0, std::ptr::null(), name.as_mut_ptr(), name.len() as u32);
            String::from_utf16_lossy(&name[..(n as usize).saturating_sub(1).min(name.len())])
        }
    });
    data.dwStateAction = WTD_STATEACTION_CLOSE;
    // SAFETY: as above; closes the state the first call opened.
    unsafe { WinVerifyTrust(std::ptr::null_mut(), &mut action, (&raw mut data).cast()) };
    match signer {
        None => Err(format!("{} is not validly signed ({:#x})", path.display(), code as u32)),
        Some(name) if signed_by_amd(&name) => Ok(()),
        Some(name) => Err(format!("{} is signed by \"{name}\", not by Advanced Micro Devices", path.display())),
    }
}

fn signed_by_amd(name: &str) -> bool {
    name.to_ascii_lowercase().contains(SIGNER)
}

fn load(dir: &Path) -> Result<(Ffx, String), String> {
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
    };
    // The search flags below want a full path.
    let dir = std::path::absolute(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let open = |name: &str| -> Result<Library, String> {
        let path = dir.join(name);
        if !path.is_file() {
            return Err(format!("{} is missing", path.display()));
        }
        verify_signature(&path)?;
        let file = wide(&path);
        // Its own folder and System32 only, never the current folder.
        // SAFETY: a NUL-terminated full path.
        let module = unsafe {
            LoadLibraryExW(file.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32)
        };
        if module.is_null() {
            return Err(format!("{name} did not load ({})", std::io::Error::last_os_error()));
        }
        Ok(Library(module))
    };
    let export = |library: &Library, name: &CStr| {
        // SAFETY: a loaded module and a NUL-terminated name.
        unsafe { GetProcAddress(library.0, name.as_ptr().cast()) }.map(|f| f as *const c_void)
    };
    // The effect first, by its full path (AMD's loader then finds it in).
    let framegen = open(FRAMEGEN)?;
    let through_loader = std::env::var("VICTORY_FSR_FRAMEGEN_LOADER").is_ok_and(|v| v.trim() == "1")
        || export(&framegen, c"ffxCreateContext").is_none();
    let (libraries, from) = if through_loader {
        let loader = open(LOADER)?;
        (vec![loader, framegen], LOADER)
    } else {
        (vec![framegen], FRAMEGEN)
    };
    let api = &libraries[0];
    macro_rules! get {
        ($name:literal, $t:ty) => {{
            let f = export(api, $name).ok_or_else(|| format!("{from} has no {}", $name.to_string_lossy()))?;
            // SAFETY: the export of that name has the header's signature.
            unsafe { std::mem::transmute::<*const c_void, $t>(f) }
        }};
    }
    let ffx = Ffx {
        create: get!(c"ffxCreateContext", Create),
        destroy: get!(c"ffxDestroyContext", Destroy),
        configure: get!(c"ffxConfigure", Configure),
        dispatch: get!(c"ffxDispatch", Dispatch),
        _libraries: libraries,
    };
    Ok((ffx, format!("{} (API from {from}, signed by AMD)", dir.display())))
}

/// What an upscaling says of the camera and of how to read its inputs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub jitter: [f32; 2],
    /// Multiplies the motion vectors into render pixels (FidelityFX's terms).
    pub motion_scale: [f32; 2],
    pub render: [u32; 2],
    pub output: [u32; 2],
    pub near: f32,
    pub far: f32,
    pub fov_y: f32,
    pub reset: bool,
    pub frame_ms: f32,
    /// The upscaler context's creation flags (bits 1 to 4 are the frame
    /// generation context's).
    pub flags: u32,
}

impl Camera {
    pub(crate) fn depth_inverted(&self) -> bool {
        self.flags & FG_DEPTH_INVERTED != 0
    }

    /// Ours, for inputs of ours of `size`: nothing moves, depth (zero,
    /// inverted) is at the far plane. The planes are the title's own (near
    /// 0.15, far 10000 in its first FidelityFX dispatch of 2026-11-26);
    /// with one depth everywhere they only scale it.
    fn still(size: [u32; 2], frame_ms: f32) -> Camera {
        Camera {
            jitter: [0.0; 2],
            motion_scale: [1.0; 2],
            render: size,
            output: size,
            near: 0.15,
            far: 10000.0,
            fov_y: 1.0,
            reset: false,
            frame_ms,
            flags: FG_DEPTH_INVERTED,
        }
    }
}

/// Copies of the depth and motion vectors of the last upscaling, ours
/// (resting in [`REST`]), and its camera; the number of the upscaling.
struct Noted {
    depth: ID3D12Resource,
    motion: ID3D12Resource,
    camera: Camera,
    id: u64,
}

// SAFETY: free-threaded D3D12 objects.
unsafe impl Send for Noted {}

static NOTED: Mutex<Option<Noted>> = Mutex::new(None);
static NOTE_ID: AtomicU64 = AtomicU64::new(0);
/// The upscaler's depth or motion vectors came in other textures (another
/// size or format: [`note`] made our copies again): the next prepare from
/// them is a reset ([`reset_stale`]). From ProjectLeonida/mandy daa3f47a9.
static NOTED_REPLACED: AtomicBool = AtomicBool::new(false);
/// Prepares told as resets because nothing joined them to the picture
/// before ([`reset_stale`]).
static STALE_RESETS: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_FG_RESET_STALE` (on unless `0`): a prepare whose depth and
/// motion vectors do not join its picture to the one before is told as a
/// reset, so that no frame is made between two pictures the vectors do not
/// join: the first after presents with frame generation off (no upscaling
/// since the last one: a menu, the map, a loading screen), the first from
/// inputs of the other kind (the upscaler's after ours, or ours after the
/// upscaler's), and the first after the upscaler's inputs came in other
/// textures. `0`: only the upscaler's own reset, as before. From
/// ProjectLeonida/mandy daa3f47a9 (its `LEONIDA_FG_RESET_STALE`, for DLSS-G:
/// generated frames across the pause menu were made along stale vectors,
/// 6 against 204 in the menu phases once told).
fn reset_stale() -> bool {
    crate::toggled!("VICTORY_FG_RESET_STALE")
}
/// Copies replaced while a list may still read them; let go at a resize
/// (everything sent has run then).
static KEPT: Mutex<Vec<ID3D12Resource>> = Mutex::new(Vec::new());

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// A texture of ours like `like` (no denied shader reads), resting in
/// [`REST`] once copied into; `None` if it could not be made.
fn texture_like(device: &ID3D12Device, like: &D3D12_RESOURCE_DESC, state: D3D12_RESOURCE_STATES) -> Option<ID3D12Resource> {
    let mut desc = *like;
    desc.Flags &= !D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE;
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation; committed resources start zeroed.
    let result = unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made) };
    match result {
        Ok(()) => made,
        Err(e) => {
            once!(warn, error = %e, format = desc.Format.0, "FSR 3 frame generation: a texture of its inputs was not made");
            None
        }
    }
}

/// After an upscaling the host's FidelityFX recorded into `list`: its depth
/// and motion vectors (host textures in the D3D12 states given, left in
/// them) are copied into textures of ours for the next present, with
/// `camera`.
pub(crate) fn note(host: &crate::host::HostList, depth: (&ID3D12Resource, u32), motion: (&ID3D12Resource, u32), camera: Camera) {
    if !noting() {
        return;
    }
    let Some(device) = crate::external::host_device() else { return };
    // SAFETY: live textures.
    let (dd, md) = unsafe { (depth.0.GetDesc(), motion.0.GetDesc()) };
    let mut noted = lock(&NOTED);
    let fits = |t: &ID3D12Resource, like: &D3D12_RESOURCE_DESC| {
        // SAFETY: a live texture.
        let d = unsafe { t.GetDesc() };
        (d.Width, d.Height, d.Format, d.MipLevels, d.DepthOrArraySize) == (like.Width, like.Height, like.Format, like.MipLevels, like.DepthOrArraySize)
    };
    let reuse = noted.as_ref().is_some_and(|n| fits(&n.depth, &dd) && fits(&n.motion, &md));
    if !reuse {
        let (Some(d), Some(m)) = (texture_like(&device, &dd, REST), texture_like(&device, &md, REST)) else { return };
        if let Some(old) = noted.take() {
            lock(&KEPT).extend([old.depth, old.motion]);
        }
        tracing::info!(
            depth = ?[dd.Width as u32, dd.Height],
            depth_format = dd.Format.0,
            motion = ?[md.Width as u32, md.Height],
            motion_format = md.Format.0,
            "FSR 3 frame generation: takes the host upscaler's depth and motion vectors"
        );
        *noted = Some(Noted { depth: d, motion: m, camera, id: 0 });
        // From ProjectLeonida/mandy daa3f47a9.
        NOTED_REPLACED.store(true, Relaxed);
    }
    let Some(n) = noted.as_mut() else { return };
    let state = |s: u32| D3D12_RESOURCE_STATES(s as i32);
    let mut pre = Vec::with_capacity(4);
    let mut post = Vec::with_capacity(4);
    for (source, s) in [depth, motion] {
        if state(s) != D3D12_RESOURCE_STATE_COPY_SOURCE {
            pre.push(crate::host::transition(source, state(s), D3D12_RESOURCE_STATE_COPY_SOURCE));
            post.push(crate::host::transition(source, D3D12_RESOURCE_STATE_COPY_SOURCE, state(s)));
        }
    }
    for ours in [&n.depth, &n.motion] {
        pre.push(crate::host::transition(ours, REST, D3D12_RESOURCE_STATE_COPY_DEST));
        post.push(crate::host::transition(ours, D3D12_RESOURCE_STATE_COPY_DEST, REST));
    }
    // SAFETY: the open list behind the title's; live textures, each in the
    // state its barrier names.
    unsafe {
        let list = &*host.list;
        list.ResourceBarrier(&pre);
        list.CopyResource(&n.depth, depth.0);
        list.CopyResource(&n.motion, motion.0);
        list.ResourceBarrier(&post);
    }
    host.keep(&n.depth);
    host.keep(&n.motion);
    n.camera = camera;
    n.id = NOTE_ID.fetch_add(1, Relaxed) + 1;
}

/// What is kept from present to present: the contexts (boxed: their
/// addresses are handed out, the frame generation one to the swap chain's
/// callback), what the frame generation context was made for, the frame
/// ids, and the inputs of ours.
struct Live {
    swap_chain_context: Box<Context>,
    /// The swap chain (not a reference of ours: the presenter holds it).
    swap_chain: *mut c_void,
    /// The context and what it was made for: display and largest render
    /// size, back buffer format, flags, and the format of the colour
    /// without the interface (unknown: none was known).
    framegen: Option<(Box<Context>, [u32; 2], [u32; 2], DXGI_FORMAT, u32, DXGI_FORMAT)>,
    frame_id: u64,
    /// The frame generation context could not be made for these sizes.
    refused: Option<([u32; 2], [u32; 2], u32)>,
    /// The number of the last upscaling taken, and the present it was taken at.
    taken: (u64, u64),
    presents: u64,
    /// Still motion vectors and far depth, of the back buffer's size.
    still: Option<(ID3D12Resource, ID3D12Resource, [u32; 2])>,
    last_present: Option<Instant>,
    /// The next prepare starts the generation's history again.
    reset: bool,
    /// The last present was prepared, and from the upscaler's inputs
    /// (`Some(true)`) or ours; `None`: frame generation was off for it
    /// ([`reset_stale`]). From ProjectLeonida/mandy daa3f47a9.
    last_prepared: Option<bool>,
    /// The generation rectangle (`VICTORY_FG_RECT`; the whole back buffer by
    /// default).
    bars: fg_rect::Bars,
}

// SAFETY: FidelityFX contexts, used under the lock by one thread at a time.
unsafe impl Send for Live {}

static LIVE: Mutex<Option<Live>> = Mutex::new(None);

/// Our swap chain, made by FidelityFX for `hwnd` on `queue` (the frame
/// interpolation swap chain); `None` to make it as before (not asked, not
/// loaded, or it failed: then logged).
pub(crate) fn swap_chain(
    factory: &IDXGIFactory2,
    queue: &ID3D12CommandQueue,
    hwnd: HWND,
    desc: &DXGI_SWAP_CHAIN_DESC1,
) -> Option<IDXGISwapChain3> {
    let ffx = FFX.get()?;
    let mut made: *mut c_void = std::ptr::null_mut();
    let mut version = Version { header: Header::new(CREATE_SWAPCHAIN_VERSION_DX12), version: SWAPCHAIN_VERSION };
    let mut create = CreateSwapChainForHwnd {
        header: Header::new(CREATE_SWAPCHAIN_FOR_HWND_DX12),
        swap_chain: &mut made,
        hwnd,
        desc,
        fullscreen: std::ptr::null(),
        factory: factory.as_raw(),
        queue: queue.as_raw(),
    };
    create.header.next = (&raw mut version).cast();
    let mut context: Box<Context> = Box::new(std::ptr::null_mut());
    // SAFETY: filled descriptions that live through the call.
    let code = unsafe { (ffx.create)(&mut *context, (&raw mut create).cast(), std::ptr::null()) };
    if code != OK || made.is_null() {
        tracing::warn!(code, "FSR 3 frame generation: FidelityFX did not make the swap chain; made as before, frame generation off");
        return None;
    }
    // SAFETY: the swap chain FidelityFX made, with the reference it gave us.
    let swap_chain = unsafe { IDXGISwapChain4::from_raw(made) };
    let swap_chain = match swap_chain.cast::<IDXGISwapChain3>() {
        Ok(s) => s,
        Err(e) => {
            tracing::warn!(error = %e, "FSR 3 frame generation: the swap chain has no IDXGISwapChain3; made as before");
            return None;
        }
    };
    *lock(&LIVE) = Some(Live {
        swap_chain_context: context,
        swap_chain: swap_chain.as_raw(),
        framegen: None,
        frame_id: 0,
        refused: None,
        taken: (0, 0),
        presents: 0,
        still: None,
        last_present: None,
        reset: true,
        last_prepared: None,
        bars: fg_rect::Bars::new(),
    });
    SWAP_CHAIN.store(true, Release);
    tracing::info!(
        width = desc.Width,
        height = desc.Height,
        format = desc.Format.0,
        mode = ?MODE.get(),
        "FSR 3 frame generation: our swap chain is FidelityFX's frame interpolation swap chain"
    );
    Some(swap_chain)
}

/// The swap chain's buffers are about to be made again (everything sent has
/// run): the frame generation context goes, made again at the next present.
pub(crate) fn resizing() {
    let Some(ffx) = FFX.get() else { return };
    let mut live = lock(&LIVE);
    if let Some(live) = live.as_mut() {
        if retire(ffx, live) {
            tracing::info!("FSR 3 frame generation: its context goes with the swap chain's buffers");
        }
        live.still = None;
    }
    lock(&KEPT).clear();
}

/// The frame generation context goes: the swap chain is told to stop calling
/// it and its presents in flight are waited for first. Whether there was one.
fn retire(ffx: &Ffx, live: &mut Live) -> bool {
    let Some((mut context, ..)) = live.framegen.take() else { return false };
    live.frame_id += 1;
    let mut off = ConfigureFrameGeneration {
        header: Header::new(CONFIGURE_FRAMEGENERATION),
        swap_chain: live.swap_chain,
        present_callback: std::ptr::null(),
        present_callback_user: std::ptr::null_mut(),
        frame_generation_callback: None,
        frame_generation_callback_user: std::ptr::null_mut(),
        frame_generation_enabled: false,
        allow_async_workloads: false,
        hudless_color: Resource::NONE,
        flags: 0,
        only_present_generated: false,
        generation_rect: Rect::default(),
        frame_id: live.frame_id,
    };
    let mut wait = Header::new(DISPATCH_WAIT_FOR_PRESENTS_DX12);
    // SAFETY: our contexts and filled descriptions; nothing of ours uses the
    // frame generation context after this.
    unsafe {
        (ffx.configure)(&mut *context, (&raw mut off).cast());
        (ffx.dispatch)(&mut *live.swap_chain_context, &raw mut wait);
        (ffx.destroy)(&mut *context, std::ptr::null());
    }
    live.refused = None;
    live.reset = true;
    ON.store(false, Relaxed);
    true
}

unsafe extern "C" fn generate(params: *mut Header, user: *mut c_void) -> u32 {
    let Some(ffx) = FFX.get() else { return 1 };
    // SAFETY: `user` is the boxed frame generation context the configuration
    // named; `params` the swap chain's dispatch description.
    unsafe { (ffx.dispatch)(user.cast(), params) }
}

/// Inputs for one prepare: depth, motion vectors (with their D3D12 states)
/// and camera; whether they are the upscaler's.
struct Inputs {
    depth: (ID3D12Resource, u32),
    motion: (ID3D12Resource, u32),
    camera: Camera,
    upscaled: bool,
}

/// This present's inputs: a fresh upscaling's, or, when there has been none
/// for a while (or `flow` was asked), ours; `None`: frame generation is off
/// for this present (an upscaling may come back).
fn inputs(device: &ID3D12Device, live: &mut Live, size: [u32; 2], frame_ms: f32) -> Option<Inputs> {
    if MODE.get() == Some(&Mode::Auto) {
        let noted = lock(&NOTED);
        if let Some(n) = noted.as_ref() {
            if n.id > live.taken.0 {
                live.taken = (n.id, live.presents);
                let mut camera = n.camera;
                camera.frame_ms = if camera.frame_ms > 0.0 { camera.frame_ms } else { frame_ms };
                return Some(Inputs { depth: (n.depth.clone(), REST.0 as u32), motion: (n.motion.clone(), REST.0 as u32), camera, upscaled: true });
            }
            if live.presents.saturating_sub(live.taken.1) < UPSCALE_GONE {
                return None;
            }
        }
    }
    if live.still.as_ref().is_none_or(|(.., s)| *s != size) {
        let desc = |format| D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size[0]),
            Height: size[1],
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_NONE,
            Alignment: 0,
        };
        // Zeroed at creation and never written: zero motion; depth zero is
        // the far plane with inverted depth.
        let depth = texture_like(device, &desc(DXGI_FORMAT_R32_FLOAT), REST)?;
        let motion = texture_like(device, &desc(DXGI_FORMAT_R16G16_FLOAT), REST)?;
        if let Some((d, m, _)) = live.still.take() {
            lock(&KEPT).extend([d, m]);
        }
        live.still = Some((depth, motion, size));
    }
    let (depth, motion, _) = live.still.as_ref()?;
    Some(Inputs {
        depth: (depth.clone(), REST.0 as u32),
        motion: (motion.clone(), REST.0 as u32),
        camera: Camera::still(size, frame_ms),
        upscaled: false,
    })
}

/// Into `list` (the last list before our Present, on the swap chain's
/// queue): the frame's prepare dispatch and configuration (frame generation
/// on or off), for the back buffer of `size` and `format`.
///
/// `base` is the texture presented and its D3D12 state; `two_planes`: the
/// interface is a plane of its own composed over it (Series S), so `base` is
/// the colour without the interface, which FidelityFX compares with the
/// back buffer to keep the interface (and our panel) from moving with the
/// scene. Without it the interface is interpolated with the scene.
pub(crate) fn before_present(
    device: &ID3D12Device,
    swap_chain: &IDXGISwapChain3,
    list: &ID3D12GraphicsCommandList,
    size: [u32; 2],
    format: DXGI_FORMAT,
    base: (&ID3D12Resource, u32),
    two_planes: bool,
) {
    if !SWAP_CHAIN.load(Acquire) {
        return;
    }
    let Some(ffx) = FFX.get() else { return };
    let hudless = two_planes.then(|| (base.0.clone(), base.1)).filter(|(t, _)| {
        // SAFETY: a live texture.
        let desc = unsafe { t.GetDesc() };
        // (FidelityFX compares the two pixel by pixel.)
        let same = [desc.Width as u32, desc.Height] == size;
        if !same {
            once!(warn, hudless = ?[desc.Width as u32, desc.Height], back_buffer = ?size, "FSR 3 frame generation: the colour without the interface is not the back buffer's size; the interface moves with the scene");
        }
        same
    });
    let hudless_format = hudless.as_ref().map_or(DXGI_FORMAT_UNKNOWN, |(t, _)| {
        // SAFETY: a live texture.
        unsafe { t.GetDesc() }.Format
    });
    let mut guard = lock(&LIVE);
    let Some(live) = guard.as_mut() else { return };
    live.presents += 1;
    let now = Instant::now();
    let frame_ms = live.last_present.map_or(33.3, |t| (now - t).as_secs_f32() * 1000.0).clamp(1.0, 200.0);
    live.last_present = Some(now);
    let fresh = inputs(device, live, size, frame_ms);
    // The context, made at the first inputs and again when what it was made
    // for changes.
    if let Some(inputs) = &fresh {
        let render = inputs.camera.render;
        let flags = create_flags(&inputs.camera, format);
        let stale = live.framegen.as_ref().is_some_and(|(_, s, r, f, fl, h)| {
            *s != size || r[0] < render[0] || r[1] < render[1] || *f != format || *fl != flags || (hudless_format != DXGI_FORMAT_UNKNOWN && *h != hudless_format)
        });
        if stale {
            // (Everything sent so far is waited for: what was recorded with
            // the old context has run.)
            crate::host::settle_now(crate::host::WHY_SYNC);
            retire(ffx, live);
            tracing::info!(display = ?size, max_render = ?render, flags = format_args!("{flags:#x}"), "FSR 3 frame generation: its context is made again");
        }
        if live.framegen.is_none() && live.refused != Some((size, render, flags)) {
            match create_context(ffx, device, size, render, format, flags, hudless_format) {
                Some(context) => {
                    tracing::info!(
                        display = ?size,
                        max_render = ?render,
                        format = format.0,
                        hudless_format = hudless_format.0,
                        flags = format_args!("{flags:#x}"),
                        upscaled = inputs.upscaled,
                        "FSR 3 frame generation: its context was made"
                    );
                    live.framegen = Some((context, size, render, format, flags, hudless_format));
                    live.refused = None;
                    live.reset = true;
                }
                None => live.refused = Some((size, render, flags)),
            }
        }
    }
    let Some((context, ..)) = live.framegen.as_mut() else {
        live.last_prepared = None;
        PRESENTS_OFF.fetch_add(1, Relaxed);
        return;
    };
    live.frame_id += 1;
    let frame_id = live.frame_id;
    let debug = debug_flags();
    let mut prepared = false;
    if let Some(inputs) = &fresh {
        let camera = inputs.camera;
        let depth = (&inputs.depth.0, inputs.depth.1);
        let motion = (&inputs.motion.0, inputs.motion.1);
        live.bars.before_prepare(list, &camera, size, depth, motion, inputs.upscaled);
        // SAFETY: live textures.
        let (dd, md) = unsafe { (depth.0.GetDesc(), motion.0.GetDesc()) };
        live.bars.note(size, [dd.Width as u32, dd.Height], [md.Width as u32, md.Height]);
        // Nothing joins this picture to the one before: a reset
        // ([`reset_stale`]). From ProjectLeonida/mandy daa3f47a9.
        let replaced = inputs.upscaled && NOTED_REPLACED.swap(false, Relaxed);
        let stale = reset_stale() && (replaced || live.last_prepared != Some(inputs.upscaled));
        if stale && !(camera.reset || live.reset) {
            let n = STALE_RESETS.fetch_add(1, Relaxed) + 1;
            if n <= 4 || n.is_power_of_two() {
                tracing::info!(
                    n,
                    upscaled = inputs.upscaled,
                    last = ?live.last_prepared,
                    replaced,
                    "FSR 3 frame generation: a present told as a reset (its vectors do not join it to the picture before)"
                );
            }
        }
        let mut prepare = PrepareV2 {
            header: Header::new(DISPATCH_PREPARE_V2),
            frame_id,
            flags: debug,
            command_list: list.as_raw(),
            render_size: camera.render.into(),
            jitter_offset: Floats { x: camera.jitter[0], y: camera.jitter[1] },
            motion_vector_scale: Floats { x: camera.motion_scale[0], y: camera.motion_scale[1] },
            frame_time_delta: camera.frame_ms,
            reset: camera.reset || live.reset || stale,
            // As the title gives them to its upscaler (FidelityFX's terms).
            camera_near: camera.near,
            camera_far: camera.far,
            camera_fov_angle_vertical: camera.fov_y,
            view_space_to_meters_factor: 1.0,
            depth: Resource::texture(&inputs.depth.0, inputs.depth.1),
            motion_vectors: Resource::texture(&inputs.motion.0, inputs.motion.1),
            camera_position: [0.0; 3],
            camera_up: [0.0, 1.0, 0.0],
            camera_right: [1.0, 0.0, 0.0],
            camera_forward: [0.0, 0.0, 1.0],
        };
        // SAFETY: our context and a filled description of live textures in
        // the states they are in when `list` runs.
        let code = unsafe { (ffx.dispatch)(&mut **context, (&raw mut prepare).cast()) };
        if code == OK {
            prepared = true;
            live.reset = false;
            once!(
                info,
                upscaled = inputs.upscaled,
                render = ?camera.render,
                back_buffer = ?size,
                near = camera.near,
                far = camera.far,
                fov = camera.fov_y,
                jitter = ?camera.jitter,
                mvec_scale = ?camera.motion_scale,
                frame_ms = camera.frame_ms,
                "FSR 3 frame generation: first frame prepared"
            );
        } else {
            FAILED.fetch_add(1, Relaxed);
            once!(warn, code, "FSR 3 frame generation: the prepare dispatch failed");
        }
    }
    live.last_prepared = prepared.then(|| fresh.as_ref().is_some_and(|i| i.upscaled));
    let on = prepared;
    let mut configure = ConfigureFrameGeneration {
        header: Header::new(CONFIGURE_FRAMEGENERATION),
        swap_chain: swap_chain.as_raw(),
        present_callback: std::ptr::null(),
        present_callback_user: std::ptr::null_mut(),
        frame_generation_callback: Some(generate),
        frame_generation_callback_user: (&raw mut **context).cast(),
        frame_generation_enabled: on,
        allow_async_workloads: false,
        hudless_color: match (&hudless, on) {
            (Some((texture, state)), true) => Resource::texture(texture, *state),
            _ => Resource::NONE,
        },
        flags: debug,
        only_present_generated: false,
        generation_rect: {
            let (top, bottom) = live.bars.band().unwrap_or((0, size[1]));
            Rect { left: 0, top: top as i32, width: size[0] as i32, height: (bottom - top) as i32 }
        },
        frame_id,
    };
    // SAFETY: our context and a filled description.
    let code = unsafe { (ffx.configure)(&mut **context, (&raw mut configure).cast()) };
    if code != OK {
        once!(warn, code, "FSR 3 frame generation: the configuration failed");
    }
    let on = on && code == OK;
    if ON.swap(on, Relaxed) != on {
        tracing::info!(on, frame_id, "FSR 3 frame generation switched");
    }
    match (on, fresh.as_ref().map(|i| i.upscaled)) {
        (true, Some(true)) => PRESENTS_UPSCALED.fetch_add(1, Relaxed),
        (true, _) => PRESENTS_FLOW.fetch_add(1, Relaxed),
        (false, _) => PRESENTS_OFF.fetch_add(1, Relaxed),
    };
    if live.presents % 600 == 0 {
        let [upscaled, flow, off, failed] = [&PRESENTS_UPSCALED, &PRESENTS_FLOW, &PRESENTS_OFF, &FAILED].map(|c| c.swap(0, Relaxed));
        tracing::info!(
            upscaled,
            flow,
            off,
            failed,
            hudless = hudless.is_some(),
            "FSR 3 frame generation, last 600 presents: on from the upscaler's inputs, on from ours, off, prepares failed"
        );
    }
}

fn create_context(
    ffx: &Ffx,
    device: &ID3D12Device,
    size: [u32; 2],
    render: [u32; 2],
    format: DXGI_FORMAT,
    flags: u32,
    hudless_format: DXGI_FORMAT,
) -> Option<Box<Context>> {
    let mut backend = CreateBackend { header: Header::new(CREATE_BACKEND_DX12), device: device.as_raw() };
    // The colour without the interface in a format of its own (else the
    // back buffer's is assumed).
    let own_hudless = hudless_format != DXGI_FORMAT_UNKNOWN && hudless_format != format;
    let mut hudless = Version { header: Header::new(CREATE_FRAMEGENERATION_HUDLESS), version: surface_format(hudless_format) };
    hudless.header.next = (&raw mut backend).cast();
    let first_after_version: *mut Header = if own_hudless { (&raw mut hudless).cast() } else { (&raw mut backend).cast() };
    let mut version = Version { header: Header::new(CREATE_FRAMEGENERATION_VERSION), version: FRAMEGENERATION_VERSION };
    version.header.next = first_after_version;
    let mut create = CreateFrameGeneration {
        header: Header::new(CREATE_FRAMEGENERATION),
        flags,
        display_size: size.into(),
        max_render_size: render.into(),
        back_buffer_format: surface_format(format),
    };
    create.header.next = (&raw mut version).cast();
    let mut context: Box<Context> = Box::new(std::ptr::null_mut());
    // SAFETY: filled descriptions that live through the call.
    let code = unsafe { (ffx.create)(&mut *context, (&raw mut create).cast(), std::ptr::null()) };
    if code != OK || context.is_null() {
        tracing::warn!(code, display = ?size, max_render = ?render, format = format.0, "FSR 3 frame generation: its context was not made; presents stay plain");
        return None;
    }
    Some(context)
}

/// The frame generation context's flags from the camera's (the upscaler's
/// bits 1 to 4) and our back buffer.
fn create_flags(camera: &Camera, format: DXGI_FORMAT) -> u32 {
    let mut flags = camera.flags & (FG_DISPLAY_RESOLUTION_MV | FG_MV_JITTER_CANCELLATION | FG_DEPTH_INVERTED | FG_DEPTH_INFINITE);
    // (The upscaler takes the scene before its tone mapping; what we present
    // is after it: high dynamic range only for a float back buffer.)
    if format == DXGI_FORMAT_R16G16B16A16_FLOAT {
        flags |= FG_HIGH_DYNAMIC_RANGE;
    }
    flags
}

/// `VICTORY_FSR_FRAMEGEN_DEBUG=1`: tear and pacing lines drawn.
fn debug_flags() -> u32 {
    static FLAGS: OnceLock<u32> = OnceLock::new();
    *FLAGS.get_or_init(|| {
        if std::env::var("VICTORY_FSR_FRAMEGEN_DEBUG").is_ok_and(|v| v.trim() == "1") {
            FG_DRAW_DEBUG_TEAR_LINES | FG_DRAW_DEBUG_PACING_LINES
        } else {
            0
        }
    })
}

/// A D3D12 state as FidelityFX names it.
fn ffx_state(state: u32) -> u32 {
    let s = D3D12_RESOURCE_STATES(state as i32);
    if s == D3D12_RESOURCE_STATE_COMMON {
        return STATE_COMMON;
    }
    let mut out = 0;
    if s.contains(D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
        out |= STATE_UNORDERED_ACCESS;
    }
    if s.contains(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE) {
        out |= STATE_COMPUTE_READ;
    }
    if s.contains(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE) {
        out |= STATE_PIXEL_READ;
    }
    if s.contains(D3D12_RESOURCE_STATE_COPY_SOURCE) {
        out |= STATE_COPY_SRC;
    }
    if s.contains(D3D12_RESOURCE_STATE_COPY_DEST) {
        out |= STATE_COPY_DEST;
    }
    if s.contains(D3D12_RESOURCE_STATE_RENDER_TARGET) {
        out |= STATE_RENDER_TARGET;
    }
    if s.contains(D3D12_RESOURCE_STATE_DEPTH_WRITE) || s.contains(D3D12_RESOURCE_STATE_DEPTH_READ) {
        out |= STATE_DEPTH_ATTACHMENT;
    }
    if out == 0 { STATE_COMMON } else { out }
}

/// `ffxApiGetSurfaceFormatDX12`.
fn surface_format(format: DXGI_FORMAT) -> u32 {
    match format {
        DXGI_FORMAT_R32G32B32A32_TYPELESS => 1,
        DXGI_FORMAT_R32G32B32A32_UINT => 2,
        DXGI_FORMAT_R32G32B32A32_FLOAT => 3,
        DXGI_FORMAT_R16G16B16A16_FLOAT => 4,
        DXGI_FORMAT_R32G32_FLOAT => 6,
        DXGI_FORMAT_R8_UINT | DXGI_FORMAT_X32_TYPELESS_G8X24_UINT | DXGI_FORMAT_X24_TYPELESS_G8_UINT => 7,
        DXGI_FORMAT_R32_UINT | DXGI_FORMAT_R24G8_TYPELESS | DXGI_FORMAT_D24_UNORM_S8_UINT | DXGI_FORMAT_R24_UNORM_X8_TYPELESS => 8,
        DXGI_FORMAT_R8G8B8A8_TYPELESS => 9,
        DXGI_FORMAT_R8G8B8A8_UNORM => 10,
        DXGI_FORMAT_R8G8B8A8_SNORM => 11,
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => 12,
        DXGI_FORMAT_B8G8R8A8_TYPELESS => 13,
        DXGI_FORMAT_B8G8R8A8_UNORM => 14,
        DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => 15,
        DXGI_FORMAT_R11G11B10_FLOAT => 16,
        DXGI_FORMAT_R10G10B10A2_UNORM => 17,
        DXGI_FORMAT_R16G16_FLOAT => 18,
        DXGI_FORMAT_R16G16_UINT => 19,
        DXGI_FORMAT_R16_FLOAT => 21,
        DXGI_FORMAT_R16_UINT => 22,
        DXGI_FORMAT_R16_UNORM | DXGI_FORMAT_D16_UNORM => 23,
        DXGI_FORMAT_R16_SNORM => 24,
        DXGI_FORMAT_R8_UNORM | DXGI_FORMAT_A8_UNORM => 25,
        DXGI_FORMAT_R8G8_UNORM => 26,
        DXGI_FORMAT_R8G8_UINT => 27,
        DXGI_FORMAT_R32_FLOAT | DXGI_FORMAT_D32_FLOAT | DXGI_FORMAT_R32G8X24_TYPELESS | DXGI_FORMAT_D32_FLOAT_S8X24_UINT | DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS => 28,
        DXGI_FORMAT_R9G9B9E5_SHAREDEXP => 29,
        DXGI_FORMAT_R16G16B16A16_TYPELESS => 30,
        DXGI_FORMAT_R32G32_TYPELESS => 31,
        DXGI_FORMAT_R10G10B10A2_TYPELESS => 32,
        DXGI_FORMAT_R16G16_TYPELESS => 33,
        DXGI_FORMAT_R16_TYPELESS => 34,
        DXGI_FORMAT_R8_TYPELESS => 35,
        DXGI_FORMAT_R8G8_TYPELESS => 36,
        DXGI_FORMAT_R32_TYPELESS => 37,
        DXGI_FORMAT_R8_SNORM => 39,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts_match_the_headers() {
        // x64 sizes of the C structures (FidelityFX SDK 2.x headers).
        assert_eq!(size_of::<Header>(), 16);
        assert_eq!(size_of::<ResourceDescription>(), 32);
        assert_eq!(size_of::<Resource>(), 48);
        assert_eq!(size_of::<CreateFrameGeneration>(), 40);
        assert_eq!(size_of::<CreateSwapChainForHwnd>(), 64);
        assert_eq!(std::mem::offset_of!(ConfigureFrameGeneration, hudless_color), 64);
        assert_eq!(std::mem::offset_of!(ConfigureFrameGeneration, generation_rect), 120);
        assert_eq!(std::mem::offset_of!(ConfigureFrameGeneration, frame_id), 136);
        assert_eq!(size_of::<ConfigureFrameGeneration>(), 144);
        assert_eq!(std::mem::offset_of!(PrepareV2, command_list), 32);
        assert_eq!(std::mem::offset_of!(PrepareV2, frame_time_delta), 64);
        assert_eq!(std::mem::offset_of!(PrepareV2, camera_near), 72);
        assert_eq!(std::mem::offset_of!(PrepareV2, depth), 88);
        assert_eq!(std::mem::offset_of!(PrepareV2, camera_position), 184);
        assert_eq!(size_of::<PrepareV2>(), 232);
    }

    #[test]
    fn states_and_formats() {
        assert_eq!(ffx_state(0), STATE_COMMON);
        assert_eq!(ffx_state(0x8), STATE_UNORDERED_ACCESS);
        assert_eq!(ffx_state(0xC0), STATE_COMPUTE_READ | STATE_PIXEL_READ);
        assert_eq!(ffx_state(0x20), STATE_DEPTH_ATTACHMENT);
        assert_eq!(ffx_state(REST.0 as u32), STATE_COMPUTE_READ);
        assert_eq!(surface_format(DXGI_FORMAT_R8G8B8A8_UNORM), 10);
        assert_eq!(surface_format(DXGI_FORMAT_R10G10B10A2_UNORM), 17);
        assert_eq!(surface_format(DXGI_FORMAT_R32_TYPELESS), 37);
        assert_eq!(surface_format(DXGI_FORMAT_R16G16_FLOAT), 18);
    }

    #[test]
    fn switch_values() {
        assert_eq!(parse(""), Ok(None));
        assert_eq!(parse("0"), Ok(None));
        assert_eq!(parse(" 1 "), Ok(Some(Mode::Auto)));
        assert_eq!(parse("FLOW"), Ok(Some(Mode::Flow)));
        assert_eq!(parse("2"), Err(()));
    }

    #[test]
    fn still_inputs_are_far_and_unmoving() {
        let c = Camera::still([1920, 1080], 33.0);
        assert!(c.depth_inverted());
        assert_eq!(c.render, [1920, 1080]);
        assert_eq!(c.jitter, [0.0, 0.0]);
        // No upscaler bits but the inverted depth; no HDR on an 8-bit back buffer.
        assert_eq!(create_flags(&c, DXGI_FORMAT_R8G8B8A8_UNORM), FG_DEPTH_INVERTED);
        assert_eq!(create_flags(&c, DXGI_FORMAT_R16G16B16A16_FLOAT), FG_DEPTH_INVERTED | FG_HIGH_DYNAMIC_RANGE);
        // The upscaler's other bits (HDR, auto exposure) are not frame generation's.
        let mut u = c;
        u.flags = 0x3f;
        assert_eq!(create_flags(&u, DXGI_FORMAT_R8G8B8A8_UNORM), 0x1e);
    }

    #[test]
    fn signer_names() {
        assert!(signed_by_amd("Advanced Micro Devices, Inc."));
        assert!(signed_by_amd("ADVANCED MICRO DEVICES INC."));
        assert!(!signed_by_amd("Someone Else"));
        assert!(!signed_by_amd(""));
    }
}
