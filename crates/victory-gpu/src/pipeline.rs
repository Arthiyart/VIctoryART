//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (five for graphics, one for compute); streams
//! carry the rest of the graphics state as subobjects of the standard
//! types.
//!
//! Host pipelines are made on a pipeline's first draw, not at creation:
//! The title creates some 60,000 pipelines in its first 20
//! seconds and draws with a few dozen (decision 0007, step 3). Shader
//! containers are shared by content hash and translated once, on first
//! use (decision 0003).
//!
//! shortcut: only vertex plus pixel pipelines from streams and compute
//! pipelines get host pipelines; mesh, tessellation and geometry stages,
//! and the plain graphics description, keep their containers only. The 32-byte
//! packet after the header stays zero: titles only copy it inline, which
//! our null command-list limits keep from running.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::mem::offset_of;
use std::sync::{Arc, Mutex, OnceLock};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, PIPELINE, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    /// Vertex, pixel, domain, hull, geometry.
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    /// The first 8 bytes of its BLAKE3, as logged.
    pub(crate) hash: String,
    /// Shared with its sample-mask twin ([`Shader::masked`]), which held a
    /// copy of its own before. In memory, or with `VICTORY_SHADER_SPILL=1`
    /// in a file until a pipeline needs it ([`container`]).
    container: Arc<container::Container>,
    /// Its programs count as water drawn ([`crate::water::is_sign`]), as
    /// its bytes told when the title handed them over (read there once,
    /// not at each pipeline's creation: the bytes may be in a file by then).
    #[cfg(windows)]
    water_sign: bool,
    /// Its part in the stand-in for the indirect light.
    #[cfg(windows)]
    pub(crate) ambient: Option<crate::ambient::Role>,
    /// Its part in the light probe (`crate::lightprobe`).
    #[cfg(windows)]
    pub(crate) probe: Option<crate::lightprobe::Role>,
    /// A pixel program of the title's decoration bake by the name its
    /// container carries ([`bakes`]).
    #[cfg(windows)]
    pub(crate) bakes: bool,
    #[cfg(windows)]
    translated: OnceLock<Option<Translated>>,
    /// A pixel shader translated for draws under the console's sample mask
    /// ([`Shader::masked`]); its `hash` is the plain one's.
    /// (From trustno1-coder/VIctory-NVIDIA 0938dd9b0.)
    #[cfg(windows)]
    pub(crate) masked: bool,
    #[cfg(windows)]
    masked_twin: OnceLock<Arc<Shader>>,
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)?;
        #[cfg(windows)]
        if self.masked {
            write!(f, " (sample mask)")?;
        }
        Ok(())
    }
}

/// Every container seen, by full content hash.
static SHADERS: Mutex<Option<HashMap<[u8; 32], Arc<Shader>>>> = Mutex::new(None);

/// For the memory lines: containers kept and the bytes of theirs in memory
/// (with `VICTORY_SHADER_SPILL=1` the others are in a file:
/// [`container::spilled`]), translations kept and the bytes of their host
/// code. None of them is ever let go.
static KEPT: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the shader table and the pipeline library keep in memory:
/// containers and their bytes, translations and their bytes, the bytes of
/// the library's file (kept whole while the library lives) and what its
/// last save wrote.
#[cfg(windows)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn kept() -> [u64; 7] {
    use std::sync::atomic::Ordering::Relaxed;
    [
        KEPT[0].load(Relaxed),
        KEPT[1].load(Relaxed),
        KEPT[2].load(Relaxed),
        KEPT[3].load(Relaxed),
        library::BLOB.load(Relaxed),
        library::SAVED.load(Relaxed),
        library::TRIMMED_BYTES.load(Relaxed),
    ]
}

/// Host pipelines compiled and loaded from the library since the start,
/// and distinct graphics pipelines of the title (for the memory line).
#[cfg(windows)]
pub(crate) fn host_pipeline_counts() -> [u64; 3] {
    use std::sync::atomic::Ordering::Relaxed;
    [library::MADE.load(Relaxed), library::LOADED.load(Relaxed), DISTINCT_GRAPHICS.load(Relaxed) as u64]
}

/// The shared container for `bytes`.
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    let full = blake3::hash(bytes);
    let mut shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
    shaders
        .get_or_insert_with(HashMap::new)
        .entry(*full.as_bytes())
        .or_insert_with(|| {
            KEPT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // (`KEPT[1]`: by the container, for the bytes it keeps in memory.)
            // `VICTORY_COMPUTE_NAMES=1`: each compute program's entry name as
            // its container has it, once, when the title first hands it over
            // (to find which of the title's programs a run uses).
            if stage == "compute" && std::env::var_os("VICTORY_COMPUTE_NAMES").is_some_and(|v| v == "1") {
                let name = bytes.windows(3).position(|w| w == b"CS_" || w == b"CSC").map(|at| {
                    let end = bytes[at..].iter().position(|b| !(b.is_ascii_alphanumeric() || *b == b'_')).unwrap_or(0);
                    String::from_utf8_lossy(&bytes[at..at + end]).into_owned()
                });
                tracing::info!(?name, hash = &full.to_hex()[..16], "compute program");
            }
            Arc::new(Shader {
                stage,
                hash: full.to_hex()[..16].to_owned(),
                container: container::Container::new(stage, bytes, *full.as_bytes()),
                #[cfg(windows)]
                water_sign: crate::water::is_sign([bytes]),
                #[cfg(windows)]
                ambient: (stage == "compute").then(|| crate::ambient::role(bytes)).flatten(),
                #[cfg(windows)]
                probe: crate::lightprobe::on().then(|| crate::lightprobe::role(bytes)).flatten(),
                #[cfg(windows)]
                bakes: stage == "pixel" && bakes(bytes),
                #[cfg(windows)]
                translated: OnceLock::new(),
                #[cfg(windows)]
                masked: false,
                #[cfg(windows)]
                masked_twin: OnceLock::new(),
            })
        })
        .clone()
}

/// Whether a container is a pixel program of the title's decoration bake,
/// by the name inside it (`PS_DecorationBlend_*`, `PS_BakeDecorations_*`;
/// ten of them among the shaders run ed3 saved, six of those bound in the
/// opening). Brought over from edsuuu 10ac68f9; what it is for:
/// `crate::draw`'s `bake_by_name` (off by default) and its count of such
/// draws.
#[cfg(windows)]
fn bakes(bytes: &[u8]) -> bool {
    [&b"PS_DecorationBlend_"[..], b"PS_BakeDecorations_"]
        .iter()
        .any(|name| bytes.windows(name.len()).any(|w| w == *name))
}

#[cfg(all(test, windows))]
#[test]
fn bake_programs_are_known_by_name() {
    assert!(bakes(b"..\0PS_DecorationBlend_0011_ff00f5de_Wrapped\0.."));
    assert!(bakes(b"PS_BakeDecorations_0100_583f45fe_Wrapped"));
    assert!(!bakes(b"PS_PedSkin_0001"));
}

/// A translated shader and the console resources its code reads.
#[cfg(windows)]
pub(crate) struct Translated {
    pub(crate) host: victory_shader::emit::HostShader,
    /// A compute program's threads in a group.
    pub(crate) threads: Option<[u32; 3]>,
    pub(crate) used: Vec<victory_shader::UsedResource>,
    pub(crate) tables: crate::draw::TablePlan,
    /// Whether the shader's code can store to buffer memory ([`stores`]);
    /// true when its code is not known.
    pub(crate) stores: bool,
    /// Whether it can store through raw addresses ([`stores_by_address`]).
    pub(crate) stores_by_address: bool,
    /// Whether it can store to buffer memory otherwise than through a
    /// buffer view ([`stores_past_views`]); true when its code is not known.
    pub(crate) stores_past_views: bool,
    /// Whether it can store anywhere a later command may read, textures
    /// included ([`writes`]).
    pub(crate) writes: bool,
    /// Whether it stores through a view it picks from the heap by an index,
    /// once asked (`crate::picked`).
    pub(crate) picks: std::sync::atomic::AtomicU8,
    /// Whether all it stores to buffers goes through views bound to it,
    /// once asked ([`stores_bound`], `VICTORY_INDIRECT_BATCH=4`).
    pub(crate) bound: std::sync::atomic::AtomicU8,
    /// With [`dxil_drop`]: the host code, taken out of `host.dxil` (left
    /// empty), let go while unused and read again from the shader cache.
    dxil: DxilSlot,
}

/// Whether the host code of translated shaders (their DXIL) is let go once
/// no pipeline was made from it for `VICTORY_DXIL_DROP=<seconds>` (off by
/// default; 0 off), and read again from the shader cache when a pipeline
/// needs it (translated again where there is no cache).
///
/// The host code is needed only while a host pipeline is being made: the
/// driver keeps its own compiled form, and the pipeline library its own
/// copy. Yet every translation kept its code for the whole run, in the
/// process heap (`KEPT[3]`; the shader cache holds some 150,000 entries
/// of 53 KB on average). A reread is the cache entry's file (a hit: the
/// same bytes the first time served, checked by their BLAKE3; a mismatch is
/// said and counted, and that shader's code is never let go again).
/// `VICTORY_MEM_LINE=1` says the code held, let go and read again.
#[cfg(windows)]
pub(crate) fn dxil_drop() -> Option<u64> {
    static S: OnceLock<Option<u64>> = OnceLock::new();
    *S.get_or_init(|| {
        let s = std::env::var("VICTORY_DXIL_DROP").ok().and_then(|v| v.trim().parse::<u64>().ok()).filter(|&s| s > 0);
        if let Some(s) = s {
            tracing::info!("VICTORY_DXIL_DROP={s}: translated shaders' host code is let go after {s} s unused and read again from the shader cache");
        }
        s
    })
}

/// Of [`dxil_drop`], since the start: host code bytes held now; codes let
/// go and their bytes; codes read again, their bytes and nanoseconds; reads
/// that came out different (or failed).
#[cfg(windows)]
pub(crate) static DXIL: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// See [`Translated::dxil`].
#[cfg(windows)]
struct DxilSlot {
    held: Mutex<Option<Arc<Vec<u8>>>>,
    /// The BLAKE3 of the code first made (zero without [`dxil_drop`]).
    print: [u8; 32],
    /// When a pipeline last asked for it ([`crate::host::now_ms`]).
    used_ms: std::sync::atomic::AtomicU64,
    /// A reread came out different: kept from then on.
    pinned: std::sync::atomic::AtomicBool,
}

#[cfg(windows)]
impl DxilSlot {
    /// Takes `host`'s code with [`dxil_drop`]; holds nothing without.
    fn new(host: &mut victory_shader::emit::HostShader) -> DxilSlot {
        let (held, print) = if dxil_drop().is_some() && !host.dxil.is_empty() {
            let code = std::mem::take(&mut host.dxil);
            DXIL[0].fetch_add(code.len() as u64, std::sync::atomic::Ordering::Relaxed);
            let print = *blake3::hash(&code).as_bytes();
            (Some(Arc::new(code)), print)
        } else {
            (None, [0; 32])
        };
        DxilSlot {
            held: Mutex::new(held),
            print,
            used_ms: std::sync::atomic::AtomicU64::new(crate::host::now_ms()),
            pinned: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Lets the code go if unused since `before` (ms) and nobody holds it
    /// now; the bytes let go.
    fn drop_if_idle(&self, before: u64) -> u64 {
        use std::sync::atomic::Ordering::Relaxed;
        if self.pinned.load(Relaxed) || self.used_ms.load(Relaxed) >= before {
            return 0;
        }
        let Ok(mut held) = self.held.try_lock() else {
            return 0;
        };
        match held.as_ref() {
            Some(code) if Arc::strong_count(code) == 1 => {
                let n = code.len() as u64;
                *held = None;
                DXIL[0].fetch_sub(n, Relaxed);
                DXIL[1].fetch_add(1, Relaxed);
                DXIL[2].fetch_add(n, Relaxed);
                n
            }
            _ => 0,
        }
    }
}

/// A translation's host code: in the translation, or held apart
/// ([`dxil_drop`]).
#[cfg(windows)]
pub(crate) enum Dxil<'a> {
    Kept(&'a [u8]),
    Held(Arc<Vec<u8>>),
}

#[cfg(windows)]
impl std::ops::Deref for Dxil<'_> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Dxil::Kept(code) => code,
            Dxil::Held(code) => code,
        }
    }
}

#[cfg(windows)]
impl Shader {
    /// The translation, made on first use; a shader that does not
    /// translate is logged once.
    pub(crate) fn translated(&self) -> Option<&Translated> {
        self.translated
            .get_or_init(|| {
                let done = {
                    let _translation = crate::timeline::span("pipeline: translate a shader");
                    translate(self.container.bytes(), self.masked)
                };
                // `VICTORY_SHADER_SAVE=<dir>`: each shader as the title gave it (`.cdxil`) and as
                // translated (`.dxil`), by the hash crash reports name it with
                if let Some(dir) = std::env::var_os("VICTORY_SHADER_SAVE") {
                    let dir = std::path::PathBuf::from(dir);
                    let _ = std::fs::create_dir_all(&dir);
                    let stem = format!("{}{}.{}", self.hash, if self.masked { "-mask" } else { "" }, self.stage);
                    let _ = std::fs::write(dir.join(format!("{stem}.cdxil")), self.container.bytes());
                    if let Ok(t) = &done {
                        let code = t.dxil.held.lock().unwrap_or_else(|e| e.into_inner()).clone();
                        let _ = std::fs::write(dir.join(format!("{stem}.dxil")), code.as_deref().map_or(&t.host.dxil[..], |c| &c[..]));
                    }
                }
                if let Ok(t) = &done {
                    KEPT[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let len = t.dxil.held.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(t.host.dxil.len(), |c| c.len());
                    KEPT[3].fetch_add(len as u64, std::sync::atomic::Ordering::Relaxed);
                }
                // `VICTORY_NATIVE_BFE` / `VICTORY_NORM_FMA` / `VICTORY_POINT_ROUND`: sites so far, once a minute.
                if let Some(line) = victory_shader::emit::alu_ports_line() {
                    tracing::info!("{line}");
                }
                if done.is_ok() && self.stage == "mesh" && std::env::var_os("VICTORY_MESH_COUNTS").is_some() {
                    // `VICTORY_MESH_COUNTS=exact` (tyr0nsur/Darner b7e8f43e2): so far in this run.
                    let (exact, kept) = victory_shader::emit::mesh_counts_exact_programs();
                    tracing::info!(hash = %self.hash, exact, kept, "VICTORY_MESH_COUNTS: mesh programs translated with their requested output counts (exact) or the maxima (kept), so far");
                }
                match &done {
                    Ok(t) => tracing::info!(
                        stage = self.stage,
                        hash = %self.hash,
                        user_data = t.host.user_data.len(),
                        samplers = t.host.samplers.len(),
                        "shader translated"
                    ),
                    Err(e) => tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader does not translate; its pipelines' draws are dropped"
                    ),
                }
                done.ok()
            })
            .as_ref()
    }
}

#[cfg(windows)]
impl Shader {
    /// The container as the title gave it (the ray-program census reads
    /// its entry point's name, `crate::rtcalls`). From edsuuu/VI-BR-PORT 8543bcab6.
    pub(crate) fn container(&self) -> &[u8] {
        self.container.bytes()
    }

    /// This pixel shader as translated for draws under the console's sample
    /// mask (`victory_shader::emit::with_pixel_mask`): another shader to
    /// pipelines (a key of its own in [`make::Pending`]) and to the pipeline
    /// library (its host code differs). From trustno1-coder/VIctory-NVIDIA 0938dd9b0.
    pub(crate) fn masked(&self) -> Arc<Shader> {
        self.masked_twin
            .get_or_init(|| {
                Arc::new(Shader {
                    stage: self.stage,
                    hash: self.hash.clone(),
                    container: Arc::clone(&self.container),
                    water_sign: self.water_sign,
                    ambient: self.ambient,
                    probe: self.probe,
                    bakes: self.bakes,
                    translated: OnceLock::new(),
                    masked: true,
                    masked_twin: OnceLock::new(),
                })
            })
            .clone()
    }

    /// The console programs of the container; `None` if they are not known.
    pub(crate) fn programs(&self) -> Option<Vec<victory_shader::NativeProgram>> {
        use victory_shader::{Container, FourCC};
        let c = Container::parse(self.container.bytes()).ok()?;
        let part = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC))?;
        victory_shader::native_programs(part.data).ok()
    }

    /// The translation's host code (`None`: it does not translate). With
    /// [`dxil_drop`], noted used, and read again from the shader cache if it
    /// was let go.
    pub(crate) fn dxil(&self) -> Option<Dxil<'_>> {
        use std::sync::atomic::Ordering::Relaxed;
        let t = self.translated()?;
        if dxil_drop().is_none() || !t.host.dxil.is_empty() {
            return Some(Dxil::Kept(&t.host.dxil));
        }
        t.dxil.used_ms.store(crate::host::now_ms(), Relaxed);
        let mut held = t.dxil.held.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(code) = held.as_ref() {
            return Some(Dxil::Held(code.clone()));
        }
        let _span = crate::timeline::span("pipeline: read a shader's host code again");
        let at = std::time::Instant::now();
        let again = self.translate_again();
        DXIL[5].fetch_add(at.elapsed().as_nanos() as u64, Relaxed);
        let code = match again {
            Ok(code) => code,
            Err(e) => {
                DXIL[6].fetch_add(1, Relaxed);
                tracing::warn!(stage = self.stage, hash = %self.hash, error = %e, "VICTORY_DXIL_DROP: a shader's host code could not be read again");
                return None;
            }
        };
        if *blake3::hash(&code).as_bytes() != t.dxil.print {
            DXIL[6].fetch_add(1, Relaxed);
            t.dxil.pinned.store(true, Relaxed);
            tracing::warn!(stage = self.stage, hash = %self.hash, "VICTORY_DXIL_DROP: a shader's host code read again differs from the first; it is kept from now on");
        }
        DXIL[3].fetch_add(1, Relaxed);
        DXIL[4].fetch_add(code.len() as u64, Relaxed);
        DXIL[0].fetch_add(code.len() as u64, Relaxed);
        let code = Arc::new(code);
        *held = Some(code.clone());
        Some(Dxil::Held(code))
    }

    /// The host code made again as [`translate`] made it (from the shader
    /// cache when there is one).
    fn translate_again(&self) -> Result<Vec<u8>, String> {
        use victory_shader::{Container, FourCC};
        let host = if self.masked {
            crate::shader_cache::host_shader_masked(self.container.bytes())?
        } else {
            let c = Container::parse(self.container.bytes()).map_err(|e| e.to_string())?;
            let programs = match c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) {
                Some(part) => victory_shader::native_programs(part.data).map_err(|e| e.to_string())?,
                None => Vec::new(),
            };
            crate::shader_cache::host_shader(self.container.bytes(), &programs)?
        };
        Ok(host.dxil)
    }
}

/// With [`dxil_drop`], at most once a second (the meter's thread): lets go
/// of the host code of translations no pipeline asked for in that many
/// seconds, at most 64 MB at a time.
#[cfg(windows)]
pub(crate) fn dxil_sweep() {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    let Some(secs) = dxil_drop() else {
        return;
    };
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    if now < LAST.load(Relaxed) + 1000 {
        return;
    }
    LAST.store(now, Relaxed);
    let before = now.saturating_sub(secs * 1000);
    const MOST: u64 = 64 << 20;
    let shaders: Vec<Arc<Shader>> = {
        let shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(shaders) = shaders.as_ref() else {
            return;
        };
        shaders.values().filter(|s| s.translated.get().is_some_and(Option::is_some) || s.masked_twin.get().is_some()).cloned().collect()
    };
    let mut freed = 0u64;
    for s in &shaders {
        for s in std::iter::once(&**s).chain(s.masked_twin.get().map(|m| &**m)) {
            if let Some(Some(t)) = s.translated.get() {
                freed += t.dxil.drop_if_idle(before);
            }
        }
        if freed >= MOST {
            break;
        }
    }
}

#[cfg(windows)]
fn translate(container: &[u8], masked: bool) -> Result<Translated, String> {
    use victory_shader::{Container, FourCC, HwStage};
    // The translation depends on it (a view index past a capped heap).
    crate::descriptor::host::probe_view_limit();
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    let programs = match c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) {
        Some(part) => victory_shader::native_programs(part.data).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    let mut host = if masked {
        crate::shader_cache::host_shader_masked(container)?
    } else {
        crate::shader_cache::host_shader(container, &programs)?
    };
    let dxil = DxilSlot::new(&mut host);
    let stores = programs.is_empty() || programs.iter().any(stores);
    let threads = programs.iter().find_map(|p| match &p.io {
        victory_shader::native::StageIo::Cs(cs) if cs.threads.iter().all(|&n| n > 0) => Some(cs.threads),
        _ => None,
    });
    let stores_by_address = programs.is_empty() || programs.iter().any(stores_by_address);
    let stores_past_views = programs.is_empty() || programs.iter().any(stores_past_views);
    let writes = stores || programs.iter().any(writes);
    let used = programs
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
            )
        })
        .map(|p| p.used)
        .unwrap_or_default();
    let tables = crate::draw::TablePlan::new(&used, &host.root_indexed_views);
    Ok(Translated {
        host,
        threads,
        used,
        tables,
        stores,
        stores_by_address,
        stores_past_views,
        writes,
        picks: Default::default(),
        bound: Default::default(),
        dxil,
    })
}

/// The compute pipelines of the console's ray-tracing structure builder
/// (`XboxBvhBuilder.dll`; its programs are the ones with a spilled
/// user-data table) run **all or none**. Its stages feed each other
/// through memory: a stage that runs on what a dropped stage never wrote
/// computes its store offsets from garbage. The structures lie in plain
/// title memory, between the title's own objects, and a root view has no
/// size, so those stores land on the neighbours (run 98, with 14 of 35
/// stages translated: the title died within a second of the first builder
/// submission, on pointers that had become bounding-box bit patterns).
///
/// So a builder dispatch runs only while every builder pipeline the title
/// has created has a host pipeline; the first builder dispatch makes them
/// all on the spot instead of over the next frames (a stage "still being
/// made" would be a dropped stage). While one cannot be made the builder
/// is off; it is looked at again when the title creates another. A stage
/// that could not be bound stops the stages after it for the rest of that
/// frame and the next ([`builder_rests`]); it turned the builder off for the
/// rest of the run at first.
///
/// shortcut: and only with `VICTORY_BVH_BUILDER=1`, until a run has shown
/// the whole builder and the host side of title memory by address
/// (`memory.rs`) working on a card; nothing reads the structures before
/// the programs that walk them translate.
#[cfg(windows)]
struct Builder {
    pipelines: Vec<Arc<make::Pending>>,
    /// Every one of `pipelines` has a host pipeline.
    whole: bool,
    /// One could not be made, of so many (0: none).
    off: usize,
    /// No stage runs before this frame.
    rests: u64,
}

#[cfg(windows)]
static BUILDER: Mutex<Builder> = Mutex::new(Builder {
    pipelines: Vec::new(),
    whole: false,
    off: 0,
    rests: 0,
});

/// Whether `shaders` are a pipeline of the structure builder.
#[cfg(windows)]
fn of_builder(shaders: &[Arc<Shader>]) -> bool {
    use victory_shader::{Container, FourCC};
    let [shader] = shaders else { return false };
    if shader.stage != "compute" {
        return false;
    }
    let Ok(c) = Container::parse(shader.container.bytes()) else {
        return false;
    };
    c.part(FourCC::DXIL)
        .and_then(|part| victory_shader::native_programs(part.data).ok())
        .is_some_and(|programs| programs.iter().any(victory_shader::spill::is_spilled))
}

/// `VICTORY_BVH_QUARANTINE=1`: what the structure builder's stages store
/// stays in the host's copies and is not copied back into title memory. A
/// check for a first run of the whole builder: a stage that stores where
/// it should not can then not reach the title's own objects (run 98), and
/// the programs that walk the structures read the host's copies anyway.
/// shortcut: not a way to run: the title also reads results back (sizes,
/// counters) and gets none, and a copy's pages are overwritten from title
/// memory when the title writes them.
#[cfg(windows)]
pub(crate) fn builder_quarantined(this: This) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    is_builder(this) && *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_QUARANTINE").is_some_and(|v| v == "1"))
}

/// Whether the title's pipeline `this` is a graphics pipeline (it has a graphics state).
/// From ProjectLeonida/mandy 599ea355a.
#[cfg(windows)]
pub(crate) fn is_graphics(this: This) -> bool {
    !this.is_null() && pipeline(this).host.graphics.is_some()
}

/// Whether the title's pipeline `this` is one of the structure builder's.
#[cfg(windows)]
pub(crate) fn is_builder(this: This) -> bool {
    !this.is_null() && pipeline(this).builder
}

/// Whether a compute program is one of the water's tiled light programs:
/// `water_shading:CS_TransmissionVolumetrics_Tiled` (5dc3b25986622949) and
/// `_Tiled_LocalLights` (6f225b641c5b0708); not `_Temporal_Tiled` nor
/// `_GenerateTiles`. From edsuuu/VI-BR-PORT 8cb9a0d74 (its
/// `RayOnly::WaterLight`).
fn is_water_light(container: &[u8]) -> bool {
    let name = b"CS_TransmissionVolumetrics_Tiled_";
    container.windows(name.len()).any(|w| w == name)
}

#[cfg(test)]
#[test]
fn water_light_programs_are_known_by_name() {
    assert!(is_water_light(b"..\0CS_TransmissionVolumetrics_Tiled_5dc3b259_Wrapped\0.."));
    assert!(is_water_light(b"..\0CS_TransmissionVolumetrics_Tiled_LocalLights_6f225b64_Wrapped\0.."));
    assert!(!is_water_light(b"..\0CS_TransmissionVolumetrics_Temporal_Tiled_c7fd991b_Wrapped\0.."));
    assert!(!is_water_light(b"..\0CS_TransmissionVolumetrics_GenerateTiles_1aa247ed_Wrapped\0.."));
}

/// Whether a dispatch of `this`, one of the water's tiled light programs, is
/// left out this frame (`VICTORY_WATER_LIGHT`, [`crate::water`]).
/// From edsuuu/VI-BR-PORT 8cb9a0d74.
#[cfg(windows)]
pub(crate) fn skips_water_light(this: This) -> bool {
    !this.is_null() && pipeline(this).water_light && crate::water::leaves_out()
}

/// A stage of the builder was dropped after all: none runs for the rest of
/// this frame and the next (what it fed is not there).
#[cfg(windows)]
pub(crate) fn builder_rests(why: &'static str) {
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    b.rests = crate::frame::current() + 2;
    static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 20 {
        tracing::warn!(why, "the ray-tracing structure builder rests for this frame and the next: its stages run all or none");
    }
}

/// `VICTORY_BVH_BUILDER=1` (ray tracing asked for), whatever the builder's
/// pipelines (from trustno1-coder/VIctory-NVIDIA 801070ae1, for `crate::dxr_sizes`).
#[cfg(windows)]
pub(crate) fn builder_allowed() -> bool {
    ray_tracing::asked_on()
}

/// At a dispatch of a builder pipeline: whether the builder runs (see
/// [`Builder`]).
#[cfg(windows)]
pub(crate) fn builder_runs() -> bool {
    // (`VICTORY_BVH_BUILDER=1`: the same answer leaves the passes that only
    // serve the rays out while it is off, `ray_tracing`.)
    if !ray_tracing::asked_on() {
        return false;
    }
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    if b.off == b.pipelines.len() || crate::frame::current() < b.rests {
        return false;
    }
    if b.whole {
        return true;
    }
    let missing: Vec<String> = b.pipelines.iter().filter(|p| !make::now(p)).map(|p| make::hashes(p)).collect();
    if !missing.is_empty() {
        b.off = b.pipelines.len();
        tracing::warn!(
            missing = missing.len(),
            of = b.pipelines.len(),
            which = ?missing,
            "the ray-tracing structure builder stays off: not all of its programs have a host pipeline, and its stages run all or none"
        );
        return false;
    }
    b.off = 0;
    tracing::info!(
        pipelines = b.pipelines.len(),
        "the ray-tracing structure builder runs: all of its programs have host pipelines"
    );
    b.whole = true;
    true
}

/// Whether a console program can store to buffer memory: it has a buffer,
/// typed-buffer, scalar-memory, flat or global store or atomic, or code
/// that is not all known (an instruction of those kinds outside our table,
/// an indirect jump, code that does not decode). Stores to textures
/// (image instructions) and to the program's own scratch memory do not
/// count: neither reaches a buffer's host copy. After upstream #413,
/// which leaves scalar-memory stores out and counts image stores.
#[cfg(windows)]
fn stores(program: &victory_shader::NativeProgram) -> bool {
    use victory_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        let name = i.name();
        match i.encoding {
            Encoding::Mubuf
            | Encoding::Mtbuf
            | Encoding::Smem
            | Encoding::Flat
            | Encoding::Global => name.is_none_or(|n| {
                (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
            }),
            Encoding::Sop1 => name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")),
            _ => false,
        }
    })
}

/// Whether a console program can store through an image view (or does not
/// decode): with [`stores`], whether it writes anything a later command may
/// read ([`Translated::writes`]).
fn writes(program: &victory_shader::NativeProgram) -> bool {
    use victory_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        i.encoding == Encoding::Mimg && i.name().is_none_or(|n| n.contains("store") || n.contains("atomic"))
    })
}

/// Whether a console program can store to memory through raw addresses
/// (`crate::memory`): a flat or global store or atomic, or code that does
/// not decode. The programs that only walk ray-tracing structures do not,
/// whatever they store through views.
#[cfg(windows)]
fn stores_by_address(program: &victory_shader::NativeProgram) -> bool {
    use victory_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        matches!(i.encoding, Encoding::Flat | Encoding::Global)
            && i.name()
                .is_none_or(|n| (n.contains("store") || n.contains("atomic")) && !n.contains("scratch"))
    })
}

/// Whether a console program can store to buffer memory otherwise than
/// through a buffer view: of what [`stores`] counts, anything but a buffer or
/// typed-buffer store or atomic the table knows (a scalar-memory, flat or
/// global store, an instruction outside the table, an indirect jump, code
/// that does not decode). What a program stores through buffer views lands
/// in the views bound to it, whose ranges a list is told
/// (`crate::shadow::Shadow::shader_writes`); the rest can land anywhere
/// (`VICTORY_INDIRECT_BATCH=4`, `crate::draw`). From ProjectLeonida/mandy
/// 6b4a4fe612 (`stores_past_views`).
#[cfg(windows)]
fn stores_past_views(program: &victory_shader::NativeProgram) -> bool {
    use victory_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        let name = i.name();
        match i.encoding {
            Encoding::Mubuf | Encoding::Mtbuf => name.is_none(),
            Encoding::Smem | Encoding::Flat | Encoding::Global => {
                name.is_none_or(|n| (n.contains("store") || n.contains("atomic")) && !n.contains("scratch"))
            }
            Encoding::Sop1 => name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")),
            _ => false,
        }
    })
}

/// Whether everything a console program can store to buffers goes through
/// views a list is told of at every bind of it
/// (`crate::shadow::Shadow::shader_writes`; `VICTORY_INDIRECT_BATCH=4`, where
/// a batch of indirect records stays open past such a program). Each buffer
/// store or atomic has to go through
///
/// - a descriptor loaded from a fixed place in a table (no offset the
///   program computes), at the first descriptor of an entry of its
///   used-resource list that is an unordered access view: the entries
///   `crate::draw::State::tables` goes through (`readable`) at every bind,
///   by the first entry of each descriptor (`TableGroup::entry`), declaring
///   the views of unordered access; a range of several views names only its
///   first, so a store past it does not count;
/// - or a descriptor built around a root view of unordered access, in a
///   program whose user data is not spilled: the host binds that root view
///   and declares it to the end of its host copy
///   (`crate::draw::State::root_uav`); a spilled program reaches it through
///   title memory by address instead.
///
/// A store through a view picked from the view heap, from a table at an
/// offset the program computes, per lane out of memory (a waterfall loop),
/// or built around another address, a scalar, flat or global store
/// ([`stores_past_views`]), code that does not decode or that resource
/// tracking does not follow: no. A program that stores to no buffer: yes.
/// From ProjectLeonida/mandy 6b4a4fe612 (`stores_in_bound_views`).
#[cfg(windows)]
fn stores_in_bound_views(program: &victory_shader::NativeProgram) -> bool {
    use victory_shader::gfx10::Fields;
    use victory_shader::native::{ResourceType, RootType};
    use victory_shader::resource::{Role, Source};
    if !stores(program) {
        return true;
    }
    if stores_past_views(program) || victory_shader::spill::is_spilled(program) {
        return false;
    }
    let Ok(p) = victory_shader::spill::build(program) else {
        return false;
    };
    // (As `crate::picked`: the structure only where plain tracking needs it.)
    let plain = victory_shader::resource::track(&p, &program.layout, program.stage, None);
    let res = plain.or_else(|_| {
        let st = victory_shader::structure::structure(&p);
        victory_shader::resource::track(&p, &program.layout, program.stage, st.as_ref().ok())
    });
    let Ok(res) = res else {
        return false;
    };
    let declared = |leaf: &Source| match leaf {
        Source::Loaded { load, first } => {
            let Some((_, a)) = res.scalar.iter().find(|(site, _)| site == load) else {
                return false;
            };
            let Some(rp) = program.layout.get(a.param) else {
                return false;
            };
            if rp.root != RootType::Table || a.dynamic.is_some() {
                return false;
            }
            // The descriptor (32 bytes each) and the first entry of the table that names it.
            let descriptor = (a.offset / 4 + u32::from(*first)) / 8;
            program
                .used
                .iter()
                .find(|u| u.root == RootType::Table && u.user_data == rp.user_data && u.table_offset_dwords / 8 == descriptor)
                .is_some_and(|u| u.kind == ResourceType::Uav)
        }
        Source::Built { address, .. } => program.layout.get(address.param).is_some_and(|rp| {
            rp.root == RootType::Descriptor
                && program
                    .used
                    .iter()
                    .find(|u| u.root == RootType::Descriptor && u.user_data == rp.user_data)
                    .is_some_and(|u| u.kind == ResourceType::Uav)
        }),
        _ => false,
    };
    // Every buffer store or atomic of the code, each with the descriptor
    // tracking found for it (one it did not find for, in a block it did not
    // go through say, does not count).
    p.blocks.iter().enumerate().all(|(b, block)| {
        block.insts.iter().enumerate().all(|(i, inst)| {
            let name = inst.name();
            let stores = matches!(inst.fields, Fields::Buffer { .. }) && (name.contains("store") || name.contains("atomic"));
            let mut found = res.descriptors.iter().filter(|d| d.site == (b, i) && d.role == Role::Resource).peekable();
            !stores || found.peek().is_some() && found.all(|d| d.source.leaves().into_iter().all(declared))
        })
    })
}

/// [`stores_in_bound_views`] of every program of a shader that can store to
/// buffers; and the one that does must be the program whose used-resource
/// list the host binds by ([`translate`]: the first that is translated). No
/// for code that is not known. From ProjectLeonida/mandy 6b4a4fe612.
#[cfg(windows)]
fn bound_programs(all: &[victory_shader::NativeProgram]) -> bool {
    use victory_shader::HwStage;
    let first = all.iter().position(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs));
    !all.is_empty() && all.iter().enumerate().all(|(i, p)| !stores(p) || (Some(i) == first && stores_in_bound_views(p)))
}

/// What [`stores_bound`] knows of a shader ([`Translated::bound`]).
#[cfg(windows)]
const BOUND_UNKNOWN: u8 = 0;
#[cfg(windows)]
const BOUND_ASKED: u8 = 1;
#[cfg(windows)]
const BOUND_YES: u8 = 2;
#[cfg(windows)]
const BOUND_NO: u8 = 3;

/// Shaders looked at by [`stores_bound`] since the last line
/// (`crate::draw::batch_why_line`): those whose stores all go through views
/// bound to them, and the others.
#[cfg(windows)]
pub(crate) static BOUND_SAID: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether all that `shader` (translated as `t`) can store to buffers goes
/// through views a list is told of at every bind ([`bound_programs`]). The
/// first time it is asked its programs are looked at on a thread of its own
/// (resource tracking takes a good part of what a translation takes, and the
/// recording threads do not wait for it); until that answers, no. From
/// ProjectLeonida/mandy 6b4a4fe612 (`stores_bound`).
#[cfg(windows)]
pub(crate) fn stores_bound(shader: &Arc<Shader>, t: &Translated) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match t.bound.load(Relaxed) {
        BOUND_YES => true,
        BOUND_UNKNOWN => {
            if t.bound.compare_exchange(BOUND_UNKNOWN, BOUND_ASKED, Relaxed, Relaxed).is_ok() {
                ask_bound(shader.clone());
            }
            false
        }
        _ => false,
    }
}

#[cfg(windows)]
fn ask_bound(shader: Arc<Shader>) {
    use std::sync::atomic::Ordering::Relaxed;
    use std::sync::mpsc::{Sender, channel};
    static ASKS: OnceLock<Mutex<Sender<Arc<Shader>>>> = OnceLock::new();
    let asks = ASKS.get_or_init(|| {
        let (send, asks) = channel::<Arc<Shader>>();
        let _ = std::thread::Builder::new().name("victory-bound".into()).spawn(move || {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
            // SAFETY: this thread's own.
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
            for shader in asks {
                let yes = shader.programs().is_some_and(|all| bound_programs(&all));
                BOUND_SAID[usize::from(!yes)].fetch_add(1, Relaxed);
                if let Some(t) = shader.translated() {
                    t.bound.store(if yes { BOUND_YES } else { BOUND_NO }, Relaxed);
                }
            }
        });
        Mutex::new(send)
    });
    // (If the thread could not be made, the shader stays asked: no.)
    let _ = asks.lock().unwrap_or_else(|e| e.into_inner()).send(shader);
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Each used stage's container.
    shaders: Vec<Arc<Shader>>,
    /// Whether a list has bound it yet (its shaders are logged then).
    bound: std::sync::atomic::AtomicBool,
    /// What its host pipeline is made from, and the host pipeline once made
    /// (by a worker: the title may release the pipeline meanwhile).
    #[cfg(windows)]
    host: Arc<make::Pending>,
    /// The host pipeline with its pixel shader translated for the console's
    /// sample mask, made on the first draw under one ([`host_pipeline_masked`]);
    /// `None` without a pixel shader. (From trustno1-coder/VIctory-NVIDIA 0938dd9b0.)
    #[cfg(windows)]
    masked: OnceLock<Option<Arc<make::Pending>>>,
    /// One of the ray-tracing structure builder's ([`Builder`]).
    #[cfg(windows)]
    builder: bool,
    /// One of the water's tiled light programs ([`is_water_light`]).
    /// From edsuuu/VI-BR-PORT 8cb9a0d74.
    #[cfg(windows)]
    water_light: bool,
    /// Its programs count as water drawn for `VICTORY_WATER_LIGHT=auto`
    /// ([`crate::water::is_sign`]). From edsuuu/VI-BR-PORT 8cb9a0d74.
    #[cfg(windows)]
    water_sign: bool,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

/// List method: logs each pipeline's shaders the first time a list binds
/// it, so a run lists the shaders its frames need first.
pub(crate) fn bound(this: This) {
    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    // At every bind, not only the first: the water's light runs in frames
    // that draw water. From edsuuu/VI-BR-PORT 8cb9a0d74.
    #[cfg(windows)]
    if p.water_sign {
        crate::water::seen();
    }
    if p.bound.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let frame = crate::frame::current();
    for shader in &p.shaders {
        tracing::info!(pipeline = ?this, frame, stage = shader.stage, size = shader.container.len(), hash = %shader.hash, "first bind");
    }
}

/// The host pipeline of a title pipeline; `None` if one of its shaders does
/// not translate, the host refuses it, or it is still being made (its first
/// use starts that, see [`make`]).
#[cfg(windows)]
pub(crate) fn host_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    make::ready(&pipeline(this).host)
}

/// As [`host_pipeline`], for a draw into render target and depth views of
/// the formats `bound`: if a bound view has another format than the title's
/// pipeline declares for its slot (`host::formats_differ`), the host
/// pipeline of the same shaders and state made for the bound formats
/// (`make::for_formats`). A draw whose views are as declared pays one
/// comparison of the nine words. Hand-ported from fxceless's commit a35c557
/// (`VICTORY_TARGET_VARIANTS`).
#[cfg(windows)]
pub(crate) fn host_pipeline_for<'a>(this: This, bound: &host::TargetFormats) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    let p = &pipeline(this).host;
    if p.formats != *bound && host::formats_differ(&p.formats, bound) {
        return make::for_formats(p, bound);
    }
    make::ready(p)
}

/// As [`host_pipeline_for`], for a draw under the console's sample mask: the
/// host pipeline whose pixel shader discards the pixels the mask leaves out
/// (`victory_shader::emit::with_pixel_mask`), for the formats `bound` as
/// [`host_pipeline_for`] has them. `None` while it is being made (its first
/// use queues it, nothing waits for it) or when there is none; the draw then
/// takes [`host_pipeline_for`]. From trustno1-coder/VIctory-NVIDIA 0938dd9b0.
#[cfg(windows)]
pub(crate) fn host_pipeline_masked<'a>(this: This, bound: &host::TargetFormats) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    let p = pipeline(this);
    let masked = p
        .masked
        .get_or_init(|| {
            let ps = p.shaders.iter().position(|s| s.stage == "pixel")?;
            let mut shaders = p.shaders.clone();
            shaders[ps] = shaders[ps].masked();
            // (The title's state as it is: made again for its own formats.)
            let graphics = p.host.graphics.as_deref().map(|g| Box::new(g.with_formats(&g.formats())));
            Some(Arc::new(make::Pending::new(shaders, graphics)))
        })
        .as_ref()?;
    let differ = masked.formats != *bound && host::formats_differ(&masked.formats, bound);
    make::made_or_start(masked, differ.then_some(bound))
}

/// Whether one of the containers of the title pipeline `this` is one `f`
/// picks (false for none bound). Known at the call, before any host
/// pipeline is made.
#[cfg(windows)]
pub(crate) fn shaders_any(this: This, f: impl Fn(&Shader) -> bool) -> bool {
    !this.is_null() && pipeline(this).shaders.iter().any(|s| f(s))
}

/// A frame reached our window (`VICTORY_HELD_FRAME_MS`).
#[cfg(windows)]
pub(crate) fn presented() {
    make::presented();
}

/// Host pipelines queued and not made yet.
#[cfg(windows)]
pub(crate) fn making() -> u64 {
    make::waiting()
}

/// Draws and dispatches dropped since the last [`take_drops`], by reason
/// (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
static DROPS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

/// Shader hashes as printed in the pipeline diagnostics.
#[cfg(all(windows, feature = "diagnostics"))]
fn parse_skip_hashes(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|hash| !hash.is_empty())
        .filter_map(|hash| {
            if hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                Some(hash.to_ascii_lowercase())
            } else {
                tracing::warn!(
                    hash,
                    "VICTORY_SKIP_PIPELINES expects 16-digit shader hashes"
                );
                None
            }
        })
        .collect()
}

#[cfg(all(windows, feature = "diagnostics"))]
fn skipped_shader(p: &Pipeline) -> Option<&str> {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    let hashes = HASHES.get_or_init(|| {
        let value = std::env::var("VICTORY_SKIP_PIPELINES").unwrap_or_default();
        parse_skip_hashes(&value)
    });
    if hashes.is_empty() {
        return None;
    }
    p.shaders
        .iter()
        .find(|shader| hashes.contains(&shader.hash))
        .map(|shader| shader.hash.as_str())
}

#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn is_skipped(this: This) -> bool {
    !this.is_null() && skipped_shader(pipeline(this)).is_some()
}

/// Counts a draw or dispatch of `this` intentionally skipped or dropped
/// for want of a host pipeline (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_drop(this: This) {
    let why = if this.is_null() {
        Some("no pipeline set".to_owned())
    } else {
        let p = pipeline(this);
        skipped_shader(p)
            .map(|hash| format!("skipped shader {hash}"))
            .or_else(|| make::missing(&p.host))
    };
    if let Some(why) = why {
        note_why(why);
    }
}

/// Counts a draw or dispatch dropped for `why` (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_why(why: String) {
    crate::capture::op(0, || format!("DROPPED {why}"));
    let mut drops = DROPS.lock().unwrap_or_else(|e| e.into_inner());
    *drops.get_or_insert_with(HashMap::new).entry(why).or_default() += 1;
}

/// The drops counted since the last call, most first (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn take_drops() -> Vec<(String, u64)> {
    let drops = DROPS.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut drops: Vec<(String, u64)> = drops.into_iter().flatten().collect();
    // Frame reports only show the first 40 reasons. Keep ties ordered so
    // a HashMap iteration order change cannot change which reasons appear.
    drops.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    drops
}

/// The stage's container, if it has one.
fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    if code.code.is_null() || code.size == 0 {
        return None;
    }
    // SAFETY: the title passes `size` bytes of shader code.
    Some(shader(stage, unsafe {
        std::slice::from_raw_parts(code.code, code.size)
    }))
}

fn hand_out(
    shaders: Vec<Arc<Shader>>,
    #[cfg(windows)] graphics: Option<Box<host::GraphicsState>>,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::trace!(?shaders, "pipeline state");
    #[cfg(windows)]
    let host = Arc::new(make::Pending::new(shaders.clone(), graphics));
    #[cfg(windows)]
    known::note(host.key(), &shaders, host.graphics.as_deref());
    #[cfg(windows)]
    make::early(&host);
    #[cfg(windows)]
    let builder = of_builder(&shaders);
    #[cfg(windows)]
    if builder {
        // Another stage: the group is looked at again at its next dispatch.
        let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
        b.pipelines.push(host.clone());
        b.whole = false;
    }
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        #[cfg(windows)]
        host,
        #[cfg(windows)]
        masked: OnceLock::new(),
        #[cfg(windows)]
        builder,
        #[cfg(windows)]
        water_light: shaders.iter().any(|s| s.stage == "compute" && is_water_light(s.container.bytes())),
        #[cfg(windows)]
        water_sign: shaders.iter().any(|s| s.water_sign),
        shaders,
        bound: std::sync::atomic::AtomicBool::new(false),
    });
    object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out)
}

/// [`hand_out`] for deserialized graphics pipelines, which the title asks
/// for again and again with the same parts (12,000 calls in two minutes,
/// run b02 of 2026-11-26): pipelines of the same shaders and state share
/// one host pipeline (made once, by a worker) instead of each its own.
/// Distinct deserialized graphics pipelines (by shaders and state).
pub(crate) static DISTINCT_GRAPHICS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(windows)]
fn hand_out_shared(shaders: Vec<Arc<Shader>>, graphics: host::GraphicsState, iid: *const Iid, out: *mut This) -> HRESULT {
    static SHARED: Mutex<Option<HashMap<String, Arc<make::Pending>>>> = Mutex::new(None);
    let fresh = Arc::new(make::Pending::new(shaders.clone(), Some(Box::new(graphics))));
    let host = {
        let mut shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
        let map = shared.get_or_insert_with(HashMap::new);
        match map.get(fresh.key()) {
            Some(h) => h.clone(),
            None => {
                map.insert(fresh.key().to_owned(), fresh.clone());
                DISTINCT_GRAPHICS.store(map.len(), std::sync::atomic::Ordering::Relaxed);
                known::note(fresh.key(), &shaders, fresh.graphics.as_deref());
                make::early(&fresh);
                fresh
            }
        }
    };
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        host,
        masked: OnceLock::new(),
        builder: false,
        // Graphics pipelines: the water's resolve can be one of these.
        water_light: false,
        water_sign: shaders.iter().any(|s| s.water_sign),
        shaders,
        bound: std::sync::atomic::AtomicBool::new(false),
    });
    object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out)
}

/// Device method.
pub(crate) extern "system" fn create_graphics(
    _: This,
    desc: *const GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages = GRAPHICS_STAGES.iter().zip(&desc.stages);
    let shaders = stages.filter_map(|(s, c)| copy(s, c)).collect();
    hand_out(
        shaders,
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

/// Device method.
pub(crate) extern "system" fn create_compute(
    _: This,
    desc: *const ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    hand_out(
        copy("compute", &desc.stage).into_iter().collect(),
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

/// Device method 0x1f0: the plain compute description plus console
/// extensions `(desc, extension count, extensions, iid, out)`.
/// shortcut: the extensions (console shader settings) are ignored, as is
/// the rest of the description.
pub(crate) extern "system" fn create_compute_x(
    this: This,
    desc: *const ComputeHead,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute(this, desc, iid, out)
}

/// What `DeserializeComputePipelineStateX` (device method 0x218) is handed:
/// the root signature, then the four FSPX entries of the program's `ACCC`
/// part, each as an address and a 64-bit size: pipeline registers (kind 0),
/// pipeline metadata (kind 1), the GFX10 code (kind 6, copied by the caller
/// into 256-byte-aligned graphics memory) and the program metadata
/// (kind 7). Read from the AMD upscaler's call
/// (`amd_fidelityfx_upscaler_xbox.dll`, file offset ~0x4ad9); the title
/// calls the method too (title+0x24800d5).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct DeserializeComputeDesc {
    root: usize,
    parts: [[u64; 2]; 4],
}
const _: () = assert!(size_of::<DeserializeComputeDesc>() == 0x48);

/// Largest part taken: GFX10 code beyond this is not a compute program.
const MOST_PART_BYTES: u64 = 16 << 20;

/// `len` bytes of title memory at `at`; `None` where a page is not there.
fn title_bytes(at: u64, len: u64) -> Option<Vec<u8>> {
    let mut bytes = vec![0u8; usize::try_from(len).ok()?];
    if len == 0 {
        return Some(bytes);
    }
    #[cfg(windows)]
    {
        crate::host::read_into(at as *const u8, &mut bytes).then_some(bytes)
    }
    #[cfg(not(windows))]
    {
        // SAFETY: the title passes `len` bytes at `at` (non-null, checked).
        unsafe { std::ptr::copy_nonoverlapping(at as *const u8, bytes.as_mut_ptr(), bytes.len()) };
        Some(bytes)
    }
}

/// Device method 0x218, `(desc, iid, out)`: a compute pipeline from the
/// parts of an `ACCC` container the caller took apart, put back together
/// as one ([`victory_shader::fspx_container`]) so that it takes the usual
/// path: shared container, translation on first use, host pipeline. The
/// root signature is not kept, as for the other compute pipelines.
///
/// `Err` with the reason, and nothing made, when the description does not
/// hold together (an address that is null or not there, a part too large,
/// code of another size than its metadata says); the caller then fails the
/// call as before.
///
/// With `make_now`, also `Err` unless the program translates and its host
/// pipeline is made, now, by a pipeline worker (waited for up to
/// [`DESERIALIZE_WAIT`]; never on the caller's thread, see
/// [`make::on_worker`]): the AMD upscaler falls back to its own
/// shaders when the call fails, and could not once it holds a pipeline
/// whose dispatches are all dropped (a black frame, 2026-11-26, with the
/// title's calls refused, so the upscaler's ones were the only ones made).
/// `Ok` carries the pipeline and a summary of the program for the log.
/// `accept` is asked with the program's shader hash first; `false` gives
/// an `Err` beginning with [`LEFT_OUT`] and nothing made.
pub(crate) fn deserialize_compute(
    desc: *const DeserializeComputeDesc,
    iid: *const Iid,
    out: *mut This,
    make_now: bool,
    accept: &dyn Fn(&str) -> bool,
) -> Result<(HRESULT, String), String> {
    if desc.is_null() {
        return Err("no description".into());
    }
    let words = title_bytes(desc as u64, size_of::<DeserializeComputeDesc>() as u64)
        .ok_or("the description is not readable")?;
    // SAFETY: as many bytes as the plain-data description.
    let d: DeserializeComputeDesc = unsafe { words.as_ptr().cast::<DeserializeComputeDesc>().read_unaligned() };
    const NAMES: [&str; 4] = ["registers", "pipeline metadata", "code", "program metadata"];
    let mut parts: [Vec<u8>; 4] = Default::default();
    for (i, &[at, len]) in d.parts.iter().enumerate() {
        // Only the pipeline metadata (a hash) may be left out.
        if (at == 0 || len == 0) && !(i == 1 && at == 0 && len == 0) {
            return Err(format!("no {}", NAMES[i]));
        }
        if len > MOST_PART_BYTES {
            return Err(format!("{} of {len:#x} bytes", NAMES[i]));
        }
        parts[i] = title_bytes(at, len).ok_or_else(|| format!("the {} at {at:#x} are not readable", NAMES[i]))?;
    }
    let [packet, pipeline_metadata, code, program_metadata] = &parts;
    let container = victory_shader::fspx_container(&victory_shader::FspxParts {
        packet,
        pipeline_metadata,
        code,
        program_metadata,
    })
    .map_err(|e| format!("the parts do not make a program: {e}"))?;
    let summary = fspx_summary(&container);
    let compute = shader("compute", &container);
    let summary = format!("shader {} {summary}", compute.hash);
    if !accept(&compute.hash) {
        return Err(format!("{LEFT_OUT}{summary}"));
    }
    #[cfg(windows)]
    if make_now && compute.translated().is_none() {
        // The translator's reason (translated again: `Shader::translated`
        // keeps only the outcome; this is the failing case alone).
        let why = translate(compute.container.bytes(), false).err().unwrap_or_default();
        return Err(format!("{summary}: does not translate: {why}"));
    }
    #[cfg(not(windows))]
    let _ = make_now;
    let hr = hand_out(
        vec![compute],
        #[cfg(windows)]
        None,
        iid,
        out,
    );
    #[cfg(windows)]
    if make_now && hr == crate::object::S_OK && !out.is_null() {
        // SAFETY: `hand_out` just wrote our pipeline there.
        let made = unsafe { *out };
        // On a pipeline worker, never here: the driver's compiler crashes on
        // some programs, and only a worker's crash is caught (the guard in
        // `make`); on the title's thread it ended the process.
        let outcome = (!made.is_null()).then(|| make::on_worker(&pipeline(made).host, DESERIALIZE_WAIT));
        if let Some(outcome @ (None | Some(false))) = outcome {
            release(made);
            // SAFETY: the title's out pointer, written above.
            unsafe { *out = std::ptr::null() };
            return Err(match outcome {
                None => format!("{summary}: no host pipeline within {DESERIALIZE_WAIT:?} (or no pipeline workers)"),
                _ => format!("{summary}: no host pipeline (refused, or the driver's compiler crashed on it)"),
            });
        }
    }
    Ok((hr, summary))
}

/// Device method 0x1c8, `(desc, iid, out)`: a graphics pipeline from the
/// parts the title took apart, the graphics counterpart of 0x218 (see
/// `victory_shader::native`'s graphics module for the layout). The
/// description: the root signature, the pipeline registers and the pipeline
/// metadata as (address, size), then one (code address, size, program
/// metadata address, size) record per stage slot from word 5: slot 0 the
/// pixel program (absent for depth-only pipelines), slot 1 the vertex
/// program. Each stage becomes a container of its own
/// ([`victory_shader::fspx_graphics`]) and takes the usual path: shared
/// container, translation on first use, host pipeline on a worker (made
/// early or at the first draw, never on the title's thread), with the
/// graphics state the registers give ([`host::GraphicsState::from_fspx`]).
///
/// `Err` with the reason, and nothing made, when the description does not
/// hold together or uses what is not read yet (a third stage slot, the
/// vertex program fetching otherwise than the module knows...); the caller
/// then fails the call as before. `accept` is asked with the pixel
/// program's shader hash (the vertex program's without one); `false` gives
/// an `Err` beginning with [`LEFT_OUT`]. With `make_now`, also `Err` unless
/// both stages translate and the host pipeline is made within
/// [`DESERIALIZE_WAIT`] on a worker.
#[cfg(windows)]
pub(crate) fn deserialize_graphics(
    desc: *const u8,
    iid: *const Iid,
    out: *mut This,
    make_now: bool,
    accept: &dyn Fn(&str) -> bool,
) -> Result<(HRESULT, String), String> {
    if desc.is_null() {
        return Err("no description".into());
    }
    // Words 0-16: up to the third stage slot's last word.
    let words = title_bytes(desc as u64, 8 * 17).ok_or("the description is not readable")?;
    let w = |i: usize| u64::from_le_bytes(words[8 * i..8 * i + 8].try_into().expect("8 bytes"));
    if (13..17).any(|i| w(i) != 0) {
        return Err("a third stage slot".into());
    }
    let part = |at: u64, len: u64, most: u64, name: &str| -> Result<Vec<u8>, String> {
        if at == 0 || len == 0 || len > most {
            return Err(format!("{name} at {at:#x} of {len:#x} bytes"));
        }
        title_bytes(at, len).ok_or_else(|| format!("the {name} at {at:#x} are not readable"))
    };
    let packet = part(w(1), w(2), 0x1000, "registers")?;
    let pipeline_metadata = part(w(3), w(4), 0x1_0000, "pipeline metadata")?;
    let stage = |slot: usize, name: &str| -> Result<Option<(Vec<u8>, Vec<u8>)>, String> {
        let at = 5 + 4 * slot;
        if (at..at + 4).all(|i| w(i) == 0) {
            return Ok(None);
        }
        Ok(Some((
            part(w(at), w(at + 1), MOST_PART_BYTES, &format!("{name} code"))?,
            part(w(at + 2), w(at + 3), 0x1_0000, &format!("{name} program metadata"))?,
        )))
    };
    let ps = stage(0, "pixel")?;
    let vs = stage(1, "vertex")?.ok_or("no vertex program")?;
    let g = victory_shader::fspx_graphics(&victory_shader::FspxGraphicsParts {
        packet: &packet,
        pipeline_metadata: &pipeline_metadata,
        vs: (&vs.0, &vs.1),
        ps: ps.as_ref().map(|(c, m)| (&c[..], &m[..])),
    })
    .map_err(|e| format!("the parts do not make a pipeline: {e}"))?;
    let graphics = host::GraphicsState::from_fspx(&g).map_err(|e| format!("graphics state: {e}"))?;
    let vertex = shader("vertex", &g.vs);
    let pixel = g.ps.as_deref().map(|c| shader("pixel", c));
    let summary = format!(
        "vertex {} ({} fetches), pixel {}, {} targets {:?}, depth {}",
        vertex.hash,
        g.inputs.len(),
        pixel.as_ref().map_or("-", |p| p.hash.as_str()),
        g.meta.targets.len(),
        g.meta.targets,
        g.meta.depth_format,
    );
    if !accept(pixel.as_ref().map_or(&vertex.hash, |p| &p.hash)) {
        return Err(format!("{LEFT_OUT}{summary}"));
    }
    let mut shaders = vec![vertex];
    shaders.extend(pixel);
    if make_now {
        for s in &shaders {
            if s.translated().is_none() {
                let why = translate(s.container.bytes(), s.masked).err().unwrap_or_default();
                return Err(format!("{summary}: the {} program does not translate: {why}", s.stage));
            }
        }
    }
    let hr = hand_out_shared(shaders, graphics, iid, out);
    if make_now && hr == crate::object::S_OK && !out.is_null() {
        // SAFETY: `hand_out` just wrote our pipeline there.
        let made = unsafe { *out };
        let outcome = (!made.is_null()).then(|| make::on_worker(&pipeline(made).host, DESERIALIZE_WAIT));
        if let Some(outcome @ (None | Some(false))) = outcome {
            release(made);
            // SAFETY: the title's out pointer, written above.
            unsafe { *out = std::ptr::null() };
            return Err(match outcome {
                None => format!("{summary}: no host pipeline within {DESERIALIZE_WAIT:?} (or no pipeline workers)"),
                _ => format!("{summary}: no host pipeline (refused, or the driver's compiler crashed on it)"),
            });
        }
    }
    Ok((hr, summary))
}

/// How an `Err` of [`deserialize_compute`] begins when `accept` turned the
/// program's hash down (a bisection filter, not a failure).
pub(crate) const LEFT_OUT: &str = "left out by the filter: ";

/// How long a deserialized pipeline's eager make waits for its worker
/// (below the title's 30 s watchdog).
#[cfg(windows)]
const DESERIALIZE_WAIT: std::time::Duration = std::time::Duration::from_secs(10);

/// For the log: a deserialized program's code size, wave size, VGPRs,
/// thread-group size and the resources it reads (kind, root type,
/// register, root slot, user-data dword, table offset).
fn fspx_summary(container: &[u8]) -> String {
    use victory_shader::{Container, FourCC, native::StageIo};
    let program = Container::parse(container)
        .ok()
        .and_then(|c| c.part(FourCC::ACCC).map(|p| p.data))
        .and_then(|part| victory_shader::native_programs(part).ok())
        .and_then(|mut p| p.pop());
    let Some(p) = program else {
        return "(does not parse back)".into();
    };
    let (threads, rsrc2, user_sgprs, lds) = match &p.io {
        StageIo::Cs(cs) => (
            format!("{}x{}x{}", cs.threads[0], cs.threads[1], cs.threads[2]),
            cs.rsrc2,
            cs.user_sgprs(),
            cs.lds_bytes(),
        ),
        _ => ("-".into(), 0, 0, 0),
    };
    // Where each root parameter arrives: root type, first user SGPR, SGPRs,
    // root slot.
    let params: Vec<String> = p
        .layout
        .iter()
        .map(|r| format!("{:?}@s{}x{}/slot {}", r.root, r.user_data, r.sgprs, r.slot))
        .collect();
    let resources: Vec<String> = p
        .used
        .iter()
        .map(|u| {
            format!(
                "{:?}/{:?} r{} slot {} ud {} off {}",
                u.kind, u.root, u.lower_bound, u.slot, u.user_data, u.table_offset_dwords
            )
        })
        .collect();
    format!(
        "code {:#x} B, wave{}, {} VGPRs, threads {threads}, rsrc2 {rsrc2:#x} ({user_sgprs} user SGPRs, \
         {lds} B LDS), {} root params [{}], resources [{}]",
        p.code.len(),
        if p.wave64 { 64 } else { 32 },
        p.vgprs,
        p.layout.len(),
        params.join("; "),
        resources.join("; ")
    )
}

/// A pipeline described as a stream: its size and the subobjects, each a
/// type then its data, padded to 8 bytes.
#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// A subobject type's size (type included), and the stage it is if it is a
/// shader. The console numbers amplification and mesh shaders 23 and 24
/// (PC: 24 and 25); its own types 25 to 29 (pixel shader options, depth
/// stencil options, graphics shader limits, tessellation parameters,
/// compute shader limits; sized from the GDK's gen9 header, data at +4)
/// are skipped: hardware hints, except the depth stencil options' back face
/// stencil masks and references, not taken yet. 100 to 102 (depth stencil
/// 2, rasterizer 1 and 2) have no sizes in the header.
/// `VICTORY_CONSOLE_SUBOBJECTS=0`: types from 25 on end the stream, as before.
// From ReVIctory 7cb177af3
fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    static CONSOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let console = *CONSOLE.get_or_init(|| std::env::var_os("VICTORY_CONSOLE_SUBOBJECTS").is_none_or(|v| v != "0"));
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        25 if console => Some((40, None)),
        26 | 29 if console => Some((32, None)),
        27 if console => Some((64, None)),
        28 if console => Some((16, None)),
        _ => None,
    }
}

/// Device method: a pipeline from a stream; the shaders are kept, and the
/// graphics state for the host pipeline.
pub(crate) extern "system" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    let mut shaders = Vec::new();
    #[cfg(windows)]
    let mut graphics = host::GraphicsState::default();
    let mut at = 0;
    while at + 8 <= desc.size {
        // SAFETY: inside the stream the title passes.
        let kind = unsafe { desc.stream.add(at).cast::<u32>().read_unaligned() };
        let Some((size, stage)) = subobject(kind) else {
            tracing::warn!(
                kind,
                at,
                "pipeline subobject of unknown size; the rest is ignored"
            );
            break;
        };
        if let Some(stage) = stage {
            // SAFETY: a shader subobject has its bytecode at +8, which the
            // title's stream does not promise to be aligned.
            // From ITzNomadic/VIctory 6fcbbe9b7 (#2301).
            let code = unsafe { desc.stream.add(at + 8).cast::<Bytecode>().read_unaligned() };
            shaders.extend(copy(stage, &code));
        }
        #[cfg(windows)]
        // SAFETY: a whole subobject of this kind lies at `at`.
        unsafe {
            graphics.read(kind, desc.stream.add(at))
        };
        at += size;
    }
    hand_out(
        shaders,
        #[cfg(windows)]
        Some(Box::new(graphics)),
        iid,
        out,
    )
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(PIPELINE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Pipeline>(this)
}

/// IUnknown 3, object 4, device child 1, pipeline 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

#[cfg(windows)]
pub(crate) mod host;
pub(crate) mod container;
#[cfg(windows)]
pub mod known;
#[cfg(windows)]
mod library;
#[cfg(windows)]
mod make;
#[cfg(windows)]
mod amd_leave_out;
// VICTORY_ROOT_STATIC (from OceanDrive 4a03cec).
#[cfg(windows)]
mod root_static;

/// A shader of the pipeline this thread builds is translated afresh (not
/// from the translations on disk): see [`make::compile_begins`].
#[cfg(windows)]
pub(crate) fn translation_begins() {
    make::compile_begins();
}
#[cfg(windows)]
pub(crate) mod ray_tracing;

/// Lets the pipeline library's mapped file go from memory when no pipeline
/// has loaded for a while (`library::trim`); called by the host's sweep.
#[cfg(windows)]
pub(crate) fn trim_library() {
    library::trim();
}

/// The pipeline library's part of the report when the host device is
/// removed (`library::removal_note`).
#[cfg(windows)]
pub(crate) fn library_removal_note() -> String {
    library::removal_note()
}

/// Keeps compiled host pipelines, and the list of title pipelines to start
/// early, in `dir` (a folder of the cache) across runs.
#[cfg(windows)]
pub fn use_pipeline_cache(dir: std::path::PathBuf) {
    // `VICTORY_SHADER_SPILL=1`: the containers' file beside it.
    container::set_folder(dir.with_file_name("containers"));
    library::use_pipeline_cache(dir);
}

/// Saves the pipeline cache now if anything was added (at the end of a run).
#[cfg(windows)]
pub fn save_pipeline_cache() {
    library::save(true);
    known::flush();
}

#[cfg(test)]
mod tests {
    /// The console's own subobjects (type then 4-byte aligned data, padded
    /// to 8) are stepped over instead of ending the stream.
    // From ReVIctory 7cb177af3
    #[test]
    fn console_subobjects_have_sizes() {
        for (kind, size) in [(25, 40), (26, 32), (27, 64), (28, 16), (29, 32)] {
            assert_eq!(super::subobject(kind), Some((size, None)), "type {kind}");
        }
        assert_eq!(super::subobject(100), None);
    }

    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    fn skip_hashes_accepts_full_hashes_only() {
        assert!(super::parse_skip_hashes(" , ").is_empty());
        assert_eq!(
            super::parse_skip_hashes(" 0123456789ABCDEF, 0123456789abcde, xyz, 0011223344556677,"),
            ["0123456789abcdef", "0011223344556677"]
        );
    }

    use super::*;
    use crate::object::{S_OK, slot};

    fn shaders(p: This) -> Vec<(&'static str, Vec<u8>)> {
        pipeline(p)
            .shaders
            .iter()
            .map(|s| (s.stage, s.container.bytes().to_vec()))
            .collect()
    }

    #[test]
    fn pipelines_keep_their_shaders() {
        let (vs, ps) = ([1u8, 2, 3], [4u8; 5]);
        let none = || Bytecode {
            code: std::ptr::null(),
            size: 0,
        };
        let desc = GraphicsHead {
            root: std::ptr::null(),
            stages: [
                Bytecode {
                    code: vs.as_ptr(),
                    size: vs.len(),
                },
                Bytecode {
                    code: ps.as_ptr(),
                    size: ps.len(),
                },
                none(),
                none(),
                none(),
            ],
        };
        let mut p = std::ptr::null();
        assert_eq!(
            create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        assert_eq!(
            shaders(p),
            [("vertex", vs.to_vec()), ("pixel", ps.to_vec())]
        );
        // A second pipeline with the same pixel shader shares its container.
        let mut q = std::ptr::null();
        create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut q);
        assert!(Arc::ptr_eq(
            &pipeline(p).shaders[1],
            &pipeline(q).shaders[1]
        ));
        assert_eq!(slot::<extern "system" fn(This) -> u32>(p, 0x10)(p), 0);
    }

    /// A compute pipeline from its `ACCC` parts (device method 0x218): the
    /// container put back together parses to the program; a description
    /// that does not hold together makes nothing.
    #[test]
    fn deserialized_compute_pipelines_are_put_back_together() {
        let mut packet = [0u8; 0x1c];
        packet[0x0c..0x12].copy_from_slice(&[8, 0, 8, 0, 1, 0]);
        let code = [0u8; 8];
        let mut meta = Vec::new();
        meta.extend(0x403u32.to_le_bytes());
        meta.extend(0x24u32.to_le_bytes());
        meta.extend(2u32.to_le_bytes());
        meta.extend(0u64.to_le_bytes());
        meta.extend([0x40, 0, 0, 0]);
        let mut end = [0u8; 32];
        end[0] = 0x43;
        meta.extend(end);
        let hash = [7u8; 16];
        let part = |b: &[u8]| [b.as_ptr() as u64, b.len() as u64];
        let desc = DeserializeComputeDesc {
            root: 0,
            parts: [part(&packet), part(&hash), part(&code), part(&meta)],
        };
        let mut p = std::ptr::null();
        assert_eq!(deserialize_compute(&desc, &PIPELINE_IIDS[0], &mut p, false, &|_| true).map(|r| r.0), Ok(S_OK));
        let [(stage, container)] = shaders(p).try_into().unwrap();
        assert_eq!(stage, "compute");
        let c = victory_shader::Container::parse(&container).unwrap();
        let accc = c.part(victory_shader::FourCC::ACCC).unwrap();
        let [program] = victory_shader::native_programs(accc.data).unwrap().try_into().unwrap();
        assert_eq!(program.stage, victory_shader::HwStage::Cs);
        assert_eq!(program.code, code);

        // Code of another size than its metadata says; a part left out; a
        // part too large; no description.
        let mut bad = desc;
        bad.parts[2] = part(&[0u8; 12]);
        let mut none = std::ptr::null();
        assert!(deserialize_compute(&bad, &PIPELINE_IIDS[0], &mut none, false, &|_| true).is_err());
        bad = desc;
        bad.parts[3] = [0, 0];
        assert!(deserialize_compute(&bad, &PIPELINE_IIDS[0], &mut none, false, &|_| true).is_err());
        bad = desc;
        bad.parts[0][1] = MOST_PART_BYTES + 1;
        assert!(deserialize_compute(&bad, &PIPELINE_IIDS[0], &mut none, false, &|_| true).is_err());
        assert!(deserialize_compute(std::ptr::null(), &PIPELINE_IIDS[0], &mut none, false, &|_| true).is_err());
        assert!(none.is_null());
        // The pipeline metadata may be left out.
        bad = desc;
        bad.parts[1] = [0, 0];
        assert_eq!(deserialize_compute(&bad, &PIPELINE_IIDS[0], &mut none, false, &|_| true).map(|r| r.0), Ok(S_OK));
        assert!(!none.is_null());
        // A program the filter turns down: nothing made, the reason marked.
        let mut left = std::ptr::null();
        let err = deserialize_compute(&desc, &PIPELINE_IIDS[0], &mut left, false, &|_| false).unwrap_err();
        assert!(err.starts_with(LEFT_OUT), "{err}");
        assert!(left.is_null());
    }

    /// The stream layout the title builds (title+0x86f090): root
    /// signature, five shader slots (the first a mesh shader), blend, sample
    /// mask, rasterizer, depth-stencil 1, sample description, input layout,
    /// topology, render target and depth formats: 0x2b0 bytes.
    #[test]
    fn streams_yield_their_shaders() {
        let (ms, ps) = ([9u8; 7], [4u8; 5]);
        let mut stream = vec![0u8; 0x2b0];
        let mut put = |at: usize, v: u64| stream[at..at + 8].copy_from_slice(&v.to_le_bytes());
        for (at, kind) in [
            (0x10, 24),
            (0x28, 2),
            (0x40, 3),
            (0x58, 4),
            (0x70, 5),
            (0x88, 8),
            (0x1d8, 9),
            (0x1e0, 10),
            (0x210, 21),
            (0x250, 17),
            (0x260, 12),
            (0x278, 14),
            (0x280, 15),
            (0x2a8, 16),
        ] {
            put(at, kind);
        }
        put(0x18, ms.as_ptr() as u64);
        put(0x20, ms.len() as u64);
        put(0x30, ps.as_ptr() as u64);
        put(0x38, ps.len() as u64);
        // Topology type 3 (triangles), one render target of format 28.
        put(0x278, 14 | 3 << 32);
        put(0x280, 15 | 28 << 32);
        put(0x2a0, 1 << 32);
        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut p = std::ptr::null();
        let hr = create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p);
        assert_eq!(hr, S_OK);
        assert_eq!(shaders(p), [("mesh", ms.to_vec()), ("pixel", ps.to_vec())]);
        #[cfg(windows)]
        {
            let g = pipeline(p).host.graphics.as_deref().unwrap();
            assert_eq!(g.topology.0, 3);
            assert_eq!(
                (g.targets.NumRenderTargets, g.targets.RTFormats[0].0),
                (1, 28)
            );
        }
    }
}

#[cfg(all(test, windows))]
mod dxil_drop_tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicU64};

    fn slot(code: Vec<u8>, used_ms: u64) -> DxilSlot {
        DxilSlot {
            print: *blake3::hash(&code).as_bytes(),
            held: Mutex::new(Some(Arc::new(code))),
            used_ms: AtomicU64::new(used_ms),
            pinned: AtomicBool::new(false),
        }
    }

    /// Host code goes only once unused since the bound, held by nobody else,
    /// and not pinned.
    #[test]
    fn host_code_goes_only_when_idle_and_unheld() {
        let s = slot(vec![5; 1000], 100);
        // Used after the bound: kept.
        assert_eq!(s.drop_if_idle(50), 0);
        // Held by a pipeline being made: kept.
        let held = s.held.lock().unwrap().clone().unwrap();
        assert_eq!(s.drop_if_idle(200), 0);
        drop(held);
        // Pinned: kept.
        s.pinned.store(true, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(s.drop_if_idle(200), 0);
        s.pinned.store(false, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(s.drop_if_idle(200), 1000);
        assert!(s.held.lock().unwrap().is_none());
        // Gone already: nothing more.
        assert_eq!(s.drop_if_idle(200), 0);
    }

    /// Code held apart reads as the bytes it holds.
    #[test]
    fn held_code_derefs_to_its_bytes() {
        let code = Arc::new(vec![1u8, 2, 3]);
        assert_eq!(&*Dxil::Held(code), &[1, 2, 3]);
        assert_eq!(&*Dxil::Kept(&[4, 5]), &[4, 5]);
    }
}

/// Which stores [`stores_in_bound_views`] takes as declared at a bind
/// (`VICTORY_INDIRECT_BATCH=4`). From ProjectLeonida/mandy 6b4a4fe612.
#[cfg(all(test, windows))]
mod bound_tests {
    use victory_shader::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};

    fn used(kind: ResourceType, root: RootType, at: u32) -> UsedResource {
        UsedResource { kind, root, table_offset_dwords: at, lower_bound: 0, stride: 4, dwords: 4, user_data: 4, slot: 1 }
    }

    /// A compute program: constants in s[0:3], the second parameter (`root`)
    /// from s4, `code` and an end.
    fn program(root: RootType, used: Vec<UsedResource>, code: &[u32]) -> NativeProgram {
        let param = |root, user_data, sgprs, slot| RootParam { root, table_offset_dwords: 0, sgprs, base_register: 0, user_data, slot };
        let words: Vec<u32> = code.iter().copied().chain([0xBF81_0000]).collect(); // s_endpgm
        NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 22,
            layout: vec![param(RootType::Constants, 0, 4, 0), param(root, 4, if root == RootType::Table { 1 } else { 2 }, 1)],
            used,
            io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [32, 1, 1] }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        }
    }

    /// v[13:16] stored at 16 bytes a thread through the descriptor loaded
    /// from the table at byte `at` (with s0 added: `computed`).
    fn table_store(at: u32, computed: bool) -> Vec<u32> {
        let soffset = if computed { 0 } else { 0x7D << 25 };
        vec![
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0302,
            soffset | at, // s_load_dwordx4 s[12:15], s[4:5], at (+ s0)
            0x342A_0084,  // v_lshlrev_b32 v21, 4, v0
            0xE078_1000,
            0x8003_0D15, // buffer_store_dwordx4 v[13:16], v21, s[12:15], 0 offen
        ]
    }

    /// The same through a descriptor built around the root view in s[4:5].
    const ROOT_STORE: [u32; 6] = [
        0xBE86_03C1, // s_mov_b32 s6, -1
        0xBE87_03FF,
        0x0002_7FAC, // s_mov_b32 s7, 0x27fac
        0x342A_0084, // v_lshlrev_b32 v21, 4, v0
        0xE078_1000,
        0x8001_0D15, // buffer_store_dwordx4 v[13:16], v21, s[4:7], 0 offen
    ];

    #[test]
    fn stores_through_bound_views_are_told_from_the_others() {
        use ResourceType::{Srv, Uav};
        use RootType::{Descriptor, Table};
        let yes = |p: NativeProgram| super::stores_in_bound_views(&p);
        // Descriptor 1 of the table, the first of an entry of unordered access: declared at every bind.
        assert!(yes(program(Table, vec![used(Srv, Table, 0), used(Uav, Table, 8)], &table_store(0x20, false))));
        // The same entry named as read only: the bind declares nothing for it.
        assert!(!yes(program(Table, vec![used(Srv, Table, 0), used(Srv, Table, 8)], &table_store(0x20, false))));
        // Descriptor 2, inside a range that names only its first (1): not gone through.
        assert!(!yes(program(Table, vec![used(Uav, Table, 8)], &table_store(0x40, false))));
        // At an offset the program computes: any of the table's.
        assert!(!yes(program(Table, vec![used(Uav, Table, 8)], &table_store(0x20, true))));
        // Through a root view of unordered access: declared to the end of its copy.
        assert!(yes(program(Descriptor, vec![used(Uav, Descriptor, 0)], &ROOT_STORE)));
        assert!(!yes(program(Descriptor, vec![used(Srv, Descriptor, 0)], &ROOT_STORE)));
        // A program that stores nothing.
        assert!(yes(program(Table, vec![used(Uav, Table, 8)], &[0x342A_0084])));
        // Code that does not decode.
        assert!(!yes(program(Table, vec![used(Uav, Table, 8)], &[0xFFFF_FFFF])));
        // Of a shader's programs, the one that stores must be the one the host binds by.
        let bound = program(Table, vec![used(Srv, Table, 0), used(Uav, Table, 8)], &table_store(0x20, false));
        assert!(super::bound_programs(std::slice::from_ref(&bound)));
        assert!(!super::bound_programs(&[]));
        let mut ps = bound.clone();
        ps.stage = HwStage::Ps;
        assert!(!super::bound_programs(&[bound.clone(), ps]), "a second storing program the host does not bind by");
    }
}
