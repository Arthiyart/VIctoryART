//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content, by the translator's
//! version ([`victory_shader::TRANSLATOR_VERSION`]) and by its settings.
//! A rebuild that leaves the version keeps every translation: the store
//! grows by the shaders a change made translate, not by a whole new set
//! each build (16 GB of sets of earlier builds had piled up when the key
//! was the translator's source). Entries go through `victory-pipeline`'s
//! content-addressed cache, which writes them atomically; an entry that
//! does not read back is translated again.
//!
//! Each entry also names the build of the translator that made it (the
//! BLAKE3 of its sources, `build.rs`). One of an earlier build is served
//! as it is, and counted; `victory shaders` ([`precompile`]) translates it
//! again, keeps the new one and says how many came out different (then
//! the version should have been bumped). `VICTORY_SHADER_FRESH=1` does the
//! same in a run; `VICTORY_SHADER_KEY=source` keys by the translator's
//! source as before (a separate set for each build).
//!
//! The entry is our own encoding of [`HostShader`]: a field added to it
//! must be added to `encode` and `decode` too, and [`FORMAT`] bumped.

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// The encoding of entries ([`encode`]), part of the key.
const FORMAT: u32 = 2;

use victory_pipeline::{Cache, Converter};
use victory_shader::emit::{HostShader, StaticSampler, UserData};
use victory_shader::resource::RootIndexedView;
use victory_shader::{HwStage, RootType};

static CACHE: OnceLock<Cache> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
/// Hits on entries an earlier build of the translator made (served as they
/// are, or when refreshing translated again); of those translated again,
/// how many came out different.
static STALE: AtomicU64 = AtomicU64::new(0);
static REFRESHED: AtomicU64 = AtomicU64::new(0);
static CHANGED: AtomicU64 = AtomicU64::new(0);

/// The build of the translator (the BLAKE3 of its sources, `build.rs`).
const SOURCE: &str = env!("VICTORY_TRANSLATOR");

/// How cached translations are keyed (`VICTORY_SHADER_KEY`).
fn keyed_by_source() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SHADER_KEY").is_ok_and(|v| v == "source"))
}

/// Whether a run translates entries of an earlier build again
/// (`VICTORY_SHADER_FRESH=1`; [`precompile`] always does).
fn refresh_in_runs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHADER_FRESH").is_some_and(|v| v == "1"))
}

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    match Cache::open(dir) {
        Ok(cache) => {
            let _ = CACHE.set(cache);
        }
        Err(e) => tracing::warn!(error = %e, "no shader cache"),
    }
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// Since the start: entries of an earlier build of the translator met,
/// those of them translated again, and those that came out different.
pub fn stale_counts() -> (u64, u64, u64) {
    (STALE.load(Ordering::Relaxed), REFRESHED.load(Ordering::Relaxed), CHANGED.load(Ordering::Relaxed))
}

/// What identifies a translation beside its container: the translator's
/// version (or with `VICTORY_SHADER_KEY=source` its sources), the form of
/// entries, the settings it runs with, and what it was told of the host.
/// Not our executable: a rebuild of anything else used to translate every
/// shader again.
fn build() -> [u8; 32] {
    // The view heap's null slot differs by host GPU: a translation cached
    // without the clamp must not be served (`host_settings` below).
    crate::descriptor::host::probe_view_limit();
    static FIXED: OnceLock<Vec<u8>> = OnceLock::new();
    let fixed = FIXED.get_or_init(|| {
        // How a run's log names a container, for `VICTORY_HEAP_NONUNIFORM`.
        victory_shader::emit::set_container_hasher(container_name);
        let limit = victory_shader::emit::loop_limit();
        if limit != victory_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::warn!(
                limit,
                "VICTORY_SHADER_LOOP_LIMIT: translated loops stop sooner"
            );
        }
        let mut bytes = if keyed_by_source() {
            SOURCE.as_bytes().to_vec()
        } else {
            format!("version {}", victory_shader::TRANSLATOR_VERSION).into_bytes()
        };
        bytes.extend_from_slice(&FORMAT.to_le_bytes());
        bytes.extend_from_slice(&limit.to_le_bytes());
        // Which group barriers wait is part of the translation too.
        bytes.push(victory_shader::emit::group_sync());
        // So are the switches that pick the form of a wave64 program:
        // without them here a run with `VICTORY_WAVE_WIDE=0` was
        // served the translations an earlier run of the same
        // executable had cached with the switch unset.
        for name in [
            "VICTORY_WAVE_WIDE",
            "VICTORY_WAVE_DEEP_SKIPS",
            "VICTORY_WAVE_OWN_BITS",
            "VICTORY_WAVE_LOCAL",
            "VICTORY_LDS_FLAGS",
            "VICTORY_F16_NEAREST",
            "VICTORY_HELPER_OWN",
            "VICTORY_FIRSTLANE_OWN",
            "VICTORY_FIRST_HALF",
            "VICTORY_STRICT_JOINS",
            "VICTORY_MESH_OUTPUT_STRICT",
            "VICTORY_BVH_FENCES",
            "VICTORY_BVH_BOUNDS",
            // Comparison samplers' reduction (Vice-Tay 037c531).
            "VICTORY_CMP_REDUCTION",
            // Inactive-lane EXEC rules of DPP and ds_swizzle, and the divergent
            // pixel quad refusal (ScarlettPort ae74ee5f4).
            "VICTORY_DPP_EXEC",
            "VICTORY_QUAD_DIVERGENT_REFUSE",
            // Divergent pixel quad reads guarded (VIctory-NVIDIA c4cc5453d).
            "VICTORY_QUAD_GUARD",
            // Where a program's constant table starts (brunofgmag 179497950).
            "VICTORY_CODE_TABLE_AFTER",
            // Lane provenance in whole-wave sections (73N1X 6bb83a7f9).
            "VICTORY_LANE_PROVENANCE",
            // Whole loops a per-lane branch splits (voidopcode/vilocity c8c9e804e).
            "VICTORY_LOOP_LANES",
            // Interpolation pairs' rewritten first halves (voidopcode/vilocity cc50d058c).
            "VICTORY_PAIR_REWRITE_UNREAD",
            // First-lane reads within a DispatchX count (fxceless 1320dfd74).
            "VICTORY_FIRSTLANE_COUNTED",
            // The ray node test's inactive rays and grown boxes (XCL f9fd4bfbc).
            "VICTORY_BVH_INACTIVE",
            "VICTORY_BVH_GROW",
            // A NaN colour written as it is by the HDR clamp (tshadofr/Leila aa1c8154b).
            "VICTORY_HDR_NAN_AS_IS",
            // Legacy multiply-add as RDNA 2 runs it, a null view's size (tshadofr/Leila aa1c8154b).
            "VICTORY_LEGACY_MAD",
            "VICTORY_NULL_VIEW_SIZE",
            // 64-bit integer compares on their dwords (ITzNomadic/VIctory cc7ec2a53).
            "VICTORY_I64_CMP_DWORDS",
            // Dword accesses drop the two low address bits (trustno1-coder/VIctory-NVIDIA 844200e93b).
            "VICTORY_VMEM_ALIGN4",
            // Constant-trip loops past the stage cap (trustno1-coder/VIctory-NVIDIA 1d5362804a).
            "VICTORY_LOOP_TRIPS",
            // Packed words stored as integers (trustno1-coder/VIctory-NVIDIA 033c372cbb).
            "VICTORY_PACKED_STORE",
            // Shadow rays occluded under VICTORY_BVH_MISS (trustno1-coder/VIctory-NVIDIA 8e53c2c512).
            "VICTORY_SHADOW_RAYS_LIT",
            // Our RDNA translator round (version 15): M0-relative VGPR access in a
            // window, no pixel quad guard past alike branches, reciprocals as `arcp`
            // divisions.
            "VICTORY_MOVREL_WINDOW",
            "VICTORY_QUAD_GUARD_UNIFORM",
            "VICTORY_RCP_ARCP",
            // Mesh programs' output counts as they request them
            // (tyr0nsur/Darner b7e8f43e2b, via iceboerg00/larp-amd 91a0ffeaec).
            "VICTORY_MESH_COUNTS",
            // Heap handles for AMD's compiler and `v_mad_u64_u32`'s carry on its dwords
            // (ReTerryDavis/ReVIctory 087d7d9, ggwp/Darner f2fca56f and 99cf2274,
            // Vect/veccnf 03e1d3b); what their host defaults decide is keyed below.
            "VICTORY_HEAP_FIRST_LANE",
            "VICTORY_HEAP_NONUNIFORM",
            "VICTORY_SIZE_HANDLE_APART",
            "VICTORY_MAD64_DWORDS",
            // Round 22: a wave32 program's lane number in the console wave
            // (ReTerryDavis/ReVIctory 2fa8ca4), compute in waves of 32 on a
            // 64-lane host (redoskance/victory-linux-gentoo 3e59e60), biased
            // raw twin offsets clamped (TrustNo1/Darner c559a49).
            "VICTORY_MBCNT_WAVE32",
            "VICTORY_CS_PREFER32",
            "VICTORY_TWIN_BIAS_CLAMP",
        ] {
            bytes.extend_from_slice(name.as_bytes());
            bytes.push(b'=');
            if let Some(value) = std::env::var_os(name) {
                bytes.extend_from_slice(value.as_encoded_bytes());
            }
            bytes.push(0);
        }
        // And which clean-up passes ran over the translated code.
        bytes.extend_from_slice(&victory_shader::emit::shader_opt().to_le_bytes());
        // Renderer port 5 (`VICTORY_PORT_CBV=1`): constant buffers read as raw
        // bytes. Only when on, so the translations cached without it keep
        // their key.
        if victory_shader::emit::constants_raw() {
            bytes.extend_from_slice(b"VICTORY_PORT_CBV=1");
        }
        // `VICTORY_BVH_MISS=1` and `VICTORY_NAN_SCRUB=1` (from
        // rorodev6/victory-nvidia-megafork 24a479d3 and 77e13a97, which name
        // them in the list above): here only when on, as the translator reads
        // them, so the translations cached without them keep their key.
        // Our leaner checks (LDS fence once, LDS bounds once, lean DPP,
        // dynamic-only alignment) the same way: each acts only at `1`. So is
        // `VICTORY_MOVREL_ARRAY=1` (relative VGPR moves through an array).
        for name in [
            "VICTORY_BVH_MISS",
            "VICTORY_NAN_SCRUB",
            "VICTORY_LDS_FENCE_ONCE",
            "VICTORY_LDS_BOUNDS_ONCE",
            "VICTORY_DPP_LEAN",
            "VICTORY_ALIGN_DYNAMIC",
            "VICTORY_MOVREL_ARRAY",
            // A loop's limit leaves by its own exit, empty edge blocks left out
            // (gamingwithhomie/larp ca64b8f), loops the program ends keep no count
            // (BosequiousBohai/Native-Runtime-AMD e23dbdf + bfc7303).
            "VICTORY_LOOP_EXIT",
            "VICTORY_JOIN_EDGES",
            "VICTORY_BOUNDED_LOOPS",
            // Native bit field extracts (VictoryX-dev/VictoryX 48b8b2d), normalized fields
            // and class tests (lobomfz/VIctory-xmem a50ebfb), point samples moved
            // (Layne/larp 9ffcb88 + f5517fb).
            "VICTORY_NATIVE_BFE",
            "VICTORY_NORM_FMA",
            "VICTORY_POINT_ROUND",
        ] {
            if std::env::var_os(name).is_some_and(|v| v == "1") {
                bytes.extend_from_slice(name.as_bytes());
                bytes.extend_from_slice(b"=1");
                bytes.push(0);
            }
        }
        // The host's own ray tracing (edsuuu/VI-BR-PORT eb7978fa1): which
        // walks become host ray queries (`VICTORY_RT_QUERY`), which acts only
        // with `VICTORY_BVH_BUILDER=1` and `VICTORY_DXR_NATIVE`, and not with
        // `VICTORY_RT_MISS=1`. Only when `VICTORY_RT_QUERY` is set, so the
        // translations cached without it keep their key.
        if std::env::var_os("VICTORY_RT_QUERY").is_some() {
            for name in ["VICTORY_RT_QUERY", "VICTORY_DXR_NATIVE", "VICTORY_BVH_BUILDER", "VICTORY_RT_MISS"] {
                bytes.extend_from_slice(name.as_bytes());
                bytes.push(b'=');
                if let Some(value) = std::env::var_os(name) {
                    bytes.extend_from_slice(value.as_encoded_bytes());
                }
                bytes.push(0);
            }
        }
        // The shadow-ray programs' node tests answered by the host's hardware
        // query (`VICTORY_HW_RT_LIFT=shadows`, From readmet3xt-lab/foxhound
        // 9280e07e2b), which acts only with `VICTORY_BVH_BUILDER=1` and
        // `VICTORY_DXR_NATIVE`, and not with `VICTORY_RT_MISS=1`. Only when
        // set, so the translations cached without it keep their key.
        if std::env::var_os("VICTORY_HW_RT_LIFT").is_some() {
            for name in ["VICTORY_HW_RT_LIFT", "VICTORY_DXR_NATIVE", "VICTORY_BVH_BUILDER", "VICTORY_RT_MISS"] {
                bytes.extend_from_slice(b"lift:");
                bytes.extend_from_slice(name.as_bytes());
                bytes.push(b'=');
                if let Some(value) = std::env::var_os(name) {
                    bytes.extend_from_slice(value.as_encoded_bytes());
                }
                bytes.push(0);
            }
        }
        // Instance and procedural nodes answered as before (trustno1-coder/
        // VIctory-NVIDIA a26579867's switch): only when off, so the caches
        // made with it keep their key.
        if !victory_shader::emit::bvh_node_ones() {
            bytes.extend_from_slice(b"VICTORY_BVH_NODE_ONES=0\0");
        }
        // From trustno1-coder/VIctory-NVIDIA 142092768: `VICTORY_BVH_MISS` is
        // keyed above by its value, but whether rays miss every node is that
        // and the title's builder being off
        // (`victory_shader::emit::bvh_miss`). Under one key a run with the
        // builder (ray tracing on) was served the translations of runs
        // without it (every ray missing structures that were built), and the
        // other way round. Keyed only where the switch is set: the caches of
        // runs without it keep their key.
        if std::env::var_os("VICTORY_BVH_MISS").is_some_and(|v| v == "1") {
            bytes.extend_from_slice(if victory_shader::emit::bvh_miss() {
                b"rays miss every node\0".as_slice()
            } else {
                b"rays walk: the builder runs\0"
            });
        }
        // The ray-tracing forms (From ReTerryDavis/ReVIctory d6b7c52d4,
        // 925ac0a32): with the structure builder only, so a run without it
        // keeps its key.
        if let Some(key) = victory_shader::emit::rt_translation_key() {
            bytes.extend_from_slice(key.as_bytes());
            bytes.push(0);
        }
        // From Whiplash-AMD 2026.11.30 (whiplash-amd-source.zip): the
        // ray-tracing translation switches, each only when it acts (set, and
        // the builder on), so caches made without them keep their key.
        let walks = victory_shader::emit::walk_limit();
        if walks != victory_shader::emit::DEFAULT_WALK_LIMIT {
            bytes.extend_from_slice(b"walks");
            bytes.extend_from_slice(&walks.to_le_bytes());
        }
        if victory_shader::ir::clone_bound() {
            bytes.extend_from_slice(b"clone-bound");
        }
        if victory_shader::emit::memory_waterfall() {
            bytes.extend_from_slice(b"waterfall");
        }
        if victory_shader::emit::rt_nan_keep() {
            bytes.extend_from_slice(b"nan keep");
        }
        // From fxceless/victory-fork f299fba1a0: `VICTORY_MEMORY_NEAR=1`;
        // and the walk counter, `VICTORY_RT_COUNT=1`. Each only when it acts.
        if victory_shader::emit::memory_near() {
            bytes.extend_from_slice(b"memory near");
        }
        // Looks shared with the waterfall (`VICTORY_MEMORY_NEAR_WATERFALL=1`),
        // only when it acts.
        if victory_shader::emit::memory_near_waterfall() {
            bytes.extend_from_slice(b"memory near waterfall");
        }
        // Legacy products written plain or with the addend unflushed
        // (`VICTORY_MUL_LEGACY=plain|safe`), only when it acts.
        match victory_shader::emit::mul_legacy_mode() {
            victory_shader::emit::MulLegacy::Exact => {}
            victory_shader::emit::MulLegacy::Safe => bytes.extend_from_slice(b"mul legacy safe"),
            victory_shader::emit::MulLegacy::Plain => bytes.extend_from_slice(b"mul legacy plain"),
        }
        if victory_shader::emit::rt_count() {
            // "deep": the counter also takes the deepest walk and the deep ones.
            bytes.extend_from_slice(b"walks counted deep");
        }
        // From trustno1-coder/VIctory-NVIDIA #3067 and #3063, via
        // ByBogdy/victory-bogdy 34399c776c: inverted boxes missed
        // (`VICTORY_BVH_INVERTED_MISS=1`) and the builder's views coherent
        // only where it asks (`VICTORY_BVH_COHERENT_GLC=1`). Each only when
        // on, so caches made without them keep their key.
        if victory_shader::bvh::inverted_miss() {
            tracing::info!("VICTORY_BVH_INVERTED_MISS=1: the node test misses inverted boxes");
            bytes.extend_from_slice(b"VICTORY_BVH_INVERTED_MISS=1\0");
        }
        if victory_shader::emit::builder_coherent_glc() {
            tracing::info!(
                "VICTORY_BVH_COHERENT_GLC=1: the structure builder's memory views are coherent only where it asks"
            );
            bytes.extend_from_slice(b"VICTORY_BVH_COHERENT_GLC=1\0");
        }
        // (Programs with loop limits of their own are keyed apart:
        // [`limited`].)
        if !program_loop_limits().is_empty() {
            tracing::info!(
                programs = ?program_loop_limits(),
                "VICTORY_SHADER_LOOP_LIMIT_OF: these programs' loops stop sooner"
            );
        }
        bytes
    });
    let mut hash = blake3::Hasher::new();
    hash.update(fixed);
    for value in victory_shader::emit::host_settings() {
        hash.update(&value.to_le_bytes());
    }
    // The heap handles' host defaults (first lane, named programs) as they
    // came out: nothing where none acts.
    hash.update(&victory_shader::emit::heap_key());
    *hash.finalize().as_bytes()
}

/// The 16 hex digits a run's log names `container` by, as a number: the
/// first 8 bytes of its BLAKE3 hash, big-endian.
fn container_name(container: &[u8]) -> u64 {
    let hash = blake3::hash(container);
    let mut first = [0; 8];
    first.copy_from_slice(&hash.as_bytes()[..8]);
    u64::from_be_bytes(first)
}

/// [`build`] for a container with these console `programs`. A pixel program
/// whose console code tests depth before it runs is translated with the
/// host's early depth-stencil test (`victory_shader::emit::early_depth`, on
/// unless `VICTORY_EARLY_DEPTH=0`): while that is on, such a container has a
/// key of its own, so that the translation cached before the switch existed
/// (the late test) is not served for it, and is still there for
/// `VICTORY_EARLY_DEPTH=0`. Every other container keeps its key: a first run
/// translates the pixel programs concerned again, not every shader.
fn build_for(programs: &[victory_shader::NativeProgram]) -> [u8; 32] {
    early_key(
        build(),
        victory_shader::emit::early_depth() && victory_shader::emit::early_depth_asked(programs),
    )
}

/// `build`, or with `early` the key of a translation with the early
/// depth-stencil test ([`build_for`]).
fn early_key(build: [u8; 32], early: bool) -> [u8; 32] {
    if !early {
        return build;
    }
    let mut hash = blake3::Hasher::new();
    hash.update(&build);
    hash.update(b"VICTORY_EARLY_DEPTH=1");
    // (`VICTORY_EARLY_DEPTH=views`: a key of its own again, since the
    // programs among these that write no views take the late test.)
    if victory_shader::emit::early_depth_views_only() {
        hash.update(b"views");
    }
    *hash.finalize().as_bytes()
}

/// Loop limits of single programs (`VICTORY_SHADER_LOOP_LIMIT_OF=<hash>:<limit>,...`):
/// the 16 hex digits a run's log names a shader by (the start of the BLAKE3
/// hash of its container), and the limit of that program's loops in place of
/// its stage's. From trustno1-coder/VIctory-NVIDIA #3063, via
/// ByBogdy/victory-bogdy 34399c776c: the title's structure rehydration
/// programs (`caa78b8ca62bc3d6` Box16Rehydration, `28918b7150a7aad5`
/// Box32Rehydration) go round a node's children as many times as the top
/// byte of its header says, and the lanes past a structure's last node read
/// that byte from whatever lies after it, up to 255 times; a real node has at
/// most 4 children, their other loops at most 24 rounds. Upstream's recorded
/// loading frame: the two programs 200 ms -> 32 ms with a limit of 32, the
/// same picture. Unset: no program has a limit of its own (as before).
fn program_loop_limits() -> &'static [(String, u32)] {
    static LIMITS: OnceLock<Vec<(String, u32)>> = OnceLock::new();
    LIMITS.get_or_init(|| parse_program_loop_limits(std::env::var("VICTORY_SHADER_LOOP_LIMIT_OF").ok().as_deref()))
}

/// `VICTORY_SHADER_LOOP_LIMIT_OF`'s value: entries that are not a hash of 16
/// hex digits and a limit (decimal or `0x` hex) of at least 1 are left out.
fn parse_program_loop_limits(value: Option<&str>) -> Vec<(String, u32)> {
    value
        .unwrap_or("")
        .split(',')
        .filter_map(|entry| {
            let (hash, limit) = entry.split_once(':')?;
            let hash = hash.trim().to_ascii_lowercase();
            let limit = limit.trim();
            let limit = match limit.strip_prefix("0x") {
                Some(hex) => u32::from_str_radix(hex, 16).ok(),
                None => limit.parse().ok(),
            }?;
            (hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit()) && limit > 0).then_some((hash, limit))
        })
        .collect()
}

/// The limit `limits` names for `container` (hashed only when there are any).
fn program_loop_limit_in(limits: &[(String, u32)], container: &[u8]) -> Option<u32> {
    if limits.is_empty() {
        return None;
    }
    let hash = blake3::hash(container).to_hex();
    limits.iter().find(|(h, _)| h.as_str() == &hash[..16]).map(|&(_, limit)| limit)
}

/// `key` and the loop limit of its own `VICTORY_SHADER_LOOP_LIMIT_OF` names
/// for `container`: a program with one is translated with it under a key of
/// its own (`key` with the limit); every other program keeps `key`.
fn limited(key: [u8; 32], container: &[u8]) -> ([u8; 32], Option<u32>) {
    match program_loop_limit_in(program_loop_limits(), container) {
        Some(limit) => {
            let mut named = blake3::Hasher::new();
            named.update(&key);
            named.update(b"VICTORY_SHADER_LOOP_LIMIT_OF=");
            named.update(&limit.to_le_bytes());
            (*named.finalize().as_bytes(), Some(limit))
        }
        None => (key, None),
    }
}

/// `key`, or a key of its own for a program one of these rules changes,
/// so that only that program is translated again, every other keeps its key
/// and with the rule off the translation cached before is found:
///
/// - `CS_ShadowTileBalanceRTCost` while its tile loop is bounded
///   (`VICTORY_TILE_BALANCE_CLAMP`, on unless `=0`, `victory_shader`'s
///   `emit/tile_balance.rs`; from TrustNo1/Darner 4aa5ce6, Lucid). Only a
///   wave64 compute program of its code's size is hashed.
/// - the four shadow programs whose R32_UINT views are read and written as
///   integers (`VICTORY_SHADOW_TILE_INT=1`, `emit/shadow_tiles.rs`; from
///   lobomfz/VIctory-xmem 90e0ffd, d5b11d8, 77f18c8, 51da983, delacor).
///   Only containers of their sizes are hashed.
fn balanced(key: [u8; 32], container: &[u8], programs: &[victory_shader::NativeProgram]) -> [u8; 32] {
    let tile_balance = victory_shader::emit::tile_balance_clamp()
        && programs.iter().any(|p| p.stage == victory_shader::HwStage::Cs && p.wave64 && p.code.len() == 11_648);
    let tile_int = victory_shader::emit::shadow_tile_int() && victory_shader::emit::shadow_tile_int_may_be(container.len());
    if !tile_balance && !tile_int {
        return key;
    }
    let name = container_name(container);
    let rule: &[u8] = if tile_balance && name == victory_shader::emit::TILE_BALANCE_PROGRAM {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::info!(
                "VICTORY_TILE_BALANCE_CLAMP: CS_ShadowTileBalanceRTCost (7b2c3c1db2298f44) keyed apart, its tile loop bounded to 12 rounds"
            );
        });
        b"VICTORY_TILE_BALANCE_CLAMP=1"
    } else if tile_int && victory_shader::emit::shadow_tile_int_program(name, container.len()) {
        static PROGRAMS: AtomicU64 = AtomicU64::new(0);
        let n = PROGRAMS.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 4 {
            tracing::info!(
                program = format!("{name:016x}"),
                "VICTORY_SHADOW_TILE_INT=1: a shadow program keyed apart, its R32_UINT views read and written as integers"
            );
        }
        b"VICTORY_SHADOW_TILE_INT=1"
    } else {
        return key;
    };
    let mut hash = blake3::Hasher::new();
    hash.update(&key);
    hash.update(rule);
    *hash.finalize().as_bytes()
}

/// `translate` of `c` with the program's own loop limit ([`limited`]).
fn translate_limited(c: &[u8], limit: Option<u32>) -> Result<HostShader, String> {
    // Only a miss translates: a draw waiting for the pipeline this thread
    // builds is told (`VICTORY_PIPELINE_SKIP_COMPILES`).
    #[cfg(windows)]
    crate::pipeline::translation_begins();
    victory_shader::emit::with_program_loop_limit(limit, || victory_shader::emit::translate(c)).map_err(|e| e.to_string())
}

/// The console programs of `container` (none if it does not parse).
fn programs(container: &[u8]) -> Vec<victory_shader::NativeProgram> {
    use victory_shader::{Container, FourCC};
    Container::parse(container)
        .ok()
        .and_then(|c| c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)).map(|p| p.data))
        .and_then(|data| victory_shader::native_programs(data).ok())
        .unwrap_or_default()
}

/// What tells one set of translations from another ([`build`]).
pub(crate) fn translation() -> [u8; 32] {
    build()
}

/// Where the cache keeps the translation of `container` (plain, or with
/// `masked` the sample-mask one), with this run's settings; `None` without
/// a cache. The entry is our encoding of [`HostShader`] (its DXIL inside,
/// not alone). For the shader cost table (`crate::host::shadercost`).
pub(crate) fn entry_path(container: &[u8], masked: bool) -> Option<PathBuf> {
    struct Key;
    impl Converter for Key {
        fn id(&self) -> &'static str {
            // As [`Translate`].
            "shader.dxil"
        }
        fn version(&self) -> u32 {
            1
        }
        fn convert(&self, _: &[u8]) -> anyhow::Result<Vec<u8>> {
            anyhow::bail!("only keys")
        }
    }
    let cache = CACHE.get()?;
    let build = if masked {
        masked_key(build())
    } else {
        let programs = programs(container);
        limited(balanced(build_for(&programs), container, &programs), container).0
    };
    let input = [&build[..], container].concat();
    Some(cache.path_for(&victory_pipeline::CacheKey::new(&Key, &input)))
}

/// Puts the translation of `container` into the cache before any title asks
/// for it (`victory shaders`): whether it was there already, or why it does
/// not translate. The host is opened first, as a run does: what the card
/// can do decides the form of some programs.
pub fn precompile(container: &[u8]) -> Result<bool, String> {
    let _ = crate::host::host();
    let misses = MISSES.load(Ordering::Relaxed);
    let programs = programs(container);
    let (key, limit) = limited(balanced(build_for(&programs), container, &programs), container);
    let translate = |c: &[u8]| translate_limited(c, limit);
    match CACHE.get() {
        Some(cache) => cached(cache, &key, container, translate, true)?,
        None => translate(container)?,
    };
    // (Counts other threads' misses too: the caller only adds them up.)
    Ok(MISSES.load(Ordering::Relaxed) == misses)
}

/// The translation of a console shader container, from the cache when
/// there is one. `programs`: the container's console programs, which the
/// caller has parsed already ([`build_for`]).
pub(crate) fn host_shader(container: &[u8], programs: &[victory_shader::NativeProgram]) -> Result<HostShader, String> {
    let (key, limit) = limited(balanced(build_for(programs), container, programs), container);
    let translate = |c: &[u8]| translate_limited(c, limit);
    match CACHE.get() {
        Some(cache) => cached(cache, &key, container, translate, refresh_in_runs()),
        None => translate(container),
    }
}

/// The translation of a pixel shader container for draws under the
/// console's sample mask (`victory_shader::emit::with_pixel_mask`), cached
/// apart from its plain one ([`masked_key`]). From
/// trustno1-coder/VIctory-NVIDIA 0938dd9b0.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn host_shader_masked(container: &[u8]) -> Result<HostShader, String> {
    let translate = |c: &[u8]| {
        #[cfg(windows)]
        crate::pipeline::translation_begins();
        victory_shader::emit::with_pixel_mask(|| victory_shader::emit::translate(c)).map_err(|e| e.to_string())
    };
    match CACHE.get() {
        Some(cache) => cached(cache, &masked_key(build()), container, translate, refresh_in_runs()),
        None => translate(container),
    }
}

/// The key of a sample-mask translation: `build` and a mark, never one of
/// the plain translation's keys. The early depth test plays no part: the
/// masked translation never has it (`VICTORY_EARLY_DEPTH` or not).
fn masked_key(build: [u8; 32]) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(&build);
    hash.update(b"pixel-mask");
    *hash.finalize().as_bytes()
}

/// The cache entry's converter: the build and the container in, the
/// encoded translation out. `ran` tells a miss from a hit; `made` keeps a
/// miss's translation, so the entry just written is not read back (the
/// first read of a new file costs about as much as a small translation
/// where a virus scanner looks at it: 0.5-3 ms). From ITzNomadic/VIctory
/// bca3ecd00 (#2055).
struct Translate<'a, F> {
    translate: F,
    /// The build of the translator, written into the entry.
    source: &'a str,
    ran: AtomicBool,
    made: std::sync::Mutex<Option<HostShader>>,
}

/// Whether a miss hands back the translation it made rather than the entry
/// read back from disk: on unless `VICTORY_SHADER_MISS_KEEP=0`.
fn miss_keep() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHADER_MISS_KEEP").is_none_or(|v| v != "0"))
}

impl<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync> Converter for Translate<'_, F> {
    fn id(&self) -> &'static str {
        "shader.dxil"
    }
    fn version(&self) -> u32 {
        // The build fingerprint in the input does the versioning.
        1
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        let shader = (self.translate)(&input[32..]).map_err(anyhow::Error::msg)?;
        let bytes = encode(&shader, self.source);
        if miss_keep() {
            *self.made.lock().unwrap_or_else(|e| e.into_inner()) = Some(shader);
        }
        Ok(bytes)
    }
}

/// `refresh`: an entry an earlier build of the translator made is
/// translated again (and replaced) rather than served.
fn cached(
    cache: &Cache,
    build: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
    refresh: bool,
) -> Result<HostShader, String> {
    cached_by(cache, build, SOURCE, container, translate, refresh)
}

/// [`cached`] with the build of the translator given (`source`).
fn cached_by(
    cache: &Cache,
    build: &[u8; 32],
    source: &str,
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
    refresh: bool,
) -> Result<HostShader, String> {
    let input = [&build[..], container].concat();
    let converter = Translate {
        translate,
        source,
        ran: AtomicBool::new(false),
        made: std::sync::Mutex::new(None),
    };
    let made = || converter.made.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut old: Option<HostShader> = None;
    for _ in 0..3 {
        let path = match cache.get_or_convert(&converter, &input) {
            Ok(path) => path,
            // A translation whose entry could not be written is handed
            // back as made, not made again (ITzNomadic/VIctory bca3ecd00).
            Err(e) => match made() {
                Some(shader) => {
                    MISSES.fetch_add(1, Ordering::Relaxed);
                    tracing::debug!(error = %format!("{e:#}"), "shader translated; its cache entry not written");
                    return Ok(shader);
                }
                None => return Err(format!("{e:#}")),
            },
        };
        // A miss: the translation just made and written, not read back
        // (ITzNomadic/VIctory bca3ecd00).
        if let Some(shader) = made() {
            if let Some(old) = old.take() {
                REFRESHED.fetch_add(1, Ordering::Relaxed);
                if old != shader {
                    CHANGED.fetch_add(1, Ordering::Relaxed);
                }
            }
            MISSES.fetch_add(1, Ordering::Relaxed);
            tracing::debug!(path = %path.display(), "shader translated and cached");
            return Ok(shader);
        }
        if let Some((shader, made_by)) = std::fs::read(&path).ok().and_then(|b| decode(&b)) {
            let ran = converter.ran.load(Ordering::Relaxed);
            if !ran && made_by != source.as_bytes() {
                STALE.fetch_add(1, Ordering::Relaxed);
                if refresh && old.is_none() {
                    // Translated again in its place; what came out before
                    // is what the new one is compared with.
                    tracing::debug!(path = %path.display(), "shader cache entry of an earlier translator; translating again");
                    old = Some(shader);
                    let _ = std::fs::remove_file(&path);
                    continue;
                }
                static SAID: AtomicBool = AtomicBool::new(false);
                if !SAID.swap(true, Ordering::Relaxed) {
                    tracing::info!("shader translations of an earlier build of the translator (same version) are served; `victory shaders` translates them again");
                }
            }
            if let Some(old) = old.take() {
                REFRESHED.fetch_add(1, Ordering::Relaxed);
                if old != shader {
                    CHANGED.fetch_add(1, Ordering::Relaxed);
                }
            }
            let (counter, what) = if ran {
                (&MISSES, "translated and cached")
            } else {
                (&HITS, "from the cache")
            };
            counter.fetch_add(1, Ordering::Relaxed);
            tracing::debug!(path = %path.display(), "shader {what}");
            return Ok(shader);
        }
        tracing::debug!(path = %path.display(), "unreadable shader cache entry; translating again");
        let _ = std::fs::remove_file(&path);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    (converter.translate)(container)
}

const MAGIC: &[u8; 4] = b"VSH2";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Little-endian words and length-prefixed lists, after the build of the
/// translator that made the entry (`source`, length-prefixed).
fn encode(s: &HostShader, source: &str) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    word(&mut out, source.len() as u32);
    out.extend(source.as_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.dxil.len() as u32);
    out.extend(&s.dxil);
    word(&mut out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [&s.root_cbvs, &s.root_srvs, &s.root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, s.root_indexed_views.len() as u32);
    for view in &s.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            word(&mut out, value);
        }
    }
    out
}

/// The shader and the build of the translator that made it.
fn decode(bytes: &[u8]) -> Option<(HostShader, Vec<u8>)> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let made_by = r.list()?;
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    r.0.is_empty().then_some((
        HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views,
        },
        made_by,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The number a container is named by is the hash's 16 hex digits.
    #[test]
    fn a_container_is_named_by_its_hash_digits() {
        let container = b"any container bytes";
        let hex = blake3::hash(container).to_hex();
        assert_eq!(format!("{:016x}", container_name(container)), &hex[..16]);
    }

    #[test]
    fn programs_named_with_a_loop_limit_are_found_by_the_hash_of_their_container() {
        // VIctory-NVIDIA #3063's test (via ByBogdy/victory-bogdy 34399c776c).
        let a = blake3::hash(b"one container").to_hex()[..16].to_owned();
        let b = blake3::hash(b"another").to_hex()[..16].to_owned();
        let limits = parse_program_loop_limits(Some(&format!(" {}:32, {b}:0x20,", a.to_uppercase())));
        assert_eq!(limits, [(a.clone(), 32), (b, 32)]);
        assert_eq!(program_loop_limit_in(&limits, b"one container"), Some(32));
        assert_eq!(program_loop_limit_in(&limits, b"another"), Some(32));
        assert_eq!(program_loop_limit_in(&limits, b"not named"), None);
        assert_eq!(program_loop_limit_in(&[], b"one container"), None);
        // A hash that is not 16 hex digits, a limit of 0 or none, no colon.
        for bad in [format!("{}:32", &a[..15]), format!("{a}z:32"), format!("{a}:0"), format!("{a}:"), a.clone()] {
            assert_eq!(parse_program_loop_limits(Some(&bad)), [], "{bad:?}");
        }
        assert_eq!(parse_program_loop_limits(None), []);
        // Without names every program keeps its key.
        let key = [7u8; 32];
        assert_eq!(limited(key, b"one container"), (key, None));
    }

    fn shader() -> HostShader {
        HostShader {
            stage: HwStage::Ps,
            dxil: b"DXBC and the rest".to_vec(),
            user_data: vec![UserData {
                index: 8,
                slot: 1,
                root: RootType::Table,
                dword: 0,
            }],
            samplers: vec![[0x400, 0xc0_0000, 0x18f0_0000, 0]],
            static_samplers: vec![StaticSampler::from_words([
                0x400,
                0xc0_0000,
                0x18f0_0000,
                0,
            ])],
            root_cbvs: vec![2],
            root_srvs: vec![0, 3],
            root_uavs: vec![1],
            root_indexed_views: vec![RootIndexedView {
                table_slot: 1,
                constant_slot: 2,
                constant_dword: 3,
                byte_offset: 32,
                shift: 5,
            }],
        }
    }

    #[test]
    fn translations_come_back_from_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7u8; 32];
        let container = b"a console container".as_slice();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        assert_eq!(cached(&cache, &build, container, translate, false), Ok(shader()));
        assert_eq!(cached(&cache, &build, container, translate, false), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 1, "the second came from disk");

        // Another build translates again.
        assert_eq!(cached(&cache, &[8; 32], container, translate, false), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 2);

        // A damaged entry is a miss, translated and stored again.
        for e in walk(dir.path()) {
            std::fs::write(e, b"VSH2 broken").unwrap();
        }
        assert_eq!(cached(&cache, &build, container, translate, false), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);
        assert_eq!(cached(&cache, &build, container, translate, false), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);

        // Failures are not stored.
        let fail = |_: &[u8]| Err::<HostShader, _>("unsupported".to_owned());
        assert!(cached(&cache, &build, b"other", fail, false).is_err());
    }

    /// A container whose translation takes the early depth-stencil test has
    /// a key of its own while the switch is on; the others keep theirs.
    #[test]
    fn the_early_depth_test_keys_only_the_programs_it_changes() {
        let build = [7u8; 32];
        assert_eq!(early_key(build, false), build);
        assert_ne!(early_key(build, true), build);
        assert_eq!(early_key(build, true), early_key(build, true));
        assert_ne!(early_key(build, true), early_key([8; 32], true));
        // What does not parse has no programs: the plain key.
        assert!(programs(b"not a container").is_empty());
        assert!(!victory_shader::emit::early_depth_asked(&programs(b"not a container")));
    }

    /// The sample mask's pixel-shader twin has a key of its own, apart from
    /// both of the plain translation's (with and without the early test).
    #[test]
    fn the_sample_mask_twin_has_a_key_of_its_own() {
        let build = [7u8; 32];
        let masked = masked_key(build);
        assert_ne!(masked, build);
        assert_ne!(masked, early_key(build, true));
        assert_eq!(masked, masked_key(build));
        assert_ne!(masked, masked_key([8; 32]));
    }

    fn walk(dir: &std::path::Path) -> Vec<PathBuf> {
        let mut files = Vec::new();
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            if e.path().is_dir() {
                files.extend(walk(&e.path()));
            } else {
                files.push(e.path());
            }
        }
        files
    }

    /// A translation whose entry cannot be written (the cache folder is a
    /// file now) is handed back as it was made, not made again; a miss
    /// that is written is translated once too. From ITzNomadic/VIctory
    /// bca3ecd00.
    #[test]
    fn a_translation_is_made_once_when_its_entry_cannot_be_written() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("cache");
        let cache = Cache::open(&root).unwrap();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        assert_eq!(cached(&cache, &[6; 32], b"a container", translate, false), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 1);
        let _ = std::fs::remove_dir_all(&root);
        std::fs::write(&root, b"not a folder").unwrap();
        assert_eq!(cached(&cache, &[7; 32], b"a container", translate, false), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn entries_round_trip_and_reject_damage() {
        let bytes = encode(&shader(), "made by");
        assert_eq!(decode(&bytes), Some((shader(), b"made by".to_vec())));
        assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
        assert_eq!(decode(&[bytes.as_slice(), &[0]].concat()), None);
        assert_eq!(decode(b"VSH0"), None);
        // Entries of the encoding before the translator's build was in them.
        let mut v1 = bytes.clone();
        v1[3] = b'1';
        assert_eq!(decode(&v1), None);
    }

    /// An entry an earlier build of the translator made, under the same
    /// version: served as it is; when refreshing translated again in its
    /// place, and a different result counted.
    #[test]
    fn entries_of_an_earlier_translator_are_served_or_refreshed() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [9u8; 32];
        let container = b"a container of an earlier build".as_slice();
        let runs = AtomicU64::new(0);
        let old = || {
            let mut s = shader();
            s.dxil = b"the old translation".to_vec();
            s
        };
        let first = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(old())
        };
        assert_eq!(cached_by(&cache, &build, "build a", container, first, false), Ok(old()));
        let now = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        let (stale, refreshed, changed) = stale_counts();
        // The next build, same version: the old translation, not translated.
        assert_eq!(cached_by(&cache, &build, "build b", container, now, false), Ok(old()));
        assert_eq!(runs.load(Ordering::Relaxed), 1);
        // Refreshing: translated again and kept.
        assert_eq!(cached_by(&cache, &build, "build b", container, now, true), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 2);
        // Now the entry is this build's: served when refreshing too.
        assert_eq!(cached_by(&cache, &build, "build b", container, now, true), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 2);
        // (Other tests count too; these at least.)
        let (s, r, c) = stale_counts();
        assert!(s >= stale + 2 && r > refreshed && c > changed, "{s} {r} {c}");
    }
    /// The key of a run with `vars` set (and the other names of `clear`
    /// unset), from a process of its own: the key is made once a process.
    /// From trustno1-coder/VIctory-NVIDIA 142092768.
    fn key_with(test: &str, clear: &[&str], vars: &[(&str, &str)]) -> String {
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args([test, "--exact", "--nocapture", "--test-threads=1"]).env(KEY_CHILD, "1");
        for name in clear {
            cmd.env_remove(name);
        }
        for (name, value) in vars {
            cmd.env(name, value);
        }
        let output = cmd.output().unwrap();
        assert!(output.status.success(), "{output:?}");
        String::from_utf8(output.stdout)
            .unwrap()
            .lines()
            .find_map(|line| line.split_once("cache-key-of-child=").map(|(_, k)| k.to_owned()))
            .expect("child printed its cache key")
    }

    const KEY_CHILD: &str = "VICTORY_CACHE_KEY_CHILD";

    /// `VICTORY_BVH_MISS=1` beside `VICTORY_BVH_BUILDER=1` turns the misses
    /// off in the translator: the two runs must not share translations.
    #[test]
    fn the_builder_beside_bvh_miss_changes_the_shader_cache_key() {
        const ME: &str = "shader_cache::tests::the_builder_beside_bvh_miss_changes_the_shader_cache_key";
        if std::env::var_os(KEY_CHILD).is_some() {
            println!("
cache-key-of-child={}", blake3::Hash::from_bytes(build()));
            return;
        }
        // The ray-tracing forms (ReTerryDavis/ReVIctory d6b7c52d4, 925ac0a32)
        // act with the builder: all off, it changes no translation.
        const FORMS: [&str; 5] = [
            "VICTORY_BVH_PAGE_REUSE",
            "VICTORY_BVH_ONE_FETCH",
            "VICTORY_MEMORY_CLUSTERS",
            "VICTORY_MEMORY_SMEM_UNIFORM",
            "VICTORY_MEMORY_FAULT_MASK",
        ];
        let clear = ["VICTORY_BVH_MISS", "VICTORY_BVH_BUILDER", FORMS[0], FORMS[1], FORMS[2], FORMS[3], FORMS[4]];
        let miss = key_with(ME, &clear, &[("VICTORY_BVH_MISS", "1")]);
        let miss_and_builder = key_with(ME, &clear, &[("VICTORY_BVH_MISS", "1"), ("VICTORY_BVH_BUILDER", "1")]);
        let miss_builder_off = key_with(ME, &clear, &[("VICTORY_BVH_MISS", "1"), ("VICTORY_BVH_BUILDER", "0")]);
        let neither = key_with(ME, &clear, &[]);
        let builder_alone = key_with(ME, &clear, &[("VICTORY_BVH_BUILDER", "1")]);
        let mut forms_off: Vec<(&str, &str)> = FORMS.iter().map(|&f| (f, "0")).collect();
        forms_off.push(("VICTORY_BVH_BUILDER", "1"));
        let builder_forms_off = key_with(ME, &clear, &forms_off);
        let forms_off_alone = key_with(ME, &clear, &forms_off[..FORMS.len()]);
        assert_ne!(miss, miss_and_builder, "rays that miss every node and rays that walk are two translations");
        assert_eq!(miss, miss_builder_off, "a builder that is off changes nothing");
        assert_ne!(miss, neither);
        assert_ne!(neither, builder_alone, "with the builder the ray-tracing forms change translations");
        assert_eq!(neither, forms_off_alone, "without the builder the forms' switches change nothing");
        assert_ne!(builder_forms_off, builder_alone, "the forms are keyed");
    }
}
