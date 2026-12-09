//! Descriptor heap handles written so that AMD's D3D12 shader compiler
//! (`amdxc64.dll`) makes them right, and the 64-bit carry of
//! `v_mad_u64_u32` on its dwords. Each switch changes the translation: the
//! shader cache keys on it (`victory-gpu` `shader_cache::build`).
//!
//! - [`heap_first_lane`] (`VICTORY_HEAP_FIRST_LANE`): in a pixel program, a
//!   heap index without the non-uniform mark is read once for the wave
//!   (`WaveReadLaneFirst`) before its handle is made. From
//!   ReTerryDavis/ReVIctory 087d7d9 (SovietBearz0r) and ggwp/Darner f2fca56f
//!   (ggwp), both from iceboerg00/larp-amd (`LARP_HEAP_FIRST_LANE`).
//! - [`heap_nonuniform_here`] (`VICTORY_HEAP_NONUNIFORM`): the programs named
//!   have every non-constant heap index marked non-uniform. From ggwp/Darner
//!   f2fca56f (ggwp, `DARNER_HEAP_NONUNIFORM`, after iceboerg00/larp-amd).
//! - [`size_handle_apart`] (`VICTORY_SIZE_HANDLE_APART`): a buffer's size
//!   query reads a heap handle of its own, marked non-uniform. From
//!   ggwp/Darner 99cf2274 (ggwp, a port of DexNom/VIctory PR 62) and
//!   Vect/veccnf 431ee29b29 (from gamingwithhomie/larp amd-test d5656ef).
//! - [`mad64_dwords`] (`VICTORY_MAD64_DWORDS`): `v_mad_u64_u32`'s carry out
//!   compared on the dwords. From Vect/veccnf 03e1d3b (liam), from Darner's
//!   `v_mad_u64_u32`.
//!
//! All GPL-3.0-or-later.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::Ordering;

/// `1`/`on`/`true` on, `0`/`off`/`false` off, anything else (or unset)
/// `None`.
fn on_off(value: Option<&str>) -> Option<bool> {
    match value.map(str::trim) {
        Some("1" | "on" | "true") => Some(true),
        Some("0" | "off" | "false") => Some(false),
        _ => None,
    }
}

/// A switch read once from the process environment ([`on_off`]).
fn env_switch(cell: &'static OnceLock<Option<bool>>, name: &str) -> Option<bool> {
    *cell.get_or_init(|| on_off(std::env::var(name).ok().as_deref()))
}

/// Whether the host was found to be AMD RDNA (`super::set_host_rdna`),
/// whatever `VICTORY_RDNA_FLOAT` picks.
fn host_is_rdna() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_AMD.get() {
        return on;
    }
    super::HOST_RDNA.load(Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`host_is_rdna`], for its thread only.
    pub(in crate::emit) static TEST_AMD: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Whether, in a pixel program, a heap index without the non-uniform mark
/// and not a constant is read once for the wave (`WaveReadLaneFirst`) before
/// its handle is made ([`crate::emit::shader::Shader::heap_handle_at`]). On by
/// default on an AMD RDNA host, off elsewhere; `VICTORY_HEAP_FIRST_LANE=0|1`
/// decides on any host.
///
/// Why: AMD's Windows driver made a wrong descriptor address from
/// `createHandleFromHeap` with a per-lane-loaded index inside a pixel
/// program's divergent code: RDNA 2 lost the device some seconds into the
/// world, and RX 7000/9000 cards failed the same way in a few programs
/// (iceboerg00/larp-amd's measurements, via ReVIctory and Darner).
///
/// Exact: the console reads such a descriptor with scalar loads, into
/// scalar registers, so its index is one value for the console's wave, and
/// this translation keeps it one value for the host's wave (a console wave
/// of 64 runs as host waves of 32 or 64, never more; the console's own
/// first-lane reads are the host wave's). The only programs this can change
/// are ones whose handle was already undefined behaviour in D3D12 (an index
/// without the mark that differs between lanes), where the driver read
/// some lane's index anyway; those are what [`heap_nonuniform_here`] is for.
///
/// From ReTerryDavis/ReVIctory 087d7d9 (SovietBearz0r) and ggwp/Darner
/// f2fca56f (ggwp, pixel programs only, as here), both from
/// iceboerg00/larp-amd `LARP_HEAP_FIRST_LANE`.
pub fn heap_first_lane() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_FIRST_LANE.get() {
        return on;
    }
    static SET: OnceLock<Option<bool>> = OnceLock::new();
    env_switch(&SET, "VICTORY_HEAP_FIRST_LANE").unwrap_or_else(host_is_rdna)
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`heap_first_lane`], for its thread only.
    pub(in crate::emit) static TEST_FIRST_LANE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// The programs on AMD RDNA hosts by default ([`heap_nonuniform_programs`]):
/// compute `3e28ebd6128bd351`, the first-cutscene and damage-effect crash
/// (ggwp/Darner f2fca56f).
const AMD_NONUNIFORM: &[u64] = &[0x3e28_ebd6_128b_d351];

/// The programs whose every non-constant heap index is marked non-uniform
/// (`NonUniformResourceIndex`), by the 16 hex digits a run's log names a
/// container by (the start of its BLAKE3 hash).
///
/// Why: in compute `3e28ebd6128bd351` (the first cutscene and the damage
/// effect) the lanes of one wave hold different heap indices behind a
/// per-lane branch without the mark, and AMD cards read a wrong slot and
/// faulted. The mark is right on any host and for any index: each lane
/// reads its own slot, as the D3D12 rules ask of a per-lane index.
///
/// `VICTORY_HEAP_NONUNIFORM`: unset, empty or `default`: the list above on an
/// AMD RDNA host, none elsewhere; `on`/`1`: the list on any host;
/// `off`/`0`/`none`: none; else hashes separated by commas (`default` among
/// them adds the host's list). From ggwp/Darner f2fca56f (ggwp,
/// `DARNER_HEAP_NONUNIFORM`, after iceboerg00/larp-amd).
pub fn heap_nonuniform_programs() -> Vec<u64> {
    static SET: OnceLock<String> = OnceLock::new();
    let value = SET.get_or_init(|| std::env::var("VICTORY_HEAP_NONUNIFORM").unwrap_or_default());
    let host = if host_is_rdna() { AMD_NONUNIFORM.to_vec() } else { Vec::new() };
    parse_heap_nonuniform(value, host, AMD_NONUNIFORM)
}

/// [`heap_nonuniform_programs`] of `value`, `host` being the host's default
/// list and `forced` the list `on` names. Pure, for the tests.
pub(in crate::emit) fn parse_heap_nonuniform(value: &str, host: Vec<u64>, forced: &[u64]) -> Vec<u64> {
    let value = value.trim().to_ascii_lowercase();
    match value.as_str() {
        "" | "default" => host,
        "off" | "0" | "none" | "false" | "no" => Vec::new(),
        "on" | "1" | "true" | "yes" => forced.to_vec(),
        list => {
            let mut programs = Vec::new();
            let mut understood = false;
            for token in list.split(',').map(str::trim) {
                if token == "default" {
                    programs.extend(host.iter().copied());
                    understood = true;
                    continue;
                }
                let digits = token.strip_prefix("0x").unwrap_or(token);
                if digits.len() == 16
                    && let Ok(h) = u64::from_str_radix(digits, 16)
                {
                    programs.push(h);
                    understood = true;
                }
            }
            if understood { programs } else { host }
        }
    }
}

/// How a container's 16-hex-digit name is made (the first 8 bytes of its
/// BLAKE3 hash, big-endian): given by the host, which has the hash
/// ([`set_container_hasher`]).
static HASHER: OnceLock<fn(&[u8]) -> u64> = OnceLock::new();

/// Gives the translator the way a run's log names a container (the first
/// 8 bytes of its BLAKE3 hash as a big-endian number), for
/// [`heap_nonuniform_programs`]. Without it no program is named.
pub fn set_container_hasher(hasher: fn(&[u8]) -> u64) {
    let _ = HASHER.set(hasher);
}

/// The 16-hex-digit name of `container` as a number, if the host gave the
/// way to make it ([`set_container_hasher`]); for programs patched by name
/// (`emit/tile_balance.rs`).
pub(in crate::emit) fn container_name(container: &[u8]) -> Option<u64> {
    HASHER.get().map(|hash| hash(container))
}

thread_local! {
    /// Whether the container being translated on this thread is one of
    /// [`heap_nonuniform_programs`] ([`note_container`]).
    static NONUNIFORM_HERE: Cell<bool> = const { Cell::new(false) };
}

/// Notes the container about to be translated on this thread: whether its
/// heap indices are all marked non-uniform ([`heap_nonuniform_programs`]).
/// `crate::emit::translate` notes its own; a tool that runs the stages
/// itself calls this first.
pub fn note_container(container: &[u8]) {
    let programs = heap_nonuniform_programs();
    let here = !programs.is_empty() && HASHER.get().is_some_and(|hash| programs.contains(&hash(container)));
    if here {
        tracing_note(container.len());
    }
    NONUNIFORM_HERE.set(here);
}

/// One line per process that a named program was met (no logging crate
/// here: stderr, as the translator's other notes).
fn tracing_note(bytes: usize) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        eprintln!(
            "VICTORY_HEAP_NONUNIFORM: a named program ({bytes} bytes) is translated with every heap index non-uniform"
        );
    });
}

/// Whether the program being translated on this thread has every
/// non-constant heap index marked non-uniform ([`note_container`]).
pub(in crate::emit) fn heap_nonuniform_here() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_NONUNIFORM.get() {
        return on;
    }
    NONUNIFORM_HERE.get()
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`heap_nonuniform_here`], for its thread only.
    pub(in crate::emit) static TEST_NONUNIFORM: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Which programs' buffer size queries (`getDimensions`) read a heap handle
/// of their own, marked non-uniform, rather than the handle their loads
/// share (a waterfall loop's loads, already per lane, and images keep
/// theirs). `VICTORY_SIZE_HANDLE_APART`: `1`/`on` every program, `0`/`off`
/// none, `compute` compute programs; unset: compute programs on an AMD RDNA
/// host, none elsewhere.
///
/// Why: AMD's RDNA 4 compiler (`amdxc64.dll`, RX 9060 XT, 9070, 9070 XT)
/// dereferenced a null pointer making pipelines where a buffer's size query
/// shared a uniform heap handle with its loads; a handle of its own,
/// marked, keeps the clean-up's reuse and the driver from joining them.
/// Here (RX 9070 XT, `victory translate --pipelines`): the ray-tracing
/// skinning program `CSComputeSkinningTreeAnimVelocity` (f16876929fa64f9f,
/// one of the three compute pipelines in `warm-bad.txt`, left out in play)
/// ended the compiler in 3 of 3 tries without it and was made in 3 of 3
/// with it. The same slot is read, so the same size: exact. The mark may
/// cost the driver a loop of one round around the query, so by default
/// only compute programs, where every crash seen was (all stages: 22,502 of
/// the title's 26,180 programs change, every mesh program among them;
/// compute alone 2,363).
///
/// From ggwp/Darner 99cf2274 (ggwp, a port of DexNom/VIctory PR 62) and
/// Vect/veccnf 431ee29b29 (from gamingwithhomie/larp amd-test d5656ef).
pub fn size_handle_apart() -> SizeApart {
    #[cfg(test)]
    if let Some(on) = TEST_SIZE_APART.get() {
        return on;
    }
    static SET: OnceLock<SizeApart> = OnceLock::new();
    *SET.get_or_init(|| parse_size_apart(std::env::var("VICTORY_SIZE_HANDLE_APART").ok().as_deref())).resolve()
}

/// [`size_handle_apart`]'s choice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SizeApart {
    /// No program (as before).
    Off,
    /// Compute programs.
    Compute,
    /// Every program.
    All,
    /// Unset: [`SizeApart::Compute`] on an AMD RDNA host, else off.
    Host,
}

impl SizeApart {
    fn resolve(&self) -> &'static SizeApart {
        match self {
            SizeApart::Off => &SizeApart::Off,
            SizeApart::Compute => &SizeApart::Compute,
            SizeApart::All => &SizeApart::All,
            SizeApart::Host if host_is_rdna() => &SizeApart::Compute,
            SizeApart::Host => &SizeApart::Off,
        }
    }

    /// Whether a program (`compute` or not) takes the handles apart.
    pub fn takes(self, compute: bool) -> bool {
        match self {
            SizeApart::All => true,
            SizeApart::Compute => compute,
            SizeApart::Off | SizeApart::Host => false,
        }
    }
}

/// `VICTORY_SIZE_HANDLE_APART`'s value ([`size_handle_apart`]).
fn parse_size_apart(value: Option<&str>) -> SizeApart {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("compute") => SizeApart::Compute,
        other => match on_off(other) {
            Some(true) => SizeApart::All,
            Some(false) => SizeApart::Off,
            None => SizeApart::Host,
        },
    }
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`size_handle_apart`], for its thread only.
    pub(in crate::emit) static TEST_SIZE_APART: Cell<Option<SizeApart>> = const { Cell::new(None) };
}

/// Whether `v_mad_u64_u32`'s carry out (`r < c`, unsigned, 64 bits) is
/// compared on the dwords: the high ones decide, equal ones leave it to the
/// low ones. On unless `VICTORY_MAD64_DWORDS=0`.
///
/// Why: as one i64 compare AMD's D3D12 compiler answered it wrong where the
/// addend shares a register with the second factor (RX 7900 XT; WARP right),
/// the same fault [`super::i64_cmp_dwords`] works around for `v_cmp_*_u64`.
/// The dword compare is the same function of the same bits: exact on every
/// host. From Vect/veccnf 03e1d3b (liam), from Darner's `v_mad_u64_u32`.
pub(in crate::emit) fn mad64_dwords() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_MAD64.get() {
        return on;
    }
    static SET: OnceLock<Option<bool>> = OnceLock::new();
    env_switch(&SET, "VICTORY_MAD64_DWORDS").unwrap_or(true)
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`mad64_dwords`], for its thread only.
    pub(in crate::emit) static TEST_MAD64: Cell<Option<bool>> = const { Cell::new(None) };
}

/// What these switches decide on this host, for the shader cache's key
/// beside the switches' names (the first-lane and named-program defaults
/// follow the host): empty while none of them acts, so the caches of hosts
/// where none does keep their key.
pub fn heap_key() -> Vec<u8> {
    let mut key = Vec::new();
    if heap_first_lane() {
        key.extend_from_slice(b"heap first lane\0");
    }
    for program in heap_nonuniform_programs() {
        key.extend_from_slice(b"heap nonuniform ");
        key.extend_from_slice(&program.to_le_bytes());
    }
    match size_handle_apart() {
        SizeApart::Off | SizeApart::Host => {}
        SizeApart::Compute => key.extend_from_slice(b"size handle apart: compute\0"),
        SizeApart::All => key.extend_from_slice(b"size handle apart\0"),
    }
    key
}

/// The line the host logs once it knows what it is.
pub fn heap_line() -> String {
    format!(
        "heap_first_lane={} heap_nonuniform=[{}] size_handle_apart={:?} mad64_dwords={}",
        heap_first_lane(),
        heap_nonuniform_programs().iter().map(|h| format!("{h:016x}")).collect::<Vec<_>>().join(","),
        size_handle_apart(),
        mad64_dwords(),
    )
}

#[cfg(test)]
mod tests {
    use super::{SizeApart, on_off, parse_heap_nonuniform as parse, parse_size_apart};

    #[test]
    fn size_apart_reads_all_compute_off_or_the_host() {
        assert_eq!(parse_size_apart(Some("1")), SizeApart::All);
        assert_eq!(parse_size_apart(Some(" Compute ")), SizeApart::Compute);
        assert_eq!(parse_size_apart(Some("off")), SizeApart::Off);
        assert_eq!(parse_size_apart(None), SizeApart::Host);
        assert!(SizeApart::All.takes(false) && SizeApart::Compute.takes(true));
        assert!(!SizeApart::Compute.takes(false) && !SizeApart::Off.takes(true));
    }

    const A: u64 = 0x3e28_ebd6_128b_d351;
    const B: u64 = 0x3e7c_51f5_a390_d0f0;

    #[test]
    fn switches_read_on_off_or_nothing() {
        for on in ["1", "on", "true", " 1 "] {
            assert_eq!(on_off(Some(on)), Some(true), "{on}");
        }
        for off in ["0", "off", "false"] {
            assert_eq!(on_off(Some(off)), Some(false), "{off}");
        }
        assert_eq!(on_off(Some("auto")), None);
        assert_eq!(on_off(None), None);
    }

    #[test]
    fn named_programs_default_and_off() {
        assert_eq!(parse("", vec![A], &[A]), vec![A]);
        assert_eq!(parse(" Default ", vec![A], &[A]), vec![A]);
        assert_eq!(parse("", vec![], &[A]), Vec::<u64>::new());
        for off in ["off", "0", "NONE", "false", "no"] {
            assert!(parse(off, vec![A], &[A]).is_empty(), "{off}");
        }
        for on in ["on", "1", "TRUE", "yes"] {
            assert_eq!(parse(on, vec![], &[A]), vec![A], "{on}");
        }
    }

    #[test]
    fn named_programs_lists_and_junk() {
        assert_eq!(parse("3e28ebd6128bd351,3e7c51f5a390d0f0", vec![A], &[A]), vec![A, B]);
        assert_eq!(parse("0x3E7C51F5A390D0F0", vec![A], &[A]), vec![B]);
        assert_eq!(parse("default, 3e7c51f5a390d0f0", vec![], &[A]), vec![B]);
        assert_eq!(parse("default, 3e7c51f5a390d0f0", vec![A], &[A]), vec![A, B]);
        assert_eq!(parse("compute", vec![A], &[A]), vec![A]);
        assert_eq!(parse("3e28ebd6", vec![A], &[A]), vec![A]);
    }
}
