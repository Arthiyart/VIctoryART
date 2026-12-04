//! What goes up to copies in the card's memory goes up as it was when its
//! submission was prepared (`VICTORY_SEND_OWN`, on by default; `0`: as
//! before).
//!
//! The sends were copies out of the copies' CPU sides, which the card makes
//! when it comes to the submission. By then later submissions are prepared
//! (two frames of them with `VICTORY_RELAY`), and their refreshes have
//! written the same CPU sides: the earlier submission's shaders then read a
//! later one's bytes. For what the title's CPU writes that is as on the
//! console (it does not write what the card still reads). But the title's
//! own buffer copies are commands in its lists, and those are done by us
//! when a submission is prepared: "a value to a buffer, a draw that reads
//! it" in one submission and the same with another value in the next is
//! ordinary, and both draws read the second value.
//!
//! So each submission's bytes are taken out of the CPU sides into memory of
//! the submission's own when they are taken from the dirty lists, and the
//! card copies them from there. Runs of a few words, which a refresh that
//! sends only what changed makes many of, go as pairs of offset and value,
//! stored by one dispatch per copy; the others as a copy each.
//!
//! With `crate::shadow::plain_sides` (on by default) this is on whatever
//! `VICTORY_SEND_OWN` says: CPU sides in plain memory cannot be copied from
//! by the card, and this is the only way their bytes go up. (`0` takes
//! `VICTORY_PLAIN_SIDES=0` beside it.)

use super::*;
use crate::shadow::Shadow;

pub(super) fn own() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::shadow::plain_sides() || std::env::var_os("VICTORY_SEND_OWN").is_none_or(|v| v != "0"))
}

/// Runs up to this many bytes go as pairs.
const SHORT: usize = 256;

/// Whether a run of `len` bytes at offset `at` of a copy goes as pairs.
fn short(at: usize, len: usize) -> bool {
    len <= SHORT && at.is_multiple_of(4) && len.is_multiple_of(4)
}

/// Whether a run of `len` bytes at offset `at` of a copy in the card's memory
/// is no copy command of its own, but pairs of one dispatch.
pub(crate) fn goes_as_words(at: usize, len: usize) -> bool {
    own() && short(at, len)
}

/// Whether the title's bytes that go in under flights' writes
/// (`Shadow::merge_under_writes`) go in by whole words
/// (`VICTORY_UNDER_WORDS=0`: by the bytes that changed, as before).
///
/// By bytes nearly every run (a float's three low bytes) was a copy command
/// of its own, and a submission with more than 4,096 of them stood until the
/// flights had landed: 4 to 14 ms of a steady frame (session play-1125-0203:
/// "more changed runs than a submission sends up"), for some 20 KB. Whole
/// words are pairs of one dispatch, and are not counted.
///
/// A word is taken to be the title's or the shaders', not shared: where the
/// title changed a byte of a word of which a flight's shader writes another
/// byte, that byte is as it was before the flight. The landing rests on the
/// same ([`crate::shadow::exact_back`]).
pub(crate) fn words_under() -> bool {
    // From voidopcode/vilocity e5b372fc9: A/B'able with `VICTORY_AB`.
    own() && crate::toggled!("VICTORY_UNDER_WORDS")
}

const SCATTER: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Part : register(b0) { uint at; uint count; };
ByteAddressBuffer pairs : register(t0);
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    uint2 p = pairs.Load2(at + id.x * 8u);
    card.Store(p.x, p.y);
}
"#;

/// With `crate::shadow::card_writes_held`: triples (offset, the word the
/// CPU's side held before, the title's), each stored where the card's word
/// is still the first.
const HELD: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Part : register(b0) { uint at; uint count; };
ByteAddressBuffer triples : register(t0);
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    uint3 t = triples.Load3(at + id.x * 12u);
    if (card.Load(t.x) == t.y) card.Store(t.x, t.z);
}
"#;

/// With [`run_pass`]: runs of whole words, a group each, from a table of
/// jobs (offset in the copy, offset in the memory, words, nothing) in the
/// memory itself, `at` bytes in.
pub(super) const RUNS: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Part : register(b0) { uint at; uint count; };
ByteAddressBuffer memory : register(t0);
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint thread : SV_GroupIndex) {
    if (group.x >= count) return;
    uint3 job = memory.Load3(at + group.x * 16u);
    uint quads = job.z >> 2u;
    [loop]
    for (uint q = thread; q < quads; q += 64u) {
        card.Store4(job.x + q * 16u, memory.Load4(job.y + q * 16u));
    }
    [loop]
    for (uint w = quads * 4u + thread; w < job.z; w += 64u) {
        card.Store(job.x + w * 4u, memory.Load(job.y + w * 4u));
    }
}
"#;

/// Whether a submission's runs of whole words of at most [`RUN_PASS_MOST`]
/// bytes go up by one pass a copy ([`RUNS`]) instead of a copy command
/// each (`VICTORY_SEND_RUN_PASS=1`; off by default).
///
/// In the open world a frame sends some 900 runs (13 MB) as copy commands
/// on the drawing queue, ahead of the lists of each submission: with the
/// copy queue on (`VICTORY_UP_QUEUE=1`) they copy from our buffer in the
/// card's memory to the copies, a few KB each, every one a command the
/// card takes one after another (the GPU split's "preludes+gaps", 2.3 to
/// 3.3 ms a frame). With the switch the runs of a copy are one dispatch, a
/// group a run. The same bytes go to the same places, in the same order
/// against everything else: the copy commands left (runs not of whole
/// words, or longer) come first, then this pass, a wait, then the pairs.
/// A run of whole words only: a byte beside it in a word may be the card's.
/// Used only where the submission's memory is one part (it is unless a
/// submission sends more than `VICTORY_SEND_MB`).
fn run_pass_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_SEND_RUN_PASS");
        if on {
            tracing::info!("runs of whole words a submission sends up go by one pass a copy, not a copy command each (VICTORY_SEND_RUN_PASS=1)");
        }
        on
    })
}

/// The longest run [`run_pass_on`] takes: longer ones stay copy commands,
/// which move them faster than a group does.
const RUN_PASS_MOST: usize = 64 << 10;

/// Whether the run of `n` bytes at offset `a` of a copy goes by the pass.
fn by_run_pass(a: usize, n: usize) -> bool {
    run_pass_on() && a.is_multiple_of(4) && n.is_multiple_of(4) && n <= RUN_PASS_MOST && u32::try_from(a + n).is_ok()
}

/// Since the last frame line: runs that went by the pass, their bytes, and
/// the dispatches ([`run_pass_on`]).
static RUN_PASS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// With the frame line: [`RUN_PASS`] per frame over `frames`, while the
/// switch is on.
pub(super) fn run_pass_line(frames: f64) {
    let [runs, bytes, dispatches] = std::array::from_fn(|i| RUN_PASS[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if !run_pass_on() {
        return;
    }
    tracing::info!(
        "runs sent up by one pass a copy per frame (VICTORY_SEND_RUN_PASS): {runs:.0} runs, {:.2} MB, in {dispatches:.1} dispatches (each a copy command before)",
        bytes / (1 << 20) as f64
    );
}

/// The pass of [`RUNS`].
fn runs_pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| make_pass(host, RUNS, "victory: runs sent to the card")).as_ref()
}

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| make_pass(host, SCATTER, "victory: changed words sent to the card")).as_ref()
}

/// The pass of [`HELD`].
fn held_pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| make_pass(host, HELD, "victory: words sent where the card did not write them")).as_ref()
}

fn make_pass(host: &Host, source: &str, what: &'static str) -> Option<Pass> {
    {
        let code = compile(source, windows::core::s!("main"), windows::core::s!("cs_5_1")).ok()?;
        // SAFETY: the code lives through the calls; the root signature is
        // inside it.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).ok()?;
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .ok()?;
            name(&pso, || what.into());
            Some(Pass { root, pso })
        }
    }
}

/// A part of the memory a submission's sends come from, mapped.
struct Part {
    buffer: ID3D12Resource,
    data: usize,
    size: u64,
    /// When its submission came back (`crate::host::now_ms`).
    used: u64,
}

/// Memory a submission's sends come from: one part, or more when they
/// take more than [`most`].
pub(super) struct Memory(Vec<Part>);

// SAFETY: D3D12 objects (free-threaded) and their mappings, with one owner.
unsafe impl Send for Part {}

impl Memory {
    pub(super) fn bytes(&self) -> u64 {
        self.0.iter().map(|p| p.size).sum()
    }
}

/// What submissions that have run gave back.
static SPARE: Mutex<Vec<Part>> = Mutex::new(Vec::new());

/// At most this much is kept (of the card's memory, with [`on_card`]):
/// `VICTORY_SEND_KEPT_MB` if set, else 256 MiB on the card, and in the PC's
/// 128 MiB, 256 with little of it (`crate::residency::limited_host_ram`).
///
/// It was 768 MiB in the PC's memory: upload memory is memory shared with
/// the card, which on a PC of 16 GB Windows holds to some 7.9 GB, and that
/// was full. A steady frame sends 73-93 MB (runs card-1 to card-3), one part
/// of 128 MiB, so one is kept; a submission in the air beside it may make
/// another and let it go when it has run.
///
/// With little of the PC's memory it was 64 MiB: the parts are powers of two
/// from 8 MiB and the largest go first, so most were made anew, 23,659 upload
/// buffers of 258 GB in a run of five minutes (diag3: 110 a second). At 256
/// MiB the same run made 9.6 GB of them, with 25 MB more of the memory
/// shared with the card and the frame at 60.6 ms for 64.7 (diag4).
fn kept() -> u64 {
    static KEPT: OnceLock<u64> = OnceLock::new();
    *KEPT.get_or_init(|| {
        // (`VICTORY_SEND_SPARE_MB`: the same, under the name bymsec/victory-rx580
        // 5108b97 gives it; `VICTORY_SEND_KEPT_MB` wins if both are set.)
        let mb = ["VICTORY_SEND_KEPT_MB", "VICTORY_SEND_SPARE_MB"]
            .iter()
            .find_map(|name| std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()));
        let mb = mb.unwrap_or(if on_card() {
            256
        } else if crate::residency::limited_host_ram() {
            256
        } else {
            128
        });
        mb << 20
    })
}

/// The most bytes of one part of a submission's memory (`VICTORY_SEND_MB`,
/// 256 unless set; at least 8): sends past it go in further parts, and a run
/// longer than it in pieces. A submission that sent a world's buffers whole
/// made one buffer of their size, rounded up to a power of two (1 GiB and
/// more, of memory shared with the card); a copy's pairs of words, one
/// dispatch's, are the only thing longer than this that stays whole.
fn most() -> u64 {
    static MOST: OnceLock<u64> = OnceLock::new();
    *MOST.get_or_init(|| {
        let mb = std::env::var("VICTORY_SEND_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(256);
        mb.max(8) << 20
    })
}

/// Whether the memory lies in the card's memory, written by the CPU through
/// the bus (`VICTORY_SEND_BAR=1`): the copies on the card's drawing queue, which
/// nothing overlaps, then cross no bus. In a captured frame they took 5.4 ms of
/// the card's 30 (342 copies), and take 0.4 this way; but filling it takes the
/// submitting thread 8-9 ms a frame instead of 3 (73-93 MB, run card-3 against
/// card-1), so it is a loss while the card waits for that thread: off by
/// default.
fn on_card() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_BAR").is_some_and(|v| v == "1"))
}

/// Whether send memory past [`STEP`] is made in steps of it rather than by
/// doubles (`VICTORY_SEND_STEPS=1`; off: by doubles, as before): at most
/// 64 MiB more than asked for, where by doubles a request just past 128 MiB
/// made 256 (of the PC's memory shared with the card, which a 16 GB PC holds
/// to some 7.9 GB). Upstream one sweep made 640 MiB at once by doubles (512
/// and 128). Off: not measured here, and a part made to the step is found by
/// fewer of the next frame's requests.
// From trustno1-coder/VIctory-NVIDIA 1ecaa98a9f.
fn steps() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_SEND_STEPS"))
}

/// The step of [`steps`].
const STEP: u64 = 64 << 20;

/// The smallest part made (`VICTORY_SEND_MIN_KB`, at least 64; unset:
/// 512 KiB with `VICTORY_PRELUDE_BATCH=1`, else 8 MiB as before). Upstream
/// (RX 580) a world submission sends some 380 KiB, and every part of 8 MiB
/// was some 20 times that in memory shared with the card. Smaller parts are
/// found by fewer of the larger requests; [`kept`] and [`trim`] are as
/// before.
// From bymsec/victory-rx580 5108b97, from ITzNomadic/VIctory ce8f46eb (GPL-3).
fn min_size() -> u64 {
    static MIN: OnceLock<u64> = OnceLock::new();
    *MIN.get_or_init(|| {
        let kb = std::env::var("VICTORY_SEND_MIN_KB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        min_size_for(kb, super::prelude_batch())
    })
}

fn min_size_for(kb: Option<u64>, batch: bool) -> u64 {
    match kb {
        Some(kb) => kb.max(64) << 10,
        None if batch => 512 << 10,
        None => 8 << 20,
    }
}

/// The bytes a part made for a request of `size` takes: by doubles from
/// [`min_size`], or with `steps` past [`STEP`] the next multiple of it.
fn made_size(size: u64, steps: bool) -> u64 {
    made_size_from(size, steps, min_size())
}

fn made_size_from(size: u64, steps: bool, floor: u64) -> u64 {
    let size = size.max(floor);
    if steps && size > STEP { size.div_ceil(STEP) * STEP } else { size.next_power_of_two() }
}

/// Whether the parts let go past [`kept`] and by [`trim`] are released on a
/// thread of their own (`victory-send-free`; `VICTORY_SEND_FREE_ASIDE=1`;
/// off: on the thread that gives them back, as before), so that it does not
/// wait while the driver unmaps and frees each buffer. In place if that
/// thread cannot be made.
// From trustno1-coder/VIctory-NVIDIA 697590ad26.
fn free_aside() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_SEND_FREE_ASIDE"))
}

/// Lets `going` go: with [`free_aside`] on its own thread, else here.
// From trustno1-coder/VIctory-NVIDIA 697590ad26.
fn let_go(going: Vec<Part>) {
    if going.is_empty() {
        return;
    }
    if !free_aside() {
        drop(going);
        return;
    }
    static FREE: OnceLock<Option<Mutex<std::sync::mpsc::Sender<Vec<Part>>>>> = OnceLock::new();
    let free = FREE.get_or_init(|| {
        let (send, gone) = std::sync::mpsc::channel::<Vec<Part>>();
        std::thread::Builder::new()
            .name("victory-send-free".into())
            .spawn(move || {
                for going in gone {
                    drop(going);
                }
            })
            .ok()
            .map(|_| Mutex::new(send))
    });
    match free {
        Some(send) => {
            let send = send.lock().unwrap_or_else(|e| e.into_inner());
            if let Err(back) = send.send(going) {
                drop(back.0);
            }
        }
        None => drop(going),
    }
}

fn part(host: &Host, size: u64) -> Option<Part> {
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let fit = spare.iter().enumerate().filter(|(_, m)| m.size >= size).min_by_key(|(_, m)| m.size).map(|(i, _)| i);
        if let Some(i) = fit {
            return Some(spare.swap_remove(i));
        }
    }
    // By doubles, so that the next of about this size finds it: what
    // submissions send differs from frame to frame. (Not past a part's
    // most, unless what is asked is.)
    let size = made_size(size, steps()).min(size.max(most()));
    let mapped = if on_card() { host.mapped_card_buffer(size, false) } else { None };
    let (buffer, data) = match mapped {
        Some(made) => made,
        None => host.upload_buffer(size)?,
    };
    name(&buffer, || "bytes a submission sends up".into());
    Some(Part {
        buffer,
        data: data as usize,
        size,
        used: 0,
    })
}

/// The submission has run.
pub(super) fn give_back(memory: Memory) {
    let now = super::now_ms();
    let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
    spare.extend(memory.0.into_iter().map(|mut p| {
        p.used = now;
        p
    }));
    spare.sort_by_key(|m| std::cmp::Reverse(m.size));
    // (Released outside the lock, on a thread of its own with
    // `VICTORY_SEND_FREE_ASIDE=1`. From trustno1-coder/VIctory-NVIDIA 697590ad26.)
    let mut going = Vec::new();
    while spare.iter().map(|m| m.size).sum::<u64>() > kept() {
        going.push(spare.remove(0));
    }
    drop(spare);
    let_go(going);
}

/// Lets go of memory no submission used for a while, past 64 MB of it
/// (`crate::trim::trim_idle`): a submission that sent much leaves a large
/// part behind, kept for the run before.
// From ReTerryDavis/ReVIctory a64e9586c
pub(super) fn trim() {
    let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
    let now = super::now_ms();
    let things: Vec<(u64, u64)> = spare.iter().map(|m| (m.size, now.saturating_sub(m.used))).collect();
    let mut go = crate::trim::idle_beyond(&things, 64 << 20);
    go.sort_unstable_by_key(|&i| std::cmp::Reverse(i));
    let mut going = Vec::new();
    for i in go {
        // (Not in use: its submission ran.)
        let gone = spare.remove(i);
        crate::trim::TRIMMED[usize::from(!on_card())].fetch_add(gone.size, std::sync::atomic::Ordering::Relaxed);
        going.push(gone);
    }
    drop(spare);
    // (From trustno1-coder/VIctory-NVIDIA 697590ad26.)
    let_go(going);
}

/// A copy's ranges that could not go up: its CPU side is plain memory
/// (`crate::shadow::plain_sides`), which only this module's memory carries,
/// and [`take`] made none (its pass or its memory could not be made). Said,
/// and noted to go up with the next send; the card's side is behind until
/// then.
pub(super) fn unsent(shadow: &Shadow, ranges: &[(usize, usize)]) {
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if ranges.is_empty() {
        return;
    }
    shadow.card_send_again(ranges);
    let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 16 || n.is_power_of_two() {
        let bytes: usize = ranges.iter().map(|&(a, b)| b - a).sum();
        let (start, len) = shadow.span();
        tracing::error!(
            frame = crate::frame::current(),
            "{bytes} bytes in {} runs of the copy of {start:#x}+{len:#x} did not go up to the card: its CPU side is plain memory and \
             there was no memory to send them from; they go with the next send ({n} times so far)",
            ranges.len()
        );
    }
}

/// Since the last frame-rate line: bytes copied, runs copied, words stored,
/// microseconds of taking them out of the CPU sides.
/// Words sent as triples ([`HELD`]) since they were last counted.
pub(crate) static HELD_WORDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// One copy's sends: ranges copied (offset in the copy, part, offset in the
/// part, bytes), and its pairs (part, where in it, how many).
struct Copy {
    runs: Vec<(usize, usize, u64, usize)>,
    pairs: (usize, u64, u32),
    /// Triples of [`HELD`]: part, offset, how many.
    held: (usize, u64, u32),
    /// The jobs of [`RUNS`] ([`run_pass_on`]): part, offset, how many; and
    /// which of `runs` they are (the others go as copy commands).
    pass: (usize, u64, u32),
    in_pass: Vec<bool>,
}

/// Whether the long copies of [`take`] run on the kept threads while the
/// list that sends them is recorded, and are waited for before that list is
/// closed or anything reads the memory ([`Own::settle`];
/// `VICTORY_SEND_TAKE_BESIDE=0`: waited for in `take`, as before; `check`:
/// the bytes are compared with where they came from when they are waited
/// for, which reads upload memory and is slow; `VICTORY_AB` can name it).
///
/// The list names offsets only, and until it is closed nothing reads the
/// memory or writes the CPU sides the bytes come from on this thread: the
/// copies at their place (`Shadow::placed_copy`) and the next submission's
/// refreshes come after `Host::card_before`; a published submission
/// (`VICTORY_SUBMIT_SPLIT`) waits for them right after its take. A take of
/// less than 512 KiB is copied at once (`crate::shadow::copy_all_beside`).
///
/// From ProjectLeonida/mandy 7b907de52 (after ReZOnGithub/VIctory-lap
/// 003e55a, GPL-3.0-or-later): `check` moving, 21,883 takes of 49,572 MB
/// compared, 0 that differed; the submitting thread worked -0.54 +-0.33 ms a
/// frame standing.
fn take_beside() -> u8 {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_SEND_TAKE_BESIDE") {
        return u8::from(on);
    }
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_SEND_TAKE_BESIDE").as_deref() {
        Ok("0") => 0,
        Ok("check") => 2,
        _ => 1,
    })
}

/// `VICTORY_SEND_TAKE_BESIDE=check`, since the start: takes compared when
/// they were waited for, bytes compared, and takes that were not the bytes
/// they came from (must be 0).
static BESIDE_CHECK: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Where a submission's bytes are taken to.
pub(super) struct Own {
    /// With `VICTORY_CARD_TAKE_ASYNC=2`: the pairs and the long copies, made
    /// by the taking thread (first: dropped, it waits, before the memory
    /// goes; `card_async`).
    aside: Option<super::card_async::Aside>,
    /// The long copies into the memory, while they are not waited for
    /// ([`take_beside`]). (First: dropped, it waits, before the memory
    /// goes.) From ProjectLeonida/mandy 7b907de52.
    beside: Option<crate::shadow::Beside>,
    /// With `VICTORY_SEND_TAKE_BESIDE=check`: those copies (from, to,
    /// bytes).
    moved: Vec<(usize, usize, usize)>,
    memory: Memory,
    copies: Vec<Copy>,
    /// Bytes used of each part.
    used: Vec<u64>,
    /// With `VICTORY_CARD_TAKE_ASYNC_CHECK=1`: what the take read, hashed
    /// when it was taken (`card_async::Expect`).
    expect: Option<super::card_async::Expect>,
}

/// Runs whose pairs are one piece of work.
const RUNS_AT_A_TIME: usize = 4096;

/// Whether [`take`] lays out a copy's runs and counts the words of each
/// piece of work in one walk over its dirty ranges
/// (`VICTORY_SEND_CHUNK_LAYOUT=1`; off by default: three walks, as before).
/// The layout is the same either way. From ProjectLeonida/mandy 16c121c5d.
fn chunk_layout() -> bool {
    crate::switch::on("VICTORY_SEND_CHUNK_LAYOUT")
}

/// `(a, b)` cut into runs of at most `most` bytes, onto `these` (offset,
/// length) and `sizes`.
fn cut_run((a, b): (usize, usize), most: u64, these: &mut Vec<(usize, usize)>, sizes: &mut Vec<u64>) {
    let mut a = a;
    while a < b {
        let n = (b - a).min(most as usize);
        these.push((a, n));
        sizes.push(n as u64);
        a += n;
    }
}

/// One walk over a copy's dirty `ranges`: its runs (not short) cut onto
/// `these` and `sizes` as [`take`] lays them out, and the words of the short
/// ones in each piece of work of [`RUNS_AT_A_TIME`] ranges. From
/// ProjectLeonida/mandy 16c121c5d (its `plan_chunks`).
fn plan_chunks(ranges: &[(usize, usize)], most: u64, these: &mut Vec<(usize, usize)>, sizes: &mut Vec<u64>) -> Vec<usize> {
    let mut words = Vec::with_capacity(ranges.len().div_ceil(RUNS_AT_A_TIME));
    for chunk in ranges.chunks(RUNS_AT_A_TIME) {
        let mut w = 0;
        for &(a, b) in chunk {
            if short(a, b - a) {
                w += (b - a) / 4;
            } else {
                cut_run((a, b), most, these, sizes);
            }
        }
        words.push(w);
    }
    words
}

/// Where sends of these sizes go: parts of at most `most` bytes (one longer
/// only for a single thing longer), each thing on 16 bytes. Returns, for
/// each, the part and the offset in it, and the bytes used of each part.
fn lay_out(sizes: impl IntoIterator<Item = u64>, most: u64) -> (Vec<(usize, u64)>, Vec<u64>) {
    let mut used = vec![0u64];
    let mut out = Vec::new();
    for bytes in sizes {
        let bytes = bytes.next_multiple_of(16);
        let last = used.len() - 1;
        if used[last] > 0 && used[last] + bytes > most {
            used.push(0);
        }
        let i = used.len() - 1;
        out.push((i, used[i]));
        used[i] += bytes;
    }
    (out, used)
}

/// Says that a send could not be made, the first times and then now and then.
fn failed(what: std::fmt::Arguments<'_>) {
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 16 || n.is_power_of_two() {
        tracing::error!(frame = crate::frame::current(), "no sends to copies in the card's memory: {what} ({n} times so far)");
    }
}

/// Takes what `dirty` sends up out of the CPU sides. `None` with nothing to
/// send, or (said) when the pass or the memory could not be made.
/// `sent_as`: the send's number in the order of the queue (with
/// `crate::shadow::card_writes_held`, which its triples are known by).
pub(super) fn take(host: &Host, dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)], sent_as: u64) -> Option<Own> {
    let began = std::time::Instant::now();
    if pass(host).is_none() {
        failed(format_args!("the pass that stores words could not be made"));
        return None;
    }
    // Runs of whole words of the copy: only those are pairs. (A byte beside
    // them in a word may be the card's.)
    let short = |&(a, b): &(usize, usize)| short(a, b - a);
    let most = most();
    // With `crate::shadow::card_writes_held`: the words put in under a
    // flight's writes, as triples.
    let triples: Vec<(crate::shadow::HeldPages, usize)> = if crate::shadow::card_writes_held() {
        dirty
            .iter()
            .map(|(shadow, _)| {
                let held = crate::shadow::held_back_take(shadow.id(), sent_as);
                let n = held.iter().map(|p| p.len()).sum();
                HELD_WORDS.fetch_add(n as u64, Ordering::Relaxed);
                (held, n)
            })
            .collect()
    } else {
        Vec::new()
    };
    // What goes where: each copy's runs (cut to `most`), then its pairs.
    let mut runs: Vec<Vec<(usize, usize)>> = Vec::with_capacity(dirty.len());
    let mut words: Vec<usize> = Vec::with_capacity(dirty.len());
    let mut sizes: Vec<u64> = Vec::new();
    // From ProjectLeonida/mandy 16c121c5d: the words of each piece of work,
    // counted in the same walk as the runs ([`chunk_layout`]).
    let chunked = chunk_layout();
    let mut chunk_words: Vec<Vec<usize>> = Vec::with_capacity(if chunked { dirty.len() } else { 0 });
    for (_, ranges) in dirty {
        let mut these = Vec::new();
        let w: usize = if chunked {
            let per = plan_chunks(ranges, most, &mut these, &mut sizes);
            let w = per.iter().sum();
            chunk_words.push(per);
            w
        } else {
            for &(a, b) in ranges.iter().filter(|r| !short(r)) {
                cut_run((a, b), most, &mut these, &mut sizes);
            }
            ranges.iter().filter(|r| short(r)).map(|r| (r.1 - r.0) / 4).sum()
        };
        if w > 0 {
            sizes.push(w as u64 * 8);
        }
        if let Some(t) = triples.get(runs.len()).filter(|t| t.1 > 0) {
            sizes.push(t.1 as u64 * 12);
        }
        // The jobs of the runs that go by the pass ([`run_pass_on`]).
        let jobs = these.iter().filter(|&&(a, n)| by_run_pass(a, n)).count();
        if jobs > 0 {
            sizes.push(jobs as u64 * 16);
        }
        runs.push(these);
        words.push(w);
    }
    if sizes.is_empty() {
        return None;
    }
    let (placed, used) = lay_out(sizes, most);
    let mut placed = placed.into_iter();
    let mut copies = Vec::with_capacity(dirty.len());
    for (i, (these, &w)) in runs.iter().zip(&words).enumerate() {
        let runs: Vec<_> = these
            .iter()
            .map(|&(a, n)| {
                let (p, at) = placed.next().unwrap_or_default();
                (a, p, at, n)
            })
            .collect();
        let pairs = if w > 0 {
            let (p, at) = placed.next().unwrap_or_default();
            (p, at, w as u32)
        } else {
            (0, 0, 0)
        };
        let held = match triples.get(i).filter(|t| t.1 > 0) {
            Some(t) => {
                let (p, at) = placed.next().unwrap_or_default();
                (p, at, t.1 as u32)
            }
            None => (0, 0, 0),
        };
        // (Only with the memory in one part, which the pass reads as one
        // buffer; the room laid out for the jobs is then left unused.)
        let one_part = used.len() == 1;
        let mut in_pass: Vec<bool> =
            runs.iter().map(|&(a, _, from, n)| one_part && by_run_pass(a, n) && u32::try_from(from + n as u64).is_ok()).collect();
        let mut pass = if these.iter().any(|&(a, n)| by_run_pass(a, n)) {
            let (p, at) = placed.next().unwrap_or_default();
            (p, at, in_pass.iter().filter(|&&b| b).count() as u32)
        } else {
            (0, 0, 0)
        };
        if u32::try_from(pass.1 + u64::from(pass.2) * 16).is_err() {
            in_pass.iter_mut().for_each(|b| *b = false);
            pass.2 = 0;
        }
        copies.push(Copy { runs, pairs, held, pass, in_pass });
    }
    let mut parts = Vec::with_capacity(used.len());
    for &bytes in &used {
        match part(host, bytes) {
            Some(made) => parts.push(made),
            None => {
                failed(format_args!("no memory of {} MB to send from", bytes >> 20));
                give_back(Memory(parts));
                return None;
            }
        }
    }
    let memory = Memory(parts);
    for (copy, t) in copies.iter().zip(&triples) {
        if copy.held.2 > 0 {
            let mut to = (memory.0[copy.held.0].data + copy.held.1 as usize) as *mut [u32; 3];
            for page in &t.0 {
                // SAFETY: the memory has room for them all where they were
                // placed, page after page.
                unsafe {
                    std::ptr::copy_nonoverlapping(page.as_ptr(), to, page.len());
                    to = to.add(page.len());
                }
            }
        }
    }
    // The pass's jobs ([`RUNS`]): offset in the copy, offset in the memory,
    // words.
    for copy in copies.iter().filter(|c| c.pass.2 > 0) {
        let mut to = (memory.0[copy.pass.0].data + copy.pass.1 as usize) as *mut [u32; 4];
        for (&(a, _, from, n), _) in copy.runs.iter().zip(&copy.in_pass).filter(|(_, by)| **by) {
            // SAFETY: the room laid out for this copy's jobs, 16 bytes each,
            // on 16 bytes, in the memory; the offsets fit (`in_pass`).
            unsafe {
                to.write([a as u32, from as u32, (n / 4) as u32, 0]);
                to = to.add(1);
            }
        }
    }
    let mut moves: Vec<(usize, usize, usize)> = Vec::new();
    let mut work: Vec<(usize, &[(usize, usize)], usize)> = Vec::new();
    for (i, ((shadow, ranges), copy)) in dirty.iter().zip(&copies).enumerate() {
        let from = shadow.card_data() as usize;
        for &(a, p, to, n) in &copy.runs {
            let dst = memory.0[p].data + to as usize;
            // With `VICTORY_SIDE_ZEROS`: pages of the CPU side never stored
            // hold zeros, written here instead of read from the side (which
            // would bring them into memory).
            match shadow.side_zero_runs(a, n) {
                None => moves.push((from + a, dst, n)),
                Some(parts) => {
                    for (x, y, zero) in parts {
                        if zero {
                            // SAFETY: inside the memory, which has room for
                            // the run where it was placed.
                            unsafe { std::ptr::write_bytes((dst + x) as *mut u8, 0, y - x) };
                            crate::shadow::ZERO_STATS[2].fetch_add((y - x) as u64, Ordering::Relaxed);
                        } else {
                            moves.push((from + a + x, dst + x, y - x));
                        }
                    }
                }
            }
        }
        // (80,000 runs of some words a frame: in pieces of work.)
        let mut to = memory.0[copy.pairs.0].data + copy.pairs.1 as usize;
        for (j, ranges) in ranges.chunks(RUNS_AT_A_TIME).enumerate() {
            let words: usize = match chunk_words.get(i) {
                Some(per) => per[j],
                None => ranges.iter().filter(|r| short(r)).map(|r| (r.1 - r.0) / 4).sum(),
            };
            if words > 0 {
                work.push((from, ranges, to));
                to += words * 8;
            }
        }
    }
    let mode = take_beside();
    // (`VICTORY_CARD_TAKE_ASYNC`: a published submission's take, which the
    // submitting thread leaves pending; its pairs, as the taking thread or
    // the check reads them.)
    let pairs_of = || -> Vec<(usize, Vec<(usize, usize)>, usize)> {
        work.iter().map(|&(from, ranges, to)| (from, ranges.iter().copied().filter(short).collect(), to)).collect()
    };
    let aside = mode == 1 && super::card_async::aside_now();
    let checked = super::card_async::check() && super::card_async::now();
    let pairs = if aside || checked { pairs_of() } else { Vec::new() };
    let expect = if checked {
        let sides = dirty
            .iter()
            .map(|(shadow, _)| {
                let (start, len) = shadow.span();
                (shadow.card_data() as usize, len as usize, start)
            })
            .collect();
        super::card_async::expect(&moves, &pairs, sides)
    } else {
        None
    };
    if aside {
        // Laid out, its memory made, its triples and jobs written here: the
        // pairs and the long copies, which only read the CPU sides, are made
        // by the taking thread, waited for as the copies beside are
        // ([`Own::settle`]).
        STATS[0].fetch_add(moves.iter().map(|m| m.2 as u64).sum(), Ordering::Relaxed);
        STATS[1].fetch_add(moves.len() as u64, Ordering::Relaxed);
        STATS[2].fetch_add(copies.iter().map(|c| u64::from(c.pairs.2)).sum(), Ordering::Relaxed);
        let shadows = dirty.iter().map(|d| d.0.clone()).collect();
        let aside = super::card_async::give(pairs, moves, shadows);
        STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
        return Some(Own { aside: Some(aside), beside: None, moved: Vec::new(), memory, copies, used, expect });
    }
    // (`VICTORY_BESIDE_OWN`: the long copies begun before the words are
    // scattered, beside them: the runs and the pairs go to places of their
    // own in the memory, and both only read the CPU sides.)
    let early = (mode == 1 && crate::shadow::beside_own()).then(|| {
        STATS[0].fetch_add(moves.iter().map(|m| m.2 as u64).sum(), Ordering::Relaxed);
        STATS[1].fetch_add(moves.len() as u64, Ordering::Relaxed);
        crate::shadow::copy_all_beside(std::mem::take(&mut moves))
    });
    let one = |i: usize| {
        let (from, ranges, to) = work[i];
        let mut to = to as *mut [u32; 2];
        for &(a, b) in ranges.iter().filter(|r| short(r)) {
            for offset in (a..b).step_by(4) {
                // SAFETY: inside the copy's mapping (its CPU side, which
                // the thread that asked, and waits, alone writes in these
                // ranges) and inside the memory, which has room for every
                // pair, a piece of work's behind the last one's.
                unsafe {
                    let word = ((from + offset) as *const u32).read_unaligned();
                    to.write([offset as u32, word]);
                    to = to.add(1);
                }
            }
        }
    };
    crate::land::each_under(work.len(), &one);
    if early.is_none() {
        STATS[0].fetch_add(moves.iter().map(|m| m.2 as u64).sum(), Ordering::Relaxed);
        STATS[1].fetch_add(moves.len() as u64, Ordering::Relaxed);
    }
    STATS[2].fetch_add(copies.iter().map(|c| u64::from(c.pairs.2)).sum(), Ordering::Relaxed);
    // From ProjectLeonida/mandy 7b907de52 (VICTORY_SEND_TAKE_BESIDE).
    let moved = if mode == 2 { moves.clone() } else { Vec::new() };
    let beside = if let Some(early) = early {
        Some(early)
    } else if mode == 0 {
        crate::shadow::copy_all(moves);
        None
    } else {
        Some(crate::shadow::copy_all_beside(moves))
    };
    STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    Some(Own { aside: None, beside, moved, memory, copies, used, expect })
}

/// Whether the long copies of [`take`] run beside and are waited for in
/// [`Own::settle`] alone (`VICTORY_SEND_TAKE_BESIDE` unset or `1`), for
/// `card_async`.
pub(super) fn takes_beside() -> bool {
    take_beside() == 1
}

impl Own {
    /// The bytes are all in the memory when this returns ([`take_beside`]):
    /// called before anything reads the memory, the card included (the list
    /// that sends them goes to the queue), and before the CPU sides they
    /// came from are written again. From ProjectLeonida/mandy 7b907de52.
    pub(super) fn settle(&self) {
        // (`VICTORY_CARD_TAKE_ASYNC=2`: the taking thread's part first.)
        if let Some(aside) = &self.aside {
            let began = std::time::Instant::now();
            aside.wait();
            STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        self.settle_beside();
        // (`VICTORY_CARD_TAKE_ASYNC_CHECK=1`: the bytes are all there.)
        if let Some(expect) = &self.expect {
            expect.verify();
        }
    }

    /// With `VICTORY_CARD_TAKE_ASYNC`: what the submitting thread leaves
    /// pending of this take, for its gate (`card_async::gate`).
    pub(super) fn pending(&self) -> Option<super::card_async::Wait> {
        if let Some(aside) = &self.aside {
            return Some(super::card_async::Wait::Taking(aside.taking()));
        }
        self.beside.clone().map(super::card_async::Wait::Beside)
    }

    fn settle_beside(&self) {
        let Some(beside) = &self.beside else {
            return;
        };
        let began = std::time::Instant::now();
        beside.join();
        STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
        if !self.moved.is_empty() {
            let mut bytes = 0;
            let same = self.moved.iter().all(|&(src, dst, len)| {
                bytes += len as u64;
                // SAFETY: both sides of a copy of `take`: a copy's CPU side
                // (the caller holds the copy) and the memory; no one writes
                // either now.
                unsafe { std::slice::from_raw_parts(src as *const u8, len) == std::slice::from_raw_parts(dst as *const u8, len) }
            });
            BESIDE_CHECK[0].fetch_add(1, Ordering::Relaxed);
            BESIDE_CHECK[1].fetch_add(bytes, Ordering::Relaxed);
            if !same {
                let n = BESIDE_CHECK[2].fetch_add(1, Ordering::Relaxed) + 1;
                if n <= 8 || n.is_power_of_two() {
                    tracing::warn!(n, "a submission's own bytes, copied beside, are not the bytes they came from when waited for (VICTORY_SEND_TAKE_BESIDE=check)");
                }
            }
        }
    }

    /// Records the sends into `list`; the copies that `looked` says are in
    /// `COPY_DEST`, the others in the common state. Those with a "before" are
    /// left readable by compute shaders.
    ///
    /// # Safety
    /// An open list of ours, whose compute state is set anew behind this.
    pub(super) unsafe fn record(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)],
        looked: impl Fn(&Shadow) -> bool,
        from: Option<&ID3D12Resource>,
    ) {
        // (With `crate::host::upq`: a copy of the memory in the card's,
        // which there is only of memory in one part, [`Own::source`].)
        let from = from.filter(|_| self.memory.0.len() == 1);
        let source = |part: usize| from.unwrap_or(&self.memory.0[part].buffer);
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let dest = D3D12_RESOURCE_STATE_COPY_DEST;
        // From ReTerryDavis/ReVIctory 925ac0a32: the chunks of a reserved
        // arena pool ([`Shadow::card_offset`]) are one buffer, which takes
        // its transitions once: what each needs, joined, per buffer.
        let mut buffers: Vec<(*mut std::ffi::c_void, &ID3D12Resource, bool, bool, bool)> = Vec::new();
        // The runs that go by the pass ([`run_pass_on`]): with the memory
        // in one part, into a copy that lies on 4 bytes of its buffer.
        let runs_pass = runs_pass(host).filter(|_| self.memory.0.len() == 1);
        let passed = |shadow: &Shadow, copy: &Copy| runs_pass.is_some() && copy.pass.2 > 0 && shadow.card_offset().is_multiple_of(4);
        for ((shadow, _), copy) in dirty.iter().zip(&self.copies) {
            let at = shadow.card_offset();
            let by_pass = passed(shadow, copy);
            let mut copy_commands = false;
            for (&(a, part, from, n), &in_pass) in copy.runs.iter().zip(&copy.in_pass) {
                if by_pass && in_pass {
                    continue;
                }
                copy_commands = true;
                // SAFETY: the caller's; live buffers, ranges inside them.
                unsafe { list.CopyBufferRegion(&shadow.buffer, at + a as u64, source(part), from, n as u64) };
            }
            let copied = looked(shadow) || copy_commands;
            let stored = copy.pairs.2 > 0 || copy.held.2 > 0 || by_pass;
            let hashed = shadow.card_sides().is_some_and(|(_, before, _)| before.is_some()) && (!copy.runs.is_empty() || stored);
            let raw = shadow.buffer.as_raw();
            match buffers.iter_mut().find(|b| b.0 == raw) {
                Some(b) => (b.2, b.3, b.4) = (b.2 | copied, b.3 | stored, b.4 | hashed),
                None => buffers.push((raw, &shadow.buffer, copied, stored, hashed)),
            }
        }
        let (mut first, mut last) = (Vec::new(), Vec::new());
        for &(_, buffer, copied, stored, hashed) in &buffers {
            let mut state = copied.then_some(dest);
            if stored {
                if let Some(was) = state {
                    first.push(transition(buffer, was, write));
                }
                state = Some(write);
            }
            if let Some(was) = state
                && hashed
            {
                last.push(transition(buffer, was, read));
            }
        }
        // SAFETY: the caller's; live objects.
        unsafe {
            if !first.is_empty() {
                list.ResourceBarrier(&first);
            }
            // The runs by the pass, after the copy commands (the barrier
            // above orders them) and before the pairs (a wait between, in
            // case a pair is a word of a run: the pairs were always last).
            if let Some(pass) = runs_pass
                && dirty.iter().zip(&self.copies).any(|((s, _), c)| passed(s, c))
            {
                list.SetComputeRootSignature(&pass.root);
                list.SetPipelineState(&pass.pso);
                list.SetComputeRootShaderResourceView(1, source(0).GetGPUVirtualAddress());
                for ((shadow, _), copy) in dirty.iter().zip(&self.copies).filter(|((s, _), c)| passed(s, c)) {
                    let (_, at, jobs) = copy.pass;
                    list.SetComputeRootUnorderedAccessView(2, shadow.buffer.GetGPUVirtualAddress() + shadow.card_offset());
                    const MOST: u32 = D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
                    let mut done = 0;
                    while done < jobs {
                        let n = (jobs - done).min(MOST);
                        let constants = [at as u32 + done * 16, n];
                        list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                        list.Dispatch(n, 1, 1);
                        done += n;
                        RUN_PASS[2].fetch_add(1, Ordering::Relaxed);
                    }
                    let (runs, bytes) = copy
                        .runs
                        .iter()
                        .zip(&copy.in_pass)
                        .filter(|(_, by)| **by)
                        .fold((0u64, 0u64), |(r, b), (run, _)| (r + 1, b + run.3 as u64));
                    RUN_PASS[0].fetch_add(runs, Ordering::Relaxed);
                    RUN_PASS[1].fetch_add(bytes, Ordering::Relaxed);
                }
                if self.copies.iter().any(|c| c.pairs.2 > 0 || c.held.2 > 0) {
                    let barrier = D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() };
                    list.ResourceBarrier(&[barrier]);
                }
            }
            if let Some(pass) = pass(host)
                && self.copies.iter().any(|c| c.pairs.2 > 0)
            {
                list.SetComputeRootSignature(&pass.root);
                list.SetPipelineState(&pass.pso);
                let mut bound = None;
                for ((shadow, _), copy) in dirty.iter().zip(&self.copies).filter(|(_, c)| c.pairs.2 > 0) {
                    let (part, at, words) = copy.pairs;
                    if bound != Some(part) {
                        bound = Some(part);
                        list.SetComputeRootShaderResourceView(1, source(part).GetGPUVirtualAddress());
                    }
                    list.SetComputeRootUnorderedAccessView(2, shadow.buffer.GetGPUVirtualAddress() + shadow.card_offset());
                    const MOST: u32 = 64 * D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
                    let mut done = 0;
                    while done < words {
                        let n = (words - done).min(MOST);
                        let constants = [at as u32 + done * 8, n];
                        list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                        list.Dispatch(n.div_ceil(64), 1, 1);
                        done += n;
                    }
                }
            }
            // Behind the pairs: a word a later refresh sent as a pair (the
            // CPU's side's, whose triple would then find another word) is
            // stored before the triple compares.
            if let Some(pass) = held_pass(host)
                && self.copies.iter().any(|c| c.held.2 > 0)
            {
                if self.copies.iter().any(|c| c.pairs.2 > 0) {
                    let barrier = D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() };
                    list.ResourceBarrier(&[barrier]);
                }
                list.SetComputeRootSignature(&pass.root);
                list.SetPipelineState(&pass.pso);
                for ((shadow, _), copy) in dirty.iter().zip(&self.copies).filter(|(_, c)| c.held.2 > 0) {
                    let (part, at, count) = copy.held;
                    list.SetComputeRootShaderResourceView(1, source(part).GetGPUVirtualAddress());
                    list.SetComputeRootUnorderedAccessView(2, shadow.buffer.GetGPUVirtualAddress() + shadow.card_offset());
                    const MOST: u32 = 64 * D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
                    let mut done = 0;
                    while done < count {
                        let n = (count - done).min(MOST);
                        let constants = [at as u32 + done * 12, n];
                        list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                        list.Dispatch(n.div_ceil(64), 1, 1);
                        done += n;
                    }
                }
            }
            if !last.is_empty() {
                list.ResourceBarrier(&last);
            }
        }
    }

    /// The memory and the bytes of it used, if it is in one part (as it is
    /// unless a submission sends more than [`most`]).
    pub(super) fn source(&self) -> Option<(&ID3D12Resource, u64)> {
        match (&self.memory.0[..], &self.used[..]) {
            ([part], [used]) => Some((&part.buffer, *used)),
            _ => None,
        }
    }

    /// The memory's bytes ([`Memory::bytes`]), for the frame limit.
    // From trustno1/VIctory-NVIDIA ebcb7ce69 (a published submission's
    // sends are counted before its plan exists).
    pub(super) fn bytes(&self) -> u64 {
        self.memory.bytes()
    }

    /// The memory, to be kept until the submission has run. (The copies
    /// given to the kept threads are waited for before it returns, if
    /// [`Own::settle`] has not.)
    pub(super) fn memory(self) -> Memory {
        self.settle();
        self.memory
    }
}

#[cfg(test)]
mod tests {
    use super::lay_out;

    /// By doubles from 8 MiB; with steps, past 64 MiB at most 64 MiB more
    /// than asked. From trustno1-coder/VIctory-NVIDIA 1ecaa98a9f.
    #[test]
    fn parts_past_64_mib_are_made_in_steps_of_it() {
        let made_size = |size, steps| super::made_size_from(size, steps, 8 << 20);
        const M: u64 = 1 << 20;
        for steps in [false, true] {
            assert_eq!(made_size(1, steps), 8 * M);
            assert_eq!(made_size(9 * M, steps), 16 * M);
            assert_eq!(made_size(64 * M, steps), 64 * M);
        }
        assert_eq!(made_size(129 * M, false), 256 * M);
        assert_eq!(made_size(129 * M, true), 192 * M);
        assert_eq!(made_size(65 * M, true), 128 * M);
        assert_eq!(made_size(320 * M, true), 320 * M);
    }

    /// The smallest part: 8 MiB unless asked, 512 KiB with the prelude
    /// batch, never under 64 KiB. From bymsec/victory-rx580 5108b97.
    #[test]
    fn smallest_part() {
        use super::{made_size_from, min_size_for};
        const K: u64 = 1 << 10;
        assert_eq!(min_size_for(None, false), 8 << 20);
        assert_eq!(min_size_for(None, true), 512 * K);
        assert_eq!(min_size_for(Some(256), false), 256 * K);
        assert_eq!(min_size_for(Some(1), true), 64 * K);
        assert_eq!(made_size_from(380 * K, false, 512 * K), 512 * K);
        assert_eq!(made_size_from(600 * K, true, 512 * K), 1024 * K);
    }

    /// One walk lays out the runs and counts each piece of work's words as
    /// the three walks did, across pieces of work with only runs, only
    /// words, and both. From ProjectLeonida/mandy 16c121c5d.
    #[test]
    fn one_walk_plans_as_the_three_walks() {
        use super::{RUNS_AT_A_TIME, cut_run, plan_chunks, short};
        let mut cursor = 0;
        let ranges: Vec<(usize, usize)> = (0..RUNS_AT_A_TIME * 3 + 19)
            .map(|i| {
                let len = if (RUNS_AT_A_TIME..2 * RUNS_AT_A_TIME).contains(&i) {
                    260
                } else {
                    [4, 8, 12, 252, 256, 257, 9000][i % 7]
                };
                let start = cursor + usize::from(i % 13 == 0);
                cursor = (start + len + 4).next_multiple_of(4);
                (start, start + len)
            })
            .collect();
        let most = 4096;
        let (mut these, mut sizes) = (Vec::new(), Vec::new());
        let per = plan_chunks(&ranges, most, &mut these, &mut sizes);
        let (mut want_these, mut want_sizes) = (Vec::new(), Vec::new());
        for &(a, b) in ranges.iter().filter(|&&(a, b)| !short(a, b - a)) {
            cut_run((a, b), most, &mut want_these, &mut want_sizes);
        }
        let want_per: Vec<usize> = ranges
            .chunks(RUNS_AT_A_TIME)
            .map(|c| c.iter().filter(|&&(a, b)| short(a, b - a)).map(|&(a, b)| (b - a) / 4).sum())
            .collect();
        assert_eq!((these, sizes), (want_these, want_sizes));
        assert_eq!(per, want_per);
        assert_eq!(per[1], 0, "the middle piece of work has runs only");
    }

    #[test]
    fn sends_lay_out_in_parts_of_at_most_most() {
        // One part while it fits; on 16 bytes.
        assert_eq!(lay_out([10, 20, 16], 1 << 10), (vec![(0, 0), (0, 16), (0, 48)], vec![64]));
        // A new part when the next would not fit; a thing longer than a part
        // has one of its own.
        let (at, used) = lay_out([600, 600, 2000, 16], 1024);
        assert_eq!(at, vec![(0, 0), (1, 0), (2, 0), (3, 0)]);
        assert_eq!(used, vec![608, 608, 2000, 16]);
        // Nothing: one empty part.
        assert_eq!(lay_out([], 1024), (vec![], vec![0]));
    }
}
