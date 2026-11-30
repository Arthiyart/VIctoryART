//! Diagnostics (`VICTORY_UPCOPY_CHECK=1`; off by default): whether what goes
//! up to a copy in the card's memory is older than what the card holds.
//!
//! What every send up rests on: outside ranges shaders may be writing, and
//! but for what the title wrote since, a copy's CPU side holds what its card
//! side holds. Two looks at that, both on the card:
//!
//! - **at each send**: a refresh tells what the CPU's side held before
//!   ([`note`]) and what it took. Ahead of the send, in its place on the
//!   queue, the card's words are compared with the former. A word the title
//!   did not change (both are equal) and the card holds another value of is
//!   one the send puts an older value over;
//! - **at rest**: every few seconds, when the flights were settled for the
//!   sweep and nothing is in the air, every copy is compared whole with its
//!   CPU side. A word that differs is one a later send would undo. The log
//!   line says which buffers, what stands on the card, on the CPU's side and
//!   in title memory, and whether the range was declared as written at all
//!   (if not: a shader writes through a view nobody declared) and fetched
//!   lately (if so: what came down was not what the card ended with).
//!
//! The looks cost memory and time (the bytes sent twice more, and each
//! copy read over the bus at rest): the check is not for runs that are timed.

use std::collections::{BTreeMap, HashMap};

use windows::Win32::Foundation::CloseHandle;

use super::*;
use crate::shadow::Shadow;

pub(crate) fn on() -> bool {
    mode() > 0
}

/// `VICTORY_UPCOPY_CHECK`: 0 (off), 1 (every look, the one above), 2 (the
/// cheap one, the stretch check, [`cheap`]).
fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_UPCOPY_CHECK").as_deref() {
        Ok("1") => 1,
        Ok("2") => 2,
        Ok("3") => 3,
        _ => 0,
    })
}

/// `=1`: the looks at rest and the lists' orders too.
pub(crate) fn full() -> bool {
    mode() == 1
}

/// `VICTORY_UPCOPY_CHECK=2`, the stretch check: the look at each send only,
/// in some submissions. With `=1` the game falls to about 1 fps from the
/// world's load on (runs vl0, vl1: 0.8-1.5 fps at ~6 000 draws, the card
/// "about 76% busy" with 50 ms a frame preparing): every refresh was kept
/// twice whole, every byte of it (~200 MB a frame) went into new upload
/// memory each submission and was read over the bus by the card, the fast
/// paths of the refresh were off, and the look at rest stood 9 s now and
/// then. Here:
///
/// - only some submissions are looked at: windows of [`SPAN`] in a row, one
///   in `VICTORY_UPCOPY_CHECK_EVERY` (default 8); the first of a window is
///   not counted (what it noted may lean on a refresh before the window);
///   outside the windows nothing is kept and the fast paths stay on;
/// - only pieces in ranges shaders were declared to write are kept (all the
///   older values `=1` found were there: vl0, 45 lines, all "declared");
/// - no look at rest, no look at the lists' orders.
///
/// The line "stretch check: N uploads checked, M with older card-written
/// words, W words (since the start; of them in the ranges sent: M2 uploads,
/// W2 words; ...)" (every 5 s, counted from the start: a run's last line is
/// its count) says how many sends of a copy were looked at, how many found
/// older values of the CPU's side over words the card had written in the
/// pieces refreshed (`=1`'s count), how many words; and the same within the
/// bytes the send copies up.
///
/// Measured (dormitory, 270 s with the stick, the median of 205-268 s):
/// stage 3 (`VICTORY_LATE_WAIT=3`, run det2) 95 sends, 9.84 M words, from
/// ~150 s on and 5-9 sends a 5 s in the dormitory, at 25.9 fps (vm0 without
/// the check: 26.5; det1, an earlier build, 25.8); stage 2 (det3) 0 at
/// 20.95 fps (vs2: 20.9); stage 3 with `VICTORY_LATE_WAIT_LISTS=64` (det4)
/// 0 at 20.8 fps (vm3b: 21.0): the two clean by eye are 0. Of the words, 0
/// lay in the bytes the sends copy up (det2): the CPU's side is older than
/// the card where pieces are refreshed, but these sends do not take it up.
pub(crate) fn cheap() -> bool {
    mode() >= 2
}

/// Submissions in a row looked at with [`cheap`].
const SPAN: u64 = 16;

fn every() -> u64 {
    static EVERY: OnceLock<u64> = OnceLock::new();
    *EVERY.get_or_init(|| {
        std::env::var("VICTORY_UPCOPY_CHECK_EVERY").ok().and_then(|v| v.parse().ok()).filter(|&n: &u64| n >= 1).unwrap_or(8)
    })
}

/// With [`cheap`]: whether refreshes are kept now (inside a window).
static SAMPLING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// With [`cheap`]: submissions recorded so far.
static RECORDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a refresh of offsets `[at, at + len)` of `copy` is to be kept
/// ([`note`]): with `=1` always; with `=2` inside a window, where shaders
/// were declared to write.
pub(crate) fn noting(copy: u64, at: usize, len: usize) -> bool {
    match mode() {
        1 => true,
        // `=3`: `=2` over every piece refreshed, not only where shaders were
        // declared to write (a write through a view nobody declared).
        // Measured behind the dormitory door (runs u3a, u3b at stage 3,
        // u3L with `VICTORY_LATE_WAIT_LISTS=64`, every window): 0 sends of
        // older values in 800,000 looked at, at about 15 fps.
        3 => SAMPLING.load(Ordering::Relaxed),
        2 => {
            SAMPLING.load(Ordering::Relaxed)
                && KNOWN.lock().unwrap_or_else(|e| e.into_inner()).get(&copy).is_some_and(|k| touches(&k.declared, at, at + len))
        }
        _ => false,
    }
}

/// Since the start: sends of a copy looked at, those that put older values
/// over words the card had written, the words.
/// (And of the words in what went up in the send: sends, words.)
static CHECKED: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// One dispatch looks at up to a piece: `words` words of the card's buffer
/// from `at`, beside `was` (what the CPU's side held when both were known to
/// be alike) and `new` (what the title has there now). Where the two are
/// equal and the card's word is another one, it is counted, and the first
/// found is kept: its offset, the card's value, the CPU's.
const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=5, b0), SRV(t0), SRV(t1), UAV(u0)"
cbuffer Look : register(b0) { uint at; uint words; uint was; uint now; uint found_at; };
ByteAddressBuffer card : register(t0);
ByteAddressBuffer cpu : register(t1);
RWByteAddressBuffer found : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= words) return;
    uint k = id.x * 4u, n;
    uint c = card.Load(at + k), w = cpu.Load(was + k);
    if (c == w || cpu.Load(now + k) != w) return;
    found.InterlockedAdd(found_at, 1u, n);
    if (n == 0u) found.Store3(found_at + 4u, uint3(at + k, c, w));
}
"#;

/// Bytes of an answer.
const ANSWER: u64 = 16;
const PIECE: usize = 64 << 10;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let code = compile(SOURCE, windows::core::s!("main"), windows::core::s!("cs_5_1")).ok()?;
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
            Some(Pass { root, pso })
        }
    })
    .as_ref()
}

/// A piece a refresh took: its offset in the copy, what the CPU's side held
/// and what it holds now.
pub(crate) struct Taken {
    at: usize,
    was: Vec<u8>,
    new: Vec<u8>,
    /// Whether the piece goes up whole ([`note`]); else only runs of dwords
    /// the title changed do ([`note_runs`]).
    sent: bool,
    /// What took it ([`note`], [`note_runs`]).
    how: &'static str,
    /// For a look at runs alone: the title's bytes that went up in them.
    title: Option<Vec<u8>>,
}

/// Refreshes since the last send, per copy (by its number).
static NOTED: Mutex<BTreeMap<u64, Vec<Taken>>> = Mutex::new(BTreeMap::new());

/// At most this much is looked at per submission.
const MOST: usize = 128 << 20;

/// Offsets `[at, at + was.len())` of `copy`'s CPU side held `was` and hold
/// `new` from here on. (Whole words: a word only partly in it is left out.)
pub(crate) fn note(copy: u64, at: usize, was: &[u8], new: &[u8]) {
    note_as(copy, at, was, new, true, "whole", None);
}

/// As [`note`], for a piece of which only `runs` (offsets in it) go up: a
/// refresh that compares a page and sends the dwords that changed, the
/// title's bytes put in under a flight's writes (`under`). Each run is of
/// dwords the title changed, which the look never counts (it counts words
/// the title did not change): such a piece is looked at only for the words
/// beside the runs, which do not go up, and counted on a line of its own
/// ("not sent"). Until 28 Nov such pieces were noted as sent whole: under a
/// flight's writes, which have not landed, the card holds what its shaders
/// wrote and the CPU's side does not yet, and every such word was counted
/// as an older value sent up although none went (runs vl0, vl1).
pub(crate) fn note_runs(copy: u64, at: usize, was: &[u8], new: &[u8], runs: &[(usize, usize)], under: bool) {
    if let [(0, n)] = runs
        && *n >= was.len()
    {
        return note(copy, at, was, new);
    }
    note_as(copy, at, was, new, false, if under { "beside runs under writes" } else { "beside runs of a refresh" }, None);
    // The runs themselves go up over whatever the card holds there: where
    // that is not what the CPU's side held before (a shader wrote the word
    // and it has not come back), the title's value goes over the shader's.
    // Looked at as a piece of its own whose words outside the runs are
    // left out (another value than `was`), and whose words in them are
    // counted where the card's is not `was`.
    let n = was.len().min(new.len());
    let mut over = vec![0u8; n];
    for (o, w) in over.iter_mut().zip(was) {
        *o = !*w;
    }
    let mut any = false;
    for &(r, m) in runs {
        let (r, e) = (r.min(n), (r + m).min(n));
        over[r..e].copy_from_slice(&was[r..e]);
        any |= r < e;
    }
    if any {
        // With `crate::shadow::card_writes_held` the words of runs under
        // writes go up only where the card holds `was`: those counted here
        // are the ones held back, not sent.
        let held = under && crate::shadow::card_writes_held();
        let how = match (under, held) {
            (true, true) => "runs under writes, held back from over the card's",
            (true, false) => "runs under writes, over the card's",
            _ => "runs of a refresh, over the card's",
        };
        note_as(copy, at, &was[..n], &over, !held, how, Some(&new[..n]));
    }
}

fn note_as(copy: u64, at: usize, was: &[u8], new: &[u8], sent: bool, how: &'static str, title: Option<&[u8]>) {
    let skip = at.wrapping_neg() & 3;
    let n = was.len().min(new.len()).saturating_sub(skip) & !3;
    if n == 0 {
        return;
    }
    let at = at + skip;
    let (mut was, new) = (was[skip..skip + n].to_vec(), new[skip..skip + n].to_vec());
    let title = title.map(|t| t[skip..skip + n].to_vec());
    let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    let noted = noted.entry(copy).or_default();
    // What was noted before in this submission has not gone up yet: the card
    // knows what stood there before that. And what it took is not what goes
    // up where this took it again.
    for t in noted.iter_mut() {
        let (a, b) = (at.max(t.at), (at + n).min(t.at + t.was.len()));
        if a < b {
            was[a - at..b - at].copy_from_slice(&t.was[a - t.at..b - t.at]);
            // (Not into or out of a look at runs alone, whose `new` is
            // made up: [`note_runs`].)
            if !how.ends_with(" the card's") && !t.how.ends_with(" the card's") {
                t.new[a - t.at..b - t.at].copy_from_slice(&new[a - at..b - at]);
            }
        }
    }
    noted.push(Taken { at, was, new, sent, how, title });
}

/// A submission's look at what it sends up, until it has run.
pub(super) struct Looks {
    found: (ID3D12Resource, usize),
    _bytes: ID3D12Resource,
    /// Per answer: the copy, the bytes looked at, whether they went up, and
    /// what took them.
    of: Vec<(std::sync::Arc<Shadow>, usize, bool, &'static str, Option<(usize, Vec<u8>)>)>,
}

/// Per copy, since the last line: sends looked at, their bytes, words an
/// older value went over, and the first few of them.
#[derive(Default)]
struct Stale {
    looked: u64,
    bytes: u64,
    sends: u64,
    words: u64,
    some: Vec<String>,
}

/// By the copy's span, and whether the pieces went up whole.
static STALE: Mutex<BTreeMap<(u64, u64, bool), Stale>> = Mutex::new(BTreeMap::new());

/// Records the looks at what `dirty` sends up into `list`, ahead of the
/// sends.
pub(super) fn record(
    host: &Host,
    list: &ID3D12GraphicsCommandList,
    dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)],
) -> Option<Looks> {
    let mut noted = std::mem::take(&mut *NOTED.lock().unwrap_or_else(|e| e.into_inner()));
    if cheap() {
        // What was noted came after the last record; counted when the one
        // before it was in the window too.
        let i = RECORDS.fetch_add(1, Ordering::Relaxed);
        let period = SPAN * every();
        SAMPLING.store(i % period < SPAN, Ordering::Relaxed);
        if i == 0 || !(1..SPAN).contains(&((i - 1) % period)) {
            return None;
        }
    }
    // Each piece with the parts of it that go up in this send.
    let mut all: Vec<(std::sync::Arc<Shadow>, Taken, Vec<(usize, usize)>)> = Vec::new();
    let mut total = 0;
    for (shadow, ranges) in dirty {
        let mut sent = ranges.clone();
        join_ranges(&mut sent, []);
        for t in noted.remove(&shadow.id()).unwrap_or_default() {
            let end = t.at + t.was.len();
            let first = sent.partition_point(|r| r.1 <= t.at);
            let parts: Vec<(usize, usize)> = sent[first..]
                .iter()
                .take_while(|r| r.0 < end)
                .map(|r| (r.0.max(t.at).next_multiple_of(4), r.1.min(end) & !3))
                .filter(|(a, b)| a < b)
                .collect();
            total += 2 * t.was.len();
            if total <= MOST {
                all.push((shadow.clone(), t, parts));
            }
        }
    }
    if all.is_empty() {
        return None;
    }
    let pass = pass(host)?;
    let (bytes, to) = host.shared_buffer(total.min(MOST) as u64)?;
    // Two answers a piece: the piece whole, the parts of it sent.
    let size = (all.len() as u64 * 2 * ANSWER).next_multiple_of(256);
    let (found, answers) = host.shared_buffer(size)?;
    // SAFETY: mappings of the sizes asked for; an open list, whose compute
    // state is set whole by what follows; live buffers, the ranges in them.
    unsafe {
        std::ptr::write_bytes(answers, 0, size as usize);
        list.SetComputeRootSignature(&pass.root);
        list.SetPipelineState(&pass.pso);
        list.SetComputeRootShaderResourceView(2, bytes.GetGPUVirtualAddress());
        list.SetComputeRootUnorderedAccessView(3, found.GetGPUVirtualAddress());
        let mut at = 0usize;
        for (i, (shadow, taken, parts)) in all.iter().enumerate() {
            let n = taken.was.len();
            std::ptr::copy_nonoverlapping(taken.was.as_ptr(), to.add(at), n);
            std::ptr::copy_nonoverlapping(taken.new.as_ptr(), to.add(at + n), n);
            list.SetComputeRootShaderResourceView(1, shadow.buffer.GetGPUVirtualAddress());
            let constants = [taken.at as u32, (n / 4) as u32, at as u32, (at + n) as u32, (2 * i as u64 * ANSWER) as u32];
            list.SetComputeRoot32BitConstants(0, 5, constants.as_ptr().cast(), 0);
            list.Dispatch((n / 4).div_ceil(64) as u32, 1, 1);
            for &(a, b) in parts {
                let k = a - taken.at;
                let constants = [a as u32, ((b - a) / 4) as u32, (at + k) as u32, (at + n + k) as u32, ((2 * i + 1) as u64 * ANSWER) as u32];
                list.SetComputeRoot32BitConstants(0, 5, constants.as_ptr().cast(), 0);
                list.Dispatch(((b - a) / 4).div_ceil(64) as u32, 1, 1);
            }
            at += 2 * n;
        }
        // The sends come after the looks.
        let mut seen = std::collections::HashSet::new();
        let done: Vec<D3D12_RESOURCE_BARRIER> = all
            .iter()
            .filter(|(s, ..)| seen.insert(std::sync::Arc::as_ptr(s) as usize))
            .map(|(s, ..)| transition(&s.buffer, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST))
            .collect();
        list.ResourceBarrier(&done);
    }
    Some(Looks {
        found: (found, answers as usize),
        _bytes: bytes,
        of: all.into_iter().map(|(s, t, _)| (s, t.was.len(), t.sent, t.how, t.title.map(|b| (t.at, b)))).collect(),
    })
}

impl Looks {
    /// Whether `shadow` was looked at: it is left in `COPY_DEST`.
    pub(super) fn hold(&self, shadow: &Shadow) -> bool {
        self.of.iter().any(|(s, ..)| s.id() == shadow.id())
    }

    /// The submission has run: what it found is counted.
    pub(super) fn read(self) {
        // SAFETY: the mapping holds an answer for each; the card has run.
        let both = unsafe { std::slice::from_raw_parts(self.found.1 as *const [[u32; 4]; 2], self.of.len()) };
        // Per send of a copy: words older values went over, in the pieces
        // whole and in what was sent of them.
        let mut sends: BTreeMap<u64, (u64, u64)> = BTreeMap::new();
        for ((shadow, ..), [whole, sent]) in self.of.iter().zip(both) {
            let e = sends.entry(shadow.id()).or_default();
            *e = (e.0 + u64::from(whole[0]), e.1 + u64::from(sent[0]));
        }
        CHECKED[0].fetch_add(sends.len() as u64, Ordering::Relaxed);
        CHECKED[1].fetch_add(sends.values().filter(|w| w.0 > 0).count() as u64, Ordering::Relaxed);
        CHECKED[2].fetch_add(sends.values().map(|w| w.0).sum(), Ordering::Relaxed);
        CHECKED[3].fetch_add(sends.values().filter(|w| w.1 > 0).count() as u64, Ordering::Relaxed);
        CHECKED[4].fetch_add(sends.values().map(|w| w.1).sum(), Ordering::Relaxed);
        stretch_line();
        let answers: Vec<[u32; 4]> = both.iter().map(|b| b[0]).collect();
        let mut stale = STALE.lock().unwrap_or_else(|e| e.into_inner());
        for ((shadow, bytes, sent, how, title), &[words, at, card, cpu]) in self.of.iter().zip(&answers) {
            let (start, len) = shadow.span();
            let e = stale.entry((start, len, *sent)).or_default();
            e.looked += 1;
            e.bytes += *bytes as u64;
            if words > 0 {
                e.sends += 1;
                e.words += u64::from(words);
                // The title's word that went up there, and who put it into
                // title memory ([`wrote`]).
                let whence = title
                    .as_ref()
                    .and_then(|(from, b)| {
                        let k = (at as usize).checked_sub(*from)?;
                        let w = u32::from_le_bytes(b.get(k..k + 4)?.try_into().ok()?);
                        Some(format!("; title {w:#x}, {}", source_of(shadow.span().0 as usize + at as usize, w)))
                    })
                    .unwrap_or_default();
                if e.some.len() < 4 {
                    e.some.push(format!(
                        "{words} words from +{at:#x} (card {card:#x}, CPU side had {cpu:#x}{whence}; {how}; {})",
                        known(shadow.id(), at as usize)
                    ));
                }
            }
        }
        line(&mut stale);
    }
}

/// Every 5 s: [`CHECKED`].
fn stretch_line() {
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static LAST: Mutex<[u64; 5]> = Mutex::new([0; 5]);
    let now = now_ms();
    let said = SAID.load(Ordering::Relaxed);
    if now < said + 5000 || SAID.compare_exchange(said, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let all = CHECKED.each_ref().map(|c| c.load(Ordering::Relaxed));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let since: [u64; 5] = std::array::from_fn(|k| all[k] - last[k]);
    *last = all;
    tracing::info!(
        frame = crate::frame::current(),
        "stretch check: {} uploads checked, {} with older card-written words, {} words (since the start; of them in the ranges \
         sent: {} uploads, {} words; the last 5 s: {}, {}, {}, sent {}, {}; VICTORY_UPCOPY_CHECK={}{})",
        all[0],
        all[1],
        all[2],
        all[3],
        all[4],
        since[0],
        since[1],
        since[2],
        since[3],
        since[4],
        mode(),
        if cheap() { format!(", windows of {SPAN} submissions, one in {}", every()) } else { String::new() },
    );
}

/// Once a second: what was found since.
fn line(stale: &mut BTreeMap<(u64, u64, bool), Stale>) {
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = now_ms();
    let said = SAID.load(Ordering::Relaxed);
    if now < said + 1000 || SAID.compare_exchange(said, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let all = std::mem::take(stale);
    let sum = |sent: bool, f: fn(&Stale) -> u64| all.iter().filter(|(k, _)| k.2 == sent).map(|(_, s)| f(s)).sum::<u64>();
    tracing::info!(
        frame = crate::frame::current(),
        "up-copy check: {} pieces ({} KB) sent up again in {} buffers; {} of them put an older value over {} words the card had written; beside runs sent, not sent: {} pieces ({} KB), {} words the card's",
        sum(true, |s| s.looked),
        sum(true, |s| s.bytes) >> 10,
        all.keys().filter(|k| k.2).count(),
        sum(true, |s| s.sends),
        sum(true, |s| s.words),
        sum(false, |s| s.looked),
        sum(false, |s| s.bytes) >> 10,
        sum(false, |s| s.words),
    );
    let mut worst: Vec<_> = all.into_iter().filter(|(_, s)| s.words > 0).collect();
    worst.sort_by_key(|(_, s)| std::cmp::Reverse(s.words));
    for ((start, len, sent), s) in worst.into_iter().take(12) {
        if sent {
            tracing::warn!(
                "up-copy check: older values sent up to {start:#x}+{len:#x}: {} words in {} pieces: {}",
                s.words,
                s.sends,
                s.some.join(", ")
            );
        } else {
            tracing::info!(
                "up-copy check: not sent, the card's differs from the CPU side's beside runs sent up to {start:#x}+{len:#x}: {} words in {} pieces: {}",
                s.words,
                s.sends,
                s.some.join(", ")
            );
        }
    }
}

/// Of a copy: the ranges shaders were declared to write (joined), and the
/// frame each piece was last fetched in.
#[derive(Default)]
struct Known {
    declared: Vec<(usize, usize)>,
    fetched: HashMap<usize, u64>,
}

static KNOWN: Mutex<BTreeMap<u64, Known>> = Mutex::new(BTreeMap::new());

/// Offsets `[from, to)` of a copy were declared as written.
pub(super) fn declared(copy: u64, from: usize, to: usize) {
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    let known = known.entry(copy).or_default();
    if !known.declared.iter().any(|r| r.0 <= from && to <= r.1) {
        join_ranges(&mut known.declared, [(from, to)]);
    }
}

/// A piece from offset `at` on of a copy was fetched.
pub(super) fn fetched(copy: u64, at: usize) {
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    known.entry(copy).or_default().fetched.insert(at / PIECE, crate::frame::current());
}

/// Keeps what is known of the copies `live` names and lets the rest go: an
/// id is never given to another copy, so what was known of a copy that is
/// gone is never asked for again. trustno1 8e9f11d6
/// (DiosET3RN0).
fn forget_gone(known: &mut BTreeMap<u64, Known>, live: impl IntoIterator<Item = u64>) {
    let live: std::collections::HashSet<u64> = live.into_iter().collect();
    known.retain(|copy, _| live.contains(copy));
}

fn known(copy: u64, at: usize) -> String {
    let all = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    let Some(known) = all.get(&copy) else {
        return "no shader was declared to write the buffer".into();
    };
    if !touches(&known.declared, at, at + 4) {
        return "never declared as written there".into();
    }
    // (Fetched pieces begin where title memory's do; the copy may begin
    // inside one.)
    let last = [at / PIECE, (at / PIECE).saturating_sub(1)].iter().filter_map(|p| known.fetched.get(p)).max().copied();
    match last {
        Some(frame) => format!("declared; last fetched {} frames ago", crate::frame::current().saturating_sub(frame)),
        None => "declared; never fetched".into(),
    }
}

/// Reads of title memory through one copy while a flight in the air may
/// write it through another: (reader, writer) by their spans: how often, the
/// last range they share, and what the two are (once).
type Crossed = BTreeMap<((u64, u64), (u64, u64)), (u64, usize, usize, String)>;
static CROSSED: Mutex<(u64, Crossed, u64)> = Mutex::new((0, BTreeMap::new(), 0));

/// Flights are in the air and `runs` are about to be prepared: which
/// refreshes of theirs read title memory that a flight may be writing through
/// another copy of it. Such a refresh takes what was there before the flight
/// (nothing waits for it), and no later one knows that it was too early but
/// for the landing's own write. Those `crate::host::cross` takes from the
/// writer on the card (`VICTORY_CROSS_CARD=1`) are counted apart.
pub(super) fn reads(runs: &[&HostList]) {
    let mut writes: Vec<(std::sync::Arc<Shadow>, usize, usize)> = Vec::new();
    let mut all = Vec::new();
    for item in &super::line().line {
        if let Late::Run(flight) = item {
            for (shadow, ranges) in &flight.back {
                writes.extend(ranges.iter().map(|&(a, b)| (shadow.clone(), a, b)));
                join_ranges(&mut all, ranges.iter().copied());
            }
        }
    }
    if writes.is_empty() {
        return;
    }
    let mut crossed = CROSSED.lock().unwrap_or_else(|e| e.into_inner());
    for list in runs {
        for step in &list.deferred().copies {
            let Step::Refresh(shadow, at, len) = step else {
                continue;
            };
            let (from, to) = (*at, *at + *len);
            if !touches(&all, from, to) {
                continue;
            }
            for (writer, a, b) in &writes {
                if *a < to && from < *b && !std::sync::Arc::ptr_eq(writer, shadow) {
                    let (lo, hi) = ((*a).max(from), (*b).min(to));
                    if super::cross::on() && super::cross::why_not(shadow, writer, lo, hi) == 0 {
                        crossed.2 += 1;
                        continue;
                    }
                    let e = crossed.1.entry((shadow.span(), writer.span())).or_default();
                    if e.3.is_empty() {
                        e.3 = format!(
                            "reader: {}; writer: {}; left by the cross switch as {}",
                            what_copy(shadow, lo, hi, false),
                            what_copy(writer, lo, hi, true),
                            super::cross::why_not(shadow, writer, lo, hi)
                        );
                    }
                    *e = (e.0 + 1, lo, hi, std::mem::take(&mut e.3));
                }
            }
        }
    }
    let now = now_ms();
    if now < crossed.0 + 4000 {
        return;
    }
    crossed.0 = now;
    if super::cross::on() {
        tracing::info!("up-copy check: {} refreshes over flights' writes through another copy taken from it on the card (VICTORY_CROSS_CARD)", crossed.2);
        crossed.2 = 0;
    }
    let mut all: Vec<_> = std::mem::take(&mut crossed.1).into_iter().collect();
    all.sort_by_key(|(_, e)| std::cmp::Reverse(e.0));
    for (((r, rn), (w, wn)), (n, a, b, what)) in all.into_iter().take(12) {
        tracing::warn!(
            "up-copy check: {n} refreshes of {r:#x}+{rn:#x} read title memory that flights in the air may write through              {w:#x}+{wn:#x} (the last at {a:#x}..{b:#x}); {what}"
        );
    }
}

/// A copy in short, and who asked for `[from, to)` of it (read or written).
fn what_copy(shadow: &Shadow, from: usize, to: usize, write: bool) -> String {
    format!(
        "{}{}{}{}{}; asked by {}",
        if shadow.is_window() { "a window" } else { "a buffer's copy" },
        if shadow.carded() { ", on the card" } else { ", in the PC's memory" },
        if shadow.in_place() { ", in place" } else { "" },
        if shadow.written() { ", written by shaders" } else { "" },
        if shadow.writes_pending_in(from, to) { ", its own flights write there" } else { "" },
        askers(shadow.id(), from, to, write)
    )
}

thread_local! {
    /// What asks for copies on this thread now: how, and the pipeline.
    static ASKER: std::cell::RefCell<(&'static str, std::sync::Arc<str>)> = std::cell::RefCell::new(("", std::sync::Arc::from("")));
}

/// A draw or dispatch with the pipeline named `name` binds its views.
pub(crate) fn user(name: &str) {
    ASKER.with_borrow_mut(|a| {
        if &*a.1 != name {
            a.1 = std::sync::Arc::from(name);
        }
        a.0 = "views";
    });
}

/// What it asks for next: "vertex", "index", "indirect".
pub(crate) fn kind(kind: &'static str) {
    ASKER.with_borrow_mut(|a| a.0 = kind);
}

/// Per copy (by number): ranges asked for, written or read, how, by which
/// pipeline (the last 24 kinds).
type Asks = HashMap<u64, Vec<(usize, usize, bool, &'static str, std::sync::Arc<str>)>>;
static ASKS: Mutex<Option<Asks>> = Mutex::new(None);

/// `[from, from + len)` of the copy `copy` is refreshed or declared written.
pub(crate) fn asked(copy: u64, from: usize, len: usize, write: bool) {
    let (kind, name) = ASKER.with_borrow(|a| (a.0, a.1.clone()));
    let mut asks = ASKS.lock().unwrap_or_else(|e| e.into_inner());
    let v = asks.get_or_insert_with(HashMap::new).entry(copy).or_default();
    if let Some(e) = v.iter_mut().find(|e| e.2 == write && e.3 == kind && e.4 == name) {
        (e.0, e.1) = (e.0.min(from), e.1.max(from + len));
        return;
    }
    if v.len() >= 24 {
        v.remove(0);
    }
    v.push((from, from + len, write, kind, name));
}

fn askers(copy: u64, from: usize, to: usize, write: bool) -> String {
    let asks = ASKS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(v) = asks.as_ref().and_then(|a| a.get(&copy)) else {
        return "nobody known".into();
    };
    let found: Vec<String> = v
        .iter()
        .filter(|e| e.2 == write && e.0 < to && from < e.1)
        .rev()
        .take(4)
        .map(|e| format!("{} {:#x}..{:#x} {}", e.3, e.0, e.1, e.4))
        .collect();
    if found.is_empty() { "nobody known over it".into() } else { found.join(" | ") }
}

/// The title's buffer copies that are out of their place in a submission:
/// by what is wrong, bytes and destination: how often, the last source, and
/// (for shader writes) how much was declared.
type Misplaced = BTreeMap<(&'static str, usize, usize), (u64, usize, usize)>;
static MISPLACED: Mutex<(u64, Misplaced)> = Mutex::new((0, BTreeMap::new()));

/// A submission is about to be prepared: its title buffer copies are done on
/// the CPU then, all of them before the first of its draws runs. Where that
/// is not the order of its lists: what an earlier draw of it reads of the
/// destination, or shaders of it write there, or an earlier copy of it put
/// there for what lies between; and a source that shaders of it write first.
pub(super) fn order(runs: &[&HostList]) {
    let (mut read, mut written, mut copied): (Vec<(usize, usize)>, Vec<(usize, usize)>, Vec<(usize, usize)>) =
        (Vec::new(), Vec::new(), Vec::new());
    let meets = |all: &[(usize, usize)], from: usize, to: usize| all.iter().rev().find(|r| r.0 < to && from < r.1).copied();
    let mut misplaced = MISPLACED.lock().unwrap_or_else(|e| e.into_inner());
    for list in runs {
        for step in &list.deferred().copies {
            match step {
                Step::Refresh(_, at, len) => read.push((*at, *at + *len)),
                Step::GpuWrite(_, at, len) => written.push((*at, *at + *len)),
                &Step::Copy(dst, src, len) => {
                    let mut say = |what: &'static str, range: (usize, usize)| {
                        let e = misplaced.1.entry((what, len, dst)).or_default();
                        *e = (e.0 + 1, src, range.1 - range.0);
                    };
                    if let Some(r) = meets(&written, src, src + len) {
                        say("its source is declared written earlier in the submission", r);
                    }
                    if let Some(r) = meets(&written, dst, dst + len) {
                        say("its destination is declared written earlier in the submission", r);
                    }
                    if let Some(r) = meets(&copied, dst, dst + len) {
                        say("its destination is copied to earlier in the submission", r);
                    } else if let Some(r) = meets(&read, dst, dst + len) {
                        say("its destination is read earlier in the submission", r);
                    }
                    copied.push((dst, dst + len));
                }
                _ => {}
            }
        }
    }
    let now = now_ms();
    if now < misplaced.0 + 4000 {
        return;
    }
    misplaced.0 = now;
    let mut all: Vec<_> = std::mem::take(&mut misplaced.1).into_iter().collect();
    all.sort_by_key(|(_, e)| std::cmp::Reverse(e.0));
    let mut kinds: BTreeMap<&str, (u64, u64)> = BTreeMap::new();
    for ((what, len, _), (n, ..)) in &all {
        let e = kinds.entry(what).or_default();
        *e = (e.0 + n, e.1 + n * *len as u64);
    }
    for (what, (n, bytes)) in kinds {
        tracing::warn!("up-copy check, copies out of place: {n} ({bytes} bytes): {what}");
    }
    for ((what, len, dst), (n, src, declared)) in all.into_iter().take(16) {
        tracing::warn!("up-copy check, a copy out of place: {n} times {len:#x} bytes from {src:#x} to {dst:#x}: {what} ({declared:#x} bytes there)");
    }
}

/// A run of words that differ at rest.
struct Differs {
    shadow: std::sync::Arc<Shadow>,
    at: usize,
    len: usize,
    words: u32,
}

/// Nothing is in the air, and nothing is sent meanwhile (the submission
/// lock is held): compares every copy in the card's memory with its CPU
/// side, every few seconds.
pub(super) fn at_rest(host: &Host) {
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = now_ms();
    if now < LAST.load(Ordering::Relaxed) + 4000 {
        return;
    }
    let began = std::time::Instant::now();
    if look(host).is_none() {
        tracing::warn!("up-copy check: the look at rest could not be made");
    }
    look_for_stale();
    tracing::info!(ms = began.elapsed().as_millis(), "up-copy check: the look at rest is done");
    LAST.store(now_ms(), Ordering::Relaxed);
}

/// At rest: copies of title memory, whatever reads them (meshes too), that
/// are not what title memory holds although nothing told that it changed: a
/// refresh will not bring them up to date.
fn look_for_stale() {
    const MOST: usize = 1 << 30;
    let mut by: BTreeMap<(u64, u64), (bool, u64, usize, Vec<String>)> = BTreeMap::new();
    let compared = crate::shadow::stale_pages(MOST, &mut |shadow, page, words, (at, copy, title)| {
        let e = by.entry(shadow.span()).or_insert((shadow.carded(), 0, 0, Vec::new()));
        e.1 += words as u64;
        e.2 += 1;
        if e.3.len() < 4 {
            e.3.push(format!("{words} words in the 64 KiB at {page:#x} (the first at {at:#x}: the copy {copy:#x}, title memory {title:#x})"));
        }
    });
    tracing::info!(
        "up-copy check at rest: {} MB of copies held for unchanged compared with title memory, {} copies are stale",
        compared >> 20,
        by.len()
    );
    let mut by: Vec<_> = by.into_iter().collect();
    by.sort_by_key(|(_, e)| std::cmp::Reverse(e.1));
    for ((start, len), (carded, words, pages, some)) in by.into_iter().take(16) {
        tracing::warn!(
            "up-copy check at rest, stale: {start:#x}+{len:#x} ({}): {words} words in {pages} pages are not title memory's, and nothing \
             told of it: {}",
            if carded { "on the card" } else { "in PC memory" },
            some.join("; ")
        );
    }
}

/// Sends `list` (recorded by `f`) and waits for it.
fn run(host: &Host, f: impl FnOnce(&ID3D12GraphicsCommandList)) -> Option<()> {
    let (allocator, list) = host.make_prelude()?;
    // SAFETY: objects of our own, waited for before they go.
    unsafe {
        allocator.Reset().ok()?;
        list.Reset(&allocator, None).ok()?;
        f(&list);
        list.Close().ok()?;
        let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
        let event = CreateEventW(None, false, false, None).ok()?;
        host.queue.ExecuteCommandLists(&[Some(list.cast().ok()?)]);
        let done = host.queue.Signal(&fence, 1).and_then(|()| fence.SetEventOnCompletion(1, event));
        if done.is_ok() {
            WaitForSingleObject(event, INFINITE);
        }
        let _ = CloseHandle(event);
        done.ok()
    }
}

/// The words that differ.
fn look(host: &Host) -> Option<u64> {
    let copies = crate::shadow::carded_copies();
    // (Before anything that can fail. Nothing declares or fetches meanwhile:
    // what is known of copies that are gone is let go, or `KNOWN` would keep
    // an entry per copy ever written.)
    {
        let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
        forget_gone(&mut known, copies.iter().map(|s| s.id()));
    }
    let pass = pass(host)?;
    // (copy, offset, bytes)
    let mut pieces: Vec<(std::sync::Arc<Shadow>, usize, usize)> = Vec::new();
    for shadow in &copies {
        // A CPU side in plain memory (`crate::shadow::plain_sides`) the card
        // cannot read, so cannot compare with: passed over.
        if shadow.plain_side() {
            continue;
        }
        // What has not gone up yet differs rightly.
        let dirty = shadow.card_dirty_now();
        let len = shadow.span().1 as usize & !3;
        for at in (0..len).step_by(PIECE) {
            let n = PIECE.min(len - at);
            if !dirty.iter().any(|&(a, b)| a < at + n && b > at) {
                pieces.push((shadow.clone(), at, n));
            }
        }
    }
    if pieces.is_empty() {
        return Some(0);
    }
    let size = (pieces.len() as u64 * ANSWER).next_multiple_of(256);
    let (found, answers) = host.shared_buffer(size)?;
    // SAFETY: a mapping of that size.
    unsafe { std::ptr::write_bytes(answers, 0, size as usize) };
    run(host, |list| {
        // SAFETY: an open list; live buffers (held by `pieces`).
        unsafe {
            list.SetComputeRootSignature(&pass.root);
            list.SetPipelineState(&pass.pso);
            list.SetComputeRootUnorderedAccessView(3, found.GetGPUVirtualAddress());
            let mut bound = 0;
            for (i, (shadow, at, n)) in pieces.iter().enumerate() {
                let Some((Some(staging), ..)) = shadow.card_sides() else {
                    continue;
                };
                if bound != shadow.id() {
                    bound = shadow.id();
                    list.SetComputeRootShaderResourceView(1, shadow.buffer.GetGPUVirtualAddress());
                    list.SetComputeRootShaderResourceView(2, staging.GetGPUVirtualAddress());
                }
                let at = *at as u32;
                let constants = [at, (*n / 4) as u32, at, at, (i as u64 * ANSWER) as u32];
                list.SetComputeRoot32BitConstants(0, 5, constants.as_ptr().cast(), 0);
                list.Dispatch((*n / 4).div_ceil(64) as u32, 1, 1);
            }
        }
    })?;
    // SAFETY: the mapping holds an answer for each; the card has run.
    let answers = unsafe { std::slice::from_raw_parts(answers as *const [u32; 4], pieces.len()) };
    let differs: Vec<Differs> = pieces
        .iter()
        .zip(answers)
        .filter(|(_, a)| a[0] > 0)
        .map(|((shadow, at, len), a)| Differs {
            shadow: shadow.clone(),
            at: *at,
            len: *len,
            words: a[0],
        })
        .collect();
    let bytes: u64 = pieces.iter().map(|p| p.2 as u64).sum();
    let words: u64 = differs.iter().map(|d| u64::from(d.words)).sum();
    tracing::info!(
        frame = crate::frame::current(),
        "up-copy check at rest: {} copies, {} MB; {words} words in {} pieces of them differ from the CPU's side",
        copies.len(),
        bytes >> 20,
        differs.len()
    );
    if differs.is_empty() {
        return Some(0);
    }
    // Per copy, what stands where, of a few pieces.
    const SHOWN: usize = 64;
    let shown = &differs[..differs.len().min(SHOWN)];
    let (held, data) = host.shared_buffer((SHOWN * PIECE) as u64)?;
    run(host, |list| {
        for (i, d) in shown.iter().enumerate() {
            // SAFETY: an open list; live buffers, the ranges in them.
            unsafe { list.CopyBufferRegion(&held, (i * PIECE) as u64, &d.shadow.buffer, d.at as u64, d.len as u64) };
        }
    })?;
    let mut by: BTreeMap<(u64, u64), (u64, usize, Vec<String>)> = BTreeMap::new();
    for d in &differs {
        let e = by.entry(d.shadow.span()).or_default();
        e.0 += u64::from(d.words);
        e.1 += 1;
    }
    for (i, d) in shown.iter().enumerate() {
        let (start, _) = d.shadow.span();
        // SAFETY: the mapping; the copy into it has run.
        let card = unsafe { std::slice::from_raw_parts(data.add(i * PIECE).cast_const(), d.len) };
        let cpu = d.shadow.card_held(d.at, d.len);
        let mut title = vec![0u8; d.len];
        let mapped = read_into((start as usize + d.at) as *const u8, &mut title);
        // Of the words that differ: title memory holds the CPU side's
        // value, the card's, another one.
        let (mut as_cpu, mut as_card, mut other) = (0, 0, 0);
        let mut first = None;
        let (mut low, mut high) = (usize::MAX, 0);
        for at in (0..d.len & !3).step_by(4) {
            let word = |b: &[u8]| u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
            let (c, h, t) = (word(card), word(&cpu), word(&title));
            if c == h {
                continue;
            }
            (low, high) = (low.min(at), at);
            first.get_or_insert((at, c, h, t));
            if t == h {
                as_cpu += 1;
            } else if t == c {
                as_card += 1;
            } else {
                other += 1;
            }
        }
        let Some((at, c, h, t)) = first else {
            continue;
        };
        if let Some(e) = by.get_mut(&d.shadow.span())
            && e.2.len() < 6
        {
            e.2.push(format!(
                "{} words in +{:#x}..{:#x} (title memory: {as_cpu} as the CPU's side, {as_card} as the card, {other} neither{}; first: \
                 card {c:#x}, CPU {h:#x}, title {t:#x}; {})",
                d.words,
                d.at + low,
                d.at + high + 4,
                if mapped { "" } else { ", not all mapped" },
                known(d.shadow.id(), d.at + at)
            ));
        }
    }
    let mut by: Vec<_> = by.into_iter().collect();
    by.sort_by_key(|(_, e)| std::cmp::Reverse(e.0));
    for ((start, len), (words, pieces, some)) in by.into_iter().take(16) {
        tracing::warn!(
            "up-copy check at rest: {start:#x}+{len:#x}: {words} words in {pieces} pieces are not the CPU side's: {}",
            some.join("; ")
        );
    }
    Some(words)
}

/// Who put a word into title memory, of our code ([`wrote`]).
#[derive(Clone, Copy, PartialEq, Eq)]
struct Source {
    kind: &'static str,
    /// The host copy it came through (its number; 0: none), or a source
    /// address.
    copy: u64,
    /// The send the fetch came after (landings), else 0.
    number: u64,
    frame: u64,
    /// Through another address of the same pages (`crate::inplace::pages_of`).
    alias: bool,
}

/// Per 4 KiB page of title memory in [`source_range`]: the last word our code
/// put at each dword, and its [`Source`] (an index into the first, plus one;
/// 0: none).
type Pages = HashMap<usize, (Box<[u32; 1024]>, Box<[u32; 1024]>)>;
static WROTE: Mutex<(Vec<Source>, Option<Pages>)> = Mutex::new((Vec::new(), None));

/// The title memory whose writers of ours are noted
/// (`VICTORY_UPCOPY_SOURCE=<address>+<bytes>`, hex; with the check only):
/// by default the copy of 25 MB the older words went up to (runs vl0, up2).
fn source_range() -> (usize, usize) {
    static R: OnceLock<(usize, usize)> = OnceLock::new();
    *R.get_or_init(|| {
        let hex = |v: &str| usize::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok();
        std::env::var("VICTORY_UPCOPY_SOURCE")
            .ok()
            .and_then(|v| {
                let (a, n) = v.split_once('+')?;
                let a = hex(a)?;
                Some((a, a + hex(n)?))
            })
            .unwrap_or((0xac93_60000, 0xac93_60000 + 0x190_0000))
    })
}

/// Our code put `bytes` into title memory at `at` (`kind`, through copy
/// `copy`, after send `number`): noted for each whole dword in
/// [`source_range`], where it differs from `before` if that is given (a
/// landing writes only the bytes the card changed).
pub(crate) fn wrote(kind: &'static str, copy: u64, number: u64, at: usize, bytes: &[u8], before: Option<&[u8]>) {
    if !on() || bytes.is_empty() {
        return;
    }
    let source = Source { kind, copy, number, frame: crate::frame::current(), alias: false };
    wrote_at(source, at, bytes, before);
    // The same pages shown at other addresses: written there too.
    const K64: usize = 64 << 10;
    let end = at + bytes.len();
    for page in (at & !(K64 - 1)..end).step_by(K64) {
        let (a, b) = (at.max(page), end.min(page + K64));
        for other in crate::inplace::pages_of(page).into_iter().filter(|&o| o != page) {
            let alias = Source { alias: true, ..source };
            wrote_at(alias, other + (a - page), &bytes[a - at..b - at], before.map(|x| &x[a - at..b - at]));
        }
    }
}

fn wrote_at(source: Source, at: usize, bytes: &[u8], before: Option<&[u8]>) {
    let (lo, hi) = source_range();
    let (from, to) = (at.max(lo).next_multiple_of(4), (at + bytes.len()).min(hi) & !3);
    if from >= to {
        return;
    }
    let mut all = WROTE.lock().unwrap_or_else(|e| e.into_inner());
    let (tags, pages) = &mut *all;
    if tags.last() != Some(&source) {
        tags.push(source);
    }
    let tag = tags.len() as u32;
    let pages = pages.get_or_insert_with(HashMap::new);
    for a in (from..to).step_by(4) {
        let k = a - at;
        let word = |b: &[u8]| u32::from_le_bytes([b[k], b[k + 1], b[k + 2], b[k + 3]]);
        let w = word(bytes);
        if before.is_some_and(|b| word(b) == w) {
            continue;
        }
        let page = pages.entry(a / 4096).or_insert_with(|| (Box::new([0; 1024]), Box::new([0; 1024])));
        page.0[a % 4096 / 4] = w;
        page.1[a % 4096 / 4] = tag;
    }
}

/// Who of our code put `value` at title address `at` last, as a few words.
fn source_of(at: usize, value: u32) -> String {
    let all = WROTE.lock().unwrap_or_else(|e| e.into_inner());
    let (tags, pages) = &*all;
    let (lo, hi) = source_range();
    if at < lo || at >= hi {
        return "outside the range whose writers are noted".into();
    }
    let Some((w, t)) = pages.as_ref().and_then(|p| p.get(&(at / 4096))).map(|p| (p.0[at % 4096 / 4], p.1[at % 4096 / 4])) else {
        return "not put there by our code".into();
    };
    if t == 0 {
        return "not put there by our code".into();
    }
    let s = tags[t as usize - 1];
    let what = format!(
        "{}{} (copy {:#x}, after send {}) {} frames ago",
        s.kind,
        if s.alias { " at another address of the pages" } else { "" },
        s.copy,
        s.number,
        crate::frame::current().saturating_sub(s.frame)
    );
    if w == value { format!("put there by {what}") } else { format!("not that value; our last there {w:#x}, by {what}") }
}

/// Per kind of writer: words in runs that went up under a flight's writes.
static SOURCES: Mutex<(u64, BTreeMap<String, u64>)> = Mutex::new((0, BTreeMap::new()));

/// A refresh under a flight's writes sends `runs` of `title` (title memory
/// from `lo` on, of copy `copy`) up: who put those words there is counted,
/// and said every few seconds.
pub(crate) fn sources(copy: u64, lo: usize, title: &[u8], runs: &[(usize, usize)]) {
    let (rlo, rhi) = source_range();
    if lo + title.len() <= rlo || lo >= rhi {
        return;
    }
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        const K64: usize = 64 << 10;
        let shown: Vec<(usize, Vec<usize>)> =
            (rlo..rhi).step_by(K64).map(|p| (p, crate::inplace::pages_of(p))).filter(|(_, o)| o.len() > 1).collect();
        tracing::warn!(
            "up-copy check: of {rlo:#x}..{rhi:#x}, {} of {} 64 KiB pages are shown at other addresses too (first: {:x?})",
            shown.len(),
            (rhi - rlo) / K64,
            shown.first()
        );
    });
    let mut counted: BTreeMap<String, u64> = BTreeMap::new();
    {
        let all = WROTE.lock().unwrap_or_else(|e| e.into_inner());
        let (tags, pages) = &*all;
        let now = crate::frame::current();
        for &(r, m) in runs {
            let from = (lo + r).next_multiple_of(4).max(rlo);
            let to = (lo + r + m).min(rhi) & !3;
            for a in (from..to).step_by(4) {
                let k = a - lo;
                let v = u32::from_le_bytes([title[k], title[k + 1], title[k + 2], title[k + 3]]);
                let rec = pages.as_ref().and_then(|p| p.get(&(a / 4096))).map(|p| (p.0[a % 4096 / 4], p.1[a % 4096 / 4]));
                let key = match rec {
                    Some((w, t)) if t != 0 => {
                        let s = tags[t as usize - 1];
                        let whose = match (s.copy == copy, s.alias) {
                            (true, false) => "this copy",
                            (false, false) => "another copy",
                            (_, true) => "another address of the pages",
                        };
                        let age = now.saturating_sub(s.frame).min(3);
                        if w == v {
                            format!("{} through {whose}, {age}{} frames ago", s.kind, if age == 3 { "+" } else { "" })
                        } else {
                            format!("the title's or unnoted, over {} through {whose}", s.kind)
                        }
                    }
                    _ => format!("the title's or unnoted{}", if v == 0 { ", zero" } else { "" }),
                };
                *counted.entry(key).or_default() += 1;
            }
        }
    }
    let mut all = SOURCES.lock().unwrap_or_else(|e| e.into_inner());
    for (k, n) in counted {
        *all.1.entry(k).or_default() += n;
    }
    let now = now_ms();
    if now < all.0 + 2000 {
        return;
    }
    all.0 = now;
    let said: Vec<String> = std::mem::take(&mut all.1).into_iter().map(|(k, n)| format!("{n} {k}")).collect();
    if !said.is_empty() {
        tracing::warn!("up-copy check, sources of title words sent under flights' writes to {rlo:#x}..{rhi:#x}: {}", said.join("; "));
    }
}

/// Per 64 KiB page of [`source_range`] (by number): the submission whose
/// preparing last looked at it under flights' writes, and whether it was found
/// written then.
static LOOKS: Mutex<(u64, Option<HashMap<usize, (u64, bool)>>, BTreeMap<String, u64>)> = Mutex::new((0, None, BTreeMap::new()));

/// A look under flights' writes at `[a, e)` of a copy in the card's memory, by
/// the preparing of submission `prep`: `stale` the pages found written, `sent`
/// those of them that had words to go up (page, words). The flights that hold
/// the range: the most that hold one of its declared ranges, and the last
/// submission that declared one. Where the words sent were found against when
/// the page was looked at before is counted, and said every few seconds.
pub(crate) fn looked(a: usize, e: usize, stale: &[usize], prep: u64, latest: u64, holding: u32, sent: &[(usize, usize)]) {
    const K64: usize = 64 << 10;
    let (rlo, rhi) = source_range();
    let (a, e) = (a.max(rlo), e.min(rhi));
    if a >= e {
        return;
    }
    let mut all = LOOKS.lock().unwrap_or_else(|e| e.into_inner());
    let (said, looks, tally) = &mut *all;
    let looks = looks.get_or_insert_with(HashMap::new);
    for page in a / K64..e.div_ceil(K64) {
        let found = stale.contains(&page);
        let words = sent.iter().find(|s| s.0 == page).map_or(0, |s| s.1);
        if words > 0 {
            let key = match looks.get(&page) {
                None => "never looked at before".to_string(),
                Some(&(p, st)) => format!(
                    "looked at {} submission(s) before ({}), {} the last that declared it was prepared; {} flight(s) hold it",
                    prep.saturating_sub(p).min(4),
                    if st { "written then too" } else { "clean then" },
                    if p >= latest { "after" } else { "before" },
                    holding.min(3)
                ),
            };
            *tally.entry(key).or_default() += words as u64;
        }
        looks.insert(page, (prep, found));
    }
    let now = now_ms();
    if now >= *said + 2000 && !tally.is_empty() {
        *said = now;
        let out: Vec<String> = std::mem::take(tally).into_iter().map(|(k, n)| format!("{n} words: {k}")).collect();
        tracing::warn!("up-copy check, words sent under flights' writes to {rlo:#x}..{rhi:#x}, their page {}", out.join("; "));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn notes_are_cut_to_whole_words() {
        // Bytes 5..18 of a copy: the words at 8 and 12.
        let (was, new): (Vec<u8>, Vec<u8>) = ((5..18).collect(), (105..118).collect());
        note(u64::MAX, 5, &was, &new);
        let noted = NOTED.lock().unwrap_or_else(|e| e.into_inner()).remove(&u64::MAX).expect("noted");
        let [t] = &noted[..] else { panic!("one piece") };
        assert_eq!((t.at, &t.was[..], &t.new[..]), (8, &was[3..11], &new[3..11]));
    }

    #[test]
    fn what_is_known_of_a_copy_that_is_gone_is_let_go() {
        // (A map of its own: `KNOWN` is the process's.)
        let mut known = BTreeMap::new();
        for copy in [3u64, 5, 8] {
            let of: &mut Known = known.entry(copy).or_default();
            of.declared.push((0, 64));
            of.fetched.insert(0, copy);
        }
        // 5 is gone; 13 lives and nothing is known of it.
        forget_gone(&mut known, [8, 3, 13]);
        assert_eq!(known.keys().copied().collect::<Vec<_>>(), [3, 8]);
        for (copy, of) in &known {
            assert_eq!((&of.declared[..], of.fetched.get(&0)), (&[(0, 64)][..], Some(copy)));
        }
        forget_gone(&mut known, []);
        assert!(known.is_empty());
    }

    /// The tests below want processes of their own with the relay on: each
    /// `VICTORY_RELAY=2 VICTORY_RELAY_COPY=1 VICTORY_UPCOPY_CHECK=1 cargo
    /// test -p victory-gpu --lib upcheck -- --ignored --test-threads=1
    /// <name>`.
    const LEN: usize = 4 << 20;

    /// Title memory of our own (write-watched, or a view of a section, which
    /// is guarded), and the card copy of the title buffer it is.
    fn title(resource: usize, view: bool) -> (&'static mut [u8], usize, std::sync::Arc<Shadow>) {
        let all = title_of(resource, view, LEN);
        assert!(all.2.carded(), "the copy is in the card's memory");
        all
    }

    fn title_of(resource: usize, view: bool, len: usize) -> (&'static mut [u8], usize, std::sync::Arc<Shadow>) {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEM_COMMIT, MEM_RESERVE, MapViewOfFile, PAGE_READWRITE, VirtualAlloc,
        };
        const WRITE_WATCH: u32 = 0x20_0000;
        // SAFETY: memory of our own, never freed.
        let base = unsafe {
            if view {
                let section = CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, len as u32, std::ptr::null());
                assert!(!section.is_null());
                MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, len).Value.cast::<u8>()
            } else {
                VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | WRITE_WATCH, PAGE_READWRITE).cast::<u8>()
            }
        };
        assert!(!base.is_null());
        crate::shadow::register(resource, base as u64, len as u64, false);
        let shadow = crate::shadow::find(base as u64, 64).expect("a copy");
        assert!(super::super::relay_exact() && super::super::relay_copy(), "set VICTORY_RELAY=2 VICTORY_RELAY_COPY=1");
        // SAFETY: `len` bytes just committed.
        (unsafe { std::slice::from_raw_parts_mut(base, len) }, base as usize, shadow)
    }

    /// Work for the card that takes some milliseconds.
    struct Slow(ID3D12Resource, ID3D12Resource);

    impl Slow {
        fn new(host: &Host) -> Slow {
            Slow(host.uav_buffer(64 << 20).unwrap(), host.uav_buffer(64 << 20).unwrap())
        }

        fn record(&self, list: &HostList, times: usize) {
            // SAFETY: an open list; live buffers.
            unsafe {
                for _ in 0..times {
                    list.list.CopyBufferRegion(&self.1, 0, &self.0, 0, 64 << 20);
                    list.list.ResourceBarrier(&[
                        transition(&self.1, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON),
                    ]);
                }
            }
        }
    }

    /// A shader's stand-in: `bytes` go to offset `at` of the copy.
    fn write(host: &Host, list: &HostList, shadow: &Shadow, at: usize, bytes: &[u8]) {
        let (upload, data) = host.upload_buffer(bytes.len() as u64).unwrap();
        // SAFETY: the mapping; an open list and live buffers.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), data, bytes.len());
            list.list.CopyBufferRegion(&shadow.buffer, at as u64, &upload, 0, bytes.len() as u64);
            list.list
                .ResourceBarrier(&[transition(&shadow.buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)]);
        }
        list.keep(&upload);
    }

    /// What the card's side holds, nothing being in the air.
    fn card(host: &Host, shadow: &Shadow) -> Vec<u8> {
        let (held, data) = host.shared_buffer(LEN as u64).unwrap();
        // SAFETY: an open list; live buffers.
        run(host, |list| unsafe { list.CopyBufferRegion(&held, 0, &shadow.buffer, 0, LEN as u64) }).unwrap();
        // SAFETY: the mapping; the copy has run.
        unsafe { std::slice::from_raw_parts(data, LEN) }.to_vec()
    }

    /// (e) of the list in `Host::relay_card_back`'s fetch: a flight's result
    /// is fetched while the next flight is at the same bytes, which ends with
    /// what it found. Without `VICTORY_FETCH_CHECK` title memory keeps what
    /// was in between, and the next refresh of the 64 KiB sends it up.
    #[test]
    #[ignore = "wants VICTORY_RELAY=2 VICTORY_RELAY_COPY=1 VICTORY_FETCH_CHECK=1 and a process of its own"]
    fn a_result_caught_in_between_is_put_right() {
        let Some(host) = host() else {
            return;
        };
        let (title, start, shadow) = title(0x3333, false);
        let slow = Slow::new(host);
        let (mut wrong, mut undone) = (0, 0);
        let mut lists = Vec::new();
        const ROUNDS: usize = 12;
        for round in 0..ROUNDS {
            let result: Vec<u8> = (0..256).map(|i| (round * 17 + i + 1) as u8).collect();
            let between = vec![0u8; 256];
            let a = host.new_list().unwrap();
            shadow.refresh(&a, start as u64, LEN as u64);
            shadow.gpu_writes(&a, start as u64, LEN as u64);
            write(host, &a, &shadow, 1024, &result);
            a.close();
            let b = host.new_list().unwrap();
            shadow.gpu_writes(&b, start as u64, LEN as u64);
            write(host, &b, &shadow, 1024, &between);
            slow.record(&b, 60);
            write(host, &b, &shadow, 1024, &result);
            b.close();
            host.execute_own(&a);
            host.execute_own(&b);
            settle_now(WHY_SYNC);
            wrong += usize::from(title[1024..1280] != result[..]);
            // The title writes beside it: the refresh takes the 64 KiB.
            title[4096] = round as u8 + 1;
            let c = host.new_list().unwrap();
            shadow.refresh(&c, start as u64, LEN as u64);
            c.close();
            host.execute_own(&c);
            settle_now(WHY_SYNC);
            let holds = card(host, &shadow);
            assert_eq!(holds[4096], round as u8 + 1, "the title's write is on the card");
            undone += usize::from(holds[1024..1280] != result[..]);
            lists.extend([a, b, c]);
        }
        eprintln!(
            "{wrong} of {ROUNDS} results wrong in title memory, {undone} undone on the card; pieces checked, suspect, put right: {:?}",
            super::torn::STATS.iter().map(|s| s.load(Ordering::Relaxed)).collect::<Vec<_>>()
        );
        assert_eq!(look(host), Some(0));
        assert_eq!((wrong, undone), (0, 0), "without VICTORY_FETCH_CHECK=1 most are wrong");
    }

    /// What nobody declared: a shader writes a piece through a view that was
    /// not known. The title writes another byte of the piece: it goes up
    /// whole, with title memory's older bytes, and the check says so.
    #[test]
    #[ignore = "wants VICTORY_RELAY=2 VICTORY_RELAY_COPY=1 VICTORY_UPCOPY_CHECK=1 and a process of its own"]
    fn the_check_finds_an_undeclared_write_undone() {
        let Some(host) = host() else {
            return;
        };
        assert!(on(), "set VICTORY_UPCOPY_CHECK=1");
        let (title, start, shadow) = title(0x4444, false);
        let a = host.new_list().unwrap();
        shadow.refresh(&a, start as u64, LEN as u64);
        shadow.gpu_writes(&a, start as u64, 1 << 16);
        write(host, &a, &shadow, (5 << 16) + 512, &[0x77; 64]);
        a.close();
        host.execute_own(&a);
        settle_now(WHY_SYNC);
        assert_eq!(card(host, &shadow)[(5 << 16) + 512], 0x77);
        assert!(title[(5 << 16) + 512] == 0, "it never comes back");
        assert_eq!(look(host), Some(16), "the look at rest finds it");
        title[(5 << 16) + 9000] = 1;
        let b = host.new_list().unwrap();
        shadow.refresh(&b, start as u64, LEN as u64);
        b.close();
        host.execute_own(&b);
        settle_now(WHY_SYNC);
        let undone = card(host, &shadow)[(5 << 16) + 512] == 0;
        let stale = STALE.lock().unwrap_or_else(|e| e.into_inner());
        let found = stale.get(&(shadow.span().0, shadow.span().1, true)).map_or(0, |s| s.words);
        eprintln!("undone on the card: {undone}; the check found {found} words");
        assert_eq!((undone, found), (true, 16));
    }

    /// A shader that writes through views it picks: its buffer is found when
    /// it comes to it in turn, and what it writes from then on is landed.
    #[test]
    #[ignore = "wants VICTORY_RELAY=2 VICTORY_RELAY_COPY=1 VICTORY_PICKED_WRITES=2 VICTORY_PICKED_MB=1 and a process of its own"]
    fn writes_through_picked_views_come_back() {
        let Some(host) = host() else {
            return;
        };
        assert!(crate::picked::on(), "set VICTORY_PICKED_WRITES=2");
        let (title, start, shadow) = title(0x6666, true);
        crate::picked::shown(vec![(shadow.clone(), start as u64, (start + LEN) as u64)], true);
        let at = (37 << 16) + 512;
        let mut lists = Vec::new();
        let mut back = Vec::new();
        for round in 0..12u8 {
            // Turns go by frames.
            crate::frame::test_advance();
            title[(37 << 16) + 9000] = round + 1;
            let list = host.new_list().unwrap();
            shadow.refresh(&list, start as u64, LEN as u64);
            crate::picked::runs_in(&list);
            write(host, &list, &shadow, at, &[0x40 + round; 64]);
            list.close();
            host.execute_own(&list);
            settle_now(WHY_SYNC);
            back.push(title[at..at + 64] == [0x40 + round; 64]);
            // The title's own write beside it is on the card, and the
            // shader's stays, once its buffer is known.
            let next = host.new_list().unwrap();
            shadow.refresh(&next, start as u64, LEN as u64);
            next.close();
            host.execute_own(&next);
            settle_now(WHY_SYNC);
            if *back.last().unwrap() {
                let holds = card(host, &shadow);
                assert_eq!((holds[(37 << 16) + 9000], holds[at]), (round + 1, 0x40 + round));
                assert_eq!(look(host), Some(0));
            }
            lists.extend([list, next]);
        }
        eprintln!("came back, by round: {back:?}");
        let first = back.iter().position(|b| *b).expect("it is found");
        assert!(first <= 6 && back[first..].iter().all(|b| *b), "{back:?}");
    }

    /// The title copies another value to the same bytes in each of three
    /// submissions, and each has a draw (a copy here) that reads them. The
    /// card is busy meanwhile, so all three are prepared before the first
    /// runs: each must read its own.
    fn each_reads_its_own(len: usize, resource: usize, carded: bool) {
        let Some(host) = host() else {
            return;
        };
        let (title, start, shadow) = title_of(resource, true, len);
        assert_eq!(shadow.carded(), carded, "where the copy is");
        let slow = Slow::new(host);
        let (out, out_data) = host.shared_buffer(1 << 16).unwrap();
        let mut lists = Vec::new();
        const AT: usize = 8192;
        // All there once.
        let all = host.new_list().unwrap();
        shadow.refresh(&all, start as u64, len as u64);
        all.close();
        host.execute_own(&all);
        settle_now(WHY_SYNC);
        lists.push(all);
        let mut wrong = Vec::new();
        for round in 0..6u8 {
            for v in 0..3u8 {
                title[65_536 + usize::from(v) * 256..][..256].fill(round * 16 + v + 1);
            }
            let busy = host.new_list().unwrap();
            slow.record(&busy, 40);
            busy.close();
            host.execute_own(&busy);
            lists.push(busy);
            for v in 0..3usize {
                let list = host.new_list().unwrap();
                list.defer_copy((start + AT) as *mut u8, (start + 65_536 + v * 256) as *const u8, 256);
                shadow.refresh(&list, (start + AT) as u64, 256);
                // SAFETY: an open list; live buffers.
                unsafe {
                    list.list.CopyBufferRegion(&out, (v * 256) as u64, &shadow.buffer, AT as u64, 256);
                }
                list.close();
                host.execute_own(&list);
                lists.push(list);
            }
            settle_now(WHY_SYNC);
            // SAFETY: a mapping of 64 KiB; the copies into it have run.
            let read = unsafe { std::slice::from_raw_parts(out_data, 768) };
            for v in 0..3u8 {
                let got = read[usize::from(v) * 256];
                if got != round * 16 + v + 1 {
                    wrong.push((round, v, got - round * 16));
                }
            }
        }
        eprintln!("read another submission's value (round, submission, whose + 1): {wrong:?}");
        let stale = STALE.lock().unwrap_or_else(|e| e.into_inner());
        let found = stale.get(&(shadow.span().0, shadow.span().1, true)).map_or(0, |s| s.words);
        eprintln!("the check at sends found {found} words");
        assert!(wrong.is_empty());
        assert_eq!(found, 0);
        // With the debug layer (`VICTORY_D3D12_DEBUG=1`, diagnostics).
        assert_eq!(host.log_messages(), None);
    }

    #[test]
    #[ignore = "wants VICTORY_RELAY=2 VICTORY_RELAY_COPY=1 and a process of its own"]
    fn each_submission_reads_its_own_copy_on_the_card() {
        each_reads_its_own(LEN, 0x7777, true);
    }

    #[test]
    #[ignore = "wants VICTORY_RELAY=2 VICTORY_RELAY_COPY=1 VICTORY_CARD_ALL=1 and a process of its own"]
    fn each_submission_reads_its_own_copy_in_pc_memory() {
        each_reads_its_own(256 << 10, 0x8888, std::env::var_os("VICTORY_CARD_ALL").is_some_and(|v| v == "1"));
    }

    /// What a draw of `list` reads at `at`: comes to `out`.
    fn read_out(list: &HostList, shadow: &std::sync::Arc<Shadow>, at: usize, n: usize, out: (&ID3D12Resource, u64)) {
        shadow.refresh(list, shadow.span().0 + at as u64, n as u64);
        // SAFETY: an open list; live buffers.
        unsafe {
            list.list.CopyBufferRegion(out.0, out.1, &shadow.buffer, at as u64, n as u64);
            list.list
                .ResourceBarrier(&[transition(&shadow.buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
        }
    }

    /// Copies, shader writes and reads in random order, within lists and
    /// across submissions in the air, the title's CPU writing sources in
    /// between: every read sees what stands before it, and in the end title
    /// memory and the copies hold the last of everything.
    fn in_order(resource: usize, sizes: [usize; 3]) {
        let Some(host) = host() else {
            return;
        };
        let buffers: Vec<_> = sizes.iter().enumerate().map(|(i, &n)| title_of(resource + i, i == 0, n)).collect();
        let slow = Slow::new(host);
        let (out, out_data) = host.shared_buffer(1 << 20).unwrap();
        let mut seed = 0x9e37_79b9_7f4a_7c15u64 ^ resource as u64;
        let mut next = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as usize % n
        };
        // Of each buffer: the first 4 KiB are the title's own (sources), the
        // next 12 are written by copies and shaders.
        const OWN: usize = 4096;
        const ALL: usize = 16384;
        // (Of the third only the first 4 KiB: shaders never write it.)
        let mut model = [vec![0u8; ALL], vec![0u8; ALL], vec![0u8; ALL]];
        let mut titles: Vec<&'static mut [u8]> = Vec::new();
        let mut made = Vec::new();
        for (title, start, shadow) in buffers {
            titles.push(title);
            made.push((start, shadow));
        }
        let mut lists = Vec::new();
        for (start, shadow) in &made {
            let all = host.new_list().unwrap();
            shadow.refresh(&all, *start as u64, ALL as u64);
            all.close();
            host.execute_own(&all);
            lists.push(all);
        }
        settle_now(WHY_SYNC);
        for round in 0..150 {
            // (offset in `out`, what was expected, where from)
            let mut expected: Vec<(usize, Vec<u8>, String)> = Vec::new();
            let mut told = String::new();
            for submission in 0..1 + next(5) {
                for _ in 0..next(6) {
                    let (b, at) = (next(3), next(OWN / 64) * 64);
                    let value = next(255) as u8 + 1;
                    // (A copy with one side is what submissions in the air
                    // read: the title's CPU waits for them, as it does.)
                    if !made[b].1.carded() {
                        settle_now(WHY_SYNC);
                    }
                    titles[b][at..at + 64].fill(value);
                    model[b][at..at + 64].fill(value);
                }
                let list = host.new_list().unwrap();
                if next(3) == 0 {
                    slow.record(&list, 4 + next(12));
                }
                for op in 0..1 + next(10) {
                    let word = |next: &mut dyn FnMut(usize) -> usize| OWN + next((ALL - OWN - 256) / 4) * 4;
                    match next(5) {
                        0 | 1 => {
                            let (d, s) = (next(2), next(3));
                            let n = 4 * (1 + next(64));
                            let to = word(&mut next);
                            let from = if s == 2 || next(2) == 0 { next((OWN - 256) / 4) * 4 } else { word(&mut next) };
                            if d == s && from < to + n && to < from + n {
                                continue;
                            }
                            assert!(list.place_copy(made[d].0 + to, made[s].0 + from, n), "done in the list");
                            let bytes = model[s][from..from + n].to_vec();
                            model[d][to..to + n].copy_from_slice(&bytes);
                            told += &format!("\n  s{submission} op{op}: copy {d}+{to:#x} <- {s}+{from:#x} {n:#x}");
                        }
                        2 => {
                            let (b, at, n) = (next(2), word(&mut next), 4 * (1 + next(32)));
                            let value = next(255) as u8 + 1;
                            let (start, shadow) = &made[b];
                            shadow.refresh(&list, (*start + at) as u64, n as u64);
                            shadow.gpu_writes(&list, (*start + at) as u64, n as u64);
                            write(host, &list, shadow, at, &vec![value; n]);
                            model[b][at..at + n].fill(value);
                            told += &format!("\n  s{submission} op{op}: shader {b}+{at:#x} {n:#x} = {value:#x}");
                        }
                        _ => {
                            let (b, n) = (next(2), 256);
                            let at = if next(4) == 0 { next((OWN - 256) / 4) * 4 } else { word(&mut next) };
                            let place = expected.len() * 256;
                            read_out(&list, &made[b].1, at, n, (&out, place as u64));
                            expected.push((place, model[b][at..at + n].to_vec(), format!("s{submission} op{op}: read {b}+{at:#x}")));
                        }
                    }
                }
                list.close();
                host.execute_own(&list);
                lists.push(list);
            }
            settle_now(WHY_SYNC);
            for (at, bytes, what) in expected {
                // SAFETY: inside the mapping; the copies into it have run.
                let got = unsafe { std::slice::from_raw_parts(out_data.add(at), bytes.len()) };
                if let Some(k) = (0..bytes.len()).find(|&k| got[k] != bytes[k]) {
                    panic!("round {round}, {what}: at +{k:#x} {:#x}, not {:#x}{told}", got[k], bytes[k]);
                }
            }
            for (b, title) in titles.iter().enumerate() {
                if let Some(k) = (0..ALL).find(|&k| title[k] != model[b][k]) {
                    panic!("round {round}: title memory {b}+{k:#x} is {:#x}, not {:#x}{told}", title[k], model[b][k]);
                }
            }
            // Brought up to date by the next, the copies hold it too.
            let list = host.new_list().unwrap();
            for (b, (_, shadow)) in made.iter().enumerate() {
                read_out(&list, shadow, 0, ALL, (&out, (b * ALL) as u64));
            }
            list.close();
            host.execute_own(&list);
            lists.push(list);
            settle_now(WHY_SYNC);
            for (b, model) in model.iter().enumerate() {
                // SAFETY: as above.
                let got = unsafe { std::slice::from_raw_parts(out_data.add(b * ALL), ALL) };
                if let Some(k) = (0..ALL).find(|&k| got[k] != model[k]) {
                    panic!("round {round}: the copy {b}+{k:#x} is {:#x}, not {:#x}{told}", got[k], model[k]);
                }
            }
            if on() {
                assert_eq!(look(host), Some(0), "round {round}");
            }
        }
        eprintln!(
            "copies at their place, bytes, out of host copies, into textures: {:?}",
            super::place::STATS.iter().map(|s| s.load(Ordering::Relaxed)).collect::<Vec<_>>()
        );
    }

    /// Two buffers with two sides.
    #[test]
    #[ignore = "wants VICTORY_RELAY=2 VICTORY_RELAY_COPY=1 and a process of its own"]
    fn copies_stand_where_the_list_has_them_on_the_card() {
        in_order(0x9100, [LEN, LEN, LEN]);
    }

    /// One in the card's memory, one in the PC's (one side without
    /// `VICTORY_CARD_ALL`).
    #[test]
    #[ignore = "wants VICTORY_RELAY=2 VICTORY_RELAY_COPY=1 and a process of its own"]
    fn copies_stand_where_the_list_has_them_mixed() {
        in_order(0x9200, [LEN, 256 << 10, 256 << 10]);
    }

    #[test]
    #[ignore = "wants VICTORY_RELAY=2 VICTORY_RELAY_COPY=1 and a process of its own"]
    fn copies_stand_where_the_list_has_them_in_pc_memory() {
        in_order(0x9300, [256 << 10, 256 << 10, LEN]);
    }

    /// As the title records it: copy, draw, copy, draw in one list; a source
    /// a shader writes first; a counter copied to zero and counted up.
    #[test]
    #[ignore = "wants VICTORY_RELAY=2 VICTORY_RELAY_COPY=1 and a process of its own"]
    fn copy_draw_copy_draw() {
        let Some(host) = host() else {
            return;
        };
        let (title, start, shadow) = title_of(0x9400, true, LEN);
        let (out, out_data) = host.shared_buffer(1 << 16).unwrap();
        let all = host.new_list().unwrap();
        shadow.refresh(&all, start as u64, LEN as u64);
        all.close();
        host.execute_own(&all);
        settle_now(WHY_SYNC);
        title[0..64].fill(1);
        title[64..128].fill(2);
        title[128..192].fill(0);
        let list = host.new_list().unwrap();
        const D: usize = 0x10000;
        const S: usize = 0x20000;
        assert!(list.place_copy(start + D, start, 64));
        read_out(&list, &shadow, D, 64, (&out, 0));
        assert!(list.place_copy(start + D, start + 64, 64));
        read_out(&list, &shadow, D, 64, (&out, 64));
        // A shader writes S, and it is copied on.
        shadow.gpu_writes(&list, (start + S) as u64, 64);
        write(host, &list, &shadow, S, &[7; 64]);
        assert!(list.place_copy(start + D + 64, start + S, 64));
        read_out(&list, &shadow, D + 64, 64, (&out, 128));
        // Zero, counted up, taken away.
        assert!(list.place_copy(start + D + 128, start + 128, 64));
        shadow.gpu_writes(&list, (start + D + 128) as u64, 64);
        write(host, &list, &shadow, D + 128, &[5; 64]);
        assert!(list.place_copy(start + D + 192, start + D + 128, 64));
        read_out(&list, &shadow, D + 192, 64, (&out, 192));
        // What a copy into a texture takes of S here.
        let between = list.place_source(start + S, 64).expect("shaders write it");
        shadow.gpu_writes(&list, (start + S) as u64, 64);
        write(host, &list, &shadow, S, &[9; 64]);
        // SAFETY: an open list; live buffers.
        unsafe { list.list.CopyBufferRegion(&out, 256, &between, 0, 64) };
        assert!(list.place_source(start + (1 << 20), 64).is_some(), "the buffer is written");
        // And zero for the next frame.
        assert!(list.place_copy(start + D + 128, start + 128, 64));
        list.close();
        host.execute_own(&list);
        settle_now(WHY_SYNC);
        // SAFETY: the mapping; the copies into it have run.
        let read = unsafe { std::slice::from_raw_parts(out_data, 320) };
        assert_eq!(read[256], 7, "what a texture takes");
        assert_eq!([read[0], read[64], read[128], read[192]], [1, 2, 7, 5], "what the draws read");
        assert_eq!(
            [title[D], title[D + 64], title[D + 128], title[D + 192], title[S]],
            [2, 7, 0, 5, 9],
            "title memory"
        );
        let holds = card(host, &shadow);
        assert_eq!([holds[D], holds[D + 64], holds[D + 128], holds[D + 192], holds[S]], [2, 7, 0, 5, 9], "the card");
        assert_eq!(look(host), Some(0));
        // With the debug layer.
        if let Some(said) = host.log_messages() {
            eprintln!("{said}");
        }
    }

    /// Declared writes beside the title's own, in the same 64 KiB pieces and
    /// dword by dword, flights landing while later ones are in the air: in
    /// the end title memory and the card hold what each wrote last. (A byte
    /// is written by flights or by the title, not both at a time.)
    #[test]
    #[ignore = "wants VICTORY_RELAY=2 VICTORY_RELAY_COPY=1 and a process of its own"]
    fn declared_writes_beside_the_titles_own_stay() {
        let Some(host) = host() else {
            return;
        };
        for view in [false, true] {
            beside(host, 0x5555 + usize::from(view), view);
        }
    }

    fn beside(host: &Host, resource: usize, view: bool) {
        let (title, start, shadow) = title(resource, view);
        let slow = Slow::new(host);
        // A small generator: the runs are the same each time.
        let mut seed = 0x1234_5678_9abc_def1u64;
        let mut next = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as usize % n
        };
        // What memory should hold: pieces 0..8 are used, words of them by
        // turns the title's (even) and the shaders' (odd).
        const USED: usize = 8 << 16;
        let mut model = vec![0u8; USED];
        let mut lists = Vec::new();
        for round in 0..800usize {
            // The title writes some of its words, flights in the air or not.
            for _ in 0..next(24) {
                let at = next(USED / 8) * 8;
                let value = ((round as u32) << 8 | next(256) as u32).to_le_bytes();
                title[at..at + 4].copy_from_slice(&value);
                model[at..at + 4].copy_from_slice(&value);
            }
            // A submission: reads all or a part, writes a declared part.
            let list = host.new_list().unwrap();
            let (from, to) = match next(4) {
                0 => (0, LEN),
                1 => {
                    let a = next(8) << 16;
                    (a, a + (1 << 16))
                }
                _ => {
                    let a = next(USED - 4096) & !255;
                    (a, a + 256 * (1 + next(16)))
                }
            };
            shadow.refresh(&list, (start + from) as u64, (to - from) as u64);
            if next(5) > 0 {
                shadow.gpu_writes(&list, (start + from) as u64, (to - from) as u64);
                if next(3) == 0 {
                    slow.record(&list, 1 + next(3));
                }
                for _ in 0..1 + next(6) {
                    let words = (to.min(USED) - from) / 8;
                    let at = from + next(words) * 8 + 4;
                    // Now and then something in between first.
                    if next(4) == 0 {
                        write(host, &list, &shadow, at, &[0xEE; 4]);
                        slow.record(&list, 1);
                    }
                    let value = if next(3) == 0 { [7, 7, 7, 7] } else { (0x8000_0000 | (round as u32) << 8 | next(256) as u32).to_le_bytes() };
                    write(host, &list, &shadow, at, &value);
                    model[at..at + 4].copy_from_slice(&value);
                }
            }
            list.close();
            host.execute_own(&list);
            lists.push(list);
            if round % 40 == 39 {
                // Everything refreshed, landed and looked at.
                let all = host.new_list().unwrap();
                shadow.refresh(&all, start as u64, LEN as u64);
                all.close();
                host.execute_own(&all);
                settle_now(WHY_SYNC);
                let all = host.new_list().unwrap();
                shadow.refresh(&all, start as u64, LEN as u64);
                all.close();
                host.execute_own(&all);
                settle_now(WHY_SYNC);
                lists.push(all);
                assert_eq!(look(host), Some(0), "round {round}: the card's side is the CPU's side");
                let holds = card(host, &shadow);
                let wrong = |held: &[u8]| (0..USED / 4).filter(|w| held[w * 4..w * 4 + 4] != model[w * 4..w * 4 + 4]).collect::<Vec<_>>();
                let (on_card, in_title) = (wrong(&holds), wrong(title));
                assert!(
                    on_card.is_empty() && in_title.is_empty(),
                    "round {round}: words {on_card:x?} on the card and {in_title:x?} in title memory are not what was written last"
                );
                assert_eq!(host.log_messages(), None);
            }
        }
    }
}
