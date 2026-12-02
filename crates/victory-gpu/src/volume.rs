//! What the copies move, copy by copy (`VICTORY_VOLUME=1`, off by default).
//!
//! The frame line says how many bytes refreshes copy from title memory into
//! host copies, and how many landings put back; `crate::census` says by
//! where the copy is. This says which copies: once every [`EVERY`], per
//! frame, the copies that took the most bytes, each with its title address
//! and size, where it is (census kind), the title's memory class at its
//! start, whether the title committed it in a default heap, how draws used
//! it (vertex, index, constant, views, indirect arguments; shaders declared
//! to write it; read as a structure builder's input, copied on the card,
//! brought up for shaders that read memory by address), MB and ranges a frame, in how many of the frames it was
//! refreshed, what share of its size goes each frame, who wrote what was
//! copied (pages the copy never held, pages our landings wrote, pages the
//! write watch or the guards said the title wrote, memory nobody watches),
//! and from one refresh in [`SAMPLE_EVERY`] of each copy how many of the
//! bytes copied held another value than the copy had (a few chunks of
//! [`CHUNK`] bytes, compared before and after). Then totals by kind and by
//! size, the share of the first 5 and 25 copies; landings by copy (bytes
//! fetched from the card, those not as the copy's CPU side held them, bytes
//! put into title memory); texture uploads
//! (bytes of title memory detiled) with their shape.
//!
//! Lines begin with `volume`. Per copy a set of counters of its own, made
//! the first time it is seen and reached through the copy (relaxed atomic
//! adds, no lock); a registry by copy number read at log time only. Off,
//! each hook is one load of a flag read once.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

/// How often the lines are written.
pub(crate) const EVERY: std::time::Duration = std::time::Duration::from_secs(5);
/// One refresh of a copy in this many has some of its bytes compared.
pub(crate) const SAMPLE_EVERY: u64 = 8;
/// The bytes of a compared chunk, and the most chunks a refresh.
pub(crate) const CHUNK: usize = 4096;
pub(crate) const CHUNKS: usize = 4;
/// Rows of the lists.
const TOP_COPIES: usize = 25;
const TOP_LANDINGS: usize = 15;
const TOP_TEXTURES: usize = 15;

/// `VICTORY_VOLUME=1`: counted and written.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_VOLUME"))
}

// How draws used a copy (bits of `Entry::uses`).
pub(crate) const VERTEX: u32 = 1;
pub(crate) const INDEX: u32 = 1 << 1;
pub(crate) const CONSTANT: u32 = 1 << 2;
pub(crate) const SRV: u32 = 1 << 3;
pub(crate) const UAV: u32 = 1 << 4;
pub(crate) const ARGS: u32 = 1 << 5;
pub(crate) const HEAP: u32 = 1 << 6;
/// Shaders were declared to write it.
pub(crate) const WRITTEN: u32 = 1 << 7;
/// Read by the ray-tracing structure builder as a geometry's input
/// (`crate::dxr::bottom`).
pub(crate) const BVH: u32 = 1 << 8;
/// A source or destination of a copy on the card (the title's buffer
/// copies done there: `crate::host::place`, `crate::host::card_steps`).
pub(crate) const COPY: u32 = 1 << 9;
/// Brought up for shaders that read title memory by address
/// (`crate::memory`: a numbered copy, an arena, the directory).
pub(crate) const ADDR: u32 = 1 << 10;
const USE_NAMES: [&str; 11] = ["vtx", "idx", "cbv", "srv", "uav", "args", "heap", "shader-written", "bvh-input", "copy", "by-address"];

/// Where a copy is: `crate::census`'s kinds, in its order.
const KIND_NAMES: [&str; 6] = ["in place", "BAR window", "card window", "card buffer", "PC window", "PC buffer"];

// Who wrote what a refresh copied.
/// Pages the copy did not hold before (first copy, or held only in part).
pub(crate) const FIRST: usize = 0;
/// Pages our landings put shaders' writes into ([`crate::land`]).
pub(crate) const LANDED: usize = 1;
/// Pages the write watch said the title wrote.
pub(crate) const WATCH: usize = 2;
/// Pages the guards (view memory) said were written.
pub(crate) const GUARD: usize = 3;
/// Memory nobody watches: copied whole, writer unknown.
pub(crate) const UNWATCHED: usize = 4;
const WRITERS: usize = 5;
const WRITER_NAMES: [&str; WRITERS] = ["first", "landed", "title-watch", "title-guard", "unwatched"];

// A copy's counters.
const BYTES: usize = 0;
const BY_WRITER: usize = 1;
const RANGES: usize = BY_WRITER + WRITERS;
const FRAMES: usize = RANGES + 1;
const S_BYTES: usize = FRAMES + 1;
const S_CHANGED: usize = S_BYTES + 1;
const S_CHUNKS: usize = S_CHANGED + 1;
const S_IDLE: usize = S_CHUNKS + 1;
const L_FETCHED: usize = S_IDLE + 1;
const L_WRITTEN: usize = L_FETCHED + 1;
const L_PIECES: usize = L_WRITTEN + 1;
const L_FRAMES: usize = L_PIECES + 1;
/// Of the bytes a landing looked at, those in blocks of 32 bytes where the
/// card's bytes were not what the copy's CPU side held (`crate::land`).
const L_NEW: usize = L_FRAMES + 1;
const COUNTERS: usize = L_NEW + 1;

/// Frames presented since the start (each frame's number).
static FRAME: AtomicU64 = AtomicU64::new(1);

/// A frame was presented.
pub(crate) fn presented() {
    if on() {
        FRAME.fetch_add(1, Relaxed);
    }
}

/// What a copy is, as seen when it was first counted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Desc {
    pub(crate) id: u64,
    pub(crate) start: u64,
    pub(crate) len: u64,
    /// `crate::census` kind.
    pub(crate) kind: usize,
    /// `crate::shadow::mem_class` at its start.
    pub(crate) class: usize,
    /// Committed by the title in a default heap.
    pub(crate) default_heap: bool,
}

/// One copy's counters.
pub(crate) struct Entry {
    desc: Desc,
    uses: AtomicU32,
    /// Refreshes counted (for the sampling turns).
    calls: AtomicU64,
    /// The frame it was last refreshed in, landed in.
    last: AtomicU64,
    last_land: AtomicU64,
    c: [AtomicU64; COUNTERS],
}

static REGISTRY: Mutex<Option<HashMap<u64, Arc<Entry>>>> = Mutex::new(None);

/// The counters of a copy seen for the first time.
pub(crate) fn register(desc: Desc) -> Arc<Entry> {
    let entry = Arc::new(Entry {
        desc,
        uses: AtomicU32::new(0),
        calls: AtomicU64::new(0),
        last: AtomicU64::new(0),
        last_land: AtomicU64::new(0),
        c: [const { AtomicU64::new(0) }; COUNTERS],
    });
    REGISTRY.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(desc.id, entry.clone());
    entry
}

/// Counts once per frame in `c[slot]`, `last` holding the last frame.
fn once_a_frame(last: &AtomicU64, counter: &AtomicU64) {
    let now = FRAME.load(Relaxed);
    if last.load(Relaxed) != now && last.swap(now, Relaxed) != now {
        counter.fetch_add(1, Relaxed);
    }
}

impl Entry {
    pub(crate) fn used(&self, bits: u32) {
        if self.uses.load(Relaxed) & bits != bits {
            self.uses.fetch_or(bits, Relaxed);
        }
    }

    /// Whether this refresh's turn to have some of its bytes compared came.
    pub(crate) fn turn(&self) -> bool {
        self.calls.fetch_add(1, Relaxed).is_multiple_of(SAMPLE_EVERY)
    }

    /// A refresh copied `split` bytes (by writer).
    pub(crate) fn refreshed(&self, split: &[u64; WRITERS]) {
        let bytes: u64 = split.iter().sum();
        if bytes == 0 {
            return;
        }
        self.c[BYTES].fetch_add(bytes, Relaxed);
        for (i, &n) in split.iter().enumerate() {
            if n != 0 {
                self.c[BY_WRITER + i].fetch_add(n, Relaxed);
            }
        }
        once_a_frame(&self.last, &self.c[FRAMES]);
    }

    /// Ranges of a refresh, counted once its plan is done.
    pub(crate) fn ranges(&self, n: usize) {
        if n != 0 {
            self.c[RANGES].fetch_add(n as u64, Relaxed);
        }
    }

    /// Of compared chunks (`bytes` in all), `changed` bytes differed and
    /// `idle` chunks held what the copy had.
    pub(crate) fn sampled(&self, bytes: u64, changed: u64, chunks: u64, idle: u64) {
        self.c[S_BYTES].fetch_add(bytes, Relaxed);
        self.c[S_CHANGED].fetch_add(changed, Relaxed);
        self.c[S_CHUNKS].fetch_add(chunks, Relaxed);
        self.c[S_IDLE].fetch_add(idle, Relaxed);
    }

    /// A landing looked at `fetched` bytes the card wrote and put `written`
    /// of them into title memory.
    pub(crate) fn landed(&self, fetched: u64, written: u64) {
        if fetched == 0 && written == 0 {
            return;
        }
        self.c[L_FETCHED].fetch_add(fetched, Relaxed);
        self.c[L_WRITTEN].fetch_add(written, Relaxed);
        self.c[L_PIECES].fetch_add(1, Relaxed);
        once_a_frame(&self.last_land, &self.c[L_FRAMES]);
    }

    /// Of what a landing looked at, `bytes` (in blocks of 32) were new to
    /// the copy's CPU side: the rest the card held as the copy did, though
    /// its compare flagged the piece.
    pub(crate) fn new_to_copy(&self, bytes: u64) {
        if bytes != 0 {
            self.c[L_NEW].fetch_add(bytes, Relaxed);
        }
    }
}

/// A refresh's chunks as the copy held them before it ([`chunks_of`]): at
/// (title address), bytes.
pub(crate) struct Probe {
    pub(crate) entry: Arc<Entry>,
    pub(crate) split: [u64; WRITERS],
    pub(crate) chunks: Vec<(usize, Vec<u8>)>,
}

impl Probe {
    /// The refresh is done: its bytes counted (`actual`, if given, instead
    /// of the planned ones, as written by nobody known), `ranges` with them,
    /// and its chunks compared with `now` (the copy's bytes at an address).
    pub(crate) fn done<'a>(self, actual: Option<u64>, ranges: usize, now: impl Fn(usize, usize) -> &'a [u8]) {
        let split = match actual {
            Some(bytes) => {
                let mut split = [0; WRITERS];
                split[UNWATCHED] = bytes;
                split
            }
            None => self.split,
        };
        self.entry.refreshed(&split);
        self.entry.ranges(ranges);
        if self.chunks.is_empty() {
            return;
        }
        let (mut bytes, mut changed, mut idle) = (0u64, 0u64, 0u64);
        for (at, before) in &self.chunks {
            let c = changed_bytes(before, now(*at, before.len()));
            bytes += before.len() as u64;
            changed += c;
            idle += u64::from(c == 0);
        }
        self.entry.sampled(bytes, changed, self.chunks.len() as u64, idle);
    }
}

/// Of `before` (a chunk as the copy held it) and `after`: bytes that differ
/// (counted by 8-byte words).
pub(crate) fn changed_bytes(before: &[u8], after: &[u8]) -> u64 {
    let n = before.len().min(after.len());
    let (b, a) = (&before[..n], &after[..n]);
    let mut changed = 0u64;
    let (bw, aw) = (b.chunks_exact(8), a.chunks_exact(8));
    let (br, ar) = (bw.remainder(), aw.remainder());
    for (x, y) in bw.zip(aw) {
        if x != y {
            changed += 8;
        }
    }
    changed + br.iter().zip(ar).filter(|(x, y)| x != y).count() as u64
}

/// Where to compare: up to [`CHUNKS`] chunks spread over `runs` (from, to),
/// as (from, bytes).
pub(crate) fn chunks_of(runs: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let total: usize = runs.iter().map(|r| r.1.saturating_sub(r.0)).sum();
    if total == 0 {
        return Vec::new();
    }
    let step = (total / CHUNKS).max(CHUNK);
    let mut out = Vec::with_capacity(CHUNKS);
    let mut pos = 0;
    while pos < total && out.len() < CHUNKS {
        // The run `pos` falls in.
        let mut skip = pos;
        for &(from, to) in runs {
            let n = to.saturating_sub(from);
            if skip < n {
                let at = from + skip;
                out.push((at, CHUNK.min(to - at)));
                break;
            }
            skip -= n;
        }
        pos += step;
    }
    out
}

/// One copy's counters taken at log time.
#[derive(Clone, Debug, Default)]
pub(crate) struct Row {
    pub(crate) desc: Desc,
    pub(crate) uses: u32,
    pub(crate) c: [u64; COUNTERS],
}

impl Row {
    fn bytes(&self) -> u64 {
        self.c[BYTES]
    }
}

/// The counters since the last time, and the copies gone let go of.
fn take_rows() -> Vec<Row> {
    let mut registry = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = registry.as_mut() else {
        return Vec::new();
    };
    let mut rows = Vec::new();
    map.retain(|_, entry| {
        let mut row = Row { desc: entry.desc, uses: entry.uses.load(Relaxed), c: [0; COUNTERS] };
        for (to, from) in row.c.iter_mut().zip(&entry.c) {
            *to = from.swap(0, Relaxed);
        }
        if row.c.iter().any(|&n| n != 0) {
            rows.push(row);
        }
        // Only the registry holds it: the copy is gone.
        Arc::strong_count(entry) > 1
    });
    rows
}

/// A texture's uploads since the last time.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct TexRow {
    pub(crate) memory: u64,
    /// Width, height, format (the title's), levels.
    pub(crate) shape: [u32; 4],
    pub(crate) bytes: u64,
    pub(crate) uploads: u64,
    pub(crate) frames: u64,
    last: u64,
}

static TEXTURES: Mutex<Option<HashMap<u64, TexRow>>> = Mutex::new(None);

/// A texture's refresh read `bytes` of title memory at `memory` to detile.
pub(crate) fn texture(memory: u64, shape: [u32; 4], bytes: u64) {
    if bytes == 0 {
        return;
    }
    let frame = FRAME.load(Relaxed);
    let mut map = TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    let row = map.get_or_insert_with(HashMap::new).entry(memory).or_insert(TexRow { memory, shape, ..TexRow::default() });
    row.shape = shape;
    row.bytes += bytes;
    row.uploads += 1;
    if row.last != frame {
        row.last = frame;
        row.frames += 1;
    }
}

fn take_textures() -> Vec<TexRow> {
    TEXTURES.lock().unwrap_or_else(|e| e.into_inner()).take().map(|m| m.into_values().collect()).unwrap_or_default()
}

/// Called with the frame-rate lines (each second): every [`EVERY`] the
/// lines are written.
pub(crate) fn line() {
    if !on() {
        return;
    }
    static LAST: Mutex<Option<(std::time::Instant, u64)>> = Mutex::new(None);
    let frames = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let now = FRAME.load(Relaxed);
        match *last {
            Some((at, _)) if at.elapsed() < EVERY => return,
            Some((_, was)) => {
                *last = Some((std::time::Instant::now(), now));
                now.saturating_sub(was)
            }
            None => {
                // The first call starts the count.
                *last = Some((std::time::Instant::now(), now));
                take_rows();
                take_textures();
                return;
            }
        }
    };
    for line in report(&take_rows(), &take_textures(), frames) {
        tracing::info!("{line}");
    }
    // What the guards of view memory told written, as blocks and as parts
    // (`VICTORY_GUARD_FINE`).
    tracing::info!("{}", crate::watch::guard_fine_line(frames));
}

fn mb(bytes: u64, frames: f64) -> f64 {
    bytes as f64 / 1e6 / frames
}

fn pct(part: u64, all: u64) -> f64 {
    if all == 0 { 0.0 } else { 100.0 * part as f64 / all as f64 }
}

fn size_text(len: u64) -> String {
    if len >= 1 << 20 && len.is_multiple_of(1 << 20) {
        format!("{}M", len >> 20)
    } else if len >= 1 << 20 {
        format!("{:.1}M", len as f64 / (1 << 20) as f64)
    } else if len >= 1 << 10 {
        format!("{}K", len.div_ceil(1 << 10))
    } else {
        format!("{len}B")
    }
}

fn uses_text(uses: u32) -> String {
    let names: Vec<&str> = USE_NAMES.iter().enumerate().filter(|(i, _)| uses & (1 << i) != 0).map(|(_, n)| *n).collect();
    if names.is_empty() { "-".to_string() } else { names.join(",") }
}

fn desc_text(d: &Desc) -> String {
    format!(
        "#{} {:#x}+{} {} {}{}",
        d.id,
        d.start,
        size_text(d.len),
        KIND_NAMES.get(d.kind).copied().unwrap_or("?"),
        crate::shadow::mem_class::NAMES.get(d.class).copied().unwrap_or("?"),
        if d.default_heap { " default-heap" } else { "" }
    )
}

/// Size buckets of the copies.
const SIZE_BUCKETS: [(u64, &str); 5] =
    [(64 << 10, "<64K"), (1 << 20, "<1M"), (16 << 20, "<16M"), (256 << 20, "<256M"), (u64::MAX, ">=256M")];

fn bucket(len: u64) -> usize {
    SIZE_BUCKETS.iter().position(|&(top, _)| len < top).unwrap_or(SIZE_BUCKETS.len() - 1)
}

/// The lines for `rows` and `textures` counted over `frames` frames.
pub(crate) fn report(rows: &[Row], textures: &[TexRow], frames: u64) -> Vec<String> {
    let n = frames.max(1);
    let f = n as f64;
    let mut out = Vec::new();
    // Refreshes.
    let mut refreshed: Vec<&Row> = rows.iter().filter(|r| r.bytes() != 0).collect();
    refreshed.sort_by(|a, b| b.bytes().cmp(&a.bytes()).then(a.desc.id.cmp(&b.desc.id)));
    let total: u64 = refreshed.iter().map(|r| r.bytes()).sum();
    let ranges: u64 = refreshed.iter().map(|r| r.c[RANGES]).sum();
    let top = |k: usize| refreshed.iter().take(k).map(|r| r.bytes()).sum::<u64>();
    let mut writers = [0u64; WRITERS];
    let (mut s_bytes, mut s_changed, mut s_chunks, mut s_idle) = (0, 0, 0, 0);
    for r in &refreshed {
        for (w, total) in writers.iter_mut().enumerate() {
            *total += r.c[BY_WRITER + w];
        }
        s_bytes += r.c[S_BYTES];
        s_changed += r.c[S_CHANGED];
        s_chunks += r.c[S_CHUNKS];
        s_idle += r.c[S_IDLE];
    }
    let writer_text: Vec<String> =
        WRITER_NAMES.iter().zip(writers).map(|(name, bytes)| format!("{name} {:.1}", mb(bytes, f))).collect();
    out.push(format!(
        "volume (VICTORY_VOLUME), {n} frames: refreshes {:.1} MB/frame in {:.0} ranges/frame from {} copies; the top 5 copies {:.0}%, \
         the top 25 {:.0}%; by writer (MB/frame): {}; compared {:.2} MB of it: {:.0}% of the bytes changed, {:.0}% of the {} KiB chunks \
         held what the copy had",
        mb(total, f),
        ranges as f64 / f,
        refreshed.len(),
        pct(top(5), total),
        pct(top(TOP_COPIES), total),
        writer_text.join(", "),
        s_bytes as f64 / 1e6,
        pct(s_changed, s_bytes),
        pct(s_idle, s_chunks),
        CHUNK >> 10,
    ));
    // By kind and by size.
    let mut kinds = [(0u64, 0usize); KIND_NAMES.len()];
    let mut sizes = [(0u64, 0usize); SIZE_BUCKETS.len()];
    for r in &refreshed {
        let k = r.desc.kind.min(KIND_NAMES.len() - 1);
        kinds[k].0 += r.bytes();
        kinds[k].1 += 1;
        let b = bucket(r.desc.len);
        sizes[b].0 += r.bytes();
        sizes[b].1 += 1;
    }
    let kind_text: Vec<String> = KIND_NAMES
        .iter()
        .zip(kinds)
        .filter(|(_, (bytes, _))| *bytes != 0)
        .map(|(name, (bytes, copies))| format!("{name} {:.1} ({copies})", mb(bytes, f)))
        .collect();
    let size_text: Vec<String> = SIZE_BUCKETS
        .iter()
        .zip(sizes)
        .filter(|(_, (bytes, _))| *bytes != 0)
        .map(|((_, name), (bytes, copies))| format!("{name} {:.1} ({copies})", mb(bytes, f)))
        .collect();
    out.push(format!(
        "volume refreshes by kind, MB/frame (copies): {}; by copy size: {}",
        if kind_text.is_empty() { "-".to_string() } else { kind_text.join(", ") },
        if size_text.is_empty() { "-".to_string() } else { size_text.join(", ") },
    ));
    for (i, r) in refreshed.iter().take(TOP_COPIES).enumerate() {
        let c = &r.c;
        let per_frame = c[BYTES] as f64 / f;
        let compared = if c[S_BYTES] == 0 {
            "not compared".to_string()
        } else {
            format!("changed {:.0}%, idle chunks {:.0}%", pct(c[S_CHANGED], c[S_BYTES]), pct(c[S_IDLE], c[S_CHUNKS]))
        };
        let by: Vec<String> = WRITER_NAMES
            .iter()
            .enumerate()
            .filter(|&(w, _)| c[BY_WRITER + w] != 0)
            .map(|(w, name)| format!("{name} {:.0}%", pct(c[BY_WRITER + w], c[BYTES])))
            .collect();
        out.push(format!(
            "volume refresh {:>2}: {} uses {}: {:.2} MB/frame, {:.1} ranges/frame, in {}/{n} frames, {:.0}% of its size a frame; {}; \
             by {}; landed back {:.2} MB/frame",
            i + 1,
            desc_text(&r.desc),
            uses_text(r.uses),
            per_frame / 1e6,
            c[RANGES] as f64 / f,
            c[FRAMES].min(n),
            if r.desc.len == 0 { 0.0 } else { 100.0 * per_frame / r.desc.len as f64 },
            compared,
            by.join(", "),
            mb(c[L_WRITTEN], f),
        ));
    }
    // Landings.
    let mut landed: Vec<&Row> = rows.iter().filter(|r| r.c[L_FETCHED] != 0 || r.c[L_WRITTEN] != 0).collect();
    landed.sort_by(|a, b| b.c[L_FETCHED].cmp(&a.c[L_FETCHED]).then(a.desc.id.cmp(&b.desc.id)));
    let fetched: u64 = landed.iter().map(|r| r.c[L_FETCHED]).sum();
    let written: u64 = landed.iter().map(|r| r.c[L_WRITTEN]).sum();
    let pieces: u64 = landed.iter().map(|r| r.c[L_PIECES]).sum();
    let new: u64 = landed.iter().map(|r| r.c[L_NEW]).sum();
    let ltop = |k: usize| landed.iter().take(k).map(|r| r.c[L_FETCHED]).sum::<u64>();
    out.push(format!(
        "volume landings: {:.1} MB/frame of the card's writes looked at, {:.1} MB/frame new to the copy's CPU side (blocks of 32 \
         bytes), {:.1} MB/frame put into title memory, {:.0} pieces/frame, {} copies; the top 5 {:.0}% of the bytes looked at \
         (whether the title reads them after is not known)",
        mb(fetched, f),
        mb(new, f),
        mb(written, f),
        pieces as f64 / f,
        landed.len(),
        pct(ltop(5), fetched),
    ));
    for (i, r) in landed.iter().take(TOP_LANDINGS).enumerate() {
        let c = &r.c;
        out.push(format!(
            "volume landing {:>2}: {} uses {}: looked at {:.2} MB/frame, new to the copy {:.2}, put {:.2} MB/frame, {:.1} \
             pieces/frame, in {}/{n} frames; refreshed {:.2} MB/frame",
            i + 1,
            desc_text(&r.desc),
            uses_text(r.uses),
            mb(c[L_FETCHED], f),
            mb(c[L_NEW], f),
            mb(c[L_WRITTEN], f),
            c[L_PIECES] as f64 / f,
            c[L_FRAMES].min(n),
            mb(c[BYTES], f),
        ));
    }
    // Textures.
    let mut tex: Vec<&TexRow> = textures.iter().filter(|t| t.bytes != 0).collect();
    tex.sort_by(|a, b| b.bytes.cmp(&a.bytes).then(a.memory.cmp(&b.memory)));
    let tex_total: u64 = tex.iter().map(|t| t.bytes).sum();
    let uploads: u64 = tex.iter().map(|t| t.uploads).sum();
    out.push(format!(
        "volume textures: {:.1} MB/frame of title memory detiled, {:.1} refreshes/frame that read some, {} textures; the top 5 {:.0}%",
        mb(tex_total, f),
        uploads as f64 / f,
        tex.len(),
        pct(tex.iter().take(5).map(|t| t.bytes).sum(), tex_total),
    ));
    for (i, t) in tex.iter().take(TOP_TEXTURES).enumerate() {
        let [w, h, format, levels] = t.shape;
        out.push(format!(
            "volume texture {:>2}: {:#x} {w}x{h} format {format:#x} {levels} levels: {:.2} MB/frame, {:.2} reads/frame, in {}/{n} frames",
            i + 1,
            t.memory,
            mb(t.bytes, f),
            t.uploads as f64 / f,
            t.frames.min(n),
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(id: u64, start: u64, len: u64, kind: usize, bytes: u64) -> Row {
        let mut r = Row { desc: Desc { id, start, len, kind, class: 2, default_heap: false }, uses: 0, c: [0; COUNTERS] };
        r.c[BYTES] = bytes;
        r.c[BY_WRITER + WATCH] = bytes;
        r.c[RANGES] = 10;
        r.c[FRAMES] = 5;
        r
    }

    #[test]
    fn changed_bytes_count_by_words() {
        let a = vec![0u8; 20];
        let mut b = a.clone();
        assert_eq!(changed_bytes(&a, &b), 0);
        b[0] = 1;
        b[1] = 1;
        assert_eq!(changed_bytes(&a, &b), 8);
        b[9] = 1;
        assert_eq!(changed_bytes(&a, &b), 16);
        // The tail past the last word, byte by byte.
        b[18] = 1;
        assert_eq!(changed_bytes(&a, &b), 17);
    }

    #[test]
    fn chunks_spread_over_the_runs() {
        assert!(chunks_of(&[]).is_empty());
        // Small: one chunk cut to the run.
        assert_eq!(chunks_of(&[(100, 200)]), vec![(100, 100)]);
        // Two runs of 64 KiB: four chunks, two in each.
        let runs = [(0x10000, 0x20000), (0x50000, 0x60000)];
        let chunks = chunks_of(&runs);
        assert_eq!(chunks, vec![(0x10000, CHUNK), (0x18000, CHUNK), (0x50000, CHUNK), (0x58000, CHUNK)]);
        // Never past a run's end.
        for (at, n) in chunks_of(&[(0, 5000), (9000, 9100)]) {
            assert!(n <= CHUNK && (at + n <= 5000 || (at >= 9000 && at + n <= 9100)), "{at} {n}");
        }
    }

    #[test]
    fn the_report_ranks_and_totals_the_copies() {
        // 30 copies: 1 MB, 2 MB, ... 30 MB over 10 frames.
        let rows: Vec<Row> = (1..=30u64).map(|i| row(i, 0x1000_0000 * i, 64 << 20, 3 + (i as usize % 2), i * 1_000_000)).collect();
        let lines = report(&rows, &[], 10);
        // Header, kinds, 25 copies, landings header, textures header.
        assert_eq!(lines.len(), 2 + 25 + 1 + 1, "{lines:#?}");
        assert!(lines[0].starts_with("volume (VICTORY_VOLUME), 10 frames: refreshes 46.5 MB/frame in 30 ranges/frame from 30 copies"), "{}", lines[0]);
        // Top 5 = 30+29+28+27+26 = 140 of 465.
        assert!(lines[0].contains("the top 5 copies 30%"), "{}", lines[0]);
        assert!(lines[0].contains("title-watch 46.5"), "{}", lines[0]);
        assert!(lines[1].contains("card buffer") && lines[1].contains("PC window") && lines[1].contains("<256M 46.5 (30)"), "{}", lines[1]);
        assert!(lines[2].starts_with("volume refresh  1: #30 0x1e0000000+64M card buffer wc uses -: 3.00 MB/frame"), "{}", lines[2]);
        assert!(lines[2].contains("in 5/10 frames") && lines[2].contains("not compared") && lines[2].contains("title-watch 100%"), "{}", lines[2]);
        assert!(lines[26].starts_with("volume refresh 25: #6 "), "{}", lines[26]);
    }

    #[test]
    fn the_report_says_compared_bytes_landings_and_textures() {
        let mut a = row(7, 0x2000_0000, 1 << 20, 3, 2_000_000);
        a.uses = VERTEX | UAV | WRITTEN;
        a.desc.default_heap = true;
        a.c[S_BYTES] = 16384;
        a.c[S_CHANGED] = 4096;
        a.c[S_CHUNKS] = 4;
        a.c[S_IDLE] = 3;
        a.c[L_FETCHED] = 4_000_000;
        a.c[L_WRITTEN] = 1_000_000;
        a.c[L_PIECES] = 8;
        a.c[L_FRAMES] = 2;
        a.c[L_NEW] = 2_000_000;
        let tex = TexRow { memory: 0x3000_0000, shape: [1920, 1080, 0x1a, 1], bytes: 8_000_000, uploads: 4, frames: 2, last: 0 };
        let lines = report(&[a], &[tex], 2);
        let text = lines.join("\n");
        assert!(lines[0].contains("compared 0.02 MB of it: 25% of the bytes changed, 75% of the 4 KiB chunks"), "{text}");
        assert!(lines[2].contains("default-heap uses vtx,uav,shader-written") && lines[2].contains("changed 25%, idle chunks 75%"), "{text}");
        assert!(lines[2].contains("landed back 0.50 MB/frame") && lines[2].contains("95% of its size a frame"), "{text}");
        assert!(lines[3].starts_with("volume landings: 2.0 MB/frame of the card's writes looked at, 1.0 MB/frame new to the copy"), "{text}");
        assert!(lines[3].contains("0.5 MB/frame put"), "{text}");
        assert!(lines[4].starts_with("volume landing  1: #7 0x20000000+1M card buffer wc") && lines[4].contains("refreshed 1.00 MB/frame"), "{text}");
        assert!(lines[4].contains("looked at 2.00 MB/frame, new to the copy 1.00, put 0.50 MB/frame"), "{text}");
        assert!(lines[5].starts_with("volume textures: 4.0 MB/frame"), "{text}");
        assert!(lines[6].starts_with("volume texture  1: 0x30000000 1920x1080 format 0x1a 1 levels: 4.00 MB/frame, 2.00 reads/frame, in 2/2 frames"), "{text}");
    }

    #[test]
    fn entries_count_frames_once_and_take_their_turns() {
        let e = register(Desc { id: u64::MAX - 7, start: 0x1000, len: 0x1000, ..Desc::default() });
        let mut turns = 0;
        for _ in 0..SAMPLE_EVERY * 2 {
            turns += u32::from(e.turn());
            e.refreshed(&[0, 0, 100, 0, 0]);
        }
        assert_eq!(turns, 2);
        assert_eq!(e.c[BYTES].load(Relaxed), 100 * SAMPLE_EVERY * 2);
        assert_eq!(e.c[FRAMES].load(Relaxed), 1);
        e.refreshed(&[0; WRITERS]);
        assert_eq!(e.c[BYTES].load(Relaxed), 100 * SAMPLE_EVERY * 2);
        // A probe: planned bytes, or the actual ones as unwatched; chunks
        // compared with what the copy holds after.
        let held = vec![1u8; 64];
        Probe { entry: e.clone(), split: [5, 0, 0, 0, 0], chunks: vec![(0x1000, vec![1u8; 32]), (0x1020, vec![0u8; 32])] }
            .done(None, 3, |at, n| &held[at - 0x1000..at - 0x1000 + n]);
        assert_eq!(e.c[BY_WRITER + FIRST].load(Relaxed), 5);
        assert_eq!(e.c[RANGES].load(Relaxed), 3);
        assert_eq!([S_BYTES, S_CHANGED, S_CHUNKS, S_IDLE].map(|i| e.c[i].load(Relaxed)), [64, 32, 2, 1]);
        Probe { entry: e.clone(), split: [5, 0, 0, 0, 0], chunks: Vec::new() }.done(Some(9), 1, |_, _| &held[..0]);
        assert_eq!(e.c[BY_WRITER + UNWATCHED].load(Relaxed), 9);
        assert_eq!(e.c[BY_WRITER + FIRST].load(Relaxed), 5);
        e.landed(10, 5);
        e.landed(10, 0);
        assert_eq!((e.c[L_FETCHED].load(Relaxed), e.c[L_PIECES].load(Relaxed), e.c[L_FRAMES].load(Relaxed)), (20, 2, 1));
        e.new_to_copy(0);
        e.new_to_copy(64);
        assert_eq!(e.c[L_NEW].load(Relaxed), 64);
        e.used(VERTEX);
        e.used(INDEX);
        assert_eq!(uses_text(e.uses.load(Relaxed)), "vtx,idx");
        e.used(BVH | COPY | ADDR);
        assert_eq!(uses_text(e.uses.load(Relaxed)), "vtx,idx,bvh-input,copy,by-address");
        // Gone from the registry once only it holds the counters.
        let id = e.desc.id;
        drop(e);
        let _ = take_rows();
        assert!(REGISTRY.lock().unwrap().as_ref().is_none_or(|m| !m.contains_key(&id)));
    }

    #[test]
    fn sizes_and_buckets() {
        assert_eq!(size_text(64 << 20), "64M");
        assert_eq!(size_text(1536 << 10), "1.5M");
        assert_eq!(size_text(4096), "4K");
        assert_eq!(size_text(100), "100B");
        assert_eq!(bucket(4096), 0);
        assert_eq!(bucket(64 << 10), 1);
        assert_eq!(bucket(300 << 20), 4);
    }
}
