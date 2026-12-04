//! Steps of a submission that read title memory flights in the air may
//! still write, done on the card in the flights' order instead of on the
//! CPU after a wait for them (`VICTORY_CARD_STEPS`, see [`stage`]).

use std::sync::Arc;

use super::*;
use crate::shadow::Shadow;

/// The stage (`VICTORY_CARD_STEPS`; off by default): `1` constant buffers
/// of descriptor tables (`Step::Fill` with a slot of its own), `2` the
/// title's buffer copies (`Step::Copy`) too, with the steps of the same
/// submission that depend on them. Only with the relay's second stage
/// (`relay_exact`).
///
/// Why: eleven dispatches a frame (the skinning passes, in two early
/// submissions) write through a view of the title's whole 174 MB heap, at
/// places they read out of job records in buffers: no bound of what they
/// write is known before they ran (frame capture replay2: 17af15c4015cb4b6,
/// 55679a0547649d0b, 89d08e561897d4e5, fdd56d97a806bcca and three more,
/// all through one view at offset 5920 of the title's bindless table). The
/// title's ring of constants lies in the same heap. One constant buffer of
/// 480 bytes and one copy of 20 KiB a frame, at a new place of the ring
/// each time, waited for these passes to land: 25-30 ms of a 105 ms frame,
/// the submitting thread standing (run record-1; with `VICTORY_FILL_TITLE=1`
/// in run relaycopy-1 the copy alone took over the wait).
///
/// What is done: a list of ours goes to the card in front of the
/// submission's lists, in the same call. It copies the bytes read from the
/// host copy that the flights write into a buffer of ours, and from there
/// to the destination's host copy (a copy), or the fill's descriptor slot
/// is pointed at that buffer (a fill; the slot is the fill's alone, the
/// root signatures say such descriptors are volatile, and the list that
/// names it has not gone to the card).
///
/// Why that is the value the CPU would have read after the wait. After the
/// wait title memory holds, for every byte read, what the title wrote, or
/// what the last of the flights that wrote it wrote (the landings put it
/// there, in order). The host copy on the card holds the same when our list
/// runs: every flight that may write one of these bytes writes this same
/// host copy ([`holder`]: a write through another host copy, a read-back
/// or a value written behind a flight there, and the old wait is taken),
/// they are all ahead of our list on the queue, and the title's own bytes
/// are brought up to date by a refresh step of our list, which is prepared
/// like any other list's (also under flights' declared writes:
/// `stale_under_flights`, which settles if it cannot). Nothing of this
/// submission writes these bytes earlier than our list: the steps are done
/// in front of all its lists in either case, and among themselves in the
/// order they stand in wherever one depends on another: [`plan`] takes
/// every copy and fill of the submission that writes what a taken one
/// reads or writes, or reads what a taken one writes. Every draw that
/// reads a buffer view of the heap relies on the same refresh and the same
/// order; what is new is only that a constant buffer and a copy do too.
/// Where a page is not mapped the host copy may hold other bytes than the
/// CPU's copy would have left: refused.
///
/// For a copy's destination our list declares a shader write, exactly the
/// bytes copied, after a refresh of them: from there on it is what any
/// shader's write is. The relay compares, and puts what changed into title
/// memory before the title is told anything of this flight (its
/// bottom-of-pipe writes and fences come after, in order); CPU steps of
/// later submissions that read it find it declared and wait, or are done
/// here. Refused: a step of the submission that cannot be taken (a texture,
/// vertices expanded, a fill of memory of another kind) reads the
/// destination behind the copy, or a refresh brings another host copy of it
/// up to date ([`plan`], [`elsewhere`]). While such a copy is in the air a
/// submission that refreshes another host copy of its destination, or
/// reads it in a step that is not checked otherwise, waits for it
/// ([`copied_read`]); with the copy done on the CPU it was there at once.
///
/// What stage 2 does not see: code of ours that reads title memory away
/// from a submission's steps (the pass over textures picked by index, while
/// a list is recorded). With the CPU's copy such a read of the destination
/// found the bytes at once; now it finds them when the flight has landed.
/// The landing tells the guards (`crate::watch::landing`), so a texture
/// made from older bytes is made again. This is why stage 2 is its own.
pub(super) fn stage() -> u32 {
    static STAGE: OnceLock<u32> = OnceLock::new();
    *STAGE.get_or_init(|| match std::env::var("VICTORY_CARD_STEPS").ok().as_deref() {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    })
}

/// Whether a copy at its place in a list ([`place`]) is only in the way of
/// what is done on the card in front of the lists if that stands behind it in
/// them (`VICTORY_PLACED_ORDER=1`; off: wherever it stands), and a
/// submission where it does is cut behind the copy's list ([`cut_for`]). Off:
/// the case did not come up once in runs submit-1 to submit-3, so it has only
/// its tests behind it.
///
/// The fills of constant buffers read the title's ring (7,500 a frame in the
/// opening), and one copy of a few hundred bytes a frame writes into it at its
/// place in a list. The whole submission was refused for it, and stood 40 to
/// 60 ms until the flights had landed (run n19).
fn placed_order() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_PLACED_ORDER") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_PLACED_ORDER"))
}

/// Why [`plan`] refuses for [`place`].
const BEHIND_PLACED: &str = "a copy at its place in a list writes what it reads, or reads or writes what it writes";

/// The bytes of our buffer between reading and writing: what one submission
/// may do this way (each place read once, however many fills take it).
const BETWEEN: u64 = 4 << 20;

/// Whether the buffer of each list of ours ([`Own`]) is kept for the run
/// once made, so that the slots its steps make constant views of in title
/// heaps need not hold it (`VICTORY_STEP_BUFFERS_KEPT=1`; off by default:
/// each slot holds the buffer it shows, as before). From edsuuu/VI-BR-PORT
/// 445cad13a (on by default there).
///
/// The lists and their buffers go back to [`POOL`] when they land (with
/// the switch always, whatever `allocator_cap` says), so a slot never shows
/// freed memory either way. But each of the 11,000 slots a frame (a street)
/// held the buffer it showed and let go of the one before, which the lists
/// take in turn: an AddRef, a retirement under the one lock every thread
/// making descriptors takes (`crate::host::retire_resource`) and a Release
/// later, for each slot. There: most of the 2.4% of the submitting thread in
/// `constant_at` (keep 2.0%, retire 1.9%), and its share on the threads
/// beside. With the switch a buffer is also kept by a reference of its own
/// that is never given back, made with it. Only with `VICTORY_CARD_STEPS`.
fn buffers_kept() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_STEP_BUFFERS_KEPT"))
}

/// The most steps of a submission done this way.
const MOST: usize = 12288;

/// The most bytes between two places of one host copy read by one copy into
/// the buffer between (`VICTORY_CARD_STEPS_JOIN`, e.g. 4096 as upstream; 0
/// or unset: each place its own copy, as before).
///
/// From readmet3xt-lab/foxhound 7c535276b (there 4096 when unset; off here
/// until measured on our card).
///
/// A frame's 2,000-5,000 fills of constant buffers read some hundreds of
/// bytes each out of the title's ring, one after the other: each was a copy
/// of its own on the card, and with the copy back out of it 10,000 commands
/// a frame of the card's ~11,000 (run of 2026-11-28 04:05, the card 92 %
/// busy in the drive). The gaps are copied too (into our buffer only: no
/// step reads them), and the refresh of the host copy covers them already
/// (it runs from the first range read to the last).
fn join_gap() -> usize {
    static GAP: OnceLock<usize> = OnceLock::new();
    *GAP.get_or_init(|| {
        std::env::var("VICTORY_CARD_STEPS_JOIN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)
    })
}

/// A range of a host copy that steps read, and where it goes in the buffer
/// between ([`lay_out`]).
#[derive(Clone, Copy, Debug, Default)]
struct Place {
    /// The host copy, by its address.
    from: usize,
    src: usize,
    len: usize,
    level: u32,
    /// Read through a descriptor slot: a constant buffer view, whose address
    /// must lie on 256 bytes.
    slot: bool,
    at: u64,
}

/// One copy into the buffer between: of the host copy that place `first`
/// reads, `[src, src + len)` to `at`.
#[derive(Debug)]
struct Span {
    first: usize,
    src: usize,
    len: usize,
    level: u32,
    at: u64,
}

/// Lays out the places in the buffer between (sets their `at`) and returns
/// the copies that bring them there: the places of one host copy and level
/// in address order, one copy for each run whose gaps are at most `gap`
/// bytes. A place in a run lies as far from the run's start as its address
/// does, and a run starts at an offset that is its address's modulo 256, so
/// a place on 256 bytes in title memory is on 256 bytes here too. A place
/// read by a slot whose address is not on 256 bytes gets a copy of its own
/// at an offset on 256 bytes, as every place did with no joining (`gap` 0
/// keeps that for all).
fn lay_out(places: &mut [Place], gap: usize) -> Vec<Span> {
    let mut order: Vec<usize> = (0..places.len()).collect();
    order.sort_by_key(|&i| (places[i].from, places[i].level, places[i].src));
    let mut spans: Vec<Span> = Vec::new();
    // Whether the last span takes more places.
    let mut open = false;
    let mut end = 0u64;
    for i in order {
        let p = places[i];
        let mirrored = gap > 0 && (!p.slot || p.src % 256 == 0);
        let joins = open
            && mirrored
            && spans.last().is_some_and(|s| {
                places[s.first].from == p.from && s.level == p.level && p.src <= s.src + s.len + gap
            });
        if joins {
            let s = spans.last_mut().unwrap_or_else(|| unreachable!());
            s.len = s.len.max(p.src + p.len - s.src);
            places[i].at = s.at + (p.src - s.src) as u64;
            end = end.max(s.at + s.len as u64);
        } else {
            let base = end.next_multiple_of(256);
            let at = if mirrored { base + (p.src % 256) as u64 } else { base };
            places[i].at = at;
            spans.push(Span { first: i, src: p.src, len: p.len, level: p.level, at });
            end = at + p.len as u64;
            open = mirrored;
        }
    }
    spans
}

/// How a fill's bytes get where its list reads them, if the card brings
/// them.
#[derive(Clone)]
pub(super) enum FillTo {
    /// A descriptor slot that shows the fill's memory, and nothing else does
    /// (title heap, slot): it is made to show our buffer instead.
    Slot(usize, u32),
    /// A buffer the card can write, filled from its beginning.
    Buffer(ID3D12Resource),
}

/// Title memory something in the air writes: the host copy it goes through
/// (`None`: none, the bytes reach title memory when the flight lands), from,
/// to, and whether it is the destination of a copy done here.
pub(super) struct Writer {
    shadow: Option<Arc<Shadow>>,
    from: usize,
    to: usize,
    copy: bool,
}

impl Writer {
    /// The title memory it writes (from, to).
    pub(super) fn span(&self) -> (usize, usize) {
        (self.from, self.to)
    }

    /// The host copy whose shaders wrote it, where the bytes stand until
    /// they land (not the destination of a copy done here, nor none).
    pub(super) fn shader_copy(&self) -> Option<&Arc<Shadow>> {
        self.shadow.as_ref().filter(|_| !self.copy)
    }
}

/// What `items` of the line write.
pub(super) fn writers(items: &[Late]) -> Vec<Writer> {
    let mut out = Vec::new();
    for item in items {
        match item {
            Late::Run(flight) => {
                for (shadow, ranges) in &flight.back {
                    out.extend(ranges.iter().map(|&(from, to)| Writer {
                        shadow: Some(shadow.clone()),
                        from,
                        to,
                        copy: false,
                    }));
                }
                for &i in &flight.order {
                    for &(_, at, [row, rows, pitch]) in &flight.lists[i].host().deferred().backs {
                        out.push(Writer {
                            shadow: None,
                            from: at,
                            to: at + rows.saturating_sub(1) * pitch + row,
                            copy: false,
                        });
                    }
                }
                // From trustno1-coder/VIctory-NVIDIA 1da999c40: the texels
                // the flight's shaders wrote reach title memory only when it
                // lands, so a shadow's bytes there are stale until then.
                if super::texback_hazards() {
                    out.extend(flight.texture_back_ranges.iter().map(|&(from, to)| Writer {
                        shadow: None,
                        from,
                        to,
                        copy: false,
                    }));
                }
                out.extend(flight.own.iter().flat_map(Taken::copied));
            }
            Late::Write(at, _, bytes) => out.push(Writer {
                shadow: None,
                from: *at,
                to: *at + *bytes,
                copy: false,
            }),
            Late::Signal(..) => {}
        }
    }
    out
}

/// The destinations of copies done here that have not landed.
pub(super) fn copies(line: &Line) -> Vec<Writer> {
    if stage() < 2 {
        return Vec::new();
    }
    let flying = line.line.iter().filter_map(|l| match l {
        Late::Run(flight) => flight.own.as_ref(),
        _ => None,
    });
    let landing = line.landing.iter().filter(|w| w.copy).map(|w| Writer {
        shadow: w.shadow.clone(),
        ..*w
    });
    flying.flat_map(Taken::copied).chain(landing).collect()
}

/// Whether `runs` refresh another host copy of a destination in `copies`,
/// or read it in a step that flights are not waited for otherwise
/// (`Step::Host`): that reads title memory, where the copy is not yet.
pub(super) fn copied_read(copies: &[Writer], runs: &[&HostList]) -> bool {
    if copies.is_empty() {
        return false;
    }
    runs.iter().any(|list| {
        list.deferred().copies.iter().any(|step| match step {
            Step::Refresh(shadow, at, len) => copies
                .iter()
                .any(|w| w.from < *at + *len && *at < w.to && w.shadow.as_ref().is_none_or(|s| !Arc::ptr_eq(s, shadow))),
            Step::Host(_, (from, to)) => copies.iter().any(|w| w.from < *to && *from < w.to),
            _ => false,
        })
    })
}

/// What a step of a submission does to title memory, as the plan sees it.
/// `asked`: flights in the air stop it from being done on the CPU now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Does {
    Copy { dst: usize, src: usize, len: usize, asked: bool },
    /// `to`: its memory can be given the bytes on the card.
    Fill { src: usize, len: usize, asked: bool, to: bool },
    /// Another read on the CPU (a texture, vertices expanded).
    Read { from: usize, to: usize, asked: bool },
    /// A refresh of a host copy (named by its address).
    Refresh { shadow: usize, from: usize, to: usize },
    /// A copy that its list does on the card ([`place`]).
    Placed { dst: usize, src: usize, len: usize },
    /// Anything, anywhere.
    Run,
}

fn meet(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

/// The bytes `d` reads and writes as a copy or a fill (empty ranges for
/// what it does not).
fn reads_writes(d: &Does) -> Option<((usize, usize), (usize, usize))> {
    match *d {
        Does::Copy { dst, src, len, .. } => Some(((src, src + len), (dst, dst + len))),
        Does::Fill { src, len, .. } => Some(((src, src + len), (0, 0))),
        _ => None,
    }
}

fn touched(ranges: &[(usize, usize)], r: (usize, usize)) -> bool {
    touches(ranges, r.0, r.1)
}

/// The steps of `does` (by place) to be done on the card, in order, each
/// with its level; or why not. All that are asked for, and every copy and
/// fill that is in the way of one that is done there: it writes what that
/// one reads or writes, or reads what it writes, whichever comes first. So
/// what is left on the CPU writes none of their bytes, and reads of them
/// only what a taken copy has not been told to write yet: bytes a step
/// ahead of it reads, in title memory as it is.
///
/// `behind`: for [`BEHIND_PLACED`], the copy at its place and the first step
/// behind it that is in its way.
///
/// Steps of a level are done together, every read before every write; a
/// step that writes what an earlier one reads or writes, or reads what it
/// writes, is of a higher level. Our list does them level by level.
fn plan(does: &[Does], stage: u32, by_order: bool, behind: &mut Option<(usize, usize)>) -> Result<Vec<(usize, u32)>, &'static str> {
    let takes = |d: &Does| match *d {
        Does::Copy { .. } if stage < 2 => Err("a buffer copy (VICTORY_CARD_STEPS=2 does it on the card)"),
        Does::Fill { to: false, .. } => Err("a fill of memory the card cannot be given the bytes of"),
        _ => Ok(()),
    };
    let mut taken = vec![false; does.len()];
    let (mut read, mut written) = (Vec::new(), Vec::new());
    let mut more = Vec::new();
    for (i, d) in does.iter().enumerate() {
        match *d {
            Does::Run => return Err("a step of ours runs"),
            Does::Read { asked: true, .. } => return Err("a texture reads it"),
            Does::Copy { asked: true, .. } | Does::Fill { asked: true, .. } => more.push(i),
            _ => {}
        }
    }
    while !more.is_empty() {
        // (Joined once for the round: one by one the 2,800 fills of a frame
        // sorted the ranges each time, 16 ms of the submitting thread.)
        let (mut reads, mut writes) = (Vec::new(), Vec::new());
        for i in std::mem::take(&mut more) {
            takes(&does[i])?;
            taken[i] = true;
            if let Some((r, w)) = reads_writes(&does[i]) {
                if w.0 < w.1 && meet(r, w) {
                    return Err("a copy onto itself");
                }
                reads.push(r);
                writes.push(w);
            }
        }
        join_ranges(&mut read, reads);
        if writes.iter().any(|w| w.0 < w.1) {
            join_ranges(&mut written, writes);
        }
        if taken.iter().filter(|t| **t).count() > MOST {
            return Err("too many steps depend on it");
        }
        for (i, d) in does.iter().enumerate() {
            // A fill that cannot be taken is looked at below.
            if taken[i] || matches!(d, Does::Fill { to: false, .. }) {
                continue;
            }
            if let Some((r, w)) = reads_writes(d)
                && (touched(&written, r) || touched(&written, w) || touched(&read, w))
            {
                more.push(i);
            }
        }
    }
    // A copy at its place in a list comes after what is done in front of all
    // of them: as it should after the steps ahead of it, but not after those
    // behind it that read or write its bytes.
    for (p, d) in does.iter().enumerate() {
        if let Does::Placed { dst, src, len } = *d
            && (touched(&read, (dst, dst + len)) || touched(&written, (dst, dst + len)) || touched(&written, (src, src + len)))
        {
            let (to, from) = ((dst, dst + len), (src, src + len));
            let in_the_way = |i: usize| {
                reads_writes(&does[i]).is_some_and(|(r, w)| meet(r, to) || w.0 < w.1 && (meet(w, to) || meet(w, from)))
            };
            let found = (p + 1..does.len()).find(|&i| taken[i] && in_the_way(i));
            *behind = found.map(|i| (p, i));
            if !by_order || found.is_some() {
                return Err(BEHIND_PLACED);
            }
        }
    }
    let order: Vec<usize> = (0..does.len()).filter(|&i| taken[i]).collect();
    // What stays on the CPU and reads what an earlier taken copy writes
    // would read it too early.
    let mut behind: Vec<(usize, usize)> = Vec::new();
    for (i, d) in does.iter().enumerate() {
        if taken[i] {
            if let Some((_, w)) = reads_writes(d)
                && w.0 < w.1
            {
                join_ranges(&mut behind, [w]);
            }
            continue;
        }
        match *d {
            Does::Read { from, to, .. } if touched(&behind, (from, to)) => {
                return Err("a texture or expanded vertices read what it writes");
            }
            Does::Fill { src, len, .. } if touched(&behind, (src, src + len)) => {
                return Err("a fill of memory the card cannot be given the bytes of reads what it writes");
            }
            _ => {}
        }
    }
    let mut out: Vec<(usize, u32)> = Vec::with_capacity(order.len());
    // The copies among them, which alone put others behind them or have to
    // stand behind others.
    let mut copies: Vec<usize> = Vec::new();
    for &i in &order {
        let Some((r, w)) = reads_writes(&does[i]) else {
            continue;
        };
        let writes = w.0 < w.1;
        let mut level = 0;
        // Behind what writes what this reads or writes, and, if this
        // writes, behind what reads it. (Not a boxed iterator: an
        // allocation for each of a frame's 2,800 fills. From
        // Biskwit/VIctory-reloaded 0cbf553 (via bymsec/victory-rx580
        // 6292efd7a7), plain code, the same levels.)
        let mut behind_of = |k: usize| {
            let (j, at): (usize, u32) = out[k];
            if let Some((jr, jw)) = reads_writes(&does[j])
                && at >= level
                && (meet(jw, r) || meet(jw, w) || meet(jr, w))
            {
                level = at + 1;
            }
        };
        if writes {
            (0..out.len()).for_each(&mut behind_of);
        } else {
            copies.iter().copied().for_each(&mut behind_of);
        }
        if writes {
            copies.push(out.len());
        }
        out.push((i, level));
    }
    Ok(out)
}

/// Whether a refresh of `does` brings a host copy other than `shadow` up to
/// date in `[from, to)`.
fn elsewhere(does: &[Does], shadow: usize, from: usize, to: usize) -> bool {
    does.iter().any(|d| match *d {
        Does::Refresh { shadow: s, from: a, to: b } => s != shadow && meet((a, b), (from, to)),
        _ => false,
    })
}

/// The host copy that holds `[from, to)` on the card once what `writers`
/// write is there: the one they all write it through, or without any the
/// one shaders would be given.
fn holder(writers: &[Writer], from: usize, to: usize) -> Result<Arc<Shadow>, &'static str> {
    holder_of(writers.iter().filter(|w| meet((w.from, w.to), (from, to))), from, to)
}

/// [`holder`], given the writers that meet `[from, to)`.
fn holder_of<'a>(meeting: impl Iterator<Item = &'a Writer>, from: usize, to: usize) -> Result<Arc<Shadow>, &'static str> {
    let mut found: Option<&Arc<Shadow>> = None;
    for w in meeting {
        match (&w.shadow, found) {
            (None, _) => return Err("a read-back or a value behind a flight is written there"),
            (Some(s), Some(f)) if !Arc::ptr_eq(s, f) => return Err("flights write it through two host copies"),
            (Some(s), _) => found = Some(s),
        }
    }
    let shadow = match found {
        Some(s) => s.clone(),
        None => crate::shadow::find(from as u64, (to - from) as u64).ok_or("no host copy of it")?,
    };
    let (start, len) = shadow.span();
    if shadow.in_place() || (from as u64) < start || to as u64 > start + len {
        return Err("no host copy holds all of it");
    }
    Ok(shadow)
}

/// Whether the writers [`holder`] looks at are found through [`WriterIndex`]
/// (on by default; `VICTORY_CARD_STEPS_INDEX=0`: each look goes over all of
/// them). Both find the same writers (test below).
///
/// From edsuuu/VI-BR-PORT 2418ca19e, default on as in r6700xt 0ddec554f
/// (measured on there as part of a -3.4 ms/frame combo).
///
/// A submission's steps on the card look for the holder of each place they
/// read, and the fills of the title's ring of constants each read a place of
/// their own: in the prison's window view (run prisao-pfC1, 28 Nov) 7,500 to
/// 8,600 fills a frame were done on the card against 1,000-1,600 with Lucia
/// facing the cell, and the submitting thread's time ahead of its preparing
/// (where they are planned) went from 1.6 to 6.0 ms a frame. Every look went
/// over the ranges all flights in the air write.
fn writer_index() -> bool {
    crate::toggled!("VICTORY_CARD_STEPS_INDEX")
}

/// The writers of a plan sorted by where they begin, each with the furthest
/// end among it and those before it: the ones that meet a range are found
/// from the last that begins before its end back to the first whose
/// furthest end is past its start. Writers added after it was made are not
/// in it ([`WriterIndex::meeting`] takes them apart).
struct WriterIndex {
    /// Places in the writers, by `from`.
    order: Vec<u32>,
    /// The furthest `to` of `order[..=k]`.
    reach: Vec<usize>,
    /// How many writers it was made of.
    len: usize,
}

impl WriterIndex {
    fn new(writers: &[Writer]) -> WriterIndex {
        let mut order: Vec<u32> = (0..writers.len() as u32).collect();
        order.sort_unstable_by_key(|&i| writers[i as usize].from);
        let mut reach = Vec::with_capacity(order.len());
        let mut most = 0;
        for &i in &order {
            most = writers[i as usize].to.max(most);
            reach.push(most);
        }
        WriterIndex {
            order,
            reach,
            len: writers.len(),
        }
    }

    /// The writers of `writers` (the ones it was made of, and any added
    /// since) that meet `[from, to)`.
    fn meeting<'a>(&'a self, writers: &'a [Writer], from: usize, to: usize) -> impl Iterator<Item = &'a Writer> + 'a {
        let end = self.order.partition_point(|&i| writers[i as usize].from < to);
        let indexed = (0..end)
            .rev()
            .take_while(move |&k| self.reach[k] > from)
            .map(move |k| &writers[self.order[k] as usize])
            .filter(move |w| w.to > from);
        let added = writers[self.len.min(writers.len())..].iter().filter(move |w| meet((w.from, w.to), (from, to)));
        indexed.chain(added)
    }
}

/// What the steps of `runs` do, and which step each is (its list by address,
/// its place in it). `written`: what flights may write.
fn does_of(written: &[(usize, usize)], runs: &[&HostList]) -> (Vec<Does>, Vec<(usize, usize)>) {
    // (Thousands of steps: room for all of them at once. From
    // Biskwit/VIctory-reloaded 0cbf553 (via bymsec/victory-rx580 6292efd7a7).)
    let all = runs.iter().map(|l| l.deferred().copies.len()).sum();
    let mut does = Vec::with_capacity(all);
    // Which step each is. One list's lock at a time: a submission may
    // name a list twice.
    let mut steps = Vec::with_capacity(all);
    // (`VICTORY_PLACED_FEEDS`: a fill fed by a copy at its place ahead of it
    // is not held up by flights; it stays on the CPU, behind that copy.)
    let mut feeds = place::feeds_on().then(place::Feeds::<()>::default);
    // (`VICTORY_PLACED_FILL_CARD`: a fill the card reads out of a copy's host
    // copy at its draw is not held up by flights, and is not done here.)
    let carded = place::carded_now(runs, written);
    for list in runs {
        let at = std::ptr::from_ref::<HostList>(list) as usize;
        for (i, step) in list.deferred().copies.iter().enumerate() {
            let fed = feeds.as_mut().is_some_and(|f| f.step(step, written));
            does.push(match step {
                &Step::Copy(dst, src, len) => Does::Copy {
                    dst,
                    src,
                    len,
                    asked: copy_blocked(written, dst, src, len).is_some(),
                },
                Step::Fill(_, src, len, to) => {
                    let held = read_blocked(written, *src, *len);
                    if fed {
                        place::fed_held(held);
                    }
                    Does::Fill {
                        src: *src,
                        len: *len,
                        asked: held && !fed && !(held && !carded.is_empty() && carded.contains(&(at, i))),
                        to: to.is_some(),
                    }
                }
                Step::Texture(staging) => {
                    let (at, len) = staging.memory();
                    Does::Read {
                        from: at,
                        to: at + len,
                        asked: touches(written, at, at + len),
                    }
                }
                &Step::Host(_, (from, to)) if from < to => Does::Read { from, to, asked: false },
                Step::Refresh(shadow, at, len) => Does::Refresh {
                    shadow: Arc::as_ptr(shadow) as usize,
                    from: *at,
                    to: *at + *len,
                },
                Step::Run(_) => Does::Run,
                Step::Placed(p) => Does::Placed { dst: p.dst, src: p.src, len: p.len },
                Step::GpuWrite(..) | Step::Host(..) => continue,
            });
            steps.push((at, i));
        }
    }
    (does, steps)
}

/// With flights in the air: before which of `runs` the submission is cut so
/// that what reads or writes the bytes of a copy at its place in an earlier
/// list ([`BEHIND_PLACED`]) is done on the card in front of a submission of
/// its own, behind that copy.
pub(super) fn cut_for(runs: &[&HostList]) -> Option<usize> {
    if stage() == 0 || !relay_exact() || !placed_order() || runs.len() < 2 {
        return None;
    }
    // (Most submissions have none.)
    let first = runs.iter().position(|l| l.deferred().copies.iter().any(|s| matches!(s, Step::Placed(_))))?;
    if first + 1 == runs.len() {
        return None;
    }
    let written = line().blocking().clone();
    blocked_by(&written, runs, false)?;
    let (does, steps) = does_of(&written, runs);
    let mut behind = None;
    let chosen = plan(&does, stage(), true, &mut behind);
    if chosen != Err(BEHIND_PLACED) {
        // Not cut: kept for the submission's steps on the card ([`plan_of`]).
        if plan_once() {
            let kept = Planned {
                lists: lists_of(runs),
                written,
                by_order: true,
                does,
                steps,
                chosen,
            };
            *PLANNED.lock().unwrap_or_else(|e| e.into_inner()) = Some(kept);
        }
        return None;
    }
    let (placed, reader) = behind?;
    let place = |i: usize| runs.iter().position(|l| std::ptr::from_ref::<HostList>(l) as usize == steps[i].0);
    let cut = place(placed)? + 1;
    (place(reader)? >= cut).then_some(cut)
}

// From Biskwit/VIctory-reloaded 0cbf553 (via bymsec/victory-rx580
// 6292efd7a7), GPL-3.0-or-later: the cut's plan of steps on the card kept.
/// Whether the plan [`cut_for`] makes for a submission it does not cut is
/// kept for that submission's steps on the card ([`Host::card_steps`]),
/// which made it again moments later (opt-in with `VICTORY_PLAN_ONCE=1`, or
/// its phase of `VICTORY_AB`; unset: made twice, as before). Upstream (Series
/// S cell, profile land-c3a6-prof1) the two were 1.2 and 0.95 ms a frame of
/// the submitting thread. Not measured here.
///
/// The same: the lists (by address, their steps' counts and their epochs,
/// which every reset and change of a list's moves on: a list given back and
/// recorded anew is not the same), what flights may write, and whether
/// copies at their place keep their order. Nothing records into a
/// submission's lists between the two, and the plan is made of nothing
/// else; a plan that is not of the same is let go.
fn plan_once() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_PLAN_ONCE") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_PLAN_ONCE"))
}

/// A plan of [`cut_for`]'s, kept ([`plan_once`]): what it was made of, and
/// what [`does_of`] and [`plan`] found.
struct Planned {
    lists: Vec<(usize, usize, u64)>,
    written: Vec<(usize, usize)>,
    by_order: bool,
    does: Vec<Does>,
    steps: Vec<(usize, usize)>,
    chosen: Result<Vec<(usize, u32)>, &'static str>,
}

impl Planned {
    /// Whether it was made of what `runs` are now, with what flights may
    /// write `written` and that order of copies at their place.
    fn of_the_same(&self, written: &[(usize, usize)], runs: &[&HostList], by_order: bool) -> bool {
        self.by_order == by_order && self.written == written && self.lists == lists_of(runs)
    }
}

static PLANNED: Mutex<Option<Planned>> = Mutex::new(None);

/// The lists of `runs` by address, with their steps' counts and epochs.
fn lists_of(runs: &[&HostList]) -> Vec<(usize, usize, u64)> {
    runs.iter()
        .map(|l| (std::ptr::from_ref::<HostList>(l) as usize, l.deferred().copies.len(), l.epoch()))
        .collect()
}

/// What [`does_of`] and [`plan`] say of `runs`: the plan [`cut_for`] kept if
/// it is of the same ([`plan_once`]), else made now. The kept one is let go
/// either way.
type Plan = (Vec<Does>, Vec<(usize, usize)>, Result<Vec<(usize, u32)>, &'static str>);

fn plan_of(written: &[(usize, usize)], runs: &[&HostList], by_order: bool) -> Plan {
    let kept = PLANNED.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(p) = kept
        && plan_once()
        && p.of_the_same(written, runs, by_order)
    {
        DONE[4].fetch_add(1, Ordering::Relaxed);
        return (p.does, p.steps, p.chosen);
    }
    let (does, steps) = does_of(written, runs);
    let chosen = plan(&does, stage(), by_order, &mut None);
    (does, steps, chosen)
}

/// Whether every page of `[from, to)` can be read (through the kernel:
/// asking Windows walks the page tables, milliseconds in the title's heap).
/// `known`: pages that could be, of the same submission: its fills' places
/// lie eight to a page, and each was read whole to find out.
fn mapped(from: usize, to: usize, known: &mut HashMap<usize, ()>) -> bool {
    const PAGE: usize = 4096;
    (from / PAGE..to.div_ceil(PAGE)).all(|page| {
        known.contains_key(&page) || {
            let there = read_into((page * PAGE).max(from) as *const u8, &mut [0]);
            if there {
                known.insert(page, ());
            }
            there
        }
    })
}

/// A table by addresses and numbers of ours.
type HashMap<K, V> = std::collections::HashMap<K, V, std::hash::BuildHasherDefault<AddressHash>>;

/// Whether the fills a submission has done on the card find where their bytes
/// go with one lock of each list, and make their slots with one taking of
/// the heaps' lock for some at a time (`VICTORY_STEP_SLOTS_BATCHED=1`; off by
/// default: a list looked for and locked, and the heaps' lock taken and the
/// heap looked for, for each fill).
///
/// Why: 10,000 to 17,000 fills a frame are done on the card in a street (run
/// jogar-dev, 28 Nov), on the submitting thread for the first part and on
/// eight threads it waits for in the second. The same steps, slots and views
/// are made either way.
fn slots_batched() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_STEP_SLOTS_BATCHED"))
}

/// [`fill_to`] for each of `wanted` (a list by address, a place in it), each
/// list locked once.
fn fills_to(runs: &[&HostList], wanted: impl Iterator<Item = (usize, usize)>) -> HashMap<(usize, usize), FillTo> {
    let mut by_list: HashMap<usize, Vec<usize>> = HashMap::default();
    for (list, i) in wanted {
        by_list.entry(list).or_default().push(i);
    }
    let mut out = HashMap::default();
    for list in runs {
        let at = std::ptr::from_ref::<HostList>(list) as usize;
        // (A list named twice is looked at once.)
        let Some(places) = by_list.remove(&at) else {
            continue;
        };
        let deferred = list.deferred();
        for i in places {
            if let Some(Step::Fill(_, _, _, Some(to))) = deferred.copies.get(i) {
                out.insert((at, i), to.clone());
            }
        }
    }
    out
}

/// Where the bytes of the fill that is `step` (its list by address, its place
/// in it) go.
fn fill_to(runs: &[&HostList], step: (usize, usize)) -> Option<FillTo> {
    let list = runs.iter().find(|l| std::ptr::from_ref::<HostList>(l) as usize == step.0)?;
    match list.deferred().copies.get(step.1)? {
        Step::Fill(_, _, _, to) => to.clone(),
        _ => None,
    }
}

/// A step done on the card.
struct Op {
    from: (Arc<Shadow>, usize),
    len: usize,
    /// Its place in the buffer between.
    at: u64,
    level: u32,
    to: To,
}

enum To {
    /// A host copy, and the title address.
    Copy(Arc<Shadow>, usize),
    /// A descriptor slot (title heap, slot).
    Slot(usize, u32),
    /// A buffer's beginning.
    Buffer(ID3D12Resource),
}

/// Records a level of what [`stage`] describes into `list` (open): `reads`
/// are copied into `between` (source, offset in it, offset in `between`,
/// bytes), then `writes` out of it (destination, offset in it, offset in
/// `between`, bytes). `between` is left readable as constants (and must be
/// so, unless this is the `first` level), the others in the common state,
/// as the submission's lists expect them.
fn record(
    first: bool,
    list: &ID3D12GraphicsCommandList,
    between: &ID3D12Resource,
    reads: &[(&ID3D12Resource, u64, u64, u64)],
    writes: &[(&ID3D12Resource, u64, u64, u64)],
) {
    let common = D3D12_RESOURCE_STATE_COMMON;
    let (source, dest) = (D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
    let mut sources: Vec<&ID3D12Resource> = Vec::new();
    let mut dests: Vec<&ID3D12Resource> = Vec::new();
    for (all, list) in [(reads, &mut sources), (writes, &mut dests)] {
        for &(buffer, ..) in all {
            if !list.iter().any(|b| b.as_raw() == buffer.as_raw()) {
                list.push(buffer);
            }
        }
    }
    let both = |b: &ID3D12Resource| dests.iter().any(|d| d.as_raw() == b.as_raw());
    let constants = source | D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER;
    let mut barriers = vec![transition(between, dest, constants)];
    barriers.extend(sources.iter().map(|b| transition(b, source, if both(b) { dest } else { common })));
    let done: Vec<D3D12_RESOURCE_BARRIER> = dests.iter().map(|b| transition(b, dest, common)).collect();
    // SAFETY: an open list; live buffers, and the callers' ranges lie in
    // them. The buffers start in the common state (the list is the first of
    // its call) and are promoted by their first use.
    unsafe {
        if first {
            // What earlier lists' shaders wrote, first.
            list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(None),
                    }),
                },
            }]);
        } else {
            list.ResourceBarrier(&[transition(between, constants, dest)]);
        }
        for &(buffer, offset, at, len) in reads {
            list.CopyBufferRegion(between, at, buffer, offset, len);
        }
        list.ResourceBarrier(&barriers);
        for &(buffer, offset, at, len) in writes {
            list.CopyBufferRegion(buffer, offset, between, at, len);
        }
        if !done.is_empty() {
            list.ResourceBarrier(&done);
        }
    }
}

/// The list in front of a submission's, and its buffer ([`BETWEEN`] bytes).
struct Own {
    list: HostList,
    between: ID3D12Resource,
    /// What the buffer between held, read back ([`late`]).
    back: Option<ID3D12Resource>,
}

// SAFETY: D3D12 objects are free-threaded, and the list is touched by one
// thread at a time (the submitting one until it is sent, then the one that
// lands it, then nobody until it is taken out of `POOL`).
unsafe impl Send for Own {}

/// Those that have landed: closed, their steps dropped.
static POOL: Mutex<Vec<Own>> = Mutex::new(Vec::new());

/// Since the last frame-rate line: fills and copies done on the card, their
/// bytes, and submissions that waited instead, refused by a check; plans
/// kept from [`cut_for`] and taken ([`plan_once`]).
static DONE: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Since the last frame-rate line: copies into the buffer between (the spans
/// of [`lay_out`]).
static READS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// What [`Host::card_steps`] took off a submission: the list that does it,
/// for the submission to run first, and the steps the CPU leaves out (their
/// list by address, their place in it).
pub(super) struct Taken {
    own: Own,
    steps: std::collections::HashSet<(usize, usize), std::hash::BuildHasherDefault<AddressHash>>,
    copied: Vec<(Arc<Shadow>, usize, usize)>,
    /// The slots it fills, if they are written later ([`Host::card_steps`]).
    slots: Option<Slots>,
    /// The fills' places, lengths and places in the buffer between
    /// ([`late`]).
    sent: Vec<(usize, usize, u64)>,
    /// The fills of the submission done on the CPU: upload memory, place,
    /// length ([`late`]).
    cpu: Vec<(usize, usize, usize)>,
}

/// Places the title writes after the submission that reads them was sent.
/// From trustno1-coder/VIctory-NVIDIA fc0a483653 (Jake, upstream
/// AvatarManz #434).
///
/// Without card steps a submission behind flights waits for them, and all its
/// fills read title memory after that; on the console the card reads a
/// constant buffer when the draw runs. Taken, the submission is sent at once:
/// the fills done on the card take their bytes then, and so do the ones left
/// to the CPU. The title counts on the later moment: some constant buffers
/// are written again by its CPU between sending and landing, and the draws
/// get the bytes of before: skinned characters and the boat throw vertices
/// off, more the longer a cutscene runs and the more the camera moves.
///
/// So what each fill of a taken submission read (on the card: read back from
/// the buffer between; on the CPU: the upload memory it filled) is compared
/// with title memory when the submission has landed. Pages where they differ
/// are learned, and a submission with any fill there waits as without card
/// steps. The first time is drawn with the old bytes; from then on it is
/// exact. Only with `VICTORY_CARD_STEPS_LEARN=1`; off by default.
///
/// A page learned in loading stays learned, and every submission with a fill
/// there waits from then on, even when the title never writes it late again.
/// With `VICTORY_LEARN_FORGET=N` (8 when unset, 0 never; from
/// trustno1-coder/VIctory-NVIDIA 16dab1a4ea, 101Leafy) a submission refused
/// for a learned page keeps what its fills there read when it was refused;
/// once the wait is over that is compared with title memory, and a page found
/// the same N times running is forgotten. A difference starts its count
/// again. A forgotten page is back on the card, compared at landing, and
/// learned again if it differs. Each time a page is learned again the waits
/// it needs double.
mod late {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Mutex, OnceLock};

    const PAGE: usize = 4096;

    /// Learned pages, and how many waits running each was found the same
    /// after ([`waited`]).
    static PAGES: Mutex<Option<std::collections::HashMap<usize, u32>>> = Mutex::new(None);
    /// Pages forgotten ([`waited`]), and how many times.
    static FORGOTTEN: Mutex<Option<std::collections::HashMap<usize, u32>>> = Mutex::new(None);
    /// What the refused submission's fills of learned pages read (place,
    /// bytes) when it was refused.
    static HELD: Mutex<Vec<(usize, Vec<u8>)>> = Mutex::new(Vec::new());
    /// Fills done on the card compared, found written again, submissions
    /// refused for a learned page; pages learned in all; fills done on the CPU
    /// compared, found written again; fills of learned pages compared after
    /// a wait, found written; pages forgotten in all, learned again in all.
    pub(super) static COUNTS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

    /// `VICTORY_LEARN_FORGET`: the waits a learned page is found the same
    /// after before it is forgotten the first time; 0 never.
    fn forget() -> u32 {
        static N: OnceLock<u32> = OnceLock::new();
        *N.get_or_init(|| std::env::var("VICTORY_LEARN_FORGET").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8))
    }

    /// A submission is refused for a learned page: what its fill of
    /// `[src, src + len)` reads now is kept for [`waited`].
    pub(super) fn hold(src: usize, len: usize) {
        if forget() == 0 {
            return;
        }
        let mut now = vec![0; len];
        if crate::host::read_into(src as *const u8, &mut now) {
            HELD.lock().unwrap_or_else(|e| e.into_inner()).push((src, now));
        }
    }

    /// The refused submission's wait is over (`waited`), or it did not wait:
    /// what [`hold`] kept compared with title memory now.
    pub(super) fn waited(waited: bool) {
        let held = std::mem::take(&mut *HELD.lock().unwrap_or_else(|e| e.into_inner()));
        if !waited || held.is_empty() {
            return;
        }
        let n = forget();
        let mut now = Vec::new();
        let mut pages = PAGES.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pages) = pages.as_mut() else { return };
        for (src, then) in held {
            now.clear();
            now.resize(then.len(), 0);
            if !crate::host::read_into(src as *const u8, &mut now) {
                continue;
            }
            COUNTS[6].fetch_add(1, Ordering::Relaxed);
            let same = now == then;
            if !same {
                COUNTS[7].fetch_add(1, Ordering::Relaxed);
            }
            for page in src / PAGE..(src + then.len()).div_ceil(PAGE) {
                let Some(clean) = pages.get_mut(&page) else { continue };
                *clean = if same { *clean + 1 } else { 0 };
                let mut forgotten = FORGOTTEN.lock().unwrap_or_else(|e| e.into_inner());
                let times = forgotten.get_or_insert_with(Default::default).entry(page).or_insert(0);
                if *clean < n.saturating_mul(1 << (*times).min(10)) {
                    continue;
                }
                *times += 1;
                drop(forgotten);
                let waits = *clean;
                pages.remove(&page);
                COUNTS[8].fetch_add(1, Ordering::Relaxed);
                tracing::info!(
                    page = format_args!("{:#x}", page * PAGE),
                    fill = format_args!("{src:#x}+{:#x}", then.len()),
                    "card steps: a learned page was found the same after {waits} waits running (VICTORY_LEARN_FORGET); \
                     fills there go on the card again"
                );
            }
        }
    }

    pub(super) fn on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_STEPS_LEARN").is_some_and(|v| v == "1"))
    }

    /// Whether the title was found writing a page of `[from, to)` late.
    pub(super) fn written(from: usize, to: usize) -> bool {
        let pages = PAGES.lock().unwrap_or_else(|e| e.into_inner());
        pages.as_ref().is_some_and(|p| (from / PAGE..to.div_ceil(PAGE)).any(|page| p.contains_key(&page)))
    }

    /// The submission has landed: what the fills of `sent` (place, length,
    /// place in the buffer between) read, in `back`, compared with title
    /// memory now.
    pub(super) fn landed(sent: &[(usize, usize, u64)], back: &windows::Win32::Graphics::Direct3D12::ID3D12Resource) {
        use windows::Win32::Graphics::Direct3D12::D3D12_RANGE;
        let Some(end) = sent.iter().map(|&(_, len, at)| at as usize + len).max() else {
            return;
        };
        let mut mapped: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: a read-back buffer the landed list wrote, `end` bytes of it.
        if unsafe { back.Map(0, Some(&D3D12_RANGE { Begin: 0, End: end }), Some(&mut mapped)) }.is_err() || mapped.is_null() {
            return;
        }
        // SAFETY: mapped, `end` bytes.
        compare(sent, unsafe { std::slice::from_raw_parts(mapped as *const u8, end) });
        // SAFETY: mapped above; nothing written.
        unsafe { back.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 })) };
    }

    /// [`landed`] with what the card read in `card`.
    pub(super) fn compare(sent: &[(usize, usize, u64)], card: &[u8]) {
        let mut now = Vec::new();
        for &(src, len, at) in sent {
            let Some(read) = card.get(at as usize..at as usize + len) else { continue };
            now.clear();
            now.resize(len, 0);
            if !crate::host::read_into(src as *const u8, &mut now) {
                continue;
            }
            COUNTS[0].fetch_add(1, Ordering::Relaxed);
            if now == read {
                continue;
            }
            COUNTS[1].fetch_add(1, Ordering::Relaxed);
            learn(src, src + len, "on the card");
        }
    }

    /// The submission has landed: the fills of it the CPU did when it was
    /// sent (upload memory, place, length) compared with title memory now.
    pub(super) fn landed_cpu(cpu: &[(usize, usize, usize)]) {
        let mut now = Vec::new();
        for &(dst, src, len) in cpu {
            now.clear();
            now.resize(len, 0);
            if !crate::host::read_into(src as *const u8, &mut now) {
                continue;
            }
            // SAFETY: the submission's upload memory, alive until its lists
            // are reset, after this.
            let read = unsafe { std::slice::from_raw_parts(dst as *const u8, len) };
            COUNTS[4].fetch_add(1, Ordering::Relaxed);
            if now == read {
                continue;
            }
            COUNTS[5].fetch_add(1, Ordering::Relaxed);
            learn(src, src + len, "on the CPU");
        }
    }

    fn learn(from: usize, to: usize, by: &str) {
        let mut pages = PAGES.lock().unwrap_or_else(|e| e.into_inner());
        let pages = pages.get_or_insert_with(Default::default);
        for page in from / PAGE..to.div_ceil(PAGE) {
            if pages.insert(page, 0).is_none() {
                COUNTS[3].fetch_add(1, Ordering::Relaxed);
                let again = FORGOTTEN.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|f| f.get(&page).is_some_and(|&t| t > 0));
                if again {
                    COUNTS[9].fetch_add(1, Ordering::Relaxed);
                }
                tracing::info!(
                    page = format_args!("{:#x}", page * PAGE),
                    fill = format_args!("{from:#x}+{:#x}", to - from),
                    by,
                    "card steps: the title wrote a constant buffer after the submission that reads it was sent; fills \
                     there wait from now on"
                );
            }
        }
    }
}

/// The submission's wait for flights is over (`waited`), or it was sent
/// without one ([`late::waited`], `VICTORY_LEARN_FORGET`).
pub(super) fn waited(waited: bool) {
    if late::on() {
        late::waited(waited);
    }
}

/// Why [`Host::card_steps`] took nothing though the submission is in the way
/// of flights: no step that flights stop is a copy or a fill (what holds it
/// up is a copy at its place, read behind it on the CPU).
const NOTHING_CHOSEN: &str = "no copy or fill to do on the card (what holds it up is elsewhere)";

/// Whether the waits for flights a submission's preparing makes are counted
/// by why its steps were not done on the card and what read first holds it
/// up (`VICTORY_CARD_STEPS_WHY=1`; off by default: nothing is counted). In
/// diagnostics builds the blame lines say more; this is for release runs:
/// the submit clock's "flights it reads from" (30-45 ms each when it comes,
/// 0.1-0.4 a frame in walking) split by its causes.
pub(super) fn why_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_CARD_STEPS_WHY"))
}

std::thread_local! {
    /// [`why_on`]: why the last [`Host::card_steps`] on this thread took
    /// nothing ("" if it took steps or nothing was in the way).
    static WHY_NOT: std::cell::Cell<&'static str> = const { std::cell::Cell::new("") };
    /// What read of the submission was first found held up by flights
    /// (`blocked_by`), on this thread.
    pub(super) static BLOCKED_KIND: std::cell::Cell<&'static str> = const { std::cell::Cell::new("") };
}

/// [`why_on`]: the waits since the last frame-rate line by (why not on the
/// card, what read held it up): how many, and µs.
static WHY_WAITS: Mutex<Vec<(&'static str, &'static str, u64, u64)>> = Mutex::new(Vec::new());

/// A submission's preparing waited `us` for flights, after
/// [`Host::card_steps`] on this thread ([`why_on`]).
pub(super) fn waited_why(us: u64) {
    if !why_on() {
        return;
    }
    let (why, kind) = (WHY_NOT.get(), BLOCKED_KIND.get());
    let mut all = WHY_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    match all.iter_mut().find(|w| w.0 == why && w.1 == kind) {
        Some(w) => (w.2, w.3) = (w.2 + 1, w.3 + us),
        None => all.push((why, kind, 1, us)),
    }
}

/// For the frame-rate line ([`why_on`]).
pub(super) fn why_line(frames: f64) {
    if !why_on() {
        return;
    }
    let mut all = std::mem::take(&mut *WHY_WAITS.lock().unwrap_or_else(|e| e.into_inner()));
    all.sort_unstable_by_key(|w| std::cmp::Reverse(w.3));
    let parts: Vec<String> = all
        .iter()
        .map(|(why, kind, n, us)| {
            format!(
                "{:.2} ms in {:.3} waits for {}, not on the card: {}",
                *us as f64 / 1e3 / frames,
                *n as f64 / frames,
                if kind.is_empty() { "?" } else { kind },
                if why.is_empty() { "?" } else { why }
            )
        })
        .collect();
    tracing::info!(
        "waits for flights a submission reads from, per frame, by what read held it up and why it was not done on the card          (VICTORY_CARD_STEPS_WHY): {}",
        if parts.is_empty() { "none".to_string() } else { parts.join("; ") }
    );
}

/// Why a submission is refused for [`late`].
const WRITTEN_LATE: &str = "a fill reads a place the title was found writing after sending";

/// The descriptor slots a submission's steps on the card fill: each is
/// made a view of the bytes the list copies into the buffer between
/// ([`Own`]) for them (heap, index, address, bytes).
// From readmet3xt-lab/foxhound 1af17abf3 (Biskwit/VIctory-reloaded 821867c).
pub(super) struct Slots {
    ops: Vec<(usize, u32, u64, u32)>,
    /// (`None`: no steps on the card, only [`Slots::carded`] ones.)
    between: Option<ID3D12Resource>,
    parts: usize,
    /// Slots of fills the card reads out of a copy's host copy, each with
    /// its buffer (`super::place::fill_card`, `VICTORY_PLACED_FILL_CARD`).
    carded: Vec<super::place::CardSlot>,
}

// SAFETY: D3D12 objects are free-threaded; the slots are written by one
// thread, once.
unsafe impl Send for Slots {}

impl Slots {
    /// By the sender ([`crate::host::off_line`]), on the threads of the
    /// heaps' records, which it has just waited for. (11,000 slots a frame
    /// in a street, two descriptors each: on several threads, a slot always
    /// on the same one, in the steps' order.)
    pub(super) fn write(self) {
        let Slots { ops, between, parts, carded } = self;
        // (After the steps' own: a slot is in one or the other.)
        let carded = || super::place::write_card_slots(&carded);
        let Some(between) = between else {
            carded();
            return;
        };
        crate::land::each_view(true, parts, &|part| {
            if slots_batched() {
                let mine: Vec<(usize, u32, u64, u32)> =
                    ops.iter().copied().filter(|&(_, index, _, _)| index as usize / 4 % parts == part).collect();
                crate::descriptor::constant_slots(&mine, &between, !buffers_kept());
                return;
            }
            for &(heap, index, gpu, len) in &ops {
                if index as usize / 4 % parts == part {
                    // (A heap that is gone: nothing can read the slot.)
                    crate::descriptor::constant_slot(heap, index, &between, gpu, len, !buffers_kept());
                }
            }
        });
        carded();
    }

    /// No steps on the card: for [`Slots::carded`] alone.
    pub(super) fn none() -> Slots {
        Slots {
            ops: Vec::new(),
            between: None,
            parts: 1,
            carded: Vec::new(),
        }
    }

    /// The slots of fills the card reads out of a copy's host copy, written
    /// with these (`VICTORY_PLACED_FILL_CARD`).
    pub(super) fn carded(&mut self, slots: Vec<super::place::CardSlot>) {
        self.carded.extend(slots);
    }
}

impl Taken {
    pub(super) fn list(&self) -> &HostList {
        &self.own.list
    }

    /// The slots left for later, to write before the submission's lists go
    /// to the queue.
    pub(super) fn slots(&mut self) -> Option<Slots> {
        self.slots.take()
    }

    /// Whether step `i` of `list` is done by this.
    pub(super) fn takes(&self, list: &HostList, i: usize) -> bool {
        self.steps.contains(&(std::ptr::from_ref(list) as usize, i))
    }

    /// Whether it did no copy into title memory on the card
    /// (`crate::host::lands_nothing`).
    pub(super) fn writes_nothing(&self) -> bool {
        self.copied.is_empty()
    }

    /// The destinations in title memory of its copies done on the card.
    pub(super) fn copied(&self) -> impl Iterator<Item = Writer> {
        self.copied.iter().map(|(shadow, from, to)| Writer {
            shadow: Some(shadow.clone()),
            from: *from,
            to: *to,
            copy: true,
        })
    }

    /// The submission has run and landed: the list and its buffer are free.
    pub(super) fn landed(self) {
        if let Some(back) = &self.own.back {
            late::landed(&self.sent, back);
        }
        late::landed_cpu(&self.cpu);
        // The host copies its steps held go; its commands stay until the
        // next use resets it.
        drop(std::mem::take(&mut *self.own.list.deferred()));
        // ([`super::allocator_cap`]) 8 are kept; one more goes, its run done.
        // From voidopcode/vilocity 4ea5b295a
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        // (With `buffers_kept` every one stays: slots show their buffers.)
        if super::allocator_cap().is_none() || pool.len() < 8 || buffers_kept() {
            pool.push(self.own);
        } else {
            drop(pool);
            super::retire(self.own);
        }
    }
}

impl Host {
    /// With flights in the air: if what keeps `runs` from being prepared
    /// now is reads of title memory that can all be done on the card
    /// ([`stage`]), the list that does them. `None` if nothing is in the
    /// way or the old wait is due. Under the submission lock. With `later`
    /// the slots it fills are not written here but kept in it
    /// ([`Taken::slots`]).
    pub(super) fn card_steps(&self, runs: &[&HostList], later: bool) -> Option<Taken> {
        let taken = self.card_steps_why(runs, later);
        if why_on() {
            WHY_NOT.set(match &taken {
                Ok(_) => "",
                Err(why) => why,
            });
        }
        taken.unwrap_or(None)
    }

    /// [`Host::card_steps`], or why not ([`why_on`]).
    fn card_steps_why(&self, runs: &[&HostList], later: bool) -> Result<Option<Taken>, &'static str> {
        if stage() == 0 || !relay_exact() {
            return Err("steps on the card are off");
        }
        let (written, copies) = {
            let line = line();
            if line.blocking().is_empty() {
                return Ok(None);
            }
            (line.blocking().clone(), copies(&line))
        };
        let looked = crate::timeline::span("steps on the card: whether in the way");
        if blocked_by(&written, runs, false).is_none() {
            return Ok(None);
        }
        let read = copied_read(&copies, runs);
        looked.end();
        let taken = if read {
            Err("a copy done on the card is read through another host copy")
        } else {
            self.take_steps(&written, runs, later)
        };
        match taken {
            Ok(None) => Err(NOTHING_CHOSEN),
            Ok(taken) => Ok(taken),
            Err(why) => {
                DONE[3].fetch_add(1, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                refused(why);
                Err(why)
            }
        }
    }

    fn take_steps(&self, written: &[(usize, usize)], runs: &[&HostList], later: bool) -> Result<Option<Taken>, &'static str> {
        let mut spent = crate::timeline::span("steps on the card: chosen");
        let (does, steps, chosen) = plan_of(written, runs, placed_order());
        let chosen = chosen?;
        // Every fill of the submission, taken or not: one done on the CPU is
        // done now too, not after the wait ([`late`]).
        if late::on() && does.iter().any(|d| matches!(*d, Does::Fill { src, len, .. } if late::written(src, src + len))) {
            late::COUNTS[2].fetch_add(1, Ordering::Relaxed);
            for d in &does {
                if let Does::Fill { src, len, .. } = *d
                    && late::written(src, src + len)
                {
                    late::hold(src, len);
                }
            }
            return Err(WRITTEN_LATE);
        }
        if chosen.is_empty() {
            return Ok(None);
        }
        spent.next("steps on the card: what holds their bytes");
        let mut writers = {
            let line = line();
            let mut all = writers(&line.line);
            all.extend(line.landing.iter().map(|w| Writer {
                shadow: w.shadow.clone(),
                ..*w
            }));
            all
        };
        let index = writer_index().then(|| WriterIndex::new(&writers));
        let holder = |writers: &[Writer], from: usize, to: usize| match &index {
            Some(index) => holder_of(index.meeting(writers, from, to), from, to),
            None => holder(writers, from, to),
        };
        let mut ops: Vec<Op> = Vec::with_capacity(chosen.len());
        // The places read (host copy, address, bytes, level), by their number
        // in `read_at`: where in the buffer between their bytes are is laid
        // out once all are known ([`lay_out`]), and `Op::at` holds the number
        // until then.
        let mut places: HashMap<(usize, usize, usize, u32), usize> = HashMap::default();
        let mut read_at: Vec<Place> = Vec::new();
        // The host copy each of `read_at` reads.
        let mut read_from: Vec<Arc<Shadow>> = Vec::new();
        // Some 2,800 fills a frame, of a few hundred places: what holds each
        // is looked for once, as long as no copy is added to the writers.
        let mut held: HashMap<(usize, usize), Arc<Shadow>> = HashMap::default();
        let mut room = HashMap::default();
        // From edsuuu/VI-BR-PORT 6b2ca466f
        let fills = slots_batched().then(|| {
            fills_to(
                runs,
                chosen.iter().filter(|&&(i, _)| matches!(does[i], Does::Fill { .. })).map(|&(i, _)| steps[i]),
            )
        });
        for &(i, level) in &chosen {
            let Some(((src, _), (dst, _))) = reads_writes(&does[i]) else {
                continue;
            };
            let (Does::Copy { len, .. } | Does::Fill { len, .. }) = does[i] else {
                continue;
            };
            if len == 0 {
                return Err("nothing to read");
            }
            let from = match held.get(&(src, len)) {
                Some(from) => from.clone(),
                None => {
                    let from = holder(&writers, src, src + len)?;
                    held.insert((src, len), from.clone());
                    from
                }
            };
            let place = (Arc::as_ptr(&from) as usize, src, len, level);
            let number = match places.get(&place) {
                Some(&number) => number,
                None => {
                    if !mapped(src, src + len, &mut room) {
                        return Err("not all of what it reads is mapped");
                    }
                    read_at.push(Place { from: place.0, src, len, level, slot: false, at: 0 });
                    read_from.push(from.clone());
                    places.insert(place, read_at.len() - 1);
                    read_at.len() - 1
                }
            };
            let at = number as u64;
            let to = match does[i] {
                Does::Copy { .. } => {
                    let to = holder(&writers, dst, dst + len)?;
                    if elsewhere(&does, Arc::as_ptr(&to) as usize, dst, dst + len) {
                        return Err("another host copy of what it writes is read");
                    }
                    if !mapped(dst, dst + len, &mut room) {
                        return Err("not all of what it writes is mapped");
                    }
                    // What the steps behind it read of it is in that host
                    // copy, or nowhere.
                    writers.push(Writer {
                        shadow: Some(to.clone()),
                        from: dst,
                        to: dst + len,
                        copy: true,
                    });
                    held.clear();
                    To::Copy(to, dst)
                }
                _ => match fills.as_ref().map_or_else(|| fill_to(runs, steps[i]), |fills| fills.get(&steps[i]).cloned()) {
                    Some(FillTo::Slot(heap, index)) => To::Slot(heap, index),
                    Some(FillTo::Buffer(buffer)) => To::Buffer(buffer),
                    None => continue,
                },
            };
            ops.push(Op {
                from: (from, src),
                len,
                at,
                level,
                to,
            });
        }
        // Where each place's bytes go in the buffer between: places read by a
        // slot are constant buffer views, whose address must be on 256 bytes.
        for op in &ops {
            if matches!(op.to, To::Slot(..)) {
                read_at[op.at as usize].slot = true;
            }
        }
        let read_spans = lay_out(&mut read_at, join_gap());
        READS.fetch_add(read_spans.len() as u64, Ordering::Relaxed);
        let end = read_spans.iter().map(|s| s.at + s.len as u64).max().unwrap_or(0);
        if end > BETWEEN {
            return Err("too much at once");
        }
        for op in &mut ops {
            op.at = read_at[op.at as usize].at;
        }
        spent.next("steps on the card: the list");
        let Some(own) = self.own_list() else {
            return Err("no host list or buffer for it");
        };
        own.list.prof_own(super::gpuprof::Own::CardSteps);
        // First every refresh, then the writes: the bytes compared with are
        // the title's. (One step for each host copy, over all that is read of
        // it: a flush brings a copy up to date from the first range asked for
        // to the last, whatever the steps.)
        let mut spans: ByCopy<(Arc<Shadow>, usize, usize)> = ByCopy::default();
        for op in &ops {
            let to = match &op.to {
                To::Copy(to, dst) => Some((to, *dst)),
                _ => None,
            };
            for (shadow, at) in std::iter::once((&op.from.0, op.from.1)).chain(to) {
                let span = spans.entry(Arc::as_ptr(shadow) as usize).or_insert_with(|| (shadow.clone(), at, at + op.len));
                (span.1, span.2) = (span.1.min(at), span.2.max(at + op.len));
            }
        }
        for (shadow, from, to) in spans.into_values() {
            shadow.used_as(crate::volume::COPY);
            shadow.refresh(&own.list, from as u64, (to - from) as u64);
        }
        let mut copied = Vec::new();
        for op in &ops {
            if let To::Copy(to, dst) = &op.to {
                to.gpu_writes(&own.list, *dst as u64, op.len as u64);
                copied.push((to.clone(), *dst, *dst + op.len));
            }
        }
        #[cfg(feature = "diagnostics")]
        own.list.note_op(|| format!("{} copies of title memory done on the card, {end} bytes (VICTORY_CARD_STEPS)", ops.len()));
        let levels = ops.iter().map(|op| op.level).max().unwrap_or(0);
        for level in 0..=levels {
            // One copy for each span of places of this level.
            let reads: Vec<(&ID3D12Resource, u64, u64, u64)> = read_spans
                .iter()
                .filter(|s| s.level == level)
                .map(|s| {
                    let from = &read_from[s.first];
                    (&from.buffer, from.offset(s.src as u64), s.at, s.len as u64)
                })
                .collect();
            let mut writes = Vec::new();
            for op in ops.iter().filter(|op| op.level == level) {
                let len = op.len as u64;
                match &op.to {
                    To::Copy(to, dst) => writes.push((&to.buffer, to.offset(*dst as u64), op.at, len)),
                    To::Buffer(buffer) => writes.push((buffer, 0, op.at, len)),
                    To::Slot(..) => {}
                }
            }
            record(level == 0, &own.list.list, &own.between, &reads, &writes);
        }
        // What the fills read, read back ([`late`]): each place once, and
        // where its bytes are in the buffer between.
        let mut sent: Vec<(usize, usize, u64)> = Vec::new();
        if let Some(back) = own.back.as_ref().filter(|_| late::on() && end > 0) {
            // (The buffer between is readable as constants and as a copy
            // source after the last level, [`record`].)
            // SAFETY: an open list; both buffers live and `BETWEEN` long.
            unsafe { own.list.list.CopyBufferRegion(back, 0, &own.between, 0, end) };
            let mut seen: HashMap<(usize, usize), ()> = HashMap::default();
            for op in ops.iter().filter(|op| !matches!(op.to, To::Copy(..))) {
                if seen.insert((op.from.1, op.len), ()).is_none() {
                    sent.push((op.from.1, op.len, op.at));
                }
            }
        }
        own.list.close();
        // SAFETY: a live buffer.
        let gpu = unsafe { own.between.GetGPUVirtualAddress() };
        spent.next("steps on the card: the slots");
        // (11,000 slots a frame in a street, two descriptors each: on
        // several threads, a slot always on the same one, in the steps'
        // order.)
        let parts = if ops.len() < 256 { 1 } else { 8 };
        // With `later` (`VICTORY_OFF_LINE`): kept for the thread that sends
        // the submission ([`Slots::write`]); else written here, as always.
        // From readmet3xt-lab/foxhound 1af17abf3.
        let slots = later.then(|| Slots {
            carded: Vec::new(),
            ops: ops
                .iter()
                .filter_map(|op| match op.to {
                    To::Slot(heap, index) => Some((heap, index, gpu + op.at, op.len as u32)),
                    _ => None,
                })
                .collect(),
            between: Some(own.between.clone()),
            parts,
        });
        if !later {
            crate::land::each_under(parts, &|part| {
                // From edsuuu/VI-BR-PORT 6b2ca466f
                if slots_batched() {
                    let mine: Vec<(usize, u32, u64, u32)> = ops
                        .iter()
                        .filter_map(|op| match &op.to {
                            To::Slot(heap, index) if *index as usize / 4 % parts == part => {
                                Some((*heap, *index, gpu + op.at, op.len as u32))
                            }
                            _ => None,
                        })
                        .collect();
                    crate::descriptor::constant_slots(&mine, &own.between, !buffers_kept());
                    return;
                }
                for op in &ops {
                    if let To::Slot(heap, index) = &op.to
                        && *index as usize / 4 % parts == part
                    {
                        // (A heap that is gone: nothing can read the slot.)
                        crate::descriptor::constant_slot(*heap, *index, &own.between, gpu + op.at, op.len as u32, !buffers_kept());
                    }
                }
            });
        }
        let copies = ops.iter().filter(|op| matches!(op.to, To::Copy(..))).count();
        DONE[0].fetch_add((ops.len() - copies) as u64, Ordering::Relaxed);
        DONE[1].fetch_add(copies as u64, Ordering::Relaxed);
        DONE[2].fetch_add(ops.iter().map(|op| op.len as u64).sum(), Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        noted(&ops);
        spent.end();
        let steps: std::collections::HashSet<(usize, usize), std::hash::BuildHasherDefault<AddressHash>> =
            chosen.iter().map(|&(i, _)| steps[i]).collect();
        // The fills left to the CPU: done when the submission is prepared,
        // into upload memory that holds them until its lists are reset.
        let mut cpu = Vec::new();
        if late::on() {
            // (Nor those the card reads out of a copy's host copy,
            // `VICTORY_PLACED_FILL_CARD`: no CPU fill, nothing to learn.)
            let carded = place::carded_now(runs, written);
            for list in runs {
                let at = std::ptr::from_ref::<HostList>(list) as usize;
                for (i, step) in list.deferred().copies.iter().enumerate() {
                    if let &Step::Fill(dst, src, len, _) = step
                        && !steps.contains(&(at, i))
                        && !carded.contains(&(at, i))
                    {
                        cpu.push((dst, src, len));
                    }
                }
            }
        }
        Ok(Some(Taken {
            own,
            steps,
            copied,
            slots,
            sent,
            cpu,
        }))
    }

    /// A list of ours open for recording, and its buffer.
    fn own_list(&self) -> Option<Own> {
        let pooled = POOL.lock().unwrap_or_else(|e| e.into_inner()).pop();
        if let Some(own) = pooled {
            own.list.reset();
            return Some(own);
        }
        let between = self.uav_buffer(BETWEEN)?;
        name(&between, || "copies of title memory on the card".into());
        if buffers_kept() {
            // Never given back: slots may show it for the rest of the run.
            // From edsuuu/VI-BR-PORT 445cad13a.
            std::mem::forget(between.clone());
        }
        let list = self.new_list().ok()?;
        let back = if late::on() { self.read_back_buffer(BETWEEN) } else { None };
        Some(Own { list, between, back })
    }
}

/// Diagnostics: the copies and fills done on the card since the last
/// frame-rate line, by bytes, host copy read and host copy written (start
/// and length; zeros for a fill): how many, and the last title addresses.
#[cfg(feature = "diagnostics")]
type Noted = std::collections::HashMap<(usize, (u64, u64), (u64, u64)), (u64, usize, usize)>;
#[cfg(feature = "diagnostics")]
static NOTED: Mutex<Option<Noted>> = Mutex::new(None);

#[cfg(feature = "diagnostics")]
fn noted(ops: &[Op]) {
    let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    let noted = noted.get_or_insert_with(Default::default);
    for op in ops {
        let (to, dst) = match &op.to {
            To::Copy(to, dst) => (to.span(), *dst),
            To::Slot(..) | To::Buffer(_) => ((0, 0), 0),
        };
        let e = noted.entry((op.len, op.from.0.span(), to)).or_default();
        *e = (e.0 + 1, op.from.1, dst);
    }
}

/// For the frame-rate line.
pub(super) fn log(frames: f64) {
    if stage() == 0 {
        return;
    }
    let d: Vec<f64> = DONE.iter().map(|d| d.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    tracing::info!(
        "steps done on the card instead of waiting for flights, per frame (VICTORY_CARD_STEPS={}): {:.2} fills, {:.2} buffer \
         copies, {:.1} KB in {:.1} copies into the buffer between (VICTORY_CARD_STEPS_JOIN={}); {:.2} submissions refused          and waited; {:.2} plans made for the cut taken again (VICTORY_PLAN_ONCE)",
        stage(),
        d[0],
        d[1],
        d[2] / 1024.0,
        READS.swap(0, Ordering::Relaxed) as f64 / frames,
        join_gap(),
        d[3],
        d[4],
    );
    if late::on() {
        // (Index 3 counts in all, the others since the last line.)
        let c: Vec<f64> = late::COUNTS
            .iter()
            .enumerate()
            .map(|(i, c)| if matches!(i, 3 | 8 | 9) { 0.0 } else { c.swap(0, Ordering::Relaxed) as f64 / frames })
            .collect();
        tracing::info!(
            "card steps, places the title writes after sending (VICTORY_CARD_STEPS_LEARN), per frame: {:.1} fills on the card \
             and {:.1} on the CPU compared at landing, {:.2} and {:.2} found written again, {:.2} submissions waited for a \
             learned page; {} pages learned; {:.1} fills of learned pages compared after a wait, {:.2} found written; {} pages \
             forgotten, {} learned again (VICTORY_LEARN_FORGET)",
            c[0],
            c[4],
            c[1],
            c[5],
            c[2],
            late::COUNTS[3].load(Ordering::Relaxed),
            c[6],
            c[7],
            late::COUNTS[8].load(Ordering::Relaxed),
            late::COUNTS[9].load(Ordering::Relaxed)
        );
    }
    #[cfg(feature = "diagnostics")]
    {
        let r: Vec<f64> = place::READERS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        if r.iter().any(|&n| n > 0.0) {
            tracing::info!(
                "what a copy at its place writes, found read on the CPU behind it, per frame (looks, all threads): {:.2} by \
                 another such copy, {:.2} by a buffer copy, {:.2} by a fill, {:.2} by a texture, {:.2} by a step of ours",
                r[0],
                r[1],
                r[2],
                r[3],
                r[4]
            );
        }
        let noted = NOTED.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        let mut noted: Vec<_> = noted.into_iter().collect();
        noted.sort_unstable_by_key(|(_, e)| std::cmp::Reverse(e.0));
        for ((len, from, to), (n, src, dst)) in noted.into_iter().take(5) {
            let n = n as f64 / frames;
            if to.1 == 0 {
                tracing::info!("done on the card, per frame: {n:.2} fills of {len:#x} bytes from the host copy of {:#x}+{:#x} (last {src:#x})", from.0, from.1);
            } else {
                tracing::info!(
                    "done on the card, per frame: {n:.2} copies of {len:#x} bytes from the host copy of {:#x}+{:#x} (last {src:#x}) \
                     to that of {:#x}+{:#x} (last {dst:#x})",
                    from.0,
                    from.1,
                    to.0,
                    to.1
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A place written between sending and landing is learned, page by page;
    /// one left alone is not.
    #[test]
    fn places_written_after_sending_are_learned() {
        let memory = vec![0u8; 4 * 4096];
        let page = (memory.as_ptr() as usize).next_multiple_of(4096);
        let (kept, changed) = (page, page + 4096 + 64);
        // What the card read: the bytes as they were, at 0 and 256 of the
        // buffer between.
        let sent = [(kept, 32, 0), (changed, 240, 256)];
        let card = vec![0u8; 512];
        // SAFETY: inside `memory`.
        unsafe { *(changed as *mut u8).add(88) = 1 };
        assert!(!late::written(kept, kept + 32) && !late::written(changed, changed + 240));
        late::compare(&sent, &card);
        assert!(!late::written(kept, kept + 32));
        assert!(late::written(changed, changed + 240));
        // The whole page: another constant buffer in it waits too.
        assert!(late::written(page + 4096, page + 4096 + 16));
        drop(memory);
    }

    /// A fill the CPU did into upload memory, whose place the title wrote
    /// again before landing, is learned; one that still matches is not.
    #[test]
    fn fills_done_on_the_cpu_are_learned_too() {
        let memory = vec![0u8; 4 * 4096];
        let page = (memory.as_ptr() as usize).next_multiple_of(4096);
        // (Its third page: the test above learns the second, should both
        // be given the same memory one after the other.)
        let (kept, changed) = (page + 16, page + 2 * 4096 + 0xbd0);
        let upload = vec![0u8; 1024];
        let up = upload.as_ptr() as usize;
        let cpu = [(up, kept, 32), (up + 512, changed, 0x220)];
        // SAFETY: inside `memory`.
        unsafe { *(changed as *mut u8).add(0x100) = 7 };
        late::landed_cpu(&cpu);
        assert!(!late::written(kept, kept + 32));
        assert!(late::written(changed, changed + 0x220));
        drop((memory, upload));
    }

    fn place(from: usize, src: usize, len: usize, level: u32, slot: bool) -> Place {
        Place { from, src, len, level, slot, at: 0 }
    }

    /// Every place's bytes lie in a span of its host copy and level, as far
    /// from the span's start in the buffer as in title memory; spans do not
    /// meet; slots are on 256 bytes.
    fn laid_out_right(places: &[Place], spans: &[Span]) {
        for p in places {
            assert!(!p.slot || p.at % 256 == 0, "{p:?}");
            let s = spans
                .iter()
                .find(|s| {
                    places[s.first].from == p.from
                        && s.level == p.level
                        && s.src <= p.src
                        && p.src + p.len <= s.src + s.len
                        && s.at + (p.src - s.src) as u64 == p.at
                })
                .unwrap_or_else(|| panic!("no span holds {p:?}: {spans:?}"));
            let _ = s;
        }
        let mut by_at: Vec<(u64, u64)> = spans.iter().map(|s| (s.at, s.at + s.len as u64)).collect();
        by_at.sort_unstable();
        assert!(by_at.windows(2).all(|w| w[0].1 <= w[1].0), "{by_at:?}");
    }

    /// The fills of one frame's constant buffers, one after the other in the
    /// title's ring: one copy instead of one each.
    #[test]
    fn places_next_to_each_other_are_one_copy() {
        let mut places: Vec<Place> =
            (0..40).map(|n| place(7, 0x1000 + n * 0x300, if n % 2 == 0 { 0x290 } else { 0x1e0 }, 0, true)).collect();
        let spans = lay_out(&mut places, 4096);
        assert_eq!(spans.len(), 1);
        laid_out_right(&places, &spans);
    }

    /// Gaps over the limit, other host copies and other levels are copies of
    /// their own.
    #[test]
    fn far_places_other_copies_and_levels_are_apart() {
        let mut places = vec![
            place(7, 0x1000, 0x100, 0, true),
            place(7, 0x1100, 0x100, 0, true),
            place(7, 0x1200 + 8192, 0x100, 0, true),
            place(9, 0x1300, 0x100, 0, true),
            place(7, 0x1400, 0x100, 1, false),
        ];
        let spans = lay_out(&mut places, 4096);
        assert_eq!(spans.len(), 4);
        laid_out_right(&places, &spans);
    }

    /// A slot place not on 256 bytes in title memory gets a copy of its own
    /// on 256 bytes here; other places off 256 bytes keep their offset.
    #[test]
    fn slots_stay_on_256_bytes() {
        let mut places = vec![
            place(7, 0x1000, 0x100, 0, true),
            place(7, 0x1110, 0x40, 0, true),
            place(7, 0x1150, 0x40, 0, false),
            place(7, 0x1200, 0x100, 0, true),
        ];
        let spans = lay_out(&mut places, 4096);
        laid_out_right(&places, &spans);
        assert_eq!(places[1].at % 256, 0);
        assert_eq!(places[2].at % 256, 0x50);
        assert!(spans.len() <= 3, "{spans:?}");
    }

    /// No joining: every place its own copy on 256 bytes, as before.
    #[test]
    fn no_gap_is_a_copy_for_each_place() {
        let mut places: Vec<Place> = (0..5).map(|n| place(7, 0x1010 + n * 0x100, 0x80, 0, n % 2 == 0)).collect();
        let spans = lay_out(&mut places, 0);
        assert_eq!(spans.len(), 5);
        assert!(places.iter().all(|p| p.at % 256 == 0));
        laid_out_right(&places, &spans);
    }

    /// Places that overlap or repeat share the bytes.
    #[test]
    fn overlapping_places_share_bytes() {
        let mut places = vec![place(7, 0x2000, 0x200, 0, true), place(7, 0x2100, 0x200, 0, false), place(7, 0x2000, 0x40, 0, true)];
        let spans = lay_out(&mut places, 4096);
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].len, 0x300);
        laid_out_right(&places, &spans);
    }

    /// Writers of ranges in 64 MiB of address space, up to 64 KiB long, and
    /// asks of 256 bytes to 4 KiB: as the flights' declared ranges and the
    /// fills of the title's constants are.
    fn writers_and_asks(writers: usize, asks: usize, seed: u64) -> (Vec<Writer>, Vec<(usize, usize)>) {
        let mut x = seed | 1;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as usize
        };
        let base = 0x9_0000_0000usize;
        let all = (0..writers)
            .map(|_| {
                let from = base + next() % (64 << 20);
                Writer {
                    shadow: None,
                    from,
                    to: from + 1 + next() % (64 << 10),
                    copy: false,
                }
            })
            .collect();
        let asks = (0..asks)
            .map(|_| {
                let from = base + next() % (64 << 20);
                (from, from + 256 + next() % 4096)
            })
            .collect();
        (all, asks)
    }

    /// The index gives the writers a look at all of them gives, those added
    /// after it was made among them (`VICTORY_CARD_STEPS_INDEX`).
    #[test]
    fn the_writer_index_finds_what_a_look_at_all_finds() {
        for (n, seed) in [(0, 1), (1, 2), (7, 3), (400, 4), (2000, 5)] {
            let (mut writers, asks) = writers_and_asks(n, 3000, seed);
            let index = WriterIndex::new(&writers);
            // Some added after, as a copy done on the card adds its own.
            writers.extend(writers_and_asks(3, 0, seed + 100).0);
            let mut met = 0;
            for &(from, to) in asks.iter().chain([(0x9_0000_0000, 0x9_0000_0000), (0, usize::MAX)].iter()) {
                let mut all: Vec<*const Writer> =
                    writers.iter().filter(|w| meet((w.from, w.to), (from, to))).map(std::ptr::from_ref).collect();
                let mut found: Vec<*const Writer> = index.meeting(&writers, from, to).map(std::ptr::from_ref).collect();
                all.sort_unstable();
                found.sort_unstable();
                assert_eq!(all, found, "{n} writers, ask {from:#x}..{to:#x}");
                met += all.len();
            }
            assert!(n < 400 || met > 0);
        }
    }

    /// Offline measure of the looks of a plan's holders, with and without the
    /// index: `cargo test -p victory-gpu --lib --release writer_index_time --
    /// --ignored --nocapture`.
    #[test]
    #[ignore = "a measure, not a check"]
    fn writer_index_time() {
        for writers in [100, 400, 1000, 2000] {
            let (all, asks) = writers_and_asks(writers, 500, 9);
            let rounds = 200;
            let started = std::time::Instant::now();
            let mut a = 0usize;
            for _ in 0..rounds {
                for &(from, to) in &asks {
                    a += all.iter().filter(|w| meet((w.from, w.to), (from, to))).count();
                }
            }
            let linear = started.elapsed();
            let started = std::time::Instant::now();
            let mut b = 0usize;
            for _ in 0..rounds {
                let index = WriterIndex::new(&all);
                for &(from, to) in &asks {
                    b += index.meeting(&all, from, to).count();
                }
            }
            let indexed = started.elapsed();
            assert_eq!(a, b);
            let per = |d: std::time::Duration| d.as_nanos() as f64 / (rounds * asks.len()) as f64;
            println!(
                "{writers} writers, 500 asks a plan: {:.0} ns an ask over all, {:.0} ns with the index (made once a plan); {:.3} ms against {:.3} ms a plan",
                per(linear),
                per(indexed),
                linear.as_secs_f64() * 1e3 / rounds as f64,
                indexed.as_secs_f64() * 1e3 / rounds as f64
            );
        }
    }

    fn copy(dst: usize, src: usize, len: usize, asked: bool) -> Does {
        Does::Copy { dst, src, len, asked }
    }

    fn fill(src: usize, len: usize, asked: bool) -> Does {
        Does::Fill { src, len, asked, to: true }
    }

    fn stuck(src: usize, len: usize) -> Does {
        Does::Fill { src, len, asked: false, to: false }
    }

    /// What is done on the card, as (place, level), in stage 2.
    fn planned(does: &[Does]) -> Vec<(usize, u32)> {
        plan(does, 2, true, &mut None).unwrap()
    }

    /// Only what is asked for is taken, all of it, and a step that stands
    /// in none of their ways stays where it is.
    #[test]
    fn steps_apart_from_one_another_are_taken() {
        let does = [
            copy(1000, 5000, 100, false),
            fill(2000, 64, true),
            Does::Refresh { shadow: 1, from: 0, to: 9000 },
            copy(3000, 6000, 100, true),
            fill(1000, 64, false),
            Does::Read { from: 3100, to: 4000, asked: false },
            stuck(3100, 5),
        ];
        assert_eq!(planned(&does), [(1, 0), (3, 0)]);
        // Two fills of the same bytes.
        assert_eq!(plan(&[fill(0, 64, true), fill(32, 64, true)], 1, true, &mut None), Ok(vec![(0, 0), (1, 0)]));
        assert_eq!(plan(&[fill(0, 64, false)], 1, true, &mut None), Ok(vec![]));
        // Ends that touch are apart.
        let does = [
            copy(1000, 5000, 100, true),
            copy(900, 9000, 100, false),
            copy(1100, 9000, 5, false),
            copy(4900, 9000, 100, false),
        ];
        assert_eq!(planned(&does), [(0, 0)]);
    }

    /// What depends on a taken step, or it on it, is taken too, on the level
    /// the order of the steps asks for.
    #[test]
    fn steps_that_depend_on_one_another_are_taken_in_order() {
        let taken = copy(1000, 5000, 100, true);
        // Reads what it writes, behind and ahead of it.
        assert_eq!(planned(&[taken, fill(1099, 64, false)]), [(0, 0), (1, 1)]);
        assert_eq!(planned(&[fill(1099, 64, false), taken]), [(0, 0), (1, 1)]);
        assert_eq!(planned(&[taken, copy(7000, 1050, 10, false)]), [(0, 0), (1, 1)]);
        // Writes what it reads, and what it writes.
        assert_eq!(planned(&[copy(5099, 9000, 1, false), taken]), [(0, 0), (1, 1)]);
        assert_eq!(planned(&[taken, copy(5099, 9000, 1, false)]), [(0, 0), (1, 1)]);
        assert_eq!(planned(&[taken, copy(999, 9000, 2, false)]), [(0, 0), (1, 1)]);
        // The same list twice.
        assert_eq!(planned(&[taken, taken]), [(0, 0), (1, 1)]);
        // A chain, with steps apart from it in between, and two fills of one
        // copy on one level.
        let does = [
            copy(8000, 7000, 50, false),
            taken,
            copy(2000, 1010, 20, false),
            fill(90_000, 10, false),
            fill(2000, 20, false),
            fill(2010, 20, true),
            copy(1000, 2005, 5, false),
            fill(1000, 100, false),
        ];
        assert_eq!(planned(&does), [(1, 0), (2, 1), (4, 2), (5, 2), (6, 2), (7, 3)]);
        // A fill is in nobody's way.
        assert_eq!(planned(&[taken, fill(5000, 100, false)]), [(0, 0)]);
        // A copy ahead that a taken one only shares its source with.
        assert_eq!(planned(&[copy(7000, 5000, 10, false), taken]), [(1, 0)]);
    }

    /// A copy at its place in a list is in the way of what reads or writes its
    /// bytes behind it, not of what did ahead of it.
    #[test]
    fn copies_at_their_place_stand_in_the_way_of_what_is_behind_them() {
        let placed = Does::Placed { dst: 2000, src: 3000, len: 64 };
        let behind = |does: &[Does]| {
            let mut found = None;
            let refused = plan(does, 2, true, &mut found);
            assert!(refused.is_ok() || found.is_some() && refused == Err(BEHIND_PLACED));
            assert_eq!(plan(does, 2, false, &mut None).is_err(), does.len() > 1 && !matches!(does, [_, Does::Fill { src: 5000, .. }]));
            found
        };
        assert_eq!(behind(&[fill(2032, 64, true), placed]), None);
        assert_eq!(behind(&[placed, fill(2032, 64, true)]), Some((0, 1)));
        assert_eq!(behind(&[placed, fill(5000, 64, true)]), None);
        assert_eq!(behind(&[fill(2000, 8, true), placed, fill(2000, 8, true)]), Some((1, 2)));
        // One that writes what it copies from, and one that writes over it.
        assert_eq!(behind(&[copy(3000, 5000, 8, true), placed]), None);
        assert_eq!(behind(&[placed, copy(3000, 5000, 8, true)]), Some((0, 1)));
        assert_eq!(behind(&[copy(2060, 5000, 8, true), placed]), None);
        assert_eq!(behind(&[placed, copy(2060, 5000, 8, true)]), Some((0, 1)));
    }

    /// Whatever the steps, done level by level (in a level every read
    /// before every write) they read and leave what they read and leave one
    /// after the other, the CPU's steps ahead of all of them.
    #[test]
    fn levels_do_what_the_order_does() {
        let mut seed = 12345u32;
        let mut random = move |n: u32| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (seed >> 16) % n
        };
        let (mut done, mut refused) = (0, 0);
        for _ in 0..4000 {
            let does: Vec<Does> = (0..2 + random(9))
                .map(|_| {
                    let (at, other, len) = (random(60) as usize, random(60) as usize, 1 + random(8) as usize);
                    let asked = random(4) == 0;
                    match random(8) {
                        0..4 => copy(at, other, len, asked),
                        4..6 => fill(at, len, asked),
                        6 => stuck(at, len),
                        _ => Does::Read { from: at, to: at + len, asked: false },
                    }
                })
                .collect();
            let Ok(chosen) = plan(&does, 2, true, &mut None) else {
                refused += 1;
                continue;
            };
            done += 1;
            let start: Vec<u32> = (0..80).collect();
            // One after the other: what each reads, and what is left.
            let mut memory = start.clone();
            let mut wanted = Vec::new();
            for d in &does {
                let (from, to) = match *d {
                    Does::Read { from, to, .. } => (from, to),
                    _ => reads_writes(d).unwrap().0,
                };
                wanted.push(memory[from..to].to_vec());
                if let Does::Copy { dst, src, len, .. } = *d {
                    memory.copy_within(src..src + len, dst);
                }
            }
            // The CPU's, then the card's.
            let mut cpu = start.clone();
            let taken = |i: usize| chosen.iter().any(|c| c.0 == i);
            for (i, d) in does.iter().enumerate().filter(|&(i, _)| !taken(i)) {
                let (from, to) = match *d {
                    Does::Read { from, to, .. } => (from, to),
                    _ => reads_writes(d).unwrap().0,
                };
                assert_eq!(cpu[from..to], wanted[i][..], "step {i} of {does:?}");
                if let Does::Copy { dst, src, len, .. } = *d {
                    cpu.copy_within(src..src + len, dst);
                }
            }
            let mut card = cpu.clone();
            for level in 0..=chosen.iter().map(|c| c.1).max().unwrap_or(0) {
                let of: Vec<usize> = chosen.iter().filter(|c| c.1 == level).map(|c| c.0).collect();
                let before = card.clone();
                for i in of {
                    let ((from, to), (dst, _)) = reads_writes(&does[i]).unwrap();
                    assert_eq!(before[from..to], wanted[i][..], "step {i} of {does:?}: {chosen:?}");
                    if matches!(does[i], Does::Copy { .. }) {
                        card[dst..dst + to - from].copy_from_slice(&before[from..to]);
                    }
                }
            }
            assert_eq!(card, memory, "{does:?}: {chosen:?}");
        }
        assert!(done > 500 && refused > 100, "{done} {refused}");
    }

    /// What cannot be done on the card refuses the lot, where it stands in
    /// the way.
    #[test]
    fn steps_in_the_way_are_refused() {
        let taken = copy(1000, 5000, 100, true);
        assert!(plan(&[taken, Does::Run], 2, true, &mut None).is_err());
        // A texture that itself waits for flights; a fill that cannot be
        // taken but waits.
        assert!(plan(&[taken, Does::Read { from: 1, to: 2, asked: true }], 2, true, &mut None).is_err());
        assert!(plan(&[Does::Fill { src: 1, len: 1, asked: true, to: false }], 2, true, &mut None).is_err());
        // Reads on the CPU of what it writes: behind it, not ahead of it.
        for read in [Does::Read { from: 900, to: 1001, asked: false }, stuck(1050, 3)] {
            assert!(plan(&[taken, read], 2, true, &mut None).is_err(), "{read:?} behind");
            assert_eq!(planned(&[read, taken]), [(1, 0)], "{read:?} ahead");
        }
        // Also of what is taken along.
        assert!(plan(&[taken, copy(3000, 1000, 10, false), stuck(3005, 1)], 2, true, &mut None).is_err());
        // Into itself, and copies without stage 2.
        assert!(plan(&[copy(1000, 1050, 100, true)], 2, true, &mut None).is_err());
        assert!(plan(&[taken], 1, true, &mut None).is_err());
        assert!(plan(&[fill(1000, 4, true), copy(1000, 5000, 100, false)], 1, true, &mut None).is_err());
    }

    #[test]
    fn a_refresh_of_another_host_copy_is_seen() {
        let does = [Does::Refresh { shadow: 7, from: 100, to: 200 }];
        assert!(!elsewhere(&does, 7, 100, 200));
        assert!(elsewhere(&does, 8, 199, 300));
        assert!(!elsewhere(&does, 8, 200, 300));
    }

    /// A value written behind a flight, or a read-back, is in no host copy
    /// before it lands.
    #[test]
    fn what_no_host_copy_holds_is_refused() {
        let writers = [Writer { shadow: None, from: 100, to: 108, copy: false }];
        assert!(holder(&writers, 104, 120).is_err());
    }

    /// A flight's `texture_back_ranges` reach title memory only when `texback::land`
    /// runs at landing: `writers` records `Writer { shadow: None }` for them so
    /// `holder` refuses to serve stale `Shadow` bytes over `[from, to)`.
    // From trustno1-coder/VIctory-NVIDIA 1da999c40
    #[test]
    fn flight_texture_back_ranges_refuse_stale_shadow_holder() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        if !super::super::texback_hazards() {
            return;
        }
        const LEN: usize = 64 << 10;
        // SAFETY: private committed test pages kept alive for the registered Shadow.
        let start = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(start, 0);
        crate::shadow::register(start, start as u64, LEN as u64, false);
        let shadow = crate::shadow::find(start as u64, 64).expect("registered shadow");
        // Without an in-flight texture readback, the registered Shadow holds `[start + 256, start + 320)`.
        assert!(holder(&[], start + 256, start + 320).is_ok());

        let items = [Late::Run(Flight {
            number: 1,
            fence: 1,
            lists: Vec::new(),
            order: Vec::new(),
            card: None,
            back: vec![(shadow.clone(), vec![(start, start + 4096)])],
            own: None,
            texture_back_ranges: vec![(start + 256, start + 512)],
            quiet: false,
        })];
        // A declared write is something to land (VICTORY_FRAMES_IN_FLIGHT_CLEAN).
        let declared = [(shadow.clone(), vec![(start, start + 4096)])];
        assert!(!super::lands_nothing(&declared, &[], None, None, 0, &[]));
        assert!(super::lands_nothing(&[(shadow.clone(), Vec::new())], &[], None, None, 0, &[]));
        let active = writers(&items);
        assert!(
            active.iter().any(|w| w.shadow.is_none() && (w.from, w.to) == (start + 256, start + 512) && !w.copy),
            "writers must record Writer {{ shadow: None }} for flight.texture_back_ranges"
        );
        // Overlapping the pending texture readback refuses the stale Shadow copy.
        assert_eq!(holder(&active, start + 300, start + 364).err(), Some("a read-back or a value behind a flight is written there"));
        // Non-overlapping bytes in the same Shadow remain accessible.
        assert!(holder(&active, start + 1024, start + 1088).is_ok());
    }

    /// A plan the cut kept ([`plan_once`]) is of the same submission only:
    /// not with other flights in the air, another order, other lists, a list
    /// changed or a step more. From Biskwit/VIctory-reloaded 0cbf553 (via
    /// bymsec/victory-rx580 6292efd7a7), on the match alone (the switch is
    /// read once for the run).
    #[test]
    fn a_kept_plan_is_of_the_same_submission_only() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let (a, b) = (host.new_list().unwrap(), host.new_list().unwrap());
        a.deferred().copies.push(Step::Copy(0x1000, 0x2000, 64));
        b.deferred().copies.push(Step::Copy(0x3000, 0x1000, 64));
        let written = vec![(0x2000, 0x2100)];
        let kept = |runs: &[&HostList]| Planned {
            lists: lists_of(runs),
            written: written.clone(),
            by_order: true,
            does: Vec::new(),
            steps: Vec::new(),
            chosen: Err("kept"),
        };
        let p = kept(&[&a, &b]);
        assert!(p.of_the_same(&written, &[&a, &b], true));
        assert!(!p.of_the_same(&[(0x2000, 0x2200)], &[&a, &b], true), "other flights");
        assert!(!p.of_the_same(&written, &[&a, &b], false), "another order");
        assert!(!p.of_the_same(&written, &[&a], true), "other lists");
        b.changed_something();
        assert!(!p.of_the_same(&written, &[&a, &b], true), "a list changed (or reset)");
        let p = kept(&[&a, &b]);
        a.deferred().copies.push(Step::Copy(0x5000, 0x6000, 8));
        assert!(!p.of_the_same(&written, &[&a, &b], true), "a step more");
        // Made now (no plan kept, or the switch off), it is what the two make.
        let (does, _) = does_of(&written, &[&a, &b]);
        assert_eq!(plan_of(&written, &[&a, &b], true).2, plan(&does, stage(), true, &mut None));
    }

    /// Reads are all before writes, between two buffers and within one, and
    /// the buffers are usable in the lists that follow in the same call.
    #[test]
    fn the_card_copies_what_is_recorded() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let (a, a_data) = host.shared_buffer(1 << 16).unwrap();
        let (b, b_data) = host.shared_buffer(1 << 16).unwrap();
        // SAFETY: mappings of 64 KiB.
        let (a_bytes, b_bytes) =
            unsafe { (std::slice::from_raw_parts_mut(a_data, 1 << 16), std::slice::from_raw_parts_mut(b_data, 1 << 16)) };
        for (i, (x, y)) in a_bytes.iter_mut().zip(b_bytes.iter_mut()).enumerate() {
            (*x, *y) = (i as u8 ^ (i >> 8) as u8, 0xee);
        }
        let was = a_bytes.to_vec();
        let own = host.own_list().unwrap();
        // Within `a` (there and back), from `a` to `b`, and a read alone.
        record(
            true,
            &own.list.list,
            &own.between,
            &[(&a, 33, 0, 100), (&a, 2000, 256, 100), (&a, 5001, 512, 7), (&a, 9, 1024, 4)],
            &[(&a, 2000, 0, 100), (&a, 33, 256, 100), (&b, 77, 512, 7)],
        );
        // A level behind it, of what it wrote.
        record(false, &own.list.list, &own.between, &[(&b, 77, 2048, 7)], &[(&b, 1077, 2048, 7)]);
        own.list.close();
        // A list behind it that uses the buffers in other ways.
        let next = host.new_list().unwrap();
        let (out, out_data) = host.shared_buffer(1 << 16).unwrap();
        // SAFETY: an open list; live buffers.
        unsafe {
            next.list.CopyBufferRegion(&out, 0, &own.between, 1024, 4);
            next.list.CopyBufferRegion(&b, 4096, &a, 33, 100);
        }
        next.close();
        host.execute(&[&own.list, &next]);
        // With the debug layer (`VICTORY_D3D12_DEBUG=1`, diagnostics).
        assert_eq!(host.log_messages(), None);
        assert_eq!(a_bytes[2000..2100], was[33..133]);
        assert_eq!(a_bytes[33..133], was[2000..2100]);
        assert_eq!(b_bytes[77..84], was[5001..5008]);
        assert_eq!(b_bytes[1077..1084], was[5001..5008]);
        assert_eq!(b_bytes[4096..4196], was[2000..2100]);
        // SAFETY: a mapping of 64 KiB.
        assert_eq!(unsafe { std::slice::from_raw_parts(out_data, 4) }, &was[9..13]);
        assert!(b_bytes[..77].iter().all(|&x| x == 0xee));
        a_bytes[2000..2100].copy_from_slice(&was[2000..2100]);
        a_bytes[33..133].copy_from_slice(&was[33..133]);
        assert_eq!(a_bytes, &was[..]);
        // As the landing does: its next use records anew.
        POOL.lock().unwrap().push(own);
        let own = host.own_list().unwrap();
        own.list.close();
    }

    /// The whole way, in a process of its own with the relay on:
    /// `VICTORY_RELAY=2 VICTORY_CARD_STEPS=2 cargo test -p victory-gpu --lib
    /// card_steps -- --ignored --test-threads=1`. A flight's list writes
    /// part of what the next submission's copy reads, the title wrote the
    /// rest; the copy is done on the card behind the flight, and a second
    /// one reads what the first wrote. Title memory ends as on the CPU.
    #[test]
    #[ignore = "wants VICTORY_RELAY=2 VICTORY_CARD_STEPS=2 and a process of its own"]
    fn a_copy_behind_a_flight_reads_what_the_flight_wrote() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        const LEN: usize = 4 << 20;
        // Without it (`TEST_UNWATCHED=1`) the title's bytes cannot be put in
        // under a flight's writes: the flights that declared them are waited
        // for.
        let write_watch = if std::env::var_os("TEST_UNWATCHED").is_some() { 0 } else { 0x20_0000 };
        let Some(host) = host() else {
            return;
        };
        assert!(relay_exact() && stage() == 2, "set VICTORY_RELAY=2 VICTORY_CARD_STEPS=2");
        // Two title buffers: in the first a copy within it, from it into the
        // second, and back.
        let (title, start) = {
            // SAFETY: memory of our own, never freed.
            let base = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT | write_watch, PAGE_READWRITE) }.cast::<u8>();
            assert!(!base.is_null());
            // SAFETY: `LEN` bytes just committed.
            (unsafe { std::slice::from_raw_parts_mut(base, LEN) }, base as usize)
        };
        const HALF: usize = LEN / 2;
        crate::shadow::register(0x1111, start as u64, HALF as u64, false);
        crate::shadow::register(0x2222, (start + HALF) as u64, HALF as u64, false);
        let first = crate::shadow::find(start as u64, 64).unwrap();
        let (slow_from, slow_to) = (host.uav_buffer(64 << 20).unwrap(), host.uav_buffer(64 << 20).unwrap());
        let before = DONE[1].load(Ordering::Relaxed);
        let mut lists = Vec::new();
        for round in 0..8usize {
            // The title writes; then a "shader" of a flight writes 300 bytes
            // of what the copy reads, behind some work.
            let seed = |i: usize| (i * 7 + round * 13 + i / 251) as u8;
            for (i, b) in title[4000..6000].iter_mut().enumerate() {
                *b = seed(i);
            }
            let (upload, data) = host.upload_buffer(4096).unwrap();
            for i in 0..300 {
                // SAFETY: inside the mapping.
                unsafe { data.add(i).write(0x80 | (round * 31 + i) as u8) };
            }
            let a = host.new_list().unwrap();
            first.refresh(&a, start as u64, HALF as u64);
            first.gpu_writes(&a, start as u64, HALF as u64);
            // SAFETY: an open list; live buffers.
            unsafe {
                for _ in 0..24 {
                    a.list.CopyBufferRegion(&slow_to, 0, &slow_from, 0, 64 << 20);
                }
                a.list.CopyBufferRegion(&first.buffer, 4500, &upload, 0, 300);
                a.list
                    .ResourceBarrier(&[transition(&first.buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)]);
            }
            a.close();
            host.execute_own(&a);
            // With the flight in the air, beside what it writes.
            for (i, b) in title[5300..5400].iter_mut().enumerate() {
                *b = seed(1300 + i) ^ 0x5c;
            }
            // Thousands of runs of bytes of its own.
            for b in title[1_700_000..1_708_000].iter_mut().step_by(2) {
                *b = 1 + round as u8;
            }
            // Into the second buffer, and within the first.
            let b = host.new_list().unwrap();
            b.defer_copy((start + HALF + 100) as *mut u8, (start + 4001) as *const u8, 1500);
            b.defer_copy((start + 900_001) as *mut u8, (start + 4400) as *const u8, 777);
            b.defer_copy((start + HALF + 10_000) as *mut u8, (start + 1_700_000) as *const u8, 8000);
            // What depends on them: a copy of the first copy, upload memory
            // filled from that, and the first one's bytes copied over.
            b.defer_copy((start + 1_500_000) as *mut u8, (start + HALF + 600) as *const u8, 700);
            let (staging, staged) = b.upload(host, 4096).unwrap();
            b.defer_fill_buffer(&staging, staged, (start + 1_500_100) as *const u8, 500);
            b.defer_copy((start + HALF + 300) as *mut u8, (start + 8000) as *const u8, 64);
            b.close();
            host.execute_own(&b);
            // What the first wrote, read by the next submission.
            let c = host.new_list().unwrap();
            c.defer_copy((start + 1_200_000) as *mut u8, (start + HALF + 100) as *const u8, 1500);
            c.close();
            let number = host.execute_own(&c);
            settle_now(WHY_SYNC);
            assert!(FINISHED.load(Ordering::Acquire) >= number);
            let wanted: Vec<u8> = (0..2000)
                .map(|i| match i {
                    500..800 => 0x80 | (round * 31 + i - 500) as u8,
                    1300..1400 => seed(i) ^ 0x5c,
                    _ => seed(i),
                })
                .collect();
            assert!(title[4000..6000] == wanted[..], "what the flight wrote, round {round}");
            // (The copy over the first one's bytes came last.)
            let mut over = wanted[1..1501].to_vec();
            over[200..264].fill(0);
            assert!(title[HALF + 100..HALF + 1600] == over[..], "the copy to the other buffer, round {round}");
            assert!(title[1_500_000..1_500_700] == wanted[501..1201], "the copy behind a copy, round {round}");
            // SAFETY: the mapping, which the flight wrote and has landed.
            let staged = unsafe { std::slice::from_raw_parts(staged, 500) };
            assert!(staged == &wanted[601..1101], "the fill behind it, round {round}");
            assert!(title[900_001..900_778] == wanted[400..1177], "the copy within the buffer, round {round}");
            assert!(title[1_200_000..1_201_500] == over[..], "the copy of the copy, round {round}");
            assert!(title[HALF..HALF + 100].iter().all(|&x| x == 0));
            assert!(title[HALF + 1600..HALF + 10_000].iter().all(|&x| x == 0));
            assert!(title[HALF + 18_000..].iter().all(|&x| x == 0));
            let runs = &title[HALF + 10_000..HALF + 18_000];
            assert!(runs.chunks(2).all(|b| b == [1 + round as u8, 0]), "the runs, round {round}");
            a.keep(&upload);
            lists.extend([a, b, c]);
        }
        assert_eq!(host.log_messages(), None);
        let done = DONE[1].load(Ordering::Relaxed) - before;
        eprintln!("{done} of 48 copies were done on the card, {} submissions waited", DONE[3].load(Ordering::Relaxed));
        eprintln!("settles for title memory under shader writes: {}", LATE_STATS[WHY_STALE].load(Ordering::Relaxed));
        assert!(done >= 20, "only {done} copies were done on the card");
    }

    /// `VICTORY_PLACED_FEEDS`, the whole way, in a process of its own:
    /// `VICTORY_RELAY=2 VICTORY_CARD_STEPS=2 VICTORY_PLACED_FEEDS=1 cargo
    /// test -p victory-gpu --lib placed_copy_feeds -- --ignored
    /// --test-threads=1`. A flight declares a whole title buffer written (as
    /// the skinning passes do the heap) and writes part of it; the next
    /// submission copies title bytes into that buffer at the copy's place in a
    /// list and fills upload memory from what it put there. The fill is given
    /// the copy's bytes without a wait for the flight; a fill outside the copy,
    /// or behind a title copy over it, still waits. Title memory ends as on
    /// the CPU.
    #[test]
    #[ignore = "wants VICTORY_RELAY=2 VICTORY_CARD_STEPS=2 VICTORY_PLACED_FEEDS=1 and a process of its own"]
    fn placed_copy_feeds_the_fill_behind_it() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        const LEN: usize = 4 << 20;
        const HALF: usize = LEN / 2;
        let Some(host) = host() else {
            return;
        };
        assert!(relay_exact() && stage() == 2 && place::feeds_on(), "set VICTORY_RELAY=2 VICTORY_CARD_STEPS=2 VICTORY_PLACED_FEEDS=1");
        let (title, start) = {
            // SAFETY: memory of our own, never freed.
            let base =
                unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT | 0x20_0000, PAGE_READWRITE) }.cast::<u8>();
            assert!(!base.is_null());
            // SAFETY: `LEN` bytes just committed.
            (unsafe { std::slice::from_raw_parts_mut(base, LEN) }, base as usize)
        };
        // The first half has a host copy; the second is the title's own
        // memory the copies take their bytes from.
        crate::shadow::register(0x4444, start as u64, HALF as u64, false);
        let first = crate::shadow::find(start as u64, 64).unwrap();
        let (slow_from, slow_to) = (host.uav_buffer(64 << 20).unwrap(), host.uav_buffer(64 << 20).unwrap());
        const RING: usize = 0x2000;
        const SRC: usize = HALF + 0x1000;
        let mut lists = Vec::new();
        let mut uploads = Vec::new();
        let (fed_before, avoided_before) = (place::FEEDS[0].load(Ordering::Relaxed), place::FEEDS[2].load(Ordering::Relaxed));
        for round in 0..6usize {
            let seed = |i: usize| (i * 11 + round * 29 + 3) as u8;
            // A flight: the whole first half declared written, 300 bytes of
            // it written (away from the ring), behind some work.
            let (upload, data) = host.upload_buffer(4096).unwrap();
            for i in 0..300 {
                // SAFETY: inside the mapping.
                unsafe { data.add(i).write(0x80 | (round * 7 + i) as u8) };
            }
            let a = host.new_list().unwrap();
            first.refresh(&a, start as u64, HALF as u64);
            first.gpu_writes(&a, start as u64, HALF as u64);
            // SAFETY: an open list; live buffers.
            unsafe {
                for _ in 0..24 {
                    a.list.CopyBufferRegion(&slow_to, 0, &slow_from, 0, 64 << 20);
                }
                a.list.CopyBufferRegion(&first.buffer, 4500, &upload, 0, 300);
                a.list
                    .ResourceBarrier(&[transition(&first.buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)]);
            }
            a.close();
            let flight = host.execute_own(&a);
            // The title's constants, in its own memory.
            for (i, b) in title[SRC..SRC + 512].iter_mut().enumerate() {
                *b = seed(i);
            }
            // Into the ring at the copy's place, and a fill of what it put.
            let b = host.new_list().unwrap();
            assert!(b.place_copy(start + RING, start + SRC, 256), "a copy at its place");
            let (staging, staged) = b.upload(host, 4096).unwrap();
            b.defer_fill_buffer(&staging, staged, (start + RING + 16) as *const u8, 200);
            b.close();
            host.execute_own(&b);
            // Behind no wait: the flight still flies.
            let flew = FINISHED.load(Ordering::Acquire) < flight;
            // SAFETY: the list's upload memory, filled at its submission.
            let got = unsafe { std::slice::from_raw_parts(staged, 200) };
            let wanted: Vec<u8> = (16..216).map(seed).collect();
            assert!(got == &wanted[..], "the fill behind the copy, round {round}");
            // A title copy over the ring behind the copy at its place, then a
            // fill: not fed, it waits, and reads the title copy's bytes.
            let c = host.new_list().unwrap();
            assert!(c.place_copy(start + RING + 0x1000, start + SRC, 256));
            c.defer_copy((start + RING + 0x1000) as *mut u8, (start + SRC + 256) as *const u8, 64);
            let (staging2, staged2) = c.upload(host, 4096).unwrap();
            c.defer_fill_buffer(&staging2, staged2, (start + RING + 0x1000) as *const u8, 128);
            c.close();
            let number = host.execute_own(&c);
            settle_now(WHY_SYNC);
            assert!(FINISHED.load(Ordering::Acquire) >= number);
            // SAFETY: as above.
            let got2 = unsafe { std::slice::from_raw_parts(staged2, 128) };
            let mut wanted2: Vec<u8> = (256..320).map(seed).collect();
            wanted2.extend((64..128).map(seed));
            assert!(got2 == &wanted2[..], "the fill behind a title copy, round {round}");
            // Title memory: the flight's bytes, the copies'.
            assert!(title[RING..RING + 256].iter().enumerate().all(|(i, &x)| x == seed(i)), "the ring, round {round}");
            assert!(
                title[4500..4800].iter().enumerate().all(|(i, &x)| x == 0x80 | (round * 7 + i) as u8),
                "what the flight wrote, round {round}"
            );
            eprintln!("round {round}: the flight was {} in the air when the fill was done", if flew { "still" } else { "no longer" });
            a.keep(&upload);
            uploads.push(upload);
            lists.extend([a, b, c]);
        }
        assert_eq!(host.log_messages(), None);
        let fed = place::FEEDS[0].load(Ordering::Relaxed) - fed_before;
        let avoided = place::FEEDS[2].load(Ordering::Relaxed) - avoided_before;
        eprintln!("{fed} fills fed by a copy at its place, {avoided} waits for flights avoided");
        assert!(fed >= 3, "only {fed} fills were fed");
    }
}
