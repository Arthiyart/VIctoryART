//! The title's buffer copies, done on the card at their place in the list
//! (`VICTORY_COPIES_IN_PLACE`, on by default; `0`: all at submission, on the
//! CPU, as before).
//!
//! A buffer copy was done in title memory when its list was submitted, before
//! any draw of the submission ran, and the host copies refreshed after it.
//! That is another order than the list's: draws ahead of the copy read what
//! it put; of two copies to the same bytes with a draw behind each, both
//! draws read the second; a source that a dispatch of the same submission
//! writes first was read as it was before it; and a destination the
//! submissions in the air still read changed under them (where its host copy
//! has one side only, `crate::shadow::card_all`).
//!
//! Now the list copies, in the destination's host copy: out of the source's
//! host copy where shaders write that one, else out of upload memory of the
//! list that takes the source's bytes when the list is submitted (a source
//! shaders never wrote is the title's CPU's, or a copy's put there earlier in
//! the submission). What is written there is a shader's write from then on:
//! the bytes are declared, and what the card made of them is put into title
//! memory before the title is told of the submission.
//!
//! Title memory takes the copy at submission as well, as it did: fills of
//! upload memory, textures and host copies that lie over the same bytes read
//! it there. The reference of the destination's host copy takes the same
//! bytes ([`Shadow::placed_copy`]), so what the landing finds is what the card
//! made of them afterwards (a counter copied to zero and counted up; a source
//! that a shader wrote in between), and nothing is sent up over it. Where
//! flights in the air may write the source or the destination this is left to
//! the landing: what they wrote is not in title memory yet, and what they
//! will put there must not stand over this copy's bytes. If a step of the
//! submission reads the destination on the CPU, it waits for them instead
//! ([`Placed::waits`]).
//!
//! Copies to memory that has no host copy yet are done as before: nothing on
//! the card has read or written it. So are those of more than 8 MiB out of
//! memory shaders do not write (streaming).

use super::*;
use crate::shadow::Shadow;

pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COPIES_IN_PLACE").is_none_or(|v| v != "0"))
}

/// The most bytes copied out of memory shaders do not write.
const MOST: usize = 8 << 20;

/// Since the last frame-rate line: copies at their place, their bytes, those
/// out of a host copy, and texture copies out of one.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the CPU does at submission for a copy at its place in a list.
pub(super) struct Placed {
    pub(super) dst: usize,
    pub(super) src: usize,
    pub(super) len: usize,
    /// The destination's host copy.
    pub(super) shadow: std::sync::Arc<Shadow>,
    /// Upload memory the list copies from, to be given the source's bytes.
    from: Option<usize>,
}

impl Placed {
    /// Whether flights that write `written` are waited for.
    pub(super) fn waits(&self, written: &[(usize, usize)]) -> Waits {
        let source = touches(written, self.src, self.src + self.len);
        if source && self.from.is_some() {
            return Waits::Yes;
        }
        match source || touches(written, self.dst, self.dst + self.len) {
            true => Waits::ForReaders,
            false => Waits::No,
        }
    }

    /// At submission, in the order of the steps: the list's upload memory
    /// takes the source's bytes and, if `free` (no flight in the air may write
    /// source or destination), title memory at the destination does. Gives
    /// the bytes if it took them.
    ///
    /// With `feeding` ([`feeds_on`]), when title memory at the destination is
    /// not given the bytes (not `free`) but the list's upload memory is: those
    /// bytes as well, second, for the fills behind it ([`Feeds`]).
    pub(super) fn prepare(&self, free: bool, feeding: bool) -> (Option<Vec<u8>>, Option<Vec<u8>>) {
        if !free && self.from.is_none() {
            return (None, None);
        }
        let mut bytes = vec![0u8; self.len];
        // (What is not there reads as zeros, as any copy's source.)
        copy_mapped(bytes.as_mut_ptr(), self.src as *const u8, self.len, false);
        if let Some(to) = self.from {
            // SAFETY: the list's own upload memory of that many bytes.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), to as *mut u8, self.len) };
        }
        if !free {
            return (None, feeding.then_some(bytes));
        }
        (self.put_in_title(bytes), None)
    }

    /// The free half of [`Placed::prepare`]: title memory at the destination
    /// takes `bytes`.
    fn put_in_title(&self, bytes: Vec<u8>) -> Option<Vec<u8>> {
        // Into memory in place the card reads at once: not under a frame
        // still on the card ([`super::frameholds`]).
        super::frameholds::before_in_place_write(self.dst, &bytes);
        copy_mapped(self.dst as *mut u8, bytes.as_ptr(), self.len, true);
        super::upcheck::wrote("a copy at its place, at submission", self.src as u64, 0, self.dst, &bytes, None);
        crate::watch::wrote(self.dst, self.len);
        // Title memory that is not all there was left alone.
        let mut there = vec![0u8; self.len];
        (read_into(self.dst as *const u8, &mut there) && there == bytes).then_some(bytes)
    }
}

/// Whether a fill of upload memory that reads only bytes a copy at its place
/// ahead of it in the submission wrote is given that copy's bytes, taken of
/// its source at submission, instead of waiting for the flights that may
/// write the copy's destination (`VICTORY_PLACED_FEEDS=1`; off by default:
/// it waits, as before).
///
/// The title writes its ring of constants on the card: a buffer copy of a few
/// hundred bytes out of its own memory, at its place in a list, and the
/// constant buffers of draws behind it read those bytes, fills of upload
/// memory. The skinning passes of flights in the air declare the whole heap
/// the ring lies in written, so the fill counts as held up by them; done on
/// the card ([`super::card_steps`]) it would run in front of all the lists,
/// ahead of the copy, and is refused ("a copy at its place in a list writes
/// what it reads"). The submission then waited for every flight up to the
/// last that declared the heap, 30-45 ms (run t48-check: 3.06 ms a frame in
/// 0.087 waits). That wait is already only for the flights that declare what
/// is read (`relay_wait`, not a settle of all), but the flight that declares
/// the heap is the last one sent, so it is a wait for all the same.
///
/// Why the bytes are the same. After that wait no flight is in the air, the
/// copy is free and title memory at its destination takes the bytes of its
/// source as they are at its step ([`Placed::prepare`]); the fill reads them
/// there at its step, behind. Here the copy's source is not written by any
/// flight in the air (else the copy itself waits, [`Waits::Yes`]), nor by a
/// copy ahead of it in the submission, so its bytes at its step are the same
/// before and after the wait, and they are the ones the list's upload memory
/// takes. What a flight writes at the destination comes ahead of this copy
/// on the queue, and is overwritten by it on the card as in title memory. A
/// fill is fed only if each of its bytes lies in such a copy's destination
/// (one, or several side by side) and no step between the copy and the fill
/// writes title memory there: a title copy (on the CPU or the card), another
/// copy at its place (of whatever source), or a step of ours (anywhere) ends
/// the feed, and so does a write to another address that shows the same
/// pages ([`written_places`]). The look before the submission ([`Feeds::step`],
/// against what flights may write) and the steps themselves (against the
/// bytes taken) walk the same order with the same rules; where a copy is
/// found free when its step is done, title memory has its bytes and the fill
/// reads them there.
pub(super) fn feeds_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on() && crate::switch::on("VICTORY_PLACED_FEEDS"))
}

/// Since the last frame-rate line ([`feeds_on`]): fills given a copy's bytes
/// when the steps were done, their bytes; submissions that would have waited
/// for flights without the feeds and did not.
pub(super) static FEEDS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

std::thread_local! {
    /// [`feeds_on`]: whether a look at the submission on this thread found
    /// a fill that flights hold up fed by a copy at its place ([`Feeds::fed`]).
    static FED_HELD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// [`FED_HELD`], taken (and cleared).
pub(super) fn fed_held_take() -> bool {
    FED_HELD.replace(false)
}

/// A fill that `held` (flights hold it up) was found fed.
pub(super) fn fed_held(held: bool) {
    if held {
        FED_HELD.set(true);
    }
}

/// For the frame-rate line.
pub(super) fn feeds_log(frames: f64) {
    narrow::log(frames);
    if !feeds_on() {
        return;
    }
    let f: Vec<f64> = FEEDS.iter().map(|f| f.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    tracing::info!(
        "fills given the bytes of a copy at its place ahead of them, per frame (VICTORY_PLACED_FEEDS): {:.2} fills, {:.1} KB; \
         {:.3} waits for flights avoided",
        f[0],
        f[1] / 1024.0,
        f[2],
    );
}

/// The title memory whose bytes, for the steps behind, are those copies at
/// their place in the submission took of their sources ([`feeds_on`]): ranges
/// (from, to) apart from one another, each with `T` (nothing for the look
/// ahead, the bytes for the steps).
pub(super) struct Feeds<T> {
    ranges: Vec<(usize, usize, T)>,
    /// The look ahead: title memory copies of the submission so far write
    /// (from, to), on the CPU or maybe on the card; `None`: any.
    copied: Option<Vec<(usize, usize)>>,
}

impl<T> Default for Feeds<T> {
    fn default() -> Self {
        Feeds {
            ranges: Vec::new(),
            copied: Some(Vec::new()),
        }
    }
}

impl<T> Feeds<T> {
    pub(super) fn clear(&mut self) {
        self.ranges.clear();
        self.copied = Some(Vec::new());
    }

    /// Title memory `[at, at + len)` is written: what it may change feeds
    /// nothing any more.
    pub(super) fn wrote(&mut self, at: usize, len: usize) {
        if self.ranges.is_empty() || len == 0 {
            return;
        }
        match written_places(at, len) {
            Some(places) => self.ranges.retain(|r| !touches(&places, r.0, r.1)),
            None => self.ranges.clear(),
        }
    }

    /// A copy at its place to `[dst, dst + len)` feeds what lies there with
    /// `t` (after [`Feeds::wrote`] of it).
    pub(super) fn put(&mut self, dst: usize, len: usize, t: T) {
        if len > 0 {
            self.ranges.push((dst, dst + len, t));
        }
    }

    /// The look ahead: a copy writes `[dst, dst + len)`.
    fn copied_into(&mut self, dst: usize, len: usize) {
        if let Some(copied) = self.copied.as_mut()
            && len > 0
        {
            copied.push((dst, dst + len));
        }
    }

    /// The look ahead: whether a copy so far writes title memory that
    /// `[src, src + len)` may show (those bytes, or another address that
    /// shows one of their pages, [`written_places`]).
    fn source_copied(&self, src: usize, len: usize) -> bool {
        let Some(copied) = self.copied.as_ref() else {
            return true;
        };
        if copied.is_empty() {
            return false;
        }
        match written_places(src, len) {
            Some(places) => copied.iter().any(|c| touches(&places, c.0, c.1)),
            None => true,
        }
    }

    /// What feeds all of `[src, src + len)`, one copy's destination or
    /// several side by side: each piece (from, to) in order, with where its
    /// copy's destination begins and its `T`; `None` if a byte is not fed.
    pub(super) fn fed(&self, src: usize, len: usize) -> Option<Vec<(usize, usize, usize, &T)>> {
        let end = src.checked_add(len)?;
        if self.ranges.is_empty() || src >= end {
            return None;
        }
        let mut pieces: Vec<(usize, usize, usize, &T)> = self
            .ranges
            .iter()
            .filter(|r| r.0 < end && src < r.1)
            .map(|r| (r.0.max(src), r.1.min(end), r.0, &r.2))
            .collect();
        pieces.sort_unstable_by_key(|p| p.0);
        let mut at = src;
        for p in &pieces {
            if p.0 != at {
                return None;
            }
            at = p.1;
        }
        (at == end).then_some(pieces)
    }
}

impl Feeds<()> {
    /// The look ahead, in the order of the steps: what `step` does to the
    /// feeds, with flights in the air writing `written`; whether it is a
    /// fill that is fed.
    ///
    /// A copy whose source a copy ahead of it in the submission writes feeds
    /// nothing: that one may be done on the card ([`super::card_steps`]), and
    /// then title memory, where the copy's bytes are taken, has not got its
    /// bytes. (When the steps are done the feeds are not asked: the bytes
    /// taken are those the card copies, and title memory then has none other
    /// unless flights were waited for, which leaves no copy on the card.)
    pub(super) fn step(&mut self, step: &Step, written: &[(usize, usize)]) -> bool {
        match step {
            &Step::Copy(dst, _, len) => {
                self.wrote(dst, len);
                self.copied_into(dst, len);
                false
            }
            Step::Placed(p) => {
                self.wrote(p.dst, p.len);
                if p.from.is_some() && !touches(written, p.src, p.src + p.len) && !self.source_copied(p.src, p.len) {
                    self.put(p.dst, p.len, ());
                }
                self.copied_into(p.dst, p.len);
                false
            }
            Step::Run(_) => {
                self.ranges.clear();
                self.copied = None;
                false
            }
            &Step::Fill(_, src, len, _) => self.fed(src, len).is_some(),
            Step::Refresh(..) | Step::Host(..) | Step::GpuWrite(..) | Step::Texture(_) => false,
        }
    }
}

// From vi-rdna4/VIctory-9070XT 7b47335 (VICTORY_PLACED_FILL_CARD,
// VICTORY_PLACED_FILL_MULTI), GPL-3.0-or-later; also carried in
// Androtim/MiniVI af09c985f0. Adapted to this tree: here the fill is held up
// by the flights' declared writes themselves (`read_blocked`), not only by
// [`read_by`], and a shader write is weighed by where it stands.
/// Whether a fill of upload memory that reads the destination of a copy at
/// its place, behind that copy, is left to the card where flights keep the
/// copy out of title memory (`VICTORY_PLACED_FILL_CARD=1`; off by default,
/// and then nothing here is asked and nothing changes).
///
/// The cause of the line's long waits for "flights it reads from" (30-45
/// ms each, one every second frame in bad runs: t66-shard-2 21.5 ms a frame,
/// t63-base-3 24.0, t61-reuse-3 38.9; the settles line says "title memory
/// read 0.5 (by a fill of upload memory 0.5)", the steps on the card line
/// "0.50 submissions refused and waited", and `VICTORY_CARD_STEPS_WHY` in
/// t48-check: "a fill of upload memory, not on the card: a copy at its place
/// in a list writes what it reads"). The title copies some hundred bytes of
/// its ring of constants (in its 174 MB heap, which the skinning passes of
/// nearly every flight declare written as a whole) into a small buffer, at
/// its place in a list, out of the heap's host copy; the draws behind it read
/// that buffer as a constant buffer of a descriptor table, a fill. The flight
/// of the frame before did the same copy, so it declares the small buffer
/// written: the fill is held up by it. Done on the card in front of the lists
/// ([`super::card_steps`]) it would run ahead of the copy: refused. So the
/// submission waited for every flight up to the last that declared the
/// buffer, which with two frames in flight is all of them: the card ran dry
/// behind the wait, and the next frame found nothing in the air (hence one
/// wait every second frame, and only once the card is the slower: in quiet
/// runs the flight has landed when the next frame's fill comes).
/// `VICTORY_PLACED_FEEDS` (lost) fed such a fill on the CPU only from a copy
/// out of upload memory; this copy reads the heap's host copy on the card,
/// so it fed none.
///
/// What is done instead: the fill is left out, and its descriptor slot (the
/// fill's alone, [`card_steps::FillTo::Slot`]) is made to show the copy's
/// host copy at the fill's bytes. No command is added: the draw reads the
/// host copy where it stands in its list, behind the copy, as every draw
/// that reads a buffer view of that buffer does. The slot is written with the
/// slots of the steps on the card (by the sender with `VICTORY_OFF_LINE`,
/// after the heaps' records), else at once.
///
/// Why that is the value the CPU would have read after the wait. After the
/// wait nothing in the air writes the copy's source or destination, so the
/// copy is done in title memory at its step, and the fill behind it reads
/// there the bytes the copy put: every byte it reads is one of them
/// ([`fill_from`]: all inside the one copy, which stands ahead of it, and no
/// other step of the submission writes any of them after the copy: no title
/// copy, no step of ours that runs, no declared shader write that no copy
/// behind it overwrites). On the card the host copy holds the same bytes from
/// the copy's place in the list on: that it does is what the copy at its
/// place already stands on (see the file), whatever the flights ahead wrote
/// there, and nothing of the submission writes them again, ahead of the draw
/// or behind it.
///
/// Left to the wait as before: a fill without a slot of its own (a root
/// view's, a texture upload's), bytes a constant view cannot show where
/// they lie in the host copy ([`fits`]), a fill ahead of the copy (that one
/// wants the bytes of before it: `VICTORY_PLACED_ORDER=1` lets the steps on
/// the card do it), and any other step that reads the destination on the
/// CPU. The frame-rate line counts each by why.
pub(super) fn fill_card() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on() && crate::switch::on("VICTORY_PLACED_FILL_CARD"))
}

/// With [`fill_card`]: whether a fill whose bytes several copies at their
/// place write between them is left to the card too
/// (`VICTORY_PLACED_FILL_MULTI=1`; off by default, and then a fill is of one
/// copy or waits, as before). From vi-rdna4/VIctory-9070XT 7b47335.
///
/// The rule ([`fill_from`]): every copy at its place that writes one of the
/// fill's bytes stands ahead of the fill and writes the same host copy; the
/// copies cover every byte the fill reads; nothing else of the submission
/// writes one of them where no copy behind overwrites it. On the card the
/// same copies run in the same order into the one host copy, so behind the
/// last of them it holds, for each byte, what the last copy that writes it
/// put, as title memory would after the wait.
pub(super) fn fill_multi() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| fill_card() && crate::switch::on("VICTORY_PLACED_FILL_MULTI"))
}

/// Since the last frame-rate line, with [`fill_card`]: fills left to the
/// card (0); fills that held a submission up still, by why ([`Stays::place`],
/// 1 to 7, and 9: it reads no copy at its place that flights keep out); of
/// those left to the card, those of several copies (8); submissions that the
/// fills left to the card kept from waiting (10); the waits for flights a
/// submission reads from (11) and their µs (12), of them for a fill (13) and
/// their µs (14).
static FILLS: [std::sync::atomic::AtomicU64; 15] = [const { std::sync::atomic::AtomicU64::new(0) }; 15];

std::thread_local! {
    /// [`fill_card`]: whether the last counted look at a submission on this
    /// thread found it held up by a fill.
    static HELD_BY_FILL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// [`fill_card`]: the counted look ([`super::blocked_by`]) found the
/// submission held up by a fill (`true`) or by something else.
pub(super) fn held_by_fill(fill: bool) {
    HELD_BY_FILL.set(fill);
}

/// [`fill_card`]: fills left to the card kept a submission from waiting.
pub(super) fn spared() {
    FILLS[10].fetch_add(1, Ordering::Relaxed);
}

/// [`fill_card`]: the line waited `us` for flights a submission reads from.
pub(super) fn flight_waited(us: u64) {
    if !fill_card() {
        return;
    }
    FILLS[11].fetch_add(1, Ordering::Relaxed);
    FILLS[12].fetch_add(us, Ordering::Relaxed);
    if HELD_BY_FILL.replace(false) {
        FILLS[13].fetch_add(1, Ordering::Relaxed);
        FILLS[14].fetch_add(us, Ordering::Relaxed);
    }
}

/// A step of a submission, as [`fill_from`] sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Seen {
    /// A copy at its place: its destination, the host copy of it (by
    /// address), and whether flights keep it out of title memory.
    Placed { dst: usize, len: usize, shadow: usize, kept: bool },
    /// A title buffer copy done in title memory: its destination.
    Copy { dst: usize, len: usize },
    /// A fill of upload memory: what it reads, and whether a descriptor slot
    /// of its own shows its memory.
    Fill { src: usize, len: usize, slot: bool },
    /// Shaders are declared to write title memory there.
    Shader { at: usize, len: usize },
    /// A step of ours that may write title memory anywhere.
    Run,
    /// Anything that writes no title memory and no host copy.
    Other,
}

/// Why a fill that reads a copy kept out of title memory waits for flights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stays {
    /// Its memory is not shown by a descriptor slot of its own.
    NoSlot,
    /// A constant view cannot show its bytes where they lie in the host copy.
    Place,
    /// A copy at its place behind it writes bytes it reads (it wants the
    /// bytes of before that copy).
    Behind,
    /// Several copies at their place ahead of it write its bytes between
    /// them, and nothing else is in the way: [`fill_multi`] reads them on
    /// the card.
    Several,
    /// It reads bytes that no copy at its place ahead of it writes: title
    /// memory's own, which the host copy is not brought up to date with here.
    Partly,
    /// The copies that write its bytes write two host copies: no one view
    /// shows them all.
    Copies,
    /// Something else of the submission writes its bytes, or may: a copy
    /// done in title memory, a step of ours that runs, a declared shader
    /// write after the copies; or its list is named twice in the submission
    /// and the other time it cannot be read on the card.
    Other,
}

impl Stays {
    /// Its place in [`FILLS`].
    fn place(self) -> usize {
        match self {
            Stays::NoSlot => 1,
            Stays::Place => 2,
            Stays::Behind => 3,
            Stays::Several => 4,
            Stays::Partly => 5,
            Stays::Copies => 6,
            Stays::Other => 7,
        }
    }
}

/// For the fill at `i` of a submission's steps `seen`: the copies at their
/// place whose host copy holds, behind the last of them, every byte the fill
/// would read in title memory once nothing in the air kept a copy out of it:
/// the place of the last, and how many they are (more than one only with
/// `multi`, [`fill_multi`]). `None`: the fill reads no copy that is kept out,
/// and is done as ever.
///
/// Which copies are kept out counts for that `None` alone: the answer is
/// the same whichever of them flights keep out, as long as one is.
///
/// A declared shader write over the fill's bytes is in the way unless every
/// byte of the fill it writes is written again by a copy at its place behind
/// it (and ahead of the fill): on the card that copy overwrites it in the
/// host copy the fill is read from, in title memory after the wait the copy
/// is done over it (a declaration writes nothing there), so either way the
/// fill reads the copy's bytes. (Upstream lets only the copy's own
/// declaration by; here `Shadow::gpu_writes` may declare it in pieces, or
/// not again where it was declared before, and it always stands right ahead
/// of its copy.)
fn fill_from(seen: &[Seen], i: usize, multi: bool) -> Result<Option<(usize, usize)>, Stays> {
    let Some(&Seen::Fill { src, len, slot }) = seen.get(i) else {
        return Ok(None);
    };
    let read = (src, src + len);
    let meets = |at: usize, n: usize| n != 0 && len != 0 && at < read.1 && read.0 < at + n;
    if !seen.iter().any(|s| matches!(*s, Seen::Placed { dst, len, kept: true, .. } if meets(dst, len))) {
        return Ok(None);
    }
    // The copies at their place that write what it reads: their place, and
    // the host copy, the destination and the bytes.
    let mut copies: Vec<(usize, (usize, usize, usize))> = Vec::new();
    for (k, s) in seen.iter().enumerate() {
        match *s {
            Seen::Run => return Err(Stays::Other),
            Seen::Copy { dst, len } if meets(dst, len) => return Err(Stays::Other),
            Seen::Placed { dst, len, shadow, .. } if meets(dst, len) => copies.push((k, (shadow, dst, len))),
            _ => {}
        }
    }
    // Declared shader writes: each byte of the fill they write is written
    // again by a copy behind them, ahead of the fill.
    for (k, s) in seen.iter().enumerate() {
        let Seen::Shader { at, len: n } = *s else {
            continue;
        };
        if !meets(at, n) {
            continue;
        }
        let part = (at.max(read.0), (at + n).min(read.1));
        let mut over: Vec<(usize, usize)> = Vec::new();
        join_ranges(&mut over, copies.iter().filter(|&&(c, _)| c > k && c < i).map(|&(_, (_, dst, n))| (dst, dst + n)));
        if !over.iter().any(|r| r.0 <= part.0 && part.1 <= r.1) {
            return Err(Stays::Other);
        }
    }
    // (One at least: the copy kept out that it reads.)
    let Some(&(last, (into, _, _))) = copies.last() else {
        return Err(Stays::Other);
    };
    if copies.iter().any(|&(k, _)| k > i) {
        return Err(Stays::Behind);
    }
    if copies.iter().any(|&(_, (shadow, _, _))| shadow != into) {
        return Err(Stays::Copies);
    }
    let mut covered: Vec<(usize, usize)> = Vec::new();
    join_ranges(&mut covered, copies.iter().map(|&(_, (_, dst, n))| (dst, dst + n)));
    if !covered.iter().any(|r| r.0 <= read.0 && read.1 <= r.1) {
        return Err(Stays::Partly);
    }
    if !slot {
        return Err(Stays::NoSlot);
    }
    if copies.len() > 1 && !multi {
        return Err(Stays::Several);
    }
    Ok(Some((last, copies.len())))
}

/// Whether a constant view can show `len` bytes at the card address `gpu`
/// of a buffer that has `room` bytes from there on: views begin at a
/// multiple of 256 bytes and are of one (as `descriptor::host::constant_at`
/// makes them, 64 KiB at most).
fn fits(gpu: u64, len: usize, room: u64) -> bool {
    const LARGEST: usize = 64 << 10;
    len != 0 && len <= LARGEST && gpu % 256 == 0 && (len as u64).next_multiple_of(256) <= room
}

/// What the card reads for a fill: the host copy, the title address, the
/// bytes, the fill's slot (title heap, slot), and how many copies at their
/// place wrote the bytes.
type FromCopy = (std::sync::Arc<Shadow>, usize, usize, (usize, u32), usize);

/// A fill that reads the destination of a copy at its place which flights
/// keep out of title memory: its list (by address) and its place in it, and
/// what the card reads instead, or why it waits.
struct KeptFill {
    list: usize,
    step: usize,
    how: Result<FromCopy, Stays>,
}

/// Those of `runs`, with flights in the air that may write `written`.
fn kept_fills(runs: &[&HostList], written: &[(usize, usize)]) -> Vec<KeptFill> {
    // (Most submissions have no copy at its place that flights keep out.)
    let keeps = |l: &&HostList| l.deferred().copies.iter().any(|s| matches!(s, Step::Placed(p) if !matches!(p.waits(written), Waits::No)));
    if written.is_empty() || !runs.iter().any(keeps) {
        return Vec::new();
    }
    let mut seen = Vec::new();
    // Which step each is: its list by address, its place in it. (One
    // list's lock at a time: a submission may name a list twice.)
    let mut steps = Vec::new();
    let mut kept: Vec<(usize, usize)> = Vec::new();
    for list in runs {
        let at = std::ptr::from_ref::<HostList>(list) as usize;
        for (i, step) in list.deferred().copies.iter().enumerate() {
            seen.push(match step {
                Step::Placed(p) => {
                    let keeps = !matches!(p.waits(written), Waits::No);
                    if keeps {
                        kept.push((p.dst, p.dst + p.len));
                    }
                    Seen::Placed {
                        dst: p.dst,
                        len: p.len,
                        shadow: std::sync::Arc::as_ptr(&p.shadow) as usize,
                        kept: keeps,
                    }
                }
                &Step::Copy(dst, _, len) => Seen::Copy { dst, len },
                Step::Fill(_, src, len, to) => Seen::Fill {
                    src: *src,
                    len: *len,
                    slot: matches!(to, Some(card_steps::FillTo::Slot(..))),
                },
                Step::GpuWrite(_, at, len) => Seen::Shader { at: *at, len: *len },
                Step::Run(_) => Seen::Run,
                _ => Seen::Other,
            });
            steps.push((at, i));
        }
    }
    if kept.is_empty() {
        return Vec::new();
    }
    join_ranges(&mut kept, []);
    let multi = fill_multi();
    let step_of = |(at, i): (usize, usize)| runs.iter().find(|l| std::ptr::from_ref::<HostList>(l) as usize == at).map(|l| (l, i));
    let mut out = Vec::new();
    for (i, s) in seen.iter().enumerate() {
        let &Seen::Fill { src, len, .. } = s else {
            continue;
        };
        if !touches(&kept, src, src + len) {
            continue;
        }
        let how = match fill_from(&seen, i, multi) {
            Ok(None) => continue,
            Err(why) => Err(why),
            // (The last of the copies: they all write the one host copy.)
            Ok(Some((place, copies))) => {
                let shadow = step_of(steps[place]).and_then(|(list, k)| match list.deferred().copies.get(k) {
                    Some(Step::Placed(p)) => Some(p.shadow.clone()),
                    _ => None,
                });
                let slot = step_of(steps[i]).and_then(|(list, k)| match list.deferred().copies.get(k) {
                    Some(Step::Fill(_, _, _, Some(card_steps::FillTo::Slot(heap, index)))) => Some((*heap, *index)),
                    _ => None,
                });
                match (shadow, slot) {
                    (Some(shadow), Some(slot)) => {
                        // (Its last byte too: of several copies none holds
                        // all of it.)
                        let inside = !shadow.in_place()
                            && shadow.offset_in(src as u64).is_some()
                            && shadow.offset_in((src + len - 1) as u64).is_some();
                        let offset = if inside { shadow.offset(src as u64) } else { 0 };
                        // SAFETY: a live buffer.
                        let gpu = unsafe { shadow.buffer.GetGPUVirtualAddress() } + offset;
                        match inside && fits(gpu, len, shadow.width().saturating_sub(offset)) {
                            true => Ok((shadow, src, len, slot, copies)),
                            false => Err(Stays::Place),
                        }
                    }
                    _ => Err(Stays::Other),
                }
            }
        };
        out.push(KeptFill {
            list: steps[i].0,
            step: steps[i].1,
            how,
        });
    }
    out
}

/// The steps of `fills` that the card reads (their list by address, their
/// place in it). A list that a submission names twice has each step twice:
/// only if both can be.
fn carded_steps(fills: &[KeptFill]) -> Vec<(usize, usize)> {
    let waits = |f: &KeptFill| fills.iter().any(|g| (g.list, g.step) == (f.list, f.step) && g.how.is_err());
    fills.iter().filter(|f| f.how.is_ok() && !waits(f)).map(|f| (f.list, f.step)).collect()
}

/// With [`fill_card`], flights in the air writing `written`: the fills of
/// `runs` the card would read out of a copy's host copy (their list by
/// address, their place in it); nothing without the switch. These are no
/// reads on the CPU for the wait ([`super::blocked_by`], [`read_by`]) or for
/// the steps on the card.
pub(super) fn carded_now(runs: &[&HostList], written: &[(usize, usize)]) -> Vec<(usize, usize)> {
    if !fill_card() {
        return Vec::new();
    }
    carded_steps(&kept_fills(runs, written))
}

/// With [`fill_card`], where `runs` are about to wait for the flights that
/// write `written` because a step reads what they write: the fills that read
/// a copy kept out and are not left to the card, by why, and the fills held
/// up (`held`: list by address, place) that read no copy at its place kept
/// out at all, for the frame-rate line.
pub(super) fn fills_stayed(runs: &[&HostList], written: &[(usize, usize)], held: &[(usize, usize)]) {
    if !fill_card() {
        return;
    }
    let fills = kept_fills(runs, written);
    let carded = carded_steps(&fills);
    for f in &fills {
        let why = match &f.how {
            Err(why) => why.place(),
            // (The other time its list is named it cannot be.)
            Ok(_) if !carded.contains(&(f.list, f.step)) => Stays::Other.place(),
            Ok(_) => continue,
        };
        FILLS[why].fetch_add(1, Ordering::Relaxed);
    }
    for h in held {
        if !fills.iter().any(|f| (f.list, f.step) == *h) {
            FILLS[9].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// The fills of a submission that the card reads out of a host copy
/// ([`fill_card`]): the CPU leaves them out.
#[derive(Default)]
pub(super) struct Carded(Vec<(usize, usize)>);

impl Carded {
    /// Whether step `i` of `list` is one.
    pub(super) fn takes(&self, list: &HostList, i: usize) -> bool {
        !self.0.is_empty() && self.0.contains(&(std::ptr::from_ref(list) as usize, i))
    }
}

/// A slot to point at a host copy (title heap, slot, the host copy's buffer,
/// card address, bytes): [`fills_on_card`] gives them, written with the
/// slots of the steps on the card ([`card_steps::Slots`]) or at once.
pub(super) type CardSlot = (usize, u32, ID3D12Resource, u64, u32);

/// Under the submission lock, before the steps of `runs` are done, with
/// `air` what flights may write now (what the steps go by): the fills that
/// read a copy at its place which `air` keeps out of title memory, and can
/// be read on the card ([`fill_card`]), and the slots to point at the copy's
/// host copy for them. Not those `taken` otherwise ([`card_steps`]).
///
/// What flights write now may be less than when the wait was decided
/// ([`super::blocked_by`]): a fill whose copy is no longer kept out is the
/// CPU's again, and reads the copy's bytes in title memory, where the copy
/// is then done at its step (it is free). That is why the answer goes by
/// "one copy is kept out" alone ([`fill_from`]).
pub(super) fn fills_on_card(runs: &[&HostList], air: &[(usize, usize)], taken: impl Fn(&HostList, usize) -> bool) -> (Carded, Vec<CardSlot>) {
    if !fill_card() || air.is_empty() {
        return (Carded::default(), Vec::new());
    }
    let fills = kept_fills(runs, air);
    if fills.is_empty() {
        return (Carded::default(), Vec::new());
    }
    let steps = carded_steps(&fills);
    let mut out = Vec::new();
    let mut slots = Vec::new();
    for f in &fills {
        let Ok((shadow, src, len, (heap, index), copies)) = &f.how else {
            continue;
        };
        let Some(list) = runs.iter().find(|l| std::ptr::from_ref::<HostList>(l) as usize == f.list) else {
            continue;
        };
        if !steps.contains(&(f.list, f.step)) || out.contains(&(f.list, f.step)) || taken(list, f.step) {
            continue;
        }
        // SAFETY: a live buffer.
        let gpu = unsafe { shadow.buffer.GetGPUVirtualAddress() } + shadow.offset(*src as u64);
        // (The list holds the host copy, by the copy's step; the slot holds
        // its buffer.)
        slots.push((*heap, *index, shadow.buffer.clone(), gpu, *len as u32));
        FILLS[0].fetch_add(1, Ordering::Relaxed);
        if *copies > 1 {
            FILLS[8].fetch_add(1, Ordering::Relaxed);
        }
        out.push((f.list, f.step));
    }
    (Carded(out), slots)
}

/// Points each of `slots` ([`fills_on_card`]) at its host copy. (A heap that
/// is gone: nothing can read the slot.)
pub(super) fn write_card_slots(slots: &[CardSlot]) {
    for (heap, index, buffer, gpu, len) in slots {
        crate::descriptor::constant_slot(*heap, *index, buffer, *gpu, *len, true);
    }
}

/// For the frame-rate line ([`fill_card`]).
pub(super) fn fill_card_log(frames: f64) {
    if !fill_card() {
        return;
    }
    let n: Vec<f64> = FILLS.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    tracing::info!(
        "fills of upload memory that read a copy at its place kept out of title memory by flights, per frame \
         (VICTORY_PLACED_FILL_CARD, VICTORY_PLACED_FILL_MULTI {}): {:.2} read on the card out of the copy's host copy instead of \
         waiting ({:.2} of them out of several copies), {:.3} submissions kept from waiting by them; fills that still held a \
         submission up: {:.2} without a descriptor slot of their own, {:.2} where a constant view cannot show the host copy, {:.2} \
         with a copy behind them that writes their bytes (VICTORY_PLACED_ORDER=1 lets the steps on the card take those), {:.2} \
         of several copies ahead of them (VICTORY_PLACED_FILL_MULTI=1), {:.2} that read bytes no copy ahead of them writes, \
         {:.2} of copies into two host copies, {:.2} with another writer of their bytes in the submission, {:.2} that read no \
         copy at its place kept out (flights write what they read themselves); waits for flights a submission reads from: \
         {:.3} waits, {:.2} ms, of them held up by a fill flights write {:.3} waits, {:.2} ms",
        if fill_multi() { "on" } else { "off" },
        n[0],
        n[8],
        n[10],
        n[1],
        n[2],
        n[3],
        n[4],
        n[5],
        n[6],
        n[7],
        n[9],
        n[11],
        n[12] / 1e3,
        n[13],
        n[14] / 1e3,
    );
}

/// Whether a copy waits for flights before its submission is prepared: not;
/// yes, as it takes a source on the CPU that they may write; or only if
/// another step of the submission reads its destination on the CPU.
pub(super) enum Waits {
    No,
    ForReaders,
    Yes,
}

/// Whether a step of `runs` reads on the CPU what one of their copies at its
/// place, ahead of it, waits for its readers ([`Waits::ForReaders`]) with. (A
/// reader ahead of the copy wants what was there before it, and the steps are
/// done in this order: `VICTORY_PLACED_READERS=0` counts those as well, as
/// before.) `carded`: fills the card reads instead ([`carded_now`],
/// `VICTORY_PLACED_FILL_CARD`), no readers (empty without the switch).
pub(super) fn read_by(runs: &[&HostList], written: &[(usize, usize)], carded: &[(usize, usize)]) -> bool {
    static ALL: OnceLock<bool> = OnceLock::new();
    let all = *ALL.get_or_init(|| std::env::var_os("VICTORY_PLACED_READERS").is_some_and(|v| v == "0"));
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    let waits = |p: &Placed| matches!(p.waits(written), Waits::ForReaders);
    if all {
        for list in runs {
            let steps = &list.deferred().copies;
            let placed = steps.iter().filter_map(|s| if let Step::Placed(p) = s { Some(p) } else { None });
            let placed: Vec<_> = placed.filter(|p| waits(p)).map(|p| (p.dst, p.dst + p.len)).collect();
            join_ranges(&mut ranges, placed);
        }
    }
    // (`VICTORY_PLACED_FEEDS`: a fill fed by a copy ahead reads its bytes.)
    let mut feeds = feeds_on().then(Feeds::<()>::default);
    runs.iter().any(|list| {
        let at = std::ptr::from_ref::<HostList>(list) as usize;
        list.deferred().copies.iter().enumerate().any(|(i, step)| {
            let fed = feeds.as_mut().is_some_and(|f| f.step(step, written));
            // What reads, by kind ([`READERS`]).
            let (read, kind) = match step {
                Step::Placed(p) => {
                    let read = p.from.is_some() && touches(&ranges, p.src, p.src + p.len);
                    if !all && waits(p) {
                        join_ranges(&mut ranges, [(p.dst, p.dst + p.len)]);
                    }
                    (read, 0)
                }
                _ if ranges.is_empty() => (false, 0),
                &Step::Copy(_, src, len) => (touches(&ranges, src, src + len), 1),
                &Step::Fill(_, src, len, _) => {
                    let read = touches(&ranges, src, src + len);
                    if fed {
                        fed_held(read);
                    }
                    // (`VICTORY_PLACED_FILL_CARD`: read on the card.)
                    let carded = read && !carded.is_empty() && carded.contains(&(at, i));
                    (read && !fed && !carded, 2)
                }
                Step::Texture(staging) => {
                    let (at, len) = staging.memory();
                    (touches(&ranges, at, at + len), 3)
                }
                Step::Host(_, (from, to)) => (touches(&ranges, *from, *to), 4),
                _ => (false, 0),
            };
            #[cfg(feature = "diagnostics")]
            if read {
                READERS[kind].fetch_add(1, Ordering::Relaxed);
            }
            let _ = kind;
            read
        })
    })
}

/// Diagnostics: the steps found reading what a copy at its place writes
/// ([`read_by`]) since the last frame line: another such copy, a buffer copy,
/// a fill, a texture, a step of ours.
#[cfg(feature = "diagnostics")]
pub(super) static READERS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Everything recorded so far is done, and seen, before what follows.
///
/// # Safety
/// An open list.
pub(super) unsafe fn wait_for_all(host: &Host, list: &ID3D12GraphicsCommandList) {
    // SAFETY: the caller's.
    unsafe { wait_scoped(host, list, (narrow::ALL, narrow::ALL)) };
}

#[path = "place_narrow.rs"]
mod narrow;

/// Around a copy at its place: [`wait_for_all`], or with
/// `VICTORY_PLACE_NARROW=1` the scopes `sides` (before, after) of [`narrow`].
///
/// # Safety
/// An open list.
unsafe fn wait_narrow(host: &Host, list: &ID3D12GraphicsCommandList, sides: fn() -> (narrow::Scope, narrow::Scope)) {
    let on = narrow::on();
    let sides = if on { sides() } else { (narrow::ALL, narrow::ALL) };
    // SAFETY: the caller's.
    let enhanced = unsafe { wait_scoped(host, list, sides) };
    narrow::counted(on && enhanced, !enhanced);
}

/// A global barrier with sides (before, after) (`true`), or the legacy
/// aliasing and UAV pair without enhanced barriers (`false`).
///
/// # Safety
/// An open list.
unsafe fn wait_scoped(host: &Host, list: &ID3D12GraphicsCommandList, (before, after): (narrow::Scope, narrow::Scope)) -> bool {
    static ENHANCED: OnceLock<bool> = OnceLock::new();
    let enhanced = *ENHANCED.get_or_init(|| {
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        // SAFETY: a feature structure of its size.
        let known = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS12,
                (&raw mut o).cast(),
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
            )
        };
        known.is_ok() && o.EnhancedBarriersSupported.as_bool()
    });
    // SAFETY: the caller's.
    unsafe {
        if enhanced && let Ok(list) = list.cast::<ID3D12GraphicsCommandList7>() {
            let all = [D3D12_GLOBAL_BARRIER {
                SyncBefore: before.0,
                SyncAfter: after.0,
                AccessBefore: before.1,
                AccessAfter: after.1,
            }];
            list.Barrier(&[D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_GLOBAL,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pGlobalBarriers: all.as_ptr(),
                },
            }]);
            return true;
        }
        let alias = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                    pResourceBefore: std::mem::ManuallyDrop::new(None),
                    pResourceAfter: std::mem::ManuallyDrop::new(None),
                }),
            },
        };
        let uav = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(None),
                }),
            },
        };
        list.ResourceBarrier(&[alias, uav]);
    }
    false
}

/// Whether copies at their place hand their buffers back to common
/// (`VICTORY_PLACE_COMMON=0`: not, as before). A copy promotes its
/// destination to COPY_DEST, a write state that holds to the end of the
/// ExecuteCommandLists call, so a root view later in the list and the card
/// compare list sent with the runs could not promote it again (D3D12 debug
/// layer id 538). From TaynanGT/Vice-Tay 6ca29bc1b8 (Belobug#425,
/// MamaLeVrai) = ProjectLeonida/mandy 71282aca79.
fn back_to_common() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PLACE_COMMON").is_none_or(|v| v != "0"))
}

/// After a copy at its place: its destination back to common (see
/// [`back_to_common`]), then [`wait_narrow`].
///
/// # Safety
/// An open list; a live buffer the copy just wrote.
unsafe fn dest_back_to_common(host: &Host, list: &ID3D12GraphicsCommandList, buffer: &ID3D12Resource) {
    // SAFETY: the caller's.
    unsafe {
        if back_to_common() {
            list.ResourceBarrier(&[transition(buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)]);
        }
        wait_narrow(host, list, narrow::after_copy);
    }
}

/// The host copy of `[src, src + len)` if shaders write it: what it holds at
/// a place in a list is not what title memory holds at submission.
fn shaders_own(src: usize, len: usize) -> Option<std::sync::Arc<Shadow>> {
    crate::shadow::peek(src as u64, len as u64)
        .filter(|s| owned(s.written(), s.in_place(), s.stores_kept(), by_address_sources()))
}

/// From trustno1-coder/VIctory-NVIDIA 1788f1117. `VICTORY_BVH_SIZE_COPY=1`
/// (off unless asked for): a source that shaders store in by address without
/// declaring it (the ray-tracing structure builder's compacted sizes, which
/// the title copies from where the builder put them to its own structures in
/// the same list) is copied out of its host copy on the card at the copy's
/// place, as a declared one is. Off, such a source counts as the title's
/// CPU's, and the copy takes the bytes title memory has at submission: the
/// sizes from before the builder stored them.
///
/// eikkapine/victory-amd 484955d76b turns this on with the builder. Here
/// compacted sizes are answered at the builder's call instead
/// (`VICTORY_BVH_SIZE_ANSWER`, on with the builder, `crate::dxr_sizes`): the
/// slot holds the builder's maximum at submission and the builder's later
/// store is kept out of title memory, so a copy at submission is already
/// right. Taking the source from the card at the copy's place would bring
/// back the builder's own store, which that design keeps out (it lands
/// frames late, maybe another structure's). So this is the fallback for
/// `VICTORY_BVH_SIZE_ANSWER=0` only: with answers on it stays off.
pub(crate) fn by_address_sources() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var_os("VICTORY_BVH_SIZE_COPY").is_some_and(|v| v == "1");
        let on = size_copy_on(asked, crate::dxr_sizes::answers());
        if asked && !on {
            tracing::warn!(
                "VICTORY_BVH_SIZE_COPY=1 is left off: compacted sizes are answered at the builder's call (VICTORY_BVH_SIZE_ANSWER=0 to use it)"
            );
        }
        on
    })
}

/// [`by_address_sources`] of the switch and whether sizes are answered.
/// From eikkapine/victory-amd 484955d76b (one owner of the size slots).
fn size_copy_on(asked: bool, answers: bool) -> bool {
    asked && !answers
}

/// With [`by_address_sources`]: small copies that could not be placed, put
/// behind their list (`late`) or left at submission; a "bvh size copy" line
/// now and then. From eikkapine/victory-amd 484955d76b.
fn size_copy_counted(late: bool) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    let n = COUNTS[usize::from(late)].fetch_add(1, Relaxed) + 1;
    if late && (n.is_power_of_two() || n.is_multiple_of(5000)) {
        tracing::info!(
            "bvh size copy: {n} small copies out of the builder's sizes done behind their list, {} other small copies left at submission",
            COUNTS[0].load(Relaxed)
        );
    }
}

/// Whether a source's host copy is the shaders' ([`shaders_own`]): written by
/// declared shader writes, or (`by_address`, [`by_address_sources`]) stored in
/// by address; never one that is title memory itself. Pure, for testing.
fn owned(written: bool, in_place: bool, stores_kept: bool, by_address: bool) -> bool {
    !in_place && (written || (by_address && stores_kept))
}

/// With [`by_address_sources`]: a copy of at most this many bytes out of a
/// buffer the builder stores in by address, into memory without a host copy,
/// goes behind the list ([`late_size_copy`]).
const LATE_MOST: usize = 64;

/// `VICTORY_BVH_SIZE_COPY=1`: whether a copy that cannot be placed is one of
/// the builder's sizes into memory the card does not hold (the title's own
/// objects, which its CPU reads): then it is done when the list has run, as a
/// bottom-of-pipe write, from title memory, which by then has what the card
/// stored. Otherwise it stays at submission.
pub(crate) fn late_size_copy(dst: usize, src: usize, len: usize) -> bool {
    if !by_address_sources()
        || len > LATE_MOST
        || crate::shadow::peek(dst as u64, len as u64).is_some_and(|s| !s.in_place())
    {
        return false;
    }
    let late = match crate::shadow::peek(src as u64, len as u64) {
        // (A size the builder stored there comes back with the landing of its
        // list: `crate::memory::small` declares it.)
        None => crate::memory::in_size_pages(src as u64, len as u64),
        Some(s) => owned(s.written(), s.in_place(), s.stores_kept(), true),
    };
    size_copy_counted(late);
    late
}

impl HostList {
    /// Copies `len` bytes of title memory at `src` to `dst`, at this place of
    /// the list (see the file). `false` if it is to be done at submission.
    pub(crate) fn place_copy(&self, dst: usize, src: usize, len: usize) -> bool {
        if !on() {
            return false;
        }
        let Some(host) = host() else {
            return false;
        };
        let Some(to) = crate::shadow::peek(dst as u64, len as u64).filter(|s| !s.in_place()) else {
            return false;
        };
        let own = shaders_own(src, len);
        let scratch = match &own {
            Some(_) => None,
            None if len <= MOST => match self.scratch_at(len as u64) {
                Some(scratch) => Some(scratch),
                None => return false,
            },
            None => return false,
        };
        let at = to.offset(dst as u64);
        // What the title's CPU wrote around and under it so far goes first.
        to.used_as(crate::volume::COPY);
        to.refresh(self, dst as u64, len as u64);
        // SAFETY (both): an open list; live buffers (the list holds the
        // copies and its scratch memory), ranges inside them.
        unsafe { wait_narrow(host, &self.list, narrow::before_copy) };
        match (&own, &scratch) {
            (Some(from), _) => {
                from.used_as(crate::volume::COPY);
                from.refresh(self, src as u64, len as u64);
                let offset = from.offset(src as u64);
                if from.buffer.as_raw() == to.buffer.as_raw() {
                    let Some(between) = self.between(host, len as u64) else {
                        return false;
                    };
                    unsafe {
                        self.list.CopyBufferRegion(&between, 0, &from.buffer, offset, len as u64);
                        if back_to_common() {
                            // The host copy was promoted to a copy's source: back to
                            // common, so it can be promoted to the destination below.
                            self.list.ResourceBarrier(&[
                                transition(&between, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE),
                                transition(&from.buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON),
                            ]);
                        } else {
                            self.list.ResourceBarrier(&[transition(&between, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                        }
                        wait_narrow(host, &self.list, narrow::copy_to_copy);
                        self.list.CopyBufferRegion(&to.buffer, at, &between, 0, len as u64);
                    }
                } else {
                    unsafe { self.list.CopyBufferRegion(&to.buffer, at, &from.buffer, offset, len as u64) };
                }
                STATS[2].fetch_add(1, Ordering::Relaxed);
            }
            (None, Some((from, offset, _))) => unsafe {
                self.list.CopyBufferRegion(&to.buffer, at, from, *offset, len as u64);
            },
            (None, None) => return false,
        }
        // SAFETY: an open list; the buffer the copy just wrote.
        unsafe { dest_back_to_common(host, &self.list, &to.buffer) };
        STATS[0].fetch_add(1, Ordering::Relaxed);
        STATS[1].fetch_add(len as u64, Ordering::Relaxed);
        to.gpu_writes(self, dst as u64, len as u64);
        let mut deferred = self.deferred();
        deferred.copies.push(Step::Placed(Placed {
            dst,
            src,
            len,
            shadow: to,
            from: scratch.map(|s| s.2 as usize),
        }));
        deferred.title_written_at(dst, len);
        self.changed_something();
        true
    }

    /// For a copy of `[src, src + len)` into a texture: a buffer (readable by
    /// copies) that holds what shaders wrote there, at this place of the list.
    /// `None` where shaders do not write it.
    pub(crate) fn place_source(&self, src: usize, len: usize) -> Option<ID3D12Resource> {
        if !on() {
            return None;
        }
        let host = host()?;
        let from = shaders_own(src, len)?;
        let between = self.between(host, len as u64)?;
        from.used_as(crate::volume::COPY);
        from.refresh(self, src as u64, len as u64);
        STATS[3].fetch_add(1, Ordering::Relaxed);
        // SAFETY: an open list; live buffers, ranges inside them.
        unsafe {
            wait_narrow(host, &self.list, narrow::before_copy);
            self.list.CopyBufferRegion(&between, 0, &from.buffer, from.offset(src as u64), len as u64);
            self.list.ResourceBarrier(&[transition(&between, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            wait_narrow(host, &self.list, narrow::after_copy);
        }
        Some(between)
    }

    /// A buffer on the card for this recording alone.
    fn between(&self, host: &Host, len: u64) -> Option<ID3D12Resource> {
        let buffer = host.uav_buffer(len.next_multiple_of(1 << 16))?;
        name(&buffer, || "bytes between copies".into());
        self.keep(&buffer);
        Some(buffer)
    }
}

#[cfg(test)]
mod tests {
    /// What feeds a fill: all its bytes in one copy's destination, until a
    /// write there or near it ([`super::Feeds`]).
    #[test]
    fn feeds_end_where_title_memory_is_written() {
        let mut f = super::Feeds::<Vec<u8>>::default();
        assert!(f.fed(1000, 10).is_none());
        f.put(1000, 500, (0..500).map(|i| i as u8).collect());
        let pieces = f.fed(1100, 100).unwrap();
        assert_eq!(pieces.len(), 1);
        let (at, to, from, bytes) = pieces[0];
        assert_eq!((at, to, from, bytes[at - from]), (1100, 1200, 1000, 100));
        assert!(f.fed(1000, 500).is_some());
        // Not all of it there, or nothing.
        assert!(f.fed(900, 200).is_none());
        assert!(f.fed(1400, 101).is_none());
        assert!(f.fed(1200, 0).is_none());
        // Written elsewhere: still fed; written there, at one byte: not.
        f.wrote(1500, 100);
        f.wrote(0, 1000);
        assert!(f.fed(1100, 100).is_some());
        f.wrote(1499, 1);
        assert!(f.fed(1100, 100).is_none());
        // A later copy over part of an earlier: the later alone feeds.
        f.put(1000, 100, vec![1; 100]);
        f.wrote(1050, 100);
        f.put(1050, 100, vec![2; 100]);
        assert!(f.fed(1000, 10).is_none());
        assert_eq!(f.fed(1060, 10).unwrap()[0].3[0], 2);
        // Side by side: fed by both, in order.
        f.put(1150, 50, vec![3; 50]);
        let pieces = f.fed(1100, 80).unwrap();
        assert_eq!(pieces.iter().map(|p| (p.0, p.1, p.2)).collect::<Vec<_>>(), [(1100, 1150, 1050), (1150, 1180, 1150)]);
        // A gap between: not.
        f.put(1300, 50, vec![4; 50]);
        assert!(f.fed(1180, 150).is_none());
        f.clear();
        assert!(f.fed(1060, 10).is_none());
    }

    /// The look ahead: a source a copy so far wrote feeds nothing.
    #[test]
    fn sources_copied_ahead_are_seen() {
        let mut f = super::Feeds::<()>::default();
        assert!(!f.source_copied(100, 10));
        f.copied_into(105, 1);
        assert!(f.source_copied(100, 10));
        assert!(!f.source_copied(106, 10));
        assert!(!f.source_copied(90, 15));
        f.copied = None;
        assert!(f.source_copied(5000, 1));
        f.clear();
        assert!(!f.source_copied(5000, 1));
    }

    // `VICTORY_PLACED_FILL_CARD` (from vi-rdna4/VIctory-9070XT 7b47335, its
    // tests adapted: a declared shader write is weighed by where it stands).
    use super::{Seen, Stays, fill_from, fits};

    fn placed(dst: usize, len: usize, kept: bool) -> Seen {
        Seen::Placed { dst, len, shadow: 7, kept }
    }

    /// A copy at its place, kept out of title memory, into the host copy
    /// `shadow`.
    fn placed_in(shadow: usize, dst: usize, len: usize) -> Seen {
        Seen::Placed { dst, len, shadow, kept: true }
    }

    fn fill(src: usize, len: usize) -> Seen {
        Seen::Fill { src, len, slot: true }
    }

    fn shader(at: usize, len: usize) -> Seen {
        Seen::Shader { at, len }
    }

    /// Without `VICTORY_PLACED_FILL_MULTI` and with it.
    fn both(seen: &[Seen], i: usize) -> [Result<Option<(usize, usize)>, Stays>; 2] {
        [fill_from(seen, i, false), fill_from(seen, i, true)]
    }

    /// The ring of constants: some hundred bytes copied at their place into a
    /// buffer of their own, and a constant buffer of a table filled from that
    /// buffer behind the copy.
    #[test]
    fn a_fill_behind_the_copy_it_reads_is_left_to_the_card() {
        let own = shader(0x1000, 0x230);
        let seen = [Seen::Other, own, placed(0x1000, 0x230, true), Seen::Other, fill(0x1000, 0x230), fill(0x9000, 64)];
        assert_eq!(both(&seen, 4), [Ok(Some((2, 1))); 2]);
        // Its own declaration in pieces, or none (declared once before).
        let seen = [shader(0x1000, 0x100), shader(0x1100, 0x130), placed(0x1000, 0x230, true), fill(0x1000, 0x230)];
        assert_eq!(both(&seen, 3), [Ok(Some((2, 1))); 2]);
        let seen = [shader(0x1000, 0x230), Seen::Other, Seen::Other, placed(0x1000, 0x230, true), fill(0x1000, 0x230)];
        assert_eq!(both(&seen, 4), [Ok(Some((3, 1))); 2]);
        // A part of the copy, and several fills of it.
        let seen = [placed(0x1000, 0x230, true), fill(0x1100, 0x130), fill(0x1000, 1), fill(0x1000, 0x230)];
        for i in [1, 2, 3] {
            assert_eq!(both(&seen, i), [Ok(Some((0, 1))); 2], "{i}");
        }
        // Each of its own copy.
        let seen = [placed(0x1000, 0x100, true), placed(0x1100, 0x100, true), fill(0x1100, 0x100), fill(0x1000, 0x100)];
        assert_eq!(both(&seen, 2), [Ok(Some((1, 1))); 2]);
        assert_eq!(both(&seen, 3), [Ok(Some((0, 1))); 2]);
    }

    /// What reads no copy that flights keep out of title memory is done as
    /// ever, and nothing but a fill is looked at.
    #[test]
    fn a_fill_that_reads_no_kept_copy_is_the_cpus() {
        let seen = [placed(0x1000, 0x230, false), fill(0x1000, 0x230), placed(0x2000, 0x100, true), fill(0x2100, 64), fill(0x1ff0, 16)];
        for i in [1, 3, 4, 0, 2, 9] {
            assert_eq!(both(&seen, i), [Ok(None); 2], "{i}");
        }
        assert_eq!(both(&[placed(0x1000, 0x230, true), fill(0x1000, 0)], 1), [Ok(None); 2]);
    }

    /// One copy: bytes that are not all its own, a copy behind the fill, and
    /// anything else that writes them after the copy: the wait, as before.
    #[test]
    fn a_fill_whose_bytes_something_else_writes_waits() {
        let kept = placed(0x1000, 0x230, true);
        let stays = |seen: &[Seen], i: usize, why: Stays| assert_eq!(both(seen, i), [Err(why); 2], "{seen:?}");
        // Ahead of the copy: it reads what was there before it.
        stays(&[fill(0x1000, 0x230), kept], 0, Stays::Behind);
        // Past the copy's end, before its beginning.
        stays(&[kept, fill(0x1000, 0x231)], 1, Stays::Partly);
        stays(&[kept, fill(0xfff, 2)], 1, Stays::Partly);
        // Another copy into the same bytes behind it.
        stays(&[kept, fill(0x1000, 0x230), placed(0x1200, 0x100, true)], 1, Stays::Behind);
        // A copy done in title memory, wherever it stands; a step that runs.
        stays(&[kept, Seen::Copy { dst: 0x1220, len: 0x100 }, fill(0x1000, 0x230)], 2, Stays::Other);
        stays(&[kept, fill(0x1000, 0x230), Seen::Copy { dst: 0x800, len: 0x801 }], 1, Stays::Other);
        stays(&[Seen::Copy { dst: 0x1000, len: 4 }, kept, fill(0x1000, 0x230)], 2, Stays::Other);
        stays(&[kept, fill(0x1000, 0x230), Seen::Run], 1, Stays::Other);
        // Shaders of the submission write the bytes after the copy: ahead of
        // the fill or behind it.
        stays(&[kept, shader(0x1000, 0x230), fill(0x1000, 0x230)], 2, Stays::Other);
        stays(&[kept, shader(0x1200, 1), fill(0x1000, 0x230)], 2, Stays::Other);
        stays(&[kept, fill(0x1000, 0x230), shader(0x1000, 0x240)], 1, Stays::Other);
        // Ahead of the copy but past what it writes again.
        stays(&[shader(0x1000, 0x240), kept, fill(0x1000, 0x231)], 2, Stays::Other);
        // Apart from the fill's bytes none of that is in the way.
        let seen = [kept, Seen::Copy { dst: 0x1230, len: 0x100 }, placed(0x800, 0x800, true), shader(0x1230, 8), fill(0x1000, 0x230)];
        assert_eq!(both(&seen, 4), [Ok(Some((0, 1))); 2]);
    }

    /// Several copies ahead of the fill that write all of its bytes between
    /// them, into one host copy: the wait without the second switch, the
    /// card with it.
    #[test]
    fn a_fill_of_several_copies_ahead_is_left_to_the_card_with_the_second_switch() {
        let several = |seen: &[Seen], i: usize, last: usize, n: usize| {
            assert_eq!(both(seen, i), [Err(Stays::Several), Ok(Some((last, n)))], "{seen:?}");
        };
        let (a, b) = (placed(0x1000, 0x100, true), placed(0x1100, 0x100, true));
        several(&[a, b, fill(0x1000, 0x200)], 2, 1, 2);
        several(&[b, Seen::Other, a, fill(0x1080, 0x100)], 3, 2, 2);
        several(&[placed(0x1000, 0x180, true), Seen::Other, placed(0x1100, 0x130, true), fill(0x1040, 0x1c0)], 3, 2, 2);
        let kept = placed(0x1000, 0x230, true);
        several(&[kept, kept, fill(0x1000, 0x230)], 2, 1, 2);
        several(&[kept, kept, kept, fill(0x1010, 0x20)], 3, 2, 3);
        several(&[placed(0x1000, 0x10, false), kept, fill(0x1000, 0x230)], 2, 1, 2);
        several(&[kept, placed(0x1000, 0x10, false), fill(0x1000, 0x230)], 2, 1, 2);
        // Their own declared writes, each right ahead of its copy.
        several(&[shader(0x1000, 0x100), a, shader(0x1100, 0x100), b, fill(0x1000, 0x200)], 4, 3, 2);
        // A write between them that the second copy writes again, or not.
        several(&[a, shader(0x1100, 0x80), b, fill(0x1000, 0x200)], 3, 2, 2);
        assert_eq!(both(&[a, shader(0x1080, 0x100), b, fill(0x1000, 0x200)], 3), [Err(Stays::Other); 2]);
        // A buffer used twice: the second fill reads the second copy on the
        // card; the first waits, a copy behind it writes its bytes.
        let seen = [kept, fill(0x1000, 0x230), kept, fill(0x1000, 0x230)];
        assert_eq!(both(&seen, 1), [Err(Stays::Behind); 2]);
        several(&seen, 3, 2, 2);
    }

    #[test]
    fn a_fill_of_several_copies_waits_where_the_card_would_not_read_the_same() {
        let (a, b) = (placed(0x1000, 0x100, true), placed(0x1100, 0x100, true));
        let stays = |seen: &[Seen], i: usize, why: Stays| assert_eq!(both(seen, i), [Err(why); 2], "{seen:?}");
        stays(&[placed(0x1000, 0xd0, true), placed(0x1100, 0xd0, true), fill(0x1000, 0x1d0)], 2, Stays::Partly);
        stays(&[a, b, fill(0x1000, 0x201)], 2, Stays::Partly);
        stays(&[a, b, fill(0xfff, 0x200)], 2, Stays::Partly);
        stays(&[placed_in(7, 0x1000, 0x100), placed_in(8, 0x1100, 0x100), fill(0x1000, 0x200)], 2, Stays::Copies);
        stays(&[a, fill(0x1000, 0x200), b], 1, Stays::Behind);
        stays(&[a, b, Seen::Copy { dst: 0x11f0, len: 0x20 }, fill(0x1000, 0x200)], 3, Stays::Other);
        stays(&[a, b, fill(0x1000, 0x200), Seen::Run], 2, Stays::Other);
        stays(&[a, b, shader(0x1000, 0x200), fill(0x1000, 0x200)], 3, Stays::Other);
        stays(&[a, b, Seen::Fill { src: 0x1000, len: 0x200, slot: false }], 2, Stays::NoSlot);
    }

    /// The answer does not depend on which copies are kept out, as long as
    /// one is.
    #[test]
    fn which_copies_are_kept_out_does_not_change_what_the_card_reads() {
        let seen = |kept: [bool; 2]| [placed(0x1000, 0x100, kept[0]), placed(0x1100, 0x100, kept[1]), fill(0x1000, 0x200)];
        for kept in [[true, true], [true, false], [false, true]] {
            assert_eq!(fill_from(&seen(kept), 2, true), Ok(Some((1, 2))), "{kept:?}");
        }
        assert_eq!(both(&seen([false, false]), 2), [Ok(None); 2]);
        assert_eq!(both(&[placed(0x1000, 0x200, true), fill(0x1000, 0x200)], 1), [Ok(Some((0, 1))); 2]);
        assert_eq!(both(&[placed(0x1000, 0x200, false), fill(0x1000, 0x200)], 1), [Ok(None); 2]);
    }

    #[test]
    fn a_fill_without_a_slot_waits() {
        let bare = Seen::Fill { src: 0x1000, len: 0x230, slot: false };
        assert_eq!(both(&[placed(0x1000, 0x230, true), bare], 1), [Err(Stays::NoSlot); 2]);
        assert_eq!(both(&[bare, placed(0x1000, 0x230, true)], 0), [Err(Stays::Behind); 2]);
        assert_eq!(both(&[placed(0x1000, 0x230, false), bare], 1), [Ok(None); 2]);
    }

    #[test]
    fn every_reason_to_wait_has_its_own_counter() {
        let all = [Stays::NoSlot, Stays::Place, Stays::Behind, Stays::Several, Stays::Partly, Stays::Copies, Stays::Other];
        let places: Vec<usize> = all.iter().map(|why| why.place()).collect();
        assert_eq!(places, (1..=7).collect::<Vec<usize>>());
        assert_eq!(super::FILLS.len(), 15);
    }

    /// A constant view begins at a multiple of 256 bytes and is of one.
    #[test]
    fn a_constant_view_shows_the_host_copy_only_where_it_fits() {
        for len in [0xd0, 0x120, 0x230] {
            assert!(fits(0x7_0000, len, 1 << 16));
        }
        assert!(fits(0x7_0100, 0x100, 0x100));
        assert!(!fits(0x7_0100, 0x101, 0x100));
        assert!(!fits(0x7_0010, 0x40, 1 << 16));
        assert!(!fits(0x7_0000, 0, 1 << 16));
        assert!(fits(0x7_0000, 64 << 10, 1 << 16));
        assert!(!fits(0x7_0000, (64 << 10) + 1, 1 << 20));
    }

    #[test]
    fn by_address_sources_are_the_shaders_only_when_asked() {
        // (written, in place, stores kept, switch)
        assert!(super::owned(true, false, false, false));
        assert!(!super::owned(true, true, false, false));
        assert!(!super::owned(false, false, true, false));
        assert!(super::owned(false, false, true, true));
        assert!(!super::owned(false, true, true, true));
        assert!(!super::owned(false, false, false, true));
    }

    #[test]
    fn size_copies_yield_to_answered_sizes() {
        // (asked, sizes answered)
        assert!(super::size_copy_on(true, false));
        assert!(!super::size_copy_on(true, true));
        assert!(!super::size_copy_on(false, false));
    }

    /// What copies with two sides cost to make (ignored: a measurement for
    /// `VICTORY_CARD_ALL`): buffers of 64 KiB on the card and in the PC's
    /// memory.
    #[test]
    #[ignore]
    fn small_buffers_cost() {
        let Some(host) = super::host() else {
            return;
        };
        const N: usize = 1000;
        let used = || host.video_memory().map_or(0, |m| m[1] >> 20);
        let before = used();
        let t = std::time::Instant::now();
        let card: Vec<_> = (0..N).map(|_| host.uav_buffer(1 << 16)).collect();
        let card_us = t.elapsed().as_micros() as f64 / N as f64;
        let after = used();
        let t = std::time::Instant::now();
        let pc: Vec<_> = (0..N).map(|_| host.shared_buffer(1 << 16)).collect();
        let pc_us = t.elapsed().as_micros() as f64 / N as f64;
        println!(
            "{N} buffers of 64 KiB: on the card {card_us:.0} us each, {} MB of its memory; in the PC's memory {pc_us:.0} us each",
            after.saturating_sub(before)
        );
        drop((card, pc));
    }
}
