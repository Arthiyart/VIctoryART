//! The frame limit's wait for the frame before, by ranges
//! (`VICTORY_FRAMES_IN_FLIGHT_RANGES=1`, `=2` or `=3`; off unless set; only
//! with `VICTORY_FRAMES_IN_FLIGHT`, the relay and stage 3).
//!
//! With one frame unfinished the first submission of a frame waits, at the
//! top of [`super::Host::submit`], until the present of the frame before has
//! landed (`FINISHED >= through`): the card's tail of that frame and its
//! landings, ~10 ms a frame of the submitting thread at stage 3 while the
//! card is 31-36 ms busy and the thread 34 ms preparing. What that wait
//! gives, beyond what every submission sent ahead already has at stage 3:
//!
//! - title memory read while preparing (refreshes, the title's buffer copies
//!   done on the CPU, fills of upload memory, textures, copies at their
//!   place, steps of ours) holds everything the frame before wrote back: no
//!   refresh takes title bytes older than a landing still to come (they would
//!   go up over what the card wrote), no copy reads them, no copy into title
//!   memory is overwritten by an older landing;
//! - no refresh of the next frame stores into a copy with one side that a
//!   flight of the frame before still reads (`flightreads`, ff4).
//!
//! What this does instead: the submission is let through as soon as nothing
//! still in the air or being landed writes back into title memory it reads or
//! writes while preparing, per range, and else only until the flights that
//! do have landed. What "in the air writes back" takes: every flight's
//! declared ranges and texture read-backs, buffer read-backs, copies done on
//! the card, bottom-of-pipe writes (those in the line and those in hand), and
//! what the flights being landed write. What the submission touches: every
//! refresh's range, both sides of the title's buffer copies, fills' and
//! textures' memory, copies at their place (both sides), host steps' reads;
//! and the same 64 KiB pages at the other addresses the title shows them at
//! (a landing through one address writes what a refresh through another
//! takes). A submission with a step of ours that may write title memory
//! anywhere (`Step::Run`) waits as before; so does any while
//! `VICTORY_LAZY_COMPARE_MB` (sweeps land undeclared pieces), the title's big
//! buffers in place under the relay, or a landing whose writes are not known
//! (`VICTORY_CARD_STEPS=0`) is on.
//!
//! `=2`: a refresh under a range in the air is let go where that range is
//! written through the same host copy (shader writes declared on it, or
//! what is being landed of them): the refresh leaves ranges shaders are
//! writing alone and takes, after the submission's asking, only what the
//! title wrote since the copy was last taken, put in beside the flight's
//! writes or waited for (`stale_under_flights`, `Shadow::merge_under_writes`,
//! as for every submission sent ahead within a frame at stage 3); pages a
//! landing put in through another address are left alone
//! (`VICTORY_ALIAS_LANDINGS`, needed for `=2` and `=3`: without it they are
//! `=1`). Where the range is written through another copy of the same
//! title memory, the refresh would take what the last landing left (a
//! culling pass's list of the frame before under this frame's meshes: a
//! stretched mesh): it is let go only where `VICTORY_CROSS_CARD` takes the
//! writer's bytes into the reader on the card behind the flights
//! ([`super::cross::why_not`] says 0, within [`super::cross::MOST`] bytes),
//! and held otherwise; so are refreshes under read-backs, copies done on
//! the card, bottom-of-pipe writes and their pages at other addresses.
//! `=3`: as `=2`, without the copies on the card (only the same copy is
//! left to the asking).
//!
//! Measured with `=1`: every frame was held by refreshes meeting ~710
//! ranges in the air, 0 ms gained. The first `=2` (every refresh let go,
//! another copy's or not, and their pages elsewhere too) gained 8.1 ms a
//! frame and stretched meshes.
//!
//! What else letting a frame go early asks, beyond the ranges (each was
//! given by the wait before, and is kept here):
//!
//! - one frame ahead at most: a submission is looked at by ranges only
//!   while the frame it would wait for is the last one presented; with an
//!   older frame still unlanded it waits as before (the title's own buffers
//!   for frame N + 2 are frame N's);
//! - what our steps store at once into memory the card reads at once (title
//!   memory in place, `VICTORY_PORT_CONSTANTS`; textures' staging buffers)
//!   waits for the card to have run the frame before
//!   ([`super::frameholds`]: its "frames overlap" counts this switch now);
//!   the refreshes of copies with one side likewise ([`super::flightreads`],
//!   which this switch needs: off without it or without stage 3);
//! - the title's frame N + 2 begins once the card has run frame N
//!   (`frameholds::frame_begins`, as `VICTORY_SAFE_FRAME_CLOCK=1`);
//! - the next frame's lists reach the card only once the landing has read
//!   what the frame before wrote (`VICTORY_SAFE_LAND_READ=1`: a wait on the
//!   queue, none on the CPU; skinned vertices, cloth and the ray tracing
//!   builds' inputs are written again every frame); without the relay's
//!   fetches on a queue of their own (`VICTORY_RELAY_COPY`) the submission
//!   waits as before;
//! - title memory in place (`VICTORY_INPLACE`) holds as landings not known.
//!
//! The frame stays counted as unfinished: the next submission looks again
//! with its own ranges, until the frame has landed. Fences and
//! bottom-of-pipe values still reach the title only when the flights before
//! them have landed, in order, as before.
//!
//! The counter lines break the ranges in the way down by what writes them
//! (declared shader writes, texture read-backs, buffer read-backs, copies
//! done on the card, bottom-of-pipe writes, what is being landed), by size,
//! by what of the submission they meet, and name the ranges in the way most;
//! and count the submissions let go early, held (by why), the refreshes left
//! to their own copy and those taken from another on the card (and bytes).
//!
//! Our own (not a port).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use super::{HostList, Late, Line, Step};
use crate::shadow::Shadow;

/// `VICTORY_FRAMES_IN_FLIGHT_RANGES`: 0 off (unset), 2 or 3 (see the
/// module), any other value 1; only with the frame limit, the relay, the
/// present sent ahead and `VICTORY_FLIGHT_READS`.
fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        let asked = parse_mode(std::env::var("VICTORY_FRAMES_IN_FLIGHT_RANGES").ok().as_deref());
        // (Not `flightreads::on`, which asks this.)
        let backed = super::late_free_present() && super::flightreads::level() > 0;
        let mode = if super::flight_limit::limit().is_some() && super::relay() && backed { asked } else { 0 };
        if asked > 0 && mode == 0 {
            tracing::warn!(
                "VICTORY_FRAMES_IN_FLIGHT_RANGES needs VICTORY_FRAMES_IN_FLIGHT, the relay, VICTORY_LATE_WAIT=3 and VICTORY_FLIGHT_READS: off"
            );
        }
        if mode > 0 {
            tracing::info!(
                mode,
                refreshes = ?refreshes_at(mode),
                "the frame limit lets a submission go before the frame before has landed when nothing in the air writes back what it touches (VICTORY_FRAMES_IN_FLIGHT_RANGES)"
            );
        }
        mode
    })
}

/// The switch's value, before what it needs is looked at.
fn parse_mode(v: Option<&str>) -> u8 {
    match v.map(str::trim) {
        None | Some("0") => 0,
        Some("2") => 2,
        Some("3") => 3,
        Some(_) => 1,
    }
}

/// Whether it is on: see the module.
pub(super) fn on() -> bool {
    mode() > 0
}

/// What a refresh under a range in the air does to the submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Refreshes {
    /// Holds it, whatever writes the range (`=1`).
    Hold,
    /// Left to the asking where the range is written through the same copy,
    /// else held (`=3`).
    Own,
    /// As `Own`, and also let go where the copies on the card take the
    /// writer's bytes into the reader (`=2`).
    Cross,
}

/// [`Refreshes`] at `mode` (see the module).
fn refreshes_at(mode: u8) -> Refreshes {
    match mode {
        2 | 3 if !crate::shadow::alias_landings() => Refreshes::Hold,
        2 => Refreshes::Cross,
        3 => Refreshes::Own,
        _ => Refreshes::Hold,
    }
}

/// Why a submission still waited.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Held {
    /// A step of ours that may write title memory anywhere.
    Run,
    /// Title memory read or written on the CPU (copies, fills, textures,
    /// copies at their place, host steps).
    Read,
    /// The same pages at another address (of a CPU read or of a refresh).
    Alias,
    /// A refresh under shader writes through another copy that the copies
    /// on the card do not take.
    RefreshOther,
    /// A refresh under a read-back, a copy done on the card, a bottom-of-pipe
    /// write or another copy's landing.
    RefreshBack,
    /// A refresh's range, whatever writes it (`=1`).
    Refresh,
    /// What lands is not known well enough (see the module).
    Unknown,
    /// An older frame than the frame before is still unlanded.
    Depth,
    /// The next frame's lists could not wait on the queue for the landing's
    /// reads (`VICTORY_SAFE_LAND_READ`).
    LandRead,
}

impl Held {
    /// How many.
    const N: usize = 9;
    const NAMES: [&str; Held::N] = [
        "a step of ours",
        "a CPU read or copy",
        "another address of the pages",
        "a refresh under another copy's shader writes",
        "a refresh under read-backs, copies on the card or bottom-of-pipe writes",
        "a refresh (=1)",
        "landings not known",
        "an older frame unlanded",
        "no queue wait for the landing's reads",
    ];

    /// Its place in the counts, and which of two holds is told first (the
    /// lower).
    fn place(self) -> usize {
        match self {
            Held::Run => 0,
            Held::Read => 1,
            Held::Alias => 2,
            Held::RefreshOther => 3,
            Held::RefreshBack => 4,
            Held::Refresh => 5,
            Held::Unknown => 6,
            Held::Depth => 7,
            Held::LandRead => 8,
        }
    }
}

/// What of a submission a range in the air meets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Meets {
    Cpu,
    CpuElsewhere,
    Refresh,
    RefreshElsewhere,
}

impl Meets {
    const NAMES: [&str; 4] = ["a CPU read or copy", "its pages elsewhere", "a refresh", "a refresh's pages elsewhere"];

    fn place(self) -> usize {
        self as usize
    }

    fn refresh(self) -> bool {
        matches!(self, Meets::Refresh | Meets::RefreshElsewhere)
    }
}

/// What writes a range in the air back into title memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Kind {
    /// A flight's declared shader writes.
    Declared,
    TextureBack,
    BufferBack,
    /// A copy done on the card ([`super::card_steps`]).
    CardCopy,
    BottomOfPipe,
    /// What the flights being landed now write.
    Landing,
}

impl Kind {
    const NAMES: [&str; 6] =
        ["declared shader writes", "texture read-backs", "buffer read-backs", "copies done on the card", "bottom-of-pipe writes", "being landed"];

    fn place(self) -> usize {
        self as usize
    }

    /// Whether a refresh of the copy that the range is written through
    /// leaves it alone until it has landed (`Shadow::update` around the
    /// ranges shaders are writing, closed until `copy_back_done`).
    fn own_copy_left(self) -> bool {
        matches!(self, Kind::Declared | Kind::Landing)
    }
}

/// A range something in the air writes back: from, to, what, the host copy
/// it goes through (its span: title address, bytes), if known, and that copy
/// where its bytes stand in it until they land (shader writes, declared or
/// being landed; not a copy done on the card).
#[derive(Clone)]
struct Back {
    from: usize,
    to: usize,
    kind: Kind,
    copy: Option<(u64, u64)>,
    writer: Option<Arc<Shadow>>,
}

/// A range in the air as [`Touched::held_by`] looks at it: from, to, what
/// writes it, and the number of the copy its bytes stand in ([`Back`]).
#[derive(Clone, Copy, Debug)]
struct Air {
    from: usize,
    to: usize,
    kind: Kind,
    writer: Option<u64>,
}

impl Air {
    fn of(b: &Back) -> Air {
        Air { from: b.from, to: b.to, kind: b.kind, writer: b.writer.as_ref().map(|w| w.id()) }
    }
}

/// A refresh of the submission: from, to, the copy's number.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Reader {
    from: usize,
    to: usize,
    id: u64,
}

/// What a submission's preparing touches of title memory, each sorted and
/// joined.
#[derive(Default)]
pub(super) struct Touched {
    /// Read or written on the CPU, refreshes apart.
    cpu: Vec<(usize, usize)>,
    /// Refreshed, joined.
    refresh: Vec<(usize, usize)>,
    /// The refreshes by start, and for each range of `refresh` the places
    /// of those it joins.
    readers: Vec<Reader>,
    joins: Vec<std::ops::Range<usize>>,
    /// The copies of `readers`, at the same places (none in tests).
    shadows: Vec<Option<Arc<Shadow>>>,
    /// The 64 KiB pages of `cpu` shown at other addresses, there.
    cpu_alias: Vec<(usize, usize)>,
    /// Those of `refresh`.
    refresh_alias: Vec<(usize, usize)>,
    /// A step of ours that may write title memory anywhere.
    run: bool,
}

/// What [`Touched::held_by`] found.
#[derive(Default, Debug, PartialEq, Eq)]
struct Look {
    /// What holds the submission first, and how many ranges hold it.
    held: Option<(Held, usize)>,
    /// Ranges met only by refreshes of the copy they are written through.
    own: usize,
    /// Ranges met by refreshes of other copies that the copies on the card
    /// take, and their bytes.
    crossed: usize,
    crossed_bytes: usize,
}

impl Touched {
    /// Of `runs`, as the module says.
    fn of(runs: &[&HostList]) -> Touched {
        let mut cpu = Vec::new();
        let mut readers = Vec::new();
        let mut run = false;
        for list in runs {
            for step in &list.deferred().copies {
                match step {
                    &Step::Copy(dst, src, len) => {
                        cpu.push((dst, dst + len));
                        cpu.push((src, src + len));
                    }
                    &Step::Fill(_, src, len, _) => cpu.push((src, src + len)),
                    Step::Refresh(shadow, at, len) => readers.push((Reader { from: *at, to: *at + *len, id: shadow.id() }, Some(shadow.clone()))),
                    Step::Run(_) => run = true,
                    Step::Host(_, (from, to)) => cpu.push((*from, *to)),
                    Step::GpuWrite(..) => {}
                    Step::Texture(upload) => {
                        let (at, len) = upload.memory();
                        cpu.push((at, at + len));
                    }
                    Step::Placed(p) => {
                        cpu.push((p.dst, p.dst + p.len));
                        cpu.push((p.src, p.src + p.len));
                    }
                }
            }
            if run {
                break;
            }
        }
        Touched::from_ranges(cpu, readers, run, crate::inplace::alias_spans)
    }

    /// From the ranges found (the refreshes with their copies, if known),
    /// with `aliases` giving the other addresses of the pages of a range.
    fn from_ranges(
        mut cpu: Vec<(usize, usize)>,
        mut readers: Vec<(Reader, Option<Arc<Shadow>>)>,
        run: bool,
        aliases: impl Fn(usize, usize, &mut Vec<(usize, usize)>),
    ) -> Touched {
        if run {
            return Touched { run, ..Touched::default() };
        }
        // (`join_ranges` leaves out empty ranges only of what it is given.)
        cpu.retain(|r| r.0 < r.1);
        readers.retain(|r| r.0.from < r.0.to);
        super::join_ranges(&mut cpu, []);
        readers.sort_unstable_by_key(|r| r.0);
        let (readers, shadows): (Vec<Reader>, Vec<Option<Arc<Shadow>>>) = readers.into_iter().unzip();
        // Joined in order of start: each joined range holds a run of them.
        let mut refresh: Vec<(usize, usize)> = Vec::new();
        let mut joins: Vec<std::ops::Range<usize>> = Vec::new();
        for (i, r) in readers.iter().enumerate() {
            match (refresh.last_mut(), joins.last_mut()) {
                (Some(last), Some(places)) if r.from <= last.1 => {
                    last.1 = last.1.max(r.to);
                    places.end = i + 1;
                }
                _ => {
                    refresh.push((r.from, r.to));
                    joins.push(i..i + 1);
                }
            }
        }
        let elsewhere = |ranges: &[(usize, usize)]| {
            let mut out = Vec::new();
            for &(from, to) in ranges {
                aliases(from, to, &mut out);
            }
            super::join_ranges(&mut out, []);
            out
        };
        let (cpu_alias, refresh_alias) = (elsewhere(&cpu), elsewhere(&refresh));
        Touched { cpu, refresh, readers, joins, shadows, cpu_alias, refresh_alias, run }
    }

    /// The places of the refreshes that meet `[from, to)`.
    fn readers_over(&self, from: usize, to: usize) -> impl Iterator<Item = usize> + '_ {
        let first = self.refresh.partition_point(|r| r.1 <= from);
        self.refresh[first..]
            .iter()
            .zip(&self.joins[first..])
            .take_while(move |(r, _)| r.0 < to)
            .flat_map(|(_, places)| places.clone())
            .filter(move |&i| self.readers[i].from < to && from < self.readers[i].to)
    }

    /// Whether every refresh that meets `[from, to)` is of copy `id`.
    fn only_copy(&self, from: usize, to: usize, id: u64) -> bool {
        self.readers_over(from, to).all(|i| self.readers[i].id == id)
    }

    /// What of the submission `[from, to)` meets first, if anything: the
    /// CPU's, then other addresses, then refreshes.
    fn meets(&self, from: usize, to: usize) -> Option<Meets> {
        if super::touches(&self.cpu, from, to) {
            Some(Meets::Cpu)
        } else if super::touches(&self.cpu_alias, from, to) {
            Some(Meets::CpuElsewhere)
        } else if super::touches(&self.refresh_alias, from, to) {
            Some(Meets::RefreshElsewhere)
        } else if super::touches(&self.refresh, from, to) {
            Some(Meets::Refresh)
        } else {
            None
        }
    }

    /// Of `air` (what is in the air, any order), what holds the submission
    /// up first and how many ranges do, with refreshes as `refreshes` says.
    /// `crossed` is asked, at [`Refreshes::Cross`], of a range declared
    /// written through one copy that refreshes of others meet: whether the
    /// copies on the card take it into all of them, and its bytes there.
    /// `seen` is given each range that meets the submission, with what it
    /// meets.
    fn held_by(
        &self,
        air: &[Air],
        refreshes: Refreshes,
        mut crossed: impl FnMut(usize) -> Option<usize>,
        mut seen: impl FnMut(usize, Meets),
    ) -> Look {
        let mut look = Look::default();
        if self.run {
            look.held = Some((Held::Run, 0));
            return look;
        }
        let mut first: Option<Held> = None;
        let mut n = 0;
        for (i, a) in air.iter().enumerate() {
            let Some(meets) = self.meets(a.from, a.to) else {
                continue;
            };
            seen(i, meets);
            let why = match meets {
                Meets::Cpu => Held::Read,
                Meets::CpuElsewhere | Meets::RefreshElsewhere => Held::Alias,
                Meets::Refresh if refreshes == Refreshes::Hold => Held::Refresh,
                Meets::Refresh => {
                    let own = a.kind.own_copy_left() && a.writer.is_some_and(|w| self.only_copy(a.from, a.to, w));
                    if own {
                        look.own += 1;
                        continue;
                    }
                    let taken = (refreshes == Refreshes::Cross && a.kind == Kind::Declared && a.writer.is_some())
                        .then(|| crossed(i))
                        .flatten()
                        .filter(|bytes| look.crossed_bytes + bytes <= super::cross::MOST);
                    if let Some(bytes) = taken {
                        look.crossed += 1;
                        look.crossed_bytes += bytes;
                        continue;
                    }
                    if a.kind == Kind::Declared { Held::RefreshOther } else { Held::RefreshBack }
                }
            };
            n += 1;
            first = Some(match first {
                Some(f) if f.place() <= why.place() => f,
                _ => why,
            });
        }
        look.held = first.map(|f| (f, n));
        look
    }

    /// For [`Touched::held_by`]: whether the copies on the card
    /// ([`super::cross`]) take what `back` writes into every copy other than
    /// its writer that the submission refreshes over it, and its bytes there.
    fn crossed(&self, back: &Back) -> Option<usize> {
        if !super::cross::on() {
            return None;
        }
        self.crossed_with(back, super::cross::why_not)
    }

    /// [`Touched::crossed`] with `why_not` saying why a range is not taken
    /// (0: it is).
    fn crossed_with(&self, back: &Back, why_not: impl Fn(&Shadow, &Shadow, usize, usize) -> usize) -> Option<usize> {
        let writer = back.writer.as_ref()?;
        let (ws, wn) = writer.span();
        let mut bytes = 0;
        for i in self.readers_over(back.from, back.to) {
            let r = &self.readers[i];
            if r.id == writer.id() {
                continue;
            }
            let reader = self.shadows[i].as_ref()?;
            let (rs, rn) = reader.span();
            // As `cross::find` cuts it.
            let lo = back.from.max(r.from).max(rs as usize).max(ws as usize);
            let hi = back.to.min(r.to).min((rs + rn) as usize).min((ws + wn) as usize);
            if lo >= hi {
                continue;
            }
            if why_not(reader, writer, lo, hi) != 0 {
                return None;
            }
            bytes += hi - lo;
        }
        Some(bytes)
    }
}

/// Title memory that what is in the air, or being landed, writes back when
/// it lands (see the module); `None` if that is not known well enough.
fn written_back(line: &Line) -> Option<Vec<Back>> {
    if super::lazy::min().is_some() || crate::inplace::big_relay_on() || crate::inplace::level() > 0 {
        return None;
    }
    if line.settling && super::card_steps::stage() == 0 {
        // (Their buffer read-backs are known only by the flights.)
        return None;
    }
    let mut out = Vec::new();
    let back = |from: usize, to: usize, kind: Kind, copy: Option<(u64, u64)>, writer: Option<Arc<Shadow>>| Back { from, to, kind, copy, writer };
    for item in &line.line {
        match item {
            Late::Run(flight) => {
                for (shadow, ranges) in &flight.back {
                    let copy = Some(shadow.span());
                    out.extend(ranges.iter().map(|&(from, to)| back(from, to, Kind::Declared, copy, Some(shadow.clone()))));
                }
                out.extend(flight.texture_back_ranges.iter().map(|&(from, to)| back(from, to, Kind::TextureBack, None, None)));
                for &i in &flight.order {
                    for &(_, at, [row, rows, pitch]) in &flight.lists[i].host().deferred().backs {
                        out.push(back(at, at + rows.saturating_sub(1) * pitch + row, Kind::BufferBack, None, None));
                    }
                }
                for w in flight.own.iter().flat_map(super::card_steps::Taken::copied) {
                    let (from, to) = w.span();
                    out.push(back(from, to, Kind::CardCopy, None, None));
                }
                // (A flight's plan of copies in the card's memory lands
                // only its declared ranges without the lazy compare; ranges
                // only looked at are never landed.)
                if let Some(card) = &flight.card {
                    for r in card.ranges.iter().filter(|r| !r.picked) {
                        out.push(back(r.declared.0, r.declared.1, Kind::Declared, Some(r.shadow.span()), Some(r.shadow.clone())));
                    }
                }
            }
            Late::Write(at, _, bytes) => out.push(back(*at, *at + *bytes, Kind::BottomOfPipe, None, None)),
            Late::Signal(..) => {}
        }
    }
    // What is being landed: its writers, with card steps (else `settling`
    // returned above), and its bottom-of-pipe writes.
    out.extend(line.landing.iter().map(|w| {
        let (from, to) = w.span();
        back(from, to, Kind::Landing, None, w.shader_copy().cloned())
    }));
    out.extend(line.in_hand.iter().map(|&(at, _, bytes)| back(at, at + bytes, Kind::Landing, None, None)));
    out.retain(|b| b.from < b.to);
    Some(out)
}

/// What holds `touched` up in `line` now, if anything; `seen` as in
/// [`Touched::held_by`], with the ranges.
fn held_now(line: &Line, touched: &Touched, refreshes: Refreshes, mut seen: impl FnMut(&Back, Meets)) -> Look {
    if touched.run {
        return Look { held: Some((Held::Run, 0)), ..Look::default() };
    }
    match written_back(line) {
        None => Look { held: Some((Held::Unknown, 0)), ..Look::default() },
        Some(backs) => {
            let air: Vec<Air> = backs.iter().map(Air::of).collect();
            touched.held_by(&air, refreshes, |i| touched.crossed(&backs[i]), |i, meets| seen(&backs[i], meets))
        }
    }
}

/// Since the last frame-rate line, at these places: frame waits looked at;
/// let go at once; let go after the flights they touched landed; µs of those
/// waits; waits that lasted until the frame landed (or the line emptied); µs
/// of those; then waits by why at first ([`Held`], [`Held::N`]); then the
/// rest from [`AVOIDED`].
static STATS: [AtomicU64; 6 + Held::N + 7] = [const { AtomicU64::new(0) }; 6 + Held::N + 7];

/// Places in [`STATS`] after the holds: µs from the first submission let go
/// to the frame's landing (what the wait would have taken); frames let go
/// early; in-the-air ranges that held submissions at first; submissions let
/// go with refreshes under ranges in the air; those ranges left to their own
/// copy; ranges taken from another copy on the card ([`super::cross`]), and
/// their bytes.
const AVOIDED: usize = 6 + Held::N;
const FRAMES_EARLY: usize = AVOIDED + 1;
const HOLDING: usize = AVOIDED + 2;
const REFRESHES_LET: usize = AVOIDED + 3;
const OWN: usize = AVOIDED + 4;
const CROSSED: usize = AVOIDED + 5;
const CROSSED_BYTES: usize = AVOIDED + 6;

/// At the first look of each wait, the ranges in the air that meet the
/// submission: by what writes them ([`Kind`]) count and bytes, by size
/// (under 4 KiB, 64 KiB, 1 MiB, 16 MiB, more), by what they meet
/// ([`Meets`]).
static KIND_N: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static KIND_BYTES: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static SIZE_N: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static MEETS_N: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The ranges in the way most since the line: (what writes it, its copy's
/// span, from, to) -> times.
type TopKey = (Kind, Option<(u64, u64)>, usize, usize);
static TOP: Mutex<Option<std::collections::HashMap<TopKey, u64>>> = Mutex::new(None);

/// Most ranges kept in [`TOP`] between two lines.
const TOP_MOST: usize = 4096;

fn size_place(bytes: usize) -> usize {
    match bytes {
        0..0x1000 => 0,
        0x1000..0x1_0000 => 1,
        0x1_0000..0x10_0000 => 2,
        0x10_0000..0x100_0000 => 3,
        _ => 4,
    }
}

/// A range in the air met the submission at the first look.
fn count_seen(b: &Back, meets: Meets, top: &mut std::collections::HashMap<TopKey, u64>) {
    let bytes = b.to - b.from;
    KIND_N[b.kind.place()].fetch_add(1, Ordering::Relaxed);
    KIND_BYTES[b.kind.place()].fetch_add(bytes as u64, Ordering::Relaxed);
    SIZE_N[size_place(bytes)].fetch_add(1, Ordering::Relaxed);
    MEETS_N[meets.place()].fetch_add(1, Ordering::Relaxed);
    let key = (b.kind, b.copy, b.from, b.to);
    if top.len() < TOP_MOST || top.contains_key(&key) {
        *top.entry(key).or_default() += 1;
    }
}

/// The present the first submission let go early would have waited for (0:
/// none), and when it was let go (looked at only when that present lands).
static EARLY: AtomicU64 = AtomicU64::new(0);
static EARLY_AT: Mutex<Option<std::time::Instant>> = Mutex::new(None);

/// What [`wait`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Outcome {
    /// The frame landed meanwhile: as before.
    Landed,
    /// Let go before it landed.
    Early,
    /// Held as before ([`Held::Run`], [`Held::Depth`], [`Held::LandRead`]):
    /// the caller waits its own way.
    AsBefore,
    /// The line emptied with neither: the caller looks as before.
    Idle,
}

/// A wait that holds as before at once, counted for `why`.
fn as_before(why: Held) -> Outcome {
    STATS[6 + why.place()].fetch_add(1, Ordering::Relaxed);
    Outcome::AsBefore
}

/// The frame limit's wait for the present `through` of the frame before,
/// for a submission of `runs`, by ranges (see the module); `older`: a frame
/// before that one is still unlanded too. Under the submission lock.
pub(super) fn wait(runs: &[&HostList], through: u64, older: bool) -> Outcome {
    let finished = || super::FINISHED.load(Ordering::Acquire) >= through;
    if finished() {
        return Outcome::Landed;
    }
    STATS[0].fetch_add(1, Ordering::Relaxed);
    if older {
        return as_before(Held::Depth);
    }
    if !super::frameholds::land_read_queued() {
        return as_before(Held::LandRead);
    }
    // The heap pass's refreshes are among the steps before they are looked
    // at (as `Host::submit` does next, under the same lock; taking them
    // again there finds none). They name ranges from the heaps' slots,
    // which no landing writes.
    for list in runs {
        list.take_given();
        list.take_coming();
    }
    let touched = Touched::of(runs);
    let refreshes = refreshes_at(mode());
    let mut refreshes_met = false;
    let first = {
        let mut top = TOP.lock().unwrap_or_else(|e| e.into_inner());
        let top = top.get_or_insert_with(Default::default);
        held_now(&super::line(), &touched, refreshes, |b, meets| {
            refreshes_met |= meets.refresh();
            count_seen(b, meets, top);
        })
    };
    let Some((why, n)) = first.held else {
        let_go(through, &first, refreshes_met);
        STATS[1].fetch_add(1, Ordering::Relaxed);
        return Outcome::Early;
    };
    STATS[6 + why.place()].fetch_add(1, Ordering::Relaxed);
    STATS[HOLDING].fetch_add(n as u64, Ordering::Relaxed);
    if why == Held::Run {
        return Outcome::AsBefore;
    }
    let waiting = std::time::Instant::now();
    let cleared: std::cell::Cell<Option<Look>> = std::cell::Cell::new(None);
    super::relay_wait(super::WHY_MOST, |line| {
        if super::FINISHED.load(Ordering::Acquire) >= through {
            return true;
        }
        let look = held_now(line, &touched, refreshes, |_, _| {});
        let clear = look.held.is_none();
        cleared.set(clear.then_some(look));
        clear
    });
    let us = waiting.elapsed().as_micros() as u64;
    if finished() {
        STATS[4].fetch_add(1, Ordering::Relaxed);
        STATS[5].fetch_add(us, Ordering::Relaxed);
        return Outcome::Landed;
    }
    if let Some(look) = cleared.take() {
        let_go(through, &look, refreshes_met);
        STATS[2].fetch_add(1, Ordering::Relaxed);
        STATS[3].fetch_add(us, Ordering::Relaxed);
        return Outcome::Early;
    }
    STATS[4].fetch_add(1, Ordering::Relaxed);
    STATS[5].fetch_add(us, Ordering::Relaxed);
    Outcome::Idle
}

/// A submission is let go before the present `through` has landed, as
/// `look` found (`refreshes_met`: refreshes met ranges in the air).
fn let_go(through: u64, look: &Look, refreshes_met: bool) {
    if refreshes_met {
        STATS[REFRESHES_LET].fetch_add(1, Ordering::Relaxed);
    }
    STATS[OWN].fetch_add(look.own as u64, Ordering::Relaxed);
    STATS[CROSSED].fetch_add(look.crossed as u64, Ordering::Relaxed);
    STATS[CROSSED_BYTES].fetch_add(look.crossed_bytes as u64, Ordering::Relaxed);
    if EARLY.load(Ordering::Acquire) == through {
        return;
    }
    *EARLY_AT.lock().unwrap_or_else(|e| e.into_inner()) = Some(std::time::Instant::now());
    EARLY.store(through, Ordering::Release);
    STATS[FRAMES_EARLY].fetch_add(1, Ordering::Relaxed);
}

/// Flights through `last` have landed ([`super::FINISHED`]).
pub(super) fn landed(last: u64) {
    let early = EARLY.load(Ordering::Acquire);
    if early == 0 || early > last {
        return;
    }
    if EARLY.compare_exchange(early, 0, Ordering::AcqRel, Ordering::Acquire).is_ok()
        && let Some(at) = EARLY_AT.lock().unwrap_or_else(|e| e.into_inner()).take()
    {
        STATS[AVOIDED].fetch_add(at.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

/// For the frame-rate line.
pub(super) fn line(frames: f64) {
    if !on() {
        return;
    }
    let s: Vec<u64> = STATS.iter().map(|s| s.swap(0, Ordering::Relaxed)).collect();
    let per = |i: usize| s[i] as f64 / frames;
    let ms = |i: usize| s[i] as f64 / 1000.0 / frames;
    let held: Vec<String> = Held::NAMES.iter().enumerate().map(|(i, name)| format!("{name} {:.2}", per(6 + i))).collect();
    tracing::info!(
        "the frame limit by ranges per frame (VICTORY_FRAMES_IN_FLIGHT_RANGES={}, refreshes {:?}): {:.2} waits for the frame before \
         looked at, {:.2} let go early ({:.2} at once, {:.2} after the flights they touched landed, {:.1} ms), {:.2} waited for the \
         frame ({:.1} ms); {:.2} ms of the frame's wait avoided ({:.2} frames let go early); held at first by: {}; {:.1} ranges in \
         the air holding it at first; let go with refreshes under ranges in the air {:.2}: {:.1} ranges left to their own copy, \
         {:.1} taken from another copy on the card ({:.1} KB)",
        mode(),
        refreshes_at(mode()),
        per(0),
        per(1) + per(2),
        per(1),
        per(2),
        ms(3),
        per(4),
        ms(5),
        ms(AVOIDED),
        per(FRAMES_EARLY),
        held.join(", "),
        per(HOLDING),
        per(REFRESHES_LET),
        per(OWN),
        per(CROSSED),
        s[CROSSED_BYTES] as f64 / 1024.0 / frames,
    );
    let take = |a: &[AtomicU64]| a.iter().map(|v| v.swap(0, Ordering::Relaxed)).collect::<Vec<u64>>();
    let (kinds, bytes, sizes, meets) = (take(&KIND_N), take(&KIND_BYTES), take(&SIZE_N), take(&MEETS_N));
    let kinds: Vec<String> = Kind::NAMES
        .iter()
        .zip(kinds.iter().zip(&bytes))
        .map(|(name, (&n, &b))| format!("{name} {:.1} ({:.1} MB)", n as f64 / frames, b as f64 / 1e6 / frames))
        .collect();
    let sizes: Vec<String> =
        ["<4K", "<64K", "<1M", "<16M", ">=16M"].iter().zip(&sizes).map(|(name, &n)| format!("{name} {:.1}", n as f64 / frames)).collect();
    let meets: Vec<String> = Meets::NAMES.iter().zip(&meets).map(|(name, &n)| format!("{name} {:.1}", n as f64 / frames)).collect();
    let mut top: Vec<(TopKey, u64)> = TOP.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default().into_iter().collect();
    top.sort_unstable_by_key(|(key, n)| (std::cmp::Reverse(*n), std::cmp::Reverse(key.3 - key.2)));
    let top: Vec<String> = top
        .iter()
        .take(6)
        .map(|((kind, copy, from, to), n)| {
            let copy = copy.map_or_else(String::new, |(at, len)| format!(" of the copy {at:#x}+{len:#x}"));
            format!("{from:#x}+{:#x} {}{copy} {:.2}x", to - from, Kind::NAMES[kind.place()], *n as f64 / frames)
        })
        .collect();
    tracing::info!(
        "the frame limit by ranges, ranges in the air meeting the submission at first, per frame: by what writes them: {}; \
         by size: {}; by what they meet: {}; most in the way: {}",
        kinds.join(", "),
        sizes.join(", "),
        meets.join(", "),
        if top.is_empty() { "none".into() } else { top.join(", ") },
    );
}

#[cfg(test)]
mod tests {
    use super::{Air, Held, Kind, Look, Meets, Reader, Refreshes, Touched};

    fn none(_: usize, _: usize, _: &mut Vec<(usize, usize)>) {}

    /// Refreshes of copy 1 over `ranges`.
    fn of_one(ranges: Vec<(usize, usize)>) -> Vec<(Reader, Option<std::sync::Arc<crate::shadow::Shadow>>)> {
        of(ranges.into_iter().map(|(from, to)| (from, to, 1)).collect())
    }

    /// Refreshes (from, to, copy).
    fn of(ranges: Vec<(usize, usize, u64)>) -> Vec<(Reader, Option<std::sync::Arc<crate::shadow::Shadow>>)> {
        ranges.into_iter().map(|(from, to, id)| (Reader { from, to, id }, None)).collect()
    }

    /// Ranges declared written through copy `writer` (`None`: no copy).
    fn air(ranges: &[(usize, usize)], kind: Kind, writer: Option<u64>) -> Vec<Air> {
        ranges.iter().map(|&(from, to)| Air { from, to, kind, writer }).collect()
    }

    /// Declared through copy 9, which nothing here refreshes.
    fn declared(ranges: &[(usize, usize)]) -> Vec<Air> {
        air(ranges, Kind::Declared, Some(9))
    }

    /// With refreshes holding, as `=1`.
    fn held(t: &Touched, written: &[Air]) -> Option<(Held, usize)> {
        t.held_by(written, Refreshes::Hold, |_| None, |_, _| {}).held
    }

    /// The page at 0x10000 is shown at 0x50000 too.
    fn aliases(from: usize, to: usize, out: &mut Vec<(usize, usize)>) {
        if from < 0x20000 && 0x10000 < to {
            out.push((0x50000, 0x60000));
        }
    }

    #[test]
    fn nothing_in_the_air_in_the_way_lets_go() {
        let t = Touched::from_ranges(vec![(0x1000, 0x2000)], of_one(vec![(0x8000, 0x9000)]), false, none);
        assert_eq!(held(&t, &[]), None);
        assert_eq!(held(&t, &declared(&[(0x2000, 0x8000), (0x9000, 0xa000)])), None);
    }

    #[test]
    fn a_landing_under_a_read_or_a_refresh_holds() {
        let t = Touched::from_ranges(vec![(0x1000, 0x2000)], of_one(vec![(0x8000, 0x9000)]), false, none);
        assert_eq!(held(&t, &declared(&[(0x1fff, 0x3000)])), Some((Held::Read, 1)));
        assert_eq!(held(&t, &declared(&[(0x7000, 0x8001)])), Some((Held::Refresh, 1)));
        // The CPU's first, however many.
        assert_eq!(held(&t, &declared(&[(0x8000, 0x8100), (0x8200, 0x8300), (0x1000, 0x1001)])), Some((Held::Read, 3)));
    }

    #[test]
    fn a_landing_through_another_address_of_the_pages_holds() {
        let t = Touched::from_ranges(vec![], of_one(vec![(0x10100, 0x10200)]), false, aliases);
        assert_eq!(held(&t, &declared(&[(0x5ff00, 0x5ff10)])), Some((Held::Alias, 1)));
        assert_eq!(held(&t, &declared(&[(0x60000, 0x70000)])), None);
    }

    #[test]
    fn a_step_of_ours_always_holds() {
        let t = Touched::from_ranges(vec![], vec![], true, none);
        assert_eq!(held(&t, &[]), Some((Held::Run, 0)));
        assert_eq!(t.held_by(&[], Refreshes::Cross, |_| Some(0), |_, _| {}).held, Some((Held::Run, 0)));
    }

    #[test]
    fn ranges_are_joined_and_empty_ones_left_out() {
        let t = Touched::from_ranges(vec![(5, 5), (0x30, 0x40), (0x10, 0x30)], of_one(vec![(0x100, 0x100)]), false, none);
        assert_eq!(t.cpu, vec![(0x10, 0x40)]);
        assert!(t.refresh.is_empty());
        assert_eq!(held(&t, &declared(&[(5, 6)])), None);
        assert_eq!(held(&t, &declared(&[(0x100, 0x101)])), None);
    }

    #[test]
    fn refreshes_are_joined_with_their_copies_kept() {
        let t = Touched::from_ranges(vec![], of(vec![(0x300, 0x400, 2), (0x100, 0x200, 1), (0x180, 0x300, 1), (0x800, 0x900, 3)]), false, none);
        assert_eq!(t.refresh, vec![(0x100, 0x400), (0x800, 0x900)]);
        assert_eq!(t.joins, vec![0..3, 3..4]);
        assert_eq!(t.readers_over(0x150, 0x170).collect::<Vec<_>>(), vec![0]);
        assert_eq!(t.readers_over(0x1f0, 0x310).collect::<Vec<_>>(), vec![0, 1, 2]);
        assert_eq!(t.readers_over(0x400, 0x800).count(), 0);
        assert!(t.only_copy(0x100, 0x2ff, 1));
        assert!(!t.only_copy(0x100, 0x301, 1));
        assert!(t.only_copy(0x850, 0x860, 3));
        // Nothing refreshed there: no other copy either.
        assert!(t.only_copy(0x500, 0x600, 7));
    }

    #[test]
    fn a_refresh_under_its_own_copys_writes_is_left_to_the_asking() {
        let t = Touched::from_ranges(vec![], of_one(vec![(0x8000, 0x9000)]), false, none);
        let own = air(&[(0x8100, 0x8200)], Kind::Declared, Some(1));
        for refreshes in [Refreshes::Own, Refreshes::Cross] {
            let look = t.held_by(&own, refreshes, |_| panic!("no other copy"), |_, _| {});
            assert_eq!(look, Look { own: 1, ..Look::default() });
        }
        // What is being landed of the same copy too.
        let landing = air(&[(0x8100, 0x8200)], Kind::Landing, Some(1));
        assert_eq!(t.held_by(&landing, Refreshes::Own, |_| None, |_, _| {}).own, 1);
        // `=1` holds it all the same.
        assert_eq!(held(&t, &own), Some((Held::Refresh, 1)));
    }

    #[test]
    fn a_refresh_under_another_copys_writes_holds_unless_taken_on_the_card() {
        // A window (copy 1) over a buffer (copy 2) whose culling pass writes
        // its list: the window's refresh would take the frame before's.
        let t = Touched::from_ranges(vec![], of_one(vec![(0x0, 0x10_0000)]), false, none);
        let other = air(&[(0x4000, 0x5000)], Kind::Declared, Some(2));
        assert_eq!(t.held_by(&other, Refreshes::Own, |_| Some(0x1000), |_, _| {}).held, Some((Held::RefreshOther, 1)));
        // Taken on the card at `=2`, counted with its bytes.
        let look = t.held_by(&other, Refreshes::Cross, |_| Some(0x1000), |_, _| {});
        assert_eq!(look, Look { crossed: 1, crossed_bytes: 0x1000, ..Look::default() });
        // Not taken (the reader in place, written by shaders...): held.
        assert_eq!(t.held_by(&other, Refreshes::Cross, |_| None, |_, _| {}).held, Some((Held::RefreshOther, 1)));
        // Past the most the copies on the card take: held.
        let big = air(&[(0x4000, 0x5000), (0x6000, 0x7000)], Kind::Declared, Some(2));
        let look = t.held_by(&big, Refreshes::Cross, |_| Some(super::super::cross::MOST / 2 + 1), |_, _| {});
        assert_eq!(look.held, Some((Held::RefreshOther, 1)));
        assert_eq!(look.crossed, 1);
    }

    #[test]
    fn a_range_written_through_its_copy_and_refreshed_through_another_too_is_theirs() {
        // Copy 1 and copy 2 both refresh over what copy 1's shaders write.
        let t = Touched::from_ranges(vec![], of(vec![(0x1000, 0x2000, 1), (0x1800, 0x1900, 2)]), false, none);
        let w = air(&[(0x1800, 0x1880)], Kind::Declared, Some(1));
        assert_eq!(t.held_by(&w, Refreshes::Own, |_| None, |_, _| {}).held, Some((Held::RefreshOther, 1)));
        assert_eq!(t.held_by(&w, Refreshes::Cross, |_| Some(0x80), |_, _| {}).crossed, 1);
        // Beside copy 2's refresh, only copy 1's is met.
        let w = air(&[(0x1000, 0x1100)], Kind::Declared, Some(1));
        assert_eq!(t.held_by(&w, Refreshes::Own, |_| None, |_, _| {}).own, 1);
    }

    #[test]
    fn a_refresh_under_read_backs_or_card_copies_holds() {
        let t = Touched::from_ranges(vec![], of_one(vec![(0x8000, 0x9000)]), false, none);
        for kind in [Kind::TextureBack, Kind::BufferBack, Kind::CardCopy, Kind::BottomOfPipe, Kind::Landing] {
            let a = air(&[(0x8800, 0x8900)], kind, None);
            assert_eq!(t.held_by(&a, Refreshes::Cross, |_| Some(0), |_, _| {}).held, Some((Held::RefreshBack, 1)), "{kind:?}");
        }
        // A copy done on the card into the same copy is no shader write of
        // its own: the refresh does not leave it alone.
        let a = air(&[(0x8800, 0x8900)], Kind::CardCopy, Some(1));
        assert_eq!(t.held_by(&a, Refreshes::Cross, |_| Some(0), |_, _| {}).held, Some((Held::RefreshBack, 1)));
    }

    #[test]
    fn at_2_and_3_a_refreshs_pages_elsewhere_still_hold_and_cpu_reads_too() {
        let t = Touched::from_ranges(vec![(0x1000, 0x2000)], of_one(vec![(0x10100, 0x10200), (0x8000, 0x9000)]), false, aliases);
        let mut seen = Vec::new();
        // Its own copy's range is left to the asking; the page elsewhere
        // (another copy's writes through another address) holds.
        let written = [
            Air { from: 0x8000, to: 0x8100, kind: Kind::Declared, writer: Some(1) },
            Air { from: 0x5ff00, to: 0x5ff10, kind: Kind::Declared, writer: Some(4) },
            Air { from: 0x3000, to: 0x4000, kind: Kind::Declared, writer: Some(4) },
        ];
        let look = t.held_by(&written, Refreshes::Cross, |_| Some(0), |i, m| seen.push((i, m)));
        assert_eq!(look.held, Some((Held::Alias, 1)));
        assert_eq!(look.own, 1);
        assert_eq!(seen, vec![(0, Meets::Refresh), (1, Meets::RefreshElsewhere)]);
        // A CPU read still holds, first.
        let written = air(&[(0x8000, 0x8100), (0x1800, 0x1900)], Kind::Declared, Some(1));
        assert_eq!(t.held_by(&written, Refreshes::Own, |_| None, |_, _| {}).held, Some((Held::Read, 1)));
        // So do its pages elsewhere.
        let t = Touched::from_ranges(vec![(0x10000, 0x10010)], vec![], false, aliases);
        assert_eq!(t.held_by(&declared(&[(0x50000, 0x50001)]), Refreshes::Cross, |_| Some(0), |_, _| {}).held, Some((Held::Alias, 1)));
    }

    #[test]
    fn the_switch_is_read() {
        assert_eq!(super::parse_mode(None), 0);
        assert_eq!(super::parse_mode(Some("0")), 0);
        assert_eq!(super::parse_mode(Some(" 2 ")), 2);
        assert_eq!(super::parse_mode(Some("3")), 3);
        assert_eq!(super::parse_mode(Some("1")), 1);
        assert_eq!(super::parse_mode(Some("x")), 1);
    }

    #[test]
    fn holds_are_told_in_their_order() {
        let places: Vec<usize> = [
            Held::Run,
            Held::Read,
            Held::Alias,
            Held::RefreshOther,
            Held::RefreshBack,
            Held::Refresh,
            Held::Unknown,
            Held::Depth,
            Held::LandRead,
        ]
        .iter()
        .map(|h| h.place())
        .collect();
        assert_eq!(places, (0..Held::N).collect::<Vec<_>>());
    }

    #[test]
    fn sizes_go_to_their_places() {
        assert_eq!(super::size_place(1), 0);
        assert_eq!(super::size_place(0x1000), 1);
        assert_eq!(super::size_place(0xffff), 1);
        assert_eq!(super::size_place(0x10_0000), 3);
        assert_eq!(super::size_place(0xae0_0000), 4);
    }

    /// With copies behind them: each other copy refreshed over a range
    /// another's shaders write is asked about, cut to both copies.
    #[test]
    fn what_the_copies_on_the_card_take_is_asked_of_each_other_reader() {
        use crate::shadow::Shadow;
        let mut window = vec![0u8; 0x4000];
        let mut buffer = vec![0u8; 0x1000];
        let mut lone = vec![0u8; 0x1000];
        // A window over 0x10000..0x14000 and a buffer inside it at 0x11000,
        // each refreshed; a third copy refreshed by nobody.
        let reader = Shadow::unbacked(0x10000, window.as_mut_ptr(), 0x4000, false);
        let writer = Shadow::unbacked(0x11000, buffer.as_mut_ptr(), 0x1000, true);
        let elsewhere = Shadow::unbacked(0x30000, lone.as_mut_ptr(), 0x1000, true);
        let readers = vec![
            (Reader { from: 0x10000, to: 0x14000, id: reader.id() }, Some(reader.clone())),
            (Reader { from: 0x11000, to: 0x11800, id: writer.id() }, Some(writer.clone())),
        ];
        let t = Touched::from_ranges(vec![], readers, false, |_, _, _| {});
        let back = |from, to, w: &std::sync::Arc<Shadow>| super::Back { from, to, kind: Kind::Declared, copy: Some(w.span()), writer: Some(w.clone()) };
        let asked = std::cell::RefCell::new(Vec::new());
        let taken = |r: &Shadow, w: &Shadow, lo: usize, hi: usize| {
            asked.borrow_mut().push((r.id(), w.id(), lo, hi));
            0
        };
        // The writer's own refresh is left out; the window's part is cut to
        // the buffer.
        assert_eq!(t.crossed_with(&back(0x10800, 0x11400, &writer), taken), Some(0x400));
        assert_eq!(*asked.borrow(), vec![(reader.id(), writer.id(), 0x11000, 0x11400)]);
        // One reader not taken: none is.
        assert_eq!(t.crossed_with(&back(0x11000, 0x11100, &writer), |_, _, _, _| 4), None);
        // No other copy refreshed there: nothing to take.
        assert_eq!(t.crossed_with(&back(0x30000, 0x30100, &elsewhere), |_, _, _, _| 4), Some(0));
        drop((window, buffer, lone));
    }
}
