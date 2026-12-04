//! Where the card's time goes, coarse and every frame
//! (`VICTORY_GPU_SPLIT=1`; `=2` also times each indirect execution and each
//! dispatch of the title's lists on its own; unset or `0`: off, and nothing
//! is made, recorded or locked).
//!
//! It rides on the GPU profile's stamps ([`super::gpuprof`]): the same
//! query heap, the same read-back buffer, the same hooks. Only what a host
//! list groups by differs: the profile stamps each time the title's
//! pipeline changes; the split stamps only when the *kind* of work changes
//! (title graphics, title compute, title ray-tracing walks and resolves,
//! the title's structure builder, the title's copies, and each pass of
//! ours), so a list takes a handful of stamps, not one per pipeline. And
//! every frame is timed (the profile times one frame in N).
//!
//! Nothing here changes what is sent or how the submissions wait: the late
//! stage and the relay stay as they are (`VICTORY_GPU_TIMING`, by contrast,
//! turns the late stage off, and with it the relay, and waits for each
//! list on its own).
//!
//! The parts ([`Part`]):
//!
//! - the title's own work, as its host lists record it: graphics (draws,
//!   indirect draws), compute (dispatches), ray-tracing walks and resolves,
//!   the structure builder (the console's acceleration structures are
//!   built by the title's compute programs), and its copies, read-backs,
//!   resolves and barriers;
//! - ours: the preludes of a submission and the gaps between its lists
//!   (title memory sent up, refresh copies; the submission's span less its
//!   host lists' spans), the compare of the copies in the card's memory, the
//!   card sync list (sends to those copies, hash passes), the copy-back
//!   fetches on the drawing queue, the card steps, texture copies and
//!   uploads, the indirect argument clamps, the ambient stand-in, and what a
//!   list's close records;
//! - presentation: the host upscaler (FSR 4) and the title's upscaler
//!   passes, and the present list (the copy to the swap chain, composition,
//!   the panel, frame generation's prepare);
//! - idle: the card's span covered by our brackets less the time in them.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use super::gpuprof::{Cat, Own};

/// `VICTORY_GPU_SPLIT`: 0 off, 1 by kind of work, 2 also each indirect
/// execution and dispatch of the title's.
pub(crate) fn level() -> u8 {
    static L: OnceLock<u8> = OnceLock::new();
    *L.get_or_init(|| parse_level(std::env::var("VICTORY_GPU_SPLIT").ok().as_deref()))
}

fn parse_level(v: Option<&str>) -> u8 {
    match v.map(str::trim).and_then(|v| v.parse::<u64>().ok()) {
        None | Some(0) => 0,
        Some(1) => 1,
        Some(_) => 2,
    }
}

#[inline]
pub(crate) fn on() -> bool {
    level() != 0
}

/// What the split sums by.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum Part {
    Graphics,
    Compute,
    Rt,
    Builder,
    TitleCopies,
    Preludes,
    Compare,
    CardSync,
    Fetch,
    CardSteps,
    Textures,
    Clamp,
    Ambient,
    Close,
    Upscaler,
    Present,
}

pub(crate) const PARTS: usize = 16;

const ALL: [Part; PARTS] = [
    Part::Graphics,
    Part::Compute,
    Part::Rt,
    Part::Builder,
    Part::TitleCopies,
    Part::Preludes,
    Part::Compare,
    Part::CardSync,
    Part::Fetch,
    Part::CardSteps,
    Part::Textures,
    Part::Clamp,
    Part::Ambient,
    Part::Close,
    Part::Upscaler,
    Part::Present,
];

/// The parts a title pipeline's work goes to: each is a group of its own in
/// a host list ([`group_key`]).
pub(crate) const TITLE_PARTS: [Part; 5] = [Part::Graphics, Part::Compute, Part::Rt, Part::Builder, Part::Upscaler];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Side {
    Title,
    Ours,
    Present,
}

impl Part {
    pub(crate) fn index(self) -> usize {
        self as usize
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Part::Graphics => "graphics",
            Part::Compute => "compute",
            Part::Rt => "RT walks/resolves",
            Part::Builder => "BVH builder",
            Part::TitleCopies => "copies/barriers",
            Part::Preludes => "preludes+gaps (uploads, refresh copies)",
            Part::Compare => "card compare",
            Part::CardSync => "card sync",
            Part::Fetch => "copy-back fetches",
            Part::CardSteps => "card steps",
            Part::Textures => "texture copies/uploads",
            Part::Clamp => "indirect clamps",
            Part::Ambient => "ambient",
            Part::Close => "list close",
            Part::Upscaler => "upscaler (FSR 4, title upscaler passes)",
            Part::Present => "present list",
        }
    }

    fn side(self) -> Side {
        match self {
            Part::Graphics | Part::Compute | Part::Rt | Part::Builder | Part::TitleCopies => Side::Title,
            Part::Upscaler | Part::Present => Side::Present,
            _ => Side::Ours,
        }
    }

    /// The profile's category of a group of this part (for its rows).
    pub(crate) fn cat(self) -> Cat {
        match self {
            Part::Graphics => Cat::Raster,
            Part::Compute => Cat::Compute,
            Part::Rt => Cat::RtWalk,
            Part::Builder => Cat::Builder,
            Part::TitleCopies => Cat::TitleCopies,
            Part::Upscaler => Cat::Upscaler,
            _ => Cat::Ours,
        }
    }
}

/// The group key of a title part in a host list: numbers no host object
/// has, above the profile's own keys.
pub(crate) fn group_key(part: Part) -> usize {
    1000 + part.index()
}

/// The part of a title pipeline, from what the profile found it is.
pub(crate) fn title_part(cat: Cat, rt: bool, builder: bool, compute: bool) -> Part {
    if builder || cat == Cat::Builder {
        Part::Builder
    } else if rt || cat == Cat::RtWalk {
        Part::Rt
    } else if cat == Cat::Upscaler {
        Part::Upscaler
    } else if compute {
        Part::Compute
    } else {
        Part::Graphics
    }
}

/// The part of a pass of ours (or of the title's non-draw work).
pub(crate) fn own_part(own: Own) -> Part {
    match own {
        Own::Head | Own::TitleCopy => Part::TitleCopies,
        Own::Clamp => Part::Clamp,
        Own::Ambient => Part::Ambient,
        Own::TextureCopy | Own::TextureUpload => Part::Textures,
        Own::CardSteps => Part::CardSteps,
        Own::Upscaler => Part::Upscaler,
        Own::Close | Own::CloseTwins | Own::CloseBack | Own::CloseNotes => Part::Close,
        Own::Present => Part::Present,
    }
}

/// Host pipelines (by their pipeline state's address) already sorted: their
/// part, and with `=2` their profile label.
fn classes() -> std::sync::MutexGuard<'static, HashMap<usize, (Part, u32)>> {
    static C: OnceLock<Mutex<HashMap<usize, (Part, u32)>>> = OnceLock::new();
    C.get_or_init(Mutex::default).lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn cached(key: usize) -> Option<(Part, u32)> {
    classes().get(&key).copied()
}

pub(crate) fn remember(key: usize, part: Part, label: u32) {
    classes().insert(key, (part, label));
}

/// The card's time (ticks) of the last bracket read at the last line: the
/// span of the next begins there.
static PREV_END: AtomicU64 = AtomicU64::new(0);

/// What one line is made of, in ticks of the card's clock.
#[derive(Debug, Default, Clone)]
pub(crate) struct Input {
    /// Ticks per part, from the host lists' groups (the parts of whole
    /// lists of ours are given apart below).
    pub(crate) parts: [u64; PARTS],
    /// The submissions' brackets (preludes, the title's lists, the gaps).
    pub(crate) submissions: u64,
    pub(crate) compare: u64,
    pub(crate) card_sync: u64,
    pub(crate) fetch: u64,
    /// The preludes' own stamps (inside `submissions`), and how many.
    pub(crate) preludes: u64,
    pub(crate) prelude_count: u64,
    /// The host lists' own spans.
    pub(crate) lists: u64,
    /// Rows of `=2`: (label name, part, ticks, calls).
    pub(crate) singles: Vec<(String, Part, u64, u64)>,
    pub(crate) list_count: u64,
    pub(crate) submission_count: u64,
    pub(crate) stamps: u64,
    pub(crate) unread: u64,
    pub(crate) dead: u64,
    pub(crate) skipped: u64,
}

/// The span of the card's time this line covers: from the last line's last
/// bracket end (or this one's first begin) to this one's last end.
pub(crate) fn take_span(first: u64, last: u64) -> u64 {
    if last == 0 {
        return 0;
    }
    let prev = PREV_END.swap(last, Ordering::Relaxed);
    // (A bracket read late, before the last line's end, still counts as
    // busy: the report never lets busy exceed the span.)
    let from = if prev != 0 && prev < last { prev } else { first };
    last.saturating_sub(from)
}

/// The card's time of `frames` frames by side, as [`report`]'s first line
/// sums it, ms per frame: for the phases of `VICTORY_AB` ([`crate::ab::card`]).
pub(crate) fn card_time(input: &Input, ticks_per_ms: f64, frames: f64) -> crate::ab::Card {
    let ms = |t: u64| t as f64 / ticks_per_ms / frames;
    let mut parts = input.parts.map(ms);
    parts[Part::Preludes.index()] += ms(input.submissions.saturating_sub(input.lists));
    parts[Part::Compare.index()] += ms(input.compare);
    parts[Part::CardSync.index()] += ms(input.card_sync);
    parts[Part::Fetch.index()] += ms(input.fetch);
    let sum = |s: Side| ALL.iter().filter(|p| p.side() == s).map(|p| parts[p.index()]).sum::<f64>();
    crate::ab::Card {
        busy: ms(input.submissions + input.compare + input.card_sync + input.fetch),
        title: sum(Side::Title),
        graphics: parts[Part::Graphics.index()],
        compute: parts[Part::Compute.index()],
        rt: parts[Part::Rt.index()],
        builder: parts[Part::Builder.index()],
        ours: sum(Side::Ours),
    }
}

/// The lines for `frames` frames.
pub(crate) fn report(input: &Input, span: u64, ticks_per_ms: f64, frames: f64) -> Vec<String> {
    let lvl = level().max(1);
    let ms = |t: u64| t as f64 / ticks_per_ms / frames;
    let mut parts = input.parts.map(ms);
    let preludes = input.submissions.saturating_sub(input.lists);
    parts[Part::Preludes.index()] += ms(preludes);
    parts[Part::Compare.index()] += ms(input.compare);
    parts[Part::CardSync.index()] += ms(input.card_sync);
    parts[Part::Fetch.index()] += ms(input.fetch);
    let busy_t = input.submissions + input.compare + input.card_sync + input.fetch;
    let busy = ms(busy_t);
    let span_ms = ms(span.max(busy_t));
    let idle = (span_ms - busy).max(0.0);
    let attributed: f64 = parts.iter().sum();
    let pct = |v: f64| if busy > 0.0 { 100.0 * v / busy } else { 0.0 };
    let side = |s: Side| -> String {
        let total: f64 = ALL.iter().filter(|p| p.side() == s).map(|p| parts[p.index()]).sum();
        let items: Vec<String> = ALL
            .iter()
            .filter(|p| p.side() == s)
            .map(|p| format!("{} {:.2} ({:.0}%)", p.name(), parts[p.index()], pct(parts[p.index()])))
            .collect();
        format!("{total:.1} ms ({:.0}%): {}", pct(total), items.join(", "))
    };
    let per = |n: u64| n as f64 / frames;
    let mut lines = vec![format!(
        "GPU split (VICTORY_GPU_SPLIT={lvl}), ms/frame (% of busy): card busy {busy:.1} of {span_ms:.1} ms covered ({:.0}% busy), \
         idle or outside our brackets {idle:.1} | title {} | ours {} | presentation {} | not in any group {:.2}; \
         {:.0} stamps, {:.0} lists, {:.0} submissions per frame; {} unread, {} out of room, {} brackets skipped",
        if span_ms > 0.0 { 100.0 * busy / span_ms } else { 0.0 },
        side(Side::Title),
        side(Side::Ours),
        side(Side::Present),
        (busy - attributed).max(0.0),
        per(input.stamps),
        per(input.list_count),
        per(input.submission_count),
        input.unread,
        input.dead,
        input.skipped,
    )];
    // Ours on the card by kind, the preludes and gaps given in two by the
    // preludes' own stamps (the line above keeps them as one).
    let gaps_t = input.submissions.saturating_sub(input.lists);
    let preludes_t = input.preludes.min(gaps_t);
    let boundaries = input.list_count + input.prelude_count;
    lines.push(format!(
        "GPU split, ours by kind, ms/frame: preludes' own time (transitions, depth twin copies, texture uploads) {:.2} in {:.0} preludes ({:.1} us each); gaps between a submission's lists {:.2} over {:.0} lists and preludes ({:.1} us a list); card compare {:.2}; card sync {:.2}; indirect clamps {:.2}; texture copies/uploads {:.2}; list close (depth twins, read-backs) {:.2}; card steps {:.2}; copy-back fetches on the drawing queue {:.2}; FSR 4 and present {:.2}",
        ms(preludes_t),
        per(input.prelude_count),
        if input.prelude_count > 0 { preludes_t as f64 / ticks_per_ms * 1000.0 / input.prelude_count as f64 } else { 0.0 },
        ms(gaps_t - preludes_t),
        per(boundaries),
        if boundaries > 0 { (gaps_t - preludes_t) as f64 / ticks_per_ms * 1000.0 / boundaries as f64 } else { 0.0 },
        parts[Part::Compare.index()],
        parts[Part::CardSync.index()],
        parts[Part::Clamp.index()],
        parts[Part::Textures.index()],
        parts[Part::Close.index()],
        parts[Part::CardSteps.index()],
        parts[Part::Fetch.index()],
        parts[Part::Upscaler.index()] + parts[Part::Present.index()],
    ));
    if lvl >= 2 && !input.singles.is_empty() {
        let mut rows = input.singles.clone();
        rows.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        for (i, (name, part, ticks, calls)) in rows.iter().take(20).enumerate() {
            let v = ms(*ticks);
            let name: String = name.chars().take(160).collect();
            lines.push(format!(
                "GPU split #{:02}: {v:.2} ms/frame ({:.0}%) [{}] {name}: {:.1} indirect executions/dispatches per frame",
                i + 1,
                pct(v),
                part.name(),
                per(*calls),
            ));
        }
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_reads_a_level() {
        assert_eq!(parse_level(None), 0);
        assert_eq!(parse_level(Some("0")), 0);
        assert_eq!(parse_level(Some(" 1 ")), 1);
        assert_eq!(parse_level(Some("2")), 2);
        assert_eq!(parse_level(Some("7")), 2);
        assert_eq!(parse_level(Some("yes")), 0);
    }

    #[test]
    fn parts_are_in_their_order() {
        for (i, p) in ALL.iter().enumerate() {
            assert_eq!(p.index(), i);
        }
        let keys: std::collections::HashSet<usize> = TITLE_PARTS.iter().map(|&p| group_key(p)).collect();
        assert_eq!(keys.len(), TITLE_PARTS.len());
    }

    #[test]
    fn title_pipelines_go_to_their_kind() {
        assert_eq!(title_part(Cat::RtWalk, true, false, true), Part::Rt);
        assert_eq!(title_part(Cat::Builder, false, true, true), Part::Builder);
        assert_eq!(title_part(Cat::Compute, false, false, true), Part::Compute);
        assert_eq!(title_part(Cat::Post, false, false, true), Part::Compute);
        assert_eq!(title_part(Cat::Post, false, false, false), Part::Graphics);
        assert_eq!(title_part(Cat::Upscaler, false, false, true), Part::Upscaler);
        assert_eq!(own_part(Own::Close), Part::Close);
        assert_eq!(own_part(Own::Head), Part::TitleCopies);
    }

    #[test]
    fn the_line_adds_preludes_brackets_and_idle() {
        let mut input = Input::default();
        // 1 tick = 1 ms, two frames.
        input.parts[Part::Graphics.index()] = 20;
        input.parts[Part::Rt.index()] = 10;
        input.parts[Part::Upscaler.index()] = 4;
        input.lists = 34;
        input.submissions = 40;
        input.compare = 4;
        let lines = report(&input, 60, 1.0, 2.0);
        // Busy (40 + 4) / 2 = 22 of 30 covered; preludes (40 - 34) / 2 = 3.
        assert!(lines[0].contains("card busy 22.0 of 30.0 ms covered (73% busy)"), "{}", lines[0]);
        assert!(lines[0].contains("idle or outside our brackets 8.0"), "{}", lines[0]);
        assert!(lines[0].contains("graphics 10.00 (45%)"), "{}", lines[0]);
        assert!(lines[0].contains("preludes+gaps (uploads, refresh copies) 3.00"), "{}", lines[0]);
        assert!(lines[0].contains("card compare 2.00"), "{}", lines[0]);
        assert!(lines[0].contains("not in any group 0.00"), "{}", lines[0]);
        // No preludes stamped: the gaps are the whole 3 ms, over 0 lists.
        assert!(lines[1].contains("preludes' own time (transitions, depth twin copies, texture uploads) 0.00 in 0 preludes"), "{}", lines[1]);
        assert!(lines[1].contains("gaps between a submission's lists 3.00"), "{}", lines[1]);
    }

    #[test]
    fn the_preludes_own_stamps_split_the_gaps() {
        let mut input = Input::default();
        // 1 tick = 1 us here (1000 ticks a ms), one frame.
        input.lists = 30_000;
        input.submissions = 34_000;
        input.list_count = 100;
        input.preludes = 1_000;
        input.prelude_count = 100;
        input.compare = 1_500;
        let lines = report(&input, 40_000, 1000.0, 1.0);
        assert!(lines[0].contains("preludes+gaps (uploads, refresh copies) 4.00"), "{}", lines[0]);
        assert!(lines[1].contains("1.00 in 100 preludes (10.0 us each)"), "{}", lines[1]);
        assert!(lines[1].contains("gaps between a submission's lists 3.00 over 200 lists and preludes (15.0 us a list)"), "{}", lines[1]);
        assert!(lines[1].contains("card compare 1.50"), "{}", lines[1]);
    }

    #[test]
    fn the_card_time_by_side_is_the_lines_own() {
        let mut input = Input::default();
        // 1 tick = 1 ms, two frames.
        input.parts[Part::Graphics.index()] = 20;
        input.parts[Part::Compute.index()] = 8;
        input.parts[Part::Builder.index()] = 2;
        input.parts[Part::Clamp.index()] = 4;
        input.parts[Part::Upscaler.index()] = 2;
        input.lists = 36;
        input.submissions = 40;
        input.compare = 2;
        let c = card_time(&input, 1.0, 2.0);
        assert_eq!(c.busy, 21.0);
        assert_eq!((c.title, c.graphics, c.compute, c.builder, c.rt), (15.0, 10.0, 4.0, 1.0, 0.0));
        // Clamps 2, gaps (40 - 36) / 2 = 2, compare 1; the upscaler is neither side.
        assert_eq!(c.ours, 5.0);
        let lines = report(&input, 50, 1.0, 2.0);
        assert!(lines[0].contains("card busy 21.0"), "{}", lines[0]);
        assert!(lines[0].contains("| title 15.0 ms"), "{}", lines[0]);
        assert!(lines[0].contains("| ours 5.0 ms"), "{}", lines[0]);
    }
}
