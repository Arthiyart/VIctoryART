//! Diagnostics: switches that change while the title runs, so that one run
//! measures both sides in the same scene. `VICTORY_AB=<seconds>,<switch>[,<switch>..]`:
//! every so many seconds, at a present, the next phase begins; switch number
//! n is on in the phases whose number has bit n, so that all combinations
//! come one after another, again and again. Each phase's frame times are
//! logged at its end (the frames of its first second left out). A switch
//! named here does not go by its own variable any more.
//!
//! With `VICTORY_GPU_SPLIT=1` too, each phase's line also gives the card's
//! time per frame ([`card`]): busy, the title's work by kind and ours. While
//! the frame waits on the submitting thread a card-side change shows in no
//! frame time; the card's time per phase is what tells such a switch
//! (`VICTORY_SCOPED_WAITS`, `VICTORY_BARRIER_FILTER`,
//! `VICTORY_TITLE_WAITS_TEST`), in one run and one scene.

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

struct Asked {
    seconds: f64,
    switches: Vec<String>,
}

fn parse(text: &str) -> Option<Asked> {
    let mut parts = text.split(',').map(str::trim);
    let seconds = parts.next()?.parse::<f64>().ok().filter(|s| *s > 1.0)?;
    let switches: Vec<String> = parts.filter(|s| !s.is_empty()).map(str::to_string).collect();
    (!switches.is_empty() && switches.len() <= 8).then_some(Asked { seconds, switches })
}

fn asked() -> Option<&'static Asked> {
    static ASKED: OnceLock<Option<Asked>> = OnceLock::new();
    ASKED.get_or_init(|| parse(&std::env::var("VICTORY_AB").ok()?)).as_ref()
}

/// The switches that are on now, a bit each.
static BITS: AtomicU32 = AtomicU32::new(0);

/// Whether `switch` is on now, if it is one of those that change.
pub(crate) fn pick(switch: &str) -> Option<bool> {
    bit(switch).map(on)
}

/// The number of `switch` among those that change. (`A+B` names switches
/// that change together, as one.)
pub(crate) fn bit(switch: &str) -> Option<u32> {
    Some(asked()?.switches.iter().position(|s| s.split('+').any(|one| one == switch))? as u32)
}

/// Whether the switch of that number is on now.
pub(crate) fn on(bit: u32) -> bool {
    BITS.load(Relaxed) >> bit & 1 != 0
}

/// The card's time of one split line ([`card`]), ms per frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Card {
    pub(crate) busy: f64,
    pub(crate) title: f64,
    pub(crate) graphics: f64,
    pub(crate) compute: f64,
    pub(crate) rt: f64,
    pub(crate) builder: f64,
    pub(crate) ours: f64,
}

/// The card's time summed over the phase under way: per-frame values
/// weighted by the frames each line covers.
#[derive(Default)]
struct CardSum {
    sum: Card,
    frames: f64,
    lines: u32,
    /// The next line spans the change of phase: left out.
    skip: bool,
}

static CARD: Mutex<CardSum> = Mutex::new(CardSum {
    sum: Card { busy: 0.0, title: 0.0, graphics: 0.0, compute: 0.0, rt: 0.0, builder: 0.0, ours: 0.0 },
    frames: 0.0,
    lines: 0,
    skip: true,
});

/// One split line's card time (`VICTORY_GPU_SPLIT`), `frames` frames:
/// summed for the phase under way. Nothing without `VICTORY_AB`.
pub(crate) fn card(c: Card, frames: f64) {
    if asked().is_none() || frames <= 0.0 {
        return;
    }
    add_card(&mut CARD.lock().unwrap_or_else(|e| e.into_inner()), c, frames);
}

fn add_card(acc: &mut CardSum, c: Card, frames: f64) {
    if std::mem::take(&mut acc.skip) {
        return;
    }
    let s = &mut acc.sum;
    s.busy += c.busy * frames;
    s.title += c.title * frames;
    s.graphics += c.graphics * frames;
    s.compute += c.compute * frames;
    s.rt += c.rt * frames;
    s.builder += c.builder * frames;
    s.ours += c.ours * frames;
    acc.frames += frames;
    acc.lines += 1;
}

/// The phase's card time as words for its line ("" when no split line
/// came), and the sums begun anew, the next line left out.
fn take_card(acc: &mut CardSum) -> String {
    let taken = std::mem::take(acc);
    acc.skip = true;
    if taken.frames <= 0.0 {
        return String::new();
    }
    let f = taken.frames;
    let s = taken.sum;
    format!(
        "; card ms/frame over {} split lines: busy {:.2}, title {:.2} (graphics {:.2}, compute {:.2}, RT {:.2}, BVH builder {:.2}), ours {:.2}",
        taken.lines,
        s.busy / f,
        s.title / f,
        s.graphics / f,
        s.compute / f,
        s.rt / f,
        s.builder / f,
        s.ours / f
    )
}

/// What the run has seen of the phase under way.
struct Phase {
    started: std::time::Instant,
    number: u64,
    began: std::time::Instant,
    last: std::time::Instant,
    drawn: u64,
    frames: Vec<f32>,
    draws: u64,
}

/// The frames' mean, median and nine tenths.
fn summary(frames: &mut [f32]) -> (f32, f32, f32) {
    if frames.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mean = frames.iter().sum::<f32>() / frames.len() as f32;
    frames.sort_by(f32::total_cmp);
    (mean, frames[frames.len() / 2], frames[frames.len() * 9 / 10])
}

/// The title's present ends on this thread. `change`: called when another
/// phase begins, before any switch changes, with what `switch` is and what it
/// will be.
pub(crate) fn presented(change: impl Fn(&str, bool, bool)) {
    let Some(asked) = asked() else {
        return;
    };
    static PHASE: Mutex<Option<Phase>> = Mutex::new(None);
    let now = std::time::Instant::now();
    let drawn = crate::draw::drawn();
    let mut phase = PHASE.lock().unwrap_or_else(|e| e.into_inner());
    let p = phase.get_or_insert_with(|| Phase {
        started: now,
        number: 0,
        began: now,
        last: now,
        drawn,
        frames: Vec::new(),
        draws: 0,
    });
    if (now - p.began).as_secs_f64() > 1.0 {
        p.frames.push((now - p.last).as_secs_f32() * 1000.0);
        p.draws += drawn.saturating_sub(p.drawn);
    }
    (p.last, p.drawn) = (now, drawn);
    let number = ((now - p.started).as_secs_f64() / asked.seconds) as u64;
    if number == p.number {
        return;
    }
    let bits = |number: u64| (number % (1 << asked.switches.len())) as u32;
    let (was, will) = (bits(p.number), bits(number));
    let (mean, median, most) = summary(&mut p.frames);
    let on: Vec<&str> = asked.switches.iter().enumerate().filter(|(n, _)| was >> n & 1 != 0).map(|(_, s)| s.as_str()).collect();
    let card = take_card(&mut CARD.lock().unwrap_or_else(|e| e.into_inner()));
    tracing::info!(
        "A/B phase {} bits {was} on [{}]: {} frames, mean {mean:.1} ms, median {median:.1}, p90 {most:.1}, {:.0} draws a frame{card}",
        p.number,
        on.join(" "),
        p.frames.len(),
        p.draws as f64 / p.frames.len().max(1) as f64
    );
    for (n, switch) in asked.switches.iter().enumerate() {
        change(switch, was >> n & 1 != 0, will >> n & 1 != 0);
    }
    BITS.store(will, Relaxed);
    (p.number, p.began, p.draws) = (number, now, 0);
    p.frames.clear();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switches_and_seconds_are_read_and_frames_summed_up() {
        let a = parse("10, VICTORY_A,VICTORY_B").unwrap();
        assert_eq!((a.seconds, a.switches), (10.0, vec!["VICTORY_A".to_string(), "VICTORY_B".to_string()]));
        assert!(parse("10").is_none());
        assert!(parse("x,VICTORY_A").is_none());
        assert!(parse("0,VICTORY_A").is_none());
        assert_eq!(summary(&mut [30.0, 10.0, 20.0]), (20.0, 20.0, 30.0));
        assert_eq!(summary(&mut []), (0.0, 0.0, 0.0));
        assert_eq!(pick("VICTORY_NONE_SUCH"), None);
    }

    #[test]
    fn the_card_time_of_a_phase_is_weighted_by_frames_and_its_first_line_left_out() {
        let mut acc = CardSum { skip: true, ..CardSum::default() };
        let line = |busy: f64, title: f64| Card { busy, title, graphics: title / 2.0, compute: title / 2.0, ours: busy - title, ..Card::default() };
        // The line spanning the change of phase.
        add_card(&mut acc, line(99.0, 99.0), 30.0);
        add_card(&mut acc, line(30.0, 24.0), 30.0);
        add_card(&mut acc, line(27.0, 21.0), 10.0);
        let words = take_card(&mut acc);
        // busy (30*30 + 27*10) / 40 = 29.25; title (24*30 + 21*10) / 40 = 23.25.
        assert!(words.contains("over 2 split lines: busy 29.25, title 23.25 (graphics 11.6"), "{words}");
        assert!(words.contains("ours 6.00"), "{words}");
        // Begun anew, its first line left out again.
        assert!(acc.skip && acc.frames == 0.0);
        assert_eq!(take_card(&mut acc), "");
        add_card(&mut acc, line(30.0, 24.0), 30.0);
        assert_eq!(take_card(&mut acc), "");
    }
}
