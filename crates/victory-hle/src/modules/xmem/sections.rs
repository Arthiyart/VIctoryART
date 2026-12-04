//! Sections for big allocations only (`VICTORY_SECTION_BIG=1`, off by
//! default), and what the sections and the title's mapping calls look like
//! (`VICTORY_SECTION_STATS=1`, or with `VICTORY_SECTION_BIG=1`).
//!
//! `VICTORY_SECTION_BIG=1`: an allocation of physical pages of more than
//! 256 MiB is cut into sections of `VICTORY_SECTION_MB` MiB (64 unless set;
//! 0: no cut); an allocation of 256 MiB or less, or no bigger than a 32-bit
//! graphics reservation the title made ([`super::LOW_RESERVATIONS`]), stays
//! one section. Unlike `VICTORY_SECTION_MB` alone (every allocation cut,
//! refused with renderer port 1), this works with `VICTORY_PORT_CONSTANTS=1`.
//!
//! Why: the title asks for its 6.1 GiB pool in one call and maps it a 64 KiB
//! page at a time: one section with views by the hundred thousand. The host
//! keeps a section's views in one list under one lock; when it moves pages
//! about (rebuilding large pages, trimming) it walks that list for each page,
//! 1 to 4 ms a page with the pool's views, and every map and unmap of the
//! title's waits for it: our THIN threads then stand at the mapping lock
//! (Knowledge "Run-to-run variance"). A section of 64 MiB has 1024 pages, so
//! at most some thousand views.
//!
//! Why renderer port 1 is untouched: everything it needs in one section is
//! the title's 32-bit graphics heap, 185 MB whose pages come from ONE
//! `XMemAllocatePhysicalPages` of that size (`victory_gpu`'s `port` names the
//! routine): 185 MB is under 256 MiB, and an allocation no bigger than a known
//! 32-bit reservation stays whole whatever its size, so [`super::arrange`]
//! finds one section as big as the reservation and gives its slices in
//! address order, and the GPU side opens that one stretch as a heap. The
//! rest of port 1 (`port.rs`) only takes memory below 4 GiB, the 32-bit heap.
//! What goes by sections elsewhere is as with `VICTORY_SECTION_MB`: a run of
//! pages for a mapping ends at a section's end ([`super::runs`]), and a range
//! over a cut is in no whole view (`victory_gpu`'s `inplace::beside`), and is
//! copied as before. Hot memory in place (`VICTORY_PORT_HOT`, off, lost) of a
//! pool buffer over a cut would be refused ("not one stretch of a section").
//!
//! From ReTerryDavis/ReVIctory 054bf1e925 (FeelsGoodMan2, PR #3, merged
//! 7f2fcea181; `VICTORY_SECTION_MB` with `ONE_SECTION` and
//! `section_lengths`), also in Androtim/MiniVI 7fa2a818bc.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, Weak};

use super::{LOW_RESERVATIONS, MIB, PAGE, Section};

/// Allocations of at most this many pages stay one section.
pub(super) const ONE_SECTION: usize = 256 * MIB / PAGE;

/// MiB of a section of a big allocation when `VICTORY_SECTION_MB` is unset.
const BIG_MB_DEFAULT: usize = 64;

/// The pages of a section of a big allocation (`VICTORY_SECTION_BIG=1`;
/// `usize::MAX` with `VICTORY_SECTION_MB=0`), `None`: the switch is off (or
/// under Wine, where a section is a sparse file with no list of views).
#[cfg(not(test))]
pub(super) fn big() -> Option<usize> {
    static BIG: LazyLock<Option<usize>> = LazyLock::new(|| {
        if !std::env::var("VICTORY_SECTION_BIG").is_ok_and(|v| v.trim() == "1") || super::on_wine() {
            return None;
        }
        let most = most_pages(std::env::var("VICTORY_SECTION_MB").ok().as_deref());
        tracing::info!(
            mb = if most == usize::MAX { 0 } else { most * PAGE / MIB },
            whole_mb = ONE_SECTION * PAGE / MIB,
            "physical pages: allocations over 256 MiB are cut into sections of this many MiB, smaller ones and the 32-bit heap stay one (VICTORY_SECTION_BIG; mb 0: no cut)"
        );
        Some(most)
    });
    *BIG
}

/// [`big`]'s pages for a value of `VICTORY_SECTION_MB`: whole MiB, 64 unset,
/// `usize::MAX` (no cut) for 0 or not a number.
pub(super) fn most_pages(mb: Option<&str>) -> usize {
    let mb = match mb {
        None => BIG_MB_DEFAULT,
        Some(mb) => mb.trim().parse::<usize>().unwrap_or(0),
    };
    match mb.saturating_mul(MIB / PAGE) {
        0 => usize::MAX,
        pages => pages,
    }
}

/// The most pages of each section of an allocation of `n` pages: `most`,
/// or `usize::MAX` (one section) when it is no bigger than `whole` pages or
/// than a section.
pub(super) fn pages_for(n: usize, most: usize, whole: usize) -> usize {
    if most == 0 || n <= whole || n <= most { usize::MAX } else { most }
}

/// The most pages an allocation has and stays one section: `base`, or more
/// if the title reserved more 32-bit graphics memory (its heap) than that.
pub(super) fn whole_up_to(base: usize) -> usize {
    LOW_RESERVATIONS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|&(_, bytes)| bytes.div_ceil(PAGE))
        .fold(base, usize::max)
}

/// Whether sections and mapping calls are counted and told: with
/// `VICTORY_SECTION_BIG=1`, or `VICTORY_SECTION_STATS=1` (to see the same
/// line with one section an allocation).
pub(super) fn stats_on() -> bool {
    #[cfg(test)]
    {
        true
    }
    #[cfg(not(test))]
    {
        static ON: LazyLock<bool> = LazyLock::new(|| {
            big().is_some() || std::env::var("VICTORY_SECTION_STATS").is_ok_and(|v| v.trim() == "1")
        });
        *ON
    }
}

/// Every section made while counting (dead ones pruned now and then).
static LIVE: Mutex<Vec<Weak<Section>>> = Mutex::new(Vec::new());

/// Since the start: sections made, allocations cut. Since the last line:
/// mapping calls, their nanoseconds, the longest one's.
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// The sections of one allocation, made ([`stats_on`]).
pub(super) fn made(sections: &[Arc<Section>]) {
    COUNTS[0].fetch_add(sections.len() as u64, Ordering::Relaxed);
    if sections.len() > 1 {
        COUNTS[1].fetch_add(1, Ordering::Relaxed);
        tracing::info!(
            mb = sections.iter().map(|s| s.pages).sum::<usize>() * PAGE / MIB,
            sections = sections.len(),
            section_mb = sections[0].pages * PAGE / MIB,
            "title pages in several sections, so that none has too many views (VICTORY_SECTION_BIG)"
        );
    }
    let mut live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    if live.len() >= 4096 {
        live.retain(|s| s.strong_count() > 0);
    }
    live.extend(sections.iter().map(Arc::downgrade));
}

/// A view of `section` mapped (`true`) or unmapped ([`stats_on`]).
pub(super) fn viewed(section: &Section, mapped: bool) {
    if mapped {
        section.views.fetch_add(1, Ordering::Relaxed);
    } else {
        // Saturating: a view noted before counting began is never one.
        let _ = section.views.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_sub(1));
    }
}

/// When the last line was told (nanoseconds since [`EPOCH`]).
static LAST: AtomicU64 = AtomicU64::new(0);
static EPOCH: LazyLock<std::time::Instant> = LazyLock::new(std::time::Instant::now);

/// Seconds between two lines.
const EVERY_S: u64 = 10;

/// A mapping call of the title's (or a group of the GPU's page mappings)
/// took `ns`, from before the mappings' lock to after it ([`stats_on`]).
/// Every [`EVERY_S`] seconds a line says how the sections stand.
pub(super) fn mapped(ns: u64) {
    COUNTS[2].fetch_add(1, Ordering::Relaxed);
    COUNTS[3].fetch_add(ns, Ordering::Relaxed);
    COUNTS[4].fetch_max(ns, Ordering::Relaxed);
    let now = EPOCH.elapsed().as_nanos() as u64;
    let last = LAST.load(Ordering::Relaxed);
    if last == 0 {
        let _ = LAST.compare_exchange(0, now.max(1), Ordering::Relaxed, Ordering::Relaxed);
        return;
    }
    let span = now.saturating_sub(last);
    if span < EVERY_S * 1_000_000_000 || LAST.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let calls = COUNTS[2].swap(0, Ordering::Relaxed);
    let held = COUNTS[3].swap(0, Ordering::Relaxed) as f64 / 1e6;
    let longest = COUNTS[4].swap(0, Ordering::Relaxed) as f64 / 1e6;
    let views: Vec<usize> = {
        let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        live.iter().filter_map(Weak::upgrade).map(|s| s.views.load(Ordering::Relaxed)).collect()
    };
    let all: usize = views.iter().sum();
    let most = views.iter().copied().max().unwrap_or(0);
    let per_s = held / (span as f64 / 1e9);
    tracing::info!(
        "title memory sections (VICTORY_SECTION_BIG / VICTORY_SECTION_STATS): {} live of {} made ({} allocations cut); \
         views {all}, most in one section {most}, mean {:.0}; the title's mapping calls {calls} in {:.1} s, \
         {per_s:.2} ms held per second ({:.2} ms per 33.3 ms frame), longest {longest:.2} ms",
        views.len(),
        COUNTS[0].load(Ordering::Relaxed),
        COUNTS[1].load(Ordering::Relaxed),
        if views.is_empty() { 0.0 } else { all as f64 / views.len() as f64 },
        span as f64 / 1e9,
        per_s * 0.0333,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_allocations_over_the_whole_size_are_cut() {
        // From ReTerryDavis/ReVIctory 054bf1e925 (`section_lengths`).
        assert_eq!(pages_for(5, 2, 0), 2);
        assert_eq!(pages_for(2, 2, 0), usize::MAX);
        assert_eq!(pages_for(5, 2, 5), usize::MAX, "no bigger than the whole size");
        assert_eq!(pages_for(6, 2, 5), 2);
        assert_eq!(pages_for(5, 0, 0), usize::MAX);
        assert_eq!(pages_for(5, usize::MAX, 0), usize::MAX);
        // The title's 185 MB heap stays one; its 6.1 GiB pool is cut by 64 MiB.
        let most = most_pages(None);
        assert_eq!(most, 1024);
        assert_eq!(pages_for(185 * MIB / PAGE, most, ONE_SECTION), usize::MAX);
        assert_eq!(pages_for(ONE_SECTION, most, ONE_SECTION), usize::MAX);
        assert_eq!(pages_for(ONE_SECTION + 1, most, ONE_SECTION), most);
        assert_eq!(pages_for(6246 * MIB / PAGE, most, ONE_SECTION), most);
        assert_eq!(most_pages(Some("0")), usize::MAX);
        assert_eq!(most_pages(Some("off")), usize::MAX);
        assert_eq!(most_pages(Some(" 16 ")), 256);
    }
}
