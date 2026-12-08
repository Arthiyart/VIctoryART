//! Buffers the translating threads (`VICTORY_THIN`) would make, made ahead
//! by a thread of their own (`VICTORY_MADE_AHEAD=1`; off by default).
//!
//! The in-game sampling profile of run t74 (walking, 41.4 ms a frame) put
//! the eight `victory-list-N` threads at ~7 ms a frame, all of them, inside
//! one D3D12 entry that makes a resource (D3D12Core+0x61d6c): 1.0 ms each
//! in `NtGdiDdDDIWaitForSynchronizationObjectFromCpu` (the residency and
//! mapping waits of a new allocation, `Host::uav_buffer`'s
//! `buffer_resident` and `buffer_mapped`) and 0.17 ms in
//! `NtGdiDdDDICreateAllocation`. Their callers, from the raw stacks matched
//! to the build's layout (`HostList::batch_place` 0x6495ab and
//! `HostList::budget` 0x65534d, 0xbda2 apart as 0xbd80 in the build after):
//! - 4.0 ms: `take_batch_buffer`, an indirect batch buffer (256 KiB of the
//!   card's memory) made because the spare ones ran out;
//! - 1.6 ms: `HostList::make_card_budget` (`card_budget`), the 256-byte
//!   budget of a host list made new (the list pool, full at its cap, let
//!   older lists go with theirs);
//! - 1.0 ms: `Host::upload_buffer` for a list's upload (texture copies from
//!   buffers): `VICTORY_BUFFER_POOL` keeps them, but a list given back early
//!   (`VICTORY_LISTS_BACK_EARLY`, `HostList::take_held`) took its pooled
//!   uploads into `Held`, whose drop let them go: the pool's line said
//!   "3.0 made, 0.0 taken, 0.0 let go" every second of t78.
//!
//! A translating thread that stands in the kernel leaves its list
//! untranslated, and the submitting thread stands at "waits not met" for
//! it. With this switch:
//! - a thread of ours keeps [`stock`] batch buffers and budgets ready
//!   (made, resident and mapped as `Host::uav_buffer` makes them, in the
//!   common state), taken before one is made on a translating thread;
//! - a host list the pool lets go gives its budget to the ready ones and its
//!   batch buffers to the spare ones (once its submission ran: at once where
//!   it was dropped at once, after `retire`'s lag where it was retired);
//! - a `Held` gives its pooled uploads to `VICTORY_BUFFER_POOL` when it goes
//!   (after `retire`'s lag, as a reset does), as `Deferred::clear` does.
//!
//! Exact: every buffer handed out is one nothing else names (made for it, or
//! one whose list's submissions all ran), in the common state where a new
//! one starts; a budget is zeroed by each recording before its first clamp.
//! Under the commit's low line (`crate::commit::low`) nothing is made ahead,
//! and the valve that lets the spare batch buffers go lets the ready ones go.
//! `VICTORY_MADE_AHEAD=2`: the ready ones and the lists' leftovers only;
//! `=3`: the uploads given back only.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::{Deferred, Held, HostList};

/// The switch's value: 0 off, 1 all, 2 the ready buffers and the lists'
/// leftovers, 3 the uploads given back.
fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| mode_of(std::env::var("VICTORY_MADE_AHEAD").ok().as_deref()))
}

/// [`mode`] of a setting: `1`, `2`, `3`; anything else off.
fn mode_of(set: Option<&str>) -> u8 {
    match set.map(str::trim) {
        Some("1") => 1,
        Some("2") => 2,
        Some("3") => 3,
        _ => 0,
    }
}

/// Whether buffers are kept ready and lists' leftovers kept.
pub(crate) fn ready_on() -> bool {
    matches!(mode(), 1 | 2)
}

/// Whether a `Held` gives its pooled uploads back when it goes.
fn uploads_on() -> bool {
    matches!(mode(), 1 | 3)
}

/// How many of each kind are kept ready (`VICTORY_MADE_AHEAD_STOCK`, 8 by
/// default, 1 to 64): 2 MiB of the card's memory for the batch buffers.
fn stock() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| stock_of(std::env::var("VICTORY_MADE_AHEAD_STOCK").ok().as_deref()))
}

fn stock_of(set: Option<&str>) -> usize {
    set.and_then(|v| v.trim().parse::<usize>().ok()).filter(|&n| n > 0).map_or(8, |n| n.min(64))
}

/// The bytes of a budget (`HostList::make_card_budget`).
const BUDGET_BYTES: u64 = 256;

/// The bytes of an indirect batch buffer (`HostList::batch_place`).
fn batch_bytes() -> u64 {
    u64::from(super::BATCHES * crate::indirect::batch::JOBS * crate::indirect::batch::SLOT)
}

/// Ready buffers of one kind: up to `target` made ahead, up to twice that
/// with lists' leftovers.
struct Shelf<T> {
    items: Vec<T>,
}

impl<T> Shelf<T> {
    const fn new() -> Self {
        Self { items: Vec::new() }
    }

    /// How many to make for `target` ready.
    fn wanted(&self, target: usize) -> usize {
        target.saturating_sub(self.items.len())
    }

    fn take(&mut self) -> Option<T> {
        self.items.pop()
    }

    /// Put on the shelf, or given back if it holds twice `target` already.
    fn put(&mut self, item: T, target: usize) -> Option<T> {
        if self.items.len() >= 2 * target {
            return Some(item);
        }
        self.items.push(item);
        None
    }
}

/// A buffer on a shelf, touched by nobody.
struct Ready(ID3D12Resource);
// SAFETY: a D3D12 resource (free-threaded) nothing else names.
unsafe impl Send for Ready {}

/// The batch buffers and the budgets ready.
struct Stock {
    batches: Shelf<Ready>,
    budgets: Shelf<Ready>,
}

static STOCK: Mutex<Stock> = Mutex::new(Stock { batches: Shelf::new(), budgets: Shelf::new() });
/// Wakes the maker when something was taken.
static TAKEN: Condvar = Condvar::new();

/// Since the last line: batch buffers taken ready, made on the caller's
/// thread, taken from the spare ones; budgets taken ready, made on the
/// caller's thread; budgets and batch buffers kept from lists let go;
/// uploads given back by a `Held`; buffers the maker made and its
/// microseconds.
static STATS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
const BATCH_READY: usize = 0;
const BATCH_MADE: usize = 1;
const BATCH_SPARE: usize = 2;
const BUDGET_READY: usize = 3;
const BUDGET_MADE: usize = 4;
const KEPT_BUDGETS: usize = 5;
const KEPT_BATCHES: usize = 6;
const UPLOADS_BACK: usize = 7;
const MAKER_MADE: usize = 8;
const MAKER_US: usize = 9;

fn count(i: usize, n: u64) {
    STATS[i].fetch_add(n, Ordering::Relaxed);
}

fn stock_lock() -> std::sync::MutexGuard<'static, Stock> {
    STOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// The maker thread, started once with the first ask.
fn wake() {
    static STARTED: OnceLock<bool> = OnceLock::new();
    STARTED.get_or_init(|| std::thread::Builder::new().name("victory-made-ahead".into()).spawn(maker).is_ok());
    TAKEN.notify_one();
}

/// Keeps the shelves at [`stock`], one buffer at a time, out of the lock.
fn maker() {
    loop {
        let (batches, budgets) = {
            let shelves = stock_lock();
            let low = crate::commit::low();
            let wanted = if low { (0, 0) } else { (shelves.batches.wanted(stock()), shelves.budgets.wanted(stock())) };
            if wanted == (0, 0) {
                // (Woken by a take; now and then anyway, for the low line.)
                let _ = TAKEN.wait_timeout(shelves, std::time::Duration::from_millis(250));
                continue;
            }
            wanted
        };
        let Some(host) = super::host_if_made() else {
            std::thread::sleep(std::time::Duration::from_millis(100));
            continue;
        };
        let started = std::time::Instant::now();
        let mut made = 0;
        if batches > 0
            && let Some(buffer) = host.uav_buffer(batch_bytes())
        {
            super::name(&buffer, || format!("indirect batches {:#x} (made ahead)", batch_bytes()));
            made += 1;
            drop(stock_lock().batches.put(Ready(buffer), stock()));
        }
        if budgets > 0
            && let Some(buffer) = host.uav_buffer(BUDGET_BYTES)
        {
            super::name(&buffer, || "indirect budget (made ahead)".to_owned());
            made += 1;
            drop(stock_lock().budgets.put(Ready(buffer), stock()));
        }
        count(MAKER_MADE, made);
        count(MAKER_US, started.elapsed().as_micros() as u64);
        if made == 0 {
            // (Refused: the card or the commit is full; not again at once.)
            std::thread::sleep(std::time::Duration::from_millis(250));
        }
    }
}

/// A batch buffer of `size` bytes ready, for `take_batch_buffer` after the
/// spare ones ran out (`None`: made there, as before).
pub(super) fn batch(size: u64) -> Option<ID3D12Resource> {
    if !ready_on() || size != batch_bytes() {
        return None;
    }
    let taken = stock_lock().batches.take();
    wake();
    match taken {
        Some(Ready(buffer)) => {
            count(BATCH_READY, 1);
            Some(buffer)
        }
        None => {
            count(BATCH_MADE, 1);
            None
        }
    }
}

/// A batch buffer was taken from the spare ones (for the line).
pub(super) fn batch_from_spare() {
    if ready_on() {
        count(BATCH_SPARE, 1);
    }
}

/// A budget ready, for `HostList::make_card_budget` (`None`: made there).
pub(super) fn budget() -> Option<ID3D12Resource> {
    if !ready_on() {
        return None;
    }
    let taken = stock_lock().budgets.take();
    wake();
    match taken {
        Some(Ready(buffer)) => {
            count(BUDGET_READY, 1);
            Some(buffer)
        }
        None => {
            count(BUDGET_MADE, 1);
            None
        }
    }
}

/// Under the commit's floor (`trim_batch_buffers`): the ready ones go too.
pub(super) fn trim() {
    if !ready_on() {
        return;
    }
    let gone = {
        let mut shelves = stock_lock();
        (std::mem::take(&mut shelves.batches.items), std::mem::take(&mut shelves.budgets.items))
    };
    for Ready(buffer) in gone.0.into_iter().chain(gone.1) {
        super::retire_resource(buffer);
    }
}

/// What a host list whose submissions all ran keeps of its own that a new
/// list would make again: its budget to the ready ones, its batch buffers
/// (left in the common state by its close) to the spare ones.
fn keep_leftovers(list: &mut HostList) {
    // (A slot of a shared one, `VICTORY_SMALL_PACK`, goes back behind the
    // submissions running when it is dropped here.)
    if let Some(Some(super::pack::Small::Own(budget))) = list.card_budget.take() {
        if let Some(Ready(over)) = stock_lock().budgets.put(Ready(budget), stock()) {
            drop(over);
        } else {
            count(KEPT_BUDGETS, 1);
        }
    }
    let (buffers, left) = {
        let mut args = list.batch_args.lock().unwrap_or_else(|e| e.into_inner());
        (std::mem::take(&mut args.0), std::mem::take(&mut args.1))
    };
    if left == 0 && !buffers.is_empty() {
        count(KEPT_BATCHES, buffers.len() as u64);
        super::give_batch_buffers(buffers);
    }
}

/// A host list the pool does not keep (`crate::list::recycle`: its
/// submission ran), let go now: what it made for itself is kept first.
pub(crate) fn let_go_now(mut list: HostList) {
    if ready_on() {
        keep_leftovers(&mut list);
    }
    drop(list);
}

/// A host list the pool does not keep (`crate::list::recycle_landed`: its
/// flight landed), retired: what it made for itself is kept when the
/// retirement's lag is over.
pub(crate) fn let_go_retired(list: HostList) {
    if !ready_on() {
        super::retire(list);
        return;
    }
    struct Leftovers(HostList);
    impl Drop for Leftovers {
        fn drop(&mut self) {
            keep_leftovers(&mut self.0);
        }
    }
    super::retire(Leftovers(list));
}

/// `Held` goes (after `retire`'s lag: its list's submissions ran): its
/// pooled uploads go to `VICTORY_BUFFER_POOL`'s spare ones, as at a reset
/// (`Deferred::clear`: the upload references first, then the pooled ones).
fn give_uploads(deferred: &mut Deferred) {
    if deferred.pooled.is_empty() || !uploads_on() {
        return;
    }
    super::ALIVE[6].fetch_sub(deferred.uploads.len() as u64, Ordering::Relaxed);
    super::ALIVE[7].fetch_sub(deferred.upload_bytes, Ordering::Relaxed);
    deferred.uploads.clear();
    deferred.upload_bytes = 0;
    let pooled = std::mem::take(&mut deferred.pooled);
    count(UPLOADS_BACK, pooled.len() as u64);
    super::give_held(pooled);
}

impl Drop for Held {
    fn drop(&mut self) {
        give_uploads(&mut self._deferred);
    }
}

/// The line, every second, with the switch on.
pub(super) fn line(frames: f64) {
    if mode() == 0 {
        return;
    }
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Ordering::Relaxed) as f64).collect();
    let per = |i: usize| s[i] / frames;
    let (ready_b, ready_g) = {
        let shelves = stock_lock();
        (shelves.batches.items.len(), shelves.budgets.items.len())
    };
    tracing::info!(
        "made ahead per frame (VICTORY_MADE_AHEAD={}): indirect batch buffers {:.1} taken ready, {:.1} made on the translating \
         threads (a creation and its residency waits each), {:.1} from the spare ones; budgets {:.1} taken ready, {:.1} made \
         there; kept from lists let go {:.1} budgets, {:.1} batch buffers; list uploads given back by lists that ran {:.1}; \
         the maker made {:.1} in {:.2} ms; ready now {ready_b} batch buffers, {ready_g} budgets",
        mode(),
        per(BATCH_READY),
        per(BATCH_MADE),
        per(BATCH_SPARE),
        per(BUDGET_READY),
        per(BUDGET_MADE),
        per(KEPT_BUDGETS),
        per(KEPT_BATCHES),
        per(UPLOADS_BACK),
        per(MAKER_MADE),
        per(MAKER_US) / 1000.0,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_reads_its_values() {
        assert_eq!(mode_of(None), 0);
        assert_eq!(mode_of(Some("0")), 0);
        assert_eq!(mode_of(Some(" 1 ")), 1);
        assert_eq!(mode_of(Some("2")), 2);
        assert_eq!(mode_of(Some("3")), 3);
        assert_eq!(mode_of(Some("yes")), 0);
    }

    #[test]
    fn the_stock_is_eight_unless_set_and_at_most_64() {
        assert_eq!(stock_of(None), 8);
        assert_eq!(stock_of(Some("0")), 8);
        assert_eq!(stock_of(Some("x")), 8);
        assert_eq!(stock_of(Some("3")), 3);
        assert_eq!(stock_of(Some("1000")), 64);
    }

    #[test]
    fn a_shelf_wants_its_target_and_holds_twice_it_at_most() {
        let mut shelf = Shelf::new();
        assert_eq!(shelf.wanted(2), 2);
        assert_eq!(shelf.put(1, 2), None);
        assert_eq!(shelf.wanted(2), 1);
        assert_eq!(shelf.put(2, 2), None);
        assert_eq!(shelf.wanted(2), 0);
        // Leftovers beyond the target are kept, up to twice it.
        assert_eq!(shelf.put(3, 2), None);
        assert_eq!(shelf.put(4, 2), None);
        assert_eq!(shelf.put(5, 2), Some(5));
        assert_eq!(shelf.take(), Some(4));
        assert_eq!(shelf.wanted(2), 0);
    }

    #[test]
    fn a_batch_buffer_is_the_size_batch_place_asks_for() {
        assert_eq!(batch_bytes(), 256 << 10);
    }
}
