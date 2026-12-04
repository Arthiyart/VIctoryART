//! Tables read far more often than written, by the threads that translate
//! the title's lists (`VICTORY_SHADOW_SHARDED`), and a small table a thread
//! keeps of answers by key (`VICTORY_PLACED_SEEN`, `crate::resource`'s
//! `texture_at`).
//!
//! From Androtim/MiniVI 5bfc066cdd (PR #331, by PiloteCode:
//! `VICTORY_SHADOW_SHARDED`, `VICTORY_PLACED_SEEN`, its `listcpu.rs`;
//! GPL-3.0-or-later), adapted: the switches are off unless `1`, read once
//! for the run, and with a switch off the table is one `RwLock`, taken
//! exactly as before. Upstream measured the list threads' processor time
//! 16 ms a frame less with its three cuts on (32 logical processors).
//!
//! Why: a plain lock taken for reading is still a write, to the lock's own
//! word, so every reader takes that line of memory from the core that took
//! it last (offline in this tree, `thin_bench`: a lock taken for reading
//! and a table looked at, 15 ns on one thread, 460 on 8). With the switch on
//! a reader takes one of [`SHARDS`] locks, its thread's, each on lines of
//! its own; a writer takes all of them, in order. Unlike `crate::sharded`, a
//! thread that reads again while it reads takes no lock again: the one its
//! first read took stays held until its last read guard goes (taking a read
//! lock it holds already would wait behind a writer waiting for that lock,
//! who waits for it: `std`'s `RwLock` lets no new reader past a waiting
//! writer; and a writer waiting between two different shards would wait
//! forever).

use std::cell::{RefCell, UnsafeCell};
use std::sync::{LockResult, RwLock, RwLockReadGuard, RwLockWriteGuard, TryLockError};

/// `VICTORY_SHADOW_SHARDED=1` (off by default): the tables of the host
/// copies of title memory (`crate::shadow`'s `BUFFERS`, the title's buffers,
/// and `LOOSE`, the windows of memory outside them), which every list
/// thread reads for every buffer a draw names (`shadow::lookup`, 3 ms a
/// frame of each list thread's own time in profile t59), are read under a
/// lock of the reading thread's own ([`ReadMostly`]) instead of one lock
/// all of them share. From Androtim/MiniVI 5bfc066cdd
/// (`VICTORY_SHADOW_SHARDED`). Offline (`thin_bench::read_mostly_bench`,
/// a B-tree of 20,000 buffers looked at): 105-146 ns of processor time a
/// look on 8 to 16 threads against 260-790 under one lock (on one thread
/// 85-142 against 53-77: the thread's lock is found through its locals,
/// and a writer takes 16 locks).
pub(crate) fn shadow_sharded() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_SHADOW_SHARDED");
        if on {
            tracing::info!("host copies' tables read under per-thread locks (VICTORY_SHADOW_SHARDED=1)");
        }
        on
    })
}

/// `VICTORY_PLACED_SEEN=1` (off by default): a thread remembers the
/// textures it was given for views of placed memory (`crate::resource`'s
/// `texture_at`: an address and a resource description) and takes a
/// remembered one without the table of them (and without the tables in
/// front of it, `VICTORY_PLACED_SHARDS`), which every list thread locked
/// for every such view a draw read. A texture made for a place and a
/// description is kept for the run (the table is only ever added to), so a
/// remembered answer stays the table's. From Androtim/MiniVI 5bfc066cdd
/// (`VICTORY_PLACED_SEEN`).
#[cfg(windows)]
pub(crate) fn placed_seen() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_PLACED_SEEN");
        if on {
            tracing::info!("placed textures remembered per thread (VICTORY_PLACED_SEEN=1)");
        }
        on
    })
}

/// The locks readers are spread over with the switch on (off: the first
/// alone).
const SHARDS: usize = 16;

/// [`ReadMostly`]s there may be ([`ReadMostly::new`]'s `id`): 0 and 1 the
/// host copies of title memory, 2 and 3 tests'.
const READ_MOSTLY: usize = 4;

/// A lock on a cache line of its own (and its neighbour's: the processor
/// fetches lines in pairs).
#[repr(align(128))]
struct Padded(RwLock<()>);

/// Which of [`SHARDS`] this thread reads under (threads take numbers in
/// turn).
fn shard() -> usize {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    thread_local! {
        static MINE: usize = NEXT.fetch_add(1, Relaxed) % SHARDS;
    }
    MINE.with(|m| *m)
}

/// The read lock a thread holds on a [`ReadMostly`] for all the read guards
/// of it the thread holds (switch on): taken by the first of them, let go
/// when the last goes (in whatever order they go).
struct Held {
    /// The [`ReadMostly`] (its address: its `id` is one by agreement only).
    of: usize,
    /// Its read guards this thread holds.
    guards: u32,
    _lock: RwLockReadGuard<'static, ()>,
}

thread_local! {
    /// By [`ReadMostly`] (its `id`): the read lock this thread holds on it.
    static HELD: RefCell<[Option<Held>; READ_MOSTLY]> = const { RefCell::new([const { None }; READ_MOSTLY]) };
}

/// Something read far more often than written, by many threads at once.
/// With `sharded` (its switch, read once by the caller: it must not turn
/// while the run lasts) a reader takes the lock of its own thread among
/// [`SHARDS`] and a writer all of them; without, one `RwLock`, as a plain
/// `std::sync::RwLock` (a lock taken poisoned is taken as it is, as the
/// tables' callers did: `read` and `write` give `Ok` always).
pub(crate) struct ReadMostly<T> {
    locks: [Padded; SHARDS],
    data: UnsafeCell<T>,
    sharded: fn() -> bool,
    id: usize,
}

// SAFETY: the data is reached only through the guards, a reader's under a
// lock every writer takes for writing, a writer's under all of them.
unsafe impl<T: Send> Send for ReadMostly<T> {}
// SAFETY: as above; readers on several threads share `&T`.
unsafe impl<T: Send + Sync> Sync for ReadMostly<T> {}

impl<T> ReadMostly<T> {
    /// `id`: a number of its own below [`READ_MOSTLY`].
    pub(crate) const fn new(data: T, sharded: fn() -> bool, id: usize) -> Self {
        assert!(id < READ_MOSTLY);
        Self { locks: [const { Padded(RwLock::new(())) }; SHARDS], data: UnsafeCell::new(data), sharded, id }
    }

    /// Shared access (never an `Err`: the form keeps `std`'s callers).
    pub(crate) fn read(&'static self) -> LockResult<ReadGuard<'static, T>> {
        Ok(self
            .reading(|lock| Some(lock.read().unwrap_or_else(|e| e.into_inner())))
            .expect("a read that waits is always given its lock"))
    }

    /// [`Self::read`] if no writer holds or waits for the lock it would take
    /// (or this thread holds a read guard of it already, switch on).
    pub(crate) fn try_read(&'static self) -> Option<ReadGuard<'static, T>> {
        self.reading(|lock| match lock.try_read() {
            Ok(held) => Some(held),
            Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        })
    }

    fn reading(
        &'static self,
        take: impl FnOnce(&'static RwLock<()>) -> Option<RwLockReadGuard<'static, ()>>,
    ) -> Option<ReadGuard<'static, T>> {
        // SAFETY (the data of every guard below): a read lock is held, by
        // the guard or by this thread's table, that every writer takes for
        // writing, until the guard goes.
        if !(self.sharded)() {
            let own = take(&self.locks[0].0)?;
            return Some(ReadGuard { own: Some(own), id: self.id, data: unsafe { &*self.data.get() }, _here: std::marker::PhantomData });
        }
        let me = std::ptr::from_ref(self).addr();
        let id = self.id;
        // Some(true): this thread holds a read of it (one guard more);
        // Some(false): none. None: the thread's locals are gone (it is
        // ending) or another table has this `id`: the guard keeps a lock of
        // its own.
        let mine = HELD
            .try_with(|held| match &mut held.borrow_mut()[id] {
                Some(h) if h.of == me => {
                    h.guards += 1;
                    Some(true)
                }
                Some(_) => None,
                None => Some(false),
            })
            .ok()
            .flatten();
        if mine == Some(true) {
            return Some(ReadGuard { own: None, id, data: unsafe { &*self.data.get() }, _here: std::marker::PhantomData });
        }
        let mut own = Some(take(&self.locks[shard()].0)?);
        if mine == Some(false) {
            let _ = HELD.try_with(|held| {
                let mut held = held.borrow_mut();
                if held[id].is_none() {
                    held[id] = own.take().map(|lock| Held { of: me, guards: 1, _lock: lock });
                }
            });
        }
        Some(ReadGuard { own, id, data: unsafe { &*self.data.get() }, _here: std::marker::PhantomData })
    }

    /// The locks a writer takes: all, or (switch off) the one.
    fn all(&self) -> usize {
        if (self.sharded)() { SHARDS } else { 1 }
    }

    /// Sole access (never an `Err`, as [`Self::read`]).
    #[allow(clippy::result_large_err)] // (Never an `Err`: the form is `std`'s.)
    pub(crate) fn write(&self) -> LockResult<WriteGuard<'_, T>> {
        let mut locks = [const { None }; SHARDS];
        for (at, slot) in locks.iter_mut().enumerate().take(self.all()) {
            *slot = Some(self.locks[at].0.write().unwrap_or_else(|e| e.into_inner()));
        }
        // SAFETY: every lock a reader may take is held for writing.
        Ok(WriteGuard { _locks: locks, data: unsafe { &mut *self.data.get() } })
    }

    /// [`Self::write`] if no reader or writer holds any of the locks now.
    pub(crate) fn try_write(&self) -> Option<WriteGuard<'_, T>> {
        let mut locks = [const { None }; SHARDS];
        for (at, slot) in locks.iter_mut().enumerate().take(self.all()) {
            match self.locks[at].0.try_write() {
                Ok(guard) => *slot = Some(guard),
                Err(TryLockError::Poisoned(e)) => *slot = Some(e.into_inner()),
                // (Those taken are let go as `locks` drops.)
                Err(TryLockError::WouldBlock) => return None,
            }
        }
        // SAFETY: as in `write`.
        Some(WriteGuard { _locks: locks, data: unsafe { &mut *self.data.get() } })
    }
}

/// [`ReadMostly::read`]'s guard (never sent to another thread: it may be
/// one of the guards its thread's table holds the lock for).
pub(crate) struct ReadGuard<'a, T> {
    /// The lock, when the guard holds one of its own (else [`HELD`] does).
    own: Option<RwLockReadGuard<'a, ()>>,
    id: usize,
    data: &'a T,
    _here: std::marker::PhantomData<*const ()>,
}

impl<T> Drop for ReadGuard<'_, T> {
    fn drop(&mut self) {
        if self.own.is_some() {
            // (Its lock goes with it.)
            return;
        }
        let id = self.id;
        // The thread's last guard of it lets the lock go, once the table is
        // let be. (While the thread ends its table may be gone already, and
        // the lock with it.)
        let last = HELD.try_with(|held| {
            let mut held = held.borrow_mut();
            let h = held[id].as_mut()?;
            h.guards -= 1;
            if h.guards == 0 { held[id].take() } else { None }
        });
        drop(last);
    }
}

impl<T> std::ops::Deref for ReadGuard<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.data
    }
}

/// [`ReadMostly::write`]'s guard.
pub(crate) struct WriteGuard<'a, T> {
    _locks: [Option<RwLockWriteGuard<'a, ()>>; SHARDS],
    data: &'a mut T,
}

impl<T> std::ops::Deref for WriteGuard<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.data
    }
}

impl<T> std::ops::DerefMut for WriteGuard<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        self.data
    }
}

/// A small table a thread keeps of answers by key: one place a key (by its
/// hash), the last answer put there wins. `N` is a power of two.
pub(crate) struct Remembered<K, V, const N: usize> {
    places: Vec<Option<(K, V)>>,
}

impl<K: PartialEq + Copy, V: Copy, const N: usize> Remembered<K, V, N> {
    pub(crate) const fn new() -> Self {
        Self { places: Vec::new() }
    }

    /// The answer kept for `key` (whose hash is `hash`), if any.
    #[inline]
    pub(crate) fn get(&self, hash: u64, key: &K) -> Option<V> {
        match self.places.get(Self::at(hash))? {
            Some((k, v)) if k == key => Some(*v),
            _ => None,
        }
    }

    /// Keeps `value` for `key`.
    pub(crate) fn put(&mut self, hash: u64, key: K, value: V) {
        if self.places.is_empty() {
            self.places.resize_with(N, || None);
        }
        let at = Self::at(hash);
        self.places[at] = Some((key, value));
    }

    #[inline]
    fn at(hash: u64) -> usize {
        const { assert!(N.is_power_of_two()) };
        (hash.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as usize & (N - 1)
    }
}

/// A hash of words, for [`Remembered`]: two multiplications a word.
#[inline]
pub(crate) fn hash_words(seed: u64, words: &[u32]) -> u64 {
    let mut h = seed ^ 0x243F_6A88_85A3_08D3;
    for &w in words {
        h = (h ^ u64::from(w)).wrapping_mul(0x0000_0100_0000_01B3).rotate_left(23);
    }
    h
}

/// Counts for log lines kept on the threads that count, and added to
/// [`TALLIES`] 256 at a time: a count added at once by every list thread
/// would share a line of memory between them, which is what this module
/// takes away. [`PLACED_HITS`] and on name them.
static TALLIES: [std::sync::atomic::AtomicU64; 9] = [const { std::sync::atomic::AtomicU64::new(0) }; 9];

/// Placed textures answered from a thread's own table, and asked of the
/// shared ones (`VICTORY_PLACED_SEEN`).
pub(crate) const PLACED_HITS: usize = 0;
pub(crate) const PLACED_MISSES: usize = 1;
/// `crate::descriptor::host`'s list views (`VICTORY_LIST_VIEWS_FRAME`):
/// taken that another recording made, thrown away within a frame, taken
/// again in their recording, made.
pub(crate) const VIEWS_OTHER: usize = 2;
pub(crate) const VIEWS_THROWN: usize = 3;
pub(crate) const VIEWS_AGAIN: usize = 4;
pub(crate) const VIEWS_MADE: usize = 5;
/// Constant views made in place (`VICTORY_DIRECT_DYNAMIC_CBV`), descriptors
/// copied batched and the calls that copied them
/// (`VICTORY_LIST_COPIES_BATCHED`).
pub(crate) const DIRECT_CBV: usize = 6;
pub(crate) const COPIES: usize = 7;
pub(crate) const COPY_CALLS: usize = 8;

/// [`tally`] of `n` at once.
#[inline]
pub(crate) fn tally_n(which: usize, n: u16) {
    for _ in 0..n {
        tally(which);
    }
}

thread_local! {
    static PENDING: std::cell::Cell<[u16; 9]> = const { std::cell::Cell::new([0; 9]) };
}

/// One more of count `which` (below 9).
#[inline]
pub(crate) fn tally(which: usize) {
    let _ = PENDING.try_with(|p| {
        let mut n = p.get();
        n[which] += 1;
        if n[which] >= 256 {
            TALLIES[which].fetch_add(u64::from(n[which]), std::sync::atomic::Ordering::Relaxed);
            n[which] = 0;
        }
        p.set(n);
    });
}

/// Count `which` since the last take (up to 255 a thread still on it).
pub(crate) fn take(which: usize) -> u64 {
    TALLIES[which].swap(0, std::sync::atomic::Ordering::Relaxed)
}

/// For the frame-rate line, with either switch on: what the switches of
/// this module did. Their effect on the list threads' time shows in the
/// list translation line (`crate::list::thin::line`: "us a call").
#[cfg(windows)]
pub(crate) fn line(frames: f64) {
    let (sharded, seen) = (shadow_sharded(), placed_seen());
    if !sharded && !seen {
        return;
    }
    let hits = take(PLACED_HITS) as f64 / frames;
    let misses = take(PLACED_MISSES) as f64 / frames;
    tracing::info!(
        "list lookups: placed textures per frame {hits:.0} from a thread's own table, {misses:.0} asked of the shared ones          ({:.1}% remembered); host copies' tables read under per-thread locks: {}          (VICTORY_PLACED_SEEN={}, VICTORY_SHADOW_SHARDED={})",
        if hits + misses > 0.0 { 100.0 * hits / (hits + misses) } else { 0.0 },
        if sharded { "yes" } else { "no" },
        u8::from(seen),
        u8::from(sharded),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering::Relaxed;

    #[test]
    fn a_remembered_answer_is_the_one_put_for_that_key() {
        let mut r: Remembered<(u64, [u32; 14]), usize, 64> = Remembered::new();
        let key = (0x10_0000, [3; 14]);
        let h = hash_words(key.0, &key.1);
        assert_eq!(r.get(h, &key), None);
        r.put(h, key, 7);
        assert_eq!(r.get(h, &key), Some(7));
        // Another key that lands on the same place is not given its answer.
        let other = (0x20_0000, [3; 14]);
        assert_eq!(r.get(h, &other), None);
        // Keys that differ in one word never share an answer.
        for i in 0..14 {
            let mut k = key;
            k.1[i] ^= 1;
            assert_eq!(r.get(hash_words(k.0, &k.1), &k), None);
        }
    }

    fn on() -> bool {
        true
    }

    fn off() -> bool {
        false
    }

    /// Writers keep two words equal; readers, sharded and not, never see
    /// them differ, every write lands, reads nest; `try_write` and
    /// `try_read` give way to a holder and take the lock once it is free.
    #[test]
    fn readers_never_see_a_write_half_done() {
        static SHARDED: ReadMostly<(u64, u64)> = ReadMostly::new((0, 0), on, 2);
        static WHOLE: ReadMostly<(u64, u64)> = ReadMostly::new((0, 0), off, 3);
        const WRITES: u64 = 5_000;
        for pair_lock in [&SHARDED, &WHOLE] {
            let stop = std::sync::atomic::AtomicBool::new(false);
            std::thread::scope(|s| {
                let mut readers = Vec::new();
                for _ in 0..6 {
                    readers.push(s.spawn(|| {
                        let mut looks = 0u64;
                        while !stop.load(Relaxed) {
                            let pair = pair_lock.read().unwrap();
                            assert_eq!(pair.0, pair.1, "a write seen half done");
                            if (pair_lock.sharded)() {
                                // Read again while reading: no lock taken
                                // again, so no wait behind a writer waiting
                                // for the one held.
                                let again = pair_lock.read().unwrap();
                                assert_eq!(again.0, pair.0);
                            }
                            looks += 1;
                        }
                        looks
                    }));
                }
                let writers: Vec<_> = (0..2)
                    .map(|_| {
                        s.spawn(|| {
                            for _ in 0..WRITES {
                                let mut pair = pair_lock.write().unwrap();
                                pair.0 += 1;
                                std::hint::spin_loop();
                                pair.1 += 1;
                            }
                        })
                    })
                    .collect();
                for w in writers {
                    w.join().unwrap();
                }
                stop.store(true, Relaxed);
                for r in readers {
                    assert!(r.join().unwrap() > 0);
                }
            });
            let pair = pair_lock.read().unwrap();
            assert_eq!(*pair, (2 * WRITES, 2 * WRITES));
            assert!(pair_lock.try_write().is_none(), "a reader holds it");
            drop(pair);
            let mut pair = pair_lock.try_write().expect("nobody holds it");
            pair.0 += 1;
            pair.1 += 1;
            assert!(std::thread::scope(|s| s.spawn(|| pair_lock.try_read().is_none()).join().unwrap()), "a writer holds it");
            drop(pair);
            assert_eq!(*pair_lock.try_read().expect("nobody holds it"), (2 * WRITES + 1, 2 * WRITES + 1));
        }
    }

    /// Sharded: a thread that reads again while it reads, with a writer
    /// waiting for the lock it holds, reads at once; its guards let go in
    /// either order, the writer then writes. The threads are not scoped: if
    /// the read waited they would never end, and the test must.
    #[test]
    fn a_thread_reads_again_past_a_writer_waiting_for_it() {
        static ONE: ReadMostly<u64> = ReadMostly::new(0, on, 2);
        let (said, heard) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let base = *ONE.read().unwrap();
            let first = ONE.read().unwrap();
            let writer = std::thread::spawn(|| *ONE.write().unwrap() += 1);
            // (Time for the writer to come to the lock held and wait.)
            std::thread::sleep(std::time::Duration::from_millis(200));
            let again = ONE.read().unwrap();
            let _ = said.send(*again == *first && ONE.try_read().is_some());
            drop(first);
            assert_eq!(*again, base, "no write while a guard is held");
            drop(again);
            writer.join().unwrap();
            let _ = said.send(*ONE.read().unwrap() == base + 1);
        });
        let wait = std::time::Duration::from_secs(20);
        assert_eq!(heard.recv_timeout(wait), Ok(true), "the second read waited behind the writer");
        assert_eq!(heard.recv_timeout(wait), Ok(true), "the writer did not write once the reads were done");
    }
}
