//! A reader-writer lock whose readers do not share a line of memory
//! (`VICTORY_THIN_LEAN=1`, [`crate::list::lean`]; off: one lock, as a plain
//! `RwLock`).
//!
//! Why: a plain lock taken for reading is still a write, to the lock's own
//! word, so every reader takes that line of memory from the core that took
//! it last. Tables looked up by every slot of every draw on 8 to 16 threads
//! that translate lists paid that per look (offline, `thin_bench`: a lock
//! taken for reading and a table looked at, 15 ns on one thread, 460 on 8,
//! 1000 on 16, all of it the processor's time). Here a reader takes one of
//! [`SHARDS`] locks, its thread's, each on lines of its own; a writer takes
//! all of them, in order. What it guards is read and written as under one
//! lock: a writer holds every reader's lock, so no reader is in while it is.

use std::cell::UnsafeCell;
use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

/// The locks readers are spread over.
const SHARDS: usize = 16;

#[repr(align(128))]
struct Shard(RwLock<()>);

pub(crate) struct Sharded<T> {
    shards: [Shard; SHARDS],
    data: UnsafeCell<T>,
}

// SAFETY: the data is reached only under the locks, as an `RwLock`'s.
unsafe impl<T: Send> Send for Sharded<T> {}
// SAFETY: as above (readers share `&T`, a writer alone has `&mut T`).
unsafe impl<T: Send + Sync> Sync for Sharded<T> {}

/// This thread's reader lock (threads take numbers in turn).
fn shard() -> usize {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    thread_local! {
        static MINE: usize = NEXT.fetch_add(1, Relaxed) % SHARDS;
    }
    MINE.with(|m| *m)
}

/// Whether readers are spread ([`crate::list::lean`]; read once, so all
/// takers agree for the whole run).
fn spread() -> bool {
    if cfg!(test) { true } else { crate::list::lean() }
}

pub(crate) struct ReadGuard<'a, T> {
    _held: RwLockReadGuard<'a, ()>,
    data: &'a T,
}

impl<T> std::ops::Deref for ReadGuard<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.data
    }
}

pub(crate) struct WriteGuard<'a, T> {
    _held: [Option<RwLockWriteGuard<'a, ()>>; SHARDS],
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

impl<T> Sharded<T> {
    pub(crate) const fn new(data: T) -> Self {
        Sharded { shards: [const { Shard(RwLock::new(())) }; SHARDS], data: UnsafeCell::new(data) }
    }

    /// Shared, with the other readers (a lock taken poisoned is taken as
    /// it is, as the tables' callers did).
    pub(crate) fn read(&self) -> ReadGuard<'_, T> {
        let at = if spread() { shard() } else { 0 };
        let held = self.shards[at].0.read().unwrap_or_else(|e| e.into_inner());
        // SAFETY: a reader lock is held; a writer holds them all.
        ReadGuard { _held: held, data: unsafe { &*self.data.get() } }
    }

    /// Alone.
    pub(crate) fn write(&self) -> WriteGuard<'_, T> {
        let mut held = [const { None }; SHARDS];
        let all = if spread() { SHARDS } else { 1 };
        for (at, slot) in held.iter_mut().enumerate().take(all) {
            *slot = Some(self.shards[at].0.write().unwrap_or_else(|e| e.into_inner()));
        }
        // SAFETY: every lock a reader may take is held.
        WriteGuard { _held: held, data: unsafe { &mut *self.data.get() } }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Readers on many threads and a writer see the data as under one lock:
    /// a writer's two changes are never seen half done.
    #[test]
    fn readers_never_see_a_write_half_done() {
        let lock: Sharded<(u64, u64)> = Sharded::new((0, 0));
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    for _ in 0..20_000 {
                        let g = lock.read();
                        assert_eq!(g.0, g.1);
                    }
                });
            }
            s.spawn(|| {
                for _ in 0..2_000 {
                    let mut g = lock.write();
                    g.0 += 1;
                    std::hint::spin_loop();
                    g.1 += 1;
                }
            });
        });
        assert_eq!(*lock.read(), (2_000, 2_000));
    }
}
