//! The barriers between the ray-tracing structure builder's dispatches
//! (`VICTORY_BVH_BARRIER`, `draw.rs` `builder_barrier`): with `1` one before
//! every builder dispatch (Whiplash-AMD 2026.11.30's fix for the clones
//! that ran over the structures behind them); with `2` one only where a
//! dispatch may read or write what an earlier one since the last barrier
//! stored, which this module decides.
//!
//! What it goes by: the title's calls of its builder library
//! (`XboxBvhBuilder.dll`), which `victory_hle::modules::bvh_builder` binds to
//! its own functions with `2` and marks at their place in the list
//! ([`call`]): a batched build, a copy (clone, compaction), a batched
//! unpacking (rehydration). A dispatch keeps its barrier
//!
//! - when it is the first of a call: a call reads what the calls before it
//!   stored (the build, then the program that answers the compacted size
//!   from the structure's header, then the clone of the size the title read:
//!   the chain whose missing barrier let clones run long), and an unpacking
//!   stage reads what the one before it unpacked;
//! - when its program is not the one of the dispatch before it in the call:
//!   the builder's next stage, which reads what the stage before stored;
//! - when it names (in its root views or in its root constants, read as
//!   `crate::memory` reads them) a title address the dispatches since the
//!   last barrier wrote, or writes one they named;
//! - outside the calls the library marks, or in a list it did not mark.
//!
//! So only dispatches of one stage, one after another in one call, over
//! other structures (the per-structure dispatches of a batch) go without:
//! they read and write only their own structure and scratch memory.

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// `VICTORY_BVH_BARRIER`: 0 (unset or anything else) none, 1 before every
/// builder dispatch, 2 only where one depends on another ([`wait`]).
pub fn mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_BVH_BARRIER").as_deref().map(str::trim) {
        Ok("1") => 1,
        Ok("2") => 2,
        _ => 0,
    })
}

/// `VICTORY_BVH_BARRIER=2`: the builder's calls are to be marked in their
/// lists ([`call`]).
pub fn narrow() -> bool {
    mode() == 2
}

/// The kinds of the builder's calls that record into a list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Call {
    Build,
    Copy,
    Rehydrate,
}

/// What [`wait`] knows of a title list (by its host list).
#[derive(Default)]
struct Seen {
    /// The call under way, by its number, if a mark said so.
    call: Option<u64>,
    /// No dispatch of the call yet.
    fresh: bool,
    /// The program (title pipeline) of the last builder dispatch.
    program: usize,
    /// Since the last barrier: the addresses builder dispatches named, and
    /// those they may have written.
    named: HashSet<u64>,
    written: HashSet<u64>,
}

static SEEN: Mutex<Option<HashMap<usize, Seen>>> = Mutex::new(None);
static CALLS: AtomicU64 = AtomicU64::new(1);
/// Builder dispatches that kept their barrier, that went without, and the
/// calls marked, since the frame-rate line last took them.
static COUNTED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The title's builder library begins (`begins`) or ends a call of kind
/// `kind` that records into its list `list`: marked at this place of the
/// list, for the builder dispatches the call records there ([`wait`]). Only
/// with [`narrow`].
pub fn call(list: *mut std::ffi::c_void, kind: Call, begins: bool) {
    if !narrow() {
        return;
    }
    let number = if begins { CALLS.fetch_add(1, Relaxed) } else { 0 };
    let work: crate::list::External = Box::new(move |host| {
        let key = std::ptr::from_ref(host) as usize;
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let s = seen.get_or_insert_with(HashMap::new).entry(key).or_default();
        if begins {
            s.call = Some(number);
            s.fresh = true;
            COUNTED[2].fetch_add(1, Relaxed);
        } else {
            s.call = None;
        }
        let _ = kind;
        // (Nothing recorded: what the title set stays set.)
        false
    });
    let _ = crate::list::external(list.cast_const().cast(), work);
}

/// Whether a builder dispatch of program `program` in the host list `key`
/// (its address) keeps its barrier: see the module. `named`: the title
/// addresses it names; `written`: those of them it may write.
pub(crate) fn wait(key: usize, program: usize, named: &[u64], written: &[u64]) -> bool {
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let s = seen.get_or_insert_with(HashMap::new).entry(key).or_default();
    let wait = s.call.is_none()
        || s.fresh
        || s.program != program
        || written.iter().any(|a| s.named.contains(a))
        || named.iter().any(|a| s.written.contains(a));
    if wait {
        s.named.clear();
        s.written.clear();
    }
    s.named.extend(named);
    s.written.extend(written);
    s.fresh = false;
    s.program = program;
    COUNTED[usize::from(!wait)].fetch_add(1, Relaxed);
    wait
}

/// For the frame-rate line, with `VICTORY_BVH_BARRIER=2`: the builder
/// dispatches per frame that kept their barrier and that went without,
/// since the last call (`frames` frames went by); empty otherwise.
pub(crate) fn line(frames: f64) -> String {
    if !narrow() {
        return String::new();
    }
    let [kept, skipped, calls] = [0, 1, 2].map(|i| COUNTED[i].swap(0, Relaxed) as f64 / frames.max(1.0));
    format!(
        "; structure builder barriers per frame (VICTORY_BVH_BARRIER=2): {kept:.0} kept, {skipped:.0} left out, over {calls:.0} calls marked"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_barrier_is_kept_where_a_dispatch_depends_on_one_before() {
        // A list key of its own (no other test uses it).
        let key = 0x5eed_0001;
        let mark = |begins: bool| {
            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            let s = seen.get_or_insert_with(HashMap::new).entry(key).or_default();
            s.call = begins.then_some(7);
            s.fresh = begins;
        };
        // Outside a marked call: always.
        assert!(wait(key, 1, &[0x1000], &[0x1000]));
        mark(true);
        // The call's first dispatch, then the same stage over other
        // structures: left out.
        assert!(wait(key, 1, &[0x1000, 0x9000], &[0x1000]));
        assert!(!wait(key, 1, &[0x2000, 0x9000], &[0x2000]));
        assert!(!wait(key, 1, &[0x3000, 0x9000], &[0x3000]));
        // The same stage over a structure written since the barrier.
        assert!(wait(key, 1, &[0x2000], &[0x2000]));
        // Writing what an earlier one read (its shared input).
        assert!(!wait(key, 1, &[0x4000, 0x9000], &[0x4000]));
        assert!(wait(key, 1, &[0x9000], &[0x9000]));
        // The next stage.
        assert!(wait(key, 2, &[0x5000], &[0x5000]));
        // The next call's first dispatch, whatever it names.
        mark(false);
        mark(true);
        assert!(wait(key, 2, &[0x6000], &[0x6000]));
        mark(false);
        assert!(wait(key, 2, &[0x7000], &[0x7000]));
    }
}
