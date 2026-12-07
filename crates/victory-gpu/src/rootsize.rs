//! Root shader resource views at the title's own size (`VICTORY_ROOT_EXACT=1`, off by default).
//!
//! From Voidopcode/Vilocity 6d23dc0fff and eb0ccf088e (Voidopcode, GPL-3.0-or-later, its
//! `native/` tree: `vilocity-gpu/src/rootsize.rs`, `draw.rs`, `list.rs`, `list/thin.rs`; there
//! `VILOCITY_ROOT_EXACT`), adapted to this tree.
//!
//! **Why.** The title binds a root view by its address alone, so `crate::draw`'s `root_view` and
//! `root_srv_table` take a root shader resource view as all that is left of the copy it lies in
//! (with `VICTORY_STREAM_BOUND`, of a window reaching to the next texture), and all of that is
//! refreshed for every draw that reads it. Vilocity measured 7-11 GB a frame asked that way in
//! a drive, 97 MB by the title's sizes, -1.8 ms. The title knows the size: its two setters of a
//! root shader resource view store the address and the size in the recording context, which
//! binds that address for the draw or dispatch that follows, on the same thread. Both setters are
//! detoured at load (`victory-loader`'s `root_setters`, hash-checked) and tell [`learned`].
//!
//! **Carried, not looked up.** What a setter stored is kept for the thread that ran it and its
//! kind (graphics or compute); the next bind of a root shader resource view of that kind on that
//! thread takes it if it binds that very address, in the same frame or the next ([`bound`]), and
//! uses it up. With `VICTORY_THIN` the bind is recorded on the title's thread and replayed on
//! another: the size is taken when the bind is recorded and recorded beside it (Vilocity
//! eb0ccf088e: without that every size was stored over and nothing was gained). The size goes
//! with the bound root (`crate::draw`'s `Root::View`) to every draw or dispatch that uses it. A
//! map from address to size would give a size to binds the setters never saw.
//!
//! **What changes.** A sized view is found with its length (`crate::shadow::find(address,
//! size)`: the window holds all of it, past a texture `VICTORY_STREAM_BOUND` would stop at) and
//! refreshed for exactly that many bytes, through the ordinary refresh (the write watch and the
//! guards still say what changed, so only changed bytes move). Unsized views (no setter ran for
//! it, another address, a constant buffer, an unordered access view, a build without the hooks)
//! are as before. Vilocity copies a sized range whole without asking the write watch; that is not
//! done here: on this PC refreshes move ~1.4 GB/s per thread, and copying ~97 MB whole a frame
//! would cost far more than asking about it.
//!
//! What it assumes: a shader reads no further than the title's size (a console root view has no
//! bound; the size is the engine's own bookkeeping). A shader reading past it reads bytes as an
//! earlier refresh left them.
//!
//! `VICTORY_ROOT_EXACT_CHECK=1`: the setters are detoured and sizes carried, but every view is
//! refreshed as before; the frame line says how the title's sizes compare with what is refreshed
//! now, and how many sized views reach past the current length (bytes the current way leaves
//! stale: a too-short `VICTORY_STREAM_BOUND` cut, say).

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

static HOOKED: AtomicBool = AtomicBool::new(false);

fn switch(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v.trim() == "1")
}

/// `VICTORY_ROOT_EXACT=1`: sized views are refreshed at their size. Read once.
fn exact_asked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| switch("VICTORY_ROOT_EXACT"))
}

/// `VICTORY_ROOT_EXACT_CHECK=1`: sizes carried and compared, nothing changed. Read once.
pub(crate) fn check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| switch("VICTORY_ROOT_EXACT_CHECK") && !exact_asked())
}

/// Whether a sized view is refreshed at its size: the switch, and both setters detoured.
pub(crate) fn exact() -> bool {
    exact_asked() && HOOKED.load(Relaxed)
}

thread_local! {
    /// What the setters of each kind (graphics, compute) last stored on this thread that no bind
    /// has taken yet: address, size, frame; address 0 for none.
    static SET: [Cell<(u64, u64, u64)>; 2] = const { [Cell::new((0, 0, 0)), Cell::new((0, 0, 0))] };
}

/// Counts since the last frame line.
#[derive(Clone, Copy)]
enum C {
    /// Sizes the setters stored, and those stored over before a bind took them.
    Learned,
    Over,
    /// Root shader resource view binds with a size, without one.
    Sized,
    Plain,
    /// Draws' and dispatches' uses of a sized view: how many, the title's bytes, the bytes asked
    /// now (by size with the switch, as before in the check), the bytes the view's copy holds
    /// from the address on.
    Uses,
    Bytes,
    Asked,
    Left,
    /// Uses whose size reaches past what is asked as before (the check), or past the copy's end.
    Past,
    PastBytes,
}
const N: usize = C::PastBytes as usize + 1;
static COUNTS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

fn add(c: C, n: u64) {
    COUNTS[c as usize].fetch_add(n, Relaxed);
}

/// Both setters are detoured: binds take the sizes they store from here on.
pub fn hooked() {
    HOOKED.store(true, Relaxed);
}

/// A setter of the compute kind (`compute`) or the graphics one stored `address` for a bind to
/// come on this thread, with the view's `size` in bytes (`victory-loader`'s `root_setters`).
pub fn learned(compute: bool, address: u64, size: u64) {
    if address == 0 {
        return;
    }
    let before = SET.with(|set| set[usize::from(compute)].replace((address, size, crate::frame::current())));
    add(C::Learned, 1);
    if before.0 != 0 {
        add(C::Over, 1);
    }
}

/// The title binds a root shader resource view at `address` on this thread (or records the bind
/// on it, `VICTORY_THIN`): the size the setter of that kind stored on this thread for this address,
/// in this frame or the last, if no bind took it yet (used up now); 0 for none, and always 0
/// without the hooks.
pub(crate) fn bound(compute: bool, address: u64) -> u64 {
    if !HOOKED.load(Relaxed) {
        return 0;
    }
    let size = SET.with(|set| {
        let entry = &set[usize::from(compute)];
        let (at, size, frame) = entry.get();
        if address != 0 && at == address && crate::frame::current().saturating_sub(frame) <= 1 {
            entry.set((0, 0, 0));
            size
        } else {
            0
        }
    });
    add(if size != 0 { C::Sized } else { C::Plain }, 1);
    size
}

/// A draw or dispatch reads a root shader resource view of the title's `size` bytes: `asked`
/// bytes are refreshed for it (as before, in the check), of the `left` its copy holds from there.
pub(crate) fn used(size: u64, asked: u64, left: u64) {
    add(C::Uses, 1);
    add(C::Bytes, size);
    add(C::Asked, asked);
    add(C::Left, left);
    let reach = if exact() { left } else { asked };
    if size > reach {
        add(C::Past, 1);
        add(C::PastBytes, size - reach);
    }
}

/// The length a root shader resource view of the title's `size` (0: none) is refreshed for, of
/// `left` bytes its copy holds from its address, `before` what it would be as before; counted.
pub(crate) fn length(size: u64, left: u64, before: u64) -> u64 {
    if size == 0 {
        return before;
    }
    if exact() {
        let len = size.min(left);
        used(size, len, left);
        return len;
    }
    if check() {
        used(size, before, left);
    }
    before
}

/// The frame line: once per frame line, with either switch and the setters detoured.
pub(crate) fn line(frames: f64) {
    if !HOOKED.load(Relaxed) {
        return;
    }
    let c: [u64; N] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    let per = |x: C| c[x as usize] as f64 / frames;
    let mb = |x: C| c[x as usize] as f64 / 1e6 / frames;
    tracing::info!(
        "root views by the title's size ({}) per frame: {:.0} sizes stored by the setters, {:.1} stored over; binds {:.0} sized, {:.0} not; {:.0} uses with a size: {:.2} MB by the title's sizes, {:.2} MB asked{}, {:.2} MB left in their copies; {:.1} reach past {} by {:.3} MB",
        if exact() { "VICTORY_ROOT_EXACT" } else { "VICTORY_ROOT_EXACT_CHECK, nothing changed" },
        per(C::Learned),
        per(C::Over),
        per(C::Sized),
        per(C::Plain),
        per(C::Uses),
        mb(C::Bytes),
        mb(C::Asked),
        if exact() { "" } else { " as before" },
        mb(C::Left),
        per(C::Past),
        if exact() { "their copy's end" } else { "what is asked as before (left stale now)" },
        mb(C::PastBytes),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_size_goes_to_the_next_bind_of_its_address_of_its_kind_on_its_thread() {
        hooked();
        learned(false, 0x1000, 64);
        assert_eq!(bound(true, 0x1000), 0);
        assert_eq!(bound(false, 0x2000), 0);
        assert_eq!(bound(false, 0x1000), 64);
        // Used up.
        assert_eq!(bound(false, 0x1000), 0);
        learned(true, 0x3000, 16);
        std::thread::spawn(|| assert_eq!(bound(true, 0x3000), 0)).join().unwrap();
        // Stored over: the last one.
        learned(true, 0x4000, 32);
        assert_eq!(bound(true, 0x3000), 0);
        assert_eq!(bound(true, 0x4000), 32);
        // A size of 0 is none; an address of 0 is not stored.
        learned(false, 0x6000, 0);
        assert_eq!(bound(false, 0x6000), 0);
        learned(false, 0, 8);
        assert_eq!(bound(false, 0), 0);
    }

    #[test]
    fn without_the_switch_the_length_is_as_before() {
        // (Neither switch is set in tests.)
        assert_eq!(length(0, 100, 50), 50);
        assert_eq!(length(10, 100, 50), 50);
    }
}
