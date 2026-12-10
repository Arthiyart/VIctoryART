//! Fences: a 64-bit value and the events waiting for it. Nothing runs on a
//! GPU yet, so only signals (the title's, later our queues') move one.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::object::{self, FENCE, HRESULT, Iid, Object, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

pub(crate) const FENCE_IIDS: [Iid; 5] = [
    guid(
        0x0a753dcf,
        0xc4d8,
        0x4b91,
        [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
    ),
    // ID3D12Fence1.
    guid(
        0x433685fe,
        0xe22b,
        0x4ca0,
        [0xa8, 0xdb, 0xb5, 0xb4, 0xf4, 0xdd, 0x0e, 0x4a],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Fence {
    object: Object,
    /// Titles also read it straight from memory, at the fence's GPU
    /// address.
    value: AtomicU64,
    flags: u32,
    /// Events to set once the value reaches theirs (handles as integers).
    waiters: Mutex<Vec<(u64, usize)>>,
    /// Told (under `waiters`) when the value moves while a thread blocks in
    /// `SetEventOnCompletion` without an event ([`BLOCKED`]).
    changed: Condvar,
}

/// Threads blocked in `SetEventOnCompletion` without an event, on any fence:
/// while there are none, a move of a value tells no condition variable.
static BLOCKED: AtomicUsize = AtomicUsize::new(0);
/// A blocked wait looks at the value again at least this often, for a value
/// that moves without [`set`] or [`written`] (a store of the title's at the
/// fence's address).
const BLOCKED_LOOK: Duration = Duration::from_millis(1);
/// A blocked wait longer than this is said once in the log (it goes on).
const BLOCKED_LONG: Duration = Duration::from_secs(2);

/// Live fences by the address of their value, which titles also write
/// through a list's bottom-of-pipe writes ([`written`]).
// From ScarlettPort 4939e7974 (= trustno1-coder/VIctory-NVIDIA 85c425a9)
static LIVE: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());

impl Drop for Fence {
    fn drop(&mut self) {
        LIVE.lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&((&raw const self.value) as usize));
    }
}

fn fence<'a>(this: This) -> &'a Fence {
    // SAFETY: called from fence methods only.
    unsafe { &*this.cast::<Fence>() }
}

/// Keeps a fence alive until the queue finishes using it: a wait or signal
/// held back (a waiting queue, the behind lane, the flights in the air) would
/// otherwise keep a bare address, and a title may release its fence right
/// after Signal or Wait. `VICTORY_FENCE_REF=0`: the bare address, as before.
// From Vice-Tay 2a267ad
#[cfg(windows)]
pub(crate) struct FenceRef {
    this: usize,
    /// Whether this one took a reference (the switch, read once per hold so
    /// that the release pairs with it).
    held: bool,
}

#[cfg(windows)]
impl PartialEq for FenceRef {
    fn eq(&self, other: &Self) -> bool {
        self.this == other.this
    }
}

#[cfg(windows)]
impl Eq for FenceRef {}

#[cfg(windows)]
impl FenceRef {
    pub(crate) fn hold(this: This) -> Self {
        let held = crate::toggled!("VICTORY_FENCE_REF");
        if held {
            object::add_ref(this);
        }
        Self { this: this as usize, held }
    }

    pub(crate) fn as_this(&self) -> This {
        self.this as This
    }
}

#[cfg(windows)]
impl Clone for FenceRef {
    fn clone(&self) -> Self {
        if self.held {
            object::add_ref(self.as_this());
        }
        Self { this: self.this, held: self.held }
    }
}

#[cfg(windows)]
impl Drop for FenceRef {
    fn drop(&mut self) {
        if self.held {
            release(self.as_this());
        }
    }
}

pub(crate) extern "system" fn create(
    _: This,
    initial: u64,
    flags: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::debug!(initial, flags, "fence");
    let fence = Box::new(Fence {
        object: Object::new(&FUNCTIONS),
        value: AtomicU64::new(initial),
        flags,
        waiters: Mutex::new(Vec::new()),
        changed: Condvar::new(),
    });
    // From ScarlettPort 4939e7974
    LIVE.lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert((&raw const fence.value) as usize, &raw const *fence as usize);
    object::hand_out(FENCE, fence, iid, &FENCE_IIDS, out)
}

fn set_event(event: usize) {
    #[cfg(windows)]
    // SAFETY: the title passed an event handle.
    unsafe {
        windows_sys::Win32::System::Threading::SetEvent(event as *mut c_void)
    };
    #[cfg(not(windows))]
    let _ = event;
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        FENCE,
        iid,
        object::is(iid, &FENCE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Fence>(this)
}
pub(crate) extern "system" fn completed(this: This) -> u64 {
    fence(this).value.load(Ordering::Acquire)
}
/// The title's `GetCompletedValue`.
extern "system" fn completed_called(this: This) -> u64 {
    let value = completed(this);
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::polled(this as usize, value);
    value
}
impl Fence {
    /// Blocks until the value reaches `value`: `SetEventOnCompletion` without
    /// an event. `settle` runs once first when it has not, without
    /// `waiters` held (it may set the fence). Lost wake-ups are impossible:
    /// [`BLOCKED`] is counted before the value is looked at under
    /// `waiters`, and [`set`] and [`written`] look at [`BLOCKED`] under the
    /// same lock after moving the value.
    fn wait_without_event(&self, value: u64, settle: impl FnOnce()) -> HRESULT {
        if self.value.load(Ordering::Acquire) >= value {
            return S_OK;
        }
        settle();
        BLOCKED.fetch_add(1, Ordering::SeqCst);
        let started = Instant::now();
        let mut said = false;
        let mut waiters = self.waiters.lock().unwrap_or_else(|e| e.into_inner());
        while self.value.load(Ordering::Acquire) < value {
            waiters = self.changed.wait_timeout(waiters, BLOCKED_LOOK).unwrap_or_else(|e| e.into_inner()).0;
            if !said && started.elapsed() >= BLOCKED_LONG {
                said = true;
                tracing::warn!(
                    value,
                    at = self.value.load(Ordering::Acquire),
                    "a fence wait without an event has been blocked for {} s (it goes on)",
                    BLOCKED_LONG.as_secs()
                );
            }
        }
        drop(waiters);
        BLOCKED.fetch_sub(1, Ordering::SeqCst);
        S_OK
    }

    /// After the value moved, with `waiters` held: blocked waits look again.
    fn tell_blocked(&self) {
        if BLOCKED.load(Ordering::SeqCst) > 0 {
            self.changed.notify_all();
        }
    }
}

/// The title's `SetEventOnCompletion`. Without an event it blocks until the
/// value is reached, as D3D12 does (it returned `E_NOTIMPL` before).
/// From gamingwithhomie/larp 1a28577 (Mert Bak, larp #2201/#2215).
extern "system" fn set_event_on_completion(this: This, value: u64, event: *mut c_void) -> HRESULT {
    let fence = fence(this);
    if event.is_null() {
        #[cfg(all(windows, feature = "diagnostics"))]
        if fence.value.load(Ordering::Acquire) < value {
            crate::timeline::told("a blocking wait asked for", this as usize, value);
        }
        return fence.wait_without_event(value, || {
            // What the title gave its queues goes to the card first; with
            // submissions sent to the card and not waited for
            // (`crate::host::late`) the signal may be behind them: they are
            // settled, which sets it.
            #[cfg(windows)]
            {
                crate::queue::before_sync();
                if crate::host::late() {
                    crate::host::settle_for_fence();
                }
            }
        });
    }
    let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
    if fence.value.load(Ordering::Acquire) >= value {
        set_event(event as usize);
        return S_OK;
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::told("an event asked for", this as usize, value);
    waiters.push((value, event as usize));
    S_OK
}
/// With the title's fence wait parked on values (`VICTORY_TITLE_FENCE_WAIT=1`,
/// `victory-loader`'s `title_fence_wait`), wakes the title's threads parked on
/// `value` after a store of it. Read once.
// From larpcity/larp 25234f6 (ExzoTikStyle)
fn parking() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_TITLE_FENCE_WAIT").is_ok_and(|v| v.trim() == "1"))
}
fn wake_parked(value: &AtomicU64) {
    if parking() {
        #[cfg(windows)]
        // SAFETY: an address; nothing is read or written there.
        unsafe {
            windows_sys::Win32::System::Threading::WakeByAddressAll((&raw const *value).cast())
        };
    }
}
/// Moves the fence to `value` and sets the events that waited for it.
pub(crate) fn set(this: This, value: u64) {
    let fence = fence(this);
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::told("a fence set", this as usize, value);
    let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
    fence.value.store(value, Ordering::Release);
    wake_parked(&fence.value);
    waiters.retain(|&(wanted, event)| {
        let reached = wanted <= value;
        if reached {
            set_event(event);
        }
        !reached
    });
    fence.tell_blocked();
}
/// A list's bottom-of-pipe write of `bytes` at `at` has landed
/// (`crate::queue::Written::write`). If it went into a fence's value (the
/// console hands out its address), the events waiting for what the fence
/// holds now are set, as a signal sets them; otherwise a thread blocked on
/// such an event hung, or woke at an unrelated signal.
/// `VICTORY_FENCE_WRITE_EVENTS=0`: the events wait for a signal, as before.
// From ScarlettPort 4939e7974 (= trustno1-coder/VIctory-NVIDIA 85c425a9)
pub(crate) fn written(at: usize, bytes: usize) {
    let events = crate::toggled!("VICTORY_FENCE_WRITE_EVENTS");
    if !events && BLOCKED.load(Ordering::SeqCst) == 0 && !parking() {
        return;
    }
    let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    let Some((&start, &fence)) = live.range(..at + bytes).next_back() else {
        return;
    };
    if start + size_of::<u64>() <= at {
        return;
    }
    // SAFETY: a live fence: one being dropped is taken off the list first,
    // under the lock held here.
    let fence = unsafe { &*(fence as *const Fence) };
    wake_parked(&fence.value);
    let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
    let value = fence.value.load(Ordering::Acquire);
    if events {
        waiters.retain(|&(wanted, event)| {
            let reached = wanted <= value;
            if reached {
                set_event(event);
            }
            !reached
        });
    }
    fence.tell_blocked();
}
pub(crate) extern "system" fn signal(this: This, value: u64) -> HRESULT {
    let _called = crate::timeline::span("a fence set");
    set(this, value);
    // A queue may have waited for it: what it held runs now.
    #[cfg(windows)]
    crate::queue::release_held(false);
    S_OK
}

extern "system" fn creation_flags(this: This) -> u32 {
    fence(this).flags
}
/// Where the value lives (GPU addresses are CPU addresses).
extern "system" fn gpu_address(this: This) -> u64 {
    (&raw const fence(this).value) as u64
}

/// IUnknown 3, object 4, device child 1, fence 3, fence 1 (2, a console
/// one among them).
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<FENCE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = completed_called as *const (); // 0x40
    f[9] = set_event_on_completion as *const (); // 0x48
    f[10] = signal as *const (); // 0x50
    f[11] = creation_flags as *const (); // 0x58
    f[12] = gpu_address as *const (); // 0x60
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    #[cfg(windows)]
    #[test]
    fn queued_references_keep_the_fence_alive_after_release() {
        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 1, 0, &FENCE_IIDS[0], &mut f), S_OK);
        let queued = FenceRef::hold(f);
        let waiting = queued.clone();
        assert_eq!(release(f), 2);
        drop(waiting);
        set(queued.as_this(), 5);
        assert_eq!(completed(queued.as_this()), 5);
    }

    #[cfg(windows)]
    #[test]
    fn signals_set_waiting_events() {
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 1, 0, &FENCE_IIDS[0], &mut f), S_OK);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(f, 0x40)(f), 1);
        // SAFETY: plain auto-reset event.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        assert!(!event.is_null());
        let wait = slot::<extern "system" fn(This, u64, *mut c_void) -> HRESULT>(f, 0x48);
        let signal = slot::<extern "system" fn(This, u64) -> HRESULT>(f, 0x50);
        assert_eq!(wait(f, 5, event), S_OK);
        // SAFETY: a valid event.
        assert_ne!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(signal(f, 5), S_OK);
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(wait(f, 5, event), S_OK, "already reached");
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(wait(f, 5, std::ptr::null_mut()), S_OK, "no event, reached: at once");
        // The title reads the value at the fence's address.
        let at = slot::<extern "system" fn(This) -> u64>(f, 0x60)(f);
        // SAFETY: the fence's value.
        assert_eq!(unsafe { *(at as *const u64) }, 5);
        // SAFETY: ours.
        unsafe { CloseHandle(event) };
        assert_eq!(slot::<extern "system" fn(This) -> u32>(f, 0x10)(f), 0);
    }

    #[test]
    fn fence1_interface_is_created_and_queried() {
        const FENCE1_IID: Iid = guid(
            0x433685fe,
            0xe22b,
            0x4ca0,
            [0xa8, 0xdb, 0xb5, 0xb4, 0xf4, 0xdd, 0x0e, 0x4a],
        );
        type Query = extern "system" fn(This, *const Iid, *mut This) -> HRESULT;
        type Flags = extern "system" fn(This) -> u32;
        type Release = extern "system" fn(This) -> u32;

        // Direct creation as ID3D12Fence1, and GetCreationFlags at slot 0x58.
        let mut f1 = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 3, 0x5, &FENCE1_IID, &mut f1), S_OK);
        assert!(!f1.is_null());
        assert_eq!(slot::<Flags>(f1, 0x58)(f1), 0x5);
        assert_eq!(slot::<Release>(f1, 0x10)(f1), 0);

        // QueryInterface from ID3D12Fence to ID3D12Fence1 returns the same object.
        let mut f = std::ptr::null();
        assert_eq!(
            create(std::ptr::null(), 0, 0x2, &FENCE_IIDS[0], &mut f),
            S_OK
        );
        let mut queried = std::ptr::null();
        assert_eq!(slot::<Query>(f, 0x00)(f, &FENCE1_IID, &mut queried), S_OK);
        assert_eq!(queried, f);
        assert_eq!(slot::<Flags>(queried, 0x58)(queried), 0x2);
        assert_eq!(slot::<Release>(queried, 0x10)(queried), 1);
        assert_eq!(slot::<Release>(f, 0x10)(f), 0);
    }

    /// A list's bottom-of-pipe write at the fence's GPU address sets the
    /// events waiting for the value it writes, as a signal does.
    // From ScarlettPort 4939e7974
    #[cfg(windows)]
    #[test]
    fn a_write_at_the_fence_address_sets_waiting_events() {
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 0, 0, &FENCE_IIDS[0], &mut f), S_OK);
        let wait = slot::<extern "system" fn(This, u64, *mut c_void) -> HRESULT>(f, 0x48);
        let at = slot::<extern "system" fn(This) -> u64>(f, 0x60)(f) as *mut u8;
        // SAFETY: plain auto-reset events.
        let events = [(); 2].map(|()| unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) });
        assert!(events.iter().all(|e| !e.is_null()));
        assert_eq!(wait(f, 5, events[0]), S_OK);
        assert_eq!(wait(f, 9, events[1]), S_OK);
        // SAFETY (below): valid events.
        let set = |e| unsafe { WaitForSingleObject(e, 0) } == WAIT_OBJECT_0;

        crate::queue::Written::Value(5).write(at, 8);
        assert_eq!(completed(f), 5);
        assert!(set(events[0]), "the event for 5 is set");
        assert!(!set(events[1]), "the event for 9 is not");
        // Four bytes, the low half of the value.
        crate::queue::Written::Value(9).write(at, 4);
        assert_eq!(completed(f), 9);
        assert!(set(events[1]), "the event for 9 is set");

        for e in events {
            // SAFETY: ours.
            unsafe { CloseHandle(e) };
        }
        assert_eq!(slot::<extern "system" fn(This) -> u32>(f, 0x10)(f), 0);
    }

    /// `SetEventOnCompletion` without an event blocks until the value is
    /// reached: a value below does not end it, the value does, and several
    /// threads waiting for different values each go at theirs.
    // From gamingwithhomie/larp 1a28577 (Mert Bak)
    #[test]
    fn a_wait_without_an_event_blocks_until_the_value() {
        use std::sync::atomic::AtomicBool;
        use std::sync::Arc;

        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 0, 0, &FENCE_IIDS[0], &mut f), S_OK);
        let at = f as usize;
        assert_eq!(set_event_on_completion(f, 0, std::ptr::null_mut()), S_OK, "reached: at once");
        let done: Arc<[AtomicBool; 3]> = Arc::new(Default::default());
        let waiters: Vec<_> = [3u64, 5, 5]
            .into_iter()
            .enumerate()
            .map(|(i, wanted)| {
                let done = Arc::clone(&done);
                std::thread::spawn(move || {
                    let hr = set_event_on_completion(at as This, wanted, std::ptr::null_mut());
                    done[i].store(true, Ordering::SeqCst);
                    hr
                })
            })
            .collect();
        let until = |i: usize| {
            let t = Instant::now();
            while !done[i].load(Ordering::SeqCst) {
                assert!(t.elapsed() < Duration::from_secs(5), "waiter {i} still blocked");
                std::thread::sleep(Duration::from_millis(1));
            }
        };
        std::thread::sleep(Duration::from_millis(20));
        assert!(done.iter().all(|d| !d.load(Ordering::SeqCst)), "nothing reached yet");
        set(f, 2);
        std::thread::sleep(Duration::from_millis(20));
        assert!(done.iter().all(|d| !d.load(Ordering::SeqCst)), "2 reaches none");
        set(f, 3);
        until(0);
        std::thread::sleep(Duration::from_millis(20));
        assert!(!done[1].load(Ordering::SeqCst) && !done[2].load(Ordering::SeqCst));
        set(f, 5);
        until(1);
        until(2);
        for w in waiters {
            assert_eq!(w.join().expect("a waiter"), S_OK);
        }
        assert_eq!(BLOCKED.load(Ordering::SeqCst), 0);
        assert_eq!(release(f), 0);
    }

    /// A set racing the start of a blocked wait (even from inside its settle)
    /// is never lost.
    #[test]
    fn a_set_racing_a_blocked_wait_is_not_lost() {
        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 0, 0, &FENCE_IIDS[0], &mut f), S_OK);
        let at = f as usize;
        assert_eq!(fence(f).wait_without_event(7, || set(at as This, 7)), S_OK);
        for round in 1..=64u64 {
            let wanted = 10 + round;
            let setter = std::thread::spawn(move || set(at as This, wanted));
            assert_eq!(fence(f).wait_without_event(wanted, std::thread::yield_now), S_OK);
            setter.join().expect("the setter");
        }
        assert_eq!(release(f), 0);
    }

    /// A list's bottom-of-pipe write at the fence's address ends a blocked
    /// wait, and so does a plain store there (looked at again each ms).
    #[cfg(windows)]
    #[test]
    fn a_written_value_ends_a_blocked_wait() {
        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 0, 0, &FENCE_IIDS[0], &mut f), S_OK);
        let at = f as usize;
        let address = gpu_address(f) as usize;
        let waiter = std::thread::spawn(move || set_event_on_completion(at as This, 4, std::ptr::null_mut()));
        std::thread::sleep(Duration::from_millis(20));
        crate::queue::Written::Value(4).write(address as *mut u8, 8);
        assert_eq!(waiter.join().expect("the waiter"), S_OK);
        let waiter = std::thread::spawn(move || set_event_on_completion(at as This, 6, std::ptr::null_mut()));
        std::thread::sleep(Duration::from_millis(20));
        // SAFETY: the fence's value, which the title may store to.
        unsafe { &*(address as *const AtomicU64) }.store(6, Ordering::Release);
        assert_eq!(waiter.join().expect("the waiter"), S_OK);
        assert_eq!(release(f), 0);
    }
}
