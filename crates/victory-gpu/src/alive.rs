//! The buffers alive in the PC's memory shared with the card, by who asked
//! for them (the RAM census line, `VICTORY_CARD_ACCOUNTING=1`; nothing is
//! kept without it).
//!
//! Upload, shared and read-back buffers are made in many places and let go
//! in more: counted where they are made they only say what was made. Here
//! each one tells when it goes (a private interface of ours it holds, as
//! `crate::book` does), and the bytes alive stand by the line that asked.

use std::collections::HashMap;
use std::ffi::c_void;
use std::panic::Location;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

type Who = (&'static str, u32);

/// Buffers and bytes alive, and made since the start, by who asked.
static ALIVE: Mutex<Option<HashMap<Who, [u64; 4]>>> = Mutex::new(None);

/// The same for buffers in the card's own memory (`Host::uav_buffer`,
/// `Host::mapped_card_buffer`), for the card census line: what the "rest
/// of the card's use" of runs ru7 and cr1 is made of.
static ON_CARD: Mutex<Option<HashMap<Who, [u64; 4]>>> = Mutex::new(None);

/// The bytes of those buffers alive with each one's size brought up to the
/// 64 KiB a committed buffer takes at least, and how many are alive: the
/// difference to their own bytes is card memory no census line names.
static ON_CARD_WHOLE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`ON_CARD_WHOLE`]: buffers alive and their bytes as whole 64 KiB pieces.
pub(crate) fn card_whole() -> [u64; 2] {
    [ON_CARD_WHOLE[0].load(Ordering::Relaxed), ON_CARD_WHOLE[1].load(Ordering::Relaxed)]
}

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ACCOUNTING").is_some_and(|v| v == "1"))
}

#[repr(C)]
struct Notice {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    who: Who,
    size: u64,
    card: bool,
}

struct Methods([*const (); 3]);
// SAFETY: function addresses only.
unsafe impl Sync for Methods {}
static NOTICE: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    // SAFETY: COM's arguments.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003_u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    HRESULT(0x8000_4002_u32 as i32)
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: one of ours, alive while a reference to it is.
    unsafe { (*this.cast::<Notice>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: as above; the last reference frees the box it was made as.
    unsafe {
        let left = (*this.cast::<Notice>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<Notice>());
            if gone.card {
                ON_CARD_WHOLE[0].fetch_sub(1, Ordering::Relaxed);
                ON_CARD_WHOLE[1].fetch_sub(gone.size.max(1).next_multiple_of(64 << 10), Ordering::Relaxed);
            }
            let mut alive = if gone.card { &ON_CARD } else { &ALIVE }.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(n) = alive.as_mut().and_then(|a| a.get_mut(&gone.who)) {
                n[0] = n[0].saturating_sub(1);
                n[1] = n[1].saturating_sub(gone.size);
            }
        }
        left
    }
}

/// Counts `buffer`, of `size` bytes, as alive for `who` until it goes.
pub(crate) fn watch(buffer: &ID3D12Resource, size: u64, who: &'static Location<'static>) {
    watch_as(buffer, size, who, false);
}

/// [`watch`] for a buffer in the card's own memory ([`census_card`]).
pub(crate) fn watch_card(buffer: &ID3D12Resource, size: u64, who: &'static Location<'static>) {
    watch_as(buffer, size, who, true);
}

fn watch_as(buffer: &ID3D12Resource, size: u64, who: &'static Location<'static>, card: bool) {
    const KEY: GUID = GUID::from_u128(0x7a1e53c0_44d2_4b19_9a6e_0f3c2d8815b7);
    if !on() {
        return;
    }
    let who = (who.file(), who.line());
    if card {
        ON_CARD_WHOLE[0].fetch_add(1, Ordering::Relaxed);
        ON_CARD_WHOLE[1].fetch_add(size.max(1).next_multiple_of(64 << 10), Ordering::Relaxed);
    }
    let notice = Box::into_raw(Box::new(Notice { methods: &NOTICE.0, references: AtomicU32::new(1), who, size, card }));
    {
        let mut alive = if card { &ON_CARD } else { &ALIVE }.lock().unwrap_or_else(|e| e.into_inner());
        let n = alive.get_or_insert_with(HashMap::new).entry(who).or_default();
        *n = [n[0] + 1, n[1] + size, n[2] + 1, n[3] + size];
    }
    // SAFETY: a COM object of ours with one reference, which this drops; the
    // buffer takes its own.
    unsafe {
        let notice = IUnknown::from_raw(notice.cast());
        if buffer.SetPrivateDataInterface(&KEY, &notice).is_err() {
            std::mem::forget(notice);
        }
    }
}

/// The askers with the most bytes alive, largest first: "file:line n
/// buffers MB (made n, MB)", and the bytes alive in all.
pub(crate) fn census() -> (u64, String) {
    census_of(&ALIVE)
}

/// [`census`] for the buffers in the card's own memory ([`watch_card`]).
pub(crate) fn census_card() -> (u64, String) {
    census_of(&ON_CARD)
}

fn census_of(alive: &Mutex<Option<HashMap<Who, [u64; 4]>>>) -> (u64, String) {
    let alive = alive.lock().unwrap_or_else(|e| e.into_inner());
    let Some(alive) = alive.as_ref() else { return (0, String::new()) };
    let mut all: Vec<(&Who, &[u64; 4])> = alive.iter().collect();
    all.sort_by_key(|(_, n)| std::cmp::Reverse(n[1]));
    let total = all.iter().map(|(_, n)| n[1]).sum();
    let text = all
        .iter()
        .take(14)
        .map(|((file, line), n)| {
            let file = file.rsplit(['/', '\\']).next().unwrap_or(file);
            format!("{file}:{line} {} of {} MB (made {} of {} MB)", n[0], n[1] >> 20, n[2], n[3] >> 20)
        })
        .collect::<Vec<_>>()
        .join("; ");
    (total, text)
}
