//! Why title textures are uploaded (always counted; lines with the memory
//! lines, `VICTORY_UPLOAD_STATS=0`: not counted): every upload a submission
//! records (`crate::texture::PreludeUpload::finish_refresh`) by what asked for
//! it and by what it brought the card, with the bytes of its staging buffer
//! and the textures (address, bytes read and first level) it was of.
//!
//! What asked for it: a draw that reads the texture through a table, or the
//! pass over textures picked by index (`crate::draw` `State::heap_textures`)
//! for a slot, and then what made that slot due.
//!
//! What it brought: the texture's first upload; one into a host copy made
//! anew (the one before let go, or replaced by one with more levels) with the
//! bytes the one before held, or with others; and into the same host copy the
//! very bytes it held, the same bytes with other levels counted as the
//! title's (levels on demand), other bytes of a texture read while not all
//! mapped (streaming in), other bytes of one all mapped, or bytes the write
//! watch told of (not hashed).
//!
//! Runs ru1, ru3 and ru5 are what it was written for: 125,000 to 146,000
//! uploads a run (61 to 72 GB of staging) for 52,000 to 60,000 textures, of
//! which 10 GB brought the very bytes the host copy held and some 40 to 50 GB
//! were levels the title did not hold; `crate::texture` `upload_held` is what
//! came of it.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// What asked for an upload: the low bits of a staging buffer's cause.
pub(crate) const TABLE: u8 = 0;
/// The pass, for a slot: written (or made by a draw or the pass); its memory
/// mapped, unmapped or written by the runtime; filled short; a page written
/// behind the guards; a held level without the card's memory; an upload that
/// did not run (`crate::descriptor::host` `Waiting::why`, plus one).
pub(crate) const SLOT: u8 = 1;
/// The pass: a look after the upload found the memory's fingerprint changed.
pub(crate) const RECHECK: u8 = 7;
/// The pass: more of the texture's memory is mapped than at its last upload.
pub(crate) const MORE_MAPPED: u8 = 8;
/// The pass: the first upload of a texture not all mapped.
pub(crate) const PARTLY: u8 = 9;
/// Set with a cause of the pass: the slot showed nothing of this view yet.
pub(crate) const NEW_TO_SLOT: u8 = 0x80;

const CAUSES: usize = 10;
const CAUSE_NAMES: [&str; CAUSES] = [
    "a table's draw",
    "slot written",
    "memory mapped, unmapped or written under it",
    "filled short",
    "page written behind the guards",
    "held level without card memory",
    "upload that did not run",
    "fingerprint changed after the upload",
    "more of it mapped",
    "first upload, not all mapped",
];

const CONTENTS: usize = 8;
const CONTENT_NAMES: [&str; CONTENTS] = [
    "first upload",
    "host copy made anew, same bytes",
    "host copy made anew, other bytes",
    "SAME BYTES into the same host copy",
    "same bytes, other levels held",
    "other bytes, read not all mapped",
    "other bytes, all mapped",
    "not hashed (write watch)",
];

thread_local! {
    /// What the texture pass is uploading for, while it records the upload
    /// of a slot (`crate::texture` `staging` notes it in the staging buffer).
    pub(crate) static CAUSE: std::cell::Cell<u8> = const { std::cell::Cell::new(TABLE) };
}

/// Whether uploads are counted (`VICTORY_UPLOAD_STATS=0`: not).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_UPLOAD_STATS").is_none_or(|v| v != "0"))
}

/// An upload a submission records.
pub(crate) struct Upload {
    /// Where the texture's memory is, the bytes read of it and of the
    /// staging buffer, and the first level read.
    pub(crate) memory: u64,
    pub(crate) read: u64,
    pub(crate) bytes: u64,
    /// The bytes of its levels from the lowest one held on.
    pub(crate) needed: u64,
    pub(crate) first: u32,
    /// The host copy it goes into (`crate::resource::HostTexture::serial`).
    pub(crate) serial: u64,
    /// Levels on demand, and the levels counted as the title's.
    pub(crate) on_demand: bool,
    pub(crate) held: u32,
    /// The hash of the memory read, if it was hashed at this refresh.
    pub(crate) hash: Option<u128>,
    /// Read while not all of it was mapped.
    pub(crate) partial: bool,
    pub(crate) cause: u8,
    /// Width, height, format and levels.
    pub(crate) shape: [u32; 4],
}

/// What is known of a texture uploaded before.
struct Seen {
    uploads: u32,
    bytes: u64,
    serial: u64,
    hash: Option<u128>,
    held: u32,
    partial: bool,
    /// Which causes and contents its uploads had (a bit each).
    causes: u16,
    contents: u8,
    /// Its uploads of the very bytes its host copy held.
    same: u32,
    first: u32,
    shape: [u32; 4],
    on_demand: bool,
    frame: u64,
}

/// By address and the bytes of all its levels.
static SEEN: Mutex<Option<HashMap<(u64, u64), Seen>>> = Mutex::new(None);
/// Count, bytes and bytes from the lowest level held on, by cause, new to
/// the slot or not, content, and levels on demand or not.
static COUNTS: [[[[[AtomicU64; 3]; 2]; CONTENTS]; 2]; CAUSES] =
    [const { [const { [const { [const { [const { AtomicU64::new(0) }; 3] }; 2] }; CONTENTS] }; 2] }; CAUSES];
/// Uploads of the very bytes the host copy held by the frames since the
/// upload before: up to 1, 4, 16, 64, 256, more.
static SAME_AFTER: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// A submission records `upload`.
pub(crate) fn uploaded(upload: Upload) {
    if !on() {
        return;
    }
    let frame = crate::frame::current();
    let cause = usize::from(upload.cause & 0x7f).min(CAUSES - 1);
    let new = usize::from(upload.cause & NEW_TO_SLOT != 0);
    let content = {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let seen = seen.get_or_insert_with(HashMap::new);
        let key = (upload.memory, upload.read);
        let (content, after) = match seen.get(&key) {
            None => (0, 0),
            Some(s) => {
                let same = upload.hash.is_some() && upload.hash == s.hash && upload.first == s.first;
                let content = if upload.hash.is_none() {
                    7
                } else if s.serial != upload.serial {
                    if same { 1 } else { 2 }
                } else if same && s.held == upload.held {
                    3
                } else if same {
                    4
                } else if upload.partial || s.partial {
                    5
                } else {
                    6
                };
                (content, frame.saturating_sub(s.frame))
            }
        };
        if content == 3 {
            let bucket = [1, 4, 16, 64, 256].iter().position(|&b| after <= b).unwrap_or(5);
            SAME_AFTER[bucket].fetch_add(1, Relaxed);
        }
        let s = seen.entry(key).or_insert(Seen {
            uploads: 0,
            bytes: 0,
            serial: 0,
            hash: None,
            held: 0,
            partial: false,
            causes: 0,
            contents: 0,
            same: 0,
            first: upload.first,
            shape: upload.shape,
            on_demand: upload.on_demand,
            frame,
        });
        s.uploads += 1;
        s.bytes += upload.bytes;
        s.serial = upload.serial;
        // (An upload the write watch asked for is not hashed: what the card
        // holds after it is not known to be what a later hash finds.)
        s.hash = upload.hash;
        s.held = upload.held;
        s.partial = upload.partial;
        s.first = upload.first;
        s.causes |= 1 << cause;
        s.contents |= 1 << content;
        s.same += u32::from(content == 3);
        s.on_demand = upload.on_demand;
        s.frame = frame;
        content
    };
    let cell = &COUNTS[cause][new][content][usize::from(upload.on_demand)];
    cell[0].fetch_add(1, Relaxed);
    cell[1].fetch_add(upload.bytes, Relaxed);
    cell[2].fetch_add(upload.needed, Relaxed);
}

/// The lines: uploads by content; by cause and content; how often textures
/// were uploaded; and the ones uploaded most.
pub(crate) fn lines() -> Vec<String> {
    if !on() {
        return Vec::new();
    }
    let mb = |b: u64| b >> 20;
    let cell = |cause: usize, new: usize, content: usize, demand: usize| {
        let c = &COUNTS[cause][new][content][demand];
        (c[0].load(Relaxed), c[1].load(Relaxed), c[2].load(Relaxed))
    };
    let mut by_content = [(0u64, 0u64, 0u64, 0u64, 0u64); CONTENTS];
    let mut cells = Vec::new();
    for cause in 0..CAUSES {
        for new in 0..2 {
            for (content, sum) in by_content.iter_mut().enumerate() {
                for demand in 0..2 {
                    let (n, bytes, needed) = cell(cause, new, content, demand);
                    if n == 0 {
                        continue;
                    }
                    sum.0 += n;
                    sum.1 += bytes;
                    sum.4 += needed;
                    if demand == 1 {
                        sum.2 += n;
                        sum.3 += bytes;
                    }
                    cells.push((bytes, n, cause, new, content, demand));
                }
            }
        }
    }
    let (all, all_bytes, all_needed) = by_content.iter().fold((0, 0, 0), |a, c| (a.0 + c.0, a.1 + c.1, a.2 + c.4));
    if all == 0 {
        return Vec::new();
    }
    // Textures by how often they were uploaded, those each content was seen
    // of, and the ones uploaded most.
    let mut times = [(0u64, 0u64, 0u64); 5];
    let mut textures = [0u64; CONTENTS];
    let mut most: Vec<String> = Vec::new();
    let distinct;
    {
        let seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let Some(seen) = seen.as_ref() else {
            return Vec::new();
        };
        distinct = seen.len();
        let mut top: Vec<(&(u64, u64), &Seen)> = Vec::new();
        for (key, s) in seen {
            let bucket = match s.uploads {
                1 => 0,
                2..=3 => 1,
                4..=10 => 2,
                11..=50 => 3,
                _ => 4,
            };
            times[bucket].0 += 1;
            times[bucket].1 += u64::from(s.uploads);
            times[bucket].2 += s.bytes;
            for (content, n) in textures.iter_mut().enumerate() {
                *n += u64::from(s.contents >> content & 1);
            }
            if s.uploads > 3 {
                top.push((key, s));
            }
        }
        top.sort_unstable_by_key(|(_, s)| std::cmp::Reverse(s.bytes));
        for (key, s) in top.into_iter().take(16) {
            let causes: Vec<&str> = (0..CAUSES).filter(|c| s.causes >> c & 1 != 0).map(|c| CAUSE_NAMES[c]).collect();
            most.push(format!(
                "{:#x} {}x{} f{} levels {} last from level {} ({} KiB in all{}): {} uploads, {} MB, {} of them the same bytes into the same host copy; asked by: {}",
                key.0,
                s.shape[0],
                s.shape[1],
                s.shape[2],
                s.shape[3],
                s.first,
                key.1 >> 10,
                if s.on_demand { ", levels on demand" } else { "" },
                s.uploads,
                mb(s.bytes),
                s.same,
                causes.join(", ")
            ));
        }
    }
    let mut lines = Vec::new();
    let contents: Vec<String> = by_content
        .iter()
        .zip(CONTENT_NAMES)
        .zip(textures)
        .filter(|((c, _), _)| c.0 > 0)
        .map(|((c, name), textures)| {
            format!(
                "{name}: {} ({} MB staged, {} MB from the lowest level held on) of {textures} textures, of them {} ({} MB) with levels on demand",
                c.0,
                mb(c.1),
                mb(c.4),
                c.2,
                mb(c.3)
            )
        })
        .collect();
    let after: Vec<u64> = SAME_AFTER.iter().map(|c| c.load(Relaxed)).collect();
    lines.push(format!(
        "texture uploads by what they brought (crate::upstat), since the start: {all} uploads ({} MB staged, {} MB from the lowest level held on) of {distinct} textures (address and bytes); {}; the same-bytes ones came <=1, <=4, <=16, <=64, <=256 and more frames after the upload before: {after:?}; {} dropped at their submission as on the card already (VICTORY_UPLOAD_HELD={})",
        mb(all_bytes),
        mb(all_needed),
        contents.join("; "),
        crate::texture::SAME_AT_SUBMISSION.load(Relaxed),
        u8::from(crate::texture::upload_held())
    ));
    cells.sort_unstable_by_key(|c| std::cmp::Reverse(c.0));
    let cells: Vec<String> = cells
        .iter()
        .map(|&(bytes, n, cause, new, content, demand)| {
            format!(
                "[{}{}{} -> {}] {n} ({} MB)",
                CAUSE_NAMES[cause],
                if new == 1 { ", new to the slot" } else { "" },
                if demand == 1 { ", levels on demand" } else { "" },
                CONTENT_NAMES[content],
                mb(bytes)
            )
        })
        .collect();
    lines.push(format!("texture uploads by what asked for them and what they brought, most bytes first: {}", cells.join("; ")));
    let names = ["once", "2-3 times", "4-10 times", "11-50 times", "more than 50 times"];
    let times: Vec<String> =
        times.iter().zip(names).map(|(t, name)| format!("{name}: {} textures, {} uploads, {} MB", t.0, t.1, mb(t.2))).collect();
    lines.push(format!("textures by how often they were uploaded: {}", times.join("; ")));
    if !most.is_empty() {
        lines.push(format!("textures uploaded more than three times, most bytes first: {}", most.join(" | ")));
    }
    lines
}
