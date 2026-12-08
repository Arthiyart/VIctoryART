//! More recording threads than the build has (`VICTORY_RECORD_THREADS`):
//! what is changed in the title for it, for one exact executable
//! (game_scarlett_master.exe 1.0.2.1). The mechanism and the order are in
//! [`super`].
//!
//! From TrustNo1/Darner 3fa26046ab (trustno1-coder, `crates/darner-game/src/subrender.rs` and
//! `subrender_table.rs`, `DARNER_RECORD_THREADS`), itself from CNF's larp-game `subrender.rs`
//! (recklessfish; gamingwithhomie/larp 85b5b41a99 = CNF 1c2a608), GPL-3.0-or-later. Changed
//! from there: the places rewritten keep their offset, length and a blake3 hash of the bytes
//! there, not the bytes (they are read from the image once the hash holds).
//!
//! The title records its parallel render phases on five threads. A thread's
//! TLS block has a flag byte (1 on a recording thread) and an index byte
//! (the thread's number), and the title's per-thread data are static tables
//! addressed by the index ("by worker", five elements) or by index + flag
//! ("by slot", six: the render thread's and the five). An added thread gets
//! an index byte the build never used, far enough up that its elements of
//! every table lie behind the title's own, and every table is moved to
//! where it has that room.

/// What a table is addressed by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum By {
    /// The TLS index byte plus the flag byte: six elements in the build.
    Slot,
    /// The TLS index byte: five elements in the build.
    Worker,
    /// The thread's number among the recording threads (0, 1, 2, ...).
    Thread,
    /// The number of tasks under way when a task is made.
    Rank,
}

/// What an added thread's element of a table starts as.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fill {
    Zero,
    /// Every byte 0xFF: the title's initialisers set the build's elements
    /// to -1, one by one.
    Ones,
    /// The bytes of the build's last element when the recording threads are
    /// first started: until then nothing has addressed that element by
    /// itself, so it holds what the title's initialisers and its "every
    /// element" code made of each.
    Copy,
}

/// A static table of the title's with an element per recording thread.
#[derive(Debug, Clone, Copy)]
pub struct Table {
    /// Its offset in the image and its length there.
    pub rva: usize,
    pub len: usize,
    /// An element's size.
    pub stride: usize,
    /// Where in the table each row's first element lies: one row, or
    /// several the code reaches from the first one's address.
    pub rows: &'static [usize],
    pub by: By,
    pub fill: Fill,
    /// How many instructions of the build address it.
    pub sites: u32,
    /// Instructions that reach it from an address outside it.
    pub extra: &'static [u32],
    /// 32-bit displacements that reach it from a register holding the
    /// address of an object it lies in, which stays: where, and the value.
    pub fields: &'static [(u32, i32)],
    /// Offsets in an element of pointers into the element itself, which a
    /// copy of it has to have aimed at the copy.
    pub fix: &'static [usize],
}

/// Title code rewritten in place: where (an offset in the image), how many
/// bytes (whole instructions), and the blake3 hash of those bytes in the
/// build (the bytes themselves are read from the image once the hash holds).
#[derive(Debug, Clone, Copy)]
pub struct Site {
    pub at: usize,
    pub len: usize,
    pub hash: &'static str,
}

/// What is done for the added threads' elements after a call of the
/// title's that finishes the build's last element of an array (its rcx).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Act {
    /// The same call with each added element's address.
    Call,
    /// The last element's bytes copied to each added one: the title makes
    /// the elements alike and copies them itself with memcpy (viewports).
    Copy,
}

/// A call in code that builds or rewrites an array by worker or by slot
/// element by element, written out five or six times: the one on the last
/// element.
#[derive(Debug, Clone, Copy)]
pub struct Built {
    pub call: CallSite,
    pub stride: usize,
    pub by: By,
    pub act: Act,
    /// Where the last element of each array the code has just finished
    /// lies from the call's rcx.
    pub rows: &'static [isize],
    /// The array among `tables` the added elements are in, where the
    /// call's rcx is not its last element (a temporary the title then
    /// stores from).
    pub into: Option<usize>,
}

/// The seven viewports the title allocates for "the thread's slot, or the
/// one after it while the thread has a current viewport", all alike: the
/// added threads' are allocated after the function that makes them and
/// copied from the last after the one that refreshes them.
#[derive(Debug, Clone, Copy)]
pub struct SlotViewports {
    /// The table of their pointers among `tables`.
    pub table: usize,
    pub create: usize,
    pub refresh: usize,
    /// `xmem_new16(size) -> address`, and a viewport's size.
    pub allocate: usize,
    pub size: usize,
}

/// The queue object of async compute, which ends with an event per slot:
/// it is made longer and the added slots' events are made after its
/// constructor.
#[derive(Debug, Clone, Copy)]
pub struct AsyncQueue {
    /// `mov ecx, size` before the allocation and `mov edx, size` before the
    /// sized free.
    pub alloc: Site,
    pub free: Site,
    pub size: usize,
    /// The call of its constructor (`this`).
    pub construct: CallSite,
    /// The events' offset in the object (by slot) and
    /// `frame_event_create_auto() -> handle`.
    pub events_at: usize,
    pub event_create: usize,
}

/// The particle manager's three arrays by worker, which lie inside the
/// object: the object is made longer and the arrays are used at its end.
#[derive(Debug, Clone, Copy)]
pub struct Particles {
    /// `mov ecx, size` before the allocation and `mov edx, size` before the
    /// sized free.
    pub alloc: Site,
    pub free: Site,
    pub size: usize,
    /// The constructor (`this`), which fills the arrays where the build has
    /// them.
    pub constructor: usize,
    /// Each array's offset in the object, its element's size and the byte
    /// its elements are filled with.
    pub arrays: [(usize, usize, u8); 3],
    /// The 32-bit displacements that address an array: offset in the image,
    /// and which array.
    pub uses: &'static [(usize, usize)],
}

#[derive(Debug, Clone, Copy)]
pub struct Subrender {
    pub tables: &'static [Table],
    /// The table of wait semaphores among `tables`, and
    /// `frame_sema_create(initial) -> handle`.
    pub wait_semaphores: usize,
    pub semaphore_create: usize,
    /// Functions that change every slot when called off a recording thread
    /// (`larp_loader` `replay`), each with 0 (it is run again for an
    /// added slot) or the dirty bits it sets in every slot while it stores
    /// to the first only (they are set in the added slots' words). And the
    /// table of the dirty words among `tables`: three rows of a word per
    /// slot.
    pub replay: &'static [(usize, u32)],
    pub dirty_words: usize,
    /// `frame_run_render_phases(list)`: its first call makes the recording
    /// threads.
    pub run_phases: usize,
    /// `mov [count], 5`: the immediate is the instruction's last four bytes.
    pub count: Site,
    /// In `frame_subrender_worker_main`, `mov byte [rax + flag], 1` with the
    /// thread's number in sil and its TLS block in rax; rsi is not read
    /// again.
    pub index_store: Site,
    /// In `frame_worker_tagged_wait_q`, `movzx r10d, byte [rax + index]`:
    /// r10 becomes the waiter's tag (less one) and its semaphore's number.
    pub tag_index: Site,
    /// `cmp reg, 4`: the highest rank that has a page reservation.
    pub rank_bounds: [Site; 3],
    /// `mov byte [g_rdev_async_compute_enabled_q], 1`.
    pub async_compute: Site,
    pub async_queue: AsyncQueue,
    /// `mov byte [mask], 0x1F`: a bit for each recording thread's context,
    /// which takes its "queue slot" (`ctx+0x12300`) from this mask when it
    /// is made; a context without one indexes with -1. The mask is a byte,
    /// so the recording threads are eight at most.
    pub context_slots: Site,
    /// A texture's state record has two pointers per queue slot, five of
    /// each (`first_use_rec` at +0, `worker_xrec` at +0x28): the six
    /// instructions that address them by the slot, in this order: in
    /// `gctx_record_first_use` the load of the first into r12, its store
    /// from r12 and the clearing of the second (record r13, slot rdi); in
    /// `gctx_worker_xrec_get_or_alloc` the load of the second into rbx, its
    /// store from rbx and the clearing of the first (record r14, slot r12).
    pub track_slots: [Site; 6],
    /// The local lights' shadow maps keep a view of each depth target for
    /// each of five recording threads (`[12 rows][5]` of {views, count}, 16
    /// bytes each, by the index byte): the two places in
    /// `rtgt_shadow_zcm_copy_map_q` that take this thread's view, `mov rax,
    /// [rax + rdx]` (rax 16 times the index byte, rdx the row) and the load
    /// of view rcx into r12 at the first, into r15 at the second.
    pub shadow_views: [Site; 2],
    /// In `tex_alloc_state_track`, the call that clears a record just
    /// allocated (rcx).
    pub track_made: CallSite,
    pub built: &'static [Built],
    pub slot_viewports: SlotViewports,
    /// Sizes of objects that end, or are made to end, with an array by
    /// worker (`mov ecx, size` at the allocation, `mov edx, size` at the
    /// sized free), and the size that holds the added elements.
    pub grown: &'static [(Site, u32)],
    /// A function that sets every element of a table (its number in
    /// `tables`) to -1, the build's five by name: the layer does it for the
    /// added ones after it.
    pub reset: (usize, usize),
    pub particles: Particles,
    /// Offsets of the flag and the index bytes in the TLS block.
    pub flag_at: usize,
    pub index_at: usize,
    /// The index bytes of the threads that can be added, in order.
    pub added: &'static [u8],
}

/// A direct call in the title's code (`E8 rel32`, five bytes): where, and
/// the blake3 hash of its five bytes in the build.
#[derive(Debug, Clone, Copy)]
pub struct CallSite {
    pub at: usize,
    pub hash: &'static str,
}

/// The table for the build whose executable hashes to `blake3_hex`, if we
/// have one (the Xbox Series master build only).
pub fn for_build(blake3_hex: &str) -> Option<&'static Subrender> {
    const RETAIL: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
    blake3_hex.eq_ignore_ascii_case(RETAIL).then_some(&SUBRENDER)
}

// Written by a script from its scan of the build; the types and what each field
// means are in `subrender.rs`.
pub(crate) const TABLES: &[Table] = &[
    Table { rva: 0x75E75A0, len: 0x30, stride: 8, rows: &[0x0], by: By::Slot, fill: Fill::Zero, sites: 7, extra: &[], fields: &[], fix: &[] }, // slot_staging_srvs
    Table { rva: 0x78A9C00, len: 0x1E00, stride: 1280, rows: &[0x0], by: By::Slot, fill: Fill::Copy, sites: 81, extra: &[], fields: &[], fix: &[0x8, 0x190] }, // slot_state_1280b
    Table { rva: 0x84A3600, len: 0x23F0, stride: 1840, rows: &[0x0], by: By::Worker, fill: Fill::Zero, sites: 11, extra: &[], fields: &[], fix: &[] }, // worker_viewports_1484a3600
    Table { rva: 0x87669C0, len: 0x38, stride: 8, rows: &[0x0], by: By::Slot, fill: Fill::Zero, sites: 53, extra: &[], fields: &[], fix: &[] }, // slot_viewport_ptrs
    Table { rva: 0x8767770, len: 0x23F0, stride: 1840, rows: &[0x0], by: By::Worker, fill: Fill::Zero, sites: 17, extra: &[], fields: &[], fix: &[] }, // worker_viewports_148767770
    Table { rva: 0x87703E0, len: 0xDA70, stride: 3728, rows: &[0x0, 0x48D0, 0x91A0], by: By::Worker, fill: Fill::Copy, sites: 79, extra: &[], fields: &[], fix: &[] }, // worker_objs_e90
    Table { rva: 0x8FEF390, len: 0x14040, stride: 13664, rows: &[0x0], by: By::Slot, fill: Fill::Copy, sites: 13, extra: &[], fields: &[], fix: &[] }, // slot_state_13664b
    Table { rva: 0x6891A10, len: 0x14, stride: 4, rows: &[0x0], by: By::Worker, fill: Fill::Ones, sites: 4, extra: &[], fields: &[], fix: &[] }, // pass_vbuf_buffer_index
    Table { rva: 0x75EAC00, len: 0x58, stride: 4, rows: &[0x0, 0x1C, 0x38], by: By::Slot, fill: Fill::Copy, sites: 17, extra: &[], fields: &[], fix: &[] }, // slot_mask_records
    Table { rva: 0x84DCBA8, len: 0x14, stride: 4, rows: &[0x0], by: By::Worker, fill: Fill::Zero, sites: 5, extra: &[], fields: &[(0x53755E, 0x1E8), (0x4EA6662, 0x1E8), (0x55BC90D, 0x1E8)], fix: &[] }, // embedded_u32_1484dcba8
    Table { rva: 0x9DD8F38, len: 0x28, stride: 8, rows: &[0x0], by: By::Worker, fill: Fill::Zero, sites: 0, extra: &[0x5338D1A], fields: &[], fix: &[] }, // embedded_qwords_149dd8f38
    Table { rva: 0x68B6EA0, len: 0x18, stride: 4, rows: &[0x0], by: By::Slot, fill: Fill::Copy, sites: 3, extra: &[], fields: &[], fix: &[] }, // slot_u32_1468b6ea0
    Table { rva: 0x6B4D702, len: 0x5, stride: 1, rows: &[0x0], by: By::Worker, fill: Fill::Zero, sites: 3, extra: &[], fields: &[], fix: &[] }, // worker_bytes_146b4d702
    Table { rva: 0x75DEFC0, len: 0x28, stride: 8, rows: &[0x0], by: By::Thread, fill: Fill::Zero, sites: 12, extra: &[], fields: &[], fix: &[] }, // worker_wait_sems
    Table { rva: 0x75EACC0, len: 0x14, stride: 4, rows: &[0x0], by: By::Worker, fill: Fill::Zero, sites: 5, extra: &[], fields: &[], fix: &[] }, // pass_vbuf_record_counter
    Table { rva: 0x75EACE0, len: 0x14, stride: 4, rows: &[0x0], by: By::Worker, fill: Fill::Zero, sites: 8, extra: &[], fields: &[], fix: &[] }, // pass_vbuf_mode
    Table { rva: 0x7658960, len: 0x6, stride: 1, rows: &[0x0], by: By::Slot, fill: Fill::Copy, sites: 3, extra: &[], fields: &[], fix: &[] }, // slot_bytes_147658960
    Table { rva: 0x77AEBE8, len: 0x12, stride: 1, rows: &[0x0, 0xC], by: By::Slot, fill: Fill::Copy, sites: 11, extra: &[], fields: &[], fix: &[] }, // slot_flags_a_b
    Table { rva: 0x84A1030, len: 0x23F0, stride: 1840, rows: &[0x0], by: By::Worker, fill: Fill::Zero, sites: 8, extra: &[], fields: &[], fix: &[] }, // worker_1840_1484a1030
    Table { rva: 0x84A3420, len: 0x28, stride: 8, rows: &[0x0], by: By::Worker, fill: Fill::Zero, sites: 3, extra: &[], fields: &[], fix: &[] }, // worker_qwords_1484a3420
    Table { rva: 0x85283E0, len: 0x14, stride: 4, rows: &[0x0], by: By::Worker, fill: Fill::Zero, sites: 2, extra: &[], fields: &[], fix: &[] }, // worker_u32_1485283e0
    Table { rva: 0x8528400, len: 0x28, stride: 8, rows: &[0x0], by: By::Worker, fill: Fill::Zero, sites: 1, extra: &[], fields: &[], fix: &[] }, // worker_qwords_148528400
    Table { rva: 0x8528430, len: 0x28, stride: 8, rows: &[0x0], by: By::Worker, fill: Fill::Zero, sites: 2, extra: &[], fields: &[], fix: &[] }, // worker_qwords_148528430
    Table { rva: 0x8528460, len: 0x50, stride: 16, rows: &[0x0], by: By::Worker, fill: Fill::Zero, sites: 2, extra: &[], fields: &[], fix: &[] }, // worker_16b_148528460
    Table { rva: 0x855A520, len: 0x23F0, stride: 1840, rows: &[0x0], by: By::Worker, fill: Fill::Zero, sites: 6, extra: &[], fields: &[], fix: &[] }, // worker_1840_14855a520
    Table { rva: 0x855D060, len: 0x23F0, stride: 1840, rows: &[0x0], by: By::Worker, fill: Fill::Zero, sites: 6, extra: &[], fields: &[], fix: &[] }, // worker_1840_14855d060
    Table { rva: 0x8767740, len: 0x5, stride: 1, rows: &[0x0], by: By::Worker, fill: Fill::Zero, sites: 3, extra: &[], fields: &[], fix: &[] }, // worker_bytes_148767740
    Table { rva: 0x8767745, len: 0x5, stride: 1, rows: &[0x0], by: By::Worker, fill: Fill::Zero, sites: 3, extra: &[], fields: &[], fix: &[] }, // worker_bytes_148767745
    Table { rva: 0x876FEB0, len: 0x140, stride: 64, rows: &[0x0], by: By::Worker, fill: Fill::Zero, sites: 3, extra: &[], fields: &[], fix: &[] }, // worker_64b_14876feb0
    Table { rva: 0x876FFF0, len: 0x50, stride: 16, rows: &[0x0], by: By::Worker, fill: Fill::Zero, sites: 3, extra: &[], fields: &[], fix: &[] }, // worker_16b_14876fff0
    Table { rva: 0x8770040, len: 0x50, stride: 16, rows: &[0x0], by: By::Worker, fill: Fill::Zero, sites: 25, extra: &[], fields: &[], fix: &[] }, // worker_16b_148770040
    Table { rva: 0x87BAA00, len: 0x168, stride: 72, rows: &[0x0], by: By::Worker, fill: Fill::Zero, sites: 19, extra: &[], fields: &[], fix: &[] }, // worker_72b_1487baa00
    Table { rva: 0x8FCA220, len: 0x300, stride: 128, rows: &[0x0], by: By::Slot, fill: Fill::Copy, sites: 96, extra: &[], fields: &[], fix: &[] }, // skel_draw_constants
    Table { rva: 0x8FCA520, len: 0x198, stride: 68, rows: &[0x0], by: By::Slot, fill: Fill::Copy, sites: 30, extra: &[], fields: &[], fix: &[] }, // slot_state_68b
    Table { rva: 0x8FCA6C0, len: 0x7F8, stride: 340, rows: &[0x0], by: By::Slot, fill: Fill::Copy, sites: 28, extra: &[], fields: &[], fix: &[] }, // slot_state_340b
    Table { rva: 0x8FCAEC0, len: 0x2FE8, stride: 2044, rows: &[0x0], by: By::Slot, fill: Fill::Copy, sites: 132, extra: &[], fields: &[], fix: &[] }, // slot_state_2044b
    Table { rva: 0x8FCDEB0, len: 0xF60, stride: 656, rows: &[0x0], by: By::Slot, fill: Fill::Copy, sites: 83, extra: &[], fields: &[], fix: &[] }, // slot_state_656b
    Table { rva: 0x8FCEE10, len: 0x48, stride: 12, rows: &[0x0], by: By::Slot, fill: Fill::Copy, sites: 8, extra: &[], fields: &[], fix: &[] }, // slot_state_12b
    Table { rva: 0x8FCEE60, len: 0x6C0, stride: 288, rows: &[0x0], by: By::Slot, fill: Fill::Copy, sites: 78, extra: &[], fields: &[], fix: &[] }, // slot_state_288b
    Table { rva: 0x8FCF520, len: 0x198, stride: 68, rows: &[0x0], by: By::Slot, fill: Fill::Copy, sites: 16, extra: &[], fields: &[], fix: &[] }, // slot_state_68b_b
    Table { rva: 0x8FCF880, len: 0x48, stride: 4, rows: &[0x0, 0x18, 0x30], by: By::Slot, fill: Fill::Copy, sites: 3251, extra: &[], fields: &[], fix: &[] }, // slot_dirty
    Table { rva: 0x8FCF8D4, len: 0x6, stride: 1, rows: &[0x0], by: By::Slot, fill: Fill::Copy, sites: 6, extra: &[], fields: &[], fix: &[] }, // slot_bytes_148fcf8d4
    Table { rva: 0x8FCF8E0, len: 0x18, stride: 4, rows: &[0x0], by: By::Slot, fill: Fill::Copy, sites: 12, extra: &[], fields: &[], fix: &[] }, // slot_u32_148fcf8e0
    Table { rva: 0x8FCF900, len: 0x18, stride: 4, rows: &[0x0], by: By::Slot, fill: Fill::Copy, sites: 4, extra: &[], fields: &[], fix: &[] }, // slot_u32_148fcf900
    Table { rva: 0x908F660, len: 0x30, stride: 8, rows: &[0x0], by: By::Slot, fill: Fill::Copy, sites: 6, extra: &[], fields: &[], fix: &[] }, // slot_qwords_14908f660
    Table { rva: 0x908F690, len: 0x30, stride: 8, rows: &[0x0], by: By::Slot, fill: Fill::Copy, sites: 6, extra: &[], fields: &[], fix: &[] }, // slot_qwords_14908f690
    Table { rva: 0x9C3B750, len: 0x14, stride: 4, rows: &[0x0], by: By::Worker, fill: Fill::Ones, sites: 4, extra: &[], fields: &[], fix: &[] }, // worker_u32_149c3b750
    Table { rva: 0x9C3B770, len: 0x14, stride: 4, rows: &[0x0], by: By::Worker, fill: Fill::Ones, sites: 9, extra: &[], fields: &[], fix: &[] }, // worker_u32_149c3b770
    Table { rva: 0xA942F20, len: 0x5, stride: 1, rows: &[0x0], by: By::Worker, fill: Fill::Zero, sites: 17, extra: &[], fields: &[], fix: &[] }, // worker_bytes_14a942f20
    Table { rva: 0xA942F30, len: 0x50, stride: 16, rows: &[0x0], by: By::Worker, fill: Fill::Zero, sites: 7, extra: &[], fields: &[], fix: &[] }, // worker_16b_14a942f30
    Table { rva: 0x9C3D670, len: 0x140, stride: 64, rows: &[0x0], by: By::Thread, fill: Fill::Zero, sites: 5, extra: &[], fields: &[], fix: &[] }, // subrender_workers
    Table { rva: 0x9C3D7F0, len: 0x14, stride: 4, rows: &[0x0], by: By::Rank, fill: Fill::Zero, sites: 8, extra: &[], fields: &[], fix: &[] }, // subrender_rank_budget
];

pub(crate) const RESET_TABLE: usize = 47;

pub(crate) const DIRTY_TABLE: usize = 40;

pub(crate) const SEMAPHORE_TABLE: usize = 13;

pub(crate) const STAGING_TABLE: usize = 0;

pub(crate) const VIEWPORT_POINTERS_TABLE: usize = 3;

pub(crate) const REPLAY: &[(usize, u32)] = &[
    (0x206EA0, 0x0), (0x209050, 0x800), (0x8CBED0, 0x0), (0x8CC5D0, 0x0), (0x978E60, 0x0), (0xA689C0, 0x0),
    (0xFF0120, 0x410), (0x1034A30, 0x0), (0x1181470, 0x0), (0x11818D0, 0x0), (0x15BFC30, 0x0), (0x175E380, 0x0),
    (0x204FEC0, 0x0), (0x2050590, 0x0), (0x2053340, 0x0), (0x2053670, 0x0), (0x2053D20, 0x0), (0x20543E0, 0x0),
    (0x2054740, 0x0), (0x37510C0, 0x0), (0x37517B0, 0x0), (0x37521B0, 0x0), (0x4E35520, 0x0), (0x4E55390, 0x0),
    (0x4E55600, 0x0), (0x4E55D80, 0x0), (0x4E565A0, 0x0), (0x4E57340, 0x0), (0x4E7BD10, 0x0), (0x4E96E50, 0x0),
    (0x4EFBE60, 0x0), (0x4F192A0, 0x100), (0x4F19610, 0x100), (0x4F199D0, 0x100), (0x4F19DC0, 0x100), (0x4F4DC10, 0x0),
    (0x4FA7AD0, 0x618), (0x4FA8650, 0x0), (0x4FA8840, 0x618), (0x5004200, 0x800), (0x5004850, 0x800), (0x5004C30, 0x800),
    (0x50050D0, 0x0), (0x5005BC0, 0x800), (0x50178C0, 0x0), (0x5095490, 0x0), (0x5095DE0, 0x0), (0x5096530, 0x0),
    (0x50CD410, 0x0), (0x50CF790, 0x0), (0x50D2200, 0x0), (0x50D30E0, 0x0), (0x50D3FC0, 0x0), (0x50D4700, 0x0),
    (0x50D4DC0, 0x0), (0x50D54E0, 0x0), (0x50D6C20, 0x0), (0x50D75D0, 0x0), (0x51DA8C0, 0x0), (0x51FAB80, 0x0),
    (0x5216120, 0x0), (0x52168A0, 0x0), (0x525C1F0, 0x0), (0x525CB20, 0x0), (0x5339BE0, 0x20), (0x5339F90, 0x0),
    (0x533A630, 0x0), (0x533ADA0, 0x0), (0x533B480, 0x0), (0x533BB70, 0x0), (0x533C260, 0x0), (0x533C970, 0x0),
    (0x533D270, 0x0), (0x533DB70, 0x0), (0x533E470, 0x0), (0x533ED70, 0x0), (0x533F4A0, 0x0), (0x533FE70, 0x0),
    (0x5340B70, 0x0), (0x5341290, 0x0), (0x53419F0, 0x0), (0x5342B30, 0x0), (0x5343C80, 0x0), (0x53B3B70, 0x0),
    (0x53C8630, 0x0), (0x53C8F20, 0x0), (0x53CB980, 0x0), (0x550DC10, 0x0), (0x557CD60, 0x0), (0x557D730, 0x0),
    (0x557DE80, 0x0), (0x557E540, 0x0), (0x557EC50, 0x0), (0x557F310, 0x0), (0x557F9D0, 0x0), (0x5580080, 0x0),
    (0x5580730, 0x0), (0x5580DE0, 0x0), (0x5581630, 0x0), (0x5581DC0, 0x0),
];

pub(crate) const PARTICLE_USES: &[(usize, usize)] = &[
        (0xC530A, 0),
        (0x4DE565F, 0),
        (0x4F5DD35, 0),
        (0xC5335, 1),
        (0x4AA60D, 1),
        (0x4AA666, 1),
        (0x4AA698, 1),
        (0x4F5DD60, 1),
        (0x5338C0E, 2),
];


pub(crate) const SUBRENDER: Subrender = Subrender {
    tables: TABLES,
    wait_semaphores: SEMAPHORE_TABLE,
    semaphore_create: 0x166_2430,
    replay: REPLAY,
    dirty_words: DIRTY_TABLE,
    run_phases: 0x43C_38A0,
    count: Site { at: 0x43C_38DC, len: 10, hash: "8714d4607afd522b1267c3a38173ffb0d94a49f62008abade81d286ab7baa710" },
    index_store: Site { at: 0x43C_41DB, len: 7, hash: "11a237c2ea5a0a661fa1dfccf302691247cc50e071d153350a6cfcc5170df0c1" },
    tag_index: Site { at: 0x3_7A5D, len: 8, hash: "9cd7111ac0a5b67fff08e0b9716c3796411c07fb0a40bc04f95a38abdeacdd04" },
    rank_bounds: [
        Site { at: 0x55C_C060, len: 4, hash: "c7341177c89e9d4195cd23a3aeacad7fb0608c5ef31c7d0a1d08ad923cdd69d7" },
        Site { at: 0x55C_C066, len: 4, hash: "caf22d50d52862456bb958eef98aedd1cb1e9a57e5c1dc7607c222721671334c" },
        Site { at: 0x4DE_B657, len: 4, hash: "6de1a4737c427e5fa953dabef52a2f53bd7de166df12c308b5c5cb2a046380bd" },
    ],
    async_compute: Site { at: 0x19F_4F78, len: 7, hash: "f02e4d18f149b46d5639c3677d60f7b994d2bd47da2343bf18ce8a3dc7261bf4" },
    context_slots: Site { at: 0x247_0CE4, len: 7, hash: "9c1f360c8974e5fba3b01c651c52e574a22f57260934ed1b1edad0c29275ff96" },
    track_slots: [
        Site { at: 0x4DB_D74D, len: 5, hash: "75f9de50ad8daae75fa4f05c0ab1c0115bf670529e90852c2391f1a918da3911" },
        Site { at: 0x4DB_D7E0, len: 5, hash: "72d2019d846c417635d9312a159c1ecc7314cd3f8867232428421be8ab54f1bf" },
        Site { at: 0x4DB_D7E9, len: 9, hash: "9c2933cd23ceda0bed49cf8152e9139af487b18d62c598006341fea1fc7ab6b1" },
        Site { at: 0x4DB_E4EF, len: 5, hash: "d8c1e8b66700d7b438a794a4dbc1272c1fc2cc133084ff25c9ef4958a4e7e330" },
        Site { at: 0x4DB_E572, len: 5, hash: "ceacf86be36ae08e70832244fce63fe9ded59602ecaab7dc61e8f52ab8c1230c" },
        Site { at: 0x4DB_E57C, len: 8, hash: "24d17409fb4302ca4781a96f88a95025f0b5c09b2ed1b18610d19ed1d63a7b97" },
    ],
    shadow_views: [
        Site { at: 0x106_4B45, len: 8, hash: "26a2f74f8edfc9f12b202bc0cfc4eb5a3ac49209b0dd9927c848841e06dca87a" },
        Site { at: 0x106_5347, len: 8, hash: "599284d029836ee77b14cbb3fa02d1d217fd54607e278f82c0d7ce8a7fe71702" },
    ],
    track_made: CallSite { at: 0x48_D881, hash: "9a0cc84b40e8a3e3720b2194606e719bc6d5eea2e7da6659fe8e68c328f06ad5" },
    async_queue: AsyncQueue {
        alloc: Site { at: 0x247_89AC, len: 5, hash: "5a531263bb59a6d35afdf6cf487de93e8730e53bb430eedfecb1d7e6185521c6" },
        free: Site { at: 0x248_B607, len: 5, hash: "076b2a179827dd94569007956052b16a87f1b3bdc67fb37628ad38d11f178961" },
        size: 0x860,
        construct: CallSite { at: 0x247_89C8, hash: "ddabd5091e77b407da2988654c2406545d0943e6b685a601409619c97777a4aa" },
        events_at: 0x830,
        event_create: 0x19E_CD00,
    },
    built: &[
        // `frame_viewport_ctor_q` on element 4 of a static array of
        // viewports by worker: a static initialiser's, and three a function
        // builds at its first call on the thread that makes it.
        Built { call: CallSite { at: 0x325_219D, hash: "737c4d6b4deea91c336d59046f3f37994b0f098ce6e3b486bc57acc9a4b7a4fe" }, stride: 0x730, by: By::Worker, act: Act::Copy, rows: &[0], into: None },
        Built { call: CallSite { at: 0x32B_2E09, hash: "ba63f9a3754c0ab0bb2bcbad2fbbbedbfec9dcd6d170f2d9fc7b0e054dcca471" }, stride: 0x730, by: By::Worker, act: Act::Copy, rows: &[0], into: None },
        Built { call: CallSite { at: 0x32B_439B, hash: "1c1257a163415a29f50bfe207155100a42b1fb0da134ceddcbbfb6925fc6519a" }, stride: 0x730, by: By::Worker, act: Act::Copy, rows: &[0], into: None },
        Built { call: CallSite { at: 0x106_5E98, hash: "853c9c9878813a159c64aa152f30b5122467db6d91ca5bcbc80074ed7a54d708" }, stride: 0x730, by: By::Worker, act: Act::Copy, rows: &[0], into: None },
        Built { call: CallSite { at: 0x354_C846, hash: "8dc581aa37066bf69e54269836f4084e704468cd303e32e8ce7498c7ca58337e" }, stride: 0x730, by: By::Worker, act: Act::Copy, rows: &[0], into: None },
        // The last write to element 4 where two of them are rewritten at
        // every call of their user.
        Built { call: CallSite { at: 0x106_5707, hash: "68117e1c9998c42c26f2eccac4ea43affb5883197dbc24953243ec771d47d913" }, stride: 0x730, by: By::Worker, act: Act::Copy, rows: &[0], into: None },
        Built { call: CallSite { at: 0x1D_C3DE, hash: "cfbb87671cadf1fc9d1e074c051d661e40b5cbb2014e962a47c085b4f19dcde9" }, stride: 0x730, by: By::Worker, act: Act::Copy, rows: &[0], into: None },
        // The render-phase objects' viewports by worker (post effects,
        // alpha, mirror, and the G-buffer's three arrays): element 4 in the
        // constructor, and in the method that rewrites all of them every
        // frame, where its last call sits on the second array's element.
        Built { call: CallSite { at: 0x5D4_48D7, hash: "6202a7c8ed107732ea7ce618d29dc567190e1ab6cdebcc49b117eccf82fafc78" }, stride: 0x730, by: By::Worker, act: Act::Copy, rows: &[0], into: None },
        Built { call: CallSite { at: 0x32B_5CB1, hash: "be7af769e7d354242f2310d5f8b8f643dbc3ddac89691fba9a930d861f9997f7" }, stride: 0x730, by: By::Worker, act: Act::Copy, rows: &[0], into: None },
        Built { call: CallSite { at: 0x1D1_8650, hash: "807484f414bc7eace6c5fc79522c0d74a8d588a10d8e2ff21f3dba4e976246bd" }, stride: 0x730, by: By::Worker, act: Act::Copy, rows: &[0], into: None },
        Built { call: CallSite { at: 0x5C0_C668, hash: "630be3392cfc44c70469eaee3f17e2b0ef3f981ba114f0053fc931a26bf2cee4" }, stride: 0x730, by: By::Worker, act: Act::Copy, rows: &[0], into: None },
        Built { call: CallSite { at: 0x5C0_C6A4, hash: "2fc6a9fd55b9d6aea32f22628e4895ad4ac634f7b20bbcc0170f15bb0c96d068" }, stride: 0x730, by: By::Worker, act: Act::Copy, rows: &[0], into: None },
        Built { call: CallSite { at: 0x5C0_C6E0, hash: "8027938d0c20d79b26ab126fc222e7b735f6c2df50cb3b36acad0f1b4e437747" }, stride: 0x730, by: By::Worker, act: Act::Copy, rows: &[0], into: None },
        Built { call: CallSite { at: 0x200_EC63, hash: "5eb86dcdb41b12903517fa61b63389f0df63c6c0630b15d31e752674cae950c0" }, stride: 0x730, by: By::Worker, act: Act::Copy, rows: &[0], into: None },
        Built { call: CallSite { at: 0x557_74CC, hash: "220e5b27da206d37c01ccb439ccb41d69edb585a785d8db352e871a244129c3f" }, stride: 0x730, by: By::Worker, act: Act::Copy, rows: &[0], into: None },
        Built { call: CallSite { at: 0xCD_FE4D, hash: "ac729ef88e755c81aadc495152204d3e9fa54376067426d67cdbb311406a2158" }, stride: 0x730, by: By::Worker, act: Act::Copy, rows: &[0], into: None },
        Built { call: CallSite { at: 0x65_4996, hash: "634a6bd58ead9df4778312fc8102935f028b38103b3a52b032a14a471742c411" }, stride: 0x730, by: By::Worker, act: Act::Copy, rows: &[-0x23F0, 0, 0x23F0], into: None },
        // `desc_view_pool_alloc_thunk(&handle)` for slot 5's staging
        // descriptor: the handle comes back in a temporary.
        Built { call: CallSite { at: 0x247_92E5, hash: "68c2afe58b9c8d805459dce5c7b9e4f8328352c85fc363aab0f5966e64d93703" }, stride: 8, by: By::Slot, act: Act::Call, rows: &[0], into: Some(STAGING_TABLE) },
    ],
    slot_viewports: SlotViewports { table: VIEWPORT_POINTERS_TABLE, create: 0x580_45B0, refresh: 0x249_3310, allocate: 0x4F9_7130, size: 0x730 },
    // The four render-phase objects, as long as index byte 25 needs.
    grown: &[
        (Site { at: 0x1D8_86E7, len: 5, hash: "1253c9de5339b5a446e205a2232026d7f2417a97f833d4e4430877b508bcb1ac" }, 0xC260),
        (Site { at: 0x32B_0B04, len: 5, hash: "19002bf14d28eb78c82ec840813a556cd7e7c7d4ac03ade4359169805c04d197" }, 0xC260),
        (Site { at: 0x1D8_8669, len: 5, hash: "863e386600d94eeaae659fb6712301b28ef05b9267bb40bbf32dd314d819472d" }, 0xC2A0),
        (Site { at: 0x32B_9E34, len: 5, hash: "a7e3eb359e364ad6ba4cf4f89ae58785ce44eb36dcb9c045d7435d6ba26de5c2" }, 0xC2A0),
        (Site { at: 0x1D8_85FF, len: 5, hash: "0cc572cb94f803f44a9578a6d9205015b797318fd8232b30e6bc5b2e13d057f8" }, 0xC290),
        (Site { at: 0x329_B604, len: 5, hash: "b54b47de373bebdd4d72c3b7fdc0663c5dc4c965383dba3c253082f69d9e1a4e" }, 0xC290),
        (Site { at: 0x1D8_81A5, len: 5, hash: "9bd5abcdd66099e64f100044dc68cc622e92ab11b9956b96bff4fac46fbad237" }, 0x1_1510),
        (Site { at: 0x329_6154, len: 5, hash: "1e3eeaaefe84412d97f6c743980e039f62896fdffc2e4f56624d12cce28f9b30" }, 0x1_1510),
    ],
    reset: (0x51_1AF0, RESET_TABLE),
    particles: Particles {
        alloc: Site { at: 0x15E_08D1, len: 5, hash: "9c71b7111c54eee49338db6e7b262bc1b23d9a5894dc61043633a0d092c47f8b" },
        free: Site { at: 0x4AD_E444, len: 5, hash: "29674d1b9c473d5f2034832eeda7b54048845b6aa5fd99227f801b3cb834535d" },
        size: 0x2_B7B0,
        constructor: 0x58A_4210,
        arrays: [(0x2_95E8, 4, 0xFF), (0x2_95FC, 4, 0xFF), (0x2_9610, 1, 0)],
        uses: PARTICLE_USES,
    },
    flag_at: 0x1110,
    index_at: 0x1294,
    // Far enough up that an added thread's element lies behind everything
    // of the build's in the arrays that have rows or fields behind them
    // (the dirty words' three rows of six; a phase object's viewports with
    // its other fields after them), and five in a row because rows of five
    // and of six lie back to back: two index bytes 5, 6, 7, 10, 12 or 14
    // apart would share an element.
    added: &[21, 22, 23, 24, 25],
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_is_for_the_known_build_only_and_its_indices_hold() {
        assert!(for_build("B99F876B74D4A77F03AF5F878223B27BD647B5C35A79D5DECD9F716504239E93").is_some());
        assert!(for_build("00").is_none());
        let s = &SUBRENDER;
        for i in [s.wait_semaphores, s.dirty_words, s.reset.1, s.slot_viewports.table] {
            assert!(i < s.tables.len());
        }
        assert_eq!(s.tables[s.dirty_words].rows.len(), 3);
        // Consecutive index bytes behind the build's five.
        assert!(s.added.windows(2).all(|w| w[1] == w[0] + 1));
        assert!(s.added[0] > 5);
        for site in [&s.count, &s.index_store, &s.tag_index, &s.async_compute, &s.context_slots] {
            assert!(site.len >= 5);
        }
    }
}
