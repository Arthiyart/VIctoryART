//! The title's half of streamed buffers as pieces (`VICTORY_PIECES=1`; nothing is patched
//! without it): the title's functions that give a buffer object its GPU address or read one,
//! replaced whole at their boundary with the title's lines in the title's order, a piece of our
//! card buffers where the title had the buffer's memory (`victory-gpu`'s `pieces`, whose comment
//! says what a piece is, when it is made, filled and released).
//!
//! From TrustNo1/Darner 99d6074 (Lucid, GPL-3.0-or-later, `apps/darner/src/pieces.rs` and the
//! `Pieces` table of `crates/darner-game/src/hooks.rs`), itself from CNF-Larp's `pieces.rs`
//! (recklessfish, GPL-3.0-or-later); re-done in this tree's way of patching the title
//! (`root_setters`, `pager_hooks`): only where the places are and a blake3 hash of the bytes
//! relied on are kept here, not the title's bytes, and every hash is checked before anything is
//! written (one that differs places nothing).
//!
//! On the console a buffer's memory is the GPU's too, and the title gives the GPU a buffer's
//! memory address moved from its CPU window (A) to its GPU window (B). Here a buffer whose memory
//! lies in window A is read by the card in a piece, at the piece's address:
//!
//! - `gbuf_create_resource` (title+0x6DC20; the one writer of +0x18 and +0x38 for created and
//!   placed buffers): +0x38 is the piece's address for memory in window A, the memory moved to
//!   window B otherwise; given a piece's address as the memory (the compute graph's constants,
//!   below), +0x18 is the piece's system copy. The resource object, a constant-view record
//!   (bind & 4) and every view the title's callers make are made from +0x38.
//! - `gctx_set_root_srv` (title+0x4F80240), `cctx_set_root_srv` (title+0x248FF90): the address
//!   stored moved from window A to B as the title does (a piece's stays), and told with its size
//!   (`VICTORY_ROOT_EXACT`'s `learned`, which these replacements take over from `root_setters`).
//! - The thirteen loads of +0x18 that feed the two setters read +0x38: each is followed by a
//!   compare with the context's stored address through the same register, and the size the site
//!   passes is the buffer's count x stride.
//! - `xmem_bvh_title_geometry_from_drawable_q` (title+0x4EE0430): the vertex buffer, index buffer
//!   and packed index object are taken from +0x38.
//! - `gbuf_uav_alias_slot_create_q` (title+0x6EB570): the new buffer's memory is the source
//!   object's piece (found by object), in place of its +0x18.
//! - `tex_lock` (title+0x5121690): a buffer with no resource object is pointed at +0x18 (with the
//!   offset the title adds), not at +0x38 moved back.
//! - `gbuf_release` (title+0x4FAFDB0), detoured: a buffer object's piece ends with it.
//!
//! The piece range is reserved at the first making over window A, of the windows' size, between
//! 2^37 and 2^40 (under the title's address bits), never backed: a CPU access through a piece's
//! address faults at once.

/// Bytes of the title compared by their hash.
#[derive(Clone, Copy, Debug)]
pub struct Window {
    pub at: usize,
    pub len: usize,
    pub hash: &'static str,
}

/// A load rewritten in place: `mov reg, [reg+18h]` of `len` bytes at `window.at` (its
/// displacement the last byte), hashed with the bytes after it.
#[derive(Clone, Copy, Debug)]
pub struct Load {
    pub window: Window,
    pub len: usize,
}

/// Where the title's functions, globals and context fields are.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    /// Replaced whole: create, lock, graphics root view, compute root view, ray-tracing geometry,
    /// alias slot.
    pub replaced: [Window; 6],
    /// Detoured (its first `release_entry` bytes moved): `gbuf_release`.
    pub release: Window,
    pub release_entry: usize,
    pub loads: [Load; 13],
    pub calls: Calls,
    pub globals: Globals,
    /// In the graphics context: the root view's address and size, the dirty byte (bit 0x10), the
    /// transient page whose reference the setter lets go. In the compute context: the address,
    /// the size, the dirty byte.
    pub graphics_address_at: usize,
    pub graphics_size_at: usize,
    pub graphics_dirty_at: usize,
    pub graphics_page_at: usize,
    pub compute_address_at: usize,
    pub compute_size_at: usize,
    pub compute_dirty_at: usize,
}

/// The title's functions the replacements call, by offset in the image.
#[derive(Clone, Copy, Debug)]
pub struct Calls {
    /// `xmem_alloc_gpu_memory(gpu_kind, cpu_kind, size, align) -> memory`.
    pub alloc_gpu_memory: usize,
    /// `xmem_free_gpu_memory(cpu_kind, memory)`.
    pub free_gpu_memory: usize,
    /// `gbuf_wants_d3d_resource(buf) -> byte`.
    pub wants_d3d_resource: usize,
    /// `rdev_check_hresult_fatal_q(hr)`.
    pub check_hresult: usize,
    /// `desc_view_pool_alloc_thunk(out)`: a slot of the view pool, its record at `out+0`.
    pub view_pool_alloc: usize,
    /// `gctx_transient_page_release_ref(context, page)`.
    pub transient_page_release: usize,
    /// `tex_get_plane_layout_cached(out, desc, bind, swizzle, plane)`.
    pub plane_layout: usize,
    /// `d3dx_format_bits_per_element_q(format) -> bits`.
    pub bits_per_element: usize,
    /// `gbuf_new_rw(count, stride, cpu_kind, init, bind, gpu_kind, format, format2, owner)`.
    pub new_rw: usize,
    /// `gbuf_uav_alias_slot_make_views_q(views, buffer)`, the views' release, `gbuf_release_q`.
    pub alias_make_views: usize,
    pub alias_views_release: usize,
    pub buffer_release: usize,
}

/// The title's globals the replacements read, by offset in the image.
#[derive(Clone, Copy, Debug)]
pub struct Globals {
    /// The device (its method +0x428 makes a resource at an address) and the main device (byte
    /// +0x18: its method +0x88 writes a constant-view record; else the record is written inline).
    pub device: usize,
    pub device_main: usize,
    /// The resource interface's identifier the creation passes, and the qword of the buffer
    /// description's format, samples and layout.
    pub resource_iid: usize,
    pub buffer_desc: usize,
    /// The pager's windows: A's base, their size, B's base.
    pub window_a: usize,
    pub window_size: usize,
    pub window_b: usize,
    /// The vtables of a buffer placed in a streamed resource and of a vertex buffer.
    pub placed_vtable: usize,
    pub vertex_vtable: usize,
}

const fn w(at: usize, len: usize, hash: &'static str) -> Window {
    Window { at, len, hash }
}

const fn load(at: usize, len: usize, hash: &'static str) -> Load {
    Load { window: w(at, 16, hash), len }
}

/// game_scarlett_master.exe 1.0.2.1 (checked against the image's bytes when this was written;
/// the functions' extents are their unwind entries', the compute setter, a leaf, to its `ret`).
pub const TITLE: Layout = Layout {
    replaced: [
        w(0x006_dc20, 0x23e, "458daf2405e3ed5139309b2fead623aec760f90f385086cbe22d5bea778edb5d"),
        w(0x512_1690, 0x2e3, "e4d99d5f79b13e9ea0b93416ade409db69ab87326c546de92ef3dd38d7fd1afe"),
        w(0x4f8_0240, 0x7c, "3c8adc71ed4038c6c4a13f384221deeb0e2ddca873a60aac77bfdbe41d400c7a"),
        w(0x248_ff90, 0x3e, "91694c2a0f25a09cd0c8cfd79b2eaed5378859c9d3f2ff89807454013922d29f"),
        w(0x4ee_0430, 0x134, "b425bc43a169688b5bfe10456e7d638fd6dcf301892a5885a4e8c79dc1d85b30"),
        w(0x06e_b570, 0x140, "c1229aaa9462ddad26661928ac4b0edf3147bd4b1ab2bf092edb45ab294aa061"),
    ],
    release: w(0x4fa_fdb0, 0x5a, "85a3c486dee888a9d065f5b27c4fd30d3eeaeefc3bd2bfcf5817630cf1b1be7a"),
    release_entry: 5,
    loads: [
        load(0x003_3ef9, 4, "d4afac5e5ae043b38c61cdc5174d7b7e3c2c183956792d5c296a27acfdadd371"),
        load(0x003_433e, 4, "e0428c29c0d2fb5558868e2a5e18b09c1648f1feace6dc81a386031f8e54bfdf"),
        load(0x09d_3995, 4, "33f6d94623cf838b9f28964e1e669eda8506d5a0ba85397a9adbb2c5f02ea683"),
        load(0x0ef_5f6f, 4, "8792abbb5a012a95ecb46918e8f25ff308b09afadd8acd0b9b3d5525b4aa0d5c"),
        load(0x142_01c5, 4, "71953157ae8cdf3320dbef692f11a0cf3dd6fda9513d56450e4b0b4d2afb4027"),
        load(0x39d_b069, 4, "54189ba29aeeb6b003696c62019ddedd458c05a3f7803b70b3706667f4368b00"),
        load(0x39d_b2f6, 4, "1fa0e99436b995ff0a1730a2d6e9bff1a4dd9b21258ce5d0b722e34a06e9c3a5"),
        load(0x3a0_0efc, 4, "9c35fb4b51e3d72a0dd429cf02c2e7f8603f3b73abe5feeb229fb98eb2b16922"),
        load(0x43c_5937, 5, "5ff14f5b2c827fd40e2e900f49e110e2d63e069c07a143f0cfc1e62ad6748e88"),
        load(0x4b9_5c27, 4, "9011f8fa57f6030f819ccb993204c15d01f6da8b800e2767719181eb507471d5"),
        load(0x4e9_6cbb, 4, "9c35fb4b51e3d72a0dd429cf02c2e7f8603f3b73abe5feeb229fb98eb2b16922"),
        load(0x4f8_01c6, 4, "9c35fb4b51e3d72a0dd429cf02c2e7f8603f3b73abe5feeb229fb98eb2b16922"),
        load(0x325_a33b, 4, "3b6530987d293fe7361822aad75e22fa2e9cb6e0c854e7d4d3c908e7b5cfa706"),
    ],
    calls: Calls {
        alloc_gpu_memory: 0x247_4690,
        free_gpu_memory: 0x010_86b0,
        wants_d3d_resource: 0x55a_c2b0,
        check_hresult: 0x4e9_b660,
        view_pool_alloc: 0x006_de60,
        transient_page_release: 0x4da_9f50,
        plane_layout: 0x512_1980,
        bits_per_element: 0x4d9_f3c0,
        new_rw: 0x06e_baa0,
        alias_make_views: 0x06e_b6b0,
        alias_views_release: 0x119_0230,
        buffer_release: 0x4fa_f600,
    },
    globals: Globals {
        device: 0x75d_f048,
        device_main: 0x875_9d00,
        resource_iid: 0x63f_a690,
        buffer_desc: 0x615_c080,
        window_a: 0x9e1_dac0,
        window_size: 0x9e1_dac8,
        window_b: 0x9e1_dad0,
        placed_vtable: 0x61e_0350,
        vertex_vtable: 0x65f_6fb0,
    },
    graphics_address_at: 0xda40,
    graphics_size_at: 0xda60,
    graphics_dirty_at: 0x24,
    graphics_page_at: 0x4_7a00,
    compute_address_at: 0xdac0,
    compute_size_at: 0xdae0,
    compute_dirty_at: 0x1_252c,
};

/// What the graphics side does with pieces (`victory-gpu`'s `pieces`), handed in by the launcher.
#[derive(Clone, Copy)]
pub struct Cards {
    /// A buffer object (its vtable) over `len` bytes at `system`, `streamed` if in window A: the
    /// piece's address, if it got one.
    pub make: fn(object: usize, vtable: usize, system: usize, len: usize, streamed: bool) -> Option<u64>,
    /// The piece made at an address was not used after all.
    pub unmade: fn(address: u64),
    /// A buffer object ends.
    pub ended: fn(object: usize),
    /// Whether an address is a piece's.
    pub holds: fn(at: u64, len: u64) -> bool,
    /// The system copy of a piece's address.
    pub system: fn(address: u64) -> Option<u64>,
    /// The piece of the compute graph's source object, for that many bytes.
    pub alias_source: fn(object: usize, size: u64) -> Option<u64>,
    /// Window-A memory goes back to the pager.
    pub released: fn(system: usize, len: usize),
    /// The piece range was reserved, or could not be.
    pub open: fn(base: usize, len: usize),
    pub not_reserved: fn(len: usize),
    /// The vtables of a placed buffer and of a vertex buffer.
    pub classes: fn(placed: usize, vertex: usize),
}

/// Told what a root view setter stored: compute or graphics, the address, the size
/// (`root_setters::Learned`).
pub type Learned = fn(compute: bool, address: u64, size: u64);

/// What [`apply`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Patched {
    Off,
    /// Everything placed.
    Done,
    /// The bytes are not the ones expected: left alone.
    Differs,
    Failed(&'static str),
}

#[cfg(windows)]
mod imp {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

    use super::{Cards, Layout, Learned};

    pub(super) struct At {
        pub(super) l: Layout,
        pub(super) base: usize,
        pub(super) cards: Cards,
        pub(super) learned: Option<Learned>,
    }

    pub(super) static AT: OnceLock<At> = OnceLock::new();
    /// `gbuf_release` as it was (its moved entry).
    pub(super) static RELEASE: AtomicUsize = AtomicUsize::new(0);

    fn at() -> &'static At {
        AT.get().expect("set before the replacements are written")
    }

    /// A value of `T` at `at` (title memory, any alignment).
    ///
    /// # Safety
    /// `at` is readable for `T`.
    unsafe fn get<T: Copy>(at: usize) -> T {
        unsafe { (at as *const T).read_unaligned() }
    }

    /// # Safety
    /// `at` is writable for `T`.
    unsafe fn put<T>(at: usize, value: T) {
        unsafe { (at as *mut T).write_unaligned(value) }
    }

    impl At {
        fn f(&self, rva: usize) -> usize {
            self.base + rva
        }
        fn global(&self, rva: usize) -> u64 {
            // SAFETY: a global of the title's image, eight bytes.
            unsafe { get::<u64>(self.base + rva) }
        }
        /// The pager's windows: A's base, their size, B's base.
        pub(super) fn windows(&self) -> (u64, u64, u64) {
            let g = &self.l.globals;
            (self.global(g.window_a), self.global(g.window_size), self.global(g.window_b))
        }
        /// `x` moved from window B to window A where it lies in B.
        pub(super) fn b_to_a(&self, x: u64) -> u64 {
            let (a, size, b) = self.windows();
            if x >= b && x < b.wrapping_add(size) { x - b + a } else { x }
        }
        /// `x` moved from window A to window B where it lies in A, as the title does.
        fn a_to_b(&self, x: u64) -> u64 {
            let (a, size, b) = self.windows();
            if x >= a && x < a.wrapping_add(size) { x - a + b } else { x }
        }
        /// Whether `[x, x + len)` lies in window A.
        fn in_a(&self, x: u64, len: u64) -> bool {
            let (a, size, _) = self.windows();
            size != 0 && x >= a && x.checked_add(len.max(1)).is_some_and(|end| end <= a.wrapping_add(size))
        }
        /// `rdev_check_hresult_fatal_q(hr)`.
        fn check(&self, hr: i32) {
            // SAFETY: the title's function of one argument.
            let f: extern "system" fn(u64) -> u64 = unsafe { std::mem::transmute(self.f(self.l.calls.check_hresult)) };
            f(hr as u32 as u64);
        }
    }

    /// The piece range, reserved at the first making over window A (0: not yet; 1: refused).
    static RANGE_STATE: AtomicU32 = AtomicU32::new(0);

    /// Reserves the piece range once, of the windows' size, between 2^37 and 2^40 (under the
    /// title's address bits), never backed. Whether it is there.
    fn range_open(a: &At) -> bool {
        match RANGE_STATE.load(Ordering::Acquire) {
            2 => return true,
            1 => return false,
            _ => {}
        }
        static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        match RANGE_STATE.load(Ordering::Acquire) {
            2 => return true,
            1 => return false,
            _ => {}
        }
        let size = a.windows().1 as usize;
        let reserved = reserve(size);
        match reserved {
            Some(base) => {
                (a.cards.open)(base, size);
                RANGE_STATE.store(2, Ordering::Release);
                true
            }
            None => {
                (a.cards.not_reserved)(size);
                RANGE_STATE.store(1, Ordering::Release);
                false
            }
        }
    }

    /// `size` bytes of address space between 2^37 and 2^40, reserved, never backed.
    fn reserve(size: usize) -> Option<usize> {
        use windows_sys::Win32::System::Memory::{
            MEM_ADDRESS_REQUIREMENTS, MEM_EXTENDED_PARAMETER, MEM_RESERVE, MemExtendedParameterAddressRequirements,
            PAGE_NOACCESS, VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const MEM_TOP_DOWN: u32 = 0x10_0000;
        if size == 0 {
            return None;
        }
        let mut requirements = MEM_ADDRESS_REQUIREMENTS {
            LowestStartingAddress: (1usize << 37) as *mut _,
            HighestEndingAddress: ((1usize << 40) - 1) as *mut _,
            Alignment: 0,
        };
        let mut parameter = MEM_EXTENDED_PARAMETER::default();
        parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
        parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
        // SAFETY: address space only, of our choosing in the range above; the parameter points
        // at `requirements`, which outlives the call.
        let at = unsafe {
            VirtualAlloc2(GetCurrentProcess(), std::ptr::null(), size, MEM_RESERVE | MEM_TOP_DOWN, PAGE_NOACCESS, &mut parameter, 1)
        };
        (!at.is_null()).then_some(at as usize)
    }

    /// In place of `gbuf_create_resource(buf, init) -> byte`. The buffer: +8 the count, +0xC the
    /// stride (low 12 bits), +0xE the bind, +0x10 mem_flags (cpu_kind bits 0-1, owned bit 2,
    /// gpu_kind bits 3-4), +0x18 the memory, +0x20 the resource object, +0x38 the GPU address or
    /// record. `init`: +0 a source, +8 its bytes, +0x10 memory to make the buffer at.
    pub(super) extern "system" fn create(buf: usize, init: usize) -> u64 {
        // SAFETY: the buffer the title passed, alive for this call, and its initial data if not
        // null.
        u64::from(unsafe { create_buffer(buf, init) })
    }

    /// # Safety
    /// `buf` is a live buffer object; `init` null or its initial data.
    unsafe fn create_buffer(buf: usize, init: usize) -> bool {
        let a = at();
        let c = &a.l.calls;
        let cards = &a.cards;
        // SAFETY: by the contract, throughout; the functions called are the title's, with their
        // arguments.
        unsafe {
            let bind = get::<u16>(buf + 0xE);
            let size = get::<u32>(buf + 8).wrapping_mul(u32::from(get::<u16>(buf + 0xC) & 0xFFF));
            let rounded = if bind & 4 != 0 || bind & 3 != 0 { size.wrapping_add(15) & !15 } else { size };
            // The description (64 bytes): a buffer of `rounded` bytes, one high, deep and mip;
            // the format, samples and layout from the title's qword (twice); its flags from the
            // bind (0x80 unordered access, 0x10 the console's 0x20000).
            let mut desc = [0u8; 64];
            desc[0..4].copy_from_slice(&1u32.to_le_bytes());
            desc[16..24].copy_from_slice(&u64::from(rounded).to_le_bytes());
            desc[24..32].copy_from_slice(&0x1_0001_0000_0001u64.to_le_bytes());
            let shape = a.global(a.l.globals.buffer_desc);
            desc[32..40].copy_from_slice(&shape.to_le_bytes());
            desc[40..48].copy_from_slice(&shape.to_le_bytes());
            let flags = ((u32::from(bind) >> 5) | (u32::from(bind) << 13)) & 0x20004;
            desc[48..52].copy_from_slice(&flags.to_le_bytes());
            let memory = if init == 0 || get::<u64>(init + 0x10) == 0 {
                let mem_flags = get::<u8>(buf + 0x10);
                let alloc: extern "system" fn(u64, u64, u64, u64) -> u64 = std::mem::transmute(a.f(c.alloc_gpu_memory));
                let memory = alloc(u64::from(mem_flags >> 3 & 3), u64::from(mem_flags & 3), u64::from(size), 16);
                if memory == 0 {
                    return false;
                }
                put::<u8>(buf + 0x10, get::<u8>(buf + 0x10) | 4);
                if init != 0 && get::<u64>(init) != 0 {
                    std::ptr::copy_nonoverlapping(get::<u64>(init) as *const u8, memory as *mut u8, get::<u64>(init + 8) as usize);
                }
                memory
            } else {
                get::<u64>(init + 0x10)
            };
            // Where the GPU reads the bytes, and where the CPU has them.
            let mut piece = None;
            let (gpu, system) = if (cards.holds)(memory, 1) {
                (memory, (cards.system)(memory).unwrap_or(memory))
            } else {
                let in_a = a.b_to_a(memory);
                let streamed = a.in_a(in_a, u64::from(size));
                if streamed && range_open(a) {
                    piece = (cards.make)(buf, get::<usize>(buf), in_a as usize, size as usize, true);
                } else {
                    // (A piece the object had before, over window A, is not its any more.)
                    let _ = (cards.make)(buf, get::<usize>(buf), in_a as usize, size as usize, false);
                }
                (piece.unwrap_or_else(|| a.a_to_b(memory)), memory)
            };
            let wants: extern "system" fn(usize) -> u64 = std::mem::transmute(a.f(c.wants_d3d_resource));
            if wants(buf) & 0xff != 0 {
                let device = a.global(a.l.globals.device) as usize;
                // The title's device; its method +0x428 makes a resource at an address (device,
                // address, description, layout, clear value, interface, out).
                let make: extern "system" fn(usize, u64, *const u8, u32, usize, usize, usize) -> i32 =
                    std::mem::transmute(get::<usize>(get::<usize>(device) + 0x428));
                let hr = make(device, gpu, desc.as_ptr(), u32::MAX, 0, a.f(a.l.globals.resource_iid), buf + 0x20);
                a.check(hr);
                if hr < 0 {
                    let mem_flags = get::<u16>(buf + 0x10);
                    if mem_flags & 4 != 0 {
                        let free: extern "system" fn(u64, u64) -> u64 = std::mem::transmute(a.f(c.free_gpu_memory));
                        free(u64::from(mem_flags & 3), memory);
                    }
                    if let Some(piece) = piece {
                        (cards.unmade)(piece);
                    }
                    return false;
                }
            } else {
                put::<u64>(buf + 0x20, 0);
            }
            put::<u64>(buf + 0x18, system);
            put::<u64>(buf + 0x38, gpu);
            if bind & 4 != 0 {
                let mut slot = [0u64; 7];
                let alloc: extern "system" fn(*mut u64) -> u64 = std::mem::transmute(a.f(c.view_pool_alloc));
                alloc(slot.as_mut_ptr());
                let record = slot[0];
                put::<u64>(buf + 0x38, record);
                let main = a.global(a.l.globals.device_main) as usize;
                if get::<u8>(main + 0x18) != 0 {
                    let view: [u64; 2] = [gpu, u64::from(rounded)];
                    // The main device's method +0x88 writes a constant view of {address, size}.
                    let write: extern "system" fn(usize, *const u64, u64) -> u64 =
                        std::mem::transmute(get::<usize>(get::<usize>(main) + 0x88));
                    write(main, view.as_ptr(), record);
                } else {
                    put::<u64>(record as usize, gpu.wrapping_add(1 << 52));
                    put::<u64>(record as usize + 8, ((u64::from(rounded) + 15) >> 4) | 0x2_403C_0000_0000);
                }
            }
            true
        }
    }

    /// In place of `gctx_set_root_srv(context, address, size) -> size`: the context's transient
    /// page reference let go, then the address stored (moved from window A to B, as the title
    /// does) and its size (a dword), the view marked dirty.
    pub(super) extern "system" fn graphics_root_view(context: usize, address: u64, size: u64) -> u64 {
        let a = at();
        let l = &a.l;
        // SAFETY: the title's recording context, alive for this call.
        unsafe {
            let page = get::<u64>(context + l.graphics_page_at);
            put::<u64>(context + l.graphics_page_at, 0);
            if page != 0 {
                let release: extern "system" fn(usize, u64) -> u64 = std::mem::transmute(a.f(l.calls.transient_page_release));
                release(context, page);
            }
            let address = a.a_to_b(address);
            let size = u64::from(size as u32);
            put::<u64>(context + l.graphics_address_at, address);
            put::<u64>(context + l.graphics_size_at, size);
            put::<u8>(context + l.graphics_dirty_at, get::<u8>(context + l.graphics_dirty_at) | 0x10);
            if let Some(learned) = a.learned {
                learned(false, address, size);
            }
            size
        }
    }

    /// In place of `cctx_set_root_srv(context, address, size) -> size`.
    pub(super) extern "system" fn compute_root_view(context: usize, address: u64, size: u64) -> u64 {
        let a = at();
        let l = &a.l;
        // SAFETY: the title's recording context, alive for this call.
        unsafe {
            let address = a.a_to_b(address);
            let size = u64::from(size as u32);
            put::<u64>(context + l.compute_address_at, address);
            put::<u64>(context + l.compute_size_at, size);
            put::<u8>(context + l.compute_dirty_at, get::<u8>(context + l.compute_dirty_at) | 0x10);
            if let Some(learned) = a.learned {
                learned(true, address, size);
            }
            size
        }
    }

    /// In place of `xmem_bvh_title_geometry_from_drawable_q(out, geometry, opaque, own_format)`:
    /// the 48-byte geometry `out` from the drawable's `geometry` (+8 the vertex buffer, whose +0x40
    /// is its format; +0x10 the index buffer; +0x40 the packed index object, if any, whose +0 is a
    /// buffer and +0xA its index count in the low 23 bits, in triangles).
    pub(super) extern "system" fn bvh_geometry(out: usize, geometry: usize, opaque: u64, own_format: u64) -> u64 {
        // SAFETY: the title's objects, alive for this call.
        unsafe {
            let packed = get::<usize>(geometry + 0x40);
            let vb = get::<usize>(geometry + 8);
            let ib = get::<usize>(geometry + 0x10);
            let indices = if packed != 0 { (get::<u32>(packed + 0xA) & 0x7F_FFFF).wrapping_mul(3) } else { get::<u32>(ib + 8) };
            let format = get::<usize>(vb + 0x40);
            let flags = ((opaque as u8).wrapping_add(opaque as u8) | (get::<u8>(out) & 0xF8)).wrapping_add(1);
            put::<u8>(out, flags);
            put::<u64>(out + 8, get::<u64>(vb + 0x38));
            put::<u8>(out + 0x18, 6);
            put::<u16>(out + 0x1A, 12);
            put::<u32>(out + 0x24, get::<u32>(format));
            put::<u32>(out + 0x1C, get::<u32>(format + 0x138) >> 10);
            put::<u32>(out + 0x20, indices);
            if packed != 0 || ib == 0 {
                put::<u64>(out + 0x10, 0);
                put::<u8>(out + 0x19, 0x39);
            } else {
                put::<u64>(out + 0x10, get::<u64>(ib + 0x38));
                put::<u8>(out + 0x19, if get::<u16>(ib + 0xC) & 0xFFF == 2 { 0x39 } else { 0x2A });
            }
            put::<u64>(out + 0x28, 0);
            if own_format as u8 != 0 {
                put::<u8>(out + 0x18, get::<u8>(format + 0x104));
                put::<u16>(out + 0x1A, u16::from(get::<u8>(format + 0xD0)));
            }
            if packed != 0 {
                put::<u64>(out + 0x10, get::<u64>(get::<usize>(packed) + 0x38));
                put::<u8>(out + 0x19, 0x35);
            }
            put::<u64>(out + 0x28, 0);
        }
        0
    }

    /// In place of `gbuf_uav_alias_slot_create_q(slot, key, source) -> byte`: an unordered-access
    /// buffer of `source+0x28` bytes (format 57, two bytes an element, bind 0x88) over the
    /// source's buffer (`source+0x10`), at its piece's address, or over a copy of `source+0x18`;
    /// its two views in the slot (+0x18, +0x20), the slot keyed (+0) and counted (+8) on success.
    pub(super) extern "system" fn uav_alias(slot: usize, key: u64, source: usize) -> u64 {
        let a = at();
        let c = &a.l.calls;
        // SAFETY: the title's slot and source, alive for this call; the functions are the
        // title's, with their arguments.
        unsafe {
            let size = get::<u32>(source + 0x28);
            let buffer = get::<usize>(source + 0x10);
            let mut init = [0u8; 0x28];
            if buffer != 0 {
                let memory = (a.cards.alias_source)(buffer, u64::from(size)).unwrap_or(get::<u64>(buffer + 0x18));
                init[0x10..0x18].copy_from_slice(&memory.to_le_bytes());
                init[0x18..0x20].copy_from_slice(&u64::from(size).to_le_bytes());
            } else {
                let from = get::<u64>(source + 0x18);
                if from == 0 {
                    return 0;
                }
                init[0..8].copy_from_slice(&from.to_le_bytes());
                init[8..0x10].copy_from_slice(&u64::from(size).to_le_bytes());
            }
            let bits: extern "system" fn(u64) -> u64 = std::mem::transmute(a.f(c.bits_per_element));
            let stride = (bits(0x39) as u32) >> 3;
            let new_rw: extern "system" fn(u64, u64, u64, *const u8, u64, u64, u64, u64, u64) -> usize =
                std::mem::transmute(a.f(c.new_rw));
            let made = new_rw(u64::from(size >> 1), u64::from(stride), 0, init.as_ptr(), 0x88, 0, 0xFF, 0x39, 0);
            put::<usize>(slot + 0x10, made);
            let views_release: extern "system" fn(usize) -> u64 = std::mem::transmute(a.f(c.alias_views_release));
            let counted = &*((slot + 8) as *const std::sync::atomic::AtomicU32);
            if made == 0 {
                put::<u64>(slot, 0);
                counted.swap(0, Ordering::SeqCst);
                views_release(slot + 0x18);
                put::<usize>(slot + 0x10, 0);
                return 0;
            }
            let make_views: extern "system" fn(usize, usize) -> u64 = std::mem::transmute(a.f(c.alias_make_views));
            make_views(slot + 0x18, made);
            if get::<u64>(slot + 0x18) == 0 || get::<u64>(slot + 0x20) == 0 {
                views_release(slot + 0x18);
                let release: extern "system" fn(usize) -> u64 = std::mem::transmute(a.f(c.buffer_release));
                release(get::<usize>(slot + 0x10));
                put::<u64>(slot, 0);
                counted.swap(0, Ordering::SeqCst);
                put::<usize>(slot + 0x10, 0);
                return 0;
            }
            put::<u64>(slot, key);
            counted.swap(1, Ordering::SeqCst);
            1
        }
    }

    /// In place of `tex_lock(lock) -> byte`: the title's four paths (a texture, a format-44
    /// buffer with memory, a buffer with no resource object, a buffer with one), the third
    /// pointed at +0x18.
    pub(super) extern "system" fn lock(lock: usize) -> u64 {
        // SAFETY: the lock the title passed and its resource, alive for this call.
        u64::from(unsafe { lock_resource(lock) })
    }

    /// # Safety
    /// `lock` is a live lock whose resource (+0x30) is live.
    unsafe fn lock_resource(lock: usize) -> bool {
        let a = at();
        // SAFETY: by the contract, throughout; the functions are the title's.
        unsafe {
            let r = get::<usize>(lock + 0x30);
            let mem_flags = get::<u16>(r + 0x10);
            let kind = mem_flags & 0x1F80;
            let bytes = get::<u32>(r + 8).wrapping_mul(u32::from(get::<u16>(r + 0xC) & 0xFFF));
            let added = if mem_flags & 0x2040 != 0 { u64::from(get::<u32>(r + 0x14)) } else { 0 };
            // A texture: the subresource's range of its plane's layout, mapped.
            if kind == 0x980 {
                let sub = get::<u32>(lock + 0x38);
                let mips = u32::from(get::<u8>(r + 0x42));
                let resource = get::<usize>(r + 0x20);
                let mip = sub % mips;
                let format = get::<u8>(r + 0x3F);
                let planes = if format == 0x14 || format == 0x76 { 2 } else { 1 };
                let slice = sub / mips / planes;
                let arrays = if get::<u8>(r + 0x3E) != 3 { u32::from(get::<u16>(r + 0x3C)) } else { 1 };
                let plane = sub / arrays.wrapping_mul(mips);
                let swizzle = (mem_flags & 0xFF00) | ((mem_flags & 0xFF) >> 3 & 3);
                let mut layout = [0u64; 0x6D0 / 8];
                let plane_layout: extern "system" fn(*mut u64, usize, u64, u64, u64) -> u64 =
                    std::mem::transmute(a.f(a.l.calls.plane_layout));
                plane_layout(layout.as_mut_ptr(), r + 0x38, u64::from(get::<u16>(r + 0xE)), u64::from(swizzle), u64::from(plane));
                let bytes_of = |at: usize| get::<u64>(layout.as_ptr() as usize + at);
                let level = 0x38 + 0x70 * mip as usize;
                let offset = u64::from(slice).wrapping_mul(bytes_of(0x10)).wrapping_add(bytes_of(level + 8));
                let size = bytes_of(level);
                let pitch = get::<u32>(layout.as_ptr() as usize + level + 0x1C);
                let slice_pitch = bytes_of(level + 0x10) as u32;
                let range: [u64; 2] = [u64::from(offset as u32), u64::from((size as u32).wrapping_add(offset as u32))];
                let map: extern "system" fn(usize, u32, *const u64, usize) -> i32 =
                    std::mem::transmute(get::<usize>(get::<usize>(resource) + 0x40));
                let hr = map(resource, 0, range.as_ptr(), lock);
                a.check(hr);
                if hr < 0 {
                    return false;
                }
                put::<u32>(lock + 8, pitch);
                put::<u32>(lock + 0xC, slice_pitch);
                put::<u32>(lock + 0x18, size as u32);
                put::<usize>(lock + 0x10, resource);
                put::<u64>(lock, a.b_to_a(u64::from(offset as u32).wrapping_add(get::<u64>(lock))));
                return true;
            }
            // Format 44 with memory: its memory and the subresource's offset.
            if kind == 0x1600 && get::<u64>(r + 0x18) != 0 {
                let memory = a.b_to_a(get::<u64>(r + 0x18));
                put::<u64>(lock, memory.wrapping_add(u64::from(get::<u32>(lock + 0x38))));
                put::<u64>(lock + 8, 0);
                put::<u32>(lock + 0x18, bytes);
                put::<u64>(lock + 0x10, 0);
                return true;
            }
            let resource = get::<usize>(r + 0x20);
            // No resource object: its memory, where the CPU has the bytes.
            if resource == 0 {
                put::<u64>(lock, get::<u64>(r + 0x18).wrapping_add(added));
                put::<u64>(lock + 8, 0);
                put::<u32>(lock + 0x18, bytes);
                put::<u64>(lock + 0x10, 0);
                return true;
            }
            // A resource object: the whole buffer mapped.
            let range: [u64; 2] = [0, u64::from(bytes)];
            let map: extern "system" fn(usize, u32, *const u64, usize) -> i32 =
                std::mem::transmute(get::<usize>(get::<usize>(resource) + 0x40));
            let hr = map(resource, get::<u32>(lock + 0x38), range.as_ptr(), lock);
            a.check(hr);
            if hr < 0 {
                return false;
            }
            put::<u64>(lock + 8, 0);
            put::<u32>(lock + 0x18, bytes);
            put::<usize>(lock + 0x10, resource);
            put::<u64>(lock, get::<u64>(lock).wrapping_add(added));
            true
        }
    }

    /// In place of `gbuf_release(buffer)`: the buffer object's piece ends, then the function runs.
    pub(super) extern "system" fn buffer_released(buffer: usize, rdx: u64, r8: u64, r9: u64) -> u64 {
        // SAFETY: the moved entry, set before the detour was written; the four argument
        // registers passed as found.
        let original: extern "system" fn(usize, u64, u64, u64) -> u64 = unsafe { std::mem::transmute(RELEASE.load(Ordering::Acquire)) };
        if buffer != 0 {
            (at().cards.ended)(buffer);
        }
        original(buffer, rdx, r8, r9)
    }

    /// Whether everything is placed (the pager's releases may then be told).
    pub(super) static PLACED: AtomicBool = AtomicBool::new(false);
}

/// The relay and the moved entry in our code room: offsets, per slot.
const RELAY: usize = 0;
const MOVED: usize = 16;
const EACH: usize = 64;

/// `jmp [rip+0]` with the 64-bit target after it.
fn far_jump(to: usize) -> [u8; 14] {
    let mut c = [0u8; 14];
    c[..6].copy_from_slice(&[0xff, 0x25, 0, 0, 0, 0]);
    c[6..].copy_from_slice(&(to as u64).to_le_bytes());
    c
}

fn sane(l: &Layout) -> bool {
    let windows = l.replaced.iter().chain([&l.release]).chain(l.loads.iter().map(|x| &x.window));
    windows.clone().all(|w| w.hash.len() == 64 && w.len >= 5)
        && l.release_entry >= 5
        && l.release_entry < l.release.len
        && MOVED + l.release_entry + 5 <= EACH
        && l.loads.iter().all(|x| x.len >= 4 && x.len <= x.window.len)
        // No two places meet.
        && {
            let mut all: Vec<(usize, usize)> = windows.map(|w| (w.at, w.at + w.len)).collect();
            all.sort_unstable();
            all.windows(2).all(|p| p[0].1 <= p[1].0)
        }
}

/// Writes `code` over the title's bytes at `at`.
///
/// # Safety
/// `at..at + code.len()` is code of the mapped image that no thread runs.
#[cfg(windows)]
unsafe fn write(at: usize, code: &[u8]) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut old = 0;
    // SAFETY: by the caller; the protection is put back.
    unsafe {
        if VirtualProtect(at as *const _, code.len(), PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return false;
        }
        std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, code.len());
        VirtualProtect(at as *const _, code.len(), old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), at as *const _, code.len());
    }
    true
}

/// Replaces the six functions, rewrites the thirteen loads and detours `gbuf_release` of `layout`
/// in the image of `size` bytes at `base`; every hash (and each load's displacement byte, 0x18)
/// is checked before anything is written. `learned` is told what the root view setters store.
///
/// # Safety
/// The image stays mapped and no thread runs its code yet; call once, before `root_setters`
/// (whose two setters these replace).
#[cfg(windows)]
pub unsafe fn apply(base: usize, size: usize, layout: &Layout, cards: Cards, learned: Option<Learned>) -> Patched {
    use std::sync::atomic::Ordering;
    if !sane(layout) {
        return Patched::Failed("the layout is not consistent");
    }
    let matches = |w: &Window| {
        if !w.at.checked_add(w.len).is_some_and(|end| end <= size) {
            return false;
        }
        // SAFETY: inside the mapped image (checked just above).
        let there = unsafe { std::slice::from_raw_parts((base + w.at) as *const u8, w.len) };
        blake3::hash(there).to_hex().as_str() == w.hash
    };
    let windows = layout.replaced.iter().chain([&layout.release]).chain(layout.loads.iter().map(|x| &x.window));
    if !windows.clone().all(matches) {
        return Patched::Differs;
    }
    // SAFETY: inside the image (hashed above).
    if !layout.loads.iter().all(|x| unsafe { ((base + x.window.at + x.len - 1) as *const u8).read() } == 0x18) {
        return Patched::Differs;
    }
    let g = &layout.globals;
    if ![g.device, g.device_main, g.resource_iid, g.buffer_desc, g.window_a, g.window_size, g.window_b]
        .iter()
        .all(|&at| at.checked_add(8).is_some_and(|end| end <= size))
    {
        return Patched::Failed("the title's globals lie outside the image");
    }
    let Some(room) = crate::console_insn::near(base + layout.replaced[0].at) else {
        return Patched::Failed("no room for code near the title's");
    };
    let hooks = [
        imp::create as *const () as usize,
        imp::lock as *const () as usize,
        imp::graphics_root_view as *const () as usize,
        imp::compute_root_view as *const () as usize,
        imp::bvh_geometry as *const () as usize,
        imp::uav_alias as *const () as usize,
    ];
    // Everything made before the title's bytes change: a relay per replaced function, and for
    // `gbuf_release` a relay and its moved entry.
    let mut jumps: Vec<(usize, Vec<u8>)> = Vec::new();
    for (k, f) in layout.replaced.iter().enumerate() {
        let at = base + f.at;
        let here = room + k * EACH;
        let Some(jump) = crate::console_insn::jump(at, here + RELAY) else {
            return Patched::Failed("out of reach");
        };
        let relay = far_jump(hooks[k]);
        // SAFETY: our memory for code, which nothing runs yet.
        unsafe { std::ptr::copy_nonoverlapping(relay.as_ptr(), (here + RELAY) as *mut u8, relay.len()) };
        jumps.push((at, jump.to_vec()));
    }
    {
        let at = base + layout.release.at;
        let here = room + layout.replaced.len() * EACH;
        let entry = layout.release_entry;
        // SAFETY: inside the image (hashed above).
        let mut moved = unsafe { std::slice::from_raw_parts(at as *const u8, entry) }.to_vec();
        let (Some(back), Some(jump)) =
            (crate::console_insn::jump(here + MOVED + entry, at + entry), crate::console_insn::jump(at, here + RELAY))
        else {
            return Patched::Failed("out of reach");
        };
        moved.extend(back);
        let relay = far_jump(imp::buffer_released as *const () as usize);
        // SAFETY: our memory for code, which nothing runs yet.
        unsafe {
            std::ptr::copy_nonoverlapping(relay.as_ptr(), (here + RELAY) as *mut u8, relay.len());
            std::ptr::copy_nonoverlapping(moved.as_ptr(), (here + MOVED) as *mut u8, moved.len());
        }
        imp::RELEASE.store(here + MOVED, Ordering::Release);
        let mut jump = jump.to_vec();
        jump.resize(entry, 0xcc);
        jumps.push((at, jump));
    }
    if imp::AT.set(imp::At { l: *layout, base, cards, learned }).is_err() {
        return Patched::Failed("placed once already");
    }
    (cards.classes)(base + g.placed_vtable, base + g.vertex_vtable);
    // The loads first (each one byte, the displacement), then the entries.
    let mut done = true;
    for x in &layout.loads {
        // SAFETY: the title's hashed bytes, which nothing runs yet.
        done &= unsafe { write(base + x.window.at + x.len - 1, &[0x38]) };
    }
    for (at, jump) in jumps {
        // SAFETY: the title's hashed entry, which nothing runs yet; the relay is ready.
        done &= unsafe { write(at, &jump) };
    }
    if !done {
        return Patched::Failed("a write was refused: the title is half patched");
    }
    imp::PLACED.store(true, Ordering::Release);
    Patched::Done
}

/// Whether pieces are asked for: `VICTORY_PIECES=1`.
pub fn asked() -> bool {
    std::env::var("VICTORY_PIECES").is_ok_and(|v| v.trim() == "1")
}

/// Whether everything is placed.
#[cfg(windows)]
pub fn placed() -> bool {
    imp::PLACED.load(std::sync::atomic::Ordering::Acquire)
}

/// The pager takes `[at, at + len)` back (`pager_hooks`' notice, before its function runs): told
/// the pieces at its window-A address.
#[cfg(windows)]
pub fn pager_released(at: usize, len: usize) {
    if at == 0 || !placed() {
        return;
    }
    if let Some(a) = imp::AT.get() {
        (a.cards.released)(a.b_to_a(at as u64) as usize, len);
    }
}

/// [`apply`] on [`TITLE`] if [`asked`], said once in the log. True if everything was placed.
///
/// # Safety
/// As [`apply`].
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize, cards: Cards, learned: Option<Learned>) -> bool {
    if !asked() {
        return false;
    }
    // SAFETY: by the caller.
    let done = unsafe { apply(base, size, &TITLE, cards, learned) };
    let what = match done {
        Patched::Done => "six functions replaced, thirteen loads read +0x38, gbuf_release detoured; the piece range is \
                          reserved at the first making over window A"
            .to_string(),
        Patched::Differs => "not the bytes expected (another build?): left alone, streamed buffers as before".to_string(),
        Patched::Failed(why) => format!("not patched ({why})"),
        Patched::Off => "off".to_string(),
    };
    let line = format!(
        "streamed buffers as pieces (VICTORY_PIECES, from TrustNo1/Darner 99d6074/c03b879/fe03066, after CNF-Larp): {what}"
    );
    if done == Patched::Done {
        tracing::info!("{line}");
    } else {
        tracing::warn!("{line}");
    }
    println!("{line}");
    done == Patched::Done
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    fn pieces_title_layout_is_consistent() {
        assert!(sane(&TITLE));
        // The compute setter is `root_setters`' window, hashed the same.
        let c = &TITLE.replaced[3];
        let r = &crate::root_setters::TITLE.setters[1].window;
        assert_eq!((c.at, c.len, c.hash), (r.at, r.len, r.hash));
        assert_eq!(TITLE.replaced[2].at, crate::root_setters::TITLE.setters[0].window.at);
    }

    #[test]
    fn pieces_title_places_meet_no_pager_hook() {
        for f in &crate::pager_hooks::TITLE.functions {
            let (a, b) = (f.window.at, f.window.at + f.window.len);
            for w in TITLE.replaced.iter().chain([&TITLE.release]).chain(TITLE.loads.iter().map(|x| &x.window)) {
                assert!(w.at + w.len <= a || b <= w.at, "{:#x} meets the pager hook at {a:#x}", w.at);
            }
        }
    }

    /// Other bytes (a made-up image) are refused before anything is written.
    #[test]
    fn pieces_title_refuses_other_bytes() {
        fn none(_: usize, _: usize, _: usize, _: usize, _: bool) -> Option<u64> {
            None
        }
        let cards = Cards {
            make: none,
            unmade: |_| {},
            ended: |_| {},
            holds: |_, _| false,
            system: |_| None,
            alias_source: |_, _| None,
            released: |_, _| {},
            open: |_, _| {},
            not_reserved: |_| {},
            classes: |_, _| {},
        };
        let size = 0x520_0000;
        let image = vec![0u8; size];
        // SAFETY: our own memory, nothing written since its hashes differ.
        let done = unsafe { apply(image.as_ptr() as usize, size, &TITLE, cards, None) };
        assert_eq!(done, Patched::Differs);
        assert!(image.iter().all(|&b| b == 0));
        assert!(!placed());
    }
}
