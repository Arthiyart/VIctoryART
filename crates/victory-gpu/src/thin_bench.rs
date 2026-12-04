//! Offline microbenchmark of what the threads that translate lists
//! (`crate::list::thin`, `VICTORY_THIN`) share per call (ignored; run with
//! `cargo test --release -p victory-gpu thin_bench -- --ignored --nocapture
//! --test-threads=1`, the PC otherwise idle).
//!
//! Each case runs the same work on 1, 4, 8, 12 and 16 threads at once and
//! gives the nanoseconds one operation took per thread, on the wall clock
//! and in the thread's own processor time (`QueryThreadCycleTime`): what
//! grows with the threads on both is contention on a shared line or lock;
//! what grows on the wall clock only is threads waiting or not running.
//!
//! Cases: a counter of the process written by every thread (`DRAWS`,
//! `DRAWN`, ...), the same counter per thread, a reader-writer lock taken for
//! reading (`descriptor::VIEWS`, `shadow::BUFFERS`, ...), a mutex
//! (`texture::HEIRS`, a texture's `made`), a shared `Arc` cloned and dropped
//! (`resource::hosted`, `Weak::upgrade` of a shadow), small allocations on
//! the process heap, and the recording of a D3D12 list (each thread its own
//! list and allocator) together with views written into a heap of the PC's.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Barrier, Mutex, RwLock};
use std::time::Instant;

const THREADS: [usize; 5] = [1, 4, 8, 12, 16];

/// The thread's processor time so far, in ticks of the time stamp counter.
fn cycles() -> u64 {
    use windows_sys::Win32::System::Threading::GetCurrentThread;
    // (kernel32's; not among the crate's windows-sys features.)
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn QueryThreadCycleTime(thread: windows_sys::Win32::Foundation::HANDLE, cycles: *mut u64) -> i32;
    }
    let mut c = 0u64;
    // SAFETY: the calling thread's own pseudo handle.
    unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut c) };
    c
}

/// Time stamp counter ticks per nanosecond.
fn ticks_per_ns() -> f64 {
    static T: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *T.get_or_init(|| {
        let (c, t) = (cycles(), Instant::now());
        let mut x = 0u64;
        while t.elapsed().as_millis() < 200 {
            x = std::hint::black_box(x.wrapping_add(1));
        }
        (cycles() - c) as f64 / t.elapsed().as_nanos() as f64
    })
}

/// Runs `op(thread, i)` `n` times on each of `threads` threads at once:
/// nanoseconds per operation per thread, wall and processor time (means).
fn run(threads: usize, n: u64, op: impl Fn(usize, u64) + Sync) -> (f64, f64) {
    let start = Barrier::new(threads);
    let ticks = ticks_per_ns();
    let results: Vec<(f64, f64)> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let (start, op) = (&start, &op);
                s.spawn(move || {
                    start.wait();
                    let (c, w) = (cycles(), Instant::now());
                    for i in 0..n {
                        op(t, i);
                    }
                    let wall = w.elapsed().as_nanos() as f64 / n as f64;
                    (wall, (cycles() - c) as f64 / ticks / n as f64)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let k = results.len() as f64;
    (results.iter().map(|r| r.0).sum::<f64>() / k, results.iter().map(|r| r.1).sum::<f64>() / k)
}

fn case(name: &str, n: u64, op: impl Fn(usize, u64) + Sync) {
    let mut line = format!("{name:<34}");
    for threads in THREADS {
        let (wall, cpu) = run(threads, n, &op);
        line += &format!(" | {threads:>2}: {wall:>7.1} ({cpu:>6.1})");
    }
    println!("{line}");
}

#[repr(align(128))]
struct Own(AtomicU64);

#[test]
#[ignore]
fn thin_bench() {
    println!("ns per operation per thread, wall (processor time); threads: {THREADS:?}");
    let shared = AtomicU64::new(0);
    case("shared counter fetch_add", 2_000_000, |_, _| {
        shared.fetch_add(1, Relaxed);
    });
    let own: Vec<Own> = (0..32).map(|_| Own(AtomicU64::new(0))).collect();
    case("counter of each thread fetch_add", 2_000_000, |t, _| {
        own[t].0.fetch_add(1, Relaxed);
    });
    let frame = AtomicU64::new(7);
    case("shared swap of the same value", 2_000_000, |_, _| {
        std::hint::black_box(frame.swap(7, Relaxed));
    });
    case("shared load, then swap if other", 2_000_000, |_, _| {
        if frame.load(Relaxed) != 7 {
            frame.swap(7, Relaxed);
        }
    });
    let map: RwLock<std::collections::HashMap<u64, u64>> = RwLock::new((0..4096).map(|i| (i, i)).collect());
    case("RwLock read + HashMap get", 1_000_000, |_, i| {
        std::hint::black_box(map.read().unwrap().get(&(i & 4095)).copied());
    });
    let sharded = crate::sharded::Sharded::new((0..4096u64).map(|i| (i, i)).collect::<std::collections::HashMap<u64, u64>>());
    case("Sharded read + HashMap get (lean)", 1_000_000, |_, i| {
        std::hint::black_box(sharded.read().get(&(i & 4095)).copied());
    });
    let plain: std::collections::HashMap<u64, u64> = (0..4096).map(|i| (i, i)).collect();
    case("HashMap get, no lock", 1_000_000, |_, i| {
        std::hint::black_box(plain.get(&(i & 4095)).copied());
    });
    let m: Mutex<Option<std::collections::HashMap<u64, u64>>> = Mutex::new(Some(Default::default()));
    case("Mutex + empty map look", 1_000_000, |_, i| {
        let mut g = m.lock().unwrap();
        std::hint::black_box(g.as_mut().filter(|h| !h.is_empty()).and_then(|h| h.remove(&i)));
    });
    let arc = Arc::new([0u64; 16]);
    case("shared Arc clone + drop", 1_000_000, |_, _| {
        std::hint::black_box(arc.clone());
    });
    case("Vec of 64 bytes made and freed", 1_000_000, |_, i| {
        let mut v: Vec<u64> = Vec::with_capacity(8);
        v.push(i);
        std::hint::black_box(v);
    });
    case("Vec of 2 KiB made and freed", 500_000, |_, i| {
        let mut v: Vec<u64> = Vec::with_capacity(256);
        v.push(i);
        std::hint::black_box(v);
    });
    // A draw's worth, as counted on the path (see the report): 15 lock
    // reads, 6 mutexes, 12 Arc pairs, 4 counters, 2 allocations.
    case("a draw's shared work (mix)", 100_000, |_, i| {
        for k in 0..15 {
            std::hint::black_box(map.read().unwrap().get(&((i + k) & 4095)).copied());
        }
        for _ in 0..6 {
            let mut g = m.lock().unwrap();
            std::hint::black_box(g.as_mut().filter(|h| !h.is_empty()).and_then(|h| h.remove(&i)));
        }
        for _ in 0..12 {
            std::hint::black_box(arc.clone());
        }
        for _ in 0..4 {
            shared.fetch_add(1, Relaxed);
        }
        for _ in 0..2 {
            std::hint::black_box(Vec::<u64>::with_capacity(8));
        }
    });
    d3d12_cases();
}

fn d3d12_cases() {
    use windows::Win32::Graphics::Direct3D::*;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    // SAFETY: plain object creation and recording into lists of ours.
    unsafe {
        let mut device: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).is_err() {
            println!("no D3D12 device: list recording not timed");
            return;
        }
        let device = device.unwrap();
        // (Each on lines of its own: two threads' locks on one line would be
        // timed as the driver's.)
        #[repr(align(128))]
        struct Per {
            alloc: ID3D12CommandAllocator,
            list: ID3D12GraphicsCommandList,
            heap: ID3D12DescriptorHeap,
        }
        #[repr(align(128))]
        struct Padded(Mutex<Per>);
        impl std::ops::Deref for Padded {
            type Target = Mutex<Per>;
            fn deref(&self) -> &Mutex<Per> {
                &self.0
            }
        }
        let per: Vec<Padded> = (0..16)
            .map(|_| {
                let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
                let list: ID3D12GraphicsCommandList =
                    device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
                list.Close().unwrap();
                let heap: ID3D12DescriptorHeap = device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: 4096,
                        ..Default::default()
                    })
                    .unwrap();
                Padded(Mutex::new(Per { alloc, list, heap }))
            })
            .collect();
        let shared_heap: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 65536,
                ..Default::default()
            })
            .unwrap();
        let buffer: ID3D12Resource = {
            let mut r: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 1 << 20,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: DXGI_FORMAT_UNKNOWN,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut r,
                )
                .unwrap();
            r.unwrap()
        };
        let gpu = buffer.GetGPUVirtualAddress();
        let stride = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        // A list of 2000 "calls" is recorded and reset over and over.
        let record = |t: usize, i: u64| {
            let p = per[t].lock().unwrap();
            if i % 2000 == 0 {
                p.list.Close().ok();
                p.alloc.Reset().ok();
                p.list.Reset(&p.alloc, None).ok();
            }
            p.list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            p.list.IASetVertexBuffers(
                0,
                Some(&[D3D12_VERTEX_BUFFER_VIEW { BufferLocation: gpu, SizeInBytes: 4096, StrideInBytes: 16 }]),
            );
            p.list.RSSetViewports(&[D3D12_VIEWPORT { Width: 64.0, Height: 64.0, MaxDepth: 1.0, ..Default::default() }]);
            p.list.OMSetStencilRef(i as u32);
        };
        for p in &per {
            let p = p.lock().unwrap();
            p.list.Reset(&p.alloc, None).ok();
        }
        case("list: 4 commands recorded (own list)", 400_000, record);
        let view = |heap: &ID3D12DescriptorHeap, slot: usize, i: u64| {
            let mut at = heap.GetCPUDescriptorHandleForHeapStart();
            at.ptr += slot * stride;
            device.CreateConstantBufferView(
                Some(&D3D12_CONSTANT_BUFFER_VIEW_DESC { BufferLocation: gpu + (i & 255) * 256, SizeInBytes: 256 }),
                at,
            );
        };
        let heaps: Vec<ID3D12DescriptorHeap> = per.iter().map(|p| p.lock().unwrap().heap.clone()).collect();
        case("CreateConstantBufferView (own heap)", 400_000, |t, i| {
            view(&heaps[t], (i & 4095) as usize, i);
        });
        case("CreateConstantBufferView (shared)", 400_000, |t, i| {
            view(&shared_heap, t * 4096 + (i & 4095) as usize, i);
        });
        case("CopyDescriptorsSimple (shared heap)", 400_000, |t, i| {
            let mut from = shared_heap.GetCPUDescriptorHandleForHeapStart();
            from.ptr += t * 4096 * stride;
            let mut to = from;
            to.ptr += ((i & 2047) as usize + 2048) * stride;
            device.CopyDescriptorsSimple(1, to, from, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        });
        for p in &per {
            p.lock().unwrap().list.Close().ok();
        }
    }
}

/// The round 11 ports (`crate::read_mostly`, `crate::descriptor::host`'s
/// list views): a title-buffer table as `shadow::BUFFERS` (a B-tree of
/// 20,000 buffers, a look back from an address) read under one lock and
/// under `ReadMostly` sharded (`VICTORY_SHADOW_SHARDED`); the placed
/// textures' table (64-byte keys) and a thread's own `Remembered`
/// (`VICTORY_PLACED_SEEN`); descriptors copied to a heap the card sees one
/// by one and 32 a call (`VICTORY_LIST_COPIES_BATCHED`); a constant view
/// made and copied, and made in place (`VICTORY_DIRECT_DYNAMIC_CBV`).
/// `cargo test --release -p victory-gpu read_mostly_bench -- --ignored
/// --nocapture --test-threads=1`.
#[test]
#[ignore]
fn read_mostly_bench() {
    use std::collections::BTreeMap;
    println!("ns per operation per thread, wall (processor time); threads: {THREADS:?}");
    fn buffers() -> BTreeMap<(u64, usize), u64> {
        (0..20_000u64).map(|i| ((i << 16, i as usize), (i << 16) + 0x8000)).collect()
    }
    let look = |map: &BTreeMap<(u64, usize), u64>, i: u64| {
        let at = ((i * 7919) % 20_000) << 16 | 0x100;
        map.range(..(at, usize::MAX)).next_back().filter(|(_, end)| **end > at).map(|(k, _)| k.1)
    };
    let one: RwLock<BTreeMap<(u64, usize), u64>> = RwLock::new(buffers());
    case("BUFFERS today: RwLock + B-tree look", 1_000_000, |_, i| {
        std::hint::black_box(look(&one.read().unwrap(), i));
    });
    fn on() -> bool {
        true
    }
    fn off() -> bool {
        false
    }
    static SHARDED: std::sync::OnceLock<crate::read_mostly::ReadMostly<BTreeMap<(u64, usize), u64>>> = std::sync::OnceLock::new();
    static WHOLE: std::sync::OnceLock<crate::read_mostly::ReadMostly<BTreeMap<(u64, usize), u64>>> = std::sync::OnceLock::new();
    let sharded = SHARDED.get_or_init(|| crate::read_mostly::ReadMostly::new(buffers(), on, 2));
    let whole = WHOLE.get_or_init(|| crate::read_mostly::ReadMostly::new(buffers(), off, 3));
    case("ReadMostly off (one lock) + look", 1_000_000, |_, i| {
        std::hint::black_box(look(&whole.read().unwrap(), i));
    });
    case("ReadMostly sharded + look", 1_000_000, |_, i| {
        std::hint::black_box(look(&sharded.read().unwrap(), i));
    });
    let placed: RwLock<BTreeMap<(u64, [u32; 14]), usize>> =
        RwLock::new((0..69_000u64).map(|i| ((i << 20, [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 28, 1, 0, 0, 0, 0]), i as usize)).collect());
    let desc = [3u32, 0, 0, 0, 64, 0, 64, 0x1_0001, 28, 1, 0, 0, 0, 0];
    case("PLACED_TEXTURES: RwLock + B-tree get", 1_000_000, |_, i| {
        std::hint::black_box(placed.read().unwrap().get(&(((i * 31) % 512) << 20, desc)).copied());
    });
    thread_local! {
        static SEEN: std::cell::RefCell<crate::read_mostly::Remembered<(u64, [u32; 14]), usize, 1024>> =
            const { std::cell::RefCell::new(crate::read_mostly::Remembered::new()) };
    }
    case("PLACED_SEEN: thread's table, miss to the tree", 1_000_000, |_, i| {
        let key = (((i * 31) % 512) << 20, desc);
        let h = crate::read_mostly::hash_words(key.0, &key.1);
        let r = SEEN.with_borrow(|s| s.get(h, &key)).or_else(|| {
            let r = placed.read().unwrap().get(&key).copied()?;
            SEEN.with_borrow_mut(|s| s.put(h, key, r));
            Some(r)
        });
        std::hint::black_box(r);
    });
    descriptor_cases();
}

fn descriptor_cases() {
    use windows::Win32::Graphics::Direct3D::*;
    use windows::Win32::Graphics::Direct3D12::*;
    // SAFETY: plain object creation and descriptors written into heaps of
    // ours, each thread its own slots.
    unsafe {
        let mut device: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).is_err() {
            println!("no D3D12 device: descriptors not timed");
            return;
        }
        let device = device.unwrap();
        let heap = |n: u32, visible: bool| -> ID3D12DescriptorHeap {
            device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: n,
                    Flags: if visible { D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE } else { D3D12_DESCRIPTOR_HEAP_FLAG_NONE },
                    ..Default::default()
                })
                .unwrap()
        };
        let card = heap(16 * 4096, true);
        let staged: Vec<ID3D12DescriptorHeap> = (0..16).map(|_| heap(4096, false)).collect();
        let stride = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let card_at = |t: usize, slot: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: card.GetCPUDescriptorHandleForHeapStart().ptr + (t * 4096 + slot) * stride,
        };
        let staged_at = |t: usize, slot: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: staged[t].GetCPUDescriptorHandleForHeapStart().ptr + slot * stride,
        };
        case("CopyDescriptorsSimple x1 to the card's heap", 400_000, |t, i| {
            let s = (i & 4095) as usize;
            device.CopyDescriptorsSimple(1, card_at(t, s), staged_at(t, s), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        });
        // Per descriptor, 32 a call.
        case("CopyDescriptors 32 a call (per desc)", 400_000 / 32, |t, i| {
            let base = ((i * 32) & 4095) as usize;
            let to: [D3D12_CPU_DESCRIPTOR_HANDLE; 32] = std::array::from_fn(|k| card_at(t, base + k));
            let from: [D3D12_CPU_DESCRIPTOR_HANDLE; 32] = std::array::from_fn(|k| staged_at(t, (base + 31 - k) & 4095));
            device.CopyDescriptors(32, to.as_ptr(), None, 32, from.as_ptr(), None, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        });
        let gpu = 0x1_0000_0000u64;
        let cbv = |at: D3D12_CPU_DESCRIPTOR_HANDLE, i: u64| {
            device.CreateConstantBufferView(
                Some(&D3D12_CONSTANT_BUFFER_VIEW_DESC { BufferLocation: gpu + (i & 255) * 256, SizeInBytes: 256 }),
                at,
            );
        };
        case("CBV staged + CopyDescriptorsSimple", 400_000, |t, i| {
            cbv(staged_at(t, 0), i);
            device.CopyDescriptorsSimple(1, card_at(t, (i & 4095) as usize), staged_at(t, 0), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        });
        case("CBV made in the card's heap", 400_000, |t, i| {
            cbv(card_at(t, (i & 4095) as usize), i);
        });
    }
}
