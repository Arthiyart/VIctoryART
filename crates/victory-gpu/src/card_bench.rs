//! Offline microbenchmark of the card work we add around the title's
//! (ignored; run with
//! `cargo test --release -p victory-gpu card_bench -- --ignored --nocapture`,
//! the card otherwise idle).
//!
//! What it times, with timestamps on the drawing queue (and the wall clock
//! for the copy queue):
//! - a list boundary: the same small copies or dispatches in one list
//!   against one list each, in one `ExecuteCommandLists` call, and with an
//!   empty list between them. (A list of barriers only between them gave
//!   stamps 5-7 us apart for the whole run here: not timed.)
//! - copies from the PC's memory (an upload heap) into the card's against
//!   copies inside the card's memory, on the drawing and on a copy queue;
//! - many small copies in one list (per-command cost).

use std::time::Instant;

use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::core::Interface;

struct Bench {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    copy: ID3D12CommandQueue,
    fence: ID3D12Fence,
    value: std::cell::Cell<u64>,
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    back_data: *const u64,
    ticks_per_us: f64,
    alloc: ID3D12CommandAllocator,
}

fn buffer_desc(width: u64, uav: bool) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: width,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
        ..Default::default()
    }
}

impl Bench {
    fn new() -> Option<Bench> {
        // SAFETY: plain object creation; the read-back mapping lives as long
        // as the buffer, which the bench holds.
        unsafe {
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
            let device = device?;
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .ok()?;
            let copy: ID3D12CommandQueue =
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() }).ok()?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let mut heap: Option<ID3D12QueryHeap> = None;
            device
                .CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2, NodeMask: 0 }, &mut heap)
                .ok()?;
            let back = Self::make(&device, D3D12_HEAP_TYPE_READBACK, 16, false, D3D12_RESOURCE_STATE_COPY_DEST)?;
            let mut data = std::ptr::null_mut();
            back.Map(0, None, Some(&mut data)).ok()?;
            let ticks_per_us = queue.GetTimestampFrequency().ok()? as f64 / 1e6;
            let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
            Some(Bench {
                device,
                queue,
                copy,
                fence,
                value: std::cell::Cell::new(0),
                heap: heap?,
                back,
                back_data: data as *const u64,
                ticks_per_us,
                alloc,
            })
        }
    }

    fn make(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, width: u64, uav: bool, state: D3D12_RESOURCE_STATES) -> Option<ID3D12Resource> {
        let props = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
        let mut b: Option<ID3D12Resource> = None;
        // SAFETY: plain object creation.
        unsafe { device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &buffer_desc(width, uav), state, None, &mut b) }.ok()?;
        b
    }

    fn buffer(&self, kind: D3D12_HEAP_TYPE, width: u64) -> ID3D12Resource {
        let state = if kind == D3D12_HEAP_TYPE_UPLOAD { D3D12_RESOURCE_STATE_GENERIC_READ } else { D3D12_RESOURCE_STATE_COMMON };
        Self::make(&self.device, kind, width, kind == D3D12_HEAP_TYPE_DEFAULT, state).expect("buffer")
    }

    fn list(&self) -> ID3D12GraphicsCommandList {
        // SAFETY: plain object creation; recorded and closed by the caller.
        unsafe { self.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &self.alloc, None) }.expect("list")
    }

    fn wait(&self, queue: &ID3D12CommandQueue) {
        let v = self.value.get() + 1;
        self.value.set(v);
        // SAFETY: our fence; a null event blocks until the value is reached.
        unsafe {
            queue.Signal(&self.fence, v).expect("signal");
            self.fence.SetEventOnCompletion(v, windows::Win32::Foundation::HANDLE::default()).expect("wait");
        }
    }

    /// Microseconds on the card from the start of the first list to the
    /// end of the last, best of `rounds`.
    fn time(&self, lists: &[ID3D12GraphicsCommandList], rounds: usize) -> f64 {
        // SAFETY: closed lists of ours, run one round at a time.
        unsafe {
            let open = self.list();
            open.EndQuery(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            open.Close().unwrap();
            let shut = self.list();
            shut.EndQuery(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
            shut.ResolveQueryData(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &self.back, 0);
            shut.Close().unwrap();
            let mut all: Vec<Option<ID3D12CommandList>> = vec![Some(open.cast().unwrap())];
            all.extend(lists.iter().map(|l| Some(l.cast().unwrap())));
            all.push(Some(shut.cast().unwrap()));
            let mut best = f64::MAX;
            for _ in 0..rounds {
                std::ptr::write_bytes(self.back_data.cast_mut(), 0, 2);
                let t = Instant::now();
                self.queue.ExecuteCommandLists(&all);
                self.wait(&self.queue);
                let wall = t.elapsed().as_secs_f64() * 1e6;
                let (a, b) = (self.back_data.read_volatile(), self.back_data.add(1).read_volatile());
                if a == 0 || b < a {
                    println!("    (stamps not written: {a} {b}; wall {wall:.0} us; device {:?})", self.device.GetDeviceRemovedReason());
                }
                best = best.min(b.saturating_sub(a) as f64 / self.ticks_per_us);
            }
            best
        }
    }

    /// As [`Bench::time`], the lists given in several `ExecuteCommandLists`
    /// calls (one per inner slice), sent back to back.
    fn time_calls(&self, calls: &[Vec<ID3D12GraphicsCommandList>], ahead: Option<&ID3D12GraphicsCommandList>, rounds: usize) -> f64 {
        // SAFETY: closed lists of ours, run one round at a time.
        unsafe {
            let open = self.list();
            open.EndQuery(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            open.Close().unwrap();
            let shut = self.list();
            shut.EndQuery(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
            shut.ResolveQueryData(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &self.back, 0);
            shut.Close().unwrap();
            let mut all: Vec<Vec<Option<ID3D12CommandList>>> =
                calls.iter().map(|c| c.iter().map(|l| Some(l.cast().unwrap())).collect()).collect();
            all.first_mut().unwrap().insert(0, Some(open.cast().unwrap()));
            // (Work ahead of the first stamp: every call is on the queue
            // before the card reaches the stamp.)
            if let Some(ahead) = ahead {
                all.first_mut().unwrap().insert(0, Some(ahead.cast().unwrap()));
            }
            all.last_mut().unwrap().push(Some(shut.cast().unwrap()));
            let mut best = f64::MAX;
            for _ in 0..rounds {
                std::ptr::write_bytes(self.back_data.cast_mut(), 0, 2);
                for call in &all {
                    self.queue.ExecuteCommandLists(call);
                }
                self.wait(&self.queue);
                let (a, b) = (self.back_data.read_volatile(), self.back_data.add(1).read_volatile());
                if a != 0 && b >= a {
                    best = best.min((b - a) as f64 / self.ticks_per_us);
                }
            }
            best
        }
    }

    fn closed(&self, record: impl FnOnce(&ID3D12GraphicsCommandList)) -> ID3D12GraphicsCommandList {
        let l = self.list();
        record(&l);
        // SAFETY: an open list of ours.
        unsafe { l.Close() }.expect("close");
        l
    }
}

const FILL: &str = r#"
#define RS "RootConstants(num32BitConstants=1, b0), UAV(u0)"
cbuffer C : register(b0) { uint at; };
RWByteAddressBuffer dst : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { dst.Store(at + id.x * 4u, id.x); }
"#;

#[test]
#[ignore]
fn card_bench() {
    let Some(b) = Bench::new() else {
        println!("no D3D12 device: nothing timed");
        return;
    };
    const ROUNDS: usize = 8;
    let vram_a = b.buffer(D3D12_HEAP_TYPE_DEFAULT, 256 << 20);
    let vram_b = b.buffer(D3D12_HEAP_TYPE_DEFAULT, 256 << 20);
    let upload = b.buffer(D3D12_HEAP_TYPE_UPLOAD, 256 << 20);
    // (Touch the upload heap so its pages are there.)
    // SAFETY: a mapping of our own buffer, written whole.
    unsafe {
        let mut p = std::ptr::null_mut();
        upload.Map(0, None, Some(&mut p)).unwrap();
        std::ptr::write_bytes(p.cast::<u8>(), 3, 256 << 20);
        upload.Unmap(0, None);
    }

    println!("== list boundaries on the drawing queue (best of {ROUNDS})");
    for (n, bytes) in [(200usize, 64u64 << 10), (200, 4 << 10)] {
        let copy = |l: &ID3D12GraphicsCommandList, i: usize| unsafe { l.CopyBufferRegion(&vram_b, i as u64 * bytes, &vram_a, i as u64 * bytes, bytes) };
        let one = b.closed(|l| (0..n).for_each(|i| copy(l, i)));
        let each: Vec<_> = (0..n).map(|i| b.closed(|l| copy(l, i))).collect();
        // An empty list between them (a prelude that recorded nothing).
        let empty = b.closed(|_| {});
        let with_empty: Vec<_> = each.iter().flat_map(|l| [empty.clone(), l.clone()]).collect();
        let t_one = b.time(&[one], ROUNDS);
        let t_each = b.time(&each, ROUNDS);
        let t_empty = b.time(&with_empty, ROUNDS);
        println!(
            " {n} copies of {} KiB: one list {t_one:.0} us; a list each {t_each:.0} us ({:.1} us a boundary); with an empty list between {t_empty:.0} us ({:.1} us an empty list)",
            bytes >> 10,
            (t_each - t_one) / n as f64,
            (t_empty - t_each) / n as f64,
        );
    }

    // Dispatches: as the title's lists end, with shader work.
    // SAFETY: the shader's own bytes; its root signature is inside it.
    let fill = unsafe {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        let mut code: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
        D3DCompile(FILL.as_ptr().cast(), FILL.len(), windows::core::s!("fill"), None, None, windows::core::s!("main"), windows::core::s!("cs_5_1"), 0, 0, &mut code, None)
            .expect("compile");
        let code = code.unwrap();
        let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
        let root: ID3D12RootSignature = b.device.CreateRootSignature(0, bytes).unwrap();
        let pso: ID3D12PipelineState = b
            .device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
                ..Default::default()
            })
            .unwrap();
        (root, pso)
    };
    {
        let n = 200usize;
        let groups = 1024u32; // 256 KiB written a dispatch
        // SAFETY: a live buffer of ours.
        let at = unsafe { vram_a.GetGPUVirtualAddress() };
        let dispatch = |l: &ID3D12GraphicsCommandList, i: usize| unsafe {
            l.SetComputeRootSignature(&fill.0);
            l.SetPipelineState(&fill.1);
            l.SetComputeRoot32BitConstant(0, (i as u32 % 64) * (groups * 256), 0);
            l.SetComputeRootUnorderedAccessView(1, at);
            l.Dispatch(groups, 1, 1);
        };
        let uav = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }),
            },
        };
        let one = b.closed(|l| {
            for i in 0..n {
                dispatch(l, i);
                unsafe { l.ResourceBarrier(&[uav.clone()]) };
            }
        });
        let each: Vec<_> = (0..n).map(|i| b.closed(|l| dispatch(l, i))).collect();
        let t_one = b.time(&[one], ROUNDS);
        let t_each = b.time(&each, ROUNDS);
        println!(
            "  {n} dispatches of 256 KiB written: one list with a UAV barrier between each {t_one:.0} us; a list each {t_each:.0} us ({:.1} us a boundary against a barrier)",
            (t_each - t_one) / n as f64
        );
    }

    println!("== bytes moved (best of {ROUNDS})");
    for (label, src) in [("PC memory (upload heap) -> card", &upload), ("card -> card", &vram_a)] {
        for mb in [4u64, 16, 64] {
            let bytes = mb << 20;
            let l = b.closed(|l| unsafe { l.CopyBufferRegion(&vram_b, 0, src, 0, bytes) });
            let t = b.time(&[l], ROUNDS);
            println!("  {label}, {mb} MB, one copy on the drawing queue: {t:.0} us ({:.1} GB/s)", bytes as f64 / t / 1e3);
        }
    }
    for (count, size) in [(1000usize, 4u64 << 10), (1000, 16 << 10), (900, 14 << 10)] {
        for (label, src) in [("upload heap", &upload), ("card", &vram_a)] {
            let l = b.closed(|l| {
                for i in 0..count as u64 {
                    // (Spread over the buffers, every other slot: no two touch.)
                    unsafe { l.CopyBufferRegion(&vram_b, i * 2 * size, src, i * 2 * size, size) };
                }
            });
            let t = b.time(&[l], ROUNDS);
            println!(
                "  {count} copies of {} KiB from the {label}: {t:.0} us ({:.2} us a copy, {:.1} GB/s)",
                size >> 10,
                t / count as f64,
                (count as u64 * size) as f64 / t / 1e3
            );
        }
    }
    // The copy queue, by the wall clock (the CPU's part is some tens of us).
    // SAFETY: plain object creation; one list at a time.
    unsafe {
        let alloc: ID3D12CommandAllocator = b.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY).unwrap();
        for (label, dst, src) in [("PC memory -> card", &vram_b, &upload), ("card -> card", &vram_b, &vram_a)] {
            let mb = 64u64;
            let l: ID3D12GraphicsCommandList = b.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &alloc, None).unwrap();
            l.CopyBufferRegion(dst, 0, src, 0, mb << 20);
            l.Close().unwrap();
            let lists = [Some(l.cast::<ID3D12CommandList>().unwrap())];
            let mut best = f64::MAX;
            for _ in 0..ROUNDS {
                let t = Instant::now();
                b.copy.ExecuteCommandLists(&lists);
                b.wait(&b.copy);
                best = best.min(t.elapsed().as_secs_f64() * 1e6);
            }
            println!("  {label}, {mb} MB on a copy queue (wall clock): {best:.0} us ({:.1} GB/s)", (mb << 20) as f64 / best / 1e3);
        }
    }
    let _ = &b.back;
}

/// What a list boundary costs in the game's shape (ignored; run with
/// `cargo test --release -p victory-gpu card_bench_boundaries -- --ignored --nocapture`):
/// the same dispatches one list each, plain, with the GPU profile's stamps
/// (a timestamp first, a timestamp and its resolve last), with the
/// descriptor heaps and root signature set again at each list's start,
/// with a transition there and back at each list's end, and in more than
/// one `ExecuteCommandLists` call.
#[test]
#[ignore]
fn card_bench_boundaries() {
    let Some(b) = Bench::new() else {
        println!("no D3D12 device: nothing timed");
        return;
    };
    const ROUNDS: usize = 12;
    let vram_a = b.buffer(D3D12_HEAP_TYPE_DEFAULT, 64 << 20);
    let other = b.buffer(D3D12_HEAP_TYPE_DEFAULT, 1 << 20);
    // SAFETY: as in `card_bench`.
    let fill = unsafe {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        let mut code: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
        D3DCompile(FILL.as_ptr().cast(), FILL.len(), windows::core::s!("fill"), None, None, windows::core::s!("main"), windows::core::s!("cs_5_1"), 0, 0, &mut code, None)
            .expect("compile");
        let code = code.unwrap();
        let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
        let root: ID3D12RootSignature = b.device.CreateRootSignature(0, bytes).unwrap();
        let pso: ID3D12PipelineState = b
            .device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
                ..Default::default()
            })
            .unwrap();
        (root, pso)
    };
    // Shader-visible heaps as large as the title's.
    // SAFETY: plain object creation.
    let (views, samplers): (ID3D12DescriptorHeap, ID3D12DescriptorHeap) = unsafe {
        (
            b.device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 1 << 20,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .unwrap(),
            b.device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                    NumDescriptors: 2048,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .unwrap(),
        )
    };
    // A small query heap for the per-list stamps.
    let n = 200usize;
    let mut stamps: Option<ID3D12QueryHeap> = None;
    // SAFETY: plain object creation.
    unsafe {
        b.device
            .CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2 * n as u32, NodeMask: 0 }, &mut stamps)
            .unwrap();
    }
    let stamps = stamps.unwrap();
    let stamp_back = Bench::make(&b.device, D3D12_HEAP_TYPE_READBACK, 16 * n as u64, false, D3D12_RESOURCE_STATE_COPY_DEST).unwrap();
    // SAFETY: a live buffer of ours.
    let at = unsafe { vram_a.GetGPUVirtualAddress() };
    for groups in [16u32, 1024] {
        let dispatch = |l: &ID3D12GraphicsCommandList, i: usize| unsafe {
            l.SetComputeRootSignature(&fill.0);
            l.SetPipelineState(&fill.1);
            l.SetComputeRoot32BitConstant(0, (i as u32 % 64) * (groups * 256), 0);
            l.SetComputeRootUnorderedAccessView(1, at);
            l.Dispatch(groups, 1, 1);
        };
        let uav = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }),
            },
        };
        let transition = |from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES| D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    // SAFETY: a borrowed pointer, the resource outlives the barrier.
                    pResource: unsafe { std::mem::transmute_copy(&other) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: from,
                    StateAfter: to,
                }),
            },
        };
        let aliasing = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                    pResourceBefore: std::mem::ManuallyDrop::new(None),
                    pResourceAfter: std::mem::ManuallyDrop::new(None),
                }),
            },
        };
        let one = b.closed(|l| {
            for i in 0..n {
                dispatch(l, i);
                unsafe { l.ResourceBarrier(&[uav.clone()]) };
            }
        });
        let one_again = one.clone();
        let plain: Vec<_> = (0..n).map(|i| b.closed(|l| dispatch(l, i))).collect();
        let stamped: Vec<_> = (0..n)
            .map(|i| {
                b.closed(|l| unsafe {
                    let s = 2 * i as u32;
                    l.EndQuery(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, s);
                    dispatch(l, i);
                    l.EndQuery(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, s + 1);
                    l.ResolveQueryData(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, s, 2, &stamp_back, u64::from(s) * 8);
                })
            })
            .collect();
        let stamped_no_resolve: Vec<_> = (0..n)
            .map(|i| {
                b.closed(|l| unsafe {
                    let s = 2 * i as u32;
                    l.EndQuery(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, s);
                    dispatch(l, i);
                    l.EndQuery(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, s + 1);
                })
            })
            .collect();
        let heaps: Vec<_> = (0..n)
            .map(|i| {
                b.closed(|l| unsafe {
                    l.SetDescriptorHeaps(&[Some(views.clone()), Some(samplers.clone())]);
                    dispatch(l, i);
                })
            })
            .collect();
        let moved: Vec<_> = (0..n)
            .map(|i| {
                b.closed(|l| unsafe {
                    dispatch(l, i);
                    l.ResourceBarrier(&[transition(D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                    l.ResourceBarrier(&[transition(D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)]);
                })
            })
            .collect();
        let t_one = b.time(&[one], ROUNDS);
        let per = |t: f64| (t - t_one) / n as f64;
        let t_plain = b.time(&plain, ROUNDS);
        let t_stamped = b.time(&stamped, ROUNDS);
        let t_stamped_nr = b.time(&stamped_no_resolve, ROUNDS);
        let t_heaps = b.time(&heaps, ROUNDS);
        let t_moved = b.time(&moved, ROUNDS);
        let calls_of = |k: usize| -> Vec<Vec<ID3D12GraphicsCommandList>> { plain.chunks(k).map(<[_]>::to_vec).collect() };
        let t_call_each = b.time_calls(&calls_of(1), None, ROUNDS);
        let t_calls_5 = b.time_calls(&calls_of(5), None, ROUNDS);
        let t_calls_15 = b.time_calls(&calls_of(15), None, ROUNDS);
        let stamped_calls: Vec<Vec<_>> = stamped.chunks(5).map(<[_]>::to_vec).collect();
        let t_stamped_calls_5 = b.time_calls(&stamped_calls, None, ROUNDS);
        // ~10 ms of work ahead: the calls are all queued before the stamps.
        let heavy = b.closed(|l| {
            for i in 0..400 {
                unsafe {
                    l.SetComputeRootSignature(&fill.0);
                    l.SetPipelineState(&fill.1);
                    l.SetComputeRoot32BitConstant(0, (i as u32 % 4) * (4096 * 256), 0);
                    l.SetComputeRootUnorderedAccessView(1, at);
                    l.Dispatch(4096, 1, 1);
                    l.ResourceBarrier(&[uav.clone()]);
                }
            }
        });
        let t_one_ahead = b.time_calls(&[vec![one_again.clone()]], Some(&heavy), ROUNDS);
        let per_ahead = |t: f64| (t - t_one_ahead) / n as f64;
        let t_plain_ahead = b.time_calls(&[plain.clone()], Some(&heavy), ROUNDS);
        let t_call_each_ahead = b.time_calls(&calls_of(1), Some(&heavy), ROUNDS);
        let t_calls_5_ahead = b.time_calls(&calls_of(5), Some(&heavy), ROUNDS);
        // A full flush in one call where a call boundary was: an aliasing
        // barrier of any resource and a UAV barrier of any, at each list's end.
        let flushed: Vec<_> = (0..n)
            .map(|i| {
                b.closed(|l| unsafe {
                    dispatch(l, i);
                    l.ResourceBarrier(&[aliasing.clone(), uav.clone()]);
                })
            })
            .collect();
        let t_flushed_ahead = b.time_calls(&[flushed.clone()], Some(&heavy), ROUNDS);
        println!(
            "== {n} dispatches of {} KiB written, us per boundary above one list with a UAV barrier between ({t_one:.0} us):",
            groups as u64 * 256 / 1024
        );
        println!("  a list each, one call: {:.1}", per(t_plain));
        println!("  with the GPU profile's stamps (first, last and its resolve): {:.1}; without the resolve {:.1}", per(t_stamped), per(t_stamped_nr));
        println!("  with both heaps set at each start: {:.1}", per(t_heaps));
        println!("  with a transition there and back at each end: {:.1}", per(t_moved));
        println!(
            "  a call each: {:.1}; calls of 5 lists: {:.1}; calls of 15 lists: {:.1}; stamped, calls of 5: {:.1}",
            per(t_call_each),
            per(t_calls_5),
            per(t_calls_15),
            per(t_stamped_calls_5)
        );
        println!(
            "  with ~10 ms of work queued ahead (one list {t_one_ahead:.0} us): a list each, one call {:.1}; a call each {:.1}; calls of 5 lists {:.1}; one call with an aliasing and a UAV barrier of any resource at each end {:.1}",
            per_ahead(t_plain_ahead),
            per_ahead(t_call_each_ahead),
            per_ahead(t_calls_5_ahead),
            per_ahead(t_flushed_ahead)
        );
    }
}

/// `VICTORY_PRELUDE_TAIL` (`host/tail.rs`): what a transition-only prelude
/// as a list of its own costs on the card against the same transitions at
/// the end of the list before it, and what a list's `Close` costs the CPU
/// (the closes move to the thread that sends).
#[test]
#[ignore]
fn card_bench_tails() {
    let Some(b) = Bench::new() else {
        println!("no D3D12 device: nothing timed");
        return;
    };
    const ROUNDS: usize = 12;
    let vram_a = b.buffer(D3D12_HEAP_TYPE_DEFAULT, 64 << 20);
    // A render target as large as the title's, moved between drawing and
    // reading as the title's textures are.
    let target: ID3D12Resource = {
        let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 1920,
            Height: 1080,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let mut t: Option<ID3D12Resource> = None;
        // SAFETY: plain object creation.
        unsafe { b.device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None, &mut t) }
            .expect("texture");
        t.unwrap()
    };
    // SAFETY: as in `card_bench_boundaries`.
    let fill = unsafe {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        let mut code: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
        D3DCompile(FILL.as_ptr().cast(), FILL.len(), windows::core::s!("fill"), None, None, windows::core::s!("main"), windows::core::s!("cs_5_1"), 0, 0, &mut code, None)
            .expect("compile");
        let code = code.unwrap();
        let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
        let root: ID3D12RootSignature = b.device.CreateRootSignature(0, bytes).unwrap();
        let pso: ID3D12PipelineState = b
            .device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
                ..Default::default()
            })
            .unwrap();
        (root, pso)
    };
    // SAFETY: a live buffer of ours.
    let at = unsafe { vram_a.GetGPUVirtualAddress() };
    let n = 200usize;
    let moved = |i: usize| {
        // Even: to reading; odd: back to drawing (n is even: it ends drawing).
        let (from, to) = if i % 2 == 0 {
            (D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)
        } else {
            (D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET)
        };
        crate::host::transition(&target, from, to)
    };
    for groups in [16u32, 1024] {
        let dispatch = |l: &ID3D12GraphicsCommandList, i: usize| unsafe {
            l.SetComputeRootSignature(&fill.0);
            l.SetPipelineState(&fill.1);
            l.SetComputeRoot32BitConstant(0, (i as u32 % 64) * (groups * 256), 0);
            l.SetComputeRootUnorderedAccessView(1, at);
            l.Dispatch(groups, 1, 1);
        };
        let plain: Vec<_> = (0..n).map(|i| b.closed(|l| dispatch(l, i))).collect();
        // A list, then its transitions as a list of their own (a prelude).
        let mut preludes = Vec::with_capacity(2 * n);
        for i in 0..n {
            preludes.push(b.closed(|l| dispatch(l, i)));
            preludes.push(b.closed(|l| unsafe { l.ResourceBarrier(&[moved(i)]) }));
        }
        // The same transitions at the end of the list before.
        let tails: Vec<_> = (0..n)
            .map(|i| {
                b.closed(|l| unsafe {
                    dispatch(l, i);
                    l.ResourceBarrier(&[moved(i)]);
                })
            })
            .collect();
        let t_plain = b.time(&plain, ROUNDS);
        let t_preludes = b.time(&preludes, ROUNDS);
        let t_tails = b.time(&tails, ROUNDS);
        println!(
            "== {n} dispatches of {} KiB written, one call, a 1920x1080 target moved between drawing and reading after each: total us, plain {t_plain:.0}; transitions as lists of their own {t_preludes:.0}; at the end of the list before {t_tails:.0}; saved per prelude {:.2} us",
            groups as u64 * 256 / 1024,
            (t_preludes - t_tails) / n as f64
        );
    }
    // The CPU: a list's Close, with few and with many commands.
    for commands in [1usize, 50, 500] {
        let mut total = std::time::Duration::ZERO;
        let lists = 200;
        for i in 0..lists {
            let l = b.list();
            for c in 0..commands {
                // SAFETY: an open list of ours.
                unsafe {
                    l.SetComputeRootSignature(&fill.0);
                    l.SetPipelineState(&fill.1);
                    l.SetComputeRoot32BitConstant(0, ((i + c) as u32 % 64) * 4096, 0);
                    l.SetComputeRootUnorderedAccessView(1, at);
                    l.Dispatch(16, 1, 1);
                }
            }
            let t = Instant::now();
            // SAFETY: an open list of ours.
            unsafe { l.Close() }.expect("close");
            total += t.elapsed();
        }
        println!("== Close of a list of {commands} dispatches: {:.1} us each (mean of {lists})", total.as_secs_f64() * 1e6 / lists as f64);
    }
}
