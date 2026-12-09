//! Clamps of many executions in one pass: the arguments of every indirect
//! execution between two points where they may change are bounded together,
//! at the first of them.
//!
//! The executions that come after it are not known yet when the pass is
//! recorded, so it reads what to clamp from a table of jobs in upload
//! memory, which the CPU goes on filling while the list is recorded: the
//! pass is as wide as the table and its threads past the count do nothing.
//! An execution that asks for a record already in the table (the title's
//! tile classes) reads the same clamped one.
//!
//! What the records charge the list's budget is as for records clamped
//! alone, times the executions that read them.

use windows::Win32::Graphics::Direct3D12::*;

use super::{Clamp, Lead, scratch_after, scratch_lead};

/// The jobs of one pass.
pub(crate) const JOBS: u32 = 256;
/// The bytes of its table in upload memory: the count, then the jobs.
pub(crate) const TABLE: u64 = 16 + 16 * JOBS as u64;
/// The bytes of a clamped record's place in the scratch buffer.
pub(crate) const SLOT: u32 = 32;
/// The source buffers a pass can read.
pub(crate) const SOURCES: usize = 4;
/// The most executions charged by one job: the most a record costs (2^26)
/// as often still fits 32 bits.
pub(crate) const TIMES: u32 = 31;

pub(crate) const SOURCE: &str = r#"
#define RS "SRV(t0), SRV(t1), SRV(t2), SRV(t3), SRV(t4), UAV(u0), UAV(u1)"
ByteAddressBuffer src0 : register(t0);
ByteAddressBuffer src1 : register(t1);
ByteAddressBuffer src2 : register(t2);
ByteAddressBuffer src3 : register(t3);
// The count, 12 bytes of nothing, then per job: source (bits 0-1), kind
// (4-7), words (8-11) and the executions that read it (16-31); the
// record's offset in the source; its place in the scratch buffer; nothing.
ByteAddressBuffer jobs : register(t4);
RWByteAddressBuffer dst_args : register(u0);
RWByteAddressBuffer budget : register(u1);
static const uint BUDGET = 1u << 27;
static const uint GROUPS = 1u << 20;
// Threads of a group: 64; a run's pass (`super::open_run`) is one group as
// wide as its table, which charges every job in lane order: as the
// executions charged it one after another.
#ifndef THREADS
#define THREADS 64
#endif
// `super::charge_once` (`VICTORY_BATCH_CHARGE_ONCE`).
#ifndef CHARGE_ONCE
#define CHARGE_ONCE 0
#endif
// `super::clamp_fits` (`VICTORY_CLAMP_FITS`).
#ifndef FITS
#define FITS 0
#endif
groupshared uint costs[THREADS];
groupshared uint fits[THREADS];
groupshared uint largest_asked;
groupshared uint all_asked;
#if FITS
// The whole group fitted, `fits` was not written.
groupshared uint group_all_fit;
#endif
uint load(uint source, uint at) {
    if (source == 0) return src0.Load(at);
    if (source == 1) return src1.Load(at);
    if (source == 2) return src2.Load(at);
    return src3.Load(at);
}
[RootSignature(RS)]
[numthreads(THREADS, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    uint count = jobs.Load(0);
    // (`CHARGE_ONCE`: the budget as the pass begins, read with the count
    // rather than in a trip to memory of its own behind the records.)
    uint seen = CHARGE_ONCE ? budget.Load(0) : 0u;
    bool active = id.x < count;
    uint4 job = uint4(0, 0, 0, 0);
    uint record[5] = {0, 0, 0, 0, 0};
    uint cost = 0;
    uint asked = 0;
    uint kind = 0;
    uint words = 0;
    if (gi == 0) {
        largest_asked = 0;
        all_asked = 0;
#if FITS
        group_all_fit = 0;
#endif
    }
    // As the clamp of one execution (`super::SOURCE`) bounds them.
    if (active) {
        job = jobs.Load4(16 + id.x * 16);
        kind = (job.x >> 4) & 15;
        words = min((job.x >> 8) & 15, 5);
        for (uint w = 0; w < words; w++) {
            record[w] = load(job.x & 3, job.y + w * 4);
        }
        if (kind <= 1) {
            if (record[0] >= 1u << 23) {
                record[0] = 0;
                record[1] = 0;
            }
            record[1] = min(record[1], (1u << 26) / max(record[0], 1u));
            cost = record[0] * record[1];
        } else if (kind == 2) {
            uint3 g = uint3(record[0], record[1], record[2]);
            g = min(g, uint3(g.x <= WIDEST ? WIDEST : 65535u, 65535u, 65535u));
            if ((g.y != 0 && g.x > GROUPS / g.y) || (g.z != 0 && g.x * g.y > GROUPS / g.z)) {
                g = uint3(0, 0, 0);
            }
            cost = g.x * g.y * g.z * 64u;
            record[0] = g.x;
            record[1] = g.y;
            record[2] = g.z;
        } else {
            if (record[0] > 65535u) {
                record[0] = 0;
                record[1] = 0;
                record[2] = 0;
            }
            asked = record[0];
            // The counts after the first mean nothing (`super::one_dim`, off
            // on AMD: voidopcode/vilocity 7a729834f;
            // from ReTerryDavis/ReVIctory f16547564).
            bool one = ONE_DIM && record[0] > 0;
            record[1] = one ? 1u : min(record[1], 1u);
            record[2] = one ? 1u : min(record[2], 1u);
            cost = record[0] * record[1] * record[2] * 128u;
        }
        cost *= job.x >> 16;
    }
    costs[gi] = cost;
    GroupMemoryBarrierWithGroupSync();
    if (active && kind > 2) {
        uint was;
        InterlockedMax(largest_asked, asked, was);
        InterlockedAdd(all_asked, min(asked, 1u << 24), was);
    }
    uint first = id.x - gi;
    uint n = count > first ? min((uint)THREADS, count - first) : 0u;
    if (gi == 0 && n > 0) {
        uint before = seen;
        // `CHARGE_ONCE`: with all its jobs in this one group, this group is
        // the only one of the pass that charges the budget, and the pass
        // begins after every earlier charge (each clamp pass waits for the
        // one before it): what it read at its start is what is there. When
        // every record fits in what is left, it adds them all with one
        // atomic it does not wait for; otherwise it charges as before, by
        // compare and exchange. What it charges is the same. From
        // ProjectLeonida/mandy de4e4dc6d.
        bool charged = false;
#if FITS
        // `FITS` (VICTORY_CLAMP_FITS; From TrustNo1/Darner bc1fc80 (Lucid),
        // after larpcity 81f6c0e), as in `super::SOURCE`: the group's cost
        // summed once, `BUDGET + 1` once it passes the budget; a group that
        // fits whole in what is left is charged in one step and its records
        // are not walked.
        uint group_total = 0;
        uint group_largest = 0;
        for (uint i = 0; i < n; i++) {
            uint c = costs[i];
            if (c > BUDGET - group_total) {
                group_total = BUDGET + 1u;
                break;
            }
            group_total += c;
            group_largest = max(group_largest, c);
        }
        bool group_fits = false;
#endif
        if (CHARGE_ONCE && count <= (uint)THREADS && seen < BUDGET) {
            uint left = BUDGET - seen;
            uint total = 0;
            bool all_fit = true;
            for (uint j = 0; j < n; j++) {
                uint c = costs[j];
                if (c > 0 && all_fit) {
                    if (c <= left - total) {
                        total += c;
                    } else {
                        all_fit = false;
                    }
                }
            }
            if (all_fit) {
                if (total > 0) {
                    budget.InterlockedAdd(0, total);
                }
                charged = true;
            }
        }
#if FITS
        // (charged at once: every record fitted in what was there)
        group_fits = charged;
#endif
        if (!charged) {
            budget.InterlockedOr(0, 0, before);
        }
        [allow_uav_condition]
        while (!charged && before < BUDGET) {
            uint next = before;
#if FITS
            group_fits = group_total <= BUDGET - before;
            if (group_fits) {
                next = before + group_total;
            } else
#endif
            for (uint j = 0; j < n; j++) {
                uint c = costs[j];
                if (c > 0 && next < BUDGET) {
                    next = (BUDGET - next < c) ? (REST ? BUDGET : next) : (next + c);
                }
            }
            if (next == before) break;
            uint prev;
            budget.InterlockedCompareExchange(0, before, next, prev);
            if (prev == before) break;
            before = prev;
        }
        uint at = before;
        uint refused = 0;
        uint biggest = 0;
#if FITS
        if (group_fits && before < BUDGET) {
            // (every record fits: the largest cost as the walk finds it)
            group_all_fit = 1u;
            biggest = group_largest;
        } else
#endif
        for (uint k = 0; k < n; k++) {
            uint c = costs[k];
            uint fit = 1;
            if (c > 0) {
                fit = (at < BUDGET && BUDGET - at >= c) ? 1u : 0u;
                at = (at >= BUDGET || BUDGET - at < c) ? (REST ? BUDGET : at) : (at + c);
                refused += 1 - fit;
                biggest = max(biggest, c);
            }
            fits[k] = fit;
        }
        // Diagnostics: the records that run empty for want of budget, and
        // the largest cost there was (small ones are not told).
        uint told;
        if (refused > 0) {
            budget.InterlockedAdd(12, refused, told);
        }
        if (biggest >= (1u << 22)) {
            budget.InterlockedMax(16, biggest, told);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi == 0 && n > 0 && all_asked > 0) {
        uint was;
        budget.InterlockedMax(4, largest_asked, was);
        budget.InterlockedAdd(8, all_asked, was);
    }
    if (!active) {
        return;
    }
#if FITS
    if (group_all_fit == 0u && fits[gi] == 0u) {
#else
    if (fits[gi] == 0) {
#endif
        record[0] = 0;
        record[1] = 0;
        if (kind > 1) {
            record[2] = 0;
        }
    }
    for (uint s = 0; s < words; s++) {
        dst_args.Store(job.z + s * 4, record[s]);
    }
}
"#;

/// The words of a record of `kind` (PC argument numbering).
pub(crate) fn words(kind: u32) -> Option<u32> {
    super::min_stride(kind).map(|bytes| bytes / 4)
}

/// A job's first word.
pub(crate) fn job(source: u32, kind: u32, times: u32) -> u32 {
    source | (kind << 4) | (words(kind).unwrap_or(0) << 8) | (times << 16)
}

/// The jobs of a pass as the CPU fills them ([`SOURCE`]), and where it
/// keeps which record is where.
#[derive(Default)]
pub(crate) struct Table {
    /// The table in upload memory ([`TABLE`] bytes).
    at: usize,
    /// The place of the first clamped record in the scratch buffer.
    base: u32,
    /// The host copies it can read, by number ([`crate::shadow::Shadow::id`];
    /// 0: none).
    sources: [u64; SOURCES],
    /// How many executions each job is charged for so far.
    times: Vec<u32>,
    /// The job of a record (source, offset, kind).
    known: std::collections::HashMap<(u32, u32, u32), u32>,
    /// A run's table ([`Table::new_run`]): every execution a job of its
    /// own, in the order they come, never one read by several.
    each: bool,
}

impl Table {
    /// A table at `at`, with no job yet.
    ///
    /// # Safety
    /// `at` is [`TABLE`] bytes of mapped upload memory, 4-byte aligned, that
    /// live until the list that reads them is recorded and is not run
    /// before.
    pub(crate) unsafe fn new(at: *mut u8, base: u32, sources: [u64; SOURCES]) -> Table {
        // SAFETY: the caller's.
        unsafe { at.cast::<u32>().write_volatile(0) };
        Table { at: at as usize, base, sources, ..Table::default() }
    }

    /// [`Table::new`] for a run (`super::open_run`): each execution added is
    /// a job of its own, charged once at its own place in the order, as the
    /// clamp of each alone charged the budget one after another (a record
    /// read twice is two jobs: one job charged twice would charge both
    /// times at the first one's place).
    ///
    /// # Safety
    /// As [`Table::new`].
    pub(crate) unsafe fn new_run(at: *mut u8, base: u32, sources: [u64; SOURCES]) -> Table {
        // SAFETY: the caller's.
        Table { each: true, ..unsafe { Table::new(at, base, sources) } }
    }

    /// The jobs in the table.
    #[cfg(test)]
    pub(crate) fn jobs(&self) -> u32 {
        self.times.len() as u32
    }

    /// The place in the scratch buffer of the record of `kind` at `offset`
    /// of the host copy `id`, once the pass has run: a job of it is added if
    /// there is none. `None` if the pass cannot read that copy or has no
    /// room for another job.
    pub(crate) fn place(&mut self, id: u64, offset: u64, kind: u32) -> Option<u64> {
        let source = self.sources.iter().position(|&s| s == id)? as u32;
        let offset = u32::try_from(offset).ok().filter(|o| o.is_multiple_of(4))?;
        offset.checked_add(words(kind)? * 4)?;
        let key = (source, offset, kind);
        let table = self.at as *mut u32;
        let place = |i: u32| u64::from(self.base + i * SLOT);
        if !self.each
            && let Some(&i) = self.known.get(&key)
            && self.times[i as usize] < TIMES
        {
            self.times[i as usize] += 1;
            // SAFETY: the job's own word of the table ([`Table::new`]).
            unsafe { table.add(4 + 4 * i as usize).write_volatile(job(source, kind, self.times[i as usize])) };
            return Some(place(i));
        }
        let i = self.times.len() as u32;
        if i == JOBS {
            return None;
        }
        self.times.push(1);
        self.known.insert(key, i);
        // SAFETY: inside the table: fewer than [`JOBS`] jobs before it.
        unsafe {
            let to = table.add(4 + 4 * i as usize);
            to.write_volatile(job(source, kind, 1));
            to.add(1).write_volatile(offset);
            to.add(2).write_volatile(self.base + i * SLOT);
            to.add(3).write_volatile(0);
            table.write_volatile(i + 1);
        }
        Some(place(i))
    }
}

/// Records the pass over the table at `jobs` (a host address) into `dst`,
/// which is in state `before` and left in `INDIRECT_ARGUMENT`: after every
/// earlier shader write (the title's argument passes), before what reads
/// the clamped records.
#[cfg(test)]
pub(super) fn record(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    dst: (&ID3D12Resource, D3D12_RESOURCE_STATES),
    budget: u64,
    sources: [u64; SOURCES],
    jobs: u64,
) {
    record_lead(c, l, dst, budget, sources, jobs, Lead::Every);
}

/// [`record`], waiting before the pass for `lead` alone.
pub(super) fn record_lead(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    dst: (&ID3D12Resource, D3D12_RESOURCE_STATES),
    budget: u64,
    sources: [u64; SOURCES],
    jobs: u64,
    lead: Lead,
) {
    record_groups_lead(c, l, dst, budget, sources, jobs, JOBS.div_ceil(64), lead);
}

/// [`record`] in `groups` groups: a run's pass (`super::open_run`) is one
/// group of [`JOBS`] threads.
#[cfg(test)]
pub(super) fn record_groups(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    dst: (&ID3D12Resource, D3D12_RESOURCE_STATES),
    budget: u64,
    sources: [u64; SOURCES],
    jobs: u64,
    groups: u32,
) {
    record_groups_lead(c, l, dst, budget, sources, jobs, groups, Lead::Every);
}

/// [`record_groups`], waiting before the pass for `lead` alone
/// ([`Lead`]): the scratch buffer's own state change is always there.
#[allow(clippy::too_many_arguments)]
pub(super) fn record_groups_lead(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    (dst, before): (&ID3D12Resource, D3D12_RESOURCE_STATES),
    budget: u64,
    sources: [u64; SOURCES],
    jobs: u64,
    groups: u32,
    lead: Lead,
) {
    // SAFETY: an open list; our root signature and pipeline; live buffers:
    // the sources and the table are read in the common state (promoted).
    // (`super::enhanced_scratch`: the scratch buffer's two state changes
    // may be enhanced buffer barriers.)
    unsafe {
        scratch_lead(l, lead, dst, before);
        l.SetComputeRootSignature(&c.root);
        l.SetPipelineState(&c.pso);
        for (i, source) in sources.into_iter().enumerate() {
            l.SetComputeRootShaderResourceView(i as u32, source);
        }
        l.SetComputeRootShaderResourceView(SOURCES as u32, jobs);
        l.SetComputeRootUnorderedAccessView(SOURCES as u32 + 1, dst.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(SOURCES as u32 + 2, budget);
        l.Dispatch(groups, 1, 1);
        // Nothing else the pass writes is read before the next full wait
        // (the budget, by the next pass): only the records have to be there.
        scratch_after(l, dst);
    }
}
