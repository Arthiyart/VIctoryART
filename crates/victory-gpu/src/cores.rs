//! Which processors our own threads run on, where a processor has two kinds
//! of cores. `cpu_sets` and `keep_on_fast_cores` are fxceless/victory-fork's
//! (`framelog.rs`, commit 0b0074e0, GPL-3.0-or-later, as this).

/// The system's processor sets of group 0: each one's id, its efficiency
/// class (higher is faster) and its core (which two of them may share).
fn cpu_sets() -> Vec<(u32, u8, u8)> {
    use windows_sys::Win32::System::SystemInformation::{GetSystemCpuSetInformation, SYSTEM_CPU_SET_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut bytes = 0u32;
    // SAFETY: a size query, then the call into a buffer of that size.
    unsafe { GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut bytes, GetCurrentProcess(), 0) };
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: as above; the buffer holds `bytes` bytes, aligned for the records.
    let ok = unsafe { GetSystemCpuSetInformation(buffer.as_mut_ptr().cast(), bytes, &mut bytes, GetCurrentProcess(), 0) };
    let mut sets = Vec::new();
    let mut at = 0usize;
    while ok != 0 && at + size_of::<SYSTEM_CPU_SET_INFORMATION>() <= bytes as usize {
        // SAFETY: a record inside the buffer; each says its own size.
        let info = unsafe { &*(buffer.as_ptr().cast::<u8>().add(at).cast::<SYSTEM_CPU_SET_INFORMATION>()) };
        if info.Size == 0 {
            break;
        }
        // SAFETY: the record's type is CpuSet (the only one there is).
        let set = unsafe { &info.Anonymous.CpuSet };
        if set.Group == 0 {
            sets.push((set.Id, set.EfficiencyClass, set.CoreIndex));
        }
        at += info.Size as usize;
    }
    sets
}

/// The bytes of the last-level cache each processor set of group 0 shares,
/// by set id (none known: empty).
fn l3_of_sets() -> Vec<(u32, u32)> {
    use windows_sys::Win32::System::SystemInformation::{
        GetLogicalProcessorInformationEx, GetSystemCpuSetInformation, RelationCache, SYSTEM_CPU_SET_INFORMATION,
        SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // The largest cache of each logical processor of group 0, by its index.
    let mut by_processor = [0u32; 64];
    let mut bytes = 0u32;
    // SAFETY: a size query, then the call into a buffer of that size.
    unsafe { GetLogicalProcessorInformationEx(RelationCache, std::ptr::null_mut(), &mut bytes) };
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: as above; the buffer holds `bytes` bytes, aligned for the records.
    let ok = unsafe { GetLogicalProcessorInformationEx(RelationCache, buffer.as_mut_ptr().cast(), &mut bytes) };
    let mut at = 0usize;
    while ok != 0 && at + size_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>() <= bytes as usize {
        // SAFETY: a record inside the buffer; each says its own size.
        let info = unsafe { &*(buffer.as_ptr().cast::<u8>().add(at).cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>()) };
        if info.Size == 0 {
            break;
        }
        if info.Relationship == RelationCache {
            // SAFETY: a cache record (asked for), with at least its first group mask.
            let cache = unsafe { &info.Anonymous.Cache };
            let mask = unsafe { cache.Anonymous.GroupMask };
            if mask.Group == 0 {
                for (p, size) in by_processor.iter_mut().enumerate() {
                    if mask.Mask >> p & 1 != 0 {
                        *size = (*size).max(cache.CacheSize);
                    }
                }
            }
        }
        at += info.Size as usize;
    }
    // Processor indices to set ids.
    let mut bytes = 0u32;
    // SAFETY: as for `cpu_sets`.
    unsafe { GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut bytes, GetCurrentProcess(), 0) };
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: as above.
    let ok = unsafe { GetSystemCpuSetInformation(buffer.as_mut_ptr().cast(), bytes, &mut bytes, GetCurrentProcess(), 0) };
    let mut sizes = Vec::new();
    let mut at = 0usize;
    while ok != 0 && at + size_of::<SYSTEM_CPU_SET_INFORMATION>() <= bytes as usize {
        // SAFETY: a record inside the buffer; each says its own size.
        let info = unsafe { &*(buffer.as_ptr().cast::<u8>().add(at).cast::<SYSTEM_CPU_SET_INFORMATION>()) };
        if info.Size == 0 {
            break;
        }
        // SAFETY: the record's type is CpuSet (the only one there is).
        let set = unsafe { &info.Anonymous.CpuSet };
        if set.Group == 0 && let Some(&size) = by_processor.get(set.LogicalProcessorIndex as usize) {
            sizes.push((set.Id, size));
        }
        at += info.Size as usize;
    }
    sizes
}

/// Whether the cores of the largest last-level cache count as the fast
/// ones where all cores are of one class (`VICTORY_CACHE_CORES=0`: not).
/// On a processor with two core complexes of which one has the stacked cache
/// (Ryzen 7900X3D, 7950X3D, 9900X3D, 9950X3D) every core reports the same
/// efficiency class, so nothing was asked for: our threads ran on either
/// complex. Their work (compares, hashes, copies of tens of megabytes a
/// frame) is the kind the larger cache serves. Nothing changes on a processor
/// whose caches are all alike, or with two kinds of cores.
fn cache_cores() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_CACHE_CORES") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CACHE_CORES").is_none_or(|v| v != "0"))
}

/// The sets of the fastest class, if there are slower ones too.
fn fast_by_class(sets: &[(u32, u8, u8)]) -> Vec<u32> {
    let best = sets.iter().map(|c| c.1).max().unwrap_or(0);
    let fast: Vec<u32> = sets.iter().filter(|c| c.1 == best).map(|c| c.0).collect();
    if fast.len() == sets.len() { Vec::new() } else { fast }
}

/// The sets on the largest last-level cache (`l3`: bytes by set id), if
/// another one is smaller and the largest serves at least eight sets.
fn fast_by_cache(sets: &[(u32, u8, u8)], l3: &[(u32, u32)]) -> Vec<u32> {
    let size = |id: u32| l3.iter().find(|s| s.0 == id).map_or(0, |s| s.1);
    let sizes: Vec<u32> = sets.iter().map(|s| size(s.0)).collect();
    let (Some(&most), Some(&least)) = (sizes.iter().max(), sizes.iter().min()) else {
        return Vec::new();
    };
    if least == 0 || least == most {
        return Vec::new();
    }
    let fast: Vec<u32> = sets.iter().filter(|s| size(s.0) == most).map(|s| s.0).collect();
    if fast.len() < 8 { Vec::new() } else { fast }
}

/// The fast sets: those of the fastest class if there are slower ones, else
/// those of the largest cache ([`cache_cores`]). `now`: as things are at this
/// moment (else whether there could be any, for threads to ask at all).
fn fast_sets(sets: &[(u32, u8, u8)], now: bool) -> Vec<u32> {
    let by_class = fast_by_class(sets);
    if !by_class.is_empty() || (now && !cache_cores()) {
        return by_class;
    }
    static L3: std::sync::OnceLock<Vec<(u32, u32)>> = std::sync::OnceLock::new();
    fast_by_cache(sets, L3.get_or_init(l3_of_sets))
}

fn fast_of(sets: &[(u32, u8, u8)]) -> Vec<u32> {
    fast_sets(sets, true)
}

/// The sets of one fast core of the last, and all the others, for
/// [`lane_core`]; `None` with fewer than six fast cores.
fn one_core(sets: &[(u32, u8, u8)]) -> Option<(Vec<u32>, Vec<u32>)> {
    let best = sets.iter().map(|c| c.1).max()?;
    let mut cores: Vec<u8> = sets.iter().filter(|c| c.1 == best).map(|c| c.2).collect();
    cores.sort_unstable();
    cores.dedup();
    let core = *cores.last().filter(|_| cores.len() >= 6)?;
    let of = |own: bool| sets.iter().filter(|c| (c.2 == core) == own).map(|c| c.0).collect();
    Some((of(true), of(false)))
}

/// Whether the submitting thread has a fast core to itself, as far as this
/// process goes (`VICTORY_LANE_CORE=1`): nothing else of it runs on the
/// core's two threads. It was the one a frame waited for (94 % of it in a
/// street), and shared its core's units with whatever ran beside it.
fn lane_core() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_LANE_CORE") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LANE_CORE").is_some_and(|v| v == "1"))
}

// From johncitizen/VIctory-NVIDIA b316544ed0 (`VICTORY_ISOLATE_SUBMIT`,
// `VICTORY_SIBLING`), on our [`one_core`] (a fast core, where the processor
// has two kinds: theirs kept the last core by index, an efficient one here).
/// Whether the submitting thread gets one logical processor of a fast core,
/// the core's other one left idle (`VICTORY_ISOLATE_SUBMIT=1`; off by
/// default). As [`lane_core`] (the process's default processor sets leave the
/// core out, so the title's threads and the driver's keep off it too), but
/// the submitting thread asks for the core's first logical processor only,
/// so that the core's caches and units are its alone: [`lane_core`] let our
/// thread share the core with its own second logical processor, which the
/// scheduler then may give it or leave idle.
///
/// Theirs (Ryzen 7 7800X3D, 8 cores / 16 threads): the submitting thread
/// works 45 of a 47 ms frame while some twenty threads share its processors.
fn isolate() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ISOLATE_SUBMIT").is_some_and(|v| v == "1"))
}

/// `VICTORY_SIBLING=<names>` (off by default; with [`isolate`]): the threads
/// named (comma-separated, e.g. `victory-wide,victory-send`) may also run on
/// the second logical processor of the submitting thread's core, which
/// [`isolate`] otherwise leaves idle; a name ending in `!` runs there only.
/// The helpers the submitting thread waits for then have a processor no list
/// thread or title thread competes for; the cost: the two share the core's
/// units while both run. Whether `what` is named, and only there.
fn sibling_of(what: &str) -> Option<bool> {
    static ASKED: std::sync::OnceLock<Vec<(String, bool)>> = std::sync::OnceLock::new();
    let asked = ASKED.get_or_init(|| sibling_names(&std::env::var("VICTORY_SIBLING").unwrap_or_default()));
    asked.iter().find(|(name, _)| name == what).map(|&(_, only)| only)
}

/// The names [`sibling_of`] reads, each with whether it runs there only.
fn sibling_names(text: &str) -> Vec<(String, bool)> {
    text.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| match s.strip_suffix('!') {
            Some(name) => (name.to_string(), true),
            None => (s.to_string(), false),
        })
        .collect()
}

/// Per logical processor of group 0 (by its index): its efficiency class
/// and its core; and the best class. Empty where nothing is known.
fn processors() -> &'static (Vec<(u8, u8)>, u8) {
    use windows_sys::Win32::System::SystemInformation::{GetSystemCpuSetInformation, SYSTEM_CPU_SET_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    static ALL: std::sync::OnceLock<(Vec<(u8, u8)>, u8)> = std::sync::OnceLock::new();
    ALL.get_or_init(|| {
        let mut bytes = 0u32;
        // SAFETY: as for `cpu_sets`.
        unsafe { GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut bytes, GetCurrentProcess(), 0) };
        let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
        // SAFETY: as for `cpu_sets`.
        let ok = unsafe { GetSystemCpuSetInformation(buffer.as_mut_ptr().cast(), bytes, &mut bytes, GetCurrentProcess(), 0) };
        let mut by_index = Vec::new();
        let mut at = 0usize;
        while ok != 0 && at + size_of::<SYSTEM_CPU_SET_INFORMATION>() <= bytes as usize {
            // SAFETY: a record inside the buffer; each says its own size.
            let info = unsafe { &*(buffer.as_ptr().cast::<u8>().add(at).cast::<SYSTEM_CPU_SET_INFORMATION>()) };
            if info.Size == 0 {
                break;
            }
            // SAFETY: the record's type is CpuSet (the only one there is).
            let set = unsafe { &info.Anonymous.CpuSet };
            if set.Group == 0 {
                let i = set.LogicalProcessorIndex as usize;
                if by_index.len() <= i {
                    by_index.resize(i + 1, (u8::MAX, 0));
                }
                by_index[i] = (set.EfficiencyClass, set.CoreIndex);
            }
            at += info.Size as usize;
        }
        let best = by_index.iter().filter(|p| p.0 != u8::MAX).map(|p| p.0).max().unwrap_or(0);
        (by_index, best)
    })
}

/// Where the calling thread runs at this moment: whether on a slow core (of
/// a class below the best, where there are two kinds), and that core's
/// index (`None`: not known). For the pipeline's counters
/// (`crate::host::pipe`): which of our threads ran on the efficient cores,
/// where copies go at a half or a third of the speed.
pub(crate) fn now() -> (bool, Option<u8>) {
    use windows_sys::Win32::System::Threading::GetCurrentProcessorNumber;
    let (by_index, best) = processors();
    // SAFETY: no arguments; the processor's number in the thread's group.
    let i = unsafe { GetCurrentProcessorNumber() } as usize;
    match by_index.get(i) {
        Some(&(class, core)) if class != u8::MAX => (class < *best, Some(core)),
        _ => (false, None),
    }
}

/// Logical processor `lp` of group 0: its core's index, and whether it is a
/// slow core (`None`: not known). For `crate::cpuclock`.
pub(crate) fn place_of(lp: usize) -> Option<(u8, bool)> {
    let (by_index, best) = processors();
    match by_index.get(lp) {
        Some(&(class, core)) if class != u8::MAX => Some((core, class < *best)),
        _ => None,
    }
}

/// Threads that asked: a handle of each, and what it is ([`Role`]).
static ASKED: std::sync::Mutex<Vec<(usize, Role)>> = std::sync::Mutex::new(Vec::new());

/// What a thread that asked is, for where it is put.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Role {
    /// The submitting thread.
    Lane,
    /// A thread the fast cores are asked for.
    Fast,
    /// A landing thread with [`land_slow`]: the slow cores.
    Slow,
    /// A thread named by `VICTORY_SIBLING` ([`sibling_of`]): the second
    /// logical processor of the submitting thread's core too, or only.
    Sibling(bool),
    /// The wide pool's thread of this number with `VICTORY_WIDE_HOT_CORES`
    /// ([`keep_wide_on_own_core`]): one fast core's logical processors.
    Own(usize),
}

/// The fast sets core by core (each core's logical processors, cores in
/// order), the submitting thread's own core (`own`) left out.
fn fast_cores(sets: &[(u32, u8, u8)], fast: &[u32], own: &[u32]) -> Vec<Vec<u32>> {
    let mut cores: Vec<(u8, Vec<u32>)> = Vec::new();
    for &(id, _, core) in sets.iter().filter(|s| fast.contains(&s.0) && !own.contains(&s.0)) {
        match cores.iter_mut().find(|c| c.0 == core) {
            Some(c) => c.1.push(id),
            None => cores.push((core, vec![id])),
        }
    }
    cores.sort_by_key(|c| c.0);
    cores.into_iter().map(|c| c.1).collect()
}

/// Whether the landing pool's threads (`victory-land`) are put on the slow
/// cores, where the processor has two kinds (`VICTORY_LAND_SLOW_CORES=1`;
/// off by default, to be measured with the pipeline's clock,
/// `crate::host::pipe`).
///
/// Why: with `VICTORY_FAST_CORES` at its default the submitting thread, the
/// wide pool (6, the refreshes the submitting thread waits for), the landing
/// pool (6, beside it: 65 ms of its threads' time a frame in run f-base) and
/// the asking thread all ask for the 16 processors of the 8 fast cores, two
/// to a core, while the 12 slow cores stand by: the refreshes ran at 1-2 GB/s
/// a thread, 3.9 threads busy of 7. The landings are not what the submitting
/// thread waits for, but beside it (the relay); on the slow cores they leave
/// the fast ones to the threads it does wait for. What could go wrong: a
/// landing that a submission waits for (flights it reads, the frame limit)
/// takes longer.
fn land_slow() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_LAND_SLOW_CORES"))
}

/// The sets of the slower classes, if there are two kinds.
fn slow_by_class(sets: &[(u32, u8, u8)]) -> Vec<u32> {
    let best = sets.iter().map(|c| c.1).max().unwrap_or(0);
    let slow: Vec<u32> = sets.iter().filter(|c| c.1 < best).map(|c| c.0).collect();
    if slow.len() == sets.len() { Vec::new() } else { slow }
}

/// What the threads of the process, and those that asked, are told now
/// ([`lane_core`], which may have changed).
pub(crate) fn settle() {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, SetProcessDefaultCpuSets, SetThreadSelectedCpuSets};
    if stage() == 0 {
        return;
    }
    let sets = cpu_sets();
    let fast = fast_of(&sets);
    let one = one_core(&sets).filter(|_| lane_core() || isolate());
    let others: &[u32] = one.as_ref().map_or(&[], |o| &o.1);
    let null = std::ptr::null::<u32>();
    // SAFETY: our own process and the system's own set ids (none: all).
    unsafe {
        let at = if others.is_empty() { null } else { others.as_ptr() };
        SetProcessDefaultCpuSets(GetCurrentProcess(), at, others.len() as u32);
    }
    let helpers: Vec<u32> = match &one {
        Some((own, _)) => fast.iter().copied().filter(|id| !own.contains(id)).collect(),
        None => fast.clone(),
    };
    let slow = slow_by_class(&sets);
    // (`VICTORY_WIDE_HOT_CORES`: a core to each of the wide pool's threads.)
    let own_cores = fast_cores(&sets, &fast, one.as_ref().map_or(&[], |o| &o.0));
    // With `VICTORY_ISOLATE_SUBMIT`: the core's first logical processor for
    // the submitting thread, its second for the threads `VICTORY_SIBLING`
    // names (with the others, or alone).
    let isolated = one.as_ref().filter(|_| isolate()).map(|(own, _)| own.split_at(1.min(own.len())));
    let (beside, beside_only): (Vec<u32>, Vec<u32>) = match isolated {
        Some((_, second)) if !second.is_empty() => (helpers.iter().chain(second).copied().collect(), second.to_vec()),
        _ => (helpers.clone(), helpers.clone()),
    };
    for &(thread, role) in ASKED.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        let sets: &[u32] = match (&one, role) {
            (Some((own, _)), Role::Lane) => isolated.map_or(own.as_slice(), |(first, _)| first),
            (_, Role::Slow) if !slow.is_empty() => &slow,
            (Some(_), Role::Sibling(only)) if isolated.is_some() => {
                if only {
                    &beside_only
                } else {
                    &beside
                }
            }
            (_, Role::Own(i)) if !own_cores.is_empty() => &own_cores[i % own_cores.len()],
            _ => &helpers,
        };
        // SAFETY: a handle kept open, and the system's own set ids.
        unsafe { SetThreadSelectedCpuSets(thread as _, sets.as_ptr(), sets.len() as u32) };
    }
    tracing::info!(on = one.is_some(), core = ?one.as_ref().map(|o| &o.0), "the submitting thread has a core of its own (VICTORY_LANE_CORE)");
    if isolate() {
        tracing::info!(
            on = isolated.is_some(),
            submitting = ?isolated.map(|i| i.0),
            beside = ?isolated.map(|i| i.1),
            "the submitting thread has one logical processor of a fast core, the other left to VICTORY_SIBLING's threads \
             (VICTORY_ISOLATE_SUBMIT)"
        );
    }
    tracing::info!(
        fast = fast.len(),
        of = sets.len(),
        by_cache = fast_by_class(&sets).is_empty() && !fast.is_empty(),
        threads = ASKED.lock().unwrap_or_else(|e| e.into_inner()).len(),
        "our threads' processors (VICTORY_CACHE_CORES)"
    );
}

/// `VICTORY_FAST_CORES`: 0: no thread asks; 1: the threads a frame waits for
/// one by one; 2 (the default): the threads they share their work with too;
/// 3: those that work beside the rest as well (lists translated, descriptors
/// made): more threads by then than the fast cores run at a time, while the
/// slow ones stood idle.
fn stage() -> u32 {
    static STAGE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *STAGE.get_or_init(|| std::env::var("VICTORY_FAST_CORES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2))
}

/// Asks the system to run the calling thread, which a frame waits for, on
/// the fast cores only, where the processor has two kinds. That fork's submit
/// thread was found on a slow one in 1,529 looks of 24,021. (A selection of
/// processors is a preference the scheduler keeps unless nothing of it is
/// free.) The title's threads are not asked for.
pub(crate) fn keep_on_fast_cores(what: &str) {
    ask(what, 1);
}

/// [`keep_on_fast_cores`] for one of the threads a submission's preparing or
/// a landing shares its work with.
pub(crate) fn keep_helper_on_fast_cores(what: &str) {
    ask(what, 2);
}

/// [`keep_on_fast_cores`] for one of many threads whose work is ahead of what
/// a frame waits for.
pub(crate) fn keep_many_on_fast_cores(what: &str) {
    ask(what, 3);
}

/// [`keep_helper_on_fast_cores`] for the wide pool's thread number `i`
/// with `VICTORY_WIDE_HOT_CORES=1` (`crate::widehot`): the logical
/// processors of one fast core, a different one for each thread as far as
/// there are (the submitting thread's own core left out where it has one,
/// `VICTORY_LANE_CORE`). Two threads of ours on one core share its units: 28%
/// of the wide pool's pieces ran so (run t38-base-2).
pub(crate) fn keep_wide_on_own_core(i: usize) {
    ask_as("victory-wide", 2, Some(Role::Own(i)));
}

/// Where the threads that translate lists run (`VICTORY_THIN_CORES`; 0 when
/// unset): 0, as [`keep_many_on_fast_cores`] has it (by default nothing is
/// asked: any core, fast or slow, beside the title's threads and ours); 1,
/// the slow cores only, where the processor has two kinds; 2, the fast
/// cores, as the helpers (without the submitting thread's core where
/// `VICTORY_LANE_CORE` or `VICTORY_ISOLATE_SUBMIT` gives it one), whatever
/// `VICTORY_FAST_CORES` says.
///
/// Why: their per-call time grew with their number (run t56: 4.8 us a call
/// on 8 threads, 6.2 on 16, against 3.5 at the title's call), partly the
/// threads sharing cores: with 16 of them, the submitting thread, its pools
/// and the title's threads on 28 logical processors some ran on slow cores
/// and on the second logical processor of a fast core beside the
/// submitting thread or one it waits for. 1 leaves the fast cores to the
/// submitting thread and the title, at the cost of slower translation
/// (the frame line `list translation` tells which share of pieces ran on a
/// slow core and the threads' own processor time against their wall
/// time); 2 keeps translation fast but beside the rest on the fast cores.
pub(crate) fn list_cores() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_THIN_CORES").ok().as_deref().map(str::trim) {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    })
}

/// Asks for the cores of a thread that translates lists ([`list_cores`]).
pub(crate) fn keep_list_thread(_i: usize) {
    match list_cores() {
        1 => ask_forced("victory-list", Role::Slow),
        2 => ask_forced("victory-list", Role::Fast),
        _ => keep_many_on_fast_cores("victory-list"),
    }
}

fn ask(what: &str, from: u32) {
    ask_as(what, from, None);
}

/// [`ask_as`] with `role`, whatever the stage of `VICTORY_FAST_CORES`
/// (as one of many threads ahead of the frame for the priority tiers).
fn ask_forced(what: &str, role: Role) {
    FORCED.set(true);
    ask_as(what, 3, Some(role));
    FORCED.set(false);
}

thread_local! {
    /// In [`ask_forced`].
    static FORCED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn ask_as(what: &str, from: u32, role: Option<Role>) {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThreadId, OpenThread, THREAD_SET_LIMITED_INFORMATION,
    };
    if tiers() {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
        let tier = Tier::of(what, from);
        let priority = tier.priority();
        // SAFETY: this thread's own priority.
        let set = unsafe { SetThreadPriority(GetCurrentThread(), priority) } != 0;
        TIERED.set(Some(priority));
        tracing::debug!(what, ?tier, priority, set, "the thread's priority (VICTORY_PRIORITY_TIERS)");
    }
    // (A thread `VICTORY_SIBLING` names asks whatever the stage.)
    let sibling = if isolate() { sibling_of(what) } else { None };
    if stage() < from && sibling.is_none() && !FORCED.get() {
        return;
    }
    static FAST: std::sync::OnceLock<(Vec<u32>, usize)> = std::sync::OnceLock::new();
    let (fast, of) = FAST.get_or_init(|| {
        let sets = cpu_sets();
        // (whether there can be fast sets at all: `VICTORY_CACHE_CORES` may
        // change while the title runs, and `settle` follows it)
        (fast_sets(&sets, false), sets.len())
    });
    // All alike (or nothing known): nothing to ask for.
    if fast.is_empty() {
        return;
    }
    // SAFETY: our own thread; the handle stays open.
    let thread = unsafe { OpenThread(THREAD_SET_LIMITED_INFORMATION, 0, GetCurrentThreadId()) };
    if thread.is_null() {
        tracing::warn!(what, error = %std::io::Error::last_os_error(), "the thread could not be kept on the fast cores");
        return;
    }
    let role = match what {
        _ if role.is_some() && sibling.is_none() => role.unwrap_or(Role::Fast),
        "victory-submit" => Role::Lane,
        _ if sibling.is_some() => Role::Sibling(sibling == Some(true)),
        "victory-land" if land_slow() => Role::Slow,
        _ => Role::Fast,
    };
    ASKED.lock().unwrap_or_else(|e| e.into_inner()).push((thread as usize, role));
    settle();
    tracing::info!(what, fast = fast.len(), of, "the thread is kept on the fast cores (VICTORY_FAST_CORES=0: not)");
}

// From johncitizen/VIctory-NVIDIA b316544ed0 (`VICTORY_PRIORITY_TIERS`,
// `VICTORY_VIEWS_HELPER`, `VICTORY_LIST_BELOW`; the last after upstream PR
// #1857 as that commit says).
/// Whether our threads get one of three priorities by what waits for them
/// (`VICTORY_PRIORITY_TIERS=1`; off by default), set when they ask here
/// ([`keep_on_fast_cores`] and the like, whatever `VICTORY_FAST_CORES` says),
/// in place of the one [`helpers_raised`] gives the helpers alike ([`Tier`]).
///
/// With `VICTORY_HELPER_PRIORITY=1` every helper is raised above normal, and
/// the list threads, whose work is ahead of the frame, stand at normal with
/// the title's threads; the submitting thread itself is above normal, level
/// with its helpers. With the tiers the submitting thread is highest, the
/// threads it waits for above normal, the work ahead of the frame normal.
/// Theirs (Ryzen 7 7800X3D): some 20 runnable threads of ours above normal
/// on 16 logical processors, the submitting thread waiting for the slowest
/// of its helpers at every join.
fn tiers() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_PRIORITY_TIERS").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                views_helper = views_helper(),
                list_below = list_below(),
                "our threads' priorities by what waits for them: submitting highest, helpers above normal, work ahead normal \
                 (VICTORY_PRIORITY_TIERS)"
            );
        }
        on
    })
}

/// What a thread of ours is to the frame, with [`tiers`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tier {
    /// The thread that prepares and sends submissions: highest.
    Submit,
    /// Threads it waits for, or that land what it waits for: above normal.
    Helper,
    /// Threads whose work is ahead of the frame (lists translated, views
    /// picked by index made beside them): normal, level with the title's.
    Ahead,
    /// The list threads below normal (`VICTORY_LIST_BELOW=1`; off:
    /// [`Tier::Ahead`]). Upstream PR #1857: with threads confined to few
    /// cores, list threads above the helpers starved those the submission
    /// waits for.
    Below,
}

/// `VICTORY_VIEWS_HELPER=1`: the views pool ("victory-views", the heap
/// pass's slot looks a list's close waits for) at the helpers' priority under
/// [`tiers`] (off: [`Tier::Ahead`]).
fn views_helper() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VIEWS_HELPER").is_ok_and(|v| v.trim() == "1"))
}

/// `VICTORY_LIST_BELOW=1`: the list threads below normal under [`tiers`]
/// ([`Tier::Below`]).
fn list_below() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_LIST_BELOW").is_ok_and(|v| v.trim() == "1"))
}

impl Tier {
    /// The thread named `what` (a pool's helpers by the pool's name) that
    /// asked with stage `from` ([`keep_on_fast_cores`] 1,
    /// [`keep_helper_on_fast_cores`] 2, [`keep_many_on_fast_cores`] 3).
    fn of(what: &str, from: u32) -> Tier {
        match what {
            "victory-submit" => Tier::Submit,
            // Pools of `crate::land` the submitting thread waits for.
            "victory-under" | "victory-records" => Tier::Helper,
            // The thread that sends what the submitting thread prepared: a
            // helper, as the relay, so that it never stands ahead of the
            // helpers the submitting thread waits for.
            "victory-send" => Tier::Helper,
            "victory-views" if views_helper() => Tier::Helper,
            "victory-list" if list_below() => Tier::Below,
            _ if from >= 3 => Tier::Ahead,
            _ => Tier::Helper,
        }
    }

    /// Its thread priority.
    fn priority(self) -> i32 {
        use windows_sys::Win32::System::Threading::{
            THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_HIGHEST, THREAD_PRIORITY_NORMAL,
        };
        match self {
            Tier::Submit => THREAD_PRIORITY_HIGHEST,
            Tier::Helper => THREAD_PRIORITY_ABOVE_NORMAL,
            Tier::Ahead => THREAD_PRIORITY_NORMAL,
            Tier::Below => THREAD_PRIORITY_BELOW_NORMAL,
        }
    }
}

thread_local! {
    /// With [`tiers`]: the priority [`ask`] gave this thread, which
    /// [`Priority::keep`] keeps whatever `VICTORY_HELPER_PRIORITY` says.
    static TIERED: std::cell::Cell<Option<i32>> = const { std::cell::Cell::new(None) };
}

/// Whether the threads the submitting thread waits for run at its priority
/// (`VICTORY_HELPER_PRIORITY=1`; unset: at normal priority, as before): above
/// normal, ahead of the title's threads and of the threads that translate
/// lists. They are the threads that spread its work (`shadow::wide`, the
/// pools of `land`), the one that makes the heaps' records and the one that
/// passes over the heap's views beside the lists. From trustno1's line,
/// commit 80c70b71 (GPL-3.0-or-later, as this), measured there on six cores
/// (i5-12400F, off / on in one run): 8.6 / 9.6 fps. With `VICTORY_FAST_CORES`
/// at its default the wide pool and `victory-land` are raised on the fast
/// cores only; the other pools of `land` may run on any core. Off by default: measured here (RX 9070 XT, i7-14700F; runs stp4 and stp5,
/// the five submitting-thread trims alternating every 3 s in one diagnostics
/// run, the cell's window view) with `VICTORY_WIDE_WAKE` the
/// refreshes in the lists' steps went from 8.9 to 7.2 ms a frame; the frame stayed
/// at 45.7 ms off / 46.2 on (7 pairs, within +-0.5 ms): what the thread saved
/// it stood waiting for the card instead (5.9 -> 7.8 ms a frame).
fn helpers_raised() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_HELPER_PRIORITY") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HELPER_PRIORITY").is_some_and(|v| v == "1"))
}

/// A helper's priority ([`helpers_raised`]). [`Self::keep`] is called before
/// each piece of work; it asks the system only when the switch has changed.
pub(crate) struct Priority {
    applied: bool,
}

impl Priority {
    pub(crate) fn new() -> Self {
        let mut priority = Self { applied: false };
        priority.keep();
        priority
    }

    pub(crate) fn keep(&mut self) {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_NORMAL,
        };
        let on = helpers_raised();
        if self.applied == on {
            return;
        }
        // (With `VICTORY_PRIORITY_TIERS`, the thread's tier either way.)
        let priority = TIERED.get().unwrap_or(if on { THREAD_PRIORITY_ABOVE_NORMAL } else { THREAD_PRIORITY_NORMAL });
        // SAFETY: our own thread.
        unsafe { SetThreadPriority(GetCurrentThread(), priority) };
        self.applied = on;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_wide_pools_cores_are_the_fast_ones_one_by_one_but_the_lanes() {
        let sets: Vec<(u32, u8, u8)> = (0..16).map(|n| (n, 1, n as u8 / 2 * 2)).chain((16..20).map(|n| (n, 0, n as u8))).collect();
        let fast = fast_by_class(&sets);
        let cores = fast_cores(&sets, &fast, &[]);
        assert_eq!(cores.len(), 8);
        assert_eq!(cores[0], [0, 1]);
        assert_eq!(cores[7], [14, 15]);
        let (own, _) = one_core(&sets).unwrap();
        let cores = fast_cores(&sets, &fast, &own);
        assert_eq!(cores.len(), 7);
        assert!(cores.iter().all(|c| !c.contains(&14) && !c.contains(&15)));
    }

    #[test]
    fn the_fast_cores_are_those_of_the_best_class_if_there_is_a_worse_one() {
        assert_eq!(fast_by_class(&[(256, 1, 0), (257, 1, 0), (258, 0, 2)]), [256, 257]);
        assert!(fast_by_class(&[(256, 0, 0), (257, 0, 1)]).is_empty());
        assert!(one_core(&[(256, 1, 0), (257, 1, 0), (258, 0, 2)]).is_none());
        let eight: Vec<(u32, u8, u8)> = (0..16).map(|n| (n, 1, n as u8 / 2 * 2)).chain((16..24).map(|n| (n, 0, n as u8))).collect();
        let (own, others) = one_core(&eight).unwrap();
        assert_eq!((own, others.len()), (vec![14, 15], 22));
        assert!(fast_by_class(&[]).is_empty());
        assert_eq!(slow_by_class(&[(256, 1, 0), (257, 1, 0), (258, 0, 2)]), [258]);
        assert!(slow_by_class(&[(256, 0, 0), (257, 0, 1)]).is_empty());
        assert!(!cpu_sets().is_empty());
        std::thread::spawn(|| keep_on_fast_cores("test")).join().unwrap();
        // This machine's processors are known, and the one running us is one of them.
        assert!(!processors().0.is_empty());
        assert!(now().1.is_some());
    }

    /// The submitting thread above its helpers, they above the threads that
    /// work ahead of the frame, whichever stage they asked with. From
    /// johncitizen/VIctory-NVIDIA b316544ed0's test.
    #[test]
    fn tiers_put_the_submitting_thread_first_and_the_work_ahead_last() {
        assert_eq!(Tier::of("victory-submit", 1), Tier::Submit);
        for (what, from) in [
            ("victory-wide", 2),
            ("victory-land", 2),
            ("victory-relay", 1),
            ("victory-send", 1),
            ("victory-send", 3),
            ("victory-heap-sync", 1),
            ("victory-under", 3),
            ("victory-records", 3),
        ] {
            assert_eq!(Tier::of(what, from), Tier::Helper, "{what}");
        }
        for what in ["victory-list", "victory-views"] {
            assert_eq!(Tier::of(what, 3), Tier::Ahead, "{what}");
        }
        assert!(Tier::Submit.priority() > Tier::Helper.priority());
        assert!(Tier::Helper.priority() > Tier::Ahead.priority());
        assert!(Tier::Ahead.priority() > Tier::Below.priority());
    }

    #[test]
    fn sibling_names_are_listed_with_their_bang() {
        assert!(sibling_names("").is_empty());
        assert_eq!(
            sibling_names(" victory-wide , victory-send! ,"),
            vec![("victory-wide".to_string(), false), ("victory-send".to_string(), true)]
        );
    }

    const MB: u32 = 1 << 20;

    /// `n` sets of one class, two to a core, from id 256.
    fn alike(n: u32) -> Vec<(u32, u8, u8)> {
        (0..n).map(|i| (256 + i, 0, (i / 2) as u8)).collect()
    }

    #[test]
    fn the_largest_cache_is_fast_only_where_the_caches_differ() {
        // Two complexes, one with the stacked cache (9950X3D: 16 sets each).
        let sets = alike(32);
        let l3: Vec<(u32, u32)> = (0..32).map(|i| (256 + i, if i < 16 { 96 * MB } else { 32 * MB })).collect();
        assert_eq!(fast_by_cache(&sets, &l3), (256..272).collect::<Vec<_>>());
        // The stacked cache on the second complex: that one.
        let flipped: Vec<(u32, u32)> = (0..32).map(|i| (256 + i, if i < 16 { 32 * MB } else { 96 * MB })).collect();
        assert_eq!(fast_by_cache(&sets, &flipped), (272..288).collect::<Vec<_>>());
        // Two complexes alike (9950X): nothing.
        let even: Vec<(u32, u32)> = (0..32).map(|i| (256 + i, 32 * MB)).collect();
        assert!(fast_by_cache(&sets, &even).is_empty());
        // One complex (7800X3D, 9800X3D): nothing.
        let one: Vec<(u32, u32)> = (0..16).map(|i| (256 + i, 96 * MB)).collect();
        assert!(fast_by_cache(&alike(16), &one).is_empty());
        // Caches not known: nothing.
        assert!(fast_by_cache(&sets, &[]).is_empty());
        assert!(fast_by_cache(&sets, &l3[..16]).is_empty());
        // A larger cache of under eight sets: nothing.
        let few: Vec<(u32, u32)> = (0..32).map(|i| (256 + i, if i < 4 { 64 * MB } else { 32 * MB })).collect();
        assert!(fast_by_cache(&sets, &few).is_empty());
    }

    #[test]
    fn two_kinds_of_cores_still_go_by_their_class() {
        // Eight fast cores (two sets each) and eight slow ones, the caches
        // told to differ too: the class decides, whatever the caches say.
        let sets: Vec<(u32, u8, u8)> =
            (0..16).map(|n| (n, 1, n as u8 / 2 * 2)).chain((16..24).map(|n| (n, 0, n as u8))).collect();
        assert_eq!(fast_sets(&sets, true), (0..16).collect::<Vec<_>>());
        assert_eq!(fast_sets(&sets, false), (0..16).collect::<Vec<_>>());
    }
}
