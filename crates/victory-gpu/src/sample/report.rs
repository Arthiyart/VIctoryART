//! The sampler's file, and what `victory samples <file>` prints of it.

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::fmt::Write as _;
use std::io::Write;
use std::path::Path;

/// One sampling: the file `VICTORY_SAMPLE` writes.
///
/// ```text
/// victory-samples 1
/// interval_us <n>
/// window_ms <ms>
/// frames <frames the title began in the window>
/// rounds <rounds of the sampler>
/// dropped <samples left out, the buffer full>
/// module <base hex> <size hex> <path>
/// thread <slot> <id> <samples> <name>
/// stack <slot> <count> <frame hex> <frame hex> ...   (leaf first)
/// ```
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Profile {
    pub interval_us: u64,
    pub window_ms: f64,
    pub frames: u64,
    pub rounds: u64,
    pub dropped: u64,
    pub modules: Vec<ProfileModule>,
    pub threads: Vec<ProfileThread>,
    pub stacks: Vec<ProfileStack>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ProfileModule {
    pub base: u64,
    pub size: u64,
    pub path: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ProfileThread {
    pub id: u32,
    pub name: String,
    pub samples: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ProfileStack {
    /// Its place in [`Profile::threads`].
    pub thread: usize,
    pub count: u64,
    /// Leaf first: the instruction, then return addresses.
    pub frames: Vec<u64>,
}

impl Profile {
    pub fn write(&self, out: &mut impl Write) -> std::io::Result<()> {
        writeln!(out, "victory-samples 1")?;
        writeln!(out, "interval_us {}", self.interval_us)?;
        writeln!(out, "window_ms {:.3}", self.window_ms)?;
        writeln!(out, "frames {}", self.frames)?;
        writeln!(out, "rounds {}", self.rounds)?;
        writeln!(out, "dropped {}", self.dropped)?;
        for m in &self.modules {
            writeln!(out, "module {:x} {:x} {}", m.base, m.size, m.path)?;
        }
        for (slot, t) in self.threads.iter().enumerate() {
            writeln!(out, "thread {slot} {} {} {}", t.id, t.samples, t.name)?;
        }
        for s in &self.stacks {
            write!(out, "stack {} {}", s.thread, s.count)?;
            for f in &s.frames {
                write!(out, " {f:x}")?;
            }
            writeln!(out)?;
        }
        Ok(())
    }

    pub fn parse(text: &str) -> Result<Profile, String> {
        let mut lines = text.lines().enumerate();
        match lines.next() {
            Some((_, l)) if l.trim() == "victory-samples 1" => {}
            _ => return Err("not a VICTORY_SAMPLE file (no `victory-samples 1` line)".into()),
        }
        let mut p = Profile::default();
        for (i, line) in lines {
            let bad = || format!("line {}: cannot read `{}`", i + 1, line.chars().take(80).collect::<String>());
            let (key, rest) = line.split_once(' ').unwrap_or((line, ""));
            let num = |s: &str| s.trim().parse::<u64>().map_err(|_| bad());
            let hex = |s: &str| u64::from_str_radix(s, 16).map_err(|_| bad());
            match key {
                "interval_us" => p.interval_us = num(rest)?,
                "window_ms" => p.window_ms = rest.trim().parse().map_err(|_| bad())?,
                "frames" => p.frames = num(rest)?,
                "rounds" => p.rounds = num(rest)?,
                "dropped" => p.dropped = num(rest)?,
                "module" => {
                    let mut parts = rest.splitn(3, ' ');
                    let base = hex(parts.next().ok_or_else(bad)?)?;
                    let size = hex(parts.next().ok_or_else(bad)?)?;
                    let path = parts.next().unwrap_or("").to_owned();
                    p.modules.push(ProfileModule { base, size, path });
                }
                "thread" => {
                    let mut parts = rest.splitn(4, ' ');
                    let slot = num(parts.next().ok_or_else(bad)?)? as usize;
                    let id = num(parts.next().ok_or_else(bad)?)? as u32;
                    let samples = num(parts.next().ok_or_else(bad)?)?;
                    let name = parts.next().unwrap_or("").to_owned();
                    if slot != p.threads.len() {
                        return Err(bad());
                    }
                    p.threads.push(ProfileThread { id, name, samples });
                }
                "stack" => {
                    let mut parts = rest.split_ascii_whitespace();
                    let thread = num(parts.next().ok_or_else(bad)?)? as usize;
                    let count = num(parts.next().ok_or_else(bad)?)?;
                    let frames = parts.map(hex).collect::<Result<Vec<_>, _>>()?;
                    if thread >= p.threads.len() {
                        return Err(bad());
                    }
                    p.stacks.push(ProfileStack { thread, count, frames });
                }
                "" => {}
                _ => {} // Lines of later versions.
            }
        }
        Ok(p)
    }
}

/// The address to name for frame `depth`: a return address points past its
/// call, which may be the next function's first byte.
fn site(address: u64, depth: usize) -> u64 {
    if depth == 0 { address } else { address.saturating_sub(1) }
}

/// Per thread, the `top` functions by self samples (the leaf frame) and by
/// inclusive samples (any frame, once per sample), named by `name`, with
/// their share of the thread's samples and their milliseconds per frame (or
/// per second when no frame was counted).
pub fn report(profile: &Profile, top: usize, name: &mut dyn FnMut(u64) -> String) -> String {
    let mut out = String::new();
    let per_frame = (profile.frames > 0).then(|| profile.window_ms / profile.frames as f64);
    let _ = writeln!(
        out,
        "window {:.1} s, {} frames{}, every {} us, {} rounds, {} samples dropped",
        profile.window_ms / 1e3,
        profile.frames,
        per_frame.map_or(String::new(), |ms| format!(" ({ms:.2} ms per frame)")),
        profile.interval_us,
        profile.rounds,
        profile.dropped
    );
    let unit = if per_frame.is_some() { "ms/frame" } else { "ms/s" };
    let mut names: HashMap<u64, String> = HashMap::new();
    let mut named = |a: u64| names.entry(a).or_insert_with(|| name(a)).clone();
    for (slot, thread) in profile.threads.iter().enumerate() {
        let stacks: Vec<&ProfileStack> = profile.stacks.iter().filter(|s| s.thread == slot).collect();
        let total: u64 = stacks.iter().map(|s| s.count).sum();
        let _ = writeln!(
            out,
            "\nthread {} \"{}\": {} samples ({:.0}% of rounds), {} with a stack",
            thread.id,
            thread.name,
            thread.samples,
            if profile.rounds > 0 { thread.samples as f64 * 100.0 / profile.rounds as f64 } else { 0.0 },
            total
        );
        if total == 0 {
            continue;
        }
        let mut own: HashMap<String, u64> = HashMap::new();
        let mut inclusive: HashMap<String, u64> = HashMap::new();
        for s in &stacks {
            let Some(&leaf) = s.frames.first() else { continue };
            *own.entry(named(site(leaf, 0))).or_default() += s.count;
            let mut once: HashSet<String> = HashSet::new();
            for (depth, &f) in s.frames.iter().enumerate() {
                let n = named(site(f, depth));
                if once.insert(n.clone()) {
                    *inclusive.entry(n).or_default() += s.count;
                }
            }
        }
        // The thread's whole time over the window, per frame or per second.
        let whole = per_frame.unwrap_or(1000.0);
        for (title, counts) in [("self", own), ("inclusive", inclusive)] {
            let mut rows: Vec<(String, u64)> = counts.into_iter().collect();
            rows.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let _ = writeln!(out, "  {title}:    %  {unit}");
            for (n, c) in rows.into_iter().take(top) {
                let share = c as f64 / total as f64;
                let shown: String = if n.chars().count() > 120 { n.chars().take(117).chain("...".chars()).collect() } else { n };
                let _ = writeln!(out, "  {:6.2} {:7.3}  {shown}", share * 100.0, share * whole);
            }
        }
    }
    out
}

/// Who calls the functions named like `pattern` (a part of the name): per
/// thread whose name holds `thread` (all when empty), the samples whose leaf
/// (or, with `inclusive`, any frame) is such a function, grouped by the chain
/// of up to `depth` distinct callers above it, the `top` chains first. Names
/// of system modules are their nearest exports, so an unexported function
/// shows as a neighbour: its callers say what it really is.
pub fn callers(
    profile: &Profile,
    pattern: &str,
    thread: &str,
    depth: usize,
    inclusive: bool,
    top: usize,
    name: &mut dyn FnMut(u64) -> String,
) -> String {
    let mut out = String::new();
    let per_frame = (profile.frames > 0).then(|| profile.window_ms / profile.frames as f64);
    let whole = per_frame.unwrap_or(1000.0);
    let unit = if per_frame.is_some() { "ms/frame" } else { "ms/s" };
    let mut names: HashMap<u64, String> = HashMap::new();
    let mut named = |a: u64| names.entry(a).or_insert_with(|| name(a)).clone();
    for (slot, t) in profile.threads.iter().enumerate() {
        if !thread.is_empty() && !t.name.contains(thread) {
            continue;
        }
        let total: u64 = profile.stacks.iter().filter(|s| s.thread == slot).map(|s| s.count).sum();
        if total == 0 {
            continue;
        }
        let mut chains: HashMap<String, u64> = HashMap::new();
        let mut matched = 0u64;
        for s in profile.stacks.iter().filter(|s| s.thread == slot) {
            let frames: Vec<String> = s.frames.iter().enumerate().map(|(d, &f)| named(site(f, d))).collect();
            let at = if inclusive {
                frames.iter().position(|n| n.contains(pattern))
            } else {
                frames.first().filter(|n| n.contains(pattern)).map(|_| 0)
            };
            let Some(at) = at else { continue };
            matched += s.count;
            let mut chain: Vec<&str> = vec![frames[at].as_str()];
            for n in &frames[at + 1..] {
                if chain.len() > depth {
                    break;
                }
                if chain.last() != Some(&n.as_str()) {
                    chain.push(n);
                }
            }
            *chains.entry(chain.join("
      <- ")).or_default() += s.count;
        }
        let _ = writeln!(
            out,
            "
thread {} \"{}\": `{pattern}` in {matched} of {total} samples ({:.3} {unit})",
            t.id,
            t.name,
            matched as f64 / total as f64 * whole
        );
        let mut rows: Vec<(String, u64)> = chains.into_iter().collect();
        rows.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for (chain, c) in rows.into_iter().take(top) {
            let _ = writeln!(out, "  {:7.3} {unit}  {chain}", c as f64 / total as f64 * whole);
        }
    }
    out
}

/// [`callers`] of a sampler's file, named as [`analyse`] names them.
pub fn analyse_callers(file: &Path, pattern: &str, thread: &str, depth: usize, inclusive: bool, top: usize) -> Result<String, String> {
    let text = std::fs::read_to_string(file).map_err(|e| format!("{}: {e}", file.display()))?;
    let mut profile = Profile::parse(&text)?;
    profile.modules.sort_by_key(|m| m.base);
    let mut symbols = Symbols::new(&profile.modules);
    Ok(callers(&profile, pattern, thread, depth, inclusive, top, &mut |a| symbols.name(a)))
}

/// Reads a sampler's file and prints its [`report`], the addresses named by
/// the symbol files of the modules (dbghelp, from the system folder).
pub fn analyse(file: &Path, top: usize) -> Result<String, String> {
    let text = std::fs::read_to_string(file).map_err(|e| format!("{}: {e}", file.display()))?;
    let mut profile = Profile::parse(&text)?;
    profile.modules.sort_by_key(|m| m.base);
    let mut symbols = Symbols::new(&profile.modules);
    Ok(report(&profile, top, &mut |a| symbols.name(a)))
}

type Initialize = unsafe extern "system" fn(*mut c_void, *const u16, i32) -> i32;
type Options = unsafe extern "system" fn(u32) -> u32;
type LoadModule = unsafe extern "system" fn(*mut c_void, *mut c_void, *const u16, *const u16, u64, u32, *const c_void, u32) -> u64;
type FromAddress = unsafe extern "system" fn(*mut c_void, u64, *mut u64, *mut c_void) -> i32;
type Cleanup = unsafe extern "system" fn(*mut c_void) -> i32;

struct Dbghelp {
    load_module: LoadModule,
    from_address: FromAddress,
    cleanup: Cleanup,
    /// Not a process: a value of our own, so another user of dbghelp in this
    /// process (the timeline) keeps its session.
    session: *mut c_void,
}

/// Names of a profile's addresses: function names from the symbol files,
/// else `module+0xoffset`.
pub(super) struct Symbols<'a> {
    modules: &'a [ProfileModule],
    help: Option<Dbghelp>,
    loaded: HashSet<u64>,
}

impl<'a> Symbols<'a> {
    pub(super) fn new(modules: &'a [ProfileModule]) -> Symbols<'a> {
        Symbols { modules, help: Self::open(modules), loaded: HashSet::new() }
    }

    fn open(modules: &[ProfileModule]) -> Option<Dbghelp> {
        use windows_sys::Win32::System::Diagnostics::Debug::{
            SYMOPT_DEFERRED_LOADS, SYMOPT_FAIL_CRITICAL_ERRORS, SYMOPT_NO_PROMPTS, SYMOPT_UNDNAME,
        };
        use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExA};
        // Symbol files beside each module, then the user's symbol path.
        let mut dirs: Vec<String> = Vec::new();
        for m in modules {
            if let Some(dir) = Path::new(&m.path).parent().map(|d| d.display().to_string()) {
                if !dir.is_empty() && !dirs.contains(&dir) {
                    dirs.push(dir);
                }
            }
        }
        if let Ok(path) = std::env::var("_NT_SYMBOL_PATH") {
            dirs.push(path);
        }
        let search: Vec<u16> = dirs.join(";").encode_utf16().chain([0]).collect();
        // SAFETY: the system's own library and functions, by their names and
        // signatures.
        unsafe {
            let module = LoadLibraryExA(c"dbghelp.dll".as_ptr().cast(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32);
            if module.is_null() {
                return None;
            }
            let get = |name: &std::ffi::CStr| GetProcAddress(module, name.as_ptr().cast());
            let options: Options = std::mem::transmute(get(c"SymSetOptions")?);
            let initialize: Initialize = std::mem::transmute(get(c"SymInitializeW")?);
            let load_module: LoadModule = std::mem::transmute(get(c"SymLoadModuleExW")?);
            let from_address: FromAddress = std::mem::transmute(get(c"SymFromAddrW")?);
            let cleanup: Cleanup = std::mem::transmute(get(c"SymCleanup")?);
            options(SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS | SYMOPT_FAIL_CRITICAL_ERRORS | SYMOPT_NO_PROMPTS);
            let session = 0x5a3c_0001usize as *mut c_void;
            if initialize(session, search.as_ptr(), 0) == 0 {
                return None;
            }
            Some(Dbghelp { load_module, from_address, cleanup, session })
        }
    }

    pub(super) fn name(&mut self, address: u64) -> String {
        let i = self.modules.partition_point(|m| m.base <= address);
        let Some(m) = i.checked_sub(1).map(|i| &self.modules[i]).filter(|m| address < m.base + m.size) else {
            return format!("{address:#x}");
        };
        let file = m.path.rsplit(['\\', '/']).next().unwrap_or(&m.path);
        let fallback = || format!("{file}+{:#x}", address - m.base);
        let Some(help) = &self.help else {
            return fallback();
        };
        if self.loaded.insert(m.base) {
            let path: Vec<u16> = m.path.encode_utf16().chain([0]).collect();
            // SAFETY: our session; the image is named by path and placed at the
            // base it had in the run.
            unsafe {
                (help.load_module)(
                    help.session,
                    std::ptr::null_mut(),
                    path.as_ptr(),
                    std::ptr::null(),
                    m.base,
                    m.size as u32,
                    std::ptr::null(),
                    0,
                )
            };
        }
        use windows_sys::Win32::System::Diagnostics::Debug::SYMBOL_INFOW;
        const ROOM: usize = 1024;
        // Room for the structure and a name of ROOM characters, 8-aligned.
        let mut buffer = vec![0u64; (size_of::<SYMBOL_INFOW>() + ROOM * 2) / 8 + 1];
        let info = buffer.as_mut_ptr().cast::<SYMBOL_INFOW>();
        let mut offset = 0u64;
        // SAFETY: a buffer of the structure's size and the name's, its size
        // fields set as asked.
        unsafe {
            (*info).SizeOfStruct = size_of::<SYMBOL_INFOW>() as u32;
            (*info).MaxNameLen = ROOM as u32;
            if (help.from_address)(help.session, address, &mut offset, info.cast()) == 0 {
                return fallback();
            }
            let len = ((*info).NameLen as usize).min(ROOM - 1);
            let name = std::slice::from_raw_parts((&raw const (*info).Name).cast::<u16>(), len);
            let name = String::from_utf16_lossy(name);
            // System modules named from their exports alone say which module.
            if (*info).ModBase != 0 && !file.eq_ignore_ascii_case("victory.exe") && !name.contains("::") {
                format!("{}!{name}", file.rsplit_once('.').map_or(file, |(stem, _)| stem))
            } else {
                name
            }
        }
    }
}

impl Drop for Symbols<'_> {
    fn drop(&mut self) {
        if let Some(help) = &self.help {
            // SAFETY: the session opened in `open`.
            unsafe { (help.cleanup)(help.session) };
        }
    }
}
