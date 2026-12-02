//! Counts of a module's instructions by kind (a diagnostic): what a
//! translated program costs before the driver's compiler sees it.
//!
//! `VICTORY_SHADER_CENSUS` (any value) turns the counting on; the counts of
//! the module a thread wrote last are read with [`take`]. The `translate`
//! command writes them as a table (see `apps/victory/src/translate.rs`).

use super::{Cast, Module, Op, Tag, Term, V};
use std::cell::RefCell;

/// The kinds, in the order of [`Census::counts`].
pub const KINDS: [&str; 31] = [
    "total",
    "arith",
    "math_call",
    "bitcast",
    "cast",
    "select",
    "guard_select",
    "phi",
    "extract",
    "buffer_load",
    "cbuffer_load",
    "texture_read",
    "lds_load",
    "buffer_store",
    "lds_store",
    "atomic",
    "handle",
    "annotate",
    "dimensions",
    "barrier",
    "wave_op",
    "io_other",
    "gep",
    "clamp",
    "loop_counter",
    "blocks",
    // Patterns the translation adds (counted where they stand, not per run):
    // loads from the directory of title memory, waterfall loops the
    // translation makes, handles taken from the heap with a per-lane index
    // (the host compiler loops over the lanes' descriptors for each), loop
    // back edges, and the instructions inside loops.
    "directory",
    "waterfall",
    "nonuniform_handle",
    "back_edge",
    "loop_insts",
];

/// Instruction counts of one written module, by [`KINDS`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Census {
    pub counts: [u32; KINDS.len()],
    /// With `VICTORY_CENSUS_DETAIL` set too: counts of finer kinds, by name
    /// (`call:<dx.op name>#<opcode>`, `sel:<what makes the condition>`,
    /// `bin:<operation>`, `cast:<cast>`, and `legacy:<form>`: the legacy
    /// products the lowering wrote, by form, as written before the clean-up).
    pub detail: std::collections::BTreeMap<String, u32>,
}

/// Whether the finer kinds are counted (`VICTORY_CENSUS_DETAIL` set).
fn detail_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CENSUS_DETAIL").is_some())
}

thread_local! {
    /// The modules this thread wrote since the last [`take`]: the length and
    /// a hash of each one's bitcode, with its counts (a program may be
    /// emitted in several forms before one is kept).
    static WRITTEN: RefCell<Vec<(usize, u64, Census)>> = const { RefCell::new(Vec::new()) };
    // From trustno1-coder/VIctory-NVIDIA 788fe236f
    /// Under tests, the live `dx.op.barrier` modes of each module written on this thread.
    #[cfg(test)]
    static BARRIERS: RefCell<Vec<(usize, u64, Vec<u32>)>> = const { RefCell::new(Vec::new()) };
    /// Under tests, the counts of each module written on this thread, counted or not.
    #[cfg(test)]
    static COUNTED: RefCell<Vec<(usize, u64, Census)>> = const { RefCell::new(Vec::new()) };
    /// Under tests, counting on for this thread whatever `VICTORY_SHADER_CENSUS` says.
    #[cfg(test)]
    pub(crate) static TEST_ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// Whether modules are counted (`VICTORY_SHADER_CENSUS` set).
pub fn enabled() -> bool {
    #[cfg(test)]
    if TEST_ON.get() {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHADER_CENSUS").is_some())
}

/// The counts of the module whose bitcode the container `dxil` holds, if
/// this thread wrote it since the last call (which forgets the others).
pub fn take(dxil: &[u8]) -> Option<Census> {
    let written = WRITTEN.with(|l| std::mem::take(&mut *l.borrow_mut()));
    let at = dxil.windows(4).position(|w| w == b"BC\xC0\xDE")?;
    written
        .into_iter()
        .rev()
        .find(|(len, hash, _)| dxil.get(at..at + len).is_some_and(|b| fnv(b) == *hash))
        .map(|w| w.2)
}

/// Counts `m`, whose written form is `bitcode`, and keeps the result for
/// [`take`].
pub(crate) fn note(m: &Module, bitcode: &[u8]) {
    #[cfg(test)]
    BARRIERS.with(|l| {
        let mut b = l.borrow_mut();
        if b.len() >= 32 {
            b.drain(..16);
        }
        b.push((bitcode.len(), fnv(bitcode), m.barrier_modes()));
    });
    #[cfg(test)]
    COUNTED.with(|l| {
        let mut c = l.borrow_mut();
        if c.len() >= 32 {
            c.drain(..16);
        }
        c.push((bitcode.len(), fnv(bitcode), m.census()));
    });
    if !enabled() {
        return;
    }
    let c = m.census();
    WRITTEN.with(|l| l.borrow_mut().push((bitcode.len(), fnv(bitcode), c)));
}

/// The integer `mode` arguments of every live `dx.op.barrier` call in the module whose
/// bitcode `dxil` holds, in reachable block order.
#[cfg(test)]
pub(crate) fn barrier_modes(dxil: &[u8]) -> Option<Vec<u32>> {
    let at = dxil.windows(4).position(|w| w == b"BC\xC0\xDE")?;
    BARRIERS.with(|l| {
        l.borrow()
            .iter()
            .rev()
            .find(|(len, hash, _)| dxil.get(at..at + *len).is_some_and(|b| fnv(b) == *hash))
            .map(|w| w.2.clone())
    })
}

/// The counts of the module whose bitcode the container `dxil` holds, written on this
/// thread (under tests, whether or not `VICTORY_SHADER_CENSUS` is set).
#[cfg(test)]
pub(crate) fn counts_of(dxil: &[u8]) -> Option<Census> {
    let at = dxil.windows(4).position(|w| w == b"BC\xC0\xDE")?;
    COUNTED.with(|l| {
        l.borrow()
            .iter()
            .rev()
            .find(|(len, hash, _)| dxil.get(at..at + *len).is_some_and(|b| fnv(b) == *hash))
            .map(|w| w.2.clone())
    })
}

fn kind(name: &str) -> usize {
    let n = name.strip_prefix("dx.op.").unwrap_or(name);
    let n = n.split('.').next().unwrap_or(n);
    let k = |s: &str| KINDS.iter().position(|k| *k == s).expect("kind");
    match n {
        "unary" | "binary" | "tertiary" | "unaryBits" | "legacyF16ToF32" | "legacyF32ToF16"
        | "isSpecialFloat" | "dot2" | "dot3" | "dot4" | "quaternary" => k("math_call"),
        "bufferLoad" | "rawBufferLoad" => k("buffer_load"),
        "cbufferLoadLegacy" | "cbufferLoad" => k("cbuffer_load"),
        "bufferStore" | "rawBufferStore" | "textureStore" => k("buffer_store"),
        "atomicBinOp" | "atomicCompareExchange" => k("atomic"),
        "createHandle" | "createHandleFromBinding" | "createHandleFromHeap" => k("handle"),
        "annotateHandle" => k("annotate"),
        "getDimensions" => k("dimensions"),
        "barrier" => k("barrier"),
        _ if n.starts_with("wave") || n.starts_with("quad") => k("wave_op"),
        _ if n.starts_with("textureLoad")
            || n.starts_with("sample")
            || n.starts_with("textureGather")
            || n.starts_with("calculateLOD") =>
        {
            k("texture_read")
        }
        _ => k("io_other"),
    }
}

impl Module {
    /// The instructions [`Module::write`] writes, by kind.
    pub(crate) fn census(&self) -> Census {
        let k = |s: &str| KINDS.iter().position(|k| *k == s).expect("kind");
        let call_kind: Vec<usize> = self.funcs.iter().map(|f| kind(&f.name)).collect();
        let live = self.live();
        // The blocks `write` lays out: those reached from the entry.
        let mut seen = vec![false; self.blocks.len()];
        let mut stack = vec![0usize];
        if !self.blocks.is_empty() {
            seen[0] = true;
        }
        while let Some(b) = stack.pop() {
            for &s in super::successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        let mut c = Census::default();
        let (in_loop, back_edges) = self.loop_blocks(&seen);
        c.counts[k("back_edge")] = back_edges;
        for (b, blk) in self.blocks.iter().enumerate() {
            if !seen[b] {
                continue;
            }
            c.counts[k("blocks")] += 1;
            let _: Option<Term> = blk.term;
            for &i in blk
                .phis
                .iter()
                .filter(|&&i| live[i as usize])
                .chain(&blk.body)
            {
                c.counts[0] += 1;
                let at = match &self.insts[i as usize].op {
                    Op::Bin(..) | Op::Cmp(..) => k("arith"),
                    Op::Cast(Cast::Bitcast, _) => k("bitcast"),
                    Op::Cast(..) => k("cast"),
                    Op::Select(..) => k("select"),
                    Op::Extract(..) => k("extract"),
                    Op::Phi(_) => k("phi"),
                    Op::Gep(..) | Op::Alloca(..) => k("gep"),
                    Op::Load(_) => k("lds_load"),
                    Op::Store(..) => k("lds_store"),
                    Op::AtomicRmw(..) | Op::CmpXchg(..) => k("atomic"),
                    Op::Call(f, args) => {
                        if self.funcs[*f as usize].name == "dx.op.createHandleFromHeap"
                            && args.get(3).is_some_and(|&a| self.int_value(a).is_some_and(|n| n != 0))
                        {
                            c.counts[k("nonuniform_handle")] += 1;
                        }
                        call_kind[*f as usize]
                    }
                };
                if in_loop[b] {
                    c.counts[k("loop_insts")] += 1;
                }
                c.counts[at] += 1;
                if detail_enabled() {
                    let key = self.detail_key(i);
                    if in_loop[b] {
                        *c.detail.entry(format!("loop.{key}")).or_default() += 1;
                    }
                    *c.detail.entry(key).or_default() += 1;
                }
                match self.tags.get(&i) {
                    Some(Tag::Guard) => c.counts[k("guard_select")] += 1,
                    Some(Tag::Clamp) => c.counts[k("clamp")] += 1,
                    Some(Tag::Counter) => c.counts[k("loop_counter")] += 1,
                    Some(Tag::Directory) => c.counts[k("directory")] += 1,
                    Some(Tag::Waterfall) => c.counts[k("waterfall")] += 1,
                    None => {}
                }
                let _ = V::Inst(i);
            }
        }
        // The legacy products by the form written (`VICTORY_CENSUS_DETAIL`):
        // how many kept the exact zero test, and how many became plain.
        #[cfg(test)]
        let forms = detail_enabled() || TEST_ON.get();
        #[cfg(not(test))]
        let forms = detail_enabled();
        if forms {
            for (form, n) in &self.legacy {
                *c.detail.entry(format!("legacy:{form}")).or_default() += n;
            }
        }
        c
    }

    /// The finer kind of instruction `i` ([`Census::detail`]).
    fn detail_key(&self, i: u32) -> String {
        let call = |f: u32, args: &[V]| {
            let name = self.funcs[f as usize].name.strip_prefix("dx.op.").unwrap_or(&self.funcs[f as usize].name);
            match args.first().and_then(|&a| self.int_value(a)) {
                Some(op) => format!("{name}#{op}"),
                None => name.to_owned(),
            }
        };
        let cond = |v: V| match v {
            V::Inst(j) => match &self.insts[j as usize].op {
                Op::Cmp(p, ..) => format!("cmp{p}"),
                Op::Call(f, args) => call(*f, args),
                Op::Bin(b, ..) => format!("{b:?}"),
                Op::Phi(_) => "phi".to_owned(),
                Op::Select(..) => "select".to_owned(),
                Op::Extract(..) => "extract".to_owned(),
                _ => "other".to_owned(),
            },
            V::Const(_) => "const".to_owned(),
            _ => "arg".to_owned(),
        };
        match &self.insts[i as usize].op {
            Op::Call(f, args) => format!("call:{}", call(*f, args)),
            Op::Select(c, ..) => format!("sel:{}", cond(*c)),
            Op::Bin(b, ..) => format!("bin:{b:?}"),
            Op::Cmp(p, ..) => format!("cmp:{p}"),
            Op::Cast(k, _) => format!("cast:{k:?}"),
            Op::Phi(_) => "phi".to_owned(),
            Op::Extract(..) => "extract".to_owned(),
            _ => "other".to_owned(),
        }
    }

    /// Which reached blocks lie in a loop (the natural loop of a back edge a
    /// depth-first walk from the entry finds), and how many back edges.
    fn loop_blocks(&self, seen: &[bool]) -> (Vec<bool>, u32) {
        let n = self.blocks.len();
        let mut in_loop = vec![false; n];
        if n == 0 {
            return (in_loop, 0);
        }
        // 0 not reached yet, 1 on the walk's path, 2 done.
        let mut state = vec![0u8; n];
        let mut back = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        state[0] = 1;
        while let Some(top) = stack.last_mut() {
            let (b, next) = *top;
            let succ = super::successors(self.blocks[b].term);
            if next < succ.len() {
                top.1 += 1;
                let s = succ[next];
                match state[s] {
                    0 => {
                        state[s] = 1;
                        stack.push((s, 0));
                    }
                    1 => back.push((b, s)),
                    _ => {}
                }
            } else {
                state[b] = 2;
                stack.pop();
            }
        }
        let mut preds = vec![Vec::new(); n];
        for b in (0..n).filter(|&b| seen[b]) {
            for &s in super::successors(self.blocks[b].term).iter() {
                preds[s].push(b);
            }
        }
        for &(latch, head) in &back {
            let mut body = vec![false; n];
            body[head] = true;
            let mut work = vec![latch];
            while let Some(b) = work.pop() {
                if body[b] {
                    continue;
                }
                body[b] = true;
                work.extend(preds[b].iter().copied().filter(|&p| !body[p]));
            }
            for (l, x) in in_loop.iter_mut().zip(body) {
                *l |= x;
            }
        }
        (in_loop, back.len() as u32)
    }

    #[cfg(test)]
    fn barrier_modes(&self) -> Vec<u32> {
        let mut seen = vec![false; self.blocks.len()];
        let mut stack = vec![0usize];
        if !self.blocks.is_empty() {
            seen[0] = true;
        }
        while let Some(b) = stack.pop() {
            for &s in super::successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        let mut modes = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !seen[b] {
                continue;
            }
            for &i in &blk.body {
                if let Op::Call(f, args) = &self.insts[i as usize].op
                    && self.funcs[*f as usize].name == "dx.op.barrier"
                    && let Some(&V::Const(c)) = args.get(1)
                    && let super::Const::Int(mode) = self.consts[c as usize].1
                {
                    modes.push(mode as u32);
                }
            }
        }
        modes
    }
}
