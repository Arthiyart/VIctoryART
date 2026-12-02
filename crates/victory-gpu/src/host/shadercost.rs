//! Diagnostics: which of the title's shaders cost the card the most
//! (`VICTORY_SHADER_COST=1`; unset or `0`: off, and nothing is made,
//! recorded or locked beyond the GPU profile's cached flags).
//!
//! It rides on the GPU profile's stamps ([`super::gpuprof`]): the same
//! query heap, read-back buffer and hooks. A host list stamps each time the
//! title's pipeline changes, so a run of consecutive draws or dispatches of
//! one pipeline takes one stamp, and the difference to the next stamp is
//! the card's time for that run (what the card overlaps between runs goes
//! to the later one). Lists are stamped in one frame of
//! `VICTORY_SHADER_COST_EVERY` (default 4; with `VICTORY_GPU_SPLIT` on,
//! every frame).
//!
//! The runs are summed by pipeline, keyed by its shaders (stage and hash:
//! the first 8 bytes of the container's BLAKE3, as the logs and
//! `VICTORY_SHADER_SAVE` name them; pipelines of the same shaders and other
//! state add up), and each ~5 s a table is logged: the 30 pipelines that
//! took longest, with their stages' hashes and the entry names their
//! containers carry, card ms per frame, share of the title's shader time,
//! calls per frame and µs per call; then the 10 shaders that took longest
//! over all their pipelines.
//!
//! `VICTORY_SHADER_COST_OUT=<file>`: the whole table since the start
//! (pipelines, then shaders), rewritten at each line, as tab-separated
//! text; for each shader its translation's entry in the shader cache and,
//! for the 200 that took longest, its translated DXIL (`.dxil`) and its
//! container as the title gave it (`.cdxil`) in the folder `<file
//! stem>-dxil` beside the file, named `<hash>[-mask].<stage>.dxil` as
//! `VICTORY_SHADER_SAVE` names them.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::pipeline::Shader;

/// Seconds between two tables.
const PERIOD: Duration = Duration::from_secs(5);
/// Rows of the logged table.
const TOP: usize = 30;
/// Rows of the logged by-shader table.
const TOP_SHADERS: usize = 10;
/// Shaders whose DXIL the file's folder gets.
const DUMPED: usize = 200;

/// One frame in N is timed (0: off).
pub(crate) fn every() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        parse(
            std::env::var("VICTORY_SHADER_COST").ok().as_deref(),
            std::env::var("VICTORY_SHADER_COST_EVERY").ok().as_deref(),
        )
    })
}

fn parse(on: Option<&str>, every: Option<&str>) -> u64 {
    match on.map(str::trim).and_then(|v| v.parse::<u64>().ok()) {
        None | Some(0) => 0,
        Some(_) => every.and_then(|v| v.trim().parse::<u64>().ok()).filter(|&n| n > 0).unwrap_or(4),
    }
}

#[inline]
pub(crate) fn on() -> bool {
    every() != 0
}

fn out_path() -> Option<&'static Path> {
    static P: OnceLock<Option<PathBuf>> = OnceLock::new();
    P.get_or_init(|| {
        let p = PathBuf::from(std::env::var_os("VICTORY_SHADER_COST_OUT").filter(|v| !v.is_empty())?);
        // Like the caches: never inside the repository.
        let dir = p.parent().filter(|d| !d.as_os_str().is_empty()).map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from("."));
        match victory_core::ensure_outside_repo(&dir) {
            Ok(()) => Some(p),
            Err(e) => {
                tracing::warn!(error = %e, "VICTORY_SHADER_COST_OUT refused: no shader cost file");
                None
            }
        }
    })
    .as_deref()
}

/// One stage of a pipeline, as the table shows it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StageDesc {
    pub(crate) stage: &'static str,
    pub(crate) hash: String,
    /// The pixel shader's sample-mask translation.
    pub(crate) masked: bool,
    /// The entry names its container carries.
    pub(crate) entry: Option<String>,
    /// A compute program's threads in a group.
    pub(crate) threads: Option<[u32; 3]>,
}

impl StageDesc {
    fn id(&self) -> (String, bool) {
        (self.hash.clone(), self.masked)
    }

    fn shown(&self) -> String {
        let mut s = format!("{} {}{}", self.stage, self.hash, if self.masked { " (mask)" } else { "" });
        if let Some(e) = &self.entry {
            s.push(' ');
            s.push_str(e);
        }
        if let Some([x, y, z]) = self.threads {
            s.push_str(&format!(" [{x}x{y}x{z}]"));
        }
        s
    }
}

/// What a pipeline is made of, by the GPU profile's key (its shaders).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PipeDesc {
    pub(crate) stages: Vec<StageDesc>,
    /// Its ray-tracing work, if any (walks, resolves, skinning...).
    pub(crate) rt: Option<&'static str>,
}

/// The sums of one pipeline's runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Sum {
    pub(crate) ticks: u64,
    /// Runs (groups between two stamps).
    pub(crate) runs: u64,
    pub(crate) draws: u64,
    pub(crate) dispatches: u64,
    /// Of those calls, indirect executions (each one call, however many
    /// draws or dispatches it holds).
    pub(crate) indirect: u64,
}

impl Sum {
    fn add(&mut self, o: &Sum) {
        self.ticks += o.ticks;
        self.runs += o.runs;
        self.draws += o.draws;
        self.dispatches += o.dispatches;
        self.indirect += o.indirect;
    }

    fn calls(&self) -> u64 {
        self.draws + self.dispatches
    }
}

/// Sums over some frames.
#[derive(Clone, Debug, Default)]
pub(crate) struct Window {
    pub(crate) pipes: HashMap<String, Sum>,
    /// Ticks of groups that are no title pipeline (our passes, the title's
    /// copies and barriers).
    pub(crate) ours: u64,
    /// Ticks of the brackets around submissions and our lists apart.
    pub(crate) busy: u64,
    /// Frames presented, and of them timed.
    pub(crate) frames: f64,
    pub(crate) timed: f64,
}

impl Window {
    pub(crate) fn add(&mut self, rows: &[(String, Sum)], ours: u64, busy: u64, frames: f64, timed: f64) {
        for (key, s) in rows {
            self.pipes.entry(key.clone()).or_default().add(s);
        }
        self.ours += ours;
        self.busy += busy;
        self.frames += frames;
        self.timed += timed;
    }

    fn merge(&mut self, o: &Window) {
        for (key, s) in &o.pipes {
            self.pipes.entry(key.clone()).or_default().add(s);
        }
        self.ours += o.ours;
        self.busy += o.busy;
        self.frames += o.frames;
        self.timed += o.timed;
    }

    fn title_ticks(&self) -> u64 {
        self.pipes.values().map(|s| s.ticks).sum()
    }
}

/// A pipeline's row: its key and sums, longest first.
fn ranked(w: &Window) -> Vec<(&String, &Sum)> {
    let mut rows: Vec<(&String, &Sum)> = w.pipes.iter().collect();
    rows.sort_by(|a, b| b.1.ticks.cmp(&a.1.ticks).then_with(|| a.0.cmp(b.0)));
    rows
}

/// One shader's sums over all its pipelines.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct ShaderSum {
    pub(crate) desc: Option<StageDesc>,
    pub(crate) sum: Sum,
    pub(crate) pipelines: u64,
}

/// The shaders' sums, longest first: each pipeline's time goes whole to
/// each of its shaders (a vertex and a pixel shader both get the run).
pub(crate) fn by_shader(w: &Window, pipes: &HashMap<String, PipeDesc>) -> Vec<((String, bool), ShaderSum)> {
    let mut m: HashMap<(String, bool), ShaderSum> = HashMap::new();
    for (key, s) in &w.pipes {
        let Some(p) = pipes.get(key) else { continue };
        for st in &p.stages {
            let e = m.entry(st.id()).or_default();
            if e.desc.is_none() {
                e.desc = Some(st.clone());
            }
            e.sum.add(s);
            e.pipelines += 1;
        }
    }
    let mut rows: Vec<_> = m.into_iter().collect();
    rows.sort_by(|a, b| b.1.sum.ticks.cmp(&a.1.sum.ticks).then_with(|| a.0.cmp(&b.0)));
    rows
}

/// The figures of one row, per timed frame.
struct Figures {
    ms: f64,
    pct: f64,
    calls: f64,
    draws: f64,
    dispatches: f64,
    indirect: f64,
    runs: f64,
    /// µs per call (per run if it counted no call).
    us: f64,
}

fn figures(s: &Sum, title: u64, ticks_per_ms: f64, timed: f64) -> Figures {
    let total_ms = s.ticks as f64 / ticks_per_ms;
    let per = |n: u64| if timed > 0.0 { n as f64 / timed } else { 0.0 };
    let n = if s.calls() > 0 { s.calls() } else { s.runs };
    Figures {
        ms: if timed > 0.0 { total_ms / timed } else { 0.0 },
        pct: if title > 0 { 100.0 * s.ticks as f64 / title as f64 } else { 0.0 },
        calls: per(s.calls()),
        draws: per(s.draws),
        dispatches: per(s.dispatches),
        indirect: per(s.indirect),
        runs: per(s.runs),
        us: if n > 0 { 1000.0 * total_ms / n as f64 } else { 0.0 },
    }
}

/// How a pipeline is shown: its stages, or its key if it was not
/// described.
fn shown(key: &str, pipes: &HashMap<String, PipeDesc>) -> String {
    match pipes.get(key) {
        Some(p) if !p.stages.is_empty() => {
            let mut s = p.stages.iter().map(StageDesc::shown).collect::<Vec<_>>().join(" + ");
            if let Some(rt) = p.rt {
                s.push_str(&format!(" ({rt})"));
            }
            s
        }
        _ => key.to_owned(),
    }
}

/// The logged lines for window `w`, `every`: one frame in N timed.
pub(crate) fn report(w: &Window, pipes: &HashMap<String, PipeDesc>, ticks_per_ms: f64, every: u64, secs: f64) -> Vec<String> {
    let title = w.title_ticks();
    let per_ms = |t: u64| if w.timed > 0.0 { t as f64 / ticks_per_ms / w.timed } else { 0.0 };
    let rows = ranked(w);
    let (runs, calls) = rows.iter().fold((0, 0), |(r, c), (_, s)| (r + s.runs, c + s.calls()));
    let per = |n: u64| if w.timed > 0.0 { n as f64 / w.timed } else { 0.0 };
    let mut lines = vec![format!(
        "shader cost (VICTORY_SHADER_COST, 1 frame in {every}; {:.0} of {:.0} frames timed in {secs:.1} s), card ms/frame: \
         title shaders {:.2}, our passes and the title's copies/barriers {:.2}, card busy in brackets {:.2}; \
         {} pipelines, {:.1} runs, {:.1} calls per frame; top {} by card time:",
        w.timed,
        w.frames,
        per_ms(title),
        per_ms(w.ours),
        per_ms(w.busy),
        rows.len(),
        per(runs),
        per(calls),
        TOP.min(rows.len()),
    )];
    for (i, (key, s)) in rows.iter().take(TOP).enumerate() {
        let f = figures(s, title, ticks_per_ms, w.timed);
        lines.push(format!(
            "shader cost #{:02}: {:.2} ms/frame ({:.1}% of title), {:.1} calls/frame ({:.1} draws, {:.1} dispatches, {:.1} indirect) in {:.1} runs, {:.1} us/call | {}",
            i + 1,
            f.ms,
            f.pct,
            f.calls,
            f.draws,
            f.dispatches,
            f.indirect,
            f.runs,
            f.us,
            shown(key, pipes).chars().take(300).collect::<String>(),
        ));
    }
    let shaders = by_shader(w, pipes);
    for (i, (_, s)) in shaders.iter().take(TOP_SHADERS).enumerate() {
        let f = figures(&s.sum, title, ticks_per_ms, w.timed);
        let desc = s.desc.as_ref().map(StageDesc::shown).unwrap_or_default();
        lines.push(format!(
            "shader cost by shader #{:02}: {:.2} ms/frame ({:.1}% of title) in {} pipelines, {:.1} calls/frame, {:.1} us/call | {desc}",
            i + 1,
            f.ms,
            f.pct,
            s.pipelines,
            f.calls,
            f.us,
        ));
    }
    lines
}

/// The file's text: every pipeline and every shader since the start.
/// `paths`: for a shader (hash, masked), its cache entry and DXIL file.
pub(crate) fn table(
    w: &Window,
    pipes: &HashMap<String, PipeDesc>,
    ticks_per_ms: f64,
    every: u64,
    paths: &HashMap<(String, bool), (Option<PathBuf>, Option<PathBuf>)>,
) -> String {
    use std::fmt::Write;
    let title = w.title_ticks();
    let mut t = String::new();
    let _ = writeln!(
        t,
        "# shader cost since the start (VICTORY_SHADER_COST, 1 frame in {every}): {:.0} of {:.0} frames timed; card ms/frame: title shaders {:.3}, ours {:.3}, busy {:.3}",
        w.timed,
        w.frames,
        if w.timed > 0.0 { title as f64 / ticks_per_ms / w.timed } else { 0.0 },
        if w.timed > 0.0 { w.ours as f64 / ticks_per_ms / w.timed } else { 0.0 },
        if w.timed > 0.0 { w.busy as f64 / ticks_per_ms / w.timed } else { 0.0 },
    );
    let _ = writeln!(t, "# pipelines");
    let _ = writeln!(t, "rank\tms_per_frame\tpct_title\tcalls_per_frame\tdraws\tdispatches\tindirect\truns_per_frame\tus_per_call\tstages\tkey");
    for (i, (key, s)) in ranked(w).iter().enumerate() {
        let f = figures(s, title, ticks_per_ms, w.timed);
        let _ = writeln!(
            t,
            "{}\t{:.4}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{}\t{}",
            i + 1,
            f.ms,
            f.pct,
            f.calls,
            f.draws,
            f.dispatches,
            f.indirect,
            f.runs,
            f.us,
            shown(key, pipes).replace('\t', " "),
            key.replace('\t', " "),
        );
    }
    let _ = writeln!(t, "# shaders (a pipeline's time goes whole to each of its shaders)");
    let _ = writeln!(t, "rank\tms_per_frame\tpct_title\tstage\thash\tmasked\tname\tthreads\tpipelines\tcalls_per_frame\tus_per_call\tcache_entry\tdxil_file");
    for (i, (id, s)) in by_shader(w, pipes).iter().enumerate() {
        let f = figures(&s.sum, title, ticks_per_ms, w.timed);
        let Some(d) = &s.desc else { continue };
        let (entry, dxil) = paths.get(id).cloned().unwrap_or_default();
        let show = |p: Option<PathBuf>| p.map(|p| p.display().to_string()).unwrap_or_else(|| "-".to_owned());
        let _ = writeln!(
            t,
            "{}\t{:.4}\t{:.2}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.2}\t{:.2}\t{}\t{}",
            i + 1,
            f.ms,
            f.pct,
            d.stage,
            d.hash,
            d.masked,
            d.entry.as_deref().unwrap_or("-"),
            d.threads.map(|[x, y, z]| format!("{x}x{y}x{z}")).unwrap_or_else(|| "-".to_owned()),
            s.pipelines,
            f.calls,
            f.us,
            show(entry),
            show(dxil),
        );
    }
    t
}

/// The pipelines described, and their shaders (to find their translation).
#[derive(Default)]
struct Registry {
    pipes: HashMap<String, PipeDesc>,
    shaders: HashMap<(String, bool), Arc<Shader>>,
}

fn registry() -> std::sync::MutexGuard<'static, Registry> {
    static R: OnceLock<Mutex<Registry>> = OnceLock::new();
    R.get_or_init(Mutex::default).lock().unwrap_or_else(|e| e.into_inner())
}

/// The GPU profile named host pipeline `p` by `key` (the first time it saw
/// that key).
pub(crate) fn describe(key: &str, p: &crate::pipeline::host::HostPipeline) {
    use crate::pipeline::ray_tracing::{profile_entry, profile_work};
    let stages: Vec<StageDesc> = p
        .stages
        .iter()
        .map(|s| StageDesc {
            stage: s.shader.stage,
            hash: s.shader.hash.clone(),
            masked: s.shader.masked,
            entry: profile_entry(&s.shader),
            threads: s.shader.translated().and_then(|t| t.threads),
        })
        .collect();
    let rt = p.stages.iter().find_map(|s| profile_work(&s.shader));
    let mut r = registry();
    for (s, d) in p.stages.iter().zip(&stages) {
        r.shaders.entry(d.id()).or_insert_with(|| s.shader.clone());
    }
    r.pipes.insert(key.to_owned(), PipeDesc { stages, rt });
}

struct Acc {
    window: Window,
    total: Window,
    last: Instant,
    /// For each shader of the file: its cache entry and DXIL file.
    paths: HashMap<(String, bool), (Option<PathBuf>, Option<PathBuf>)>,
    dumped: HashSet<(String, bool)>,
}

fn acc() -> std::sync::MutexGuard<'static, Option<Acc>> {
    static A: Mutex<Option<Acc>> = Mutex::new(None);
    A.lock().unwrap_or_else(|e| e.into_inner())
}

/// What the GPU profile read since its last line ([`super::gpuprof::line`]):
/// title pipelines' sums by key, the ticks of the other groups and of the
/// brackets, over `frames` frames of which `timed` were timed. Each
/// [`PERIOD`], the table.
pub(crate) fn add(rows: &[(String, Sum)], ours: u64, busy: u64, frames: f64, timed: f64, ticks_per_ms: f64) {
    let (window, total, secs) = {
        let mut guard = acc();
        let a = guard.get_or_insert_with(|| {
            let now = Instant::now();
            Acc {
                window: Window::default(),
                total: Window::default(),
                last: now,
                paths: HashMap::new(),
                dumped: HashSet::new(),
            }
        });
        a.window.add(rows, ours, busy, frames, timed);
        if a.last.elapsed() < PERIOD {
            return;
        }
        let secs = a.last.elapsed().as_secs_f64();
        a.last = Instant::now();
        let window = std::mem::take(&mut a.window);
        a.total.merge(&window);
        let total = if out_path().is_some() { Some(a.total.clone()) } else { None };
        (window, total, secs)
    };
    let pipes = registry().pipes.clone();
    for line in report(&window, &pipes, ticks_per_ms, every(), secs) {
        tracing::info!("{line}");
    }
    if let (Some(total), Some(out)) = (total, out_path()) {
        write_out(out, &total, &pipes, ticks_per_ms);
    }
}

/// The folder of the DXIL files beside `out`.
fn dxil_dir(out: &Path) -> PathBuf {
    let stem = out.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "shader-cost".to_owned());
    out.with_file_name(format!("{stem}-dxil"))
}

fn write_out(out: &Path, total: &Window, pipes: &HashMap<String, PipeDesc>, ticks_per_ms: f64) {
    let shaders = by_shader(total, pipes);
    let dir = dxil_dir(out);
    // The shaders new to the table: their cache entry; the longest, their
    // files (outside the locks: it parses containers and writes files).
    let (known, dumped): (HashSet<(String, bool)>, HashSet<(String, bool)>) = {
        let guard = acc();
        guard.as_ref().map(|a| (a.paths.keys().cloned().collect(), a.dumped.clone())).unwrap_or_default()
    };
    let wanted: Vec<((String, bool), bool)> = shaders
        .iter()
        .enumerate()
        .filter(|(i, (id, _))| !known.contains(id) || (*i < DUMPED && !dumped.contains(id)))
        .map(|(i, (id, _))| (id.clone(), i < DUMPED && !dumped.contains(id)))
        .collect();
    let objects: Vec<(((String, bool), bool), Option<Arc<Shader>>)> = {
        let r = registry();
        wanted.into_iter().map(|w| { let s = r.shaders.get(&w.0).cloned(); (w, s) }).collect()
    };
    let mut found = Vec::new();
    if objects.iter().any(|((_, dump), _)| *dump) {
        let _ = std::fs::create_dir_all(&dir);
    }
    for (((hash, masked), dump), shader) in objects {
        let Some(shader) = shader else { continue };
        let entry = crate::shader_cache::entry_path(shader.container(), masked);
        let mut file = None;
        if dump && let Some(t) = shader.translated() {
            let stem = format!("{hash}{}.{}", if masked { "-mask" } else { "" }, shader.stage);
            let path = dir.join(format!("{stem}.dxil"));
            if std::fs::write(&path, &t.host.dxil).is_ok() {
                let _ = std::fs::write(dir.join(format!("{stem}.cdxil")), shader.container());
                file = Some(path);
            }
        }
        found.push(((hash, masked), entry, file, dump));
    }
    let paths = {
        let mut guard = acc();
        let Some(a) = guard.as_mut() else { return };
        for (id, entry, file, dump) in found {
            let slot = a.paths.entry(id.clone()).or_insert((None, None));
            if entry.is_some() {
                slot.0 = entry;
            }
            if file.is_some() {
                slot.1 = file;
            }
            if dump {
                a.dumped.insert(id);
            }
        }
        a.paths.clone()
    };
    let text = table(total, pipes, ticks_per_ms, every(), &paths);
    let tmp = out.with_extension("tmp");
    if std::fs::write(&tmp, text).is_ok() && std::fs::rename(&tmp, out).is_err() {
        let _ = std::fs::remove_file(out);
        let _ = std::fs::rename(&tmp, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sum(ticks: u64, runs: u64, draws: u64, dispatches: u64) -> Sum {
        Sum { ticks, runs, draws, dispatches, indirect: 0 }
    }

    fn stage(stage: &'static str, hash: &str, entry: &str) -> StageDesc {
        StageDesc { stage, hash: hash.to_owned(), masked: false, entry: Some(entry.to_owned()), threads: None }
    }

    fn pipes() -> HashMap<String, PipeDesc> {
        let mut m = HashMap::new();
        m.insert(
            "cs".to_owned(),
            PipeDesc {
                stages: vec![StageDesc { threads: Some([64, 1, 1]), ..stage("compute", "c1eee35dbc50a9ef", "CS_Particles") }],
                rt: None,
            },
        );
        m.insert(
            "g1".to_owned(),
            PipeDesc { stages: vec![stage("vertex", "00000000000000aa", "VS_Ped"), stage("pixel", "00000000000000bb", "PS_Ped")], rt: None },
        );
        m.insert(
            "g2".to_owned(),
            PipeDesc { stages: vec![stage("vertex", "00000000000000aa", "VS_Ped"), stage("pixel", "00000000000000cc", "PS_Hair")], rt: None },
        );
        m
    }

    #[test]
    fn the_switch_reads_on_and_an_interval() {
        assert_eq!(parse(None, None), 0);
        assert_eq!(parse(Some("0"), Some("2")), 0);
        assert_eq!(parse(Some("1"), None), 4);
        assert_eq!(parse(Some(" 1 "), Some(" 2 ")), 2);
        assert_eq!(parse(Some("1"), Some("0")), 4);
        assert_eq!(parse(Some("1"), Some("x")), 4);
        assert_eq!(parse(Some("yes"), None), 0);
    }

    #[test]
    fn windows_add_up_by_pipeline() {
        let mut w = Window::default();
        w.add(&[("cs".into(), sum(10, 1, 0, 4)), ("g1".into(), sum(5, 2, 7, 0))], 3, 30, 4.0, 1.0);
        w.add(&[("cs".into(), sum(20, 2, 0, 6))], 1, 40, 4.0, 1.0);
        assert_eq!(w.pipes["cs"], sum(30, 3, 0, 10));
        assert_eq!(w.pipes["g1"], sum(5, 2, 7, 0));
        assert_eq!((w.ours, w.busy, w.frames, w.timed), (4, 70, 8.0, 2.0));
        assert_eq!(w.title_ticks(), 35);
        let mut t = Window::default();
        t.merge(&w);
        t.merge(&w);
        assert_eq!(t.pipes["cs"].ticks, 60);
        assert_eq!(t.timed, 4.0);
    }

    #[test]
    fn a_shader_gets_each_of_its_pipelines_time() {
        let mut w = Window::default();
        w.add(&[("g1".into(), sum(10, 1, 5, 0)), ("g2".into(), sum(4, 1, 2, 0)), ("cs".into(), sum(12, 1, 0, 1))], 0, 0, 1.0, 1.0);
        let rows = by_shader(&w, &pipes());
        // The shared vertex shader: 10 + 4 over two pipelines, first.
        assert_eq!(rows[0].0, ("00000000000000aa".to_owned(), false));
        assert_eq!(rows[0].1.sum.ticks, 14);
        assert_eq!(rows[0].1.sum.draws, 7);
        assert_eq!(rows[0].1.pipelines, 2);
        assert_eq!(rows[1].0 .0, "c1eee35dbc50a9ef");
        assert_eq!(rows[2].0 .0, "00000000000000bb");
        assert_eq!(rows[3].0 .0, "00000000000000cc");
        assert_eq!(rows.len(), 4);
    }

    #[test]
    fn the_report_ranks_pipelines_per_timed_frame() {
        let mut w = Window::default();
        // 1 tick = 1 µs; 2 timed frames of 8.
        w.add(&[("g1".into(), sum(2000, 4, 10, 0)), ("cs".into(), sum(6000, 2, 0, 20)), ("??".into(), sum(2000, 2, 0, 0))], 1000, 12000, 8.0, 2.0);
        let lines = report(&w, &pipes(), 1000.0, 4, 5.0);
        assert!(lines[0].contains("2 of 8 frames timed in 5.0 s"), "{}", lines[0]);
        assert!(lines[0].contains("title shaders 5.00, our passes and the title's copies/barriers 0.50, card busy in brackets 6.00"), "{}", lines[0]);
        assert!(lines[0].contains("3 pipelines, 4.0 runs, 15.0 calls per frame; top 3"), "{}", lines[0]);
        // 6 ms over 2 frames, 60% of 10; 20 dispatches: 300 µs each.
        assert!(
            lines[1].starts_with("shader cost #01: 3.00 ms/frame (60.0% of title), 10.0 calls/frame (0.0 draws, 10.0 dispatches, 0.0 indirect) in 1.0 runs, 300.0 us/call | compute c1eee35dbc50a9ef CS_Particles [64x1x1]"),
            "{}",
            lines[1]
        );
        // Ties by key; a pipeline not described shows its key, its time per run.
        assert!(lines[2].starts_with("shader cost #02: 1.00 ms/frame (20.0% of title), 0.0 calls/frame"), "{}", lines[2]);
        assert!(lines[2].ends_with("1000.0 us/call | ??"), "{}", lines[2]);
        assert!(lines[3].ends_with("| vertex 00000000000000aa VS_Ped + pixel 00000000000000bb PS_Ped"), "{}", lines[3]);
        assert!(lines[4].starts_with("shader cost by shader #01: 3.00 ms/frame (60.0% of title) in 1 pipelines"), "{}", lines[4]);
        assert_eq!(lines.len(), 1 + 3 + 3);
    }

    #[test]
    fn the_report_keeps_the_top_rows() {
        let mut w = Window::default();
        let rows: Vec<(String, Sum)> = (0..50u64).map(|i| (format!("p{i:02}"), sum(100 + i, 1, 1, 0))).collect();
        w.add(&rows, 0, 0, 1.0, 1.0);
        let lines = report(&w, &HashMap::new(), 1.0, 1, 1.0);
        assert_eq!(lines.len(), 1 + TOP);
        assert!(lines[1].ends_with("| p49"), "{}", lines[1]);
    }

    #[test]
    fn the_table_lists_pipelines_then_shaders_with_their_files() {
        let mut w = Window::default();
        w.add(&[("cs".into(), sum(3000, 1, 0, 3)), ("g1".into(), sum(1000, 1, 2, 0))], 0, 0, 1.0, 1.0);
        let mut paths = HashMap::new();
        paths.insert(("c1eee35dbc50a9ef".to_owned(), false), (Some(PathBuf::from("cache/ab/cdef")), Some(PathBuf::from("out-dxil/c1eee35dbc50a9ef.compute.dxil"))));
        let t = table(&w, &pipes(), 1000.0, 4, &paths);
        let lines: Vec<&str> = t.lines().collect();
        assert!(lines[0].starts_with("# shader cost since the start (VICTORY_SHADER_COST, 1 frame in 4): 1 of 1 frames timed"), "{}", lines[0]);
        assert_eq!(lines[1], "# pipelines");
        assert!(lines[3].starts_with("1\t3.0000\t75.00\t3.00\t0.00\t3.00\t0.00\t1.00\t1000.00\tcompute c1eee35dbc50a9ef"), "{}", lines[3]);
        assert!(lines[4].starts_with("2\t1.0000\t25.00"), "{}", lines[4]);
        assert!(lines[5].starts_with("# shaders"), "{}", lines[5]);
        let first: Vec<&str> = lines[7].split('\t').collect();
        assert_eq!(first[3..8], ["compute", "c1eee35dbc50a9ef", "false", "CS_Particles", "64x1x1"]);
        assert!(first[11].contains("cdef") && first[12].ends_with(".dxil"), "{}", lines[7]);
        // Shaders without files: dashes.
        assert!(lines[8].ends_with("\t-\t-"), "{}", lines[8]);
        assert_eq!(lines.len(), 7 + 3);
    }

    #[test]
    fn the_dxil_folder_is_beside_the_file() {
        assert_eq!(dxil_dir(Path::new("logs/cost.tsv")), PathBuf::from("logs/cost-dxil"));
    }
}
