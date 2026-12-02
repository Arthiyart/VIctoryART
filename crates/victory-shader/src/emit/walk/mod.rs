//! The title's ray walks, read in the console code: where a program walks
//! the console's ray-tracing structure in software, and what a ray query of
//! the host would have to stand for there (milestone M3a of the native
//! ray-tracing design).
//!
//! - [`report`] is `translate --walk-report`, the census of the walks; it
//!   changes no translation.
//! - With `VICTORY_RT_QUERY` naming a family ([`families`]), the walks of that
//!   family the census finds fit are taken out of the program before it is
//!   translated ([`take_out`], `replace.rs`), each as one instruction the
//!   lowering makes a host ray query of (`query.rs`). Off by default: every
//!   translation is then the same as without this module.

mod cfg;
#[cfg(all(test, windows))]
mod query_tests;
pub mod recognize;
pub(crate) mod replace;

pub use recognize::{ExitKind, Family, Mold, Walk, recognize};

use crate::ir::Program;
use crate::native::{HwStage, NativeProgram};
use crate::structure::Structured;

/// `translate --walk-report`: the report lines of one program, `label`
/// naming it (none for a program without node tests); `st` is its structure,
/// which the exit kind needs.
pub fn report(label: &str, p: &Program, st: Option<&Structured>) -> Vec<String> {
    let mut out = Vec::new();
    for (n, w) in recognize(p, st).iter().enumerate() {
        out.push(w.summary(label, n));
        out.extend(w.lines(label, n));
    }
    out
}

/// The families whose walks are taken out of the programs and made host ray
/// queries: `VICTORY_RT_QUERY`, a list of family names (`a0`, the only one
/// taken out so far; the others are accepted and do nothing yet), or `all`.
/// `a0f` is family A0 with the walks whose query must also give the hit's
/// node fields, hit kind or barycentrics to the code after it (the GI
/// walks, `recognize/fields.rs`): a superset of `a0`, which stays as it was.
/// Off (empty) by default. `VICTORY_RT_MISS=1` wins: nothing is taken out.
/// A program so translated needs the host's structure bound where the
/// title's was (the user-data dword `USER_STRUCTURE`, `shader.rs`). Part of
/// the translation: the shader cache keys on it.
pub fn families() -> &'static [Family] {
    &selection().0
}

/// Whether `VICTORY_RT_QUERY` names `a0f` (or `all`): the walks that need
/// what [`Walk::extended`] lists are taken out too.
pub fn extended() -> bool {
    selection().1
}

fn selection() -> &'static (Vec<Family>, bool) {
    static ON: std::sync::OnceLock<(Vec<Family>, bool)> = std::sync::OnceLock::new();
    ON.get_or_init(|| {
        // This tree: also needs ray tracing asked for ([`rt_asked`]) and the
        // host's own structures (`VICTORY_DXR_NATIVE`): a query without them
        // would read an empty structure, every ray a miss.
        if !rt_asked() || !native_asked() {
            return (Vec::new(), false);
        }
        parse_families(std::env::var("VICTORY_RT_QUERY").ok().as_deref())
    })
}

/// `VICTORY_HW_RT_LIFT=shadows` (off by default): the shadow-ray programs'
/// node tests answered by the host's hardware ray query, a virtual one-node
/// walk (`intersect.rs`, `Lower::lift_query`): the walk's first box test
/// traces the test's own ray through the host's top level for the title's
/// structure (`VICTORY_DXR_NATIVE`) and enters one synthetic triangle where
/// it hit, no child where it missed; the synthetic triangle answers a hit.
/// Where the host has no top level of its own for the structure, the walk is
/// the title's, as without the switch. Needs ray tracing asked for
/// ([`rt_asked`]) and the host's structures (`VICTORY_DXR_NATIVE`), and not
/// `VICTORY_RT_MISS=1`. Part of the translation: the shader cache keys on it.
/// From readmet3xt-lab/foxhound 9280e07e2b and f7c1eb4404 (there behind
/// `VICTORY_HW_RT=1` with the title's builder off; here beside it).
pub fn lift_shadows() -> bool {
    #[cfg(test)]
    if let Some(on) = LIFT_TEST.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        rt_asked()
            && native_asked()
            && !crate::emit::rt_miss()
            && std::env::var("VICTORY_HW_RT_LIFT").is_ok_and(|v| v.trim() == "shadows")
    })
}

#[cfg(test)]
thread_local! {
    /// A test's [`lift_shadows`], for its thread only.
    pub(crate) static LIFT_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_BVH_BUILDER=1`: ray tracing asked for (the launcher's toggle).
/// Every part of the host's own ray tracing (`VICTORY_DXR_NATIVE`,
/// `VICTORY_RT_QUERY`) stays off without it.
pub fn rt_asked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1"))
}

/// `VICTORY_DXR_NATIVE` is `shadow` or `1` (what `victory_gpu::dxr::native`
/// reads).
fn native_asked() -> bool {
    matches!(std::env::var("VICTORY_DXR_NATIVE").as_deref().map(str::trim), Ok("shadow" | "1"))
}

/// `VICTORY_RT_QUERY`'s families, and whether it names `a0f`. Pure, for
/// testing.
fn parse_families(value: Option<&str>) -> (Vec<Family>, bool) {
    let Some(value) = value else {
        return (Vec::new(), false);
    };
    if value.trim().eq_ignore_ascii_case("all") {
        return (vec![Family::A0, Family::AF, Family::AA, Family::B0, Family::BF, Family::BA], true);
    }
    let extended = value.split(',').any(|f| f.trim().eq_ignore_ascii_case("a0f"));
    let mut out: Vec<Family> = value
        .split(',')
        .filter_map(|f| if f.trim().eq_ignore_ascii_case("a0f") { Some(Family::A0) } else { Family::parse(f) })
        .collect();
    out.sort_by_key(|f| f.name());
    out.dedup();
    (out, extended)
}

thread_local! {
    /// See [`with_queries`].
    static QUERIES: std::cell::RefCell<Vec<replace::Query>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The program `p` (a compute program, `native`) with the walks
/// [`families`] names taken out, and the queries that stand for them; `None`
/// when the switch is off or no walk is taken out.
pub(crate) fn take_out(native: &NativeProgram, p: &Program, st: &Structured) -> Option<(Program, Vec<replace::Query>)> {
    let families = families();
    if families.is_empty() || native.stage != HwStage::Cs || crate::emit::rt_miss() {
        return None;
    }
    replace::replace(p, st, families, extended())
}

/// Runs `f` (a translation of a program [`take_out`] made) with the queries
/// that stand for its walks, which the lowering finds by their sites'
/// offsets ([`query_at`]).
pub(crate) fn with_queries<R>(queries: Vec<replace::Query>, f: impl FnOnce() -> R) -> R {
    let was = QUERIES.replace(queries);
    let r = f();
    QUERIES.set(was);
    r
}

/// The query that stands for the walk whose site is at byte `offset` of the
/// program being translated, if one does.
pub(crate) fn query_at(offset: usize) -> Option<replace::Query> {
    QUERIES.with_borrow(|q| q.iter().find(|q| q.offset == offset).cloned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_query_switch_parses_families() {
        assert_eq!(parse_families(None), (vec![], false));
        assert_eq!(parse_families(Some("")), (vec![], false));
        assert_eq!(parse_families(Some("a0")), (vec![Family::A0], false));
        assert_eq!(parse_families(Some("A0, b0,zz")), (vec![Family::A0, Family::B0], false));
        assert_eq!(parse_families(Some("a0f")), (vec![Family::A0], true));
        assert_eq!(parse_families(Some("a0,A0F")), (vec![Family::A0], true));
        let all = parse_families(Some("all"));
        assert_eq!((all.0.len(), all.1), (6, true));
    }
}
