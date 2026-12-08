//! Origin162 switches (R02, R03, R08) and the final-move rules applied to a finished root.
//!
//! `QUARTZ162_LAZY_TT=1`: transposition-table buckets get their slot array and arena chunk at the
//! first insertion (value-identical, R03).
//! `QUARTZ162_TIE`: unset = engine rule, no report; `last` = engine rule plus a per-rule report in
//! the memory receipt (`origin162`); `prior`, `q`, `hybrid` = the chosen move follows that rule.
//! `QUARTZ162_V3=1`: the Origin161 V2 bundle plus lazy buckets plus `hybrid` (unless
//! `QUARTZ162_TIE` names another rule).
//! Rules (n* = largest root visit count, T = edges with n*):
//!   last   the engine rule: the last edge of T in stored (descending-prior) order;
//!   prior  argmax over T of the prior, then the lowest move id;
//!   q      argmax over T of the mean value w/n, then the prior, then the lowest move id
//!          (an unvisited edge has no value and ranks below every visited one);
//!   hybrid q when n* >= 2, prior when n* <= 1.
//! Every rule keeps the engine's answer where it differs from `last` (an immediate win found at
//! the root, a reinvestment recommendation, or a move outside the materialized edges).
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tie162 {
    Last,
    Prior,
    Q,
    Hybrid,
}

impl Tie162 {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Tie162::Last => "last",
            Tie162::Prior => "prior",
            Tie162::Q => "q",
            Tie162::Hybrid => "hybrid",
        }
    }
}

pub(crate) fn v3_162() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("QUARTZ162_V3").as_deref() == Ok("1"))
}

pub(crate) fn v4_163() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("QUARTZ163_V4").as_deref() == Ok("1"))
}

pub(crate) fn tt_reuse163() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("QUARTZ163_TT_REUSE").as_deref() == Ok("1") || v4_163())
}

pub(crate) fn lazy_prefetch163() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("QUARTZ163_LAZY_PREFETCH").as_deref() == Ok("1") || tt_reuse163())
}

pub(crate) fn lazy_tt162() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("QUARTZ162_LAZY_TT").as_deref() == Ok("1") || v3_162() || tt_reuse163())
}

#[cfg(test)]
fn parse_tt163(lazy_env: bool, v3: bool, pref_env: bool, reuse_env: bool, v4: bool) -> (bool, bool, bool) {
    let reuse = reuse_env || v4;
    let pref = pref_env || reuse;
    let lazy = lazy_env || v3 || reuse;
    (lazy, pref, reuse)
}

fn parse162(value: Option<&str>, v3: bool) -> Result<Option<Tie162>, String> {
    match value {
        None => Ok(if v3 { Some(Tie162::Hybrid) } else { None }),
        Some("last") => Ok(Some(Tie162::Last)),
        Some("prior") => Ok(Some(Tie162::Prior)),
        Some("q") => Ok(Some(Tie162::Q)),
        Some("hybrid") => Ok(Some(Tie162::Hybrid)),
        Some(other) => Err(format!("QUARTZ162_TIE: unknown rule {other:?}")),
    }
}

/// The process's rule; an unknown value is a configuration error reported on first use.
pub(crate) fn tie162() -> Result<Option<Tie162>, String> {
    static MODE: OnceLock<Result<Option<Tie162>, String>> = OnceLock::new();
    MODE.get_or_init(|| parse162(std::env::var("QUARTZ162_TIE").ok().as_deref(), v3_162() || v4_163())).clone()
}

/// One root edge as the rules see it: move id, prior, visits, summed value (root player's view).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Edge162 {
    pub id: usize,
    pub p: f32,
    pub n: u32,
    pub w: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Decision162 {
    pub native: usize,
    pub last: usize,
    pub prior: usize,
    pub q: usize,
    pub hybrid: usize,
    pub top: u32,
    pub tied: usize,
    pub overridden: bool,
}

impl Decision162 {
    /// Index into the edge slice of the move chosen by `rule`.
    pub(crate) fn pick(&self, rule: Tie162) -> usize {
        match rule {
            Tie162::Last => self.last,
            Tie162::Prior => self.prior,
            Tie162::Q => self.q,
            Tie162::Hybrid => self.hybrid,
        }
    }
}

fn prior_better(a: &Edge162, b: &Edge162) -> bool {
    a.p > b.p || (a.p == b.p && a.id < b.id)
}

fn q_of(e: &Edge162) -> Option<f64> {
    (e.n > 0).then(|| e.w / f64::from(e.n))
}

fn q_better(a: &Edge162, b: &Edge162) -> bool {
    match (q_of(a), q_of(b)) {
        (Some(x), Some(y)) if x != y => x > y,
        (Some(_), None) => true,
        (None, Some(_)) => false,
        _ => prior_better(a, b),
    }
}

fn argbest(edges: &[Edge162], tied: &[usize], better: fn(&Edge162, &Edge162) -> bool) -> usize {
    let mut best = tied[0];
    for &i in &tied[1..] {
        if better(&edges[i], &edges[best]) {
            best = i;
        }
    }
    best
}

/// Apply every rule to a finished root. `native` is the index of the engine's answer in `edges`
/// (None when the engine's move is not a materialized edge). None when there is no edge.
pub(crate) fn decide162(edges: &[Edge162], native: Option<usize>) -> Option<Decision162> {
    if edges.is_empty() {
        return None;
    }
    let top = edges.iter().map(|e| e.n).max().unwrap_or(0);
    // Engine rule: max_by_key keeps the last maximal element in iteration order.
    let last = edges.iter().enumerate().max_by_key(|(_, e)| e.n).map(|(i, _)| i).unwrap_or(0);
    let tied: Vec<usize> = (0..edges.len()).filter(|&i| edges[i].n == top).collect();
    let overridden = native != Some(last);
    let native_idx = native.unwrap_or(usize::MAX);
    if overridden {
        return Some(Decision162 { native: native_idx, last, prior: native_idx, q: native_idx, hybrid: native_idx,
                                  top, tied: tied.len(), overridden });
    }
    let prior = argbest(edges, &tied, prior_better);
    let q = argbest(edges, &tied, q_better);
    let hybrid = if top >= 2 { q } else { prior };
    Some(Decision162 { native: native_idx, last, prior, q, hybrid, top, tied: tied.len(), overridden })
}

#[cfg(test)]
mod tests162 {
    use super::*;

    fn e(id: usize, p: f32, n: u32, q: f64) -> Edge162 {
        Edge162 { id, p, n, w: q * f64::from(n) }
    }

    #[test]
    fn unique_top_is_the_engine_answer_for_every_rule() {
        let edges = [e(5, 0.5, 10, 0.1), e(3, 0.3, 4, 0.4), e(9, 0.2, 2, -0.2)];
        let d = decide162(&edges, Some(0)).unwrap();
        assert_eq!((d.last, d.prior, d.q, d.hybrid, d.top, d.tied, d.overridden), (0, 0, 0, 0, 10, 1, false));
    }

    #[test]
    fn multi_visit_tie_goes_to_value_under_q_and_hybrid() {
        let edges = [e(5, 0.5, 6, 0.1), e(3, 0.3, 6, 0.4), e(9, 0.2, 6, -0.2)];
        let d = decide162(&edges, Some(2)).unwrap();
        assert_eq!(d.last, 2);
        assert_eq!(d.prior, 0);
        assert_eq!(d.q, 1);
        assert_eq!(d.hybrid, 1);
        assert_eq!((d.top, d.tied), (6, 3));
    }

    #[test]
    fn equal_values_fall_to_prior_then_id() {
        let edges = [e(7, 0.25, 3, 0.5), e(2, 0.25, 3, 0.5), e(1, 0.5, 1, 0.9)];
        let d = decide162(&edges, Some(1)).unwrap();
        assert_eq!(d.last, 1);
        assert_eq!(d.q, 1, "equal Q and equal prior: lowest id");
        assert_eq!(d.prior, 1);
    }

    #[test]
    fn one_visit_fan_out_goes_to_prior_under_hybrid() {
        let edges = [e(4, 0.4, 1, -0.6), e(8, 0.35, 1, -0.1), e(6, 0.25, 1, -0.3)];
        let d = decide162(&edges, Some(2)).unwrap();
        assert_eq!(d.last, 2, "engine: lowest prior among tied");
        assert_eq!(d.prior, 0);
        assert_eq!(d.q, 1);
        assert_eq!(d.hybrid, 0);
    }

    #[test]
    fn zero_visits_answer_the_prior_argmax() {
        let edges = [e(4, 0.6, 0, 0.0), e(8, 0.3, 0, 0.0), e(6, 0.1, 0, 0.0)];
        let d = decide162(&edges, Some(2)).unwrap();
        assert_eq!(d.last, 2);
        assert_eq!((d.prior, d.q, d.hybrid), (0, 0, 0));
    }

    #[test]
    fn only_edges_at_the_top_count_compete() {
        let edges = [e(4, 0.6, 1, -0.9), e(8, 0.3, 1, -0.8), e(6, 0.1, 0, 0.0)];
        let d = decide162(&edges, Some(1)).unwrap();
        assert_eq!((d.top, d.tied), (1, 2));
        assert_eq!(d.q, 1, "the unvisited edge is not tied and cannot win");
        assert!(q_better(&edges[1], &edges[2]), "a visited edge ranks above an unvisited one");
    }

    #[test]
    fn engine_override_is_kept_by_every_rule() {
        let edges = [e(4, 0.6, 3, 0.1), e(8, 0.3, 3, 0.2), e(6, 0.1, 1, 1.0)];
        let d = decide162(&edges, Some(2)).unwrap();
        assert!(d.overridden);
        assert_eq!((d.prior, d.q, d.hybrid), (2, 2, 2));
        let missing = decide162(&edges, None).unwrap();
        assert!(missing.overridden);
        assert_eq!(missing.native, usize::MAX);
    }

    #[test]
    fn parser_accepts_the_contract_values_only() {
        assert_eq!(parse162(None, false), Ok(None));
        assert_eq!(parse162(None, true), Ok(Some(Tie162::Hybrid)));
        assert_eq!(parse162(Some("prior"), true), Ok(Some(Tie162::Prior)));
        assert_eq!(parse162(Some("last"), false), Ok(Some(Tie162::Last)));
        assert!(parse162(Some("Prior"), false).is_err());
        assert!(parse162(Some(""), false).is_err());
    }

    #[test]
    fn tie162_v4_flags_parse_and_rollback() {
        assert_eq!(parse_tt163(false, false, false, false, false), (false, false, false));
        assert_eq!(parse_tt163(true, false, false, false, false), (true, false, false));
        assert_eq!(parse_tt163(true, false, true, false, false), (true, true, false));
        assert_eq!(parse_tt163(false, false, false, true, false), (true, true, true));
        assert_eq!(parse_tt163(false, false, false, false, true), (true, true, true));
        assert_eq!(parse_tt163(false, true, false, false, false), (true, false, false));
    }
}
