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
    Eb,
}

impl Tie162 {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Tie162::Last => "last",
            Tie162::Prior => "prior",
            Tie162::Q => "q",
            Tie162::Hybrid => "hybrid",
            Tie162::Eb => "eb",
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

pub(crate) fn v5_164() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("QUARTZ164_V5").as_deref() == Ok("1"))
}

pub(crate) fn v5_eb_165() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("QUARTZ165_V5_EB").as_deref() == Ok("1"))
}

pub(crate) fn prod_173() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("QUARTZ173_PROD").as_deref() == Ok("1"))
}

#[allow(clippy::too_many_arguments)]
fn parse_tristate_tt(
    lazy_env: Option<&str>,
    v3: bool,
    pref_env: Option<&str>,
    reuse_env: Option<&str>,
    v4: bool,
    v5: bool,
    v5_eb: bool,
    prod173: bool,
) -> (bool, bool, bool) {
    let reuse = match reuse_env {
        Some("0") => false,
        Some("1") => true,
        _ => v4 || v5 || v5_eb || prod173,
    };
    let pref = match pref_env {
        Some("0") => false,
        Some("1") => true,
        _ => reuse,
    };
    let lazy = match lazy_env {
        Some("0") => false,
        Some("1") => true,
        _ => v3 || reuse,
    };
    (lazy, pref, reuse)
}

pub(crate) fn tt_reuse163() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_tristate_tt(
            std::env::var("QUARTZ162_LAZY_TT").ok().as_deref(),
            v3_162(),
            std::env::var("QUARTZ163_LAZY_PREFETCH").ok().as_deref(),
            std::env::var("QUARTZ163_TT_REUSE").ok().as_deref(),
            v4_163(),
            v5_164(),
            v5_eb_165(),
            prod_173(),
        )
        .2
    })
}

pub(crate) fn lazy_prefetch163() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_tristate_tt(
            std::env::var("QUARTZ162_LAZY_TT").ok().as_deref(),
            v3_162(),
            std::env::var("QUARTZ163_LAZY_PREFETCH").ok().as_deref(),
            std::env::var("QUARTZ163_TT_REUSE").ok().as_deref(),
            v4_163(),
            v5_164(),
            v5_eb_165(),
            prod_173(),
        )
        .1
    })
}

pub(crate) fn lazy_tt162() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_tristate_tt(
            std::env::var("QUARTZ162_LAZY_TT").ok().as_deref(),
            v3_162(),
            std::env::var("QUARTZ163_LAZY_PREFETCH").ok().as_deref(),
            std::env::var("QUARTZ163_TT_REUSE").ok().as_deref(),
            v4_163(),
            v5_164(),
            v5_eb_165(),
            prod_173(),
        )
        .0
    })
}

#[cfg(test)]
fn parse_tt163(lazy_env: bool, v3: bool, pref_env: bool, reuse_env: bool, v4: bool) -> (bool, bool, bool) {
    parse_tristate_tt(
        lazy_env.then_some("1"),
        v3,
        pref_env.then_some("1"),
        reuse_env.then_some("1"),
        v4,
        false,
        false,
        false,
    )
}

fn parse162(value: Option<&str>, bundle_hybrid: bool, bundle_eb: bool) -> Result<Option<Tie162>, String> {
    match value {
        None => Ok(if bundle_eb {
            Some(Tie162::Eb)
        } else if bundle_hybrid {
            Some(Tie162::Hybrid)
        } else {
            None
        }),
        Some("last") => Ok(Some(Tie162::Last)),
        Some("prior") => Ok(Some(Tie162::Prior)),
        Some("q") => Ok(Some(Tie162::Q)),
        Some("hybrid") => Ok(Some(Tie162::Hybrid)),
        Some("eb") => Ok(Some(Tie162::Eb)),
        Some(other) => Err(format!("QUARTZ162_TIE: unknown rule {other:?}")),
    }
}

/// The process's rule; an unknown value is a configuration error reported on first use.
pub(crate) fn tie162() -> Result<Option<Tie162>, String> {
    static MODE: OnceLock<Result<Option<Tie162>, String>> = OnceLock::new();
    MODE.get_or_init(|| {
        parse162(
            std::env::var("QUARTZ162_TIE").ok().as_deref(),
            v3_162() || v4_163() || v5_164(),
            v5_eb_165() || prod_173(),
        )
    })
    .clone()
}

pub(crate) fn eb_report164() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("QUARTZ164_EB_REPORT").as_deref() == Ok("1"))
}

/// Origin164 R04 universal precision-weighted Empirical-Bayes constants (frozen on cal 0..127).
const KAPPA0_164: f64 = 1.0;
const CPRIOR_164: f64 = 0.02;
const EPS_P_164: f64 = 1e-6;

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
    pub eb: usize,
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
            Tie162::Eb => self.eb,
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

fn pick_eb164(edges: &[Edge162], tied: &[usize], top: u32, prior: usize) -> usize {
    if top <= 1 {
        return prior;
    }
    let mut sum_q = 0.0f64;
    let mut cnt_q = 0usize;
    for &i in tied {
        if let Some(q) = q_of(&edges[i]) {
            sum_q += q;
            cnt_q += 1;
        }
    }
    let q_bar = if cnt_q > 0 { sum_q / (cnt_q as f64) } else { 0.0 };
    let nm1 = f64::from(top - 1);
    let alpha = nm1 / (nm1 + KAPPA0_164);
    let score_of = |e: &Edge162| -> f64 {
        let qv = q_of(e).unwrap_or(-1e9);
        let lp = f64::from(e.p).max(EPS_P_164).ln();
        alpha * qv + (1.0 - alpha) * (q_bar + CPRIOR_164 * lp)
    };
    let mut best = tied[0];
    let mut best_s = score_of(&edges[best]);
    for &i in &tied[1..] {
        let s = score_of(&edges[i]);
        if s > best_s || (s == best_s && prior_better(&edges[i], &edges[best])) {
            best = i;
            best_s = s;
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
                                  eb: native_idx, top, tied: tied.len(), overridden });
    }
    let prior = argbest(edges, &tied, prior_better);
    let q = argbest(edges, &tied, q_better);
    let hybrid = if top >= 2 { q } else { prior };
    let eb = pick_eb164(edges, &tied, top, prior);
    Some(Decision162 { native: native_idx, last, prior, q, hybrid, eb, top, tied: tied.len(), overridden })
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
        assert_eq!(parse162(None, false, false), Ok(None));
        assert_eq!(parse162(None, true, false), Ok(Some(Tie162::Hybrid)));
        assert_eq!(parse162(None, false, true), Ok(Some(Tie162::Eb)));
        assert_eq!(parse162(Some("prior"), true, true), Ok(Some(Tie162::Prior)));
        assert_eq!(parse162(Some("hybrid"), false, true), Ok(Some(Tie162::Hybrid)));
        assert_eq!(parse162(Some("last"), false, false), Ok(Some(Tie162::Last)));
        assert!(parse162(Some("Prior"), false, false).is_err());
        assert!(parse162(Some(""), false, false).is_err());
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

    #[test]
    fn tie164_tristate_rollback_overrides_v4_and_v5() {
        // Explicit QUARTZ163_TT_REUSE="0" must disable reuse, prefetch, and lazy even under V4, V5, V5_EB, or PROD173.
        assert_eq!(parse_tristate_tt(None, false, None, Some("0"), true, false, false, false), (false, false, false));
        assert_eq!(parse_tristate_tt(None, false, None, Some("0"), false, true, false, false), (false, false, false));
        assert_eq!(parse_tristate_tt(None, false, None, Some("0"), false, false, true, false), (false, false, false));
        assert_eq!(parse_tristate_tt(None, false, None, Some("0"), false, false, false, true), (false, false, false));
        assert_eq!(parse_tristate_tt(None, false, None, None, false, true, false, false), (true, true, true));
        assert_eq!(parse_tristate_tt(None, false, None, None, false, false, true, false), (true, true, true));
        assert_eq!(parse_tristate_tt(None, false, None, None, false, false, false, true), (true, true, true));
        assert_eq!(parse_tristate_tt(Some("1"), false, None, Some("0"), true, false, false, false), (true, false, false));
    }

    #[test]
    fn tie165_v5_eb_defaults_and_overrides() {
        assert_eq!(parse_tristate_tt(None, false, None, None, false, false, true, false), (true, true, true));
        assert_eq!(parse_tristate_tt(None, false, None, Some("0"), false, false, true, false), (false, false, false));
        assert_eq!(parse162(None, false, true), Ok(Some(Tie162::Eb)));
        assert_eq!(parse162(Some("hybrid"), false, true), Ok(Some(Tie162::Hybrid)));
        assert_eq!(parse162(Some("last"), false, true), Ok(Some(Tie162::Last)));
    }

    #[test]
    fn tie173_prod_defaults_and_rollback() {
        assert_eq!(parse_tristate_tt(None, false, None, None, false, false, false, true), (true, true, true));
        assert_eq!(parse_tristate_tt(None, false, None, Some("0"), false, false, false, true), (false, false, false));
        assert_eq!(parse162(None, false, true), Ok(Some(Tie162::Eb)));
    }

    #[test]
    fn tie164_eb_precision_arbitration_and_invariants() {
        // At n* <= 1, eb equals prior identically.
        let one = [e(4, 0.4, 1, -0.6), e(8, 0.35, 1, 0.9)];
        let d1 = decide162(&one, Some(1)).unwrap();
        assert_eq!(d1.eb, d1.prior);
        assert_eq!(d1.eb, 0);

        // At n* = 2, tiny Q noise (0.005) does not overturn a 10x stronger prior (threshold ~0.046).
        let noisy = [e(1, 0.50, 2, 0.100), e(2, 0.05, 2, 0.105)];
        let dn = decide162(&noisy, Some(1)).unwrap();
        assert_eq!(dn.hybrid, 1);
        assert_eq!(dn.eb, 0);

        // At n* = 2, clear tactical Q advantage (0.20 > 0.046) wins under eb just like hybrid.
        let clear = [e(1, 0.50, 2, 0.10), e(2, 0.05, 2, 0.30)];
        let dc = decide162(&clear, Some(1)).unwrap();
        assert_eq!(dc.hybrid, 1);
        assert_eq!(dc.eb, 1);

        // Native overrides are conserved by eb.
        let ov = [e(4, 0.6, 3, 0.1), e(8, 0.3, 3, 0.2), e(6, 0.1, 1, 1.0)];
        let dov = decide162(&ov, Some(2)).unwrap();
        assert!(dov.overridden);
        assert_eq!(dov.eb, 2);
        assert_eq!(parse162(Some("eb"), false, false), Ok(Some(Tie162::Eb)));
    }
}
