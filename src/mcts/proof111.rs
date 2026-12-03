//! Origin111: exact bounded forcing-sequence computation on free 7x7 k4.
//! Not an exhaustive solver, not a learned posterior. Unknown falls through to NN.
use crate::game::GameState;
use crate::games::Gomoku;
use std::sync::LazyLock;

const BOARD: u64 = (1u64 << 49) - 1;
const CAP: u64 = 4;

static WINDOWS: LazyLock<[u64; 88]> = LazyLock::new(|| {
    let mut windows = [0; 88];
    let mut n = 0;
    for r in 0..7i32 {
        for c in 0..7i32 {
            for (dr, dc) in [(0, 1), (1, 0), (1, 1), (1, -1)] {
                if !(0..7).contains(&(r + 3 * dr)) || !(0..7).contains(&(c + 3 * dc)) {
                    continue;
                }
                let mut mask = 0;
                for i in 0..4 {
                    mask |= 1u64 << ((r + i * dr) * 7 + c + i * dc);
                }
                windows[n] = mask;
                n += 1;
            }
        }
    }
    assert_eq!(n, 88);
    windows
});

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Receipt {
    pub value: Option<f32>,
    pub profiles: u64,
    pub candidates: u64,
    pub screened: u64,
    pub probes: u64,
    pub delta_checks: u64,
    pub pressure_rejects: u64,
    pub triple_checks: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    /// Full-window scans plus active window enumerations; not CPU cycles.
    pub window_visits: u64,
    pub shared_children: u64,
}

struct Profile {
    empty: u64,
    own: u64,
    opp: u64,
    adj: [u64; 49],
    opp_adj: [u64; 49],
    triples: [u64; 88],
    n_triples: usize,
    triple_ids: u128,
}

#[inline]
fn pop(mask: &mut u64) -> usize {
    let i = mask.trailing_zeros() as usize;
    *mask &= *mask - 1;
    i
}

fn profile(a: u64, b: u64, pairs: bool, triples: bool, opp_pairs: bool) -> Profile {
    debug_assert_eq!(a & b, 0);
    let empty = BOARD & !(a | b);
    let mut p = Profile {
        empty,
        own: 0,
        opp: 0,
        adj: [0; 49],
        opp_adj: [0; 49],
        triples: [0; 88],
        n_triples: 0,
        triple_ids: 0,
    };
    for (i, &w) in WINDOWS.iter().enumerate() {
        let e = w & empty;
        match e.count_ones() {
            1 => {
                if w & b == 0 {
                    p.own |= e;
                }
                if w & a == 0 {
                    p.opp |= e;
                }
            }
            2 => {
                if pairs && w & b == 0 {
                    let mut z = e;
                    let i = pop(&mut z);
                    let j = pop(&mut z);
                    p.adj[i] |= 1 << j;
                    p.adj[j] |= 1 << i;
                }
                if opp_pairs && w & a == 0 {
                    let mut z = e;
                    let i = pop(&mut z);
                    let j = pop(&mut z);
                    p.opp_adj[i] |= 1 << j;
                    p.opp_adj[j] |= 1 << i;
                }
            }
            3 if triples && w & b == 0 => {
                p.triples[p.n_triples] = e;
                p.n_triples += 1;
                p.triple_ids |= 1u128 << i;
            }
            _ => {}
        }
    }
    p
}

// Each bit identifies one geometric window, not an already deduplicated threat.
static INCIDENCE: LazyLock<[u128; 49]> = LazyLock::new(|| {
    let mut out = [0u128; 49];
    for (i, &w) in WINDOWS.iter().enumerate() {
        let mut e = w;
        while e != 0 {
            out[pop(&mut e)] |= 1u128 << i;
        }
    }
    out
});
fn pop128(x: &mut u128) -> usize {
    let i = x.trailing_zeros() as usize;
    *x &= *x - 1;
    i
}
type Classes = [[u128; 5]; 2];
fn classify(a: u64, b: u64) -> Classes {
    let mut c = [[0u128; 5]; 2];
    let e = BOARD & !(a | b);
    for (i, &w) in WINDOWS.iter().enumerate() {
        let j = (w & e).count_ones() as usize;
        if w & b == 0 {
            c[0][j] |= 1u128 << i;
        }
        if w & a == 0 {
            c[1][j] |= 1u128 << i;
        }
    }
    c
}
fn child_classes(c: &Classes, m: usize) -> Classes {
    let i = INCIDENCE[m];
    let mut out = [[0u128; 5]; 2];
    for j in 0..5 {
        out[0][j] = c[1][j] & !i;
        out[1][j] = (c[0][j] & !i) | if j < 4 { c[0][j + 1] & i } else { 0 };
    }
    out
}
fn materialize(c: &Classes, a: u64, b: u64) -> (Profile, u64) {
    let e = BOARD & !(a | b);
    let mut p = Profile {
        empty: e,
        own: 0,
        opp: 0,
        adj: [0; 49],
        opp_adj: [0; 49],
        triples: [0; 88],
        n_triples: 0,
        triple_ids: c[0][3],
    };
    let mut work = 0;
    for side in 0..2 {
        let mut w = c[side][1];
        while w != 0 {
            let mask = WINDOWS[pop128(&mut w)] & e;
            if side == 0 {
                p.own |= mask;
            } else {
                p.opp |= mask;
            }
            work += 1;
        }
        let mut w = c[side][2];
        while w != 0 {
            let mut mask = WINDOWS[pop128(&mut w)] & e;
            let i = pop(&mut mask);
            let j = pop(&mut mask);
            let adj = if side == 0 {
                &mut p.adj
            } else {
                &mut p.opp_adj
            };
            adj[i] |= 1 << j;
            adj[j] |= 1 << i;
            work += 1;
        }
    }
    let mut w = p.triple_ids;
    while w != 0 {
        p.triples[p.n_triples] = WINDOWS[pop128(&mut w)] & e;
        p.n_triples += 1;
        work += 1;
    }
    (p, work)
}
/// Local immutable parent classification, one per expansion batch.
pub struct SiblingProfile {
    a: u64,
    b: u64,
    classes: Classes,
}
impl SiblingProfile {
    pub fn new<G: GameState>(s: &G) -> Option<Self> {
        let g = (s as &dyn std::any::Any).downcast_ref::<Gomoku>()?;
        if g.is_terminal() {
            return None;
        }
        let (a, b) = g.proof111_masks()?;
        Some(Self {
            a,
            b,
            classes: classify(a, b),
        })
    }
    pub fn evaluate_child(&self, m: usize, mode: u32) -> Receipt {
        assert!(mode == 9 || mode == 10);
        let mb = 1u64 << m;
        debug_assert_eq!((self.a | self.b) & mb, 0);
        let (a, b) = (self.b, self.a | mb);
        let (p, work) = materialize(&child_classes(&self.classes, m), a, b);
        prove_profile(a, b, mode, 49, p, work, true)
    }
}
#[inline]
fn allowed(p: &Profile) -> u64 {
    if p.opp == 0 {
        p.empty
    } else {
        p.opp
    }
}

fn shallow(p: &Profile, forks: bool) -> Option<f32> {
    if p.own != 0 {
        return Some(1.);
    }
    if p.opp.count_ones() >= 2 {
        return Some(-1.);
    }
    if forks {
        let mut ms = allowed(p);
        while ms != 0 {
            if p.adj[pop(&mut ms)].count_ones() >= 2 {
                return Some(1.);
            }
        }
    }
    None
}

/// Upper-bound potential, zero iff neither residual fork nor new pair window
/// can supply a fork. Positive is merely an ordering feature. Duplicate
/// new windows inflate this bound but not the actual threat degree.
fn score(p: &Profile, m: usize, r: u64) -> u16 {
    let bit = 1u64 << m;
    let removed = bit | r;
    let mut rest = p.empty & !removed;
    let mut s = 0u16;
    while rest != 0 {
        if (p.adj[pop(&mut rest)] & !removed).count_ones() >= 2 {
            s += 1;
        }
    }
    for &t in &p.triples[..p.n_triples] {
        if t & bit != 0 && t & r == 0 {
            s += 2;
        }
    }
    s
}

/// Exact continuation after an eligible own single-threat move m and reply r.
/// The new mover win set is empty. Opponent pressure comes from old pairs,
/// and new own edges arise only from old triples containing m, not r.
fn delta_win(p: &Profile, m: usize, r: u64, out: &mut Receipt) -> bool {
    out.delta_checks += 1;
    let mb = 1u64 << m;
    let remain = p.empty & !(mb | r);
    let pressure = p.opp_adj[r.trailing_zeros() as usize] & !mb;
    if pressure.count_ones() >= 2 {
        out.pressure_rejects += 1;
        return false;
    }
    let allowed = if pressure != 0 { pressure } else { remain };
    let mut xs = allowed;
    while xs != 0 {
        if (p.adj[pop(&mut xs)] & remain).count_ones() >= 2 {
            return true;
        }
    }
    let mut added = [0u64; 49];
    for &t in &p.triples[..p.n_triples] {
        out.triple_checks += 1;
        if t & mb == 0 || t & r != 0 {
            continue;
        }
        let mut e = t & !mb;
        let i = pop(&mut e);
        let j = pop(&mut e);
        for (x, y) in [(i, j), (j, i)] {
            if allowed & (1u64 << x) != 0 {
                added[x] |= 1u64 << y;
                if ((p.adj[x] & remain) | added[x]).count_ones() >= 2 {
                    return true;
                }
            }
        }
    }
    false
}

/// Sparse continuation: vertex deletion cannot create a fork, and only
/// triple windows incident to m can add an edge.
fn delta_sparse(p: &Profile, m: usize, r: u64, forks: u64, out: &mut Receipt) -> bool {
    out.delta_checks += 1;
    let mb = 1u64 << m;
    let remain = p.empty & !(mb | r);
    let pressure = p.opp_adj[r.trailing_zeros() as usize] & !mb;
    if pressure.count_ones() >= 2 {
        out.pressure_rejects += 1;
        return false;
    }
    let allowed = if pressure != 0 { pressure } else { remain };
    let mut xs = allowed & forks;
    while xs != 0 {
        if (p.adj[pop(&mut xs)] & remain).count_ones() >= 2 {
            return true;
        }
    }
    let mut ts = p.triple_ids & INCIDENCE[m];
    let mut added = [0u64; 49];
    while ts != 0 {
        out.triple_checks += 1;
        let t = WINDOWS[pop128(&mut ts)] & p.empty;
        if t & r != 0 {
            continue;
        }
        let mut e = t & !mb;
        let i = pop(&mut e);
        let j = pop(&mut e);
        for (x, y) in [(i, j), (j, i)] {
            if allowed & (1u64 << x) != 0 {
                added[x] |= 1u64 << y;
                if ((p.adj[x] & remain) | added[x]).count_ones() >= 2 {
                    return true;
                }
            }
        }
    }
    false
}
/// modes 1=F2, 2=F3, 3=F5 lexical, 4=M5 screened/ranked,
/// 5=D5 cap4 exact delta, 6=E5 full forcing candidates, 7=R5 cached E5.
fn prove(a: u64, b: u64, mode: u32, cap: u64) -> Receipt {
    assert!((1..=6).contains(&mode) || mode == 8);
    let p = profile(a, b, mode >= 2, mode >= 4, mode >= 5);
    prove_profile(a, b, mode, cap, p, 88, false)
}
fn prove_profile(
    a: u64,
    b: u64,
    mode: u32,
    cap: u64,
    p: Profile,
    work: u64,
    shared: bool,
) -> Receipt {
    let mut out = Receipt {
        value: shallow(&p, mode >= 2),
        profiles: 1,
        window_visits: work,
        shared_children: u64::from(shared),
        ..Receipt::default()
    };
    if out.value.is_some() || mode <= 2 {
        return out;
    }
    // Unique block; if even that reply permits an opponent 3-ply win,
    // every initial legal move loses. Mandatory check shared by F5/M5.
    if p.opp != 0 {
        out.profiles += 1;
        out.window_visits += 88;
        if shallow(&profile(b, a | p.opp, true, false, false), true) == Some(1.) {
            out.value = Some(-1.);
            return out;
        }
    }
    // All candidates are exactly one-threat moves which avert the existing
    // opponent threat. The other reply branches lose immediately.
    let mut ms = allowed(&p);
    let mut cs = [(0usize, 0u64, 0u16); 49];
    let mut n = 0;
    while ms != 0 {
        let m = pop(&mut ms);
        let r = p.adj[m];
        if r.count_ones() != 1 {
            continue;
        }
        out.candidates += 1;
        let priority = if mode == 4 { score(&p, m, r) } else { 1 };
        if priority == 0 {
            out.screened += 1;
            continue;
        }
        cs[n] = (m, r, priority);
        n += 1;
    }
    if mode == 4 {
        cs[..n].sort_unstable_by(|x, y| y.2.cmp(&x.2).then(x.0.cmp(&y.0)));
    }
    let sparse = mode == 8 || mode == 10;
    let forks = if sparse && n > 0 {
        p.adj.iter().enumerate().fold(0u64, |z, (i, v)| {
            z | if v.count_ones() >= 2 { 1 << i } else { 0 }
        })
    } else {
        0
    };
    for &(m, r, _) in cs[..n].iter().take(cap as usize) {
        let success = if sparse {
            delta_sparse(&p, m, r, forks, &mut out)
        } else if mode >= 5 {
            delta_win(&p, m, r, &mut out)
        } else {
            out.probes += 1;
            out.profiles += 1;
            out.window_visits += 88;
            shallow(&profile(a | (1 << m), b | r, true, false, false), true) == Some(1.)
        };
        if success {
            out.value = Some(1.);
            break;
        }
    }
    out
}

/// Origin117 local exact proof. A query is one terminal/E5 oracle call;
/// budget exhaustion and partial AND-nodes never imply a solved value.
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct LocalProofWork117 {
    pub queries: u32,
    pub cache_hits121: u32,
    pub cache_misses121: u32,
    pub table_nodes124: u64,
    pub table_checks124: u32,
    pub classification_window_visits: u64,
    pub forced_skips: u64,
    pub ordering_candidates: u64,
    pub terminal_window_visits: u64,
    pub e5_window_visits: u64,
    pub delta_checks: u64,
    pub triple_checks: u64,
}
fn local_leaf117(a: u64, b: u64, cap: u32, w: &mut LocalProofWork117) -> Option<Option<i8>> {
    if w.queries >= cap {
        return None;
    }
    w.queries += 1;
    for &x in WINDOWS.iter() {
        w.terminal_window_visits += 1;
        if a & x == x {
            return Some(Some(1));
        }
        if b & x == x {
            return Some(Some(-1));
        }
    }
    if a | b == BOARD {
        return Some(Some(0));
    }
    let r = prove(a, b, 8, 49);
    w.e5_window_visits += r.window_visits;
    w.delta_checks += r.delta_checks;
    w.triple_checks += r.triple_checks;
    Some(r.value.map(|x| x as i8))
}
fn local_node117(a: u64, b: u64, depth: u8, cap: u32, w: &mut LocalProofWork117) -> Option<i8> {
    let v = local_leaf117(a, b, cap, w)?;
    if v.is_some() || depth == 0 {
        return v;
    }
    let mut rem = BOARD & !(a | b);
    let mut unknown = 0u64;
    let mut best = -1i8;
    while rem != 0 {
        let m = 1u64 << pop(&mut rem);
        match local_leaf117(b, a | m, cap, w)? {
            Some(-1) => return Some(1),
            Some(v) => best = best.max(-v),
            None => unknown |= m,
        }
    }
    if unknown == 0 {
        return Some(best);
    }
    if depth == 1 {
        return None;
    }
    let mut unresolved = false;
    while unknown != 0 {
        if w.queries >= cap {
            return None;
        }
        let m = 1u64 << pop(&mut unknown);
        match local_node117(b, a | m, depth - 1, cap, w) {
            Some(-1) => return Some(1),
            Some(v) => best = best.max(-v),
            None => unresolved = true,
        }
    }
    if unresolved {
        None
    } else {
        Some(best)
    }
}
pub(crate) fn local_proof117(
    a: u64,
    b: u64,
    depth: u8,
    cap: u32,
) -> (Option<i8>, LocalProofWork117) {
    debug_assert_eq!(a & b, 0);
    let mut w = LocalProofWork117::default();
    let v = local_node117(a, b, depth, cap, &mut w);
    (v, w)
}

// Origin118: the exact same leaf predicate, with incremental window classes.
fn goal_leaf118(
    a: u64,
    b: u64,
    c: &Classes,
    cap: u32,
    w: &mut LocalProofWork117,
) -> Option<Option<i8>> {
    if w.queries >= cap {
        return None;
    }
    w.queries += 1;
    if c[0][0] != 0 {
        return Some(Some(1));
    }
    if c[1][0] != 0 {
        return Some(Some(-1));
    }
    if a | b == BOARD {
        return Some(Some(0));
    }
    let (p, n) = materialize(c, a, b);
    let r = prove_profile(a, b, 8, 49, p, n, true);
    w.e5_window_visits += r.window_visits;
    w.delta_checks += r.delta_checks;
    w.triple_checks += r.triple_checks;
    Some(r.value.map(|v| v as i8))
}
// The incoming state is already queried and UNKNOWN; do not buy it twice.
fn goal_expand118(
    a: u64,
    b: u64,
    c: &Classes,
    g: i8,
    depth: u8,
    cap: u32,
    w: &mut LocalProofWork117,
) -> bool {
    if depth == 0 || w.queries >= cap {
        return false;
    }
    let e = BOARD & !(a | b);
    let mut ids = c[1][1];
    let mut opp = 0u64;
    while ids != 0 {
        opp |= WINDOWS[pop128(&mut ids)] & e;
    }
    debug_assert_eq!(c[0][1], 0);
    debug_assert!(opp.count_ones() <= 1);
    let mut mask = if opp != 0 {
        w.forced_skips += u64::from(e.count_ones() - 1);
        opp
    } else {
        e
    };
    let mut order = [(0usize, 0u32, 0u32); 49];
    let mut n = 0;
    while mask != 0 {
        let m = pop(&mut mask);
        let i = INCIDENCE[m];
        order[n] = (m, (c[0][2] & i).count_ones(), (c[0][3] & i).count_ones());
        n += 1;
    }
    w.ordering_candidates += n as u64;
    order[..n].sort_unstable_by(|x, y| y.1.cmp(&x.1).then(y.2.cmp(&x.2)).then(x.0.cmp(&y.0)));
    let mut unknown = [0usize; 49];
    let mut u = 0;
    for &(m, _, _) in &order[..n] {
        let cc = child_classes(c, m);
        let v = match goal_leaf118(b, a | (1 << m), &cc, cap, w) {
            Some(v) => v,
            None => return false,
        };
        match v {
            Some(-1) if g == 1 => return true,
            Some(x) if g == -1 && x != 1 => return false,
            None => {
                unknown[u] = m;
                u += 1;
            }
            _ => {}
        }
    }
    if u == 0 {
        return g == -1;
    }
    if depth == 1 {
        return false;
    }
    for &m in &unknown[..u] {
        let cc = child_classes(c, m);
        let yes = goal_expand118(b, a | (1 << m), &cc, -g, depth - 1, cap, w);
        if g == 1 && yes {
            return true;
        }
        if g == -1 && !yes {
            return false;
        }
    }
    g == -1
}
pub(crate) fn local_goal118(
    a: u64,
    b: u64,
    goal: i8,
    depth: u8,
    cap: u32,
) -> (Option<i8>, LocalProofWork117) {
    assert!(goal == 1 || goal == -1);
    debug_assert_eq!(a & b, 0);
    let mut w = LocalProofWork117::default();
    if cap == 0 {
        return (None, w);
    }
    let c = classify(a, b);
    w.classification_window_visits = 88;
    let yes = match goal_leaf118(a, b, &c, cap, &mut w) {
        Some(Some(v)) => v == goal,
        Some(None) => goal_expand118(a, b, &c, goal, depth, cap, &mut w),
        None => false,
    };
    (if yes { Some(goal) } else { None }, w)
}

// Origin119: a bounded, resumable exact interval frontier. No TT mutation.
// Nodes are path identities (not a deduplicated transposition graph).
#[derive(Clone, Debug, PartialEq, Eq)]
struct Node119 {
    a: u64,
    b: u64,
    c: Classes,
    depth: u8,
    lo: i8,
    hi: i8,
    queried: bool,
    order: Vec<usize>,
    children: Vec<usize>,
}
impl Node119 {
    fn new(a: u64, b: u64, c: Classes, depth: u8) -> Self {
        Self {
            a,
            b,
            c,
            depth,
            lo: -1,
            hi: 1,
            queried: false,
            order: Vec::new(),
            children: Vec::new(),
        }
    }
}
// Frozen exact ordered-mask leaf procedure. Per-root request, shared across
// branch trees; a cached UNKNOWN is a value, not a missing key.
pub(crate) type Memo121 =
    std::rc::Rc<std::cell::RefCell<std::collections::HashMap<(u64, u64), Option<i8>>>>;
pub(crate) type ProofIndex134 =
    std::rc::Rc<std::collections::HashMap<(u64, u64), (Option<i8>, u8)>>;
pub(crate) struct Frontier119 {
    nodes: Vec<Node119>,
    pub work: LocalProofWork117,
    cache121: Option<Memo121>,
    index134: Option<ProofIndex134>,
}
impl Frontier119 {
    pub fn new(a: u64, b: u64, depth: u8) -> Self {
        debug_assert_eq!(a & b, 0);
        let mut work = LocalProofWork117::default();
        work.classification_window_visits = 88;
        Self {
            nodes: vec![Node119::new(a, b, classify(a, b), depth)],
            work,
            cache121: None,
            index134: None,
        }
    }
    pub fn with_cache121(a: u64, b: u64, depth: u8, memo: Memo121) -> Self {
        let mut s = Self::new(a, b, depth);
        s.cache121 = Some(memo);
        s
    }
    pub fn with_index134(a: u64, b: u64, depth: u8, index: ProofIndex134) -> Self {
        let mut s = Self::with_cache121(a, b, depth, Default::default());
        s.index134 = Some(index);
        s
    }
    pub fn bounds(&self) -> [i8; 2] {
        [self.nodes[0].lo, self.nodes[0].hi]
    }
    pub fn root_bounds(&self) -> [i8; 2] {
        let [l, u] = self.bounds();
        [-u, -l]
    }
    fn query(&mut self, i: usize, cap: u32) {
        let t = &mut self.nodes[i];
        assert!(!t.queried && self.work.queries < cap);
        t.queried = true;
        let v = if let Some(cache) = &self.cache121 {
            let key = (t.a, t.b);
            let hit = self
                .index134
                .as_ref()
                .and_then(|c| c.get(&key).map(|v| v.0))
                .or_else(|| cache.borrow().get(&key).copied());
            if let Some(v) = hit {
                self.work.queries += 1;
                self.work.cache_hits121 += 1;
                v
            } else {
                let v = goal_leaf118(t.a, t.b, &t.c, cap, &mut self.work).expect("admitted query");
                self.work.cache_misses121 += 1;
                cache.borrow_mut().insert(key, v);
                v
            }
        } else {
            goal_leaf118(t.a, t.b, &t.c, cap, &mut self.work).expect("admitted query")
        };
        if let Some(v) = v {
            t.lo = v;
            t.hi = v;
            return;
        }
        if t.depth == 0 {
            return;
        }
        let e = BOARD & !(t.a | t.b);
        let mut ids = t.c[1][1];
        let mut opp = 0;
        while ids != 0 {
            opp |= WINDOWS[pop128(&mut ids)] & e;
        }
        debug_assert_eq!(t.c[0][1], 0);
        debug_assert!(opp.count_ones() <= 1);
        let mut mask = if opp != 0 {
            self.work.forced_skips += u64::from(e.count_ones() - 1);
            opp
        } else {
            e
        };
        let mut order = [(0usize, 0u32, 0u32); 49];
        let mut n = 0;
        while mask != 0 {
            let m = pop(&mut mask);
            let x = INCIDENCE[m];
            order[n] = (
                m,
                (t.c[0][2] & x).count_ones(),
                (t.c[0][3] & x).count_ones(),
            );
            n += 1;
        }
        self.work.ordering_candidates += n as u64;
        order[..n].sort_unstable_by(|x, y| y.1.cmp(&x.1).then(y.2.cmp(&x.2)).then(x.0.cmp(&y.0)));
        t.order.extend(order[..n].iter().map(|x| x.0));
    }
    fn refresh(&mut self, i: usize) {
        let t = &self.nodes[i];
        if t.order.is_empty() {
            return;
        }
        let mut lo = -1i8;
        let mut hi = if t.children.len() < t.order.len() {
            1
        } else {
            -1
        };
        for &j in &t.children {
            let c = &self.nodes[j];
            lo = lo.max(-c.hi);
            hi = hi.max(-c.lo);
        }
        assert!(t.lo <= lo && lo <= hi && hi <= t.hi);
        self.nodes[i].lo = lo;
        self.nodes[i].hi = hi;
    }
    fn step(&mut self, i: usize, g: i8, cap: u32) -> bool {
        let t = &self.nodes[i];
        if t.lo == t.hi || (g != 0 && (g < t.lo || g > t.hi)) {
            return false;
        }
        if !t.queried {
            self.query(i, cap);
            return true;
        }
        if t.children.len() < t.order.len() {
            let m = t.order[t.children.len()];
            let c = Node119::new(t.b, t.a | (1 << m), child_classes(&t.c, m), t.depth - 1);
            let j = self.nodes.len();
            self.nodes.push(c);
            self.nodes[i].children.push(j);
            self.query(j, cap);
            self.refresh(i);
            return true;
        }
        for k in 0..self.nodes[i].children.len() {
            let j = self.nodes[i].children[k];
            if self.step(j, -g, cap) {
                self.refresh(i);
                return true;
            }
        }
        false
    }
    pub fn run(&mut self, g: i8, budget: u32) -> u32 {
        assert!((-1..=1).contains(&g));
        let before = self.work.queries;
        let cap = before.checked_add(budget).unwrap();
        while self.work.queries < cap {
            if !self.step(0, g, cap) {
                break;
            }
        }
        assert!(self.work.queries <= cap);
        debug_assert!(self.work.queries == 0 || self.nodes.len() == self.work.queries as usize);
        self.work.queries - before
    }
}

// Origin120: separate constructive +1 and -1 obligations.
// These counts concern abstract exposed leaves, not measured future effort.
pub(crate) const INF120: u32 = 1_000_000;
impl Frontier119 {
    fn work_table120(&self) -> Vec<[u32; 2]> {
        let mut w = vec![[INF120; 2]; self.nodes.len()];
        for i in (0..self.nodes.len()).rev() {
            let t = &self.nodes[i];
            w[i] = if t.lo == t.hi {
                [
                    if t.lo == 1 { 0 } else { INF120 },
                    if t.lo == -1 { 0 } else { INF120 },
                ]
            } else if !t.queried {
                [1, 1]
            } else if t.order.is_empty() {
                [INF120, INF120]
            } else {
                let missing = (t.order.len() - t.children.len()) as u32;
                let mut p = if missing > 0 { 1 } else { INF120 };
                let mut m = missing;
                for &j in &t.children {
                    p = p.min(w[j][1]);
                    m = m.saturating_add(w[j][0]).min(INF120);
                }
                [p, m]
            };
        }
        w
    }
    pub(crate) fn pair120(&self) -> [u32; 2] {
        self.work_table120()[0]
    }
    pub(crate) fn trace120(&self) -> Vec<[u64; 3]> {
        self.nodes
            .iter()
            .filter(|t| t.queried)
            .map(|t| [t.a, t.b, u64::from(t.depth)])
            .collect()
    }
    fn directed120(&mut self, i: usize, mut g: i8, cap: u32, w: &[[u32; 2]]) -> bool {
        let t = &self.nodes[i];
        if g == 0 {
            g = if w[i][0] <= w[i][1] { 1 } else { -1 };
        }
        let k = usize::from(g == -1);
        let need = w[i][k];
        if need == 0 || need >= INF120 {
            return false;
        }
        if !t.queried {
            self.query(i, cap);
            return true;
        }
        let mut best = None::<(u32, usize)>;
        let child_k = 1 - k;
        for (j, &id) in t.children.iter().enumerate() {
            let cost = w[id][child_k];
            if cost == 0 || cost >= INF120 {
                continue;
            }
            if best.is_none_or(|(v, _)| if g == 1 { cost < v } else { cost > v }) {
                best = Some((cost, j));
            }
        }
        if t.children.len() < t.order.len()
            && best.is_none_or(|(v, _)| if g == 1 { 1 < v } else { 1 > v })
        {
            best = Some((1, t.children.len()));
        }
        let j = best.expect("finite nonzero obligation has a query path").1;
        if j == t.children.len() {
            let m = t.order[j];
            let c = Node119::new(t.b, t.a | (1 << m), child_classes(&t.c, m), t.depth - 1);
            let id = self.nodes.len();
            self.nodes.push(c);
            self.nodes[i].children.push(id);
            self.query(id, cap);
        } else {
            let id = t.children[j];
            assert!(self.directed120(id, -g, cap, w));
        }
        self.refresh(i);
        true
    }
    pub(crate) fn run120(&mut self, g: i8, budget: u32) -> u32 {
        assert!((-1..=1).contains(&g));
        let before = self.work.queries;
        let cap = before.checked_add(budget).unwrap();
        while self.work.queries < cap {
            let w = self.work_table120();
            if !self.directed120(0, g, cap, &w) {
                break;
            }
        }
        debug_assert!(self.work.queries == 0 || self.nodes.len() == self.work.queries as usize);
        self.work.queries - before
    }
}

// Incremental exact work recurrence. Only the queried node and its
// ancestors change; preserve identical path identity and ordering to 120.
impl Frontier119 {
    fn pair_at124(&self, i: usize, w: &[[u32; 2]; 65]) -> [u32; 2] {
        let t = &self.nodes[i];
        if t.lo == t.hi {
            [
                if t.lo == 1 { 0 } else { INF120 },
                if t.lo == -1 { 0 } else { INF120 },
            ]
        } else if !t.queried {
            [1, 1]
        } else if t.order.is_empty() {
            [INF120, INF120]
        } else {
            let missing = (t.order.len() - t.children.len()) as u32;
            let mut p = if missing > 0 { 1 } else { INF120 };
            let mut m = missing;
            for &j in &t.children {
                p = p.min(w[j][1]);
                m = m.saturating_add(w[j][0]).min(INF120);
            }
            [p, m]
        }
    }
    fn update124(&mut self, i: usize, w: &mut [[u32; 2]; 65]) {
        w[i] = self.pair_at124(i, w);
        self.work.table_nodes124 += 1;
    }
    fn directed124(&mut self, i: usize, g: i8, cap: u32, w: &mut [[u32; 2]; 65]) -> bool {
        let t = &self.nodes[i];
        let k = usize::from(g == -1);
        let need = w[i][k];
        if need == 0 || need >= INF120 {
            return false;
        }
        if !t.queried {
            self.query(i, cap);
            self.update124(i, w);
            return true;
        }
        let mut best = None::<(u32, usize)>;
        let child_k = 1 - k;
        for (j, &id) in t.children.iter().enumerate() {
            let cost = w[id][child_k];
            if cost == 0 || cost >= INF120 {
                continue;
            }
            if best.is_none_or(|(v, _)| if g == 1 { cost < v } else { cost > v }) {
                best = Some((cost, j));
            }
        }
        if t.children.len() < t.order.len()
            && best.is_none_or(|(v, _)| if g == 1 { 1 < v } else { 1 > v })
        {
            best = Some((1, t.children.len()));
        }
        let j = best.expect("finite nonzero obligation has a query path").1;
        if j == t.children.len() {
            let m = t.order[j];
            let c = Node119::new(t.b, t.a | (1 << m), child_classes(&t.c, m), t.depth - 1);
            let id = self.nodes.len();
            self.nodes.push(c);
            self.nodes[i].children.push(id);
            self.query(id, cap);
            self.update124(id, w);
        } else {
            let id = t.children[j];
            assert!(self.directed124(id, -g, cap, w));
        }
        self.refresh(i);
        self.update124(i, w);
        true
    }
    pub(crate) fn run124(&mut self, g: i8, budget: u32) -> u32 {
        assert!(g == -1 || g == 1);
        let before = self.work.queries;
        let cap = before.checked_add(budget).unwrap();
        assert!(cap <= 64);
        let mut w = [[INF120; 2]; 65];
        for i in (0..self.nodes.len()).rev() {
            self.update124(i, &mut w);
        }
        while self.work.queries < cap {
            self.work.table_checks124 += 1;
            if !self.directed124(0, g, cap, &mut w) {
                break;
            }
        }
        debug_assert_eq!(w[0], self.pair120());
        debug_assert!(self.work.queries == 0 || self.nodes.len() == self.work.queries as usize);
        self.work.queries - before
    }
    pub(crate) fn possible124(&self, rem: u32) -> u8 {
        let [l, u] = self.bounds();
        if l == u {
            return match -l {
                -1 => 2,
                0 => 4,
                1 => 8,
                _ => unreachable!(),
            };
        }
        let [p, m] = self.pair120();
        let t = &self.nodes[0];
        let draw =
            rem > 0 && (t.a | t.b).count_ones() + u32::from(t.depth) >= 49 && l <= 0 && u >= 0;
        1 | if p <= rem { 2 } else { 0 } | if m <= rem { 8 } else { 0 } | if draw { 4 } else { 0 }
    }
}

/// Unsupported game/rule/terminal returns None to the original generic path.
pub fn evaluate<G: GameState>(s: &G, mode: u32) -> Option<Receipt> {
    let g = (s as &dyn std::any::Any).downcast_ref::<Gomoku>()?;
    if g.is_terminal() {
        return None;
    }
    let (a, b) = g.proof111_masks()?;
    let mode = match mode {
        9 => 6,
        10 => 8,
        x => x,
    };
    Some(prove(
        a,
        b,
        mode,
        if mode == 6 || mode == 8 { 49 } else { CAP },
    ))
}

// Bounded deterministic procedure cache. Full ordered pair of masks is
// compared; a hash collision causes eviction, never a false proof.
#[derive(Clone, Copy, Default)]
struct CacheEntry {
    a: u64,
    b: u64,
    code: i8,
    valid: bool,
}
pub struct ProofCache {
    shards: Box<[parking_lot::Mutex<[CacheEntry; 64]>]>,
}
impl ProofCache {
    pub fn new() -> Self {
        Self {
            shards: (0..64)
                .map(|_| parking_lot::Mutex::new([CacheEntry::default(); 64]))
                .collect(),
        }
    }
    fn index(a: u64, b: u64) -> usize {
        (crate::game::tt_mix64(a ^ crate::game::tt_mix64(b)) as usize) & 4095
    }
    fn cached(&self, a: u64, b: u64) -> Receipt {
        let i = Self::index(a, b);
        let hit = {
            let lock = self.shards[i >> 6].lock();
            let e = lock[i & 63];
            if e.valid && e.a == a && e.b == b {
                Some(e.code)
            } else {
                None
            }
        };
        if let Some(code) = hit {
            return Receipt {
                value: match code {
                    1 => Some(1.),
                    -1 => Some(-1.),
                    _ => None,
                },
                cache_hits: 1,
                ..Receipt::default()
            };
        }
        let mut r = prove(a, b, 6, 49);
        r.cache_misses = 1;
        let e = CacheEntry {
            a,
            b,
            code: r.value.unwrap_or(0.) as i8,
            valid: true,
        };
        self.shards[i >> 6].lock()[i & 63] = e;
        r
    }
    pub fn evaluate<G: GameState>(&self, s: &G) -> Option<Receipt> {
        let g = (s as &dyn std::any::Any).downcast_ref::<Gomoku>()?;
        if g.is_terminal() {
            return None;
        }
        let (a, b) = g.proof111_masks()?;
        Some(self.cached(a, b))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mcts::meta::decided_value;
    use crate::mcts::policy::tactical::{tactical_certificate, CertKind};
    use rand::{Rng, SeedableRng};
    fn reference3(g: &Gomoku) -> Option<f32> {
        if let Some(v) = decided_value(g) {
            return Some(v);
        }
        tactical_certificate(g, true).and_then(|c| (c.kind == CertKind::Win3).then_some(1.))
    }
    fn reference5(g: &Gomoku) -> Option<f32> {
        if let Some(v) = reference3(g) {
            return Some(v);
        }
        let mut safe = Vec::new();
        for m in g.legal_moves() {
            let child = g.apply_move(m);
            if child.is_terminal()
                || child
                    .legal_moves()
                    .iter()
                    .all(|&r| !child.is_winning_move(r))
            {
                safe.push((m, child));
            }
        }
        if safe.len() == 1 && !safe[0].1.is_terminal() && reference3(&safe[0].1) == Some(1.) {
            return Some(-1.);
        }
        for (_, child) in safe {
            if child.is_terminal() {
                continue;
            }
            let mut threats = Vec::new();
            let p = g.current_player_sign();
            for r in child.legal_moves() {
                if child.wins_if(r, p) {
                    threats.push(r);
                }
            }
            if threats.len() == 1 {
                let after = child.apply_move(threats[0]);
                if !after.is_terminal() && reference3(&after) == Some(1.) {
                    return Some(1.);
                }
            }
        }
        None
    }
    #[test]
    fn origin112_delta_and_cache() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(112);
        let cache = ProofCache::new();
        let mut seen = std::collections::HashMap::new();
        let mut collision = None;
        let mut states = Vec::new();
        for _ in 0..768 {
            let mut g = Gomoku::new_with_win(7, 4);
            for _ in 0..rng.gen_range(2..30) {
                let legal = g.legal_moves();
                if legal.is_empty() {
                    break;
                }
                let next = g.apply_move(legal[rng.gen_range(0..legal.len())]);
                if next.is_terminal() {
                    break;
                }
                g = next;
            }
            let (a, b) = g.proof111_masks().unwrap();
            for cap in [0, 1, 4, 49] {
                assert_eq!(prove(a, b, 3, cap).value, prove(a, b, 5, cap).value);
            }
            let r = prove(a, b, 6, 49);
            assert_eq!(r.value, prove(a, b, 3, 49).value);
            assert_eq!(r.probes, 0);
            assert_eq!(cache.cached(a, b).value, r.value);
            let h = cache.cached(a, b);
            assert_eq!(h.value, r.value);
            assert_eq!(h.cache_hits, 1);
            assert_eq!(h.profiles, 0);
            let idx = ProofCache::index(a, b);
            if let Some(&(x, y)) = seen.get(&idx) {
                if (x, y) != (a, b) && collision.is_none() {
                    collision = Some(((x, y), (a, b)));
                }
            }
            seen.insert(idx, (a, b));
            states.push((a, b, r.value));
        }
        let ((a, b), (x, y)) = collision.expect("fixed RNG yields collision");
        cache.cached(a, b);
        cache.cached(x, y);
        let r = cache.cached(a, b);
        assert_eq!(r.cache_misses, 1);
        assert_eq!(r.value, prove(a, b, 6, 49).value);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                let c = &cache;
                let ss = &states;
                scope.spawn(move || {
                    for &(a, b, v) in ss {
                        assert_eq!(c.cached(a, b).value, v);
                    }
                });
            }
        });
        assert!(cache.evaluate(&Gomoku::new_with_win(9, 5)).is_none());
    }
    #[test]
    fn origin113_sibling_and_sparse_exact() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(113);
        let mut checked = 0;
        let mut sparse_checks = 0;
        for _ in 0..600 {
            let mut g = Gomoku::new_with_win(7, 4);
            for _ in 0..rng.gen_range(2..30) {
                let legal = g.legal_moves();
                if legal.is_empty() {
                    break;
                }
                let next = g.apply_move(legal[rng.gen_range(0..legal.len())]);
                if next.is_terminal() {
                    break;
                }
                g = next;
            }
            let s = SiblingProfile::new(&g).unwrap();
            for m in g.legal_moves() {
                let child = g.apply_move(m);
                let (a, b) = child.proof111_masks().unwrap();
                assert_eq!(child_classes(&s.classes, m), classify(a, b));
                if child.is_terminal() {
                    continue;
                }
                let (p, _) = materialize(&child_classes(&s.classes, m), a, b);
                let q = profile(a, b, true, true, true);
                assert_eq!(
                    (p.empty, p.own, p.opp, p.adj, p.opp_adj, p.triple_ids),
                    (q.empty, q.own, q.opp, q.adj, q.opp_adj, q.triple_ids)
                );
                assert_eq!(p.triples[..p.n_triples], q.triples[..q.n_triples]);
                let e = prove(a, b, 6, 49);
                let v = prove(a, b, 8, 49);
                let w = s.evaluate_child(m, 9);
                let t = s.evaluate_child(m, 10);
                for z in [v, w, t] {
                    assert_eq!(
                        (z.value, z.candidates, z.delta_checks, z.pressure_rejects),
                        (e.value, e.candidates, e.delta_checks, e.pressure_rejects)
                    );
                }
                assert_eq!(w.triple_checks, e.triple_checks);
                assert_eq!(t.triple_checks, v.triple_checks);
                assert!(v.triple_checks <= e.triple_checks);
                sparse_checks += t.delta_checks;
                checked += 1;
            }
        }
        assert!(checked > 10000 && sparse_checks > 0);
        eprintln!("origin113 checked children={checked} actual_sparse_checks={sparse_checks}");
        assert!(SiblingProfile::new(&Gomoku::new_with_win(9, 5)).is_none());
    }
    #[test]
    fn origin124_incremental_and_bounds() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(124);
        let mut tested = 0;
        for _ in 0..256 {
            let mut g = Gomoku::new_with_win(7, 4);
            for _ in 0..rng.gen_range(4..40) {
                let ms = g.legal_moves();
                if ms.is_empty() {
                    break;
                }
                let c = g.apply_move(ms[rng.gen_range(0..ms.len())]);
                if c.is_terminal() {
                    break;
                }
                g = c;
            }
            let (a, b) = g.proof111_masks().unwrap();
            for goal in [-1, 1] {
                let mut x = Frontier119::new(a, b, 3);
                let mut y = Frontier119::new(a, b, 3);
                x.run120(goal, 16);
                y.run124(goal, 16);
                assert_eq!(x.nodes, y.nodes);
                assert_eq!(x.pair120(), y.pair120());
                assert_eq!(x.work.queries, y.work.queries);
                let possible = y.possible124(48);
                x.run120(goal, 48);
                y.run124(goal, 48);
                assert_eq!(x.nodes, y.nodes);
                assert_eq!(x.work.queries, y.work.queries);
                assert_eq!(x.pair120(), y.pair120());
                let [l, u] = x.root_bounds();
                let mask = if l != u {
                    1
                } else {
                    match l {
                        -1 => 2,
                        0 => 4,
                        1 => 8,
                        _ => unreachable!(),
                    }
                };
                assert_ne!(possible & mask, 0);
                assert!(y.work.table_nodes124 >= y.work.queries as u64);
                tested += 1;
            }
        }
        assert_eq!(tested, 512);
    }
    #[test]
    fn origin121_cache_exact_identity() {
        let memo: Memo121 = Default::default();
        let mut rng = rand::rngs::StdRng::seed_from_u64(121);
        let mut unknown = 0;
        for _ in 0..128 {
            let mut g = Gomoku::new_with_win(7, 4);
            for _ in 0..rng.gen_range(4..20) {
                let ms = g.legal_moves();
                if ms.is_empty() {
                    break;
                }
                let c = g.apply_move(ms[rng.gen_range(0..ms.len())]);
                if c.is_terminal() {
                    break;
                }
                g = c;
            }
            let (a, b) = g.proof111_masks().unwrap();
            let mut plain = Frontier119::new(a, b, 3);
            let mut cached = Frontier119::with_cache121(a, b, 3, memo.clone());
            plain.run120(1, 32);
            cached.run120(1, 32);
            assert_eq!(plain.nodes, cached.nodes);
            assert_eq!(plain.pair120(), cached.pair120());
            assert_eq!(
                cached.work.cache_hits121 + cached.work.cache_misses121,
                cached.work.queries
            );
            let mut again = Frontier119::with_cache121(a, b, 3, memo.clone());
            again.run120(1, 32);
            assert_eq!(plain.nodes, again.nodes);
            assert_eq!(again.work.cache_hits121, again.work.queries);
            assert_eq!(again.work.cache_misses121, 0);
            unknown += usize::from(memo.borrow().get(&(a, b)) == Some(&None));
        }
        assert!(unknown > 0);
    }
    #[test]
    fn origin120_obligation_resume() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(120);
        let mut distinct = 0;
        for _ in 0..256 {
            let mut g = Gomoku::new_with_win(7, 4);
            for _ in 0..rng.gen_range(4..30) {
                let ms = g.legal_moves();
                if ms.is_empty() {
                    break;
                }
                let c = g.apply_move(ms[rng.gen_range(0..ms.len())]);
                if c.is_terminal() {
                    break;
                }
                g = c;
            }
            let (a, b) = g.proof111_masks().unwrap();
            let old = prove(a, b, 8, 49).value.map(|x| x as i8);
            let mut traces = Vec::new();
            for goal in [-1, 0, 1] {
                let mut x = Frontier119::new(a, b, 3);
                let mut y = Frontier119::new(a, b, 3);
                x.run120(goal, 64);
                y.run120(goal, 16);
                y.run120(goal, 48);
                assert_eq!(x.nodes, y.nodes);
                assert_eq!(x.work.queries, y.work.queries);
                assert_eq!(x.pair120(), y.pair120());
                assert!(x.work.queries <= 64);
                if let Some(v) = old {
                    assert_eq!(x.bounds(), [v, v]);
                }
                let [l, u] = x.bounds();
                let [p, m] = x.pair120();
                assert_eq!(p == 0, l == 1 && u == 1);
                assert_eq!(m == 0, l == -1 && u == -1);
                traces.push(x.trace120());
                y.run120(-goal, 16);
                let [ll, uu] = y.bounds();
                assert!(l <= ll && ll <= uu && uu <= u);
            }
            if traces[0] != traces[2] {
                distinct += 1;
            }
        }
        assert!(distinct > 0);
        let mut draw = Frontier119::new(0, 0, 0);
        draw.nodes[0].queried = true;
        draw.nodes[0].lo = 0;
        draw.nodes[0].hi = 0;
        assert_eq!(draw.pair120(), [INF120; 2]);
        assert_eq!(draw.run120(0, 1), 0);
    }
    #[test]
    fn origin119_frontier_resume() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(119);
        for _ in 0..192 {
            let mut g = Gomoku::new_with_win(7, 4);
            for _ in 0..rng.gen_range(4..30) {
                let ms = g.legal_moves();
                if ms.is_empty() {
                    break;
                }
                let c = g.apply_move(ms[rng.gen_range(0..ms.len())]);
                if c.is_terminal() {
                    break;
                }
                g = c;
            }
            let (a, b) = g.proof111_masks().unwrap();
            let old = prove(a, b, 8, 49).value.map(|x| x as i8);
            for goal in [-1, 0, 1] {
                let mut x = Frontier119::new(a, b, 3);
                let mut y = Frontier119::new(a, b, 3);
                x.run(goal, 64);
                y.run(goal, 16);
                y.run(goal, 48);
                assert_eq!(x.nodes, y.nodes);
                assert_eq!(x.work.queries, y.work.queries);
                assert_eq!(x.work.forced_skips, y.work.forced_skips);
                assert_eq!(x.work.e5_window_visits, y.work.e5_window_visits);
                assert!(x.work.queries <= 64);
                if let Some(v) = old {
                    assert_eq!(x.bounds(), [v, v]);
                }
                let [l, u] = y.bounds();
                y.run(-goal, 16);
                let [ll, uu] = y.bounds();
                assert!(l <= ll && ll <= uu && uu <= u);
            }
        }
    }
    #[test]
    fn origin118_goal_polarity_bounds() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(118);
        for _ in 0..256 {
            let mut g = Gomoku::new_with_win(7, 4);
            for _ in 0..rng.gen_range(4..30) {
                let ms = g.legal_moves();
                if ms.is_empty() {
                    break;
                }
                let c = g.apply_move(ms[rng.gen_range(0..ms.len())]);
                if c.is_terminal() {
                    break;
                }
                g = c;
            }
            let (a, b) = g.proof111_masks().unwrap();
            let old = prove(a, b, 8, 49).value.map(|x| x as i8);
            let (u, c) = local_goal118(a, b, 1, 3, 64);
            let (v, d) = local_goal118(a, b, -1, 3, 64);
            assert!(c.queries <= 64 && d.queries <= 64);
            assert!(u.is_none() || v.is_none());
            if old == Some(1) {
                assert_eq!(u, old);
            }
            if old == Some(-1) {
                assert_eq!(v, old);
            }
            for goal in [-1, 1] {
                assert_eq!(local_goal118(a, b, goal, 3, 0).0, None);
                let (x, w) = local_goal118(a, b, goal, 0, 1);
                assert_eq!(x, old.filter(|&k| k == goal));
                assert_eq!(w.queries, 1);
            }
        }
    }
    #[test]
    fn origin117_local_proof_bounds() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(117);
        let mut checked = 0;
        for _ in 0..256 {
            let mut g = Gomoku::new_with_win(7, 4);
            for _ in 0..rng.gen_range(4..36) {
                let moves = g.legal_moves();
                if moves.is_empty() {
                    break;
                }
                let c = g.apply_move(moves[rng.gen_range(0..moves.len())]);
                if c.is_terminal() {
                    break;
                }
                g = c;
            }
            let (a, b) = g.proof111_masks().unwrap();
            let old = prove(a, b, 8, 49).value.map(|x| x as i8);
            let (v, w) = local_proof117(a, b, 2, 64);
            assert!(w.queries <= 64);
            if old.is_some() {
                assert_eq!(old, v);
            }
            let mut refv = None;
            let mut all = true;
            let mut best = -1;
            for m in g.legal_moves() {
                let c = g.apply_move(m);
                let (x, y) = c.proof111_masks().unwrap();
                let u = local_leaf117(x, y, 1, &mut LocalProofWork117::default()).unwrap();
                match u {
                    Some(-1) => {
                        refv = Some(1);
                        break;
                    }
                    Some(x) => best = best.max(-x),
                    None => all = false,
                }
            }
            if refv.is_none() && all {
                refv = Some(best);
            }
            let (u, w) = local_proof117(a, b, 1, 64);
            if old.is_none() {
                assert_eq!(u, refv);
            }
            if u.is_some() {
                assert_eq!(u, v);
            }
            assert!(w.queries <= 64);
            assert_eq!(local_proof117(a, b, 2, 0).0, None);
            checked += 1;
        }
        assert_eq!(checked, 256);
    }
    #[test]
    fn origin111_matches_old_and_reference() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(111);
        let mut n = 0;
        for i in 0..384 {
            let mut g = Gomoku::new_with_win(7, 4);
            for _ in 0..rng.gen_range(3..30) {
                let legal = g.legal_moves();
                if legal.is_empty() {
                    break;
                }
                let m = legal[rng.gen_range(0..legal.len())];
                let next = g.apply_move(m);
                if next.is_terminal() {
                    break;
                }
                g = next;
            }
            let (a, b) = g.proof111_masks().unwrap();
            assert_eq!(evaluate(&g, 1).unwrap().value, decided_value(&g));
            assert_eq!(evaluate(&g, 2).unwrap().value, reference3(&g));
            let f = prove(a, b, 3, 49);
            let m = prove(a, b, 4, 49);
            assert_eq!(f.value, m.value);
            let limited = prove(a, b, 4, 4);
            assert!(limited.probes <= 4 && limited.screened <= limited.candidates);
            if limited.value.is_some() {
                assert_eq!(limited.value, f.value);
            }
            if i < 64 {
                assert_eq!(f.value, reference5(&g));
                n += 1;
            }
        }
        assert_eq!(n, 64);
        assert!(evaluate(&Gomoku::new_with_win(9, 5), 4).is_none());
    }
}
