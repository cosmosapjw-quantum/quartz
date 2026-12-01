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
}

struct Profile {
    empty: u64,
    own: u64,
    opp: u64,
    adj: [u64; 49],
    opp_adj: [u64; 49],
    triples: [u64; 88],
    n_triples: usize,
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
    };
    for &w in WINDOWS.iter() {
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
            }
            _ => {}
        }
    }
    p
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

/// modes 1=F2, 2=F3, 3=F5 lexical, 4=M5 screened/ranked,
/// 5=D5 cap4 exact delta, 6=E5 full forcing candidates, 7=R5 cached E5.
fn prove(a: u64, b: u64, mode: u32, cap: u64) -> Receipt {
    assert!((1..=6).contains(&mode));
    let p = profile(a, b, mode >= 2, mode >= 4, mode >= 5);
    let mut out = Receipt {
        value: shallow(&p, mode >= 2),
        profiles: 1,
        ..Receipt::default()
    };
    if out.value.is_some() || mode <= 2 {
        return out;
    }
    // Unique block; if even that reply permits an opponent 3-ply win,
    // every initial legal move loses. Mandatory check shared by F5/M5.
    if p.opp != 0 {
        out.profiles += 1;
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
    for &(m, r, _) in cs[..n].iter().take(cap as usize) {
        let success = if mode >= 5 {
            delta_win(&p, m, r, &mut out)
        } else {
            out.probes += 1;
            out.profiles += 1;
            shallow(&profile(a | (1 << m), b | r, true, false, false), true) == Some(1.)
        };
        if success {
            out.value = Some(1.);
            break;
        }
    }
    out
}

/// Unsupported game/rule/terminal returns None to the original generic path.
pub fn evaluate<G: GameState>(s: &G, mode: u32) -> Option<Receipt> {
    let g = (s as &dyn std::any::Any).downcast_ref::<Gomoku>()?;
    if g.is_terminal() {
        return None;
    }
    let (a, b) = g.proof111_masks()?;
    Some(prove(a, b, mode, if mode == 6 { 49 } else { CAP }))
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
