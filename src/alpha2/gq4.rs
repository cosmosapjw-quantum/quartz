//! Opt-in pre-search interval dominance and post-search refutation.
use serde_json::{json, Map, Value};
use std::time::Instant;
#[allow(dead_code)]
#[path = "compiled.rs"]
mod kernel;

type Obj = Map<String, Value>;
type R<T> = Result<T, &'static str>;

pub(super) fn requested(obj: &Obj) -> bool {
    obj.contains_key("gq4") || obj.contains_key("gq4_trace")
}

pub(super) fn supported(game: &str) -> bool {
    matches!(
        game,
        "gomoku7" | "hex5" | "gravity_connect4" | "othello6" | "othello8"
    )
}

// Dominating the largest competitor suffices. Exclude one's own upper bound
// only when it is the unique maximum. Preserve the original action order.
fn certified(z: &[[i32; 3]]) -> Option<usize> {
    let mut top = -2;
    let mut second = -2;
    for &[_, _, hi] in z {
        if hi >= top {
            second = top;
            top = hi;
        } else {
            second = second.max(hi);
        }
    }
    z.iter()
        .find(|&&[_, lo, hi]| lo >= if hi == top { second } else { top })
        .map(|row| row[0] as usize)
}

pub(super) struct Gate {
    position: kernel::Position,
    z: Vec<[i32; 3]>,
    nodes: usize,
    ns: u64,
    trace: bool,
    veto: bool,
    pub skip: Option<usize>,
}

impl Gate {
    pub(super) fn new(game: &str, obj: &Obj) -> R<Self> {
        let start = Instant::now();
        let veto = match obj.get("gq4").and_then(Value::as_str) {
            Some("proof") => false,
            Some("veto") => true,
            _ => return Err("gq4 must be proof or veto"),
        };
        let trace = match obj.get("gq4_trace") {
            Some(Value::Bool(x)) => *x,
            None => false,
            _ => return Err("gq4_trace must be boolean"),
        };
        if ["board", "player", "setup", "diagnostic_legal_only"]
            .iter()
            .any(|k| obj.contains_key(*k))
        {
            return Err("GQ4 accepts only standard initial state and moves");
        }
        let moves = obj
            .get("moves")
            .and_then(Value::as_array)
            .ok_or("moves array required")?;
        if moves.len() > 120 {
            return Err("history too long");
        }
        let mut history = [0; 120];
        for (i, x) in moves.iter().enumerate() {
            history[i] = x.as_u64().filter(|&a| a <= 64).ok_or("invalid action")? as usize;
        }
        if obj
            .get("ply")
            .is_some_and(|p| p.as_u64() != Some(moves.len() as u64))
        {
            return Err("ply does not match moves");
        }
        let position = kernel::Position::replay(game, &history[..moves.len()])?;
        let (nodes, z) = position.table()?;
        let skip = certified(&z);
        Ok(Self {
            position,
            z,
            nodes,
            ns: start.elapsed().as_nanos() as u64,
            trace,
            veto,
            skip,
        })
    }

    pub(super) fn same_actions(&self, actions: impl Iterator<Item = usize>) -> bool {
        fn mask(mut it: impl Iterator<Item = usize>) -> Option<u128> {
            it.try_fold(0u128, |acc, i| {
                if i > 64 || acc & (1u128 << i) != 0 {
                    None
                } else {
                    Some(acc | (1u128 << i))
                }
            })
        }
        mask(actions).is_some_and(|m| Some(m) == mask(self.z.iter().map(|r| r[0] as usize)))
    }

    pub(super) fn choose<T: Copy + Into<f64>>(
        &self,
        first: usize,
        visits: &[(usize, T)],
    ) -> R<(usize, Value)> {
        let start = Instant::now();
        let mut count = 0;
        let mut probes = Vec::new();
        let mut chosen = self.skip.unwrap_or(first);
        if self.skip.is_none() {
            // Ready by index, with zero support for unvisited legal moves.
            let mut index = [None; 65];
            let mut scores = [0.0f64; 65];
            let mut seen = [false; 65];
            for &[a, lo, hi] in &self.z {
                index[a as usize] = Some((lo, hi));
            }
            if first > 64 || index[first].is_none() {
                return Err("illegal MCTS proposal");
            }
            let mut total = 0.0;
            for &(a, weight) in visits {
                let w = weight.into();
                if a > 64 || index[a].is_none() || seen[a] || !(0.0..=1.0).contains(&w) {
                    return Err("malformed visits");
                }
                scores[a] = w;
                seen[a] = true;
                total += w;
            }
            if (total - 1.0).abs() >= 1e-5 {
                return Err("visit probabilities must sum to one");
            }
            let mut acceptable = |a: usize| -> R<bool> {
                let (lo, hi) = index[a].ok_or("missing action")?;
                if hi == -1 {
                    return Ok(false);
                }
                if lo >= 0 {
                    return Ok(true);
                }
                let (n, child) = self.position.after(a).table()?;
                let safe = !child.iter().any(|row| row[1] == 1);
                count += 1;
                if self.trace {
                    probes.push((a, n, child));
                }
                Ok(safe)
            };
            // Common path makes no ordering allocation. Break ties by smaller action.
            if self.veto && !acceptable(first)? {
                let mut rest = self
                    .z
                    .iter()
                    .map(|r| r[0] as usize)
                    .filter(|&a| a != first)
                    .collect::<Vec<_>>();
                rest.sort_unstable_by(|&a, &b| {
                    scores[b].partial_cmp(&scores[a]).unwrap().then(a.cmp(&b))
                });
                for a in rest {
                    if acceptable(a)? {
                        chosen = a;
                        break;
                    }
                }
            }
        }
        let mut meta = json!({
            "first": self.skip.unwrap_or(first), "skipped": self.skip.is_some(),
            "proof_ns": self.ns + start.elapsed().as_nanos() as u64,
            "probes_count": count, "mode": if self.veto { "veto" } else { "proof" }
        });
        if self.trace {
            meta["proof"] = json!({"nodes": self.nodes, "ns": self.ns, "bounds": self.z});
            meta["probes"] = json!(probes);
        }
        Ok((chosen, meta))
    }
}

pub(super) fn replay(obj: &Obj) -> R<String> {
    let game = obj
        .get("game")
        .and_then(Value::as_str)
        .ok_or("missing game")?;
    let gate = Gate::new(game, obj)?;
    let (first, probs) = if let Some(a) = gate.skip {
        (a, Vec::new())
    } else {
        let first = obj
            .get("chosen_idx")
            .and_then(Value::as_u64)
            .ok_or("missing proposal")?;
        let probs: Vec<(usize, f64)> =
            serde_json::from_value(obj.get("visit_probs").ok_or("missing visits")?.clone())
                .map_err(|_| "invalid visits")?;
        (first as usize, probs)
    };
    let (action, meta) = gate.choose(first, &probs)?;
    Ok(json!({"chosen_idx":action,"gq4":meta}).to_string())
}
