//! Game-independent allocation at a decision node. No transitions or geometry.
//! Pass distinct legal action handles in a transported tie order, each paired
//! with a direct and corrected finite logit. A forced pass is an ordinary handle.
//! Terminals, chance events and simultaneous joint distributions belong to the
//! caller. Never rank hidden actions from privileged state. Preserve information
//! sets, legal support and the payoff convention of the calling game.
//!
//! retain returns normalized priors on surviving handles and whether the final
//! slot was replaced. Width must be positive. Empty inputs or nonfinite scores
//! violate the contract and panic. Invoke the game transition only for survivors.
//! frontier_mode is for descendants only, using distance from the decision root.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "depth-study", derive(serde::Serialize))]
pub enum Mode {
    Wide,
    Cut,
    Restore,
    Root,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "depth-study", derive(serde::Serialize))]
pub enum Plan {
    Native,
    ValueTie,
    Layers,
}

pub fn frontier_mode(mode: Mode, plan: Plan, distance: usize) -> Mode {
    if plan == Plan::Layers && distance <= 2 && mode != Mode::Root {
        mode
    } else {
        Mode::Wide
    }
}
pub fn prefers_correction(mode: Mode) -> bool {
    matches!(mode, Mode::Root | Mode::Restore)
}

// Opaque action keys. Neither geometric labels nor tactical rules are needed.
pub fn retain<M>(mut x: Vec<(M, f32, f32)>, mode: Mode, width: usize) -> (Vec<(M, f32)>, bool) {
    assert!(width > 0 && !x.is_empty());
    assert!(x.iter().all(|t| t.1.is_finite() && t.2.is_finite()));
    x.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut changed = false;
    if mode != Mode::Wide && x.len() > width {
        if prefers_correction(mode) {
            let mut best = width - 1;
            for j in width..x.len() {
                if x[j].2 > x[best].2 {
                    best = j;
                }
            }
            changed = best != width - 1;
            x.swap(best, width - 1);
        }
        x.truncate(width);
    }
    let peak = x[0].1;
    let mut row: Vec<_> = x
        .into_iter()
        .map(|(a, d, _)| (a, ((d - peak) * 1.5).exp()))
        .collect();
    let z = row.iter().map(|x| x.1).sum::<f32>();
    for (_, p) in &mut row {
        *p /= z;
    }
    (row, changed)
}
