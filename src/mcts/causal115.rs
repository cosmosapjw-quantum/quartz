//! Origin115: exact root information and resource interventions.
use crate::mcts::reinvest114::Arm;
use serde::Serialize;
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Policy {
    pub fixed: bool,
    pub raw: bool,
    pub prune: bool,
}
impl Policy {
    pub fn from_flags(f: u32) -> Option<Self> {
        if f & 1048576 == 0 {
            return None;
        }
        Some(Self {
            fixed: f & 2097152 != 0,
            raw: f & 4194304 != 0,
            prune: f & 8388608 != 0,
        })
    }
}
/// Identical last-index visit tie rule for both variants. Exact information
/// may override the raw recommendation, but unknown never becomes a proof.
pub fn recommend(a: &[Arm], raw: bool) -> Option<usize> {
    if !raw {
        if let Some(i) = a.iter().position(|x| x.exact == Some(1.)) {
            return Some(i);
        }
        if a.iter().all(|x| x.exact.is_some()) {
            return a
                .iter()
                .enumerate()
                .max_by(|(i, x), (j, y)| x.q().total_cmp(&y.q()).then(x.n.cmp(&y.n)).then(i.cmp(j)))
                .map(|(i, _)| i);
        }
    }
    let viable = !raw && a.iter().any(|x| x.exact != Some(-1.));
    a.iter()
        .enumerate()
        .filter(|(_, x)| !viable || x.exact != Some(-1.))
        .max_by_key(|(i, x)| (x.n, *i))
        .map(|(i, _)| i)
}
#[cfg(test)]
mod tests {
    use super::*;
    fn a(n: u32, exact: Option<f64>) -> Arm {
        Arm {
            n,
            w: 0.,
            exact,
            prior: 0.,
        }
    }
    #[test]
    fn exact_readout_and_raw_ties() {
        assert_eq!(recommend(&[a(9, Some(-1.)), a(0, None)], false), Some(1));
        assert_eq!(recommend(&[a(9, Some(-1.)), a(0, None)], true), Some(0));
        assert_eq!(recommend(&[a(9, None), a(9, None)], false), Some(1));
        assert_eq!(recommend(&[a(9, None), a(9, None)], true), Some(1));
        assert_eq!(recommend(&[a(0, Some(1.)), a(90, None)], false), Some(0));
        assert_eq!(
            recommend(&[a(10, Some(-1.)), a(0, Some(0.))], false),
            Some(1)
        );
        assert_eq!(recommend(&[], false), None);
    }
}
