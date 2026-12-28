//! Ordered scores only. Never call this at a chance node.
use serde::{Deserialize, Serialize};
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Arm {
    Direct,
    Fifth,
    Sham,
    Risk,
}
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct Bin {
    pub n: u64,
    pub flips: u64,
    pub sum: f64,
}
impl Bin {
    fn see(&mut self, y: f64) {
        assert!((0.0..=2.0).contains(&y));
        self.n += 1;
        self.flips += u64::from(y > 0.);
        self.sum += y;
    }
    fn shrink(self, p: (f64, f64)) -> (f64, f64) {
        let w = self.n as f64 + 4.;
        (
            (self.flips as f64 + 4. * p.0) / w,
            (self.sum + 4. * p.1) / w,
        )
    }
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Gate {
    pub all: Bin,
    pub coarse: [Bin; 4],
    pub fine: [Bin; 8],
}
impl Gate {
    pub fn see(&mut self, c: usize, other: bool, y: f64) {
        self.all.see(y);
        self.coarse[c].see(y);
        self.fine[2 * c + other as usize].see(y);
    }
    pub fn base(&self) -> (f64, f64) {
        (
            (self.all.flips as f64 + 0.5) / (self.all.n as f64 + 1.),
            self.all.sum / self.all.n.max(1) as f64,
        )
    }
    pub fn screen(&self, c: usize) -> bool {
        self.coarse[c].shrink(self.base()).1 > self.base().1 * 0.5
    }
    pub fn prediction(&self, c: usize, other: bool) -> (f64, f64) {
        self.fine[2 * c + other as usize].shrink(self.coarse[c].shrink(self.base()))
    }
}
pub fn feature(first: bool, top: f32, fourth: f32, fifth: f32) -> usize {
    assert!(top.is_finite() && top >= fourth && fourth >= fifth && fifth.is_finite());
    2 * usize::from(first) + usize::from(top - fifth > 2. * (top - fourth))
}
pub fn choose_extra<F: FnOnce() -> usize>(
    g: &Gate,
    arm: Arm,
    c: usize,
    rank: F,
) -> (bool, Option<usize>) {
    match arm {
        Arm::Direct => (false, None),
        Arm::Fifth => (false, Some(4)),
        _ if !g.screen(c) => (false, None),
        _ => {
            let j = rank();
            assert!((4..12).contains(&j));
            (
                true,
                (g.prediction(c, j != 4).1 > g.base().1).then_some(if arm == Arm::Sham {
                    4
                } else {
                    j
                }),
            )
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn skip() {
        let g = Gate::default();
        assert_eq!(choose_extra(&g, Arm::Risk, 0, || panic!()), (false, None));
        assert_eq!(
            choose_extra(&g, Arm::Fifth, 1, || panic!()),
            (false, Some(4))
        );
        assert_eq!(choose_extra(&g, Arm::Direct, 2, || panic!()), (false, None));
    }
    #[test]
    fn same_trigger() {
        let mut g = Gate::default();
        for _ in 0..15 {
            g.see(0, true, 0.4);
            g.see(2, false, 0.);
        }
        assert_eq!(choose_extra(&g, Arm::Risk, 0, || 9), (true, Some(9)));
        assert_eq!(choose_extra(&g, Arm::Sham, 0, || 9), (true, Some(4)));
        assert_eq!(choose_extra(&g, Arm::Risk, 2, || panic!()), (false, None));
        assert_eq!(feature(true, 1., 1., 1.), 2);
    }
}
