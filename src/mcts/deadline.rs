//! Exploratory optional-block policy. No conditional coverage claim.
#[derive(Clone, Copy)]
pub(super) struct Ledger {
    remaining_ppm: u32,
    scale: f64,
}

impl Ledger {
    pub(super) fn from_environment() -> Option<Self> {
        let input = std::env::var("QUARTZ_V12_DIAGNOSTIC_SCALE").ok()?;
        let scale = input.parse().unwrap_or(f64::NAN);
        // The search-scope allocation is also conservative for P8.
        Some(Self { remaining_ppm: 9000, scale })
    }

    pub(super) fn allow(&mut self, elapsed: u64, budget: u64, first: u64, pad: u64) -> bool {
        if !self.scale.is_finite() || self.scale <= 0.0 || first == 0 {
            return false;
        }
        let forecast = (first as f64 * self.scale).ceil() as u64;
        let slack = budget.saturating_sub(elapsed).saturating_sub(pad);
        // Trial assumption: forecast covers a 0.999 quantile. Even a
        // stall-free block spends 1000 ppm. Validate this separately.
        if forecast > slack || self.remaining_ppm < 1000 {
            return false;
        }
        self.remaining_ppm -= 1000;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::Ledger;

    #[test]
    fn boundary_and_depletion() {
        let mut ledger = Ledger { remaining_ppm: 9000, scale: 1.5 };
        assert!(!ledger.allow(10, 14, 2, 2));
        for _ in 0..9 {
            assert!(ledger.allow(10, 15, 2, 2));
        }
        assert!(!ledger.allow(10, 15, 2, 2));
    }

    #[test]
    fn invalid_or_exhausted_stops() {
        for scale in [f64::NAN, -1., 0., f64::INFINITY, 1.] {
            let mut ledger = Ledger { remaining_ppm: 9000, scale };
            assert!(!ledger.allow(u64::MAX, 1, 500, 4));
            if scale != 1. {
                assert!(!ledger.allow(0, 8000000, 500, 4));
            }
        }
    }
}
