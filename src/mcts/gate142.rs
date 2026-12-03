//! Request-scoped research gate. No permanent node or config fields.
use super::MctsEngine;
use crate::game::GameState;
use serde_json::{json, Value};
use std::{
    cell::RefCell,
    sync::{
        atomic::{AtomicBool, Ordering},
        Mutex,
    },
};
#[derive(Clone, Copy)]
pub(crate) struct Config {
    pub slot: u32,
    pub share_bp: u32,
}
thread_local! {
 static REQUEST:RefCell<Option<Config>>=const{RefCell::new(None)};
 static REPORT:RefCell<Option<Value>>=const{RefCell::new(None)};
}
pub(crate) struct Scope;
impl Scope {
    pub(crate) fn new(cfg: Option<Config>) -> Self {
        REQUEST.with(|r| {
            assert!(r.borrow().is_none());
            *r.borrow_mut() = cfg;
        });
        REPORT.with(|r| *r.borrow_mut() = None);
        Self
    }
}
impl Drop for Scope {
    fn drop(&mut self) {
        REQUEST.with(|r| *r.borrow_mut() = None);
        REPORT.with(|r| *r.borrow_mut() = None);
    }
}
pub(crate) fn config() -> Option<Config> {
    REQUEST.with(|r| *r.borrow())
}
pub(crate) fn take_report() -> Option<Value> {
    REPORT.with(|r| r.borrow_mut().take())
}
pub(crate) fn eligible(slot: u32, seen: u32, share_bp: u32, threshold: u32) -> bool {
    seen >= slot && share_bp >= threshold
}
pub(crate) struct Gate {
    cfg: Config,
    claimed: AtomicBool,
    halt: AtomicBool,
    snap: Mutex<Option<Value>>,
}
impl Gate {
    pub(crate) fn new(cfg: Config) -> Self {
        Self {
            cfg,
            claimed: AtomicBool::new(false),
            halt: AtomicBool::new(false),
            snap: Mutex::new(None),
        }
    }
    pub(crate) fn poll<G: GameState>(&self, e: &MctsEngine<G>, rv: u32) -> bool {
        if self.halt.load(Ordering::Acquire) {
            return true;
        }
        if rv < self.cfg.slot {
            return false;
        }
        if self
            .claimed
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return self.halt.load(Ordering::Acquire);
        }
        let best = e.best_move();
        let es = e.root.read_edges();
        let counts = es
            .iter()
            .map(|x| x.n.load(Ordering::Relaxed))
            .collect::<Vec<_>>();
        let total: u64 = counts.iter().map(|&n| u64::from(n)).sum();
        let ix = best.and_then(|m| es.iter().position(|x| x.mv == m));
        let n = ix.map_or(0, |i| counts[i]);
        let bp = if total == 0 {
            0
        } else {
            (10000 * u64::from(n) / total) as u32
        };
        let fired = ix.is_some() && eligible(self.cfg.slot, rv, bp, self.cfg.share_bp);
        if fired {
            self.halt.store(true, Ordering::Release)
        }
        *self.snap.lock().unwrap() = Some(
            json!({"at":rv,"counts":counts,"total":total,"best":best.map(|m|e.root_state().move_to_idx(m)),"chosen_n":n,"share_bp":bp,"fired":fired,"evals_snapshot":e.evaluator_call_count()}),
        );
        fired
    }
    pub(crate) fn finish<G: GameState>(&self, e: &MctsEngine<G>) {
        let snap = self.snap.lock().unwrap().clone();
        let final_visits = e.root.n_total.load(Ordering::Relaxed);
        let report = json!({"slot":self.cfg.slot,"threshold_bp":self.cfg.share_bp,"checked":snap.is_some(),"halt":self.halt.load(Ordering::Acquire),"snapshot":snap,"final_visits":final_visits,"final_best":e.best_move().map(|m|e.root_state().move_to_idx(m)),"final_evals":e.evaluator_call_count(),"scope":"mixed parallel edge-count snapshot; all in-flight work charged"});
        REPORT.with(|r| *r.borrow_mut() = Some(report));
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn origin142_gate_threshold() {
        assert!(!eligible(16, 15, 9000, 6500));
        assert!(eligible(16, 16, 6500, 6500));
        assert!(!eligible(16, 16, 6499, 6500));
    }
    #[test]
    fn origin142_scope_clears() {
        {
            let _s = Scope::new(Some(Config {
                slot: 16,
                share_bp: 6500,
            }));
            assert_eq!(config().unwrap().slot, 16);
        }
        assert!(config().is_none());
        assert!(take_report().is_none());
    }
}
