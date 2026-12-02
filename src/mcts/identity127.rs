//! Opt-in per-engine exact state interning and physical node-identity audit.
//! An ordinal is a handle, never a probabilistic state fingerprint.
use serde::Serialize;
use std::collections::{HashMap, HashSet};
pub(crate) type Key = [u64; 3];
const SIDE: u64 = 1 << 42;
fn game(k: Key) -> Key {
    [k[0], k[1], k[2] & SIDE]
}
fn storage(k: Key, mode: u8, tv: Option<f32>) -> Key {
    if mode == 3 {
        if let Some(v) = tv {
            assert!(v == -1. || v == 0. || v == 1.);
            let mut g = game(k);
            g[2] |= (1 << 43) | (((v as i8 + 1) as u64) << 44);
            return g;
        }
    }
    k
}
#[derive(Debug, Clone, Default, Serialize)]
pub(crate) struct Stats {
    pub mode: u8,
    pub lookups: u64,
    pub unique_inputs: usize,
    pub unique_games: usize,
    pub board_history_requests: u64,
    pub interned: usize,
    pub bound_nodes: usize,
    pub bindings: u64,
    pub alias_bind: u64,
    pub alias_bind_exact: u64,
    pub alias_bind_unresolved: u64,
    pub game_collision_bind: u64,
    pub visits: u64,
    pub alias_visit: u64,
    pub alias_visit_exact: u64,
    pub alias_visit_unresolved: u64,
    pub alias_visit_expanded: u64,
    pub witnesses: Vec<Witness>,
    pub root: Option<Key>,
    pub visited_inputs: Vec<Key>,
}
#[derive(Debug, Clone, Serialize)]
pub(crate) struct Witness {
    stage: &'static str,
    first: Key,
    observed: Key,
    terminal: Option<f32>,
    expanded: bool,
}
pub(crate) struct Audit {
    mode: u8,
    ids: HashMap<Key, u64>,
    first_game: HashMap<Key, Key>,
    inputs: HashSet<Key>,
    nodes: HashMap<usize, (Key, Option<f32>)>,
    visited: HashSet<Key>,
    stats: Stats,
}
impl Audit {
    pub fn new(mode: u8) -> Self {
        Self {
            mode,
            ids: HashMap::new(),
            first_game: HashMap::new(),
            inputs: HashSet::new(),
            nodes: HashMap::new(),
            visited: HashSet::new(),
            stats: Stats {
                mode,
                ..Stats::default()
            },
        }
    }
    pub fn resolve(&mut self, mode: u8, k: Key, old: u64, tv: Option<f32>) -> u64 {
        assert_eq!(self.mode, mode);
        self.stats.lookups += 1;
        if self.stats.root.is_none() {
            self.stats.root = Some(k);
            self.visited.insert(k);
        }
        self.inputs.insert(k);
        if *self.first_game.entry(game(k)).or_insert(k) != k {
            self.stats.board_history_requests += 1;
        }
        if mode == 1 {
            return old;
        }
        let k = storage(k, mode, tv);
        let next = u64::try_from(self.ids.len())
            .unwrap()
            .checked_add(1)
            .unwrap();
        *self
            .ids
            .entry(k)
            .or_insert_with(|| crate::game::tt_mix64(next))
    }
    fn mismatch(
        &mut self,
        stage: &'static str,
        first: Key,
        k: Key,
        tv: Option<f32>,
        expanded: bool,
    ) {
        if first == k {
            return;
        }
        if self.mode >= 2 {
            assert!(
                self.mode == 3 && tv.is_some() && game(first) == game(k) && !expanded,
                "typed TT127 identity violation"
            );
        }
        if self.stats.witnesses.len() < 8 {
            self.stats.witnesses.push(Witness {
                stage,
                first,
                observed: k,
                terminal: tv,
                expanded,
            });
        }
        if stage == "bind" {
            self.stats.alias_bind += 1;
            self.stats.game_collision_bind += u64::from(game(first) != game(k));
            if tv.is_some() {
                self.stats.alias_bind_exact += 1;
            } else {
                self.stats.alias_bind_unresolved += 1;
            }
        } else {
            self.stats.alias_visit += 1;
            if tv.is_some() {
                self.stats.alias_visit_exact += 1;
            } else {
                self.stats.alias_visit_unresolved += 1;
                self.stats.alias_visit_expanded += u64::from(expanded);
            }
        }
    }
    pub fn bind(
        &mut self,
        ptr: usize,
        k: Key,
        expected: Option<f32>,
        actual: Option<f32>,
        expanded: bool,
    ) {
        self.stats.bindings += 1;
        if self.mode >= 2 {
            assert_eq!(expected, actual);
        }
        let (first, v) = *self.nodes.entry(ptr).or_insert((k, actual));
        assert_eq!(v, actual);
        self.mismatch("bind", first, k, actual, expanded);
    }
    pub fn visit(&mut self, ptr: usize, k: Key, tv: Option<f32>, expanded: bool) {
        self.stats.visits += 1;
        self.visited.insert(k);
        let (first, v) = *self.nodes.get(&ptr).expect("TT127 unbound actual node");
        assert_eq!(v, tv);
        self.mismatch("visit", first, k, tv, expanded);
    }
    // Only a previously certified strict path can use this shortcut.
    pub fn visit_repeat129(&mut self,ptr:usize,k:Key,tv:Option<f32>,expanded:bool,n:u32){
        assert!(self.mode==2&&n>0);
        self.visit(ptr,k,tv,expanded);
        self.stats.visits+=u64::from(n-1);
    }
    pub fn snapshot(&self) -> Stats {
        let mut s = self.stats.clone();
        s.interned = self.ids.len();
        s.unique_inputs = self.inputs.len();
        s.unique_games = self.first_game.len();
        s.bound_nodes = self.nodes.len();
        s.visited_inputs = self.visited.iter().copied().collect();
        s.visited_inputs.sort_unstable();
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::GameState;
    use crate::games::Gomoku;
    use crate::mcts::{node::ArenaRef, tt::TranspositionTable};
    fn state(h: &[usize], mode: u8) -> Gomoku {
        let mut g = Gomoku::new_with_win(7, 4);
        g.configure127(mode, false);
        for &m in h {
            assert!(!g.is_terminal());
            g.apply_move_in_place(m);
        }
        g
    }
    #[test]
    fn typed_identity127_actual_tt_and_undo() {
        let h = [0, 1, 2, 3];
        let j = [2, 1, 0, 3];
        for mode in 1..=3 {
            let mut a = state(&h, mode);
            let b = state(&j, mode);
            assert_eq!(a.hash(), b.hash());
            assert_eq!(a.legal_moves(), b.legal_moves());
            assert_ne!(a.encode_planes(), b.encode_planes());
            let x = a.identity127();
            let y = b.identity127();
            assert_ne!(x, y);
            let u = a.apply_move_in_place(8);
            assert_ne!(a.identity127(), x);
            a.undo_move(u);
            assert_eq!(a.identity127(), x);
            let tt = TranspositionTable::<usize>::new();
            let ka = tt.key127(a.tt_hash(), x, None);
            let kb = tt.key127(b.tt_hash(), y, None);
            let na = tt.get_or_create(ka, None);
            tt.bind127(&na, x, None);
            let nb = tt.get_or_create(kb, None);
            tt.bind127(&nb, y, None);
            assert_eq!(ArenaRef::ptr_eq(&na, &nb), mode == 1);
            tt.visit127(&nb, y);
            let s = tt.snapshot127().unwrap();
            assert_eq!(s.alias_bind_unresolved, u64::from(mode == 1));
            assert_eq!(s.alias_visit_unresolved, u64::from(mode == 1));
        }
        // Actual terminal game: black has four, independent of the
        // order of the first three black moves. Exact game/value sharing.
        let a = state(&[0, 7, 1, 9, 2, 12, 3], 3);
        let b = state(&[2, 7, 1, 9, 0, 12, 3], 3);
        assert!(a.is_terminal() && b.is_terminal());
        assert_eq!(a.outcome(), -1.);
        let x = a.identity127();
        let y = b.identity127();
        assert_ne!(x, y);
        let tt = TranspositionTable::<usize>::new();
        let v = Some(-1.);
        let k = tt.key127(a.tt_hash(), x, v);
        let l = tt.key127(b.tt_hash(), y, v);
        assert_eq!(k, l);
        let n = tt.get_or_create(k, v);
        tt.bind127(&n, x, v);
        let m = tt.get_or_create(l, v);
        tt.bind127(&m, y, v);
        assert!(ArenaRef::ptr_eq(&n, &m));
        tt.visit127(&m, y);
        let s = tt.snapshot127().unwrap();
        assert_eq!(s.alias_bind_exact, 1);
        assert_eq!(s.alias_visit_exact, 1);
        assert_eq!(s.alias_visit_unresolved, 0);
    }
}
