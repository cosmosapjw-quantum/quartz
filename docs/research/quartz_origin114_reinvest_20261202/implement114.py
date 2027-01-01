from pathlib import Path


def edit(p, a, b):
    p = Path(p)
    s = p.read_text()
    assert s.count(a) == 1, (p, a[:100], s.count(a))
    p.write_text(s.replace(a, b))


p = "src/mcts/meta.rs"
edit(
    p,
    "pub const META_T5:u32=16384;",
    "pub const META_T5:u32=16384;\npub const META_V114:u32=32768;\npub const META_Q114:u32=65536;\npub const META_J114:u32=131072;\npub const META_K114:u32=262144;\npub const META_H114:u32=524288;",
)
edit(
    p,
    "    /// Whether the search loop evaluates the lock predicate at all.",
    """    pub fn reinvest114_mode(&self)->u32{
        match self.flags&(META_V114|META_Q114|META_J114|META_K114|META_H114){
            META_V114=>1,META_Q114=>2,META_J114=>3,META_K114=>4,META_H114=>5,_=>0
        }
    }
    /// Whether the search loop evaluates the lock predicate at all.""",
)
edit(
    p,
    "    pub lock_stopped: AtomicU32,",
    "    pub lock_stopped: AtomicU32,\n    pub reinvest114: parking_lot::Mutex<Option<crate::mcts::reinvest114::Receipt>>,",
)
edit(
    p,
    "            lock_stopped: AtomicU32::new(0),",
    "            lock_stopped: AtomicU32::new(0),\n            reinvest114:parking_lot::Mutex::new(None),",
)
edit(
    p,
    "        self.first_exact_lock.store(u32::MAX, Ordering::Relaxed);",
    "        *self.reinvest114.lock()=None;\n        self.first_exact_lock.store(u32::MAX, Ordering::Relaxed);",
)
p = "src/mcts/select.rs"
edit(
    p,
    "    mut apply_selected_move: F,",
    "    forced_root: Option<usize>,\n    mut apply_selected_move: F,",
)
edit(
    p,
    "        for (idx, edge) in edges.iter().enumerate() {",
    """        for (idx, edge) in edges.iter().enumerate() {
            if depth==0 && forced_root.is_some_and(|i|i<n_edges&&i!=idx){continue;}""",
)
edit(
    p,
    "            if idx == 0 || should_replace_best(best_score, best_idx, score, idx) {\n                best_idx = idx;\n                best_score = score;\n                best_has_pending",
    "            if (depth==0&&forced_root==Some(idx))||idx == 0 || should_replace_best(best_score, best_idx, score, idx) {\n                best_idx = idx;\n                best_score = score;\n                best_has_pending",
)
edit(
    p,
    "        |state, mv| state.apply_move_in_place_no_undo(mv),",
    "        None,\n        |state, mv| state.apply_move_in_place_no_undo(mv),",
)
# Add wrapper preserving original external signature; new opt-in forced variant.
s = Path(p).read_text()
start = s.index("#[inline(always)]\npub fn select_in_place<G: GameState>(")
end = s.index("\n#[cfg(test)]", start)
old = s[start:end]
sig = old[: old.index("    scratch.reset_to_root();")]
wrapper = (
    sig
    + """    select_in_place_forced(root,scratch,c_puct,root_prior_noise,pw,max_depth,tt,quartz,exact_terminal_value,fpu_reduction,reserve_virtual_loss,par_ctrl,None)
}
"""
)
new = (
    old.replace(
        "pub fn select_in_place<G: GameState>(",
        "pub fn select_in_place_forced<G: GameState>(",
    )
    .replace(
        ") -> SelectInPlaceResult<G> {",
        "    forced_root: Option<usize>,\n) -> SelectInPlaceResult<G> {",
    )
    .replace("        |state, mv| {", "        forced_root,\n        |state, mv| {")
)
assert old.count("        |state, mv| {") == 1
Path(p).write_text(s[:start] + wrapper + "\n" + new + s[end:])
p = "src/mcts/mod.rs"
edit(p, "pub mod proof111;", "pub mod proof111;\npub mod reinvest114;")
edit(
    p,
    "    pub fn run_quartz(&self, ctrl: &mut QuartzController) -> SearchStats {",
    """    pub fn run_quartz(&self, ctrl: &mut QuartzController) -> SearchStats {""",
)  # same anchor
# new separate loop, no normal search mutation beyond best_move receipt.
edit(
    p,
    "    pub fn run_quartz_auto(",
    """    /// Origin114 opt-in: hard evaluator count, independent visit safety cap.
    /// Only invoked on fresh synchronous engines by execute_search.
    pub fn run_reinvest114(&self, ctrl:&mut QuartzController, cap:u32, mode:u32)-> &'static str {
        use reinvest114::{Arm,Cost,Receipt,Step};
        assert!((1..=5).contains(&mode));
        let cap=u64::from(cap.max(1));
        let visit_cap=(cap as u32).saturating_mul(4);
        ctrl.reset();
        self.par_ctrl.set_n_threads(1);
        self.par_ctrl.reset_for_search();
        self.selection_telemetry.reset();
        self.meta_tel.reset();
        let start=Instant::now();
        let initial_paid=self.evaluator_call_count();
        assert!(initial_paid<=cap);
        assert_eq!(self.root.n_total.load(Ordering::Acquire),0,"fresh search only");
        let legal=self.root_state.legal_move_count();
        let mut costs=vec![Cost::default();self.root.candidate_count()];
        let mut arms=Vec::<Arm>::with_capacity(costs.len());
        let mut steps=Vec::new();
        let mut scratch=SelectScratch::new(&self.root_state);
        let(mut epoch,mut snapshot)=self.quartz_snapshot();
        let reason=loop{
            arms.clear();
            arms.extend(self.root.read_edges().iter().map(Arm::from_edge));
            if arms.is_empty(){break "no_edges";}
            if reinvest114::exact_win(&arms).is_some(){break "exact_win";}
            if arms.len()==legal&&arms.iter().all(|a|a.exact.is_some()){break "all_exact";}
            let paid=self.evaluator_call_count();
            let t=self.root.n_total.load(Ordering::Acquire);
            if paid>=cap {break "nn_cap";}
            if t>=visit_cap {break "visit_cap";}
            let visible=self.config.pw.as_ref().map_or(arms.len(),|p|p.k(t).max(1).min(arms.len()));
            let before=reinvest114::recommend(&arms,mode);
            let forced=reinvest114::choose(&arms,&costs,visible,mode,t);
            self.refresh_quartz_snapshot_if_changed(&mut epoch,&mut snapshot);
            let qstate=self.qstate_from_snapshot(&snapshot);
            let sel=select::select_in_place_forced(&self.root,&mut scratch,self.config.c_puct,self.root_noise.as_deref(),self.config.pw.as_ref(),self.config.max_depth,&self.tt,qstate,self.config.exact_terminal_value,self.config.fpu_reduction,false,&self.par_ctrl,forced);
            if sel.path.is_empty(){scratch.reset_to_root();break "no_edges";}
            let idx=sel.path[0].edge_idx;
            if let Some(i)=forced{assert_eq!(i,idx);}
            if let Some(trace)=sel.root_selection_trace {self.selection_telemetry.record_root(trace);}
            let e=&self.root.read_edges()[idx];
            let prior=Arm::from_edge(e);
            let cost=costs[idx];
            let mv=self.root_state.move_to_idx(e.mv);
            // Compute diagnostics from the actual pre-backup materialized set,
            // including any newly revealed root edge. Forced selection uses
            // the earlier visible set, whose identity is preserved.
            let other=if idx<arms.len(){reinvest114::other_best(&arms,idx)}else{arms.iter().map(|a|a.q()).fold(-1.,f64::max)};
            let(kg,info)=reinvest114::scores(prior,other);
            let score=reinvest114::priority(mode,prior,other,cost);
            let leaf=if self.config.max_tt_size.map_or(true,|c|self.tt.size()<c){
                expand_and_evaluate_in_place(&sel.leaf,scratch.state_mut(),self.evaluator.as_ref(),&self.tt,self.config.pw.as_ref())
            }else{sel.leaf.terminal_value.unwrap_or(0.)};
            backprop::<G>(&sel.path,leaf);
            scratch.reset_to_root();
            let after=Arm::from_edge(&self.root.read_edges()[idx]);
            let nn=self.evaluator_call_count()-paid;
            assert!(nn<=1 && self.evaluator_call_count()<=cap);
            assert_eq!(after.n,prior.n+1);
            assert_eq!(self.root.n_total.load(Ordering::Acquire),t+1);
            costs[idx].attempts+=1;costs[idx].paid+=nn as u32;
            arms.clear();arms.extend(self.root.read_edges().iter().map(Arm::from_edge));
            let after_rec=reinvest114::recommend(&arms,mode);
            steps.push(Step{t,arm:idx,move_idx:mv,forced:u32::from(forced.is_some()),n_before:prior.n,n_after:after.n,w_before:prior.w,w_after:after.w,reward:after.w-prior.w,paid_before:paid,nn,q:prior.q(),cost_est:cost.estimate(),kg,info,score,exact:prior.exact.is_some(),recommend_before:before,recommend_after:after_rec,visible});
            if (t+1)%ctrl.cfg.check_interval.max(1)==0 {
                ctrl.update_elapsed(start.elapsed().as_millis() as u64);
                ctrl.update_stats(&self.root,None);
                let stats=ctrl.last_stats();
                epoch=self.store_quartz_stats(stats.clone());snapshot=Some(stats);
                self.refresh_par_ctrl();
                ctrl.mark_checked(t+1);
            }
        };
        ctrl.update_elapsed(start.elapsed().as_millis() as u64);
        ctrl.update_stats(&self.root,None);
        self.store_quartz_stats(ctrl.last_stats());
        arms.clear();arms.extend(self.root.read_edges().iter().map(Arm::from_edge));
        if let Some(idx)=reinvest114::recommend(&arms,mode){
            let mv=self.root_state.move_to_idx(self.root.read_edges()[idx].mv);
            *self.meta_tel.reinvest114.lock()=Some(Receipt{mode,cap,visit_cap,initial_paid,paid:self.evaluator_call_count(),visits:self.root.n_total.load(Ordering::Acquire),reason,recommended_idx:idx,move_idx:mv,known:arms.iter().filter(|a|a.exact.is_some()).count(),materialized:arms.len(),legal,steps});
        }
        reason
    }
    pub fn run_quartz_auto(""",
)
edit(
    p,
    "    pub fn best_move(&self) -> Option<G::Move> {",
    """    pub fn best_move(&self) -> Option<G::Move> {
        if let Some(r)=self.meta_tel.reinvest114.lock().as_ref(){
            return self.root.read_edges().get(r.recommended_idx).map(|e|e.mv);
        }""",
)
p = "src/mcts_server.rs"
edit(
    p,
    '                "acted": false,\n            })\n        }\n    }\n}\n\nstruct SearchExecutionOutcome',
    '                "reinvest114": &*engine.meta_tel.reinvest114.lock(),\n                "acted": false,\n            })\n        }\n    }\n}\n\nstruct SearchExecutionOutcome',
)
edit(
    p,
    """            let (effective_threads, auto_thread_reason) =
                if let Some(policy) = thread_spec.auto_policy {""",
    """            let reinvest_mode=engine.config.meta.map_or(0,|m|m.reinvest114_mode());
            let mut reinvest_stop=None;
            let (effective_threads, auto_thread_reason) =
                if reinvest_mode!=0 {
                    reinvest_stop=Some(engine.run_reinvest114(&mut ctrl,iters,reinvest_mode));
                    (1,Some("Origin114SerialResourceContract".to_string()))
                } else if let Some(policy) = thread_spec.auto_policy {""",
)
edit(
    p,
    """                stop_reason: policy_stop_reason
                    .unwrap_or_else(|| format!("{:?}", ctrl.last_stop_reason())),""",
    """                stop_reason: reinvest_stop.map(|s|format!("Reinvest114({s})")).or(policy_stop_reason)
                    .unwrap_or_else(|| format!("{:?}", ctrl.last_stop_reason())),""",
)
edit(
    "scripts/p2/p2bench.py",
    '    "T5": {"meta_cert": 16407},',
    '    "T5": {"meta_cert": 16407},\n    "A1V": {"meta_cert": 32768},\n    "B5V": {"meta_cert": 40983},\n    "B5Q": {"meta_cert": 73751},\n    "B5J": {"meta_cert": 139287},\n    "B5K": {"meta_cert": 270359},\n    "B5H": {"meta_cert": 532503},',
)
