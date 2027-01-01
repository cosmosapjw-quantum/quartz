from pathlib import Path


def edit(p, a, b):
    p = Path(p)
    s = p.read_text()
    assert s.count(a) == 1, (p, a[:100], s.count(a))
    p.write_text(s.replace(a, b))


p = "src/mcts/select.rs"
edit(
    p,
    "    forced_root: Option<usize>,\n    mut apply_selected_move: F,",
    "    forced_root: Option<usize>,\n    prune_root_loss:bool,\n    mut apply_selected_move: F,",
)
edit(
    p,
    "        for (idx, edge) in edges.iter().enumerate() {\n            if depth==0 && forced_root.is_some_and(|i|i<n_edges&&i!=idx){continue;}",
    """        let exclude_loss=depth==0&&prune_root_loss&&forced_root.is_none()&&edges.iter().any(|e|e.child.terminal_value!=Some(1.));
        let mut selected_any=false;
        for (idx, edge) in edges.iter().enumerate() {
            if depth==0 && forced_root.is_some_and(|i|i<n_edges&&i!=idx){continue;}
            if exclude_loss&&edge.child.terminal_value==Some(1.){continue;}""",
)
edit(
    p,
    "            if (depth==0&&forced_root==Some(idx))||idx == 0 || should_replace_best(best_score, best_idx, score, idx) {\n                best_idx = idx;",
    "            if !selected_any||(depth==0&&forced_root==Some(idx))||idx == 0 || should_replace_best(best_score, best_idx, score, idx) {\n                selected_any=true;\n                best_idx = idx;",
)
# With no exclusion/force, selected_any first iteration is exactly idx==0.
edit(
    p,
    "        None,\n        |state, mv| state.apply_move_in_place_no_undo(mv),",
    "        None,\n        false,\n        |state, mv| state.apply_move_in_place_no_undo(mv),",
)
s = Path(p).read_text()
a = s.index("#[inline(always)]\npub fn select_in_place_forced")
z = s.index("\n#[cfg(test)]", a)
old = s[a:z]
sig = old[: old.index("    scratch.reset_to_root();")]
wrapper = (
    sig
    + """    select_in_place_filtered(root,scratch,c_puct,root_prior_noise,pw,max_depth,tt,quartz,exact_terminal_value,fpu_reduction,reserve_virtual_loss,par_ctrl,forced_root,false)
}
"""
)
new = (
    old.replace(
        "pub fn select_in_place_forced<G: GameState>(",
        "pub fn select_in_place_filtered<G: GameState>(",
    )
    .replace(
        "    forced_root: Option<usize>,\n)",
        "    forced_root: Option<usize>,\n    prune_root_loss:bool,\n)",
    )
    .replace(
        "        forced_root,\n        |state, mv| {",
        "        forced_root,\n        prune_root_loss,\n        |state, mv| {",
    )
)
assert "        prune_root_loss," in new
Path(p).write_text(s[:a] + wrapper + "\n" + new + s[z:])
p = "src/mcts/reinvest114.rs"
edit(
    p,
    "    pub visible: usize,",
    "    pub visible: usize,\n    pub eligible_nonloss115:bool,",
)
edit(
    p,
    "    pub steps: Vec<Step>,",
    "    pub steps: Vec<Step>,\n    pub policy115:Option<crate::mcts::causal115::Policy>,",
)
p = "src/mcts/mod.rs"
edit(p, "pub mod reinvest114;", "pub mod reinvest114;\npub mod causal115;")
edit(
    p,
    "        let cap=u64::from(cap.max(1));\n        let visit_cap=(cap as u32).saturating_mul(4);",
    """        let policy115=self.config.meta.and_then(|m|causal115::Policy::from_flags(m.flags));
        let fixed=policy115.is_some_and(|p|p.fixed);
        let raw=policy115.is_some_and(|p|p.raw);
        let prune=policy115.is_some_and(|p|p.prune);
        let requested=cap.max(1);
        let cap=u64::from(requested)+u64::from(fixed);
        let visit_cap=if fixed{requested}else{requested.saturating_mul(4)};
        let rec=|arms:&[Arm]|if policy115.is_some(){causal115::recommend(arms,raw)}else{reinvest114::recommend(arms,mode)};""",
)
edit(
    p,
    '            if reinvest114::exact_win(&arms).is_some(){break "exact_win";}\n            if arms.len()==legal&&arms.iter().all(|a|a.exact.is_some()){break "all_exact";}',
    '            if !raw&&reinvest114::exact_win(&arms).is_some(){break "exact_win";}\n            if !raw&&arms.len()==legal&&arms.iter().all(|a|a.exact.is_some()){break "all_exact";}',
)
edit(
    p,
    '            if paid>=cap {break "nn_cap";}\n            if t>=visit_cap {break "visit_cap";}',
    '            if !fixed&&paid>=cap {break "nn_cap";}\n            if t>=visit_cap {break "visit_cap";}',
)
edit(
    p,
    "            let before=reinvest114::recommend(&arms,mode);",
    "            let before=rec(&arms);",
)
edit(
    p,
    "let sel=select::select_in_place_forced(&self.root,&mut scratch,self.config.c_puct,self.root_noise.as_deref(),self.config.pw.as_ref(),self.config.max_depth,&self.tt,qstate,self.config.exact_terminal_value,self.config.fpu_reduction,false,&self.par_ctrl,forced);",
    "let sel=select::select_in_place_filtered(&self.root,&mut scratch,self.config.c_puct,self.root_noise.as_deref(),self.config.pw.as_ref(),self.config.max_depth,&self.tt,qstate,self.config.exact_terminal_value,self.config.fpu_reduction,false,&self.par_ctrl,forced,prune);",
)
edit(
    p,
    "            let idx=sel.path[0].edge_idx;\n            if let Some(i)=forced{assert_eq!(i,idx);}",
    """            let idx=sel.path[0].edge_idx;
            let edges=self.root.read_edges();
            let actual_visible=self.config.pw.as_ref().map_or(edges.len(),|p|p.k(t).max(1).min(edges.len()));
            let eligible_nonloss115=edges[..actual_visible].iter().any(|e|e.child.terminal_value!=Some(1.));
            if prune&&eligible_nonloss115{assert_ne!(edges[idx].child.terminal_value,Some(1.));}
            if let Some(i)=forced{assert_eq!(i,idx);}""",
)
edit(
    p,
    "            let after_rec=reinvest114::recommend(&arms,mode);",
    "            let after_rec=rec(&arms);",
)
edit(
    p,
    "recommend_after:after_rec,visible});",
    "recommend_after:after_rec,visible,eligible_nonloss115});",
)
edit(
    p,
    "        if let Some(idx)=reinvest114::recommend(&arms,mode){",
    "        if let Some(idx)=rec(&arms){",
)
edit(
    p,
    "materialized:arms.len(),legal,steps});",
    "materialized:arms.len(),legal,steps,policy115});",
)
edit(
    "scripts/p2/p2bench.py",
    '    "B5H": {"meta_cert": 532503},',
    '    "B5H": {"meta_cert": 532503},\n    "F0": {"meta_cert": 7381015},\n    "F1": {"meta_cert": 3186711},\n    "N0": {"meta_cert": 5283863},\n    "N1": {"meta_cert": 1089559},\n    "PF": {"meta_cert": 11575319},\n    "PN": {"meta_cert": 9478167},',
)
# verify literal flags against Python generated experiment contract before any run.
