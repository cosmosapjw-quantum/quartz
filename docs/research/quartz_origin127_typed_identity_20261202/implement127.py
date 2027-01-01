from pathlib import Path


def edit(p, a, b):
    p = Path(p)
    s = p.read_text()
    assert s.count(a) == 1, (p, a[:100], s.count(a))
    p.write_text(s.replace(a, b))


d = Path("docs/research/quartz_origin127_typed_identity_20261202")
Path("src/mcts/identity127.rs").write_text((d / "identity127.rs").read_text())
p = "src/game.rs"
edit(
    p,
    "    /// 전체 행동 공간 크기 (NN 정책 출력 차원)",
    """    /// Opt-in exact evaluator-state identity for the scoped TT127 experiment.
    /// None leaves the existing table and all other games unchanged.
    fn identity127(&self)->Option<(u8,[u64;3])>{None}

    /// 전체 행동 공간 크기 (NN 정책 출력 차원)""",
)
p = "src/games/gomoku.rs"
edit(
    p,
    "    recent_move_len: u8,\n}",
    "    recent_move_len: u8,\n    identity127_mode:u8,\n}",
)
edit(
    p,
    "            recent_move_len: 0,",
    "            recent_move_len: 0,\n            identity127_mode:0,",
)
edit(
    p,
    "    /// BQ++ Phase 5: dimension accessor for the tactical sentinel.",
    """    pub(crate) fn configure127(&mut self,mode:u8,canonical:bool){
        assert!(self.size==7&&self.win_len==4&&mode<=3);
        self.identity127_mode=mode;
        if canonical {
            self.occupied[..self.move_count as usize].sort_unstable();
            self.last_move=None;
        }
    }
    /// BQ++ Phase 5: dimension accessor for the tactical sentinel.""",
)
edit(
    p,
    "    fn hash(&self) -> u64 {\n        self.hash\n    }",
    """    fn hash(&self) -> u64 {
        self.hash
    }
    fn identity127(&self)->Option<(u8,[u64;3])>{
        if self.identity127_mode==0{return None;}
        let (a,b)=self.proof111_masks().expect("scoped Gomoku7 identity");
        let (a,b)=if self.current_player==1{(a,b)}else{(b,a)};
        let mut h=u64::from(self.current_player==-1)<<42;
        for (j,&m) in self.recent_moves[..self.recent_move_len as usize].iter().rev().enumerate(){
            h|=(u64::from(m)+1)<<(6*j);
        }
        Some((self.identity127_mode,[a,b,h]))
    }""",
)
p = "src/mcts/mod.rs"
edit(p, "mod prefix125;", "mod prefix125;\npub(crate) mod identity127;")
edit(
    p,
    "        let hash = root_state.tt_hash();\n        let tv =",
    "        let identity=root_state.identity127();\n        let tv =",
)
edit(
    p,
    "        let root = tt.get_or_create(hash, tv);",
    """        let hash=tt.key127(root_state.tt_hash(),identity,tv);
        let root = tt.get_or_create(hash, tv);
        tt.bind127(&root,identity,tv);""",
)
p = "src/mcts/tt.rs"
edit(
    p,
    "    proof112_cache: std::sync::OnceLock<crate::mcts::proof111::ProofCache>,",
    "    proof112_cache: std::sync::OnceLock<crate::mcts::proof111::ProofCache>,\n    identity127:std::sync::OnceLock<parking_lot::Mutex<super::identity127::Audit>>,",
)
edit(
    p,
    "            proof112_cache:std::sync::OnceLock::new(),",
    "            proof112_cache:std::sync::OnceLock::new(),\n            identity127:std::sync::OnceLock::new(),",
)
edit(
    p,
    "    pub fn new() -> Self {\n        Self::new_enabled(true)\n    }",
    """    pub fn new() -> Self {
        Self::new_enabled(true)
    }
    pub(crate) fn key127(&self,old:u64,id:Option<(u8,[u64;3])>,tv:Option<f32>)->u64{
        if let Some((mode,k))=id{
            self.identity127.get_or_init(||parking_lot::Mutex::new(super::identity127::Audit::new(mode))).lock().resolve(mode,k,old,tv)
        }else{old}
    }
    pub(crate) fn bind127(&self,node:&ArenaRef<MctsNode<M>>,id:Option<(u8,[u64;3])>,tv:Option<f32>){
        if let Some((_,k))=id{
            self.identity127.get().unwrap().lock().bind(ArenaRef::as_ptr(node) as usize,k,tv,node.terminal_value,node.is_expanded());
        }
    }
    pub(crate) fn visit127(&self,node:&ArenaRef<MctsNode<M>>,id:Option<(u8,[u64;3])>){
        if let Some((_,k))=id{
            self.identity127.get().unwrap().lock().visit(ArenaRef::as_ptr(node) as usize,k,node.terminal_value,node.is_expanded());
        }
    }
    pub(crate) fn snapshot127(&self)->Option<super::identity127::Stats>{
        self.identity127.get().map(|s|s.lock().snapshot())
    }""",
)
# For the scope, mode127 is serial only. Bind after get_or_create batch and before publish edges.
p = "src/mcts/expand.rs"
edit(
    p,
    "    let mut lookups = SmallVec::<[TtLookup<G::Move>; 64]>::with_capacity(n_pending);",
    """    let mut lookups = SmallVec::<[TtLookup<G::Move>; 64]>::with_capacity(n_pending);
    let mut ids127=SmallVec::<[(u8,[u64;3]);64]>::new();
    let track127=state.identity127().is_some();""",
)
edit(
    p,
    "        let child_hash = state.tt_hash();",
    "        let old_hash = state.tt_hash();\n        let id127=if track127{state.identity127()}else{None};",
)
edit(p, "        tt.prefetch(child_hash);", "        tt.prefetch(old_hash);")
edit(
    p,
    "        state.undo_move(undo);\n\n        move_priors.push((mv, prior));",
    """        let child_hash=tt.key127(old_hash,id127,tv);
        if let Some(id)=id127{ids127.push(id);}
        state.undo_move(undo);

        move_priors.push((mv, prior));""",
)
edit(
    p,
    "    for ((mv, prior), lookup) in move_priors.into_iter().zip(lookups.into_iter()) {",
    "    for (idx,((mv, prior), lookup)) in move_priors.into_iter().zip(lookups.into_iter()).enumerate() {",
)
edit(
    p,
    "        pending.push(PendingEdge { mv, prior, child });",
    "        if track127{tt.bind127(&child,Some(ids127[idx]),lookup.terminal_value);}\n        pending.push(PendingEdge { mv, prior, child });",
)
p = "src/mcts/select.rs"
edit(
    p,
    "    loop {\n        if cur_node.terminal_value.is_some()",
    "    loop {\n        tt.visit127(&cur_node,cur_state.identity127());\n        if cur_node.terminal_value.is_some()",
)
p = "src/mcts_server.rs"
edit(
    p,
    '            let state = if line.contains("\\"moves126\\""){',
    '            let mut state = if line.contains("\\"moves126\\""){',
)
edit(
    p,
    """            }else{Gomoku::from_board_12(7, 4, &board_12, player_12)};
            let cfg = apply_search_profile(""",
    """            }else{Gomoku::from_board_12(7, 4, &board_12, player_12)};
            let mode127=jint(line,"tt127").unwrap_or(0);
            if !(0..=3).contains(&mode127)||(mode127!=0&&n_threads!=1){
                return SearchCommandReply::Json(serde_json::json!({"error":"tt127 requires mode0..3 and serial search"}));
            }
            state.configure127(mode127 as u8,jbool(line,"canonical127").unwrap_or(false));
            let cfg = apply_search_profile(""",
)
edit(
    p,
    """            if let Some(meta) = result.get("meta").cloned() {
                if let Some(rb) = result.get_mut("realized_budget").and_then(|v| v.as_object_mut()) {""",
    """            if let Some(audit)=engine.tt.snapshot127(){
                if !result["meta"].is_object(){result["meta"]=serde_json::json!({});}
                result["meta"]["tt127"]=serde_json::json!(audit);
            }
            if let Some(meta) = result.get("meta").cloned() {
                if let Some(rb) = result.get_mut("realized_budget").and_then(|v| v.as_object_mut()) {""",
)
