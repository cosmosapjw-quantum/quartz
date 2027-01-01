from pathlib import Path


def edit(p, a, b):
    p = Path(p)
    s = p.read_text()
    assert s.count(a) == 1, (p, a[:100], s.count(a))
    p.write_text(s.replace(a, b))


p = "quartz/torch_inference_runtime.py"
edit(
    p,
    """    batch_np = coerce_batch_features(batch_features)
    if hasattr(model, "predict"):""",
    """    batch_np = coerce_batch_features(batch_features)
    memo126 = getattr(model, "_quartz_memo126", None)
    key126 = None
    if memo126 is not None:
        if not _compile_disabled() or not _is_cpu_device(device) or hasattr(model, "predict"):
            raise ValueError("memo126 requires frozen eager CPU torch inference")
        key126, cached126 = memo126.lookup(model, device, batch_np)
        if cached126 is not None:
            return cached126
    if hasattr(model, "predict"):""",
)
edit(
    p,
    """        vals_np = vals_batch.cpu().numpy()
    return probs_batch, vals_np""",
    """        vals_np = vals_batch.cpu().numpy()
    if memo126 is not None:
        memo126.finish(key126, probs_batch, vals_np)
    return probs_batch, vals_np""",
)
p = "scripts/p2/p2bench.py"
edit(
    p,
    "    def move(self, board, player):",
    "    def move(self, board, player, state_meta=None):",
)
edit(
    p,
    '        res = self.client.search_move(board, player, self.cfg.get("penalty_mode", "GatedRefresh"))',
    """        res = self.client.search_move(board, player, self.cfg.get("penalty_mode", "GatedRefresh"), state_meta=state_meta)""",
)
p = "src/mcts_server.rs"
edit(
    p,
    "fn handle_search_nn(line: &str) -> SearchCommandReply {",
    """// Origin126 optional full history contract; absent field preserves old
// board-only reconstruction. Do not silently substitute on a bad history.
fn restore_gomoku7_history126(line:&str)->Result<Gomoku,String>{
    let req:serde_json::Value=serde_json::from_str(line).map_err(|_|"invalid history126 json")?;
    let hist=req.get("moves126").and_then(|v|v.as_array()).ok_or("moves126 must be an array")?;
    let board=req.get("board").and_then(|v|v.as_array()).ok_or("history126 board required")?;
    let player=req.get("player").and_then(|v|v.as_i64()).ok_or("history126 player required")?;
    if board.len()!=49||hist.len()>=49||!(player==1||player==-1){return Err("invalid history126 board length or player".into());}
    let mut expected=Vec::with_capacity(49);
    for x in board{
        expected.push(match x.as_i64(){Some(0)=>0,Some(1)=>1,Some(-1)=>2,_=>return Err("invalid history126 board cell".into())});
    }
    let mut g=Gomoku::new_with_win(7,4);let mut seen=[false;49];
    for x in hist{
        let m=x.as_u64().filter(|v|*v<49).ok_or("invalid history126 move")? as usize;
        if seen[m]||g.is_terminal(){return Err("duplicate or post-terminal history126 move".into());}
        seen[m]=true;g.apply_move_in_place(m);
    }
    if g.current_player() as i64!=player||g.board_state_record()!=expected||g.is_terminal(){
        return Err("history126 board/player mismatch or terminal root".into());
    }
    Ok(g)
}

fn handle_search_nn(line: &str) -> SearchCommandReply {""",
)
edit(
    p,
    """            let state = Gomoku::from_board_12(7, 4, &board_12, player_12);
            let cfg = apply_search_profile(""",
    """            let state = if line.contains("\\"moves126\\""){
                match restore_gomoku7_history126(line){
                    Ok(g)=>g,Err(e)=>return SearchCommandReply::Json(serde_json::json!({"error":e})),
                }
            }else{Gomoku::from_board_12(7, 4, &board_12, player_12)};
            let cfg = apply_search_profile(""",
)
