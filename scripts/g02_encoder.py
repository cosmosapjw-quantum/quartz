"""Construct only an offline plane encoder. The candidate always serves the actual searches."""
from pathlib import Path
p=Path('src/mcts/coevol166.rs')
src=p.read_text()
hook='pub(crate) fn cli(args: &[String]) {'
assert src.count(hook)==1
extra=r'''
fn emit_position<G: GameState>(lane:&str,mut s:G, indices:&[usize]) {
    for &i in indices {
        assert!(!s.is_terminal());
        let m=s.idx_to_move(i).unwrap();
        assert!(s.legal_moves().contains(&m));
        s=s.apply_move(m);
    }
    let legal: Vec<_>=s.legal_moves().into_iter().map(|m|s.move_to_idx(m)).collect();
    println!("{}",json!({"lane":lane,"player":s.current_player(),"legal":legal,"n_actions":s.num_actions(),"planes":s.encode_planes(),"finished":s.is_terminal(),"outcome_p1":if s.is_terminal(){s.outcome()*s.current_player() as f32}else{0.0}}));
}
'''
ext=r'''
    if args[0]=="planes" {
        for line in std::io::stdin().lock().lines(){
            let (lane,ms):(String,Vec<usize>)=serde_json::from_str(&line.unwrap()).unwrap();
            dispatch_lane!(lane.as_str(),emit_position,&ms);
        }
        return;
    }
'''
p.write_text(src.replace(hook,extra+hook+ext))
