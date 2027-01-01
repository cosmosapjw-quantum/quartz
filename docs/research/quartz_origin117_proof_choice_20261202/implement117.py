from pathlib import Path


def edit(p, a, b):
    p = Path(p)
    s = p.read_text()
    assert s.count(a) == 1, (p, a[:100], s.count(a))
    p.write_text(s.replace(a, b))


p = "src/mcts/proof111.rs"
edit(
    p,
    "/// Unsupported game/rule/terminal returns None to the original generic path.",
    """/// Origin117 local exact proof. A query is one terminal/E5 oracle call;
/// budget exhaustion and partial AND-nodes never imply a solved value.
#[derive(Clone,Copy,Debug,Default,serde::Serialize)]
pub struct LocalProofWork117{
    pub queries:u32,pub terminal_window_visits:u64,pub e5_window_visits:u64,
    pub delta_checks:u64,pub triple_checks:u64,
}
fn local_leaf117(a:u64,b:u64,cap:u32,w:&mut LocalProofWork117)->Option<Option<i8>>{
    if w.queries>=cap{return None;}
    w.queries+=1;
    for &x in WINDOWS.iter(){
        w.terminal_window_visits+=1;
        if a&x==x{return Some(Some(1));}
        if b&x==x{return Some(Some(-1));}
    }
    if a|b==BOARD{return Some(Some(0));}
    let r=prove(a,b,8,49);
    w.e5_window_visits+=r.window_visits;
    w.delta_checks+=r.delta_checks;
    w.triple_checks+=r.triple_checks;
    Some(r.value.map(|x|x as i8))
}
fn local_node117(a:u64,b:u64,depth:u8,cap:u32,w:&mut LocalProofWork117)->Option<i8>{
    let v=local_leaf117(a,b,cap,w)?;
    if v.is_some()||depth==0{return v;}
    let mut rem=BOARD&!(a|b);
    let mut unknown=0u64;let mut best=-1i8;
    while rem!=0{
        let m=1u64<<pop(&mut rem);
        match local_leaf117(b,a|m,cap,w)?{
            Some(-1)=>return Some(1),
            Some(v)=>best=best.max(-v),
            None=>unknown|=m,
        }
    }
    if unknown==0{return Some(best);}
    if depth==1{return None;}
    let mut unresolved=false;
    while unknown!=0{
        if w.queries>=cap{return None;}
        let m=1u64<<pop(&mut unknown);
        match local_node117(b,a|m,depth-1,cap,w){
            Some(-1)=>return Some(1),
            Some(v)=>best=best.max(-v),
            None=>unresolved=true,
        }
    }
    if unresolved{None}else{Some(best)}
}
pub(crate) fn local_proof117(a:u64,b:u64,depth:u8,cap:u32)->(Option<i8>,LocalProofWork117){
    debug_assert_eq!(a&b,0);
    let mut w=LocalProofWork117::default();
    let v=local_node117(a,b,depth,cap,&mut w);
    (v,w)
}

/// Unsupported game/rule/terminal returns None to the original generic path.""",
)
edit(
    p,
    "    #[test]\n    fn origin111_matches_old_and_reference()",
    """    #[test]
    fn origin117_local_proof_bounds(){
        let mut rng=rand::rngs::StdRng::seed_from_u64(117);
        let mut checked=0;
        for _ in 0..256{
            let mut g=Gomoku::new_with_win(7,4);
            for _ in 0..rng.gen_range(4..36){
                let moves=g.legal_moves();
                if moves.is_empty(){break;}
                let c=g.apply_move(moves[rng.gen_range(0..moves.len())]);
                if c.is_terminal(){break;}g=c;
            }
            let(a,b)=g.proof111_masks().unwrap();
            let old=prove(a,b,8,49).value.map(|x|x as i8);
            let(v,w)=local_proof117(a,b,2,64);
            assert!(w.queries<=64);
            if old.is_some(){assert_eq!(old,v);}
            let mut refv=None;let mut all=true;let mut best=-1;
            for m in g.legal_moves(){
                let c=g.apply_move(m);
                let (x,y)=c.proof111_masks().unwrap();
                let u=local_leaf117(x,y,1,&mut LocalProofWork117::default()).unwrap();
                match u {Some(-1)=>{refv=Some(1);break;},Some(x)=>best=best.max(-x),None=>all=false}
            }
            if refv.is_none()&&all{refv=Some(best);}
            let(u,w)=local_proof117(a,b,1,64);
            if old.is_none(){assert_eq!(u,refv);}
            if u.is_some(){assert_eq!(u,v);}
            assert!(w.queries<=64);
            assert_eq!(local_proof117(a,b,2,0).0,None);
            checked+=1;
        }
        assert_eq!(checked,256);
    }
    #[test]
    fn origin111_matches_old_and_reference()""",
)
p = "src/mcts/reinvest114.rs"
edit(
    p,
    "    pub decision116:Option<crate::mcts::adaptive116::Decision>,",
    "    pub decision116:Option<crate::mcts::adaptive116::Decision>,\n    pub policy117:Option<crate::mcts::adaptive117::Policy>,\n    pub decision117:Option<crate::mcts::adaptive117::Decision>,",
)
p = "src/mcts/mod.rs"
edit(p, "pub mod adaptive116;", "pub mod adaptive116;\npub mod adaptive117;")
edit(
    p,
    "        let mut decision116:Option<adaptive116::Decision>=None;",
    """        let mut decision116:Option<adaptive116::Decision>=None;
        let root_masks117=(&self.root_state as &dyn std::any::Any).downcast_ref::<crate::games::Gomoku>().and_then(|g|g.proof111_masks());
        let policy117=self.config.meta.and_then(|m|adaptive117::Policy::from_flags(m.flags)).filter(|_|root_masks117.is_some());
        let mut decision117:Option<adaptive117::Decision>=None;""",
)
edit(
    p,
    "            if t==16&&decision116.is_none(){",
    """            if t==16&&decision117.is_none(){
                if let Some(p)=policy117{
                    let mut d=adaptive117::decide(&arms,&costs,visible,legal,paid,p,requested);
                    let action=d.action;
                    if action==3{
                        let (a,b)=root_masks117.unwrap();
                        let moves:Vec<usize>=self.root.read_edges().iter().map(|e|self.root_state.move_to_idx(e.mv)).collect();
                        d.prove(a,b,&moves);
                        decision117=Some(d);
                        assert_eq!(self.evaluator_call_count(),paid);
                        break "proof117";
                    }
                    decision117=Some(d);
                    if action==0&&requested>16{break "adaptive117_stop";}
                }
            }
            if t==16&&decision116.is_none(){""",
)
edit(
    p,
    "            let forced=focused.or_else(||reinvest114::choose(&arms,&costs,visible,mode,t));",
    """            let focused117=decision117.as_ref().filter(|d|d.action==2&&(16..18).contains(&t))
                .and_then(|d|d.base.focus).filter(|&i|i<visible&&arms[i].exact.is_none());
            let forced=focused117.or(focused).or_else(||reinvest114::choose(&arms,&costs,visible,mode,t));""",
)
edit(
    p,
    "        arms.clear();arms.extend(self.root.read_edges().iter().map(Arm::from_edge));\n        if let Some(idx)=rec(&arms){",
    """        arms.clear();arms.extend(self.root.read_edges().iter().map(Arm::from_edge));
        if let Some(d)=&decision117{d.overlay(&mut arms);}
        if let Some(idx)=rec(&arms){""",
)
edit(
    p,
    "materialized:arms.len(),legal,steps,policy115,policy116,decision116});",
    "materialized:arms.len(),legal,steps,policy115,policy116,decision116,policy117,decision117});",
)
p = "scripts/p2/p2bench.py"
base = 3186711 + 536870912
flags = {
    "P117": base,
    "C117": base,
    "F117": base + 134217728,
    "B117": base + 33554432,
    "A117": base + 268435456,
}
edit(
    p,
    '    "U116": {"meta_cert": 120627223},',
    '    "U116": {"meta_cert": 120627223},\n'
    + "\n".join(f'    "{k}": {{"meta_cert": {v}}},' for k, v in flags.items()),
)
