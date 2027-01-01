from pathlib import Path


def edit(p, a, b):
    p = Path(p)
    s = p.read_text()
    assert s.count(a) == 1, (p, a[:80], s.count(a))
    p.write_text(s.replace(a, b))


p = "src/mcts/proof111.rs"
edit(
    p,
    "pub struct LocalProofWork117 {\n    pub queries: u32,",
    "pub struct LocalProofWork117 {\n    pub queries: u32,\n    pub classification_window_visits:u64,\n    pub forced_skips:u64,\n    pub ordering_candidates:u64,",
)
edit(
    p,
    "/// Unsupported game/rule/terminal returns None to the original generic path.",
    """// Origin118: the exact same leaf predicate, with incremental window classes.
fn goal_leaf118(a:u64,b:u64,c:&Classes,cap:u32,w:&mut LocalProofWork117)->Option<Option<i8>>{
    if w.queries>=cap{return None;}
    w.queries+=1;
    if c[0][0]!=0{return Some(Some(1));}
    if c[1][0]!=0{return Some(Some(-1));}
    if a|b==BOARD{return Some(Some(0));}
    let(p,n)=materialize(c,a,b);
    let r=prove_profile(a,b,8,49,p,n,true);
    w.e5_window_visits+=r.window_visits;w.delta_checks+=r.delta_checks;w.triple_checks+=r.triple_checks;
    Some(r.value.map(|v|v as i8))
}
// The incoming state is already queried and UNKNOWN; do not buy it twice.
fn goal_expand118(a:u64,b:u64,c:&Classes,g:i8,depth:u8,cap:u32,w:&mut LocalProofWork117)->bool{
    if depth==0||w.queries>=cap{return false;}
    let e=BOARD&!(a|b);
    let mut ids=c[1][1];let mut opp=0u64;
    while ids!=0{opp|=WINDOWS[pop128(&mut ids)]&e;}
    debug_assert_eq!(c[0][1],0);
    debug_assert!(opp.count_ones()<=1);
    let mut mask=if opp!=0{
        w.forced_skips+=u64::from(e.count_ones()-1);opp
    }else{e};
    let mut order=[(0usize,0u32,0u32);49];let mut n=0;
    while mask!=0{
        let m=pop(&mut mask);let i=INCIDENCE[m];
        order[n]=(m,(c[0][2]&i).count_ones(),(c[0][3]&i).count_ones());n+=1;
    }
    w.ordering_candidates+=n as u64;
    order[..n].sort_unstable_by(|x,y|y.1.cmp(&x.1).then(y.2.cmp(&x.2)).then(x.0.cmp(&y.0)));
    let mut unknown=[0usize;49];let mut u=0;
    for &(m,_,_) in &order[..n]{
        let cc=child_classes(c,m);
        let v=match goal_leaf118(b,a|(1<<m),&cc,cap,w){Some(v)=>v,None=>return false};
        match v{
            Some(-1) if g==1=>return true,
            Some(x) if g==-1&&x!=1=>return false,
            None=>{unknown[u]=m;u+=1;},
            _=>{}
        }
    }
    if u==0{return g==-1;}
    if depth==1{return false;}
    for &m in &unknown[..u]{
        let cc=child_classes(c,m);
        let yes=goal_expand118(b,a|(1<<m),&cc,-g,depth-1,cap,w);
        if g==1&&yes{return true;}
        if g==-1&&!yes{return false;}
    }
    g==-1
}
pub(crate) fn local_goal118(a:u64,b:u64,goal:i8,depth:u8,cap:u32)->(Option<i8>,LocalProofWork117){
    assert!(goal==1||goal==-1);debug_assert_eq!(a&b,0);
    let mut w=LocalProofWork117::default();
    if cap==0{return(None,w);}
    let c=classify(a,b);w.classification_window_visits=88;
    let yes=match goal_leaf118(a,b,&c,cap,&mut w){
        Some(Some(v))=>v==goal,
        Some(None)=>goal_expand118(a,b,&c,goal,depth,cap,&mut w),
        None=>false,
    };
    (if yes{Some(goal)}else{None},w)
}

/// Unsupported game/rule/terminal returns None to the original generic path.""",
)
edit(
    p,
    "    #[test]\n    fn origin117_local_proof_bounds()",
    """    #[test]
    fn origin118_goal_polarity_bounds(){
        let mut rng=rand::rngs::StdRng::seed_from_u64(118);
        for _ in 0..256{
            let mut g=Gomoku::new_with_win(7,4);
            for _ in 0..rng.gen_range(4..30){
                let ms=g.legal_moves();if ms.is_empty(){break;}
                let c=g.apply_move(ms[rng.gen_range(0..ms.len())]);
                if c.is_terminal(){break;}g=c;
            }
            let(a,b)=g.proof111_masks().unwrap();
            let old=prove(a,b,8,49).value.map(|x|x as i8);
            let(u,c)=local_goal118(a,b,1,3,64);let(v,d)=local_goal118(a,b,-1,3,64);
            assert!(c.queries<=64&&d.queries<=64);
            assert!(u.is_none()||v.is_none());
            if old==Some(1){assert_eq!(u,old);}
            if old==Some(-1){assert_eq!(v,old);}
            for goal in [-1,1]{
                assert_eq!(local_goal118(a,b,goal,3,0).0,None);
                let (x,w)=local_goal118(a,b,goal,0,1);
                assert_eq!(x,old.filter(|&k|k==goal));assert_eq!(w.queries,1);
            }
        }
    }
    #[test]
    fn origin117_local_proof_bounds()""",
)
p = "src/mcts/adaptive117.rs"
edit(
    p,
    "kind: if f & (1 << 25) != 0 {",
    """kind: if f&(1<<30)!=0{
                if f&(1<<25)!=0{4}else if f&(1<<27)!=0{5}else{6}
            }else if f & (1 << 25) != 0 {""",
)
edit(
    p,
    "    pub value: Option<i8>,",
    "    pub value: Option<i8>,\n    pub goal118:Option<i8>,",
)
edit(
    p,
    "    pub proofs: Vec<Branch>,",
    "    pub proofs: Vec<Branch>,\n    pub polarity118:Option<u32>,",
)
edit(
    p,
    "        3 => {\n            if available[3] {",
    "        3..=6 => {\n            if available[3] {",
)
edit(
    p,
    "        proofs: Vec::new(),",
    "        proofs: Vec::new(),\n        polarity118:if policy.kind>=4{Some(policy.kind)}else{None},",
)
edit(
    p,
    "        for &i in &self.candidates {",
    "        for (j,&i) in self.candidates.iter().enumerate() {",
)
edit(
    p,
    "            let (v, work) = proof111::local_proof117(b, a | (1 << m), 2, 64);",
    """            let goal118=self.polarity118.map(|p|if p==4||(p==6&&j==1){-1}else{1});
            let(v,work)=if let Some(goal)=goal118{
                proof111::local_goal118(b,a|(1<<m),goal,3,64)
            }else{proof111::local_proof117(b,a|(1<<m),2,64)};""",
)
edit(
    p,
    "                value,\n                work,",
    "                value,\n                goal118,\n                work,",
)
p = "scripts/p2/p2bench.py"
base = 540057623 + 1073741824
flags = {"V118": base + 33554432, "R118": base + 134217728, "X118": base + 268435456}
edit(
    p,
    '    "A117": {"meta_cert": 808493079},',
    '    "A117": {"meta_cert": 808493079},\n'
    + "\n".join(f'    "{k}": {{"meta_cert": {v}}},' for k, v in flags.items()),
)
