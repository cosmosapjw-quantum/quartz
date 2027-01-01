from pathlib import Path


def edit(p, a, b):
    p = Path(p)
    s = p.read_text()
    assert s.count(a) == 1, (p, a[:100], s.count(a))
    p.write_text(s.replace(a, b))


p = "src/mcts/proof111.rs"
edit(
    p,
    "    pub cache_misses: u64,",
    """    pub cache_misses: u64,
    /// Full-window scans plus active window enumerations; not CPU cycles.
    pub window_visits: u64,
    pub shared_children: u64,""",
)
edit(p, "    n_triples: usize,", "    n_triples: usize,\n    triple_ids: u128,")
edit(p, "        n_triples: 0,", "        n_triples: 0,\n        triple_ids: 0,")
edit(
    p,
    "    for &w in WINDOWS.iter() {",
    "    for (i, &w) in WINDOWS.iter().enumerate() {",
)
edit(
    p,
    "                p.triples[p.n_triples] = e;\n                p.n_triples += 1;",
    "                p.triples[p.n_triples] = e;\n                p.n_triples += 1;\n                p.triple_ids |= 1u128 << i;",
)
edit(
    p,
    "#[inline]\nfn allowed(p: &Profile)",
    """// Each bit identifies one geometric window, not an already deduplicated threat.
static INCIDENCE: LazyLock<[u128;49]> = LazyLock::new(|| {
    let mut out=[0u128;49];
    for (i,&w) in WINDOWS.iter().enumerate() {
        let mut e=w;
        while e!=0 {out[pop(&mut e)] |= 1u128<<i;}
    }
    out
});
fn pop128(x:&mut u128)->usize {let i=x.trailing_zeros() as usize;*x&=*x-1;i}
type Classes=[[u128;5];2];
fn classify(a:u64,b:u64)->Classes {
    let mut c=[[0u128;5];2];
    let e=BOARD&!(a|b);
    for (i,&w) in WINDOWS.iter().enumerate(){
        let j=(w&e).count_ones() as usize;
        if w&b==0 {c[0][j]|=1u128<<i;}
        if w&a==0 {c[1][j]|=1u128<<i;}
    }
    c
}
fn child_classes(c:&Classes,m:usize)->Classes {
    let i=INCIDENCE[m];
    let mut out=[[0u128;5];2];
    for j in 0..5 {
        out[0][j]=c[1][j]&!i;
        out[1][j]=(c[0][j]&!i)|if j<4 {c[0][j+1]&i}else{0};
    }
    out
}
fn materialize(c:&Classes,a:u64,b:u64)->(Profile,u64) {
    let e=BOARD&!(a|b);
    let mut p=Profile{empty:e,own:0,opp:0,adj:[0;49],opp_adj:[0;49],
        triples:[0;88],n_triples:0,triple_ids:c[0][3]};
    let mut work=0;
    for side in 0..2 {
        let mut w=c[side][1];
        while w!=0 {
            let mask=WINDOWS[pop128(&mut w)]&e;
            if side==0 {p.own|=mask;} else {p.opp|=mask;}
            work+=1;
        }
        let mut w=c[side][2];
        while w!=0 {
            let mut mask=WINDOWS[pop128(&mut w)]&e;
            let i=pop(&mut mask);let j=pop(&mut mask);
            let adj=if side==0 {&mut p.adj}else{&mut p.opp_adj};
            adj[i]|=1<<j;adj[j]|=1<<i;
            work+=1;
        }
    }
    let mut w=p.triple_ids;
    while w!=0 {
        p.triples[p.n_triples]=WINDOWS[pop128(&mut w)]&e;
        p.n_triples+=1;work+=1;
    }
    (p,work)
}
/// Local immutable parent classification, one per expansion batch.
pub struct SiblingProfile{a:u64,b:u64,classes:Classes}
impl SiblingProfile{
    pub fn new<G:GameState>(s:&G)->Option<Self>{
        let g=(s as &dyn std::any::Any).downcast_ref::<Gomoku>()?;
        if g.is_terminal(){return None;}
        let(a,b)=g.proof111_masks()?;
        Some(Self{a,b,classes:classify(a,b)})
    }
    pub fn evaluate_child(&self,m:usize,mode:u32)->Receipt{
        assert!(mode==9||mode==10);
        let mb=1u64<<m;debug_assert_eq!((self.a|self.b)&mb,0);
        let(a,b)=(self.b,self.a|mb);
        let (p,work)=materialize(&child_classes(&self.classes,m),a,b);
        prove_profile(a,b,mode,49,p,work,true)
    }
}
#[inline]
fn allowed(p: &Profile)""",
)
edit(
    p,
    "/// modes 1=F2, 2=F3, 3=F5 lexical, 4=M5 screened/ranked,",
    """/// Sparse continuation: vertex deletion cannot create a fork, and only
/// triple windows incident to m can add an edge.
fn delta_sparse(p:&Profile,m:usize,r:u64,forks:u64,out:&mut Receipt)->bool{
    out.delta_checks+=1;
    let mb=1u64<<m;
    let remain=p.empty&!(mb|r);
    let pressure=p.opp_adj[r.trailing_zeros() as usize]&!mb;
    if pressure.count_ones()>=2 {out.pressure_rejects+=1;return false;}
    let allowed=if pressure!=0 {pressure}else{remain};
    let mut xs=allowed&forks;
    while xs!=0 {if (p.adj[pop(&mut xs)]&remain).count_ones()>=2{return true;}}
    let mut ts=p.triple_ids&INCIDENCE[m];
    let mut added=[0u64;49];
    while ts!=0 {
        out.triple_checks+=1;
        let t=WINDOWS[pop128(&mut ts)]&p.empty;
        if t&r!=0 {continue;}
        let mut e=t&!mb;let i=pop(&mut e);let j=pop(&mut e);
        for (x,y) in [(i,j),(j,i)] {
            if allowed&(1u64<<x)!=0 {
                added[x]|=1u64<<y;
                if ((p.adj[x]&remain)|added[x]).count_ones()>=2{return true;}
            }
        }
    }
    false
}
/// modes 1=F2, 2=F3, 3=F5 lexical, 4=M5 screened/ranked,""",
)
edit(
    p,
    """    assert!((1..=6).contains(&mode));
    let p = profile(a, b, mode >= 2, mode >= 4, mode >= 5);
    let mut out = Receipt {
        value: shallow(&p, mode >= 2),
        profiles: 1,
        ..Receipt::default()
    };""",
    """    assert!((1..=6).contains(&mode)||mode==8);
    let p = profile(a, b, mode >= 2, mode >= 4, mode >= 5);
    prove_profile(a,b,mode,cap,p,88,false)
}
fn prove_profile(a:u64,b:u64,mode:u32,cap:u64,p:Profile,work:u64,shared:bool)->Receipt{
    let mut out = Receipt {
        value: shallow(&p, mode >= 2),
        profiles: 1,
        window_visits:work,
        shared_children:u64::from(shared),
        ..Receipt::default()
    };""",
)
edit(
    p,
    """    if p.opp != 0 {
        out.profiles += 1;""",
    """    if p.opp != 0 {
        out.profiles += 1;
        out.window_visits += 88;""",
)
edit(
    p,
    """    for &(m, r, _) in cs[..n].iter().take(cap as usize) {
        let success = if mode >= 5 {
            delta_win(&p, m, r, &mut out)""",
    """    let sparse=mode==8||mode==10;
    let forks=if sparse&&n>0 {p.adj.iter().enumerate().fold(0u64,|z,(i,v)|z|if v.count_ones()>=2 {1<<i}else{0})}else{0};
    for &(m, r, _) in cs[..n].iter().take(cap as usize) {
        let success = if sparse {
            delta_sparse(&p,m,r,forks,&mut out)
        } else if mode >= 5 {
            delta_win(&p, m, r, &mut out)""",
)
edit(
    p,
    """            out.probes += 1;
            out.profiles += 1;""",
    """            out.probes += 1;
            out.profiles += 1;
            out.window_visits += 88;""",
)
edit(
    p,
    "    Some(prove(a, b, mode, if mode == 6 { 49 } else { CAP }))",
    "    let mode=match mode {9=>6,10=>8,x=>x};\n    Some(prove(a, b, mode, if mode == 6||mode==8 { 49 } else { CAP }))",
)
edit(
    p,
    "    #[test]\n    fn origin111_matches_old_and_reference()",
    """    #[test]
    fn origin113_sibling_and_sparse_exact() {
        let mut rng=rand::rngs::StdRng::seed_from_u64(113);
        let mut checked=0;
        let mut sparse_checks=0;
        for _ in 0..600 {
            let mut g=Gomoku::new_with_win(7,4);
            for _ in 0..rng.gen_range(2..30) {
                let legal=g.legal_moves();
                if legal.is_empty(){break;}
                let next=g.apply_move(legal[rng.gen_range(0..legal.len())]);
                if next.is_terminal(){break;}
                g=next;
            }
            let s=SiblingProfile::new(&g).unwrap();
            for m in g.legal_moves() {
                let child=g.apply_move(m);
                let (a,b)=child.proof111_masks().unwrap();
                assert_eq!(child_classes(&s.classes,m),classify(a,b));
                if child.is_terminal(){continue;}
                let (p,_)=materialize(&child_classes(&s.classes,m),a,b);
                let q=profile(a,b,true,true,true);
                assert_eq!((p.empty,p.own,p.opp,p.adj,p.opp_adj,p.triple_ids),(q.empty,q.own,q.opp,q.adj,q.opp_adj,q.triple_ids));
                assert_eq!(p.triples[..p.n_triples],q.triples[..q.n_triples]);
                let e=prove(a,b,6,49);
                let v=prove(a,b,8,49);
                let w=s.evaluate_child(m,9);
                let t=s.evaluate_child(m,10);
                for z in [v,w,t] {
                    assert_eq!((z.value,z.candidates,z.delta_checks,z.pressure_rejects),(e.value,e.candidates,e.delta_checks,e.pressure_rejects));
                }
                assert_eq!(w.triple_checks,e.triple_checks);
                assert_eq!(t.triple_checks,v.triple_checks);
                assert!(v.triple_checks<=e.triple_checks);
                sparse_checks+=t.delta_checks;
                checked+=1;
            }
        }
        assert!(checked>10000&&sparse_checks>0);
        eprintln!("origin113 checked children={checked} actual_sparse_checks={sparse_checks}");
        assert!(SiblingProfile::new(&Gomoku::new_with_win(9,5)).is_none());
    }
    #[test]
    fn origin111_matches_old_and_reference()""",
)
edit(
    "src/mcts/meta.rs",
    "pub const META_R5:u32=2048;",
    "pub const META_R5:u32=2048;\npub const META_S5:u32=4096;\npub const META_B5:u32=8192;\npub const META_T5:u32=16384;",
)
edit(
    "src/mcts/meta.rs",
    "(META_F2|META_F3|META_F5|META_M5|META_D5|META_E5|META_R5)",
    "(META_F2|META_F3|META_F5|META_M5|META_D5|META_E5|META_R5|META_S5|META_B5|META_T5)",
)
edit(
    "src/mcts/meta.rs",
    "META_R5=>7,_=>0",
    "META_R5=>7,META_S5=>8,META_B5=>9,META_T5=>10,_=>0",
)
edit(
    "src/mcts/tt.rs", "proof111_stats: [AtomicU64;12]", "proof111_stats: [AtomicU64;15]"
)
edit(
    "src/mcts/tt.rs",
    "r.cache_hits,r.cache_misses])",
    "r.cache_hits,r.cache_misses,r.window_visits,r.shared_children,0])",
)
edit(
    "src/mcts/tt.rs",
    "    pub fn proof111_snapshot(&self) -> [u64;12] {",
    """    pub fn record_proof113_parent(&self) {
        self.proof111_stats[12].fetch_add(88,Ordering::Relaxed);
        self.proof111_stats[14].fetch_add(1,Ordering::Relaxed);
    }
    pub fn proof111_snapshot(&self) -> [u64;15] {""",
)
edit(
    "src/mcts/expand.rs",
    """    for i in planned_start..actual {
        let (mv, prior) = candidates[i];
        let undo = state.apply_move_in_place(mv);""",
    """    let mode=tt.proof111_mode();
    let shared=if n_pending>=2&&(mode==9||mode==10) {
        crate::mcts::proof111::SiblingProfile::new(state)
    }else{None};
    if shared.is_some(){tt.record_proof113_parent();}
    for i in planned_start..actual {
        let (mv, prior) = candidates[i];
        let move_idx=if shared.is_some(){state.move_to_idx(mv)}else{0};
        let undo = state.apply_move_in_place(mv);""",
)
edit(
    "src/mcts/expand.rs",
    """            let mode=tt.proof111_mode();
            if mode!=0 {
                if let Some(r)=tt.evaluate_proof111(state,mode) {""",
    """            if let Some(s)=&shared {
                let r=s.evaluate_child(move_idx,mode);
                tt.record_proof111(r);
                r.value
            } else if mode!=0 {
                if let Some(r)=tt.evaluate_proof111(state,mode) {""",
)
edit(
    "src/mcts_server.rs",
    "delta_checks,pressure_rejects,triple_checks,cache_hits,cache_misses]=engine.tt.proof111_snapshot()",
    "delta_checks,pressure_rejects,triple_checks,cache_hits,cache_misses,window_visits,shared_children,shared_parents]=engine.tt.proof111_snapshot()",
)
edit(
    "src/mcts_server.rs",
    '"cache_hits":cache_hits,"cache_misses":cache_misses})',
    '"cache_hits":cache_hits,"cache_misses":cache_misses,"window_visits":window_visits,"shared_children":shared_children,"shared_parents":shared_parents})',
)
edit(
    "scripts/p2/p2bench.py",
    '    "R5": {"meta_cert": 2071},',
    '    "R5": {"meta_cert": 2071},\n    "S5": {"meta_cert": 4119},\n    "B5": {"meta_cert": 8215},\n    "T5": {"meta_cert": 16407},',
)
