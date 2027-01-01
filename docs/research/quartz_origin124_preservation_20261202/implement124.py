from pathlib import Path


def edit(p, a, b):
    p = Path(p)
    s = p.read_text()
    assert s.count(a) == 1, (p, a[:100], s.count(a))
    p.write_text(s.replace(a, b))


d = Path("docs/research/quartz_origin124_preservation_20261202")
p = "src/mcts/proof111.rs"
edit(
    p,
    "    pub cache_misses121: u32,",
    "    pub cache_misses121: u32,\n    pub table_nodes124:u64,\n    pub table_checks124:u32,",
)
edit(
    p,
    "/// Unsupported game/rule/terminal returns None to the original generic path.",
    (d / "native124.rs").read_text()
    + "\n/// Unsupported game/rule/terminal returns None to the original generic path.",
)
edit(
    p,
    "    #[test]\n    fn origin121_cache_exact_identity()",
    """    #[test]
    fn origin124_incremental_and_bounds(){
        let mut rng=rand::rngs::StdRng::seed_from_u64(124);
        let mut tested=0;
        for _ in 0..256{
            let mut g=Gomoku::new_with_win(7,4);
            for _ in 0..rng.gen_range(4..40){
                let ms=g.legal_moves();if ms.is_empty(){break;}
                let c=g.apply_move(ms[rng.gen_range(0..ms.len())]);if c.is_terminal(){break;}g=c;
            }
            let(a,b)=g.proof111_masks().unwrap();
            for goal in [-1,1]{
                let mut x=Frontier119::new(a,b,3);let mut y=Frontier119::new(a,b,3);
                x.run120(goal,16);y.run124(goal,16);
                assert_eq!(x.nodes,y.nodes);assert_eq!(x.pair120(),y.pair120());assert_eq!(x.work.queries,y.work.queries);
                let possible=y.possible124(48);
                x.run120(goal,48);y.run124(goal,48);
                assert_eq!(x.nodes,y.nodes);assert_eq!(x.work.queries,y.work.queries);assert_eq!(x.pair120(),y.pair120());
                let [l,u]=x.root_bounds();let mask=if l!=u{1}else{match l{-1=>2,0=>4,1=>8,_=>unreachable!()}};
                assert_ne!(possible&mask,0);
                assert!(y.work.table_nodes124>=y.work.queries as u64);
                tested+=1;
            }
        }
        assert_eq!(tested,512);
    }
    #[test]
    fn origin121_cache_exact_identity()""",
)
p = "src/mcts/adaptive117.rs"
edit(
    p,
    "            kind: if f & (1 << 31) != 0 {",
    "            kind: if f&(1<<31)!=0&&f&(1<<30)!=0{32+((f>>25)&7)}else if f & (1 << 31) != 0 {",
)
edit(
    p,
    "    pub second123: Option<Second123>,",
    "    pub second123: Option<Second123>,\n    pub checks124:Vec<Check124>,\n    pub guard_ns124:u64,",
)
edit(
    p,
    "    let bin123 = if policy.kind >= 24 {",
    "    let bin123 = if (24..=29).contains(&policy.kind) {",
)
edit(p, "        3..=15 => {", "        3..=15 | 32..=34 => {")
edit(
    p,
    "        second123: None,",
    "        second123: None,\n        checks124:Vec::new(),guard_ns124:0,",
)
edit(
    p,
    "        assert_eq!(self.action, 3);",
    "        assert_eq!(self.action, 3);\n        if let Some(k)=self.polarity118.filter(|k|(32..=34).contains(k)){self.prove124(a,b,moves,k);return;}",
)
edit(
    p,
    "#[derive(Debug, Serialize)]\npub struct Decision {",
    """#[derive(Debug, Serialize)]
pub struct Check124{
    pub index:usize,pub before:u32,pub work:[u32;2],pub possible:u8,
    pub suffix:Option<usize>,pub suffix_possible:u8,pub reason:u8,pub stop_suffix:bool,
}
const VALUES124:[Option<f64>;4]=[None,Some(-1.),Some(0.),Some(1.)];
// Enumerate a conservative superset, including the baseline early win.
// A return of 2 is decision irrelevance, not proof-result equivalence.
fn redundant124(arms:&mut [Arm],i:usize,vs:u8,j:Option<usize>,ws:u8)->u8{
    if vs==1{return 1;}
    assert!(arms[i].exact.is_none()&&j.is_none_or(|k|arms[k].exact.is_none()));
    for (b,w) in VALUES124.into_iter().enumerate(){
        if ws&(1<<b)==0{continue;}
        if let Some(k)=j{arms[k].exact=w;}
        let omit=crate::mcts::causal115::recommend(arms,false);
        for (a,v)in VALUES124.into_iter().enumerate(){
            if vs&(1<<a)==0{continue;}
            arms[i].exact=v;
            if let Some(k)=j{arms[k].exact=if v==Some(1.){None}else{w};}
            let r=crate::mcts::causal115::recommend(arms,false);
            if r!=omit{
                arms[i].exact=None;if let Some(k)=j{arms[k].exact=None;}return 0;
            }
        }
        arms[i].exact=None;if let Some(k)=j{arms[k].exact=None;}
    }
    2
}
#[derive(Debug, Serialize)]
pub struct Decision {""",
)
edit(
    p,
    "    // Fixed intervention recipes. No learned model observes alternative outcomes.",
    """    fn prove124(&mut self,a:u64,b:u64,moves:&[usize],kind:u32){
        let mut arms:Vec<Arm>=self.base.arms.iter().map(|x|Arm{n:x.n,w:x.w,exact:x.exact,prior:x.prior}).collect();
        let draw=(a|b).count_ones()+4>=49;
        let mut ordinal=0usize;
        for (j,&i) in self.candidates.iter().enumerate(){
            if arms.iter().any(|x|x.exact==Some(1.)){break;}
            let m=moves[i];assert_eq!((a|b)&(1<<m),0);
            let start=std::time::Instant::now();
            let mut t=proof111::Frontier119::new(b,a|(1<<m),3);
            let mut slices=Vec::new();let mut stop_suffix=false;
            let g=if j==0{1}else{-1};
            for quantum in [16u32,48]{
                let before=t.work.queries;let wb=t.pair120();
                let need=wb[usize::from(g==-1)];
                if need==0||need>=proof111::INF120{break;}
                if before>0&&kind>=33{
                    let tick=std::time::Instant::now();
                    let possible=t.possible124(64-before);
                    let suffix=self.candidates.get(j+1).copied();
                    let suffix_possible=if suffix.is_some(){1|2|8|if draw{4}else{0}}else{1};
                    let reason=if possible==1{1}else if kind==34{redundant124(&mut arms,i,possible,suffix,suffix_possible)}else{0};
                    // If the omitted branch might end in a win, redundancy
                    // implies all suffix completions (including NONE) give the
                    // same move. Omit the suffix too, avoiding extra work.
                    stop_suffix=reason==2&&possible&8!=0&&suffix.is_some();
                    self.checks124.push(Check124{index:i,before,work:wb,possible,suffix,suffix_possible,reason,stop_suffix});
                    self.guard_ns124=self.guard_ns124.saturating_add(tick.elapsed().as_nanos().min(u64::MAX as u128) as u64);
                    if reason!=0{break;}
                }
                let paid=t.run124(g,quantum);assert!(paid>0);
                let bounds=t.root_bounds();let wa=t.pair120();
                slices.push(Slice119{ordinal,goal:g,budget:quantum,before,paid,interval:bounds,work_before120:Some(wb),work_after120:Some(wa),score120:None,prob121:None,cost121:None});
                ordinal+=1;
                if bounds[0]==bounds[1]{break;}
            }
            let bounds=t.root_bounds();let value=if bounds[0]==bounds[1]{Some(bounds[0])}else{None};
            if let Some(v)=value{arms[i].exact=Some(v as f64);}
            self.proofs.push(Branch{index:i,move_idx:m,value,goal118:None,interval119:Some(bounds),slices119:slices,trace120:t.trace120(),work:t.work,elapsed_ns:start.elapsed().as_nanos().min(u64::MAX as u128) as u64});
            if stop_suffix{break;}
        }
    }
    // Fixed intervention recipes. No learned model observes alternative outcomes.""",
)
edit(
    p,
    "    #[test]\n    fn dynamic123_state_and_mask()",
    """    #[test]
    fn preservation124_early_win_and_ties(){
        let mut a=[Arm{n:12,w:0.,exact:None,prior:0.},Arm{n:4,w:0.,exact:None,prior:0.}];
        assert_eq!(redundant124(&mut a,0,1|8,Some(1),1|2),2);
        assert_eq!(redundant124(&mut a,0,1|2,Some(1),1|8),0);
        assert_eq!(redundant124(&mut a,1,1|2,None,1),2);
        assert!(a.iter().all(|x|x.exact.is_none()));
        a[0].n=4;
        assert_eq!(redundant124(&mut a,1,1|2,None,1),0);
        assert_eq!(redundant124(&mut a,0,1|8,None,1),0);
        assert!(a.iter().all(|x|x.exact.is_none()));
    }
    #[test]
    fn dynamic123_state_and_mask()""",
)
p = "scripts/p2/p2bench.py"
flags = {
    a + "124": 540057623 + (1 << 31) + (1 << 30) + (i << 25)
    for i, a in enumerate("WKI")
}
edit(
    p,
    '    "H123": {"meta_cert": 3123748887},',
    '    "H123": {"meta_cert": 3123748887},\n'
    + "\n".join(f'    "{k}": {{"meta_cert": {v}}},' for k, v in flags.items()),
)
