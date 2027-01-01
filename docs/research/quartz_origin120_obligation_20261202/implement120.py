from pathlib import Path


def edit(p, a, b):
    p = Path(p)
    s = p.read_text()
    assert s.count(a) == 1, (p, a[:80], s.count(a))
    p.write_text(s.replace(a, b))


p = "src/mcts/proof111.rs"
edit(
    p,
    "/// Unsupported game/rule/terminal returns None to the original generic path.",
    Path("docs/research/quartz_origin120_obligation_20261202/native120.rs").read_text()
    + "\n/// Unsupported game/rule/terminal returns None to the original generic path.",
)
edit(
    p,
    "    #[test]\n    fn origin119_frontier_resume()",
    """    #[test]
    fn origin120_obligation_resume(){
        let mut rng=rand::rngs::StdRng::seed_from_u64(120);
        let mut distinct=0;
        for _ in 0..256{
            let mut g=Gomoku::new_with_win(7,4);
            for _ in 0..rng.gen_range(4..30){
                let ms=g.legal_moves();if ms.is_empty(){break;}
                let c=g.apply_move(ms[rng.gen_range(0..ms.len())]);if c.is_terminal(){break;}g=c;
            }
            let(a,b)=g.proof111_masks().unwrap();let old=prove(a,b,8,49).value.map(|x|x as i8);
            let mut traces=Vec::new();
            for goal in [-1,0,1]{
                let mut x=Frontier119::new(a,b,3);let mut y=Frontier119::new(a,b,3);
                x.run120(goal,64);y.run120(goal,16);y.run120(goal,48);
                assert_eq!(x.nodes,y.nodes);assert_eq!(x.work.queries,y.work.queries);assert_eq!(x.pair120(),y.pair120());
                assert!(x.work.queries<=64);
                if let Some(v)=old{assert_eq!(x.bounds(),[v,v]);}
                let [l,u]=x.bounds();let [p,m]=x.pair120();
                assert_eq!(p==0,l==1&&u==1);assert_eq!(m==0,l==-1&&u==-1);
                traces.push(x.trace120());
                y.run120(-goal,16);let [ll,uu]=y.bounds();assert!(l<=ll&&ll<=uu&&uu<=u);
            }
            if traces[0]!=traces[2]{distinct+=1;}
        }
        assert!(distinct>0);
        let mut draw=Frontier119::new(0,0,0);
        draw.nodes[0].queried=true;draw.nodes[0].lo=0;draw.nodes[0].hi=0;
        assert_eq!(draw.pair120(),[INF120;2]);assert_eq!(draw.run120(0,1),0);
    }
    #[test]
    fn origin119_frontier_resume()""",
)
p = "src/mcts/adaptive117.rs"
edit(
    p,
    "            kind: if f & (1 << 30) != 0 {\n                if f & (1 << 25) != 0 && f & (1 << 27) != 0 {",
    """            kind: if f & (1 << 30) != 0 {
                if f&(1<<26)!=0{
                    if f&(1<<25)!=0{11}else if f&(1<<27)!=0{12}else{10}
                }else if f & (1 << 25) != 0 && f & (1 << 27) != 0 {""",
)
edit(
    p,
    "    pub interval: [i8; 2],\n}",
    "    pub interval: [i8; 2],\n    pub work_before120:Option<[u32;2]>,\n    pub work_after120:Option<[u32;2]>,\n    pub score120:Option<f64>,\n}",
)
edit(
    p,
    "    pub slices119: Vec<Slice119>,",
    "    pub slices119: Vec<Slice119>,\n    pub trace120:Vec<[u64;3]>,",
)
edit(p, "    if policy.kind == 9 {", "    if policy.kind == 9 || policy.kind == 12 {")
edit(p, "        3..=9 => {", "        3..=12 => {")
edit(
    p,
    "        if let Some(k) = self.polarity118.filter(|k| *k >= 7) {",
    """        if let Some(k)=self.polarity118.filter(|k|*k>=10){self.prove120(a,b,moves,k);return;}
        if let Some(k) = self.polarity118.filter(|k| *k >= 7) {""",
)
edit(
    p,
    "                slices119: Vec::new(),",
    "                slices119: Vec::new(),\n                trace120:Vec::new(),",
)
edit(
    p,
    "                interval: bounds,\n            });",
    "                interval: bounds,\n                work_before120:None,work_after120:None,score120:None,\n            });",
)
edit(
    p,
    "                    slices119: std::mem::take(&mut slices[j]),",
    "                    slices119: std::mem::take(&mut slices[j]),\n                    trace120:Vec::new(),",
)
edit(
    p,
    "    pub fn overlay(&self, arms: &mut [Arm]) {",
    """    // Conditional readout value under a latent binary endpoint surrogate.
    // Not a calibrated probability of proof success.
    fn score120(arms:&[Arm],i:usize,g:i8,work:u32)->f64{
        if work==0||work>=proof111::INF120||arms[i].exact.is_some(){return 0.;}
        let r=crate::mcts::causal115::recommend(arms,false).unwrap();
        let s=-(g as f64);let p=(1.+s*arms[i].q())*0.5;
        let mut hypo=arms.to_vec();hypo[i].exact=Some(s);
        let rp=crate::mcts::causal115::recommend(&hypo,false).unwrap();
        p*(hypo[rp].q()-hypo[r].q()).max(0.)/(work as f64)
    }
    fn prove120(&mut self,a:u64,b:u64,moves:&[usize],kind:u32){
        use proof111::{Frontier119,INF120};
        let n=self.candidates.len();
        let mut trees:Vec<Option<Frontier119>>=(0..n).map(|_|None).collect();
        let mut slices:Vec<Vec<Slice119>>=(0..n).map(|_|Vec::new()).collect();
        let mut elapsed=vec![0u64;n];let mut ordinal=0;let mut budget=128u32;
        let mut done=vec![false;n];
        while budget>0{
            let mut arms:Vec<Arm>=self.base.arms.iter().map(|x|Arm{n:x.n,w:x.w,exact:x.exact,prior:x.prior}).collect();
            for (j,t) in trees.iter().enumerate(){
                if let Some(t)=t{
                    let [l,u]=t.root_bounds();if l==u{arms[self.candidates[j]].exact=Some(l as f64);}
                }
            }
            if arms.iter().any(|x|x.exact==Some(1.)){break;}
            let mut pick=None::<(usize,i8,u32,Option<f64>)>;
            if kind==12{
                let mut best=1./4096.;
                for (j,&i) in self.candidates.iter().enumerate(){
                    let pair=trees[j].as_ref().map_or([1,1],|t|t.pair120());
                    for (k,g) in [1,-1].into_iter().enumerate(){
                        let score=Self::score120(&arms,i,g,pair[k]);
                        if score>best{best=score;pick=Some((j,g,budget.min(8),Some(score)));}
                    }
                }
            }else{
                for j in 0..n{
                    if done[j]{continue;}
                    let pair=trees[j].as_ref().map_or([1,1],|t|t.pair120());
                    let g=if kind==10{0}else if j==0{1}else{-1};
                    let need=if g==0{pair[0].min(pair[1])}else{pair[usize::from(g==-1)]};
                    let before=trees[j].as_ref().map_or(0,|t|t.work.queries);
                    if need==0||need>=INF120||before>=64{done[j]=true;continue;}
                    pick=Some((j,g,(64-before).min(if before==0{16}else{48}),None));break;
                }
            }
            let Some((j,g,quantum,score))=pick else{break;};
            let i=self.candidates[j];let m=moves[i];assert_eq!((a|b)&(1<<m),0);
            let start=std::time::Instant::now();
            let t=trees[j].get_or_insert_with(||Frontier119::new(b,a|(1<<m),3));
            let before=t.work.queries;let wb=t.pair120();
            let paid=t.run120(g,quantum);assert!(paid>0&&paid<=budget);
            let bounds=t.root_bounds();let wa=t.pair120();
            elapsed[j]=elapsed[j].saturating_add(start.elapsed().as_nanos().min(u64::MAX as u128) as u64);
            slices[j].push(Slice119{ordinal,goal:g,budget:quantum,before,paid,interval:bounds,work_before120:Some(wb),work_after120:Some(wa),score120:score});ordinal+=1;budget-=paid;
            if bounds==[1,1]{break;}
        }
        for (j,t) in trees.into_iter().enumerate(){
            if let Some(t)=t{
                let i=self.candidates[j];let bounds=t.root_bounds();
                self.proofs.push(Branch{index:i,move_idx:moves[i],value:if bounds[0]==bounds[1]{Some(bounds[0])}else{None},goal118:None,interval119:Some(bounds),slices119:std::mem::take(&mut slices[j]),trace120:t.trace120(),work:t.work,elapsed_ns:elapsed[j]});
            }
        }
    }
    pub fn overlay(&self, arms: &mut [Arm]) {""",
)
# The actual snapshot includes prior? verified below by compile and tests.
p = "scripts/p2/p2bench.py"
base = 540057623 + 1073741824 + 67108864
flags = {"N120": base, "T120": base + 33554432, "A120": base + 134217728}
edit(
    p,
    '    "J119": {"meta_cert": 2016452631},',
    '    "J119": {"meta_cert": 2016452631},\n'
    + "\n".join(f'    "{k}": {{"meta_cert": {v}}},' for k, v in flags.items()),
)
