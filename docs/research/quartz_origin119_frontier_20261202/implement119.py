from pathlib import Path


def edit(p, a, b):
    p = Path(p)
    s = p.read_text()
    assert s.count(a) == 1, (p, a[:80], s.count(a))
    p.write_text(s.replace(a, b))


p = "src/mcts/proof111.rs"
src = Path("docs/research/quartz_origin119_frontier_20261202/native119.rs").read_text()
anchor = "/// Unsupported game/rule/terminal returns None to the original generic path."
edit(p, anchor, src + "\n" + anchor)
edit(
    p,
    "    #[test]\n    fn origin118_goal_polarity_bounds()",
    """    #[test]
    fn origin119_frontier_resume(){
        let mut rng=rand::rngs::StdRng::seed_from_u64(119);
        for _ in 0..192{
            let mut g=Gomoku::new_with_win(7,4);
            for _ in 0..rng.gen_range(4..30){
                let ms=g.legal_moves();if ms.is_empty(){break;}
                let c=g.apply_move(ms[rng.gen_range(0..ms.len())]);
                if c.is_terminal(){break;}g=c;
            }
            let(a,b)=g.proof111_masks().unwrap();
            let old=prove(a,b,8,49).value.map(|x|x as i8);
            for goal in [-1,0,1]{
                let mut x=Frontier119::new(a,b,3);let mut y=Frontier119::new(a,b,3);
                x.run(goal,64);y.run(goal,16);y.run(goal,48);
                assert_eq!(x.nodes,y.nodes);assert_eq!(x.work.queries,y.work.queries);
                assert_eq!(x.work.forced_skips,y.work.forced_skips);
                assert_eq!(x.work.e5_window_visits,y.work.e5_window_visits);
                assert!(x.work.queries<=64);
                if let Some(v)=old{assert_eq!(x.bounds(),[v,v]);}
                let [l,u]=y.bounds();y.run(-goal,16);let [ll,uu]=y.bounds();
                assert!(l<=ll&&ll<=uu&&uu<=u);
            }
        }
    }
    #[test]
    fn origin118_goal_polarity_bounds()""",
)
p = "src/mcts/adaptive117.rs"
edit(
    p,
    "                if f & (1 << 25) != 0 {\n                    4",
    """                if f&(1<<25)!=0&&f&(1<<27)!=0{7}
                else if f&(1<<25)!=0&&f&(1<<28)!=0{8}
                else if f&(1<<27)!=0&&f&(1<<28)!=0{9}
                else if f & (1 << 25) != 0 {
                    4""",
)
edit(
    p,
    "#[derive(Debug, Serialize)]\npub struct Branch {",
    """#[derive(Debug, Serialize)]
pub struct Slice119 {
    pub ordinal:usize,pub goal:i8,pub budget:u32,pub before:u32,pub paid:u32,pub interval:[i8;2],
}
#[derive(Debug, Serialize)]
pub struct Branch {""",
)
edit(
    p,
    "    pub goal118: Option<i8>,",
    "    pub goal118: Option<i8>,\n    pub interval119:Option<[i8;2]>,\n    pub slices119:Vec<Slice119>,",
)
edit(
    p,
    "    pub polarity118: Option<u32>,",
    "    pub polarity118: Option<u32>,\n    pub incumbent119:Option<usize>,",
)
edit(
    p,
    "    candidates.truncate(2);",
    """    let incumbent119=if policy.kind>=7{crate::mcts::causal115::recommend(arms,false)}else{None};
    if policy.kind==9 {
        if let Some(i)=incumbent119{
            if let Some(j)=candidates.iter().position(|&x|x==i){candidates.swap(0,j);}
        }
    }
    candidates.truncate(2);""",
)
edit(p, "        3..=6 => {", "        3..=9 => {")
edit(
    p,
    "        proofs: Vec::new(),\n        polarity118:",
    "        proofs: Vec::new(),\n        incumbent119,\n        polarity118:",
)
edit(
    p,
    "        assert_eq!(self.action, 3);\n        for (j, &i)",
    """        assert_eq!(self.action, 3);
        if let Some(k)=self.polarity118.filter(|k|*k>=7){self.prove119(a,b,moves,k);return;}
        for (j, &i)""",
)
edit(
    p,
    "                goal118,\n                work,",
    "                goal118,\n                interval119:None,\n                slices119:Vec::new(),\n                work,",
)
edit(
    p,
    "    pub fn overlay(&self, arms: &mut [Arm]) {",
    """    fn prove119(&mut self,a:u64,b:u64,moves:&[usize],kind:u32){
        use proof111::Frontier119;
        let n=self.candidates.len();
        let mut trees:Vec<Option<Frontier119>>=(0..n).map(|_|None).collect();
        let mut slices:Vec<Vec<Slice119>>=(0..n).map(|_|Vec::new()).collect();
        let mut elapsed=vec![0u64;n];let mut ordinal=0;
        let mut goals:Vec<i8>=(0..n).map(|j|match kind{
            7=>0,8=>if j==0{1}else{-1},
            _=>if Some(self.candidates[j])==self.incumbent119{1}else{-1},
        }).collect();
        let mut done=vec![false;n];let mut budget=128u32;let mut turn=0usize;
        while budget>0&&done.iter().any(|x|!*x){
            let j=if kind==9{let j=turn%n;turn+=1;j}else{done.iter().position(|x|!*x).unwrap()};
            if done[j]{continue;}
            let i=self.candidates[j];let m=moves[i];assert_eq!((a|b)&(1<<m),0);
            // Upper bound exclusion is exact, not a probability cutoff.
            if kind==9{
                let best_lower=self.base.arms.iter().map(|x|x.exact.map_or(-1,|v|v as i8))
                    .chain(trees.iter().filter_map(|t|t.as_ref().map(|x|x.root_bounds()[0]))).max().unwrap_or(-1);
                if trees[j].as_ref().is_some_and(|t|t.root_bounds()[1]<best_lower){done[j]=true;continue;}
            }
            let start=std::time::Instant::now();
            let t=trees[j].get_or_insert_with(||Frontier119::new(b,a|(1<<m),3));
            let before=t.work.queries;
            let quantum=if kind==9{budget.min(16)}else{(64-before).min(if before==0{16}else{48})};
            if quantum==0{done[j]=true;continue;}
            let paid=t.run(goals[j],quantum);let bounds=t.root_bounds();
            elapsed[j]=elapsed[j].saturating_add(start.elapsed().as_nanos().min(u64::MAX as u128) as u64);
            slices[j].push(Slice119{ordinal,goal:goals[j],budget:quantum,before,paid,interval:bounds});ordinal+=1;
            budget-=paid;
            if bounds==[1,1]{break;}
            if bounds[0]==bounds[1]{done[j]=true;continue;}
            if kind==9 {
                if paid<quantum {
                    if goals[j]!=0{goals[j]=0;}else{done[j]=true;}
                }
            }else if paid<quantum||t.work.queries>=64{done[j]=true;}
        }
        for (j,t) in trees.into_iter().enumerate(){
            if let Some(t)=t{
                let i=self.candidates[j];let bounds=t.root_bounds();
                self.proofs.push(Branch{index:i,move_idx:moves[i],value:if bounds[0]==bounds[1]{Some(bounds[0])}else{None},goal118:None,interval119:Some(bounds),slices119:std::mem::take(&mut slices[j]),work:t.work,elapsed_ns:elapsed[j]});
            }
        }
    }
    pub fn overlay(&self, arms: &mut [Arm]) {""",
)
p = "scripts/p2/p2bench.py"
base = 540057623 + 1073741824
flags = {
    "G119": base + 33554432 + 134217728,
    "D119": base + 33554432 + 268435456,
    "J119": base + 134217728 + 268435456,
}
edit(
    p,
    '    "X118": {"meta_cert": 1882234903},',
    '    "X118": {"meta_cert": 1882234903},\n'
    + "\n".join(f'    "{k}": {{"meta_cert": {v}}},' for k, v in flags.items()),
)
