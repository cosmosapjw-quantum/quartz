from pathlib import Path
import json


def edit(p, a, b):
    p = Path(p)
    s = p.read_text()
    assert s.count(a) == 1, (p, a[:80], s.count(a))
    p.write_text(s.replace(a, b))


d = Path("docs/research/quartz_origin121_calibration_20261202")
m = json.loads((d / "MODEL121.json").read_text())
Path("src/mcts/calibration121_table.rs").write_text(
    "// Frozen historical actual A120 slice fit. Outcome -1,0,+1,unknown, mean cost.\nconst MODEL121:[[f64;5];72]=[\n"
    + ",\n".join(
        "    [" + ", ".join(format(v, ".17e") for v in row) + "]" for row in m["table"]
    )
    + "\n];\n"
)
p = "src/mcts/proof111.rs"
edit(
    p,
    "pub struct LocalProofWork117 {\n    pub queries: u32,",
    "pub struct LocalProofWork117 {\n    pub queries: u32,\n    pub cache_hits121:u32,\n    pub cache_misses121:u32,",
)
edit(
    p,
    "pub(crate) struct Frontier119 {",
    """// Frozen exact ordered-mask leaf procedure. Per-root request, shared across
// branch trees; a cached UNKNOWN is a value, not a missing key.
pub(crate) type Memo121=std::rc::Rc<std::cell::RefCell<std::collections::HashMap<(u64,u64),Option<i8>>>>;
pub(crate) struct Frontier119 {""",
)
edit(
    p,
    "    nodes: Vec<Node119>,\n    pub work: LocalProofWork117,",
    "    nodes: Vec<Node119>,\n    pub work: LocalProofWork117,\n    cache121:Option<Memo121>,",
)
edit(
    p,
    "            nodes: vec![Node119::new(a, b, classify(a, b), depth)],\n            work,",
    "            nodes: vec![Node119::new(a, b, classify(a, b), depth)],\n            work,\n            cache121:None,",
)
edit(
    p,
    "    pub fn bounds(&self) -> [i8; 2] {",
    """    pub fn with_cache121(a:u64,b:u64,depth:u8,memo:Memo121)->Self{
        let mut s=Self::new(a,b,depth);s.cache121=Some(memo);s
    }
    pub fn bounds(&self) -> [i8; 2] {""",
)
edit(
    p,
    '        let v = goal_leaf118(t.a, t.b, &t.c, cap, &mut self.work).expect("admitted query");',
    """        let v=if let Some(cache)=&self.cache121{
            let key=(t.a,t.b);
            let hit=cache.borrow().get(&key).copied();
            if let Some(v)=hit{
                self.work.queries+=1;self.work.cache_hits121+=1;v
            }else{
                let v=goal_leaf118(t.a,t.b,&t.c,cap,&mut self.work).expect("admitted query");
                self.work.cache_misses121+=1;
                cache.borrow_mut().insert(key,v);v
            }
        }else{goal_leaf118(t.a,t.b,&t.c,cap,&mut self.work).expect("admitted query")};""",
)
edit(
    p,
    "    #[test]\n    fn origin120_obligation_resume()",
    """    #[test]
    fn origin121_cache_exact_identity(){
        let memo:Memo121=Default::default();
        let mut rng=rand::rngs::StdRng::seed_from_u64(121);
        let mut unknown=0;
        for _ in 0..128{
            let mut g=Gomoku::new_with_win(7,4);
            for _ in 0..rng.gen_range(4..20){
                let ms=g.legal_moves();if ms.is_empty(){break;}
                let c=g.apply_move(ms[rng.gen_range(0..ms.len())]);if c.is_terminal(){break;}g=c;
            }
            let(a,b)=g.proof111_masks().unwrap();
            let mut plain=Frontier119::new(a,b,3);
            let mut cached=Frontier119::with_cache121(a,b,3,memo.clone());
            plain.run120(1,32);cached.run120(1,32);
            assert_eq!(plain.nodes,cached.nodes);assert_eq!(plain.pair120(),cached.pair120());
            assert_eq!(cached.work.cache_hits121+cached.work.cache_misses121,cached.work.queries);
            let mut again=Frontier119::with_cache121(a,b,3,memo.clone());
            again.run120(1,32);
            assert_eq!(plain.nodes,again.nodes);
            assert_eq!(again.work.cache_hits121,again.work.queries);
            assert_eq!(again.work.cache_misses121,0);
            unknown+=usize::from(memo.borrow().get(&(a,b))==Some(&None));
        }
        assert!(unknown>0);
    }
    #[test]
    fn origin120_obligation_resume()""",
)
p = "src/mcts/adaptive117.rs"
edit(
    p,
    "                if f & (1 << 26) != 0 {\n                    if f & (1 << 25) != 0 {",
    """                if f & (1 << 26) != 0 {
                    if f&(1<<28)!=0{
                        if f&(1<<25)!=0{13}else if f&(1<<27)!=0{15}else{14}
                    }else if f & (1 << 25) != 0 {""",
)
edit(
    p,
    'include!("adaptive117_weights.rs");',
    'include!("adaptive117_weights.rs");\ninclude!("calibration121_table.rs");',
)
edit(
    p,
    "    pub score120: Option<f64>,",
    "    pub score120: Option<f64>,\n    pub prob121:Option<[f64;4]>,\n    pub cost121:Option<f64>,",
)
edit(
    p,
    "    if policy.kind == 9 || policy.kind == 12 {",
    "    if policy.kind == 9 || policy.kind == 12 || policy.kind>=14 {",
)
edit(p, "        3..=12 => {", "        3..=15 => {")
edit(
    p,
    "                score120: None,",
    "                score120: None,\n                prob121:None,cost121:None,",
)
edit(
    p,
    "    fn prove120(&mut self, a: u64, b: u64, moves: &[usize], kind: u32) {",
    """    fn predict121(arms:&[Arm],i:usize,g:i8,work:u32,before:u32,occ:usize)->(f64,[f64;4],f64){
        if work==0||work>=proof111::INF120||arms[i].exact.is_some(){return(0.,[0.,0.,0.,1.],8.);}
        let q=arms[i].q();
        let idx=((((usize::from(g==-1)*2+usize::from(occ>8))*3+
            if before==0{0}else if before<32{1}else{2})*3+
            if work==1{0}else if work<=8{1}else{2})*2+usize::from(-(g as f64)*q>=0.0));
        let row=MODEL121[idx];let prob=[row[0],row[1],row[2],row[3]];let cost=row[4];
        let r=crate::mcts::causal115::recommend(arms,false).unwrap();
        let mut gain=0.;
        for (j,s) in [-1.,0.,1.].into_iter().enumerate(){
            let mut hypo=arms.to_vec();hypo[i].exact=Some(s);
            let rp=crate::mcts::causal115::recommend(&hypo,false).unwrap();
            gain+=prob[j]*(hypo[rp].q()-hypo[r].q()).max(0.);
        }
        (gain/cost,prob,cost)
    }
    fn prove120(&mut self, a: u64, b: u64, moves: &[usize], kind: u32) {""",
)
# Only prove120's local declaration (prove119 differs).
anchor = "        use proof111::{Frontier119, INF120};\n        let n = self.candidates.len();"
edit(
    p,
    anchor,
    """        use proof111::{Frontier119, INF120};
        let n = self.candidates.len();
        let memo:Option<proof111::Memo121>=if kind==13||kind==15{Some(Default::default())}else{None};
        let occ=(a|b).count_ones() as usize;""",
)
edit(
    p,
    "            if kind == 12 {\n                let mut best = 1. / 4096.;",
    """            if kind>=14{
                if budget<8{break;}
                let mut best=1./4096.;
                for (j,&i) in self.candidates.iter().enumerate(){
                    let pair=trees[j].as_ref().map_or([1,1],|t|t.pair120());
                    let before=trees[j].as_ref().map_or(0,|t|t.work.queries);
                    for(k,g)in [1,-1].into_iter().enumerate(){
                        let(s,_,_)=Self::predict121(&arms,i,g,pair[k],before,occ);
                        if s>best{best=s;pick=Some((j,g,8,Some(s)));}
                    }
                }
            }else if kind == 12 {
                let mut best = 1. / 4096.;""",
)
edit(
    p,
    "            let t = trees[j].get_or_insert_with(|| Frontier119::new(b, a | (1 << m), 3));\n            let before = t.work.queries;\n            let wb = t.pair120();",
    """            let t=trees[j].get_or_insert_with(||if let Some(c)=&memo{Frontier119::with_cache121(b,a|(1<<m),3,c.clone())}else{Frontier119::new(b,a|(1<<m),3)});
            let before=t.work.queries;let wb=t.pair120();
            let (prob121,cost121)=if kind>=14{
                let(_,p,c)=Self::predict121(&arms,i,g,wb[usize::from(g==-1)],before,occ);(Some(p),Some(c))
            }else{(None,None)};""",
)
edit(
    p,
    "                score120: score,",
    "                score120: score,\n                prob121,cost121,",
)
p = "scripts/p2/p2bench.py"
base = 540057623 + 1073741824 + 67108864 + 268435456
flags = {"K121": base + 33554432, "C121": base, "H121": base + 134217728}
edit(
    p,
    '    "A120": {"meta_cert": 1815126039},',
    '    "A120": {"meta_cert": 1815126039},\n'
    + "\n".join(f'    "{k}": {{"meta_cert": {v}}},' for k, v in flags.items()),
)
