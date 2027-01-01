from pathlib import Path


def edit(p, a, b):
    p = Path(p)
    s = p.read_text()
    assert s.count(a) == 1, (p, a[:80], s.count(a))
    p.write_text(s.replace(a, b))


p = "src/mcts/adaptive117.rs"
edit(
    p,
    "            kind: if f & (1 << 30) != 0 {",
    "            kind: if f & (1 << 31) != 0 {16+((f>>25)&7)} else if f & (1 << 30) != 0 {",
)
edit(
    p,
    'include!("calibration121_table.rs");',
    """include!("calibration121_table.rs");
include!("intervention122_table.rs");
const KINDS122:[u32;8]=[16,17,18,19,20,21,6,11];
fn uniform122(a:u64,b:u64)->f64{
    let mut x=a^b.rotate_left(29)^0x9e3779b97f4a7c15;
    x=(x^(x>>30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x=(x^(x>>27)).wrapping_mul(0x94d049bb133111eb);
    x^=x>>31;
    ((x>>11) as f64)/9007199254740992.
}
fn draw122(p:&[f64;8],u:f64)->usize{
    let mut cum=0.;for(i,v)in p.iter().enumerate(){cum+=v;if u<cum{return i;}}7
}""",
)
edit(
    p,
    "    pub incumbent119: Option<usize>,",
    "    pub incumbent119: Option<usize>,\n    pub choice122:Option<usize>,\n    pub bin122:Option<usize>,",
)
edit(
    p,
    "    cap: u32,\n) -> Decision {",
    "    cap: u32,\n    masks122:Option<(u64,u64)>,\n) -> Decision {",
)
edit(
    p,
    "    let mut candidates: Vec<usize> = arms",
    """    let bin122=if policy.kind>=16{Some(usize::from(49-legal.min(49)>8)*2+usize::from(base.features[3]>0.125))}else{None};
    let choice122=if let Some(k)=bin122{
        Some(match policy.kind{
            16..=21=>(policy.kind-16) as usize,
            22=>CHOICE122[k],
            23=>{let(a,b)=masks122.expect("supported root");draw122(&DIST122[k],uniform122(a,b))},
            _=>unreachable!(),
        })
    }else{None};
    let policy=Policy{kind:choice122.map_or(policy.kind,|a|KINDS122[a])};
    let mut candidates: Vec<usize> = arms""",
)
# for previous kind>=14 only 14/15 and new directional macros, not STOP/L.
edit(
    p,
    "    if policy.kind == 9 || policy.kind == 12 || policy.kind >= 14 {",
    "    if matches!(policy.kind,9|12|14|15|18..=21) {",
)
edit(
    p,
    "        3..=15 => {",
    """        16=>0,
        17=>1,
        18|20|21=>if incumbent119.is_some_and(|i|candidates.contains(&i)){3}else{0},
        19=>if candidates.iter().any(|i|Some(*i)!=incumbent119){3}else{0},
        3..=15 => {""",
)
edit(
    p,
    "        incumbent119,\n        polarity118:",
    "        incumbent119,\n        choice122,bin122,\n        polarity118:",
)
edit(
    p,
    "        if let Some(k) = self.polarity118.filter(|k| *k >= 10) {",
    """        if let Some(k)=self.polarity118.filter(|k|(18..=21).contains(k)){self.prove122(a,b,moves,k);return;}
        if let Some(k) = self.polarity118.filter(|k| *k >= 10) {""",
)
edit(
    p,
    "    fn prove119(&mut self, a: u64, b: u64, moves: &[usize], kind: u32) {",
    """    // Fixed intervention recipes. No learned model observes alternative outcomes.
    fn prove122(&mut self,a:u64,b:u64,moves:&[usize],kind:u32){
        let inc=self.incumbent119;
        let rival=self.candidates.iter().copied().find(|i|Some(*i)!=inc);
        let first=if kind==19{rival}else{inc}.expect("feasible macro");
        assert!(self.candidates.contains(&first));
        let g=if kind==19{-1}else{1};
        self.buy122(a,b,moves,first,g,kind==20,0);
        if kind==21 && !self.proofs.iter().any(|p|p.value==Some(1)){
            if let Some(i)=rival{self.buy122(a,b,moves,i,-1,false,1);}
        }
    }
    fn buy122(&mut self,a:u64,b:u64,moves:&[usize],i:usize,g:i8,resume:bool,ordinal:usize){
        let m=moves[i];let start=std::time::Instant::now();
        assert_eq!((a|b)&(1<<m),0);
        let mut t=proof111::Frontier119::new(b,a|(1<<m),3);
        let mut slices=Vec::new();
        for j in 0..if resume{2}else{1}{
            let wb=t.pair120();let need=wb[usize::from(g==-1)];
            if need==0||need>=proof111::INF120{break;}
            let before=t.work.queries;let paid=t.run120(g,8);assert!(paid>0);
            let bounds=t.root_bounds();let wa=t.pair120();
            slices.push(Slice119{ordinal:ordinal+j,goal:g,budget:8,before,paid,interval:bounds,work_before120:Some(wb),work_after120:Some(wa),score120:None,prob121:None,cost121:None});
            if bounds[0]==bounds[1]{break;}
        }
        let bounds=t.root_bounds();assert!(!slices.is_empty());
        self.proofs.push(Branch{index:i,move_idx:m,value:if bounds[0]==bounds[1]{Some(bounds[0])}else{None},goal118:None,interval119:Some(bounds),slices119:slices,trace120:t.trace120(),work:t.work,elapsed_ns:start.elapsed().as_nanos().min(u64::MAX as u128) as u64});
    }
    fn prove119(&mut self, a: u64, b: u64, moves: &[usize], kind: u32) {""",
)
edit(p, "Policy { kind: 1 }, 32);", "Policy { kind: 1 }, 32,None);")
edit(p, "Policy { kind: 3 }, 32);", "Policy { kind: 3 }, 32,None);")
edit(
    p,
    "    #[test]\n    fn feasible_argmax_and_overlay()",
    """    #[test]
    fn intervention122_masks_and_draw(){
        let a=[Arm{n:10,w:0.,exact:None,prior:0.5},Arm{n:6,w:0.,exact:None,prior:0.5}];
        let cost=[Cost::default();2];
        for k in 16..=21{
            let d=decide(&a,&cost,2,43,1,Policy{kind:k},32,Some((1,2)));
            assert_eq!(d.choice122,Some((k-16) as usize));
            assert_eq!(d.action,if k==16{0}else if k==17{1}else{3});
        }
        let d=decide(&a[..1],&cost[..1],1,43,1,Policy{kind:19},32,Some((1,2)));
        assert_eq!(d.action,0);
        assert_eq!(draw122(&[0.125;8],0.),0);
        assert_eq!(draw122(&[0.125;8],0.999),7);
        assert!((0.0..1.0).contains(&uniform122(1,2)));
    }
    #[test]
    fn feasible_argmax_and_overlay()""",
)
p = "src/mcts/mod.rs"
edit(
    p,
    "adaptive117::decide(&arms,&costs,visible,legal,paid,p,requested);",
    "adaptive117::decide(&arms,&costs,visible,legal,paid,p,requested,root_masks117);",
)
p = "scripts/p2/p2bench.py"
flags = {a + "122": 540057623 + (1 << 31) + (i << 25) for i, a in enumerate("SLRVFDEG")}
edit(
    p,
    '    "H121": {"meta_cert": 2083561495},',
    '    "H121": {"meta_cert": 2083561495},\n'
    + "\n".join(f'    "{k}": {{"meta_cert": {v}}},' for k, v in flags.items()),
)
Path("src/mcts/intervention122_table.rs").write_text(
    "// Placeholder for fixed-action data collection; E/G not evaluated until replaced.\nconst CHOICE122:[usize;4]=[0;4];\nconst DIST122:[[f64;8];4]=[[0.125;8];4];\n"
)
