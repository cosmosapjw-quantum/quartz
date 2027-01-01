from pathlib import Path


def edit(p, a, b):
    p = Path(p)
    s = p.read_text()
    assert s.count(a) == 1, (p, a[:100], s.count(a))
    p.write_text(s.replace(a, b))


p = "src/mcts/adaptive117.rs"
edit(
    p,
    "                16 + ((f >> 25) & 7)",
    "                16 + 8*u32::from(f & (1<<28)!=0) + ((f >> 25) & 7)",
)
edit(
    p,
    'include!("intervention122_table.rs");',
    """include!("intervention122_table.rs");
include!("dynamic123_table.rs");
const FIRST_KIND123:[u32;4]=[11,16,26,27];
#[derive(Debug,Serialize)]
pub struct Second123 {
    pub bin:usize,
    pub first_kind:u32,
    pub interval:[i8;2],
    pub work:[u32;2],
    pub available:[bool;3],
    pub action:usize,
}
fn second_bin123(bounds:[i8;2],need:u32)->usize{
    if bounds[0]==bounds[1]{(bounds[0]+3) as usize}
    else{usize::from(need>0&&need<=8)}
}
fn second_action123(k:u32,b:usize,available:[bool;3])->usize{
    let proposed=match k{24=>1,25=>2,26=>SECOND123[0][b],27=>SECOND123[1][b],_=>0};
    if available[proposed]{proposed}else{0}
}""",
)
edit(
    p,
    "    pub bin122: Option<usize>,",
    "    pub bin122: Option<usize>,\n    pub choice123:Option<u32>,\n    pub bin123:Option<usize>,\n    pub second123:Option<Second123>,",
)
edit(
    p,
    "    let bin122 = if policy.kind >= 16 {",
    "    let bin122 = if (16..=23).contains(&policy.kind) {",
)
edit(
    p,
    "    let policy = Policy {\n        kind: choice122.map_or(policy.kind, |a| KINDS122[a]),\n    };",
    """    let bin123=if policy.kind>=24{Some(2*usize::from(base.features[4]>0.)+usize::from(base.features[3]>0.125))}else{None};
    let choice123=bin123.map(|b| match policy.kind {
        28=>FIRST_KIND123[FIRST123[0][b]],
        29=>FIRST_KIND123[FIRST123[1][b]],
        24..=27=>policy.kind,
        _=>unreachable!(),
    });
    let policy = Policy {
        kind: choice123.unwrap_or_else(||choice122.map_or(policy.kind, |a| KINDS122[a])),
    };""",
)
edit(
    p,
    "    if matches!(policy.kind, 9 | 12 | 14 | 15 | 18..=21) {",
    "    if matches!(policy.kind, 9 | 12 | 14 | 15 | 18..=21 | 26) {",
)
edit(
    p,
    "    candidates.truncate(2);",
    """    if matches!(policy.kind,24|25|27){
        // V's first rival exactly matches legacy V. Preserve the original
        // incumbent as the optional second target even if outside top two.
        let r=candidates.iter().copied().find(|i|Some(*i)!=incumbent119);
        let inc=incumbent119.filter(|i|candidates.contains(i));
        candidates.clear();
        if let Some(i)=r{candidates.push(i);}
        if let Some(i)=inc{candidates.push(i);}
    }
    candidates.truncate(2);""",
)
edit(p, "        18 | 20 | 21 => {", "        18 | 20 | 21 | 26 => {")
edit(p, "        19 => {", "        19 | 24 | 25 | 27 => {")
edit(
    p,
    "        bin122,\n        polarity118:",
    "        bin122,choice123,bin123,second123:None,\n        polarity118:",
)
edit(
    p,
    "        if let Some(k) = self.polarity118.filter(|k| (18..=21).contains(k)) {",
    """        if let Some(k)=self.polarity118.filter(|k|(24..=27).contains(k)){self.prove123(a,b,moves,k);return;}
        if let Some(k) = self.polarity118.filter(|k| (18..=21).contains(k)) {""",
)
edit(
    p,
    "    // Fixed intervention recipes. No learned model observes alternative outcomes.",
    """    // Actual resident two-stage controller. The second action is selected
    // only from the materialized first frontier, never from alternative labels.
    fn slice123(t:&mut proof111::Frontier119,g:i8,ordinal:usize)->Option<Slice119>{
        let wb=t.pair120();let need=wb[usize::from(g==-1)];
        if need==0||need>=proof111::INF120{return None;}
        let before=t.work.queries;let paid=t.run120(g,8);assert!(paid>0&&paid<=8);
        Some(Slice119{ordinal,goal:g,budget:8,before,paid,interval:t.root_bounds(),work_before120:Some(wb),work_after120:Some(t.pair120()),score120:None,prob121:None,cost121:None})
    }
    fn prove123(&mut self,a:u64,b:u64,moves:&[usize],kind:u32){
        let inc=self.incumbent119.filter(|i|self.candidates.contains(i));
        let rival=self.candidates.iter().copied().find(|i|Some(*i)!=self.incumbent119);
        let refute=kind==26;
        let (i,other,g)=if refute{(inc.expect("feasible R"),rival,1)}else{(rival.expect("feasible V"),inc,-1)};
        let m=moves[i];let start=std::time::Instant::now();
        assert_eq!((a|b)&(1<<m),0);
        let mut t=proof111::Frontier119::new(b,a|(1<<m),3);
        let mut slices=vec![Self::slice123(&mut t,g,0).expect("fresh frontier")];
        let bounds=t.root_bounds();let w=t.pair120();let need=w[usize::from(g==-1)];
        let bin=second_bin123(bounds,need);
        let available=[true,bounds[0]!=bounds[1]&&need>0&&need<proof111::INF120,other.is_some()&&bounds!=[1,1]];
        let action=second_action123(kind,bin,available);
        self.second123=Some(Second123{bin,first_kind:kind,interval:bounds,work:w,available,action});
        if action==1{slices.push(Self::slice123(&mut t,g,1).expect("resumable"));}
        let bounds=t.root_bounds();
        self.proofs.push(Branch{index:i,move_idx:m,value:if bounds[0]==bounds[1]{Some(bounds[0])}else{None},goal118:None,interval119:Some(bounds),slices119:slices,trace120:t.trace120(),work:t.work,elapsed_ns:start.elapsed().as_nanos().min(u64::MAX as u128) as u64});
        if action==2{self.buy122(a,b,moves,other.expect("switch available"),-g,false,1);}
    }
    // Fixed intervention recipes. No learned model observes alternative outcomes.""",
)
edit(
    p,
    "    #[test]\n    fn intervention122_masks_and_draw()",
    """    #[test]
    fn dynamic123_state_and_mask(){
        assert_eq!(second_bin123([-1,1],9),0);
        assert_eq!(second_bin123([-1,1],8),1);
        assert_eq!(second_bin123([-1,-1],0),2);
        assert_eq!(second_bin123([0,0],0),3);
        assert_eq!(second_bin123([1,1],0),4);
        assert_eq!(second_action123(24,0,[true,false,true]),0);
        assert_eq!(second_action123(25,1,[true,true,false]),0);
        assert_eq!(second_action123(24,1,[true,true,true]),1);
        assert_eq!(second_action123(25,1,[true,true,true]),2);
        let a=[Arm{n:10,w:0.,exact:None,prior:0.5},Arm{n:6,w:0.,exact:None,prior:0.5}];
        for k in 24..=27{
            let d=decide(&a,&[Cost::default();2],2,43,1,Policy{kind:k},32,Some((1,2)));
            assert_eq!(d.choice123,Some(k));
            assert_eq!(d.action,3);
        }
    }
    #[test]
    fn intervention122_masks_and_draw()""",
)
p = "scripts/p2/p2bench.py"
flags = {
    a + "123": 540057623 + (1 << 31) + (1 << 28) + (i << 25)
    for i, a in enumerate("UJPQBH")
}
edit(
    p,
    '    "H121": {"meta_cert": 2083561495},',
    '    "H121": {"meta_cert": 2083561495},\n'
    + "\n".join(f'    "{k}": {{"meta_cert": {v}}},' for k, v in flags.items()),
)
Path("src/mcts/dynamic123_table.rs").write_text(
    "// Fixed-panel placeholder. Learned modes not tested until actual fit.\nconst SECOND123:[[usize;5];2]=[[0;5];2];\nconst FIRST123:[[usize;4];2]=[[0;4];2];\n"
)
