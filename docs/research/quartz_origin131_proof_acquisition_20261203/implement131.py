from pathlib import Path

root = Path(__file__).resolve().parents[3]
p = root / "src/mcts/proof130.rs"
s = p.read_text()


def replace(a, b):
    global s
    assert s.count(a) == 1, (a[:100], s.count(a))
    s = s.replace(a, b)


replace(
    "use std::collections::{HashMap, VecDeque};",
    "use std::collections::{HashMap, HashSet, VecDeque};\nuse super::proof111::{Frontier119, INF120};",
)
replace(
    "            assert!(lo >= old.0 && hi <= old.1 && lo <= hi);\n            let new = Bounds(lo, hi);",
    "            // Intersection with independently acquired exact evidence.\n            let new = Bounds(lo.max(old.0), hi.min(old.1));\n            assert!(new.0 <= new.1);",
)
replace(
    "impl MctsEngine<Gomoku> {\n    pub(crate) fn run130(&self, b: u32, mode: u8)",
    """// Exact proof-only rule quotient. The type is scoped to free 7x7 connect-four,
// terminal-first, no repetition/swap. Never used for evaluator or visit data.
type RuleKey131 = [u64; 3];
fn rule_key(k: Key) -> RuleKey131 { [k[0], k[1], k[2] >> 42] }
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
struct Certificate131 { key: Key, value: i8, ply: u32, probe: bool }
#[derive(Default)]
pub(crate) struct Memory131 { certs: HashMap<RuleKey131, Certificate131> }
#[derive(Debug, Serialize)]
struct Import131 { at: usize, key: Key, source: Certificate131 }
impl Controller {
    fn tighten131(&mut self, k: Key, v: i8) -> bool {
        let old = self.bound(k);
        assert!(old.0 <= v && v <= old.1);
        if old.exact() { return false; }
        let e = self.nodes.get_mut(&k).expect("materialized child");
        e.bounds = Some(Bounds(v,v));
        let seeds = e.parents.clone();
        self.updates += 1;
        self.propagate(seeds);
        true
    }
    fn observe131(&mut self, k: Key, node: ArenaRef<MctsNode<usize>>,
                  memory: Option<&Memory131>, at: usize, imports: &mut Vec<Import131>) {
        self.observe(k,node);
        if let Some(mem)=memory {
            // No root scalar import; every exact returned action has a local witness.
            let keys=self.nodes[&k].children.as_ref().unwrap().clone();
            for child in keys {
                if let Some(&source)=mem.certs.get(&rule_key(child)) {
                    if self.tighten131(child,source.value) {
                        imports.push(Import131{at,key:child,source});
                    }
                }
            }
        }
    }
    fn export131(&self, memory: &mut Memory131, probes: &HashSet<Key>, ply: u32) -> Vec<Certificate131> {
        let mut keys:Vec<_>=self.nodes.keys().copied().collect();
        keys.sort_unstable();
        let mut out=Vec::new();
        for k in keys {
            let v=self.bound(k);
            if !v.exact() || (self.nodes[&k].children.is_none() && !probes.contains(&k)) {continue;}
            let r=rule_key(k);
            if let Some(c)=memory.certs.get(&r) {assert_eq!(c.value,v.0);continue;}
            if memory.certs.len()>=4096 {break;}
            let c=Certificate131{key:k,value:v.0,ply,probe:probes.contains(&k)};
            memory.certs.insert(r,c);out.push(c);
        }
        out
    }
    fn robust(a:&[Bounds])->i8{(0..a.len()).map(|i|Self::regret(a,i)).min().unwrap()}
}
fn endpoint_probability(a: Bounds, arm: Arm, v:i8)->f64 {
    let q=(arm.w/(arm.n as f64+2.)).clamp(-1.,1.);
    let mass=|x:i8| 1.+f64::from(x)*q;
    mass(v)/(a.0..=a.1).map(mass).sum::<f64>()
}
fn score131(mode:u8, bs:&[Bounds], i:usize, arm:Arm, goal:i8, need:u32)->f64 {
    let v=-goal;
    if need==0 || need>=INF120 || bs[i].exact() || v<bs[i].0 || v>bs[i].1 {return 0.;}
    if mode==7 {return if goal==-1 {1.}else{0.};}
    let p=endpoint_probability(bs[i],arm,v);
    let gain=if mode==8{
        let mut after=bs.to_vec();after[i]=Bounds(v,v);
        p*f64::from(Controller::robust(bs)-Controller::robust(&after))
    }else{
        if p==0. || p==1. {0.} else {-p*p.ln()-(1.-p)*(1.-p).ln()}
    };
    gain/(1.+f64::from(need))
}
fn purchase131(ctrl:&mut Controller, key:Key, arms:&[Arm], moves:&[usize],
               mode:u8, at:usize, frontiers:&mut HashMap<usize,Frontier119>,
               proof_keys:&mut HashSet<Key>) -> Option<serde_json::Value> {
    let bs=ctrl.actions(key);
    let lo=bs.iter().map(|b|b.0).max().unwrap();
    let mut eligible:Vec<_>=(0..arms.len()).filter(|&i|!bs[i].exact() && bs[i].1>=lo).collect();
    eligible.sort_unstable_by_key(|&i|std::cmp::Reverse((arms[i].n,i)));
    eligible.truncate(3);
    let mut candidates=Vec::new();let mut best:Option<(f64,usize,i8)>=None;
    for i in eligible{
        let w=frontiers.get(&i).map(|t|t.pair120()).unwrap_or([1,1]);
        for goal in [-1i8,1] {
            let need=w[usize::from(goal==-1)];
            let sc=score131(mode,&bs,i,arms[i],goal,need);
            candidates.push(serde_json::json!({"index":i,"goal":goal,"need":need,"score":sc}));
            if sc>0. && best.is_none_or(|(v,j,g)|sc.total_cmp(&v).then((arms[i].n,i,goal).cmp(&(arms[j].n,j,g))).is_gt()) {
                best=Some((sc,i,goal));
            }
        }
    }
    let Some((score,i,goal))=best else {return Some(serde_json::json!({"at":at,"candidates":candidates,"paid":0,"skipped":true,"before_bounds":bs}));};
    let k=super::contract129::next(key,moves[i]);
    let a=rule_key(k);let (x,y)=if a[2]==0 {(a[0],a[1])}else{(a[1],a[0])};
    let t=frontiers.entry(i).or_insert_with(||Frontier119::new(x,y,3));
    let before=t.work.queries;let wb=t.pair120();
    let r0=Controller::robust(&bs);
    let paid=t.run124(goal,16);assert!(paid<=16);
    let b=t.bounds();
    if b[0]==b[1] {
        ctrl.tighten131(k,b[0]);
        proof_keys.insert(k);
    }
    let after=ctrl.actions(key);
    let r1=Controller::robust(&after);assert!(r1<=r0);
    Some(serde_json::json!({"at":at,"index":i,"move":moves[i],"key":k,"goal":goal,"score":score,
         "budget":16,"paid":paid,"queries_before":before,"work_before":wb,"work_after":t.pair120(),
         "trace":t.trace120(),"child_interval":b,"before_bounds":bs,"after_bounds":after,"regret_before":r0,
         "regret_after":r1,"candidates":candidates,"work":t.work}))
}
impl MctsEngine<Gomoku> {
    pub(crate) fn run130(&self, b: u32, mode: u8, mut memory: Option<&mut Memory131>)""",
)
replace(
    "        assert!((3..=5).contains(&mode));",
    "        assert!((3..=9).contains(&mode));\n        assert_eq!(memory.is_some(),mode>=6);",
)
replace(
    "        let mut ctrl = Controller::default();\n        if mode != 3 {\n            ctrl.observe(key, self.root);\n        }",
    """        let mut ctrl = Controller::default();
        let memory_before=memory.as_ref().map_or(0,|m|m.certs.len());
        let mut imports=Vec::new();let mut proof_keys=HashSet::new();
        let mut frontiers=HashMap::new();let mut probes=Vec::new();let mut slots=0;
        if mode != 3 {
            ctrl.observe131(key,self.root,memory.as_deref(),0,&mut imports);
        }
        let moves_root:Vec<_>=start.iter().map(|a|a.mv).collect();""",
)
replace(
    "            if mode == 5 && Controller::witness(&ctrl.actions(key)).is_some() {",
    "            if mode >= 5 && Controller::witness(&ctrl.actions(key)).is_some() {",
)
replace(
    "            let (path, leaf, leaf_key) = if mode == 3 {",
    """            if mode>=7 && slots<2 && steps.len()==[4,12][slots] {
                slots+=1;
                if let Some(p)=purchase131(&mut ctrl,key,&arms,&moves_root,mode,steps.len(),&mut frontiers,&mut proof_keys){
                    probes.push(p);
                }
                continue;
            }
            let (path, leaf, leaf_key) = if mode == 3 {""",
)
replace(
    "                    ctrl.observe(leaf_key, leaf);",
    "                    ctrl.observe131(leaf_key,leaf,memory.as_deref(),steps.len()+1,&mut imports);",
)
replace(
    "        let loop_ns = tick.elapsed().as_nanos().min(u64::MAX as u128) as u64;\n        serde_json::json!",
    """        let exports=if let Some(m)=memory.as_deref_mut(){ctrl.export131(m,&proof_keys,(key[0]|key[1]).count_ones())}else{Vec::new()};
        let proof_queries:u64=probes.iter().map(|p|p["paid"].as_u64().unwrap()).sum();assert!(proof_queries<=32);
        let loop_ns = tick.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        let mut result=serde_json::json!""",
)
replace(
    '"scans":ctrl.scans,"omitted":ctrl.omitted,"loop_ns":loop_ns}})\n    }',
    """"scans":ctrl.scans,"omitted":ctrl.omitted,"loop_ns":loop_ns}});
        if mode>=6 {result["proof131"]=serde_json::json!({"imports":imports,"exports":exports,"memory_before":memory_before,
            "memory_after":memory.as_ref().unwrap().certs.len(),"probes":probes,"proof_queries":proof_queries});}
        result
    }""",
)
p.write_text(s)
p = root / "src/mcts_server.rs"
s = p.read_text()


def replace(a, b):
    global s
    assert s.count(a) == 1, (a[:100], s.count(a))
    s = s.replace(a, b)


replace(
    "struct Resident128Session{",
    """struct Proof131Session{
    history:Vec<usize>,signature:serde_json::Value,memory:crate::mcts::proof130::Memory131,
}
thread_local!{
    static PROOF131:std::cell::RefCell<Option<Proof131Session>>=const{std::cell::RefCell::new(None)};
}
struct Resident128Session{""",
)
replace(
    'filter(|&k|k<=5)else{return fail("contraction129 mode");};',
    'filter(|&k|k<=9)else{return fail("contraction129 mode");};',
)
replace(
    "    RESIDENT128.with(|cell|{\n        let mut slot=cell.borrow_mut();",
    """    PROOF131.with(|proof_cell|{
      let mut proof_slot=proof_cell.borrow_mut();
      if contract.is_some_and(|k|k>=6){
          if reset{*proof_slot=Some(Proof131Session{history:history.clone(),signature:req.clone(),memory:Default::default()});}
          else if let Some(s)=proof_slot.as_mut(){
              if s.signature!=req || history.len()<=s.history.len() || !history.starts_with(&s.history){
                  return fail("proof131 signature or history extension mismatch");
              }
              s.history=history.clone();
          }else{return fail("proof131 reset required");}
      }else{*proof_slot=None;}
      RESIDENT128.with(|cell|{
        let mut slot=cell.borrow_mut();""",
)
replace(
    "engine.run130(b,k)", "engine.run130(b,k,proof_slot.as_mut().map(|s|&mut s.memory))"
)
replace(
    "    })\n}\nfn handle_search_nn(line: &str)",
    "    })})\n}\nfn handle_search_nn(line: &str)",
)
p.write_text(s)
