from checkpoint137 import *


def rep(s, a, b):
    assert s.count(a) == 1, (a[:160], s.count(a))
    return s.replace(a, b)


p = ROOT / "src/mcts/proof130.rs"
s = p.read_text()
s = rep(
    s,
    "    fn ablate137(&mut self, _selection: &str) -> Vec<Certificate131> { Vec::new() }",
    """    fn ablate137(&mut self, selection: &str) -> Vec<Certificate131> {
        assert!(!self.symmetric && self.aliases.is_empty(),"scoped nonsymmetric proof memory");
        let fields:Vec<_>=selection.split(':').collect();
        let target=if fields[0]=="drop" {
            assert_eq!(fields.len(),4);
            Some([fields[1].parse::<u64>().expect("black mask"),fields[2].parse::<u64>().expect("white mask"),fields[3].parse::<u64>().expect("side")])
        } else {
            assert!(matches!(selection,"all"|"probe"|"nonprobe"));
            None
        };
        let mut gone=Vec::new();
        self.certs.retain(|k,c|{
            let drop=match selection {"all"=>true,"probe"=>c.probe,"nonprobe"=>!c.probe,_=>target==Some(*k)};
            if drop {gone.push(*c)}
            !drop
        });
        gone.sort_unstable_by_key(|c|c.key);
        gone
    }""",
)
s = rep(
    s,
    """        let mut ctrl = Controller::new134(variant.contains('W'), variant.contains('H'));
        let prune133""",
    """        let mut ctrl = Controller::new134(variant.contains('W'), variant.contains('H'));
        // Research-only, deletion of authenticated facts, never injection.
        let memory137=if mode==18 {
            let spec=std::env::var("QUARTZ_MEMORY137").unwrap_or_default();
            if spec.is_empty() {None} else {
                let (ply,selection)=spec.split_once(':').expect("ply:selection");
                let ply=ply.parse::<u32>().expect("ply");
                if (key[0]|key[1]).count_ones()==ply {
                    let m=memory.as_deref_mut().unwrap();
                    let before=m.certs.len();
                    let removed=m.ablate137(selection);
                    Some(serde_json::json!({"ply":ply,"selection":selection,"before":before,"after":m.certs.len(),"removed":removed}))
                } else {None}
            }
        } else {None};
        let prune133""",
)
s = rep(
    s,
    """        if !variant135.is_empty() {
            result["optimization135"]""",
    """        if let Some(r)=memory137 {result["memory137"]=r;}
        if !variant135.is_empty() {
            result["optimization135"]""",
)
p.write_text(s)
p = ROOT / "src/mcts/proof130_graph133.rs"
s = p.read_text()
s = rep(
    s,
    "fn gate137(_v:&str,_need:u32,_pivot:bool,_goal_cert:bool,_any_cert:bool)->bool { true }",
    """fn gate137(v:&str,need:u32,pivot:bool,goal_cert:bool,any_cert:bool)->bool {
    pivot && match v {"T137"=>need==1 && goal_cert,"U137"=>any_cert,_=>true}
}""",
)
s = rep(
    s,
    """        "F00" | "F10" | "F01" | "F11" | "R10" | "R01" | "L10" | "L01" | "K" | "AK"
""",
    """        "F00" | "F10" | "F01" | "F11" | "R10" | "R01" | "L10" | "L01" | "K" | "AK" | "T137" | "U137" | "Q" | "AQ"
""",
)
s = rep(
    s,
    """        "F11" | "K" | "AK" => 1,""",
    """        "F11" | "K" | "AK" | "Q" | "AQ" => 1,
        "T137" => 3*u8::from(at==4 && need==1),
        "U137" => 3*u8::from(at==4),""",
)
s = rep(
    s,
    """fn plan135(ctrl: &Controller, key: Key, arms: &[Arm], generation: bool) -> Option<Plan> {""",
    """// Slot-local address identity: graph is borrowed immutably throughout the plan.
fn need137(ctrl:&Controller,k:Key,g:i8,m:&mut HashMap<*const Entry,[u32;2]>)->u32 {
    let e=&ctrl.nodes[&k];
    let token=e as *const Entry;
    let i=usize::from(g==1);
    if let Some(v)=m.get(&token) {if v[i]!=u32::MAX {return v[i]}}
    let b=e.bounds.unwrap_or(Bounds::UNKNOWN);
    let n=if g<b.0 || g>b.1 {INF120} else if b.exact() {0}
        else if let Some(cs)=&e.children {
            if g==1 {cs.iter().map(|&c|need137(ctrl,c,-g,m)).min().unwrap()}
            else {cs.iter().fold(0u32,|s,&c|s.saturating_add(need137(ctrl,c,-g,m)).min(INF120))}
        } else {1};
    m.entry(token).or_insert([u32::MAX;2])[i]=n;n
}
fn plan135(ctrl: &Controller, key: Key, arms: &[Arm], generation: bool, compact:bool) -> Option<Plan> {""",
)
s = rep(
    s,
    """    let mut memo = HashMap::new();
    let epoch = if generation {""",
    """    let mut memo = HashMap::new();
    let mut slot_memo=HashMap::new();
    let epoch = if generation {""",
)
s = rep(
    s,
    """            need136(ctrl, k, g, epoch)
        } else {
            need135(ctrl, k, g, &mut memo)""",
    """            need136(ctrl, k, g, epoch)
        } else if compact {
            need137(ctrl,k,g,&mut slot_memo)
        } else {
            need135(ctrl, k, g, &mut memo)""",
)
s = rep(
    s,
    """        plan135(ctrl, key, arms, matches!(variant135, "K" | "AK"))""",
    """        plan135(ctrl, key, arms, matches!(variant135, "K" | "AK"),matches!(variant135,"Q"|"AQ"))""",
)
s = rep(
    s,
    """    let planner_ns = start.elapsed().as_nanos() as u64;
    let planner_cpu135""",
    """    let mut feature137=None;
    if matches!(variant135,"T137"|"U137") {
        let base=meta132::regret(&bs);
        let any_cert=pivot && effects.iter().any(|x|x[2].as_i64()==Some(i64::from(base)));
        let goal_cert=pivot && effects.iter().any(|x|x[0].as_i64()==Some(i64::from(goal)) && x[2].as_i64()==Some(i64::from(base)));
        let feature=json!({"need":p.need,"depth":p.path.len()-1,"goal":goal,"pivot":pivot,"goal_cert":goal_cert,"any_cert":any_cert,
            "eligible":bs.iter().enumerate().filter(|(i,_)|meta132::eligible(&bs,*i)).count()});
        if !gate137(variant135,p.need,pivot,goal_cert,any_cert) {
            return json!({"at":at,"mode":mode,"skipped":true,"paid":0,"logical":0,"before":bs,"after":bs,
              "planner_ns":start.elapsed().as_nanos() as u64,"planner_cpu135":cpu_delta135(plan_cpu),
              "policy135":policy135(variant135,at,Some(p.need),false,"structural_gate"),"feature137":feature,
              "root_index":p.i,"root_goal":p.goal,"need":p.need,"headroom":p.gain,"path":p.path,
              "leaf_effects":effects,"pivot":pivot,"target":target,"goal":goal})
        }
        feature137=Some(feature);
    }
    let planner_ns = start.elapsed().as_nanos() as u64;
    let planner_cpu135""",
)
s = rep(
    s,
    """    let band = matches!(variant135, "A" | "AD" | "AV" | "AK");""",
    """    let band = matches!(variant135, "A" | "AD" | "AV" | "AK" | "AQ");""",
)
s = rep(
    s,
    """    if active {
        receipt["policy135"]""",
    """    if let Some(f)=feature137 {receipt["feature137"]=f;}
    if active {
        receipt["policy135"]""",
)
p.write_text(s)
# Independent replay of structure-gated acquisition. Existing proof replay unchanged for other variants.
p = ROOT / "docs/research/quartz_origin136_causal_metacontrol_20261203/reference136.py"
s = p.read_text()
s = rep(
    s,
    """("F00","F10","F01","F11","R10","R01","L10","L01","K","AK") or model_valid(v)""",
    """("F00","F10","F01","F11","R10","R01","L10","L01","K","AK","T137","U137","Q","AQ") or model_valid(v)""",
)
s = rep(
    s,
    """def action(v,at,need):
 if model_valid(v):""",
    """def action(v,at,need):
 if v=="T137":return 3*int(at==4 and need==1)
 if v=="U137":return 3*int(at==4)
 if model_valid(v):""",
)
s = rep(
    s,
    """def replay(g,root,start,emp,rec,mode,oracle,Obligation):""",
    """def replay136(g,root,start,emp,rec,mode,oracle,Obligation):""",
)
s += """
def feature(g,root,start,bs,p):
 target=p["path"][0];leaf=p["path"][-1];goal=p["root_goal"];effects=[];pivot=False
 if leaf!=target:
  l,u=g.bounds().get(leaf,(-1,1))
  for v in range(l,u+1):
   z=copy.deepcopy(g);z.values=g.bounds();z.values[leaf]=(v,v)
   try:b=z.bounds()
   except AssertionError:effects.append([v,None,None]);continue
   after=[neg(b.get(g.graph[root][a["mv"]],(-1,1))) for a in start]
   dw=width(bs)-width(after);dr=reg(bs)-reg(after);assert dw>=0 and dr>=0
   pivot|=dw>0;effects.append([v,dw,dr])
  if pivot:target=leaf;goal*=(-1)**(len(p["path"])-1)
 lo=max(l for l,u in bs);base=reg(bs)
 f=dict(need=p["need"],depth=len(p["path"])-1,goal=goal,pivot=pivot,goal_cert=pivot and any(v==goal and dr==base for v,dw,dr in effects),any_cert=pivot and any(dr==base for v,dw,dr in effects),eligible=sum(l!=u and u>=lo and base>0 for l,u in bs))
 return f,effects,target,goal
def replay(g,root,start,emp,rec,mode,oracle,Obligation):
 policy=rec.get("policy135") or {};v=policy.get("variant","");at=rec["at"]
 if v in ("T137","U137") and at==4:
  bs,p=plan(g,root,start,emp)
  if p is not None and gate135(v,at,p["need"]):
   f,effects,target,goal=feature(g,root,start,bs,p)
   assert rec["feature137"]==f and rec["leaf_effects"]==effects and rec["pivot"]==f["pivot"] and rec["target"]==list(target) and rec["goal"]==goal
   allowed=f["pivot"] and (p["need"]==1 and f["goal_cert"] if v=="T137" else f["any_cert"])
   if not allowed:
    assert rec["mode"]==mode and rec["skipped"] and rec["logical"]==rec["paid"]==0 and rec["before"]==rec["after"]==[list(x) for x in bs]
    for k,x in p.items():assert rec[k]==([list(y) for y in x] if k=="path" else x)
    assert policy["at"]==at and policy["need"]==p["need"] and policy["reason"]=="structural_gate" and not policy["buy"]
    assert policy["cell"]==int(p["need"]==1) and policy["cap136"]==8 and policy["action136"]==3 and policy["net"] is None
    assert isinstance(rec["planner_cpu135"],int) and rec["planner_cpu135"]>=0
    return None,Counter(skipped133=1,declined135=1)
   assert policy["reason"]=="admitted" and not rec["skipped"]
 return replay136(g,root,start,emp,rec,mode,oracle,Obligation)
"""
(D / "reference137.py").write_text(s)
