from checkpoint136 import *


def rep(s, a, b):
    assert s.count(a) == 1, (a[:140], s.count(a))
    return s.replace(a, b)


p = ROOT / "src/mcts/proof130.rs"
s = p.read_text()
s = rep(
    s,
    "    parents: Vec<Key>,\n}",
    "    parents: Vec<Key>,\n    memo136: std::cell::Cell<(u32, [u32; 2])>,\n}",
)
s = rep(
    s,
    "    invalidations134: u64,\n",
    "    invalidations134: u64,\n    epoch136: std::cell::Cell<u32>,\n",
)
s = rep(
    s,
    """        assert!(matches!(
            variant135.as_str(),
            "" | "B" | "A" | "D" | "AD" | "V" | "AV" | "E" | "N"
        ));""",
    """        assert!(matches!(
            variant135.as_str(),
            "" | "B" | "A" | "D" | "AD" | "V" | "AV" | "E" | "N"
        ));
        let variant136=if mode==18 {std::env::var("QUARTZ_ORIGIN136").unwrap_or_default()} else {String::new()};
        assert!(variant136.is_empty() || graph133::is136(&variant136));
        assert!(variant136.is_empty() || (variant.is_empty() && variant135.is_empty()), "separate research epochs");
        let variant135=if variant136.is_empty() {variant135} else {variant136};""",
)
s = rep(
    s,
    """        if !variant135.is_empty() {
            result["optimization135"] = serde_json::json!({"variant":variant135,"loop_thread_cpu_ns":graph133::cpu_delta135(cpu135)});
        }""",
    """        if !variant135.is_empty() {
            result["optimization135"] = serde_json::json!({"variant":variant135,"loop_thread_cpu_ns":graph133::cpu_delta135(cpu135)});
            if graph133::is136(&variant135) {
                result["optimization136"]=serde_json::json!({"variant":variant135,"epoch":ctrl.epoch136.get(),"entry_bytes":std::mem::size_of::<Entry>()});
            }
        }""",
)
p.write_text(s)
p = ROOT / "src/mcts/proof130_graph133.rs"
s = p.read_text()
s = rep(
    s,
    """fn valid_model136(_v:&str)->bool { true }
fn cap136(_v:&str,_at:usize,_need:u32)->u32 {8}
fn need136(_ctrl:&Controller,_k:Key,_g:i8,_epoch:u32)->u32 {0}""",
    """fn valid_model136(v:&str)->bool {
    let b=v.as_bytes();
    b.len()==5 && b[0]==b'M' && b[1..].iter().all(|x|matches!(x,b'0'..=b'3'))
        && ((b[1]==b'0' && b[2]==b'0') || (b[3]==b'0' && b[4]==b'0'))
}
pub(super) fn is136(v:&str)->bool {
    matches!(v,"F00"|"F10"|"F01"|"F11"|"R10"|"R01"|"L10"|"L01"|"K"|"AK") || valid_model136(v)
}
fn diagnostic136(v:&str)->bool {
    matches!(v,"F00"|"F10"|"F01"|"F11"|"R10"|"R01"|"L10"|"L01")
}
fn action136(v:&str,at:usize,need:u32)->u8 {
    assert!(at==4 || at==12);
    if valid_model136(v) {return v.as_bytes()[1+cell135(at,need)]-b'0'}
    match v {
        "F00"=>0,
        "F10"=>u8::from(at==4),
        "F01"=>u8::from(at==12),
        "F11"|"K"|"AK"=>1,
        "R10"=>2*u8::from(at==4),
        "R01"=>2*u8::from(at==12),
        "L10"=>3*u8::from(at==4),
        "L01"=>3*u8::from(at==12),
        _=>1,
    }
}
fn cap136(v:&str,at:usize,need:u32)->u32 {
    match action136(v,at,need) {0=>0,2=>16,_=>8}
}
fn need136(ctrl:&Controller,k:Key,g:i8,epoch:u32)->u32 {
    let e=&ctrl.nodes[&k];
    let i=usize::from(g==1);
    let (old,mut values)=e.memo136.get();
    if old!=epoch {values=[u32::MAX;2]}
    else if values[i]!=u32::MAX {return values[i]}
    let b=e.bounds.unwrap_or(Bounds::UNKNOWN);
    let n=if g<b.0 || g>b.1 {INF120} else if b.exact() {0}
        else if let Some(cs)=&e.children {
            if g==1 {cs.iter().map(|&c|need136(ctrl,c,-g,epoch)).min().unwrap()}
            else {cs.iter().fold(0u32,|s,&c|s.saturating_add(need136(ctrl,c,-g,epoch)).min(INF120))}
        } else {1};
    values[i]=n;
    e.memo136.set((epoch,values));
    n
}""",
)
s = rep(
    s,
    """fn gate135(variant: &str, at: usize, need: u32) -> bool {
    match variant {""",
    """fn gate135(variant: &str, at: usize, need: u32) -> bool {
    if is136(variant) {return cap136(variant,at,need)>0}
    match variant {""",
)
s = rep(
    s,
    """    json!({"variant":variant,"at":at,"need":need,"cell":need.map(|n|cell135(at,n)),
        "net":need.map(|n|score135(variant,at,n)),"buy":decision,"reason":reason})
}""",
    """    let mut r=json!({"variant":variant,"at":at,"need":need,"cell":need.map(|n|cell135(at,n)),
        "net":if is136(variant) {None} else {need.map(|n|score135(variant,at,n))},"buy":decision,"reason":reason});
    if is136(variant) {
        r["action136"]=json!(need.map(|n|action136(variant,at,n)));
        r["cap136"]=json!(need.map(|n|cap136(variant,at,n)));
    }
    r
}""",
)
s = rep(
    s,
    """fn plan135(ctrl: &Controller, key: Key, arms: &[Arm]) -> Option<Plan> {""",
    """fn plan135(ctrl: &Controller, key: Key, arms: &[Arm], generation:bool) -> Option<Plan> {""",
)
needle = """    let mut memo = HashMap::new();
    let mut best: Option<Plan> = None;"""
s = rep(
    s,
    needle,
    """    let mut memo = HashMap::new();
    let epoch=if generation {
        let x=ctrl.epoch136.get().checked_add(1).expect("per-search epoch overflow");
        ctrl.epoch136.set(x);x
    } else {0};
    let mut need_at=|k,g| if generation {need136(ctrl,k,g,epoch)} else {need135(ctrl,k,g,&mut memo)};
    let mut best: Option<Plan> = None;""",
)
s = rep(
    s,
    """let need = need135(ctrl, cs[i], goal, &mut memo);""",
    """let need = need_at(cs[i],goal);""",
)
s = rep(s, """let n = need135(ctrl, c, -g, &mut memo);""", """let n = need_at(c,-g);""")
s = rep(
    s,
    """    if active && !gate135(variant135, at, 1) && !gate135(variant135, at, 2) {""",
    """    if active && !diagnostic136(variant135) && !gate135(variant135, at, 1) && !gate135(variant135, at, 2) {""",
)
s = rep(
    s,
    """    let plan = if matches!(variant135, "D" | "AD") {
        plan135(ctrl, key, arms)
    } else {""",
    """    let plan = if matches!(variant135, "D" | "AD") || is136(variant135) {
        plan135(ctrl, key, arms, matches!(variant135,"K"|"AK"))
    } else {""",
)
s = rep(
    s,
    """    if mode == 19 && leaf != target {""",
    """    let cap=if is136(variant135) {cap136(variant135,at,p.need)} else {8};
    let leaf136=is136(variant135) && action136(variant135,at,p.need)==3;
    if (mode == 19 || leaf136) && leaf != target {""",
)
s = rep(
    s,
    """    let band = matches!(variant135, "A" | "AD" | "AV");""",
    """    let band = matches!(variant135, "A" | "AD" | "AV" | "AK");""",
)
s = rep(
    s,
    """    let logical = t.run124(goal, 8);""",
    """    assert!(cap==8 || cap==16);
    let logical = t.run124(goal, cap);""",
)
s = rep(
    s,
    """    assert!(r1 <= r0 && logical <= 8);""",
    """    assert!(r1 <= r0 && logical <= cap);""",
)
p.write_text(s)
# independent prior reference: reconstruct decisions, cap, leaf action and prove receipts, not using Rust code.
p = ROOT / "docs/research/quartz_origin135_priced_metacontrol_20261203/reference135.py"
s = p.read_text()
s = rep(
    s,
    "_CAL=json.loads((Path(__file__).resolve().parent/'CALIBRATION135.json').read_text())",
    "_CAL=json.loads((Path(__file__).resolve().parents[1]/'quartz_origin135_priced_metacontrol_20261203'/'CALIBRATION135.json').read_text())",
)
s = rep(
    s,
    """def gate135(v,at,need):
 return False if v=='N' else net135(v,at,need)>0 if v in ('V','AV','E') else True""",
    """def model_valid(v):
 return len(v)==5 and v[0]=="M" and all(c in "0123" for c in v[1:]) and (v[1:3]=="00" or v[3:]=="00")
def is136(v):
 return v in ("F00","F10","F01","F11","R10","R01","L10","L01","K","AK") or model_valid(v)
def action(v,at,need):
 if model_valid(v):return int(v[1+2*int(at==12)+int(need==1)])
 return {"F00":0,"F10":int(at==4),"F01":int(at==12),"F11":1,"K":1,"AK":1,"R10":2*int(at==4),"R01":2*int(at==12),"L10":3*int(at==4),"L01":3*int(at==12)}.get(v,1)
def cap(v,at,need):
 return (0,8,16,8)[action(v,at,need)]
def gate135(v,at,need):
 if is136(v):return cap(v,at,need)>0
 return False if v=='N' else net135(v,at,need)>0 if v in ('V','AV','E') else True""",
)
s = rep(
    s,
    """ policy=rec.get("policy135")
 if policy is not None:""",
    """ policy=rec.get("policy135")
 variant=policy["variant"] if policy else ""
 probe_cap=8
 if policy is not None:""",
)
s = rep(
    s,
    """  both=not gate135(v,at,1) and not gate135(v,at,2)""",
    """  diagnostic=v in ("F00","F10","F01","F11","R10","R01","L10","L01")
  both=not diagnostic and not gate135(v,at,1) and not gate135(v,at,2)""",
)
s = rep(
    s,
    """   assert policy["cell"]==2*int(at==12)+int(need==1) and abs(policy["net"]-net135(v,at,need))<1e-12""",
    """   assert policy["cell"]==2*int(at==12)+int(need==1)
   if is136(v):
    assert policy["net"] is None and policy["cap136"]==cap(v,at,need) and policy["action136"]==action(v,at,need)
    probe_cap=cap(v,at,need)
   else:assert abs(policy["net"]-net135(v,at,need))<1e-12""",
)
s = rep(
    s,
    """  else:assert policy["cell"] is None and policy["net"] is None""",
    """  else:
   assert policy["cell"] is None and policy["net"] is None
   if is136(v):assert policy["action136"] is None and policy["cap136"] is None""",
)
s = rep(
    s,
    """ if mode==19 and leaf!=target:""",
    """ if (mode==19 or (is136(variant) and action(variant,rec["at"],p["need"])==3)) and leaf!=target:""",
)
s = rep(
    s,
    """ t=Warm(*ordered(target));l,u=t.run(goal,8);paid=t.kinds.count(0)
 assert rec["result"]==[l,u] and rec["logical"]==t.queries<=8 and rec["paid"]==paid""",
    """ t=Warm(*ordered(target));l,u=t.run(goal,probe_cap);paid=t.kinds.count(0)
 assert rec["result"]==[l,u] and rec["logical"]==t.queries<=probe_cap and rec["paid"]==paid""",
)
(D / "reference136.py").write_text(s)
