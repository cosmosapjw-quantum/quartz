from checkpoint135 import *


def replace(s, old, new):
    assert s.count(old) == 1, (old[:180], s.count(old))
    return s.replace(old, new)


p = ROOT / "src/mcts/proof130_graph133.rs"
s = p.read_text()
s = replace(
    s,
    """    fn seed_band135(&self, target: Key, _depth: u32) -> HashMap<(u64, u64), (Option<i8>, u8)> {
        self.seed133(target)
    }
    fn seed133(&self, target: Key) -> HashMap<(u64, u64), (Option<i8>, u8)> {
        let mut out = HashMap::new();
        for (&k, e) in &self.nodes {
            if !contains(target, k) {""",
    """    fn seed_band135(&self, target: Key, depth: u32) -> HashMap<(u64, u64), (Option<i8>, u8)> {
        self.seed_range135(target, rank(target).saturating_add(depth))
    }
    fn seed133(&self, target: Key) -> HashMap<(u64, u64), (Option<i8>, u8)> {
        self.seed_range135(target, u32::MAX)
    }
    fn seed_range135(&self, target: Key, max_rank: u32) -> HashMap<(u64, u64), (Option<i8>, u8)> {
        let mut out = HashMap::new();
        for (&k, e) in &self.nodes {
            if !contains(target, k) || (max_rank != u32::MAX && rank(k)>max_rank) {""",
)
cal = read(D / "CALIBRATION135.json")
vals = ",\n".join(
    "    ["
    + ", ".join(
        repr(float(c["predicted"][k])) for k in ("gain", "epistemic", "paid", "logical")
    )
    + "]"
    for c in cal["cells"]
)
s = replace(
    s,
    """// Origin135 priced metacontrol (red stub).
fn gate135(_variant: &str, _at: usize, _need: u32) -> bool { true }""",
    """// Frozen historical calibration: columns robust gain, support gain, fresh, logical.
// Scope: one-step robust surrogate on free 7x7 connect-four; not Bayesian WDL posterior.
const TABLE135: [[f64; 4]; 4] = [
"""
    + vals
    + """
];
fn cell135(at: usize, need: u32) -> usize {
    2 * usize::from(at == 12) + usize::from(need == 1)
}
fn score135(variant: &str, at: usize, need: u32) -> f64 {
    let p=TABLE135[cell135(at,need)];
    p[usize::from(variant=="E")]-0.015*p[2]-0.005*p[3]-0.005
}
fn gate135(variant: &str, at: usize, need: u32) -> bool {
    match variant {
        "N" => false,
        "V" | "AV" | "E" => score135(variant,at,need)>0.,
        _ => true
    }
}
pub(super) fn thread_ns135() -> Option<u64> {
    #[cfg(target_os="linux")]
    {
        let mut t=libc::timespec {tv_sec:0,tv_nsec:0};
        // CLOCK_THREAD_CPUTIME_ID writes to an initialized, valid stack object.
        if unsafe {libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t)}==0 {
            return (t.tv_sec as u64).checked_mul(1_000_000_000)?.checked_add(t.tv_nsec as u64)
        }
    }
    None
}
pub(super) fn cpu_delta135(t: Option<u64>) -> Option<u64> {
    thread_ns135()?.checked_sub(t?)
}
fn policy135(variant:&str,at:usize,need:Option<u32>,decision:bool,reason:&str)->Value {
    json!({"variant":variant,"at":at,"need":need,"cell":need.map(|n|cell135(at,n)),
        "net":need.map(|n|score135(variant,at,n)),"buy":decision,"reason":reason})
}
""",
)
# D: memo each key for both endpoints; defer path. Keep original planner unchanged.
needle = "pub(super) fn purchase133("
insert = """fn need135(ctrl:&Controller,k:Key,g:i8,m:&mut HashMap<Key,[u32;2]>) -> u32 {
    let i=usize::from(g==1);
    if let Some(a)=m.get(&k) {
        if a[i]!=u32::MAX {return a[i]}
    }
    let b=ctrl.bound(k);
    let n=if g<b.0 || g>b.1 {INF120} else if b.exact() {0}
        else if let Some(cs)=&ctrl.nodes[&k].children {
            if g==1 {cs.iter().map(|&c|need135(ctrl,c,-g,m)).min().unwrap()}
            else {cs.iter().fold(0u32,|s,&c|s.saturating_add(need135(ctrl,c,-g,m)).min(INF120))}
        } else {1};
    m.entry(k).or_insert([u32::MAX;2])[i]=n;
    n
}
fn plan135(ctrl:&Controller,key:Key,arms:&[Arm])->Option<Plan> {
    let bs=ctrl.actions(key);
    let base=meta132::regret(&bs);
    let mut pool:Vec<_>=(0..arms.len()).filter(|&i|meta132::eligible(&bs,i)).collect();
    pool.sort_unstable_by_key(|&i|std::cmp::Reverse((arms[i].n,i)));
    pool.truncate(2);
    let cs=ctrl.nodes[&key].children.as_ref().unwrap();
    let mut memo=HashMap::new();
    let mut best:Option<Plan>=None;
    for i in pool {
        for goal in [-1i8,1] {
            let mut after=bs.clone();
            after[i]=Bounds(-goal,-goal);
            let gain=base-meta132::regret(&after);
            if gain<=0 {continue}
            let need=need135(ctrl,cs[i],goal,&mut memo);
            if need==0 || need>=INF120 {continue}
            if best.as_ref().is_none_or(|p|i64::from(gain)*i64::from(1+p.need)>i64::from(p.gain)*i64::from(1+need)) {
                best=Some(Plan{i,goal,need,gain,path:Vec::new()});
            }
        }
    }
    let mut p=best?;
    let (mut k,mut g)=(cs[p.i],p.goal);
    p.path.push(k);
    while let Some(cs)=&ctrl.nodes[&k].children {
        let c=cs.iter().filter_map(|&c|{
            let n=need135(ctrl,c,-g,&mut memo);
            (n>0 && n<INF120).then_some((n,c))
        }).min_by_key(|&(n,c)|(if g==1 {n} else {INF120-n},c)).expect("nonempty obligation").1;
        assert!(rank(c)>rank(k));
        k=c;g=-g;p.path.push(k);
    }
    Some(p)
}

"""
s = replace(s, needle, insert + needle)
s = replace(
    s,
    """    proof_keys: &mut HashSet<Key>,
) -> Value {
    let start = Instant::now();
    let bs = ctrl.actions(key);
    let Some(p) = plan133(ctrl, key, arms) else {
        return json!({"at":at,"mode":mode,"skipped":true,"paid":0,"logical":0,"before":bs,"after":bs,"planner_ns":start.elapsed().as_nanos() as u64});
    };""",
    """    proof_keys: &mut HashSet<Key>,
    variant135: &str,
) -> Value {
    let start = Instant::now();
    let active=!variant135.is_empty();
    let plan_cpu=if active {thread_ns135()} else {None};
    let bs = ctrl.actions(key);
    // If both possible feature cells decline the purchase, planning has zero
    // influence on the decision. N is the exact no-buy control.
    if active && !gate135(variant135,at,1) && !gate135(variant135,at,2) {
        return json!({"at":at,"mode":mode,"skipped":true,"paid":0,"logical":0,"before":bs,"after":bs,
            "planner_ns":start.elapsed().as_nanos() as u64,"planner_cpu135":cpu_delta135(plan_cpu),
            "policy135":policy135(variant135,at,None,false,"slot_gate")})
    }
    let plan=if matches!(variant135,"D"|"AD") {plan135(ctrl,key,arms)} else {plan133(ctrl,key,arms)};
    let Some(p) = plan else {
        let mut r=json!({"at":at,"mode":mode,"skipped":true,"paid":0,"logical":0,"before":bs,"after":bs,"planner_ns":start.elapsed().as_nanos() as u64});
        if active {r["planner_cpu135"]=json!(cpu_delta135(plan_cpu));r["policy135"]=policy135(variant135,at,None,false,"no_plan");}
        return r
    };
    if active && !gate135(variant135,at,p.need) {
        return json!({"at":at,"mode":mode,"skipped":true,"paid":0,"logical":0,"before":bs,"after":bs,
          "planner_ns":start.elapsed().as_nanos() as u64,"planner_cpu135":cpu_delta135(plan_cpu),
          "policy135":policy135(variant135,at,Some(p.need),false,"price_gate"),
          "root_index":p.i,"root_goal":p.goal,"need":p.need,"headroom":p.gain,"path":p.path})
    }""",
)
s = replace(
    s,
    """    let planner_ns = start.elapsed().as_nanos() as u64;
    let probe_start = Instant::now();
    let lazy = ctrl.index134.is_some() && mode != 17;
    let seeds = if mode == 17 || lazy {
        HashMap::new()
    } else {
        ctrl.seed133(target)
    };""",
    """    let planner_ns = start.elapsed().as_nanos() as u64;
    let planner_cpu135=if active {cpu_delta135(plan_cpu)} else {None};
    let probe_start = Instant::now();
    let probe_cpu=if active {thread_ns135()} else {None};
    let seed_start=Instant::now();
    let lazy = ctrl.index134.is_some() && mode != 17;
    let band=matches!(variant135,"A"|"AD"|"AV");
    let mut seeds = if mode == 17 || lazy {
        HashMap::new()
    } else if band {
        ctrl.seed_band135(target,3)
    } else {
        ctrl.seed133(target)
    };
    let seed_count=seeds.len();
    let slot_index=if band {Some(Rc::new(std::mem::take(&mut seeds)))} else {None};""",
)
s = replace(
    s,
    """    } else if lazy {
        Frontier119::with_index134(a, b, 3, ctrl.index134.as_ref().unwrap().clone())
    } else {""",
    """    } else if band {
        Frontier119::with_index134(a,b,3,slot_index.as_ref().unwrap().clone())
    } else if lazy {
        Frontier119::with_index134(a, b, 3, ctrl.index134.as_ref().unwrap().clone())
    } else {""",
)
s = replace(
    s,
    """    let logical = t.run124(goal, 8);""",
    """    let seed_ns135=seed_start.elapsed().as_nanos() as u64;
    let seed_cpu135=if active {cpu_delta135(probe_cpu)} else {None};
    let logical = t.run124(goal, 8);""",
)
s = replace(
    s,
    """        let known = if lazy {
            ctrl.index134.as_ref().unwrap().get(&k)
        } else {""",
    """        let known = if band {
            slot_index.as_ref().unwrap().get(&k)
        } else if lazy {
            ctrl.index134.as_ref().unwrap().get(&k)
        } else {""",
)
s = replace(
    s,
    """    let probe_ns = probe_start.elapsed().as_nanos() as u64;
    ctrl.refine132""",
    """    let probe_ns = probe_start.elapsed().as_nanos() as u64;
    let probe_cpu135=if active {cpu_delta135(probe_cpu)} else {None};
    drop(slot_index);
    ctrl.refine132""",
)
s = replace(
    s,
    """if lazy { None } else { Some(seeds.len()) }""",
    """if lazy { None } else { Some(seed_count) }""",
)
s = replace(
    s,
    """    receipt
}
pub(super) fn shadow133""",
    """    if active {
        receipt["policy135"]=policy135(variant135,at,Some(p.need),true,"admitted");
        receipt["planner_cpu135"]=json!(planner_cpu135);
        receipt["probe_cpu135"]=json!(probe_cpu135);
        receipt["seed_cpu135"]=json!(seed_cpu135);
        receipt["seed_ns135"]=json!(seed_ns135);
        if band {receipt["seed_band135"]=json!(3);}
    }
    receipt
}
pub(super) fn shadow133""",
)
s = replace(
    s,
    """purchase133(&mut c, key, arms, mode, at, &mut proofs)""",
    """purchase133(&mut c, key, arms, mode, at, &mut proofs, "")""",
)
p.write_text(s)
p = ROOT / "src/mcts/proof130.rs"
s = p.read_text()
s = replace(
    s,
    """        let mut ctrl = Controller::new134(variant.contains('W'), variant.contains('H'));""",
    """        let variant135=if mode==18 {std::env::var("QUARTZ_ORIGIN135").unwrap_or_default()} else {String::new()};
        assert!(matches!(variant135.as_str(),""|"B"|"A"|"D"|"AD"|"V"|"AV"|"E"|"N"));
        assert!(variant.is_empty() || variant135.is_empty(),"mutations cannot be composed across epochs");
        let cpu135=if variant135.is_empty(){None}else{graph133::thread_ns135()};
        let mut ctrl = Controller::new134(variant.contains('W'), variant.contains('H'));""",
)
s = replace(
    s,
    """graph133::purchase133(&mut ctrl, key, &arms, mode, steps.len(), &mut proof_keys)""",
    """graph133::purchase133(&mut ctrl, key, &arms, mode, steps.len(), &mut proof_keys, &variant135)""",
)
s = replace(
    s,
    """        if !variant.is_empty() {
            result["optimization134"]""",
    """        if !variant135.is_empty() {
            result["optimization135"]=serde_json::json!({"variant":variant135,"loop_thread_cpu_ns":graph133::cpu_delta135(cpu135)});
        }
        if !variant.is_empty() {
            result["optimization134"]""",
)
p.write_text(s)
p = ROOT / "Cargo.toml"
s = p.read_text()
s = replace(s, "[dependencies]\n", '[dependencies]\nlibc = "0.2"\n')
p.write_text(s)
# Copy independent eager verification and extend with price decision and bounded seed filter.
p = (
    ROOT
    / "docs/research/quartz_origin134_incremental_metacontrol_20261203/reference134.py"
)
s = p.read_text()
s = replace(
    s,
    "import copy\n",
    "import copy,json,math\nfrom pathlib import Path\n_CAL=json.loads((Path(__file__).resolve().parent/'CALIBRATION135.json').read_text())\ndef net135(v,at,need):\n p=_CAL['cells'][2*int(at==12)+int(need==1)]['predicted'];c=_CAL['price'];return p['epistemic' if v=='E' else 'gain']-c[0]*p['paid']-c[1]*p['logical']-c[2]\ndef gate135(v,at,need):\n return False if v=='N' else net135(v,at,need)>0 if v in ('V','AV','E') else True\n",
)
s = replace(
    s,
    """ if p is None:
  assert rec["skipped"] and rec["logical"]==rec["paid"]==0 and rec["after"]==rec["before"]
  return None,Counter(skipped133=1)
 assert not rec["skipped"]""",
    """ policy=rec.get("policy135")
 if policy is not None:
  v=policy["variant"];at=rec["at"];assert policy["at"]==at
  both=not gate135(v,at,1) and not gate135(v,at,2)
  need=None if both or p is None else p["need"]
  reason="slot_gate" if both else "no_plan" if p is None else "admitted" if gate135(v,at,need) else "price_gate"
  assert policy["reason"]==reason and policy["need"]==need and policy["buy"]==(reason=="admitted")
  if need is not None:
   assert policy["cell"]==2*int(at==12)+int(need==1) and abs(policy["net"]-net135(v,at,need))<1e-12
   for k,x in p.items():assert rec[k]==([list(y) for y in x] if k=="path" else x)
  else:assert policy["cell"] is None and policy["net"] is None
  assert isinstance(rec["planner_cpu135"],int) and rec["planner_cpu135"]>=0
  if reason!="admitted":
   assert rec["skipped"] and rec["logical"]==rec["paid"]==0 and rec["after"]==rec["before"]
   return None,Counter(skipped133=1,declined135=int(reason!="no_plan"))
 if p is None:
  assert rec["skipped"] and rec["logical"]==rec["paid"]==0 and rec["after"]==rec["before"]
  return None,Counter(skipped133=1)
 assert not rec["skipped"]""",
)
s = replace(
    s,
    """ if "index_entries134" in rec:
  assert rec["seed_count"] is None and rec["index_entries134"]>=len(seeds)
 else:
  assert rec["seed_count"]==len(seeds)""",
    """ if rec.get("seed_band135") is not None:
  assert rec["seed_band135"]==3
  seeds={k:v for k,v in seeds.items() if (k[0]|k[1]).bit_count()<=(target[0]|target[1]).bit_count()+3}
  assert rec["seed_count"]==len(seeds)
 elif "index_entries134" in rec:
  assert rec["seed_count"] is None and rec["index_entries134"]>=len(seeds)
 else:
  assert rec["seed_count"]==len(seeds)""",
)
(D / "reference135.py").write_text(s)
