from checkpoint140 import *


def rep(s, a, b):
    assert s.count(a) == 1, (a[:120], s.count(a))
    return s.replace(a, b)


s = (ROOT / "src/mcts/hetero139.rs").read_text()
i = s.index("fn gate138(")
s = (
    s[:i]
    + """// Approximate halt, not an exact certificate.
fn allow_stop(slot:u32,share:f64,gate:Option<(u32,f64)>)->bool{
 gate.is_some_and(|(t,p)|slot==t&&share>=p)
}
fn read_gate()->Option<(u32,f64)>{
 let x=std::env::var("QUARTZ140_STOP").unwrap_or_default();
 if x.is_empty(){return None}
 let (a,b)=x.split_once(':').expect("slot:share");
 let t=a.parse().unwrap();let p:f64=b.parse().unwrap();
 assert!(matches!(t,12|32)&&[0.35,0.5,0.65,0.8].contains(&p));Some((t,p))
}
// A hint filter only. Absence is not a game-theoretic fact.
fn terminal_hint<M:Copy+Eq+Hash+std::fmt::Debug+Send+Sync+'static>(n:&MctsNode<M>,depth:u8,reads:&mut u64)->bool{
 if n.terminal_value.is_some(){return true}
 if depth==0||!n.is_expanded(){return false}
 for e in n.read_edges(){*reads+=1;if terminal_hint(&e.child,depth-1,reads){return true}}
 false
}
"""
    + s[i:]
)
s = rep(
    s,
    '    assert!(["B", "S", "P", "T", "R", "M", "F", "J"].contains(&arm));',
    '    assert!(["B", "S", "P", "T", "R", "M", "F", "J","V","E"].contains(&arm));',
)
s = rep(
    s,
    '    let fast = matches!(arm, "F" | "J");',
    '    let fast = matches!(arm, "F" | "J" | "E");\n    let stop_gate=if arm=="V"{read_gate()}else{None};',
)
s = rep(
    s,
    "    let mut purchase = Value::Null;",
    "    let mut purchase = Value::Null;\n    let mut metaprefix=vec![];let mut hint_reads=0u64;let mut hint_checks=0u32;let mut skipped_scans=0u32;",
)
s = rep(
    s,
    "        let mut slots = vec![4.min(cap), 12.min(cap), cap];",
    "        let mut slots = vec![4.min(cap), 12.min(cap),32.min(cap), cap];",
)
s = rep(
    s,
    """            if arm != "B" {
                bs = root_scan(""",
    """            let mut scan=!matches!(arm,"B"|"V");
            if arm=="E" && mem.facts.is_empty(){
                hint_checks+=1;scan=terminal_hint(&engine.root,3,&mut hint_reads);
                if !scan{skipped_scans+=1;}
            }
            if scan {
                bs = root_scan(""",
)
s = rep(
    s,
    """            if witness.is_some() {
                break;
            }
        }
    }
    let best""",
    """            if witness.is_some() {
                break;
            }
            if matches!(arm,"B"|"V"){
                let m=engine.best_move().expect("native move");
                let es=engine.root.read_edges();
                let n:u32=es.iter().map(|e|e.n.load(Ordering::Relaxed)).sum();
                let chosen_n=es.iter().find(|e|e.mv==m).map_or(0,|e|e.n.load(Ordering::Relaxed));
                let share=if n==0{0.}else{f64::from(chosen_n)/f64::from(n)};
                metaprefix.push(json!({"at":at,"best":s.move_to_idx(m),"best_debug":format!("{:?}",m),"share":share,"n":chosen_n,"total_n":n,"evals":ec,
                    "thread_cpu_ns":thread_ns().saturating_sub(cpu),"wall_ns":start.elapsed().as_nanos() as u64}));
                if arm=="V" && at<cap && allow_stop(at,share,stop_gate){stop="approximate_halt";break}
            }
        }
    }
    let best""",
)
s = rep(
    s,
    "    let mut ns = vec![0u32; legal.len()];",
    "    let mut ns = vec![0u32; legal.len()];\n    let mut qs=vec![None::<f32>;legal.len()];",
)
s = rep(
    s,
    "        ns[i] = n;\n        sum +=",
    "        ns[i] = n;if n>0{qs[i]=Some(e.q());}\n        sum +=",
)
s = rep(
    s,
    '"empirical_value":value});',
    '"empirical_value":value,"q_est":qs,"meta140":metaprefix,"stop_gate140":stop_gate,"hint140":{"checks":hint_checks,"reads":hint_reads,"skips":skipped_scans}});',
)
a = s.index("const ARMS:")
b = s.index("fn sem(", a)
s = s[:a] + s[b:]
a = s.index("    let seeds: Vec<u64> = match split {")
b = s.index('        _ => panic!("bad split"),', a)
s = (
    s[:a]
    + """    let seeds: Vec<u64> = match split {
        "train" => (1401000..1401064).collect(),
        "calibration" => (1402000..1402024).collect(),
        "test" | "neural" => (1403000..1403024).collect(),
        "arena"|"arena_v" => vec![1404000,1404001],
"""
    + s[b:]
)
s = s.replace(
    'if matches!(split, "neural" | "arena") {',
    'if matches!(split, "neural" | "arena" | "arena_v") {',
)
s = rep(
    s,
    "    for (ix, seed) in seeds.into_iter().enumerate() {",
    "    for (ix, seed) in seeds.into_iter().enumerate() {",
)
a = s.index("        let cap = [16, 32, 128][ix % 3];")
b = s.index("            let (_, b) = timed(", a)
s = (
    s[:a]
    + """        if matches!(split,"train"|"calibration"|"test"){
            let cap=64;
"""
    + s[b:]
)
s = rep(
    s,
    '            let reference = if split == "test" {',
    '            let reference = if split != "train" {',
)
a = s.index(
    '            println!(\n                "{}",\n                json!({"type":"sample"'
)
b = s.index('        } else if split == "neural"', a)
s = (
    s[:a]
    + """            let mut extra=serde_json::Map::new();
            if split=="test"{
                for a in ["F","E","V"]{
                  let (_,r)=timed(&s,&h,&eval,prepare,child,a,cap,seed,&mut Memory::default());
                  extra.insert(a.into(),r);
                }
            }
            println!("{}",json!({"type":"sample","lane":name,"split":split,"family":seed,"history":ids,"history_debug":hist_debug(&h),"player":s.current_player(),"n_actions":s.num_actions(),"x":nn::features(&s),"legal":b["legal"],"legal_debug":b["legal_debug"],"B":b,"J":j,"p":p,"q":q,"value_b":b["empirical_value"],"value_q":target_value,"reference":reference,"extra":extra}));
"""
    + s[b:]
)
s = rep(
    s,
    "[Arc::new(nets[0].clone()), Arc::new(nets[1].clone())];",
    '[Arc::new(nets[0].clone()), Arc::new(nets[if split=="arena_v"{0}else{1}].clone())];',
)
s = rep(
    s,
    """                    64
                } else if name.starts_with("go") {
                    48
                } else {
                    64""",
    """                    96
                } else if name.starts_with("go") {
                    96
                } else {
                    96""",
)
s = rep(
    s,
    """                        "B",
                        16,
                        seed,""",
    """                        if split=="arena_v" && i==1{"V"}else{"B"},
                        if split=="arena_v"{64}else{16},
                        seed,""",
)
# For Rapfi teacher only: trained model games use native neural evaluator as before.
# Second occurrence already replaced.
s = s.replace(
    '"--hetero139 LANE SPLIT [MODEL_DIR]"', '"--hetero140 LANE SPLIT [MODEL_DIR]"'
)
# Avoid duplicate named tests in report; keep native tests and add gate behavior.
s = s.replace("fn hetero139_", "fn hetero140_")
i = s.index("    #[test]\n    fn hetero140_linear_ties")
s = (
    s[:i]
    + """    #[test]
    fn hetero140_calibrated_gate(){
      assert!(allow_stop(12,0.7,Some((12,0.65))));
      assert!(!allow_stop(12,0.6,Some((12,0.65))));
      assert!(!allow_stop(32,0.9,Some((12,0.65))));
      assert!(!allow_stop(12,1.,None));
    }
"""
    + s[i:]
)
(ROOT / "src/mcts/hetero140.rs").write_text(s)
p = ROOT / "src/main.rs"
s = p.read_text()
a = '    if args.get(1).is_some_and(|a|a=="--hetero139"){mcts::hetero139::cli(&args[2..]);return;}'
s = rep(
    s,
    a,
    a
    + '\n    if args.get(1).is_some_and(|a|a=="--hetero140"){mcts::hetero140::cli(&args[2..]);return;}',
)
p.write_text(s)
