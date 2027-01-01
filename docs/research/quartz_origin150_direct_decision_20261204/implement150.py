from checkpoint150 import *


def rep(s, a, b, n=1):
    assert s.count(a) == n, (a[:140], s.count(a), n)
    return s.replace(a, b)


# Apply only to the isolated new branch. Retain the original 149 CLI and defaults.
s = git("show", BASE + ":src/mcts/hetero149.rs") + "\n"
# Preserve the actual observed RED test from C04.
red = (ROOT / "src/mcts/hetero149.rs").read_text()
i = red.index("    #[test]\n    fn hetero150_lean_contract")
j = red.index("    #[test]\n    fn hetero149_legacy_count", i)
test = red[i:j]
i = s.index("    #[test]\n    fn hetero149_legacy_count")
s = s[:i] + test + s[i:]
a = s.index("fn interior144<G:")
b = s.index("struct ExpansionView", a)
f = s[a:b]
f = rep(f, "fn interior144<G: GameState>(", "fn interior_impl150<G: GameState>(")
f = rep(
    f,
    "    facts: &[Fact<G::Move>],\n) -> Value {",
    "    facts: &[Fact<G::Move>],\n    emit:bool,\n) -> Value {",
)
f = rep(
    f,
    "    let mut rows = vec![];",
    "    let mut rows = vec![];\n    let mut accepted=0usize;",
)
f = rep(f, "if rows.len() >= 4", "if accepted >= 4")
f = rep(
    f,
    "            ids.push(state.move_to_idx(m));",
    "            if emit{ids.push(state.move_to_idx(m));}",
)
f = rep(f, "        let ns = legal", "        let ns = legal")
# Count-only path uses identical legality/visit criteria without materializing vectors/features.
f = rep(
    f,
    "        let ns = legal\n",
    """        if !emit{
            let sum:u32=legal.iter().map(|m|map[m].n.load(Ordering::Relaxed)).sum();
            if sum==0{missing_visits+=1;skipped+=1;continue;}
            accepted+=1;continue;
        }
        let ns = legal
""",
)
f = rep(f, "        let qs = legal", "        accepted+=1;\n        let qs = legal")
f = rep(
    f,
    '    json!({"rows":rows,',
    '    if !emit{return json!({"count":accepted,"examined":examined,"skipped":skipped,"missing_node":missing_node,"missing_visits":missing_visits,"mismatched_legal":mismatched_legal});}\n    assert_eq!(accepted,rows.len());\n    json!({"rows":rows,',
)
s = (
    s[:a]
    + """fn interior144<G:GameState>(root:&G,h:&[G::Move],engine:&MctsEngine<G>,mem:&Memory<G::Move>,facts:&[Fact<G::Move>])->Value{
 interior_impl150(root,h,engine,mem,facts,true)
}
"""
    + f
    + s[b:]
)
# New LE observer has the same path and no change in search.
s = rep(s, '"CA", "BV", "DV", "OS"', '"CA", "BV", "DV", "LE", "OS"')
s = rep(s, '"AH", "PB", "PF"', '"AH", "PB", "PF","P0","PO","PT","PP","PH","PR"')
s = rep(
    s,
    '            | "DV"\n            | "OS"',
    '            | "DV"\n            | "LE"\n            | "P0" | "PO" | "PT" | "PP" | "PH" | "PR"\n            | "OS"',
)
s = s.replace('"CA" | "BV" | "DV" | "OS"', '"CA" | "BV" | "DV" | "LE" | "OS"')
s = s.replace('"CA" | "BV" | "DV")', '"CA" | "BV" | "DV" | "LE")')
s = rep(
    s,
    '                    | "DV"\n                    | "OS"',
    '                    | "DV"\n                    | "LE"\n                    | "OS"',
    2,
)
# LE intentionally omits old payload, but calculates the exact same accepted count.
s = rep(
    s,
    'let interior = if matches!(arm, "OX" | "LX" | "TL" | "CA" | "BV" | "DV" | "LE")',
    'let interior = if matches!(arm, "OX" | "LX" | "TL" | "CA" | "BV" | "DV")',
)
s = rep(
    s,
    "    let expansion145 = match arm {",
    """    let legacy_lean=if arm=="LE"{Some(interior_impl150(s,h,&engine,mem,&events,false))}else{None};
    let expansion145 = match arm {
        "LE"=>Some(export148(s,h,&engine,mem,&events,&compact,true,Some(legacy_lean.as_ref().unwrap()["count"].as_u64().unwrap() as usize))),
""",
)
s = rep(s, '    let receipt = json!({"arm":', '    let mut receipt = json!({"arm":')
s = rep(
    s,
    "    (best, receipt)\n}",
    """    if arm=="LE"{
      receipt["schema150"]=json!("lean_expansion_v1");
      receipt["legacy_count150"]=legacy_lean.as_ref().unwrap()["count"].clone();
      receipt["legacy_summary150"]=legacy_lean.unwrap();
    }
    (best, receipt)
}""",
)
# Actual resource purchase alternatives: do not modify the old PB/PF or A/AH.
s = rep(
    s,
    "    if witness.is_none() && target.is_some() {",
    """    let mut override_best=None;
    if matches!(arm,"P0"|"PO"|"PT"|"PP"|"PH"|"PR"){
        let mut steps=vec![];
        if witness.is_none(){
            while engine.root.n_total.load(Ordering::Relaxed)<12.min(cap){
              iterate141(&engine,scratch.as_mut().unwrap(),None,None);
            }
        }
        let incumbent=witness.map(|i|legal[i]).unwrap_or_else(||engine.best_move().expect("prefix move"));
        let bi=legal.iter().position(|m|*m==incumbent).unwrap();
        let calls0=engine.evaluator_call_count();
        let visits0=engine.root.n_total.load(Ordering::Relaxed);
        let mut ps=vec![(0u32,None::<f32>);legal.len()];
        let mut choices=vec![];
        for (ei,e) in engine.root.read_edges().iter().enumerate(){
          let i=legal.iter().position(|m|*m==e.mv).unwrap();
          let n=e.n.load(Ordering::Relaxed);
          let q=if n>0{Some(e.q())}else{None};ps[i]=(n,q);
          if i!=bi && bs[i].1>=bs[bi].0 && e.child.terminal_value.is_none(){
            let mu=f64::from(n)*f64::from(q.unwrap_or(0.))/f64::from(n+2);
            let hi=mu+((1.-mu*mu).max(0.)/f64::from(n+3)).sqrt();
            choices.push((ei,i,hi));
          }
        }
        choices.sort_by(|a,b|b.2.total_cmp(&a.2).then(a.1.cmp(&b.1)));
        let challenger=choices.first().map(|a|a.1);
        let edge=choices.first().map(|a|a.0);
        let v0=f64::from(ps[bi].1.unwrap_or(0.));
        let qmax=ps.iter().enumerate().filter(|(i,_)|*i!=bi).map(|(_,q)|f64::from(q.1.unwrap_or(0.))).fold(-1.,f64::max);
        let gap=v0-qmax;let bucket=if gap<=0.25{"near"}else{"far"};
        let chosen=if witness.is_some(){"P0".to_owned()}else if arm=="PR"{
          let policy=std::env::var("QUARTZ150_ROUTER").unwrap_or_else(|_|"P0:P0".into());
          let (a,b)=policy.split_once(':').expect("near:far");
          let v=if bucket=="near"{a}else{b};
          assert!(["P0","PO","PT","PP","PH"].contains(&v));v.to_owned()
        }else{arm.to_owned()};
        let before_bounds=bs.clone();
        if matches!(chosen.as_str(),"PP"|"PH") && witness.is_none(){
          let mut opts=vec![bi];if let Some(j)=challenger{opts.push(j);}
          for (j,i) in opts.into_iter().enumerate(){
            if bs[i]!=UNKNOWN{continue;}
            let m=legal[i];let node=hint::<G>(Some(&engine.root),m);let mut path=h.to_vec();path.push(m);
            let t=advance(s,m,&mut paid);let cap0=if j==0&&challenger.is_some(){48}else{96};
            let _=solve(&t,node,&mut path,mem,&mut events,&mut paid,cap0,4,true,true);
            bs=root_bounds(&legal,h,mem);witness=linear_witness(&bs);if witness.is_some(){break;}
          }
        }
        if witness.is_none()&&matches!(chosen.as_str(),"PO"|"PT"|"PH") && (chosen!="PT"||edge.is_some()){
          while engine.evaluator_call_count()<calls0+4 && engine.root.n_total.load(Ordering::Relaxed)<cap.min(visits0+32){
            let old=engine.evaluator_call_count();
            let actual=iterate141(&engine,scratch.as_mut().unwrap(),if chosen=="PT"{edge}else{None},None);
            let debit=engine.evaluator_call_count()-old;assert!(debit<=1);
            steps.push(json!({"edge":actual,"debit":debit}));
          }
        }
        if witness.is_none()&&matches!(chosen.as_str(),"PP"|"PH"){
          let native=engine.best_move().expect("prefix/continuation");
          let k=legal.iter().position(|m|*m==native).unwrap();
          let j=(0..legal.len()).max_by_key(|&j|(bs[j].0,std::cmp::Reverse(j))).unwrap();
          if bs[k].1<bs[j].0{override_best=Some(legal[j]);}
        }
        assert!(engine.evaluator_call_count()<=calls0+4 && paid.nodes<=96);
        purchase=json!({"contract":"resource150_v1","requested":arm,"chosen":chosen,"bucket":bucket,"gap":gap,"prefix_calls":calls0,"prefix_visits":visits0,"prefix_best":bi,"prefix_stats":ps,"prefix_bounds":before_bounds,"challenger":challenger,"forced_edge":edge,"steps":steps,"override":override_best.map(|m|s.move_to_idx(m)),"new_calls":engine.evaluator_call_count()-calls0});
        stop=if witness.is_some(){"resource_certificate"}else{"resource_stop"};
        prefix.push(json!({"at":visits0,"evals":calls0,"bounds":before_bounds,"certificate":None::<usize>}));
    } else if witness.is_none() && target.is_some() {""",
)
s = rep(
    s,
    '        .map(|i| legal[i])\n        .unwrap_or_else(|| engine.best_move().expect("no native move"));',
    '        .map(|i| legal[i]).or(override_best)\n        .unwrap_or_else(|| engine.best_move().expect("no native move"));',
)
# Keep previous CLI seeds, args, and outputs intact. Only new cli150 activates new panel.
a = s.index("fn lane<G: GameState>(")
s = (
    s[:a]
    + """static CYCLE150:std::sync::atomic::AtomicBool=std::sync::atomic::AtomicBool::new(false);
fn new_cycle()->bool{CYCLE150.load(Ordering::Relaxed)}
pub(crate) fn cli150(args:&[String]){CYCLE150.store(true,Ordering::Relaxed);cli(args)}
"""
    + s[a:]
)
s = rep(
    s,
    "    let seeds: Vec<u64> = match split {",
    """    let seeds:Vec<u64>=if new_cycle(){match split{
        "train"=>(1501000..1501048).collect(),
        "calibration"=>(1502000..1502016).collect(),
        "acceptance"=>(1502500..1502516).collect(),
        "test"|"neural"=>(1503000..1503016).collect(),
        "arena"=>vec![1504000,1504001],
        "arena_native"=>vec![1505000,1505001],
        "profile"=>(1508000..1508004).collect(),
        "probe_cal"=>(1508500..1508596).collect(),
        "probe_accept"=>(1508600..1508648).collect(),
        "probe_test"|"probe_route"=>(1508700..1508796).collect(),
        _=>panic!("bad150 split"),
    }}else{match split {""",
)
s = rep(
    s,
    '        _ => panic!("bad split"),\n    };',
    '        _ => panic!("bad split"),\n    }};',
)
s = rep(
    s,
    '        let nply = if split == "probe" {',
    """        let nply=if new_cycle()&&split.starts_with("probe_"){
          match name{"tictactoe"=>[2,3,4,5,6][ix%5],"hex5"=>[19,20,21][ix%3],"gravity_connect4"=>[28,29,30,32][ix%4],_=>plies(name,ix)}
        }else if split == "probe" {""",
)
s = rep(
    s,
    '            let arm = std::env::var("QUARTZ149_PROFILE_ARM").unwrap();\n            assert!(["CA", "BV", "DV"].contains(&arm.as_str()));',
    """            let arm=std::env::var(if new_cycle(){"QUARTZ150_PROFILE_ARM"}else{"QUARTZ149_PROFILE_ARM"}).unwrap();
            assert!(if new_cycle(){["DV","LE"].contains(&arm.as_str())}else{["CA","BV","DV"].contains(&arm.as_str())});""",
)
s = rep(
    s,
    '        if split == "probe" {',
    """        if new_cycle()&&split.starts_with("probe_"){
          let mut arms=serde_json::Map::new();
          let keys=if split=="probe_route"{vec!["PR"]}else{vec!["P0","PO","PT","PP","PH"]};
          for a in keys{
            let (_,r)=timed(&s,&h,&eval,prepare,child,a,44,seed,&mut Memory::default());
            arms.insert(a.into(),r);
          }
          println!("{}",json!({"type":"probe150","lane":name,"family":seed,"history":ids,"history_debug":hist_debug(&h),"legal":s.legal_moves().iter().map(|&m|s.move_to_idx(m)).collect::<Vec<_>>(),"x":nn::features(&s),"player":s.current_player(),"n_actions":s.num_actions(),"arms":arms}));
          continue;
        }
        if split == "probe" {""",
)
# Fresh bounded panel uses three actual native arms plus two reverse timing pairs.
s = rep(
    s,
    '        if matches!(\n            split,\n            "train" | "calibration" | "acceptance" | "test" | "cal_small" | "test_small"\n        ) {',
    """        if new_cycle()&&matches!(split,"train"|"calibration"|"acceptance"|"test"){
          let (_,b)=timed(&s,&h,&eval,prepare,child,"B",64,seed,&mut Memory::default());
          let mut teachers=serde_json::Map::new();teachers.insert("B".into(),b.clone());
          for arm in ["DV","LE"]{
            let(_,r)=timed(&s,&h,&eval,prepare,child,arm,64,seed,&mut Memory::default());teachers.insert(arm.into(),r);
          }
          let reference=if split!="train"{Some(timed(&s,&h,&refs[0],prepare,child,"B",256,seed^0x143333,&mut Memory::default()).1)}else{None};
          let mut pairs=vec![];
          if split=="test"{
            let mut order=vec!["DV","LE"];order.shuffle(&mut StdRng::seed_from_u64(seed^150));
            for rep in 0..2{
              let mut a=serde_json::Map::new();
              for &arm in &order{a.insert(arm.into(),timed(&s,&h,&eval,prepare,child,arm,64,seed,&mut Memory::default()).1);}
              pairs.push(json!({"repeat":rep,"order":order,"arms":a}));order.reverse();
            }
          }
          println!("{}",json!({"type":"sample150","lane":name,"split":split,"family":seed,"history":ids,"history_debug":hist_debug(&h),"player":s.current_player(),"n_actions":s.num_actions(),"x":nn::features(&s),"legal":b["legal"],"legal_debug":b["legal_debug"],"B":b,"teachers143":teachers,"reference":reference,"pairs143":pairs,"trajectory142":trajectory,"eval_identity":if name=="rapfi15"{"rapfi_locked_nnue"}else{"ShortRollout6_seed139"}}));
        }else if matches!(
            split,
            "train" | "calibration" | "acceptance" | "test" | "cal_small" | "test_small"
        ) {""",
)
s = rep(
    s,
    "            1499000 + i as u64,",
    "            (if new_cycle(){1509000}else{1499000})+i as u64,",
)
# actual opt-in regression on more than one root, resource prefix equality and bound.
i = s.index("    #[test]\n    fn hetero150_lean_contract")
s = (
    s[:i]
    + """    #[test]
    fn hetero150_resource_contract(){
      let ev:Arc<dyn Evaluator<TicTacToe>>=Arc::new(ShortRollout{max_depth:6,draw_value:0.,seed:Some(139)});
      for h in [[4,0],[0,4],[1,4],[4,8]]{
        let s=TicTacToe::initial().apply_move(h[0]).apply_move(h[1]);
        let(_,b)=search(&s,&h,&ev,&||{},"P0",44,150,&mut Memory::default());
        for a in ["PO","PT","PP","PH"]{
          let(_,q)=search(&s,&h,&ev,&||{},a,44,150,&mut Memory::default());
          for k in ["prefix_calls","prefix_visits","prefix_best","prefix_stats","prefix_bounds","bucket","challenger"]{assert_eq!(b["purchase"][k],q["purchase"][k],"{a} {k}");}
          assert!(q["evals"].as_u64().unwrap()<=b["evals"].as_u64().unwrap()+4);
          assert!(q["paid"]["nodes"].as_u64().unwrap()<=96);
        }
      }
    }
"""
    + s[i:]
)
(ROOT / "src/mcts/hetero149.rs").write_text(s)
p = ROOT / "src/main.rs"
s = p.read_text()
a = '    if args.get(1).is_some_and(|a|a=="--hetero149"){mcts::hetero149::cli(&args[2..]);return;}'
p.write_text(
    rep(
        s,
        a,
        a
        + '\n    if args.get(1).is_some_and(|a|a=="--hetero150"){mcts::hetero149::cli150(&args[2..]);return;}',
    )
)
