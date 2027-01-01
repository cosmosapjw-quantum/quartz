from checkpoint144 import *


def rep(s, a, b, n=1):
    assert s.count(a) == n, (a[:120], s.count(a), n)
    return s.replace(a, b)


s = (ROOT / "src/mcts/hetero143.rs").read_text()
i = s.index("fn risk_gate()")
j = s.index("fn residual", i)
s = (
    s[:i]
    + """fn conditional_optimal(p:&[f32],support:&[bool])->Vec<f32>{
 assert_eq!(p.len(),support.len());let n=support.iter().filter(|&&x|x).count();assert!(n>0);
 let z:f32=p.iter().zip(support).filter_map(|(&x,&b)|b.then_some(x)).sum();
 p.iter().zip(support).map(|(&x,&b)|if !b{0.}else if z>0.{x/z}else{1./n as f32}).collect()
}
fn risk_gate()->Option<(u32,f64,f64)>{
 let x=std::env::var("QUARTZ144_RISK").unwrap_or_default();if x.is_empty(){return None}
 let a=x.split(':').collect::<Vec<_>>();assert_eq!(a.len(),3);
 let t=a[0].parse().unwrap();let p:f64=a[1].parse().unwrap();let e:f64=a[2].parse().unwrap();
 assert!(matches!(t,12|32)&&[0.02,0.04].contains(&p)&&[0.75,1.25].contains(&e));Some((t,p,e))
}
"""
    + s[j:]
)
s = rep(
    s,
    """                        m,
                    )
                }
            })""",
    """                        m,
                    )*m as f64-0.005*m as f64
                }
            })""",
)
# Real rule replay, no NN purchase. Use only empirical interior states with complete legal edge coverage and positive visits.
i = s.index("fn search<G:")
s = (
    s[:i]
    + """fn interior144<G:GameState>(root:&G,h:&[G::Move],engine:&MctsEngine<G>,mem:&Memory<G::Move>,facts:&[Fact<G::Move>])->Value{
 let mut rows=vec![];let mut examined=0;let mut skipped=0;let mut missing_node=0;let mut missing_visits=0;let mut mismatched_legal=0;
 for f in facts.iter().filter(|f|!f.terminal){
  if rows.len()>=4{break}
  examined+=1;assert!(f.path.starts_with(h)&&f.path.len()>h.len());
  let mut state=root.clone();let mut node=Some(&*engine.root);let mut ids=vec![];
  for &m in &f.path[h.len()..]{
   assert!(!state.is_terminal()&&state.legal_moves().contains(&m));
   ids.push(state.move_to_idx(m));node=hint::<G>(node,m);state=state.apply_move(m);
  }
  assert!(!state.is_terminal());
  let Some(node)=node.filter(|n|n.is_expanded()) else{missing_node+=1;skipped+=1;continue};
  let legal=state.legal_moves();let edges=node.read_edges();
  let map=edges.iter().map(|e|(e.mv,e)).collect::<HashMap<_,_>>();
  if map.len()!=legal.len()||!legal.iter().all(|m|map.contains_key(m)){mismatched_legal+=1;skipped+=1;continue}
  let ns=legal.iter().map(|m|map[m].n.load(Ordering::Relaxed)).collect::<Vec<_>>();
  let sum:u32=ns.iter().sum();if sum==0{missing_visits+=1;skipped+=1;continue}
  let qs=legal.iter().map(|m|f64::from(map[m].q())).collect::<Vec<_>>();
  let y=(ns.iter().zip(&qs).map(|(&n,&q)|f64::from(n)*q).sum::<f64>()/f64::from(sum)) as f32;
  let p=ns.iter().map(|&n|n as f32/sum as f32).collect::<Vec<_>>();
  let mut path=f.path.clone();
  let child=legal.iter().map(|&m|{path.push(m);let x=mem.facts.get(path.as_slice()).map(|v|-*v);path.pop();x}).collect::<Vec<_>>();
  let support=child.iter().map(|&x|x==Some(f.value)).collect::<Vec<_>>();
  assert!(support.iter().any(|&x|x));
  assert!(child.iter().flatten().all(|&x|x<=f.value));
  let q=conditional_optimal(&p,&support);
  rows.push(json!({"suffix":hist_debug(&f.path[h.len()..]),"suffix_ids":ids,"player":state.current_player(),"x":nn::features(&state),"legal":legal.iter().map(|&m|state.move_to_idx(m)).collect::<Vec<_>>(),"legal_debug":hist_debug(&legal),"counts":ns,"q_est":qs,"empirical":p,"value_empirical":y,"value_exact":f.value,"child_exact":child,"support":support,"policy_exact":q,"n_actions":state.num_actions()}));
 }
 json!({"rows":rows,"examined":examined,"skipped":skipped,"missing_node":missing_node,"missing_visits":missing_visits,"mismatched_legal":mismatched_legal})
}
"""
    + s[i:]
)
s = rep(
    s,
    '["B", "S", "S_old", "O", "P", "T", "R", "M", "F", "J", "V", "E", "N", "H", "A"]',
    '["B","S","S_old","O","OX","M0","P","T","R","M","F","J","V","E","N","H","A"]',
)
s = rep(
    s,
    'if matches!(arm, "N" | "H" | "A" | "O") || target.is_some() || time_target.is_some()',
    'if matches!(arm,"N"|"H"|"A"|"O"|"OX"|"M0") || target.is_some() || time_target.is_some()',
)
s = rep(
    s, '            if arm == "O" {', '            if matches!(arm,"O"|"OX"|"M0") {'
)
s = rep(
    s,
    "                    iterate143(&engine, scratch.as_mut().unwrap(), None, None, Some(&mut o));",
    '                    iterate143(&engine,scratch.as_mut().unwrap(),None,None,if arm=="M0"{None}else{Some(&mut o)});',
)
s = rep(
    s,
    '            let mut scan = !matches!(arm, "B" | "V" | "A" | "S" | "O");',
    '            let mut scan = !matches!(arm,"B"|"V"|"A"|"S"|"O"|"OX"|"M0");',
)
s = rep(
    s,
    '            if matches!(arm, "B" | "V" | "A" | "S" | "O") {',
    '            if matches!(arm,"B"|"V"|"A"|"S"|"O"|"OX"|"M0"){',
)
s = rep(
    s,
    """                    && stop_gate.is_some_and(|(t, p)| {
                        t == at
                            && at < cap
                            && r.as_ref()
                                .is_some_and(|r| r["price"].as_f64().unwrap() <= p)
                    })""",
    """                    && stop_gate.is_some_and(|(t,p,e)|t==at&&at<cap&&r.as_ref().is_some_and(|r|r["price"].as_f64().unwrap()<=p&&r["risk"].as_f64().unwrap()<=e))""",
)
# Count every actual edge read in observer's preflight, not just positive scans.
s = rep(
    s,
    """        if !terminal
            && !node
                .read_edges()
                .iter()
                .any(|e| e.child.terminal_value.is_some())
        {
            return;
        }""",
    """        if !terminal && !node.read_edges().iter().any(|e|{self.work.edge_reads+=1;e.child.terminal_value.is_some()}){return;}""",
)
s = rep(
    s,
    "    assert_eq!(audited, total);\n    let best_i",
    """    assert_eq!(audited,total);
    let exst=Instant::now();let excpu=thread_ns();
    let interior=if arm=="OX"{Some(interior144(s,h,&engine,mem,&events))}else{None};
    let export_wall=exst.elapsed().as_nanos() as u64;let export_cpu=thread_ns().saturating_sub(excpu);
    assert_eq!(calls,engine.evaluator_call_count());
    let best_i""",
)
s = rep(
    s,
    '"time_target143":time_target,',
    '"interior144":interior,"export_wall_ns":export_wall,"export_cpu_ns":export_cpu,"time_target143":time_target,',
)
s = (
    s.replace("1431000..1431064", "1441000..1441064")
    .replace("1432000..1432024", "1442000..1442024")
    .replace("1432500..1432524", "1442500..1442524")
    .replace("1433000..1433024", "1443000..1443024")
    .replace("1434000, 1434001", "1444000, 1444001")
    .replace("1435000..1435024", "1445000..1445012")
    .replace("1435000, 1435001", "1445000, 1445001")
    .replace("1436000, 1436001", "1446000, 1446001")
)
s = rep(
    s,
    """                max_depth: 6,
                draw_value: 0.,
                seed: Some(14111),""",
    """                max_depth: 16,
                draw_value: 0.,
                seed: Some(14411),""",
)
s = rep(
    s,
    """                max_depth: 6,
                draw_value: 0.,
                seed: Some(14112),""",
    """                max_depth: 32,
                draw_value: 0.,
                seed: Some(14412),""",
)
# Keep original B256 evaluator as root target? independent longer16 uses ref[0], identity explicitly recorded.
s = rep(
    s, '            for arm in ["S", "O"] {', '            for arm in ["S","OX","M0"] {'
)
a = s.index('            let o = &teachers["O"];')
b = s.index("            let mut extra", a)
s = s[:a] + s[b:]
s = rep(
    s,
    '                    let mut order = vec!["B", "S", "O"];',
    '                    let mut order=vec!["B","S","M0","O"];',
)
s = rep(
    s,
    '                    extra.insert("C".into(), c);',
    """                    extra.insert("C".into(),c);
                    for (name,cap) in [("F12",12),("F32",32)]{
                     extra.insert(name.into(),timed(&s,&h,&eval,prepare,child,"B",cap,seed,&mut Memory::default()).1);
                    }""",
)
s = s.replace(
    '"--hetero143 LANE SPLIT [MODEL_DIR]"', '"--hetero144 LANE SPLIT [MODEL_DIR]"'
).replace("fn hetero143_", "fn hetero144_")
i = s.index("    #[test]\n    fn hetero144_strict_ties")
s = (
    s[:i]
    + """    #[test]
    fn hetero144_support(){
     let q=conditional_optimal(&[0.2,0.3,0.5],&[true,true,false]);assert!((q[0]-0.4).abs()<1e-6&&(q[1]-0.6).abs()<1e-6&&q[2]==0.);
     assert_eq!(conditional_optimal(&[0.,0.,1.],&[true,true,false]),vec![0.5,0.5,0.]);
    }
    #[test]
    fn hetero144_manual_and_interior(){
     let ev:Arc<dyn Evaluator<TicTacToe>>=Arc::new(ShortRollout{max_depth:6,draw_value:0.,seed:Some(139)});
     let mut emitted=0;
     for h in [[4,0],[0,4],[1,4],[4,8]]{
      let s=TicTacToe::initial().apply_move(h[0]).apply_move(h[1]);
      let(_,m)=search(&s,&h,&ev,&||{},"M0",64,144,&mut Memory::default());
      let(_,o)=search(&s,&h,&ev,&||{},"OX",64,144,&mut Memory::default());
      for k in ["best_debug","counts","q_est","evals","visits","empirical_value"]{assert_eq!(m[k],o[k],"{k}");}
      for r in o["interior144"]["rows"].as_array().unwrap(){emitted+=1;assert!(r["support"].as_array().unwrap().iter().any(|x|x==true));}
     }
     assert!(emitted>0);
    }
"""
    + s[i:]
)
(ROOT / "src/mcts/hetero144.rs").write_text(s)
p = ROOT / "src/main.rs"
s = subprocess.check_output(["git", "show", BASE + ":src/main.rs"], cwd=ROOT, text=True)
a = '    if args.get(1).is_some_and(|a|a=="--hetero143"){mcts::hetero143::cli(&args[2..]);return;}'
p.write_text(
    rep(
        s,
        a,
        a
        + '\n    if args.get(1).is_some_and(|a|a=="--hetero144"){mcts::hetero144::cli(&args[2..]);return;}',
    )
)
