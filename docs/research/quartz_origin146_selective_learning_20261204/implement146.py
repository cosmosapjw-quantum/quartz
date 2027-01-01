from checkpoint146 import *


def rep(s, a, b, n=1):
    assert s.count(a) == n, (a[:140], s.count(a), n)
    return s.replace(a, b)


s = (ROOT / "src/mcts/hetero145.rs").read_text()
i = s.index("fn search<G:")
s = (
    s[:i]
    + """// Same receipt selection as eager export, without eagerly serializing features and proof support.
fn lazy_order(labels:&[Option<i8>],raw:&[f32])->Vec<usize>{
 assert_eq!(labels.len(),raw.len());
 let mut queues=[Vec::new(),Vec::new(),Vec::new()];
 let mut order=(0..labels.len()).filter(|&i|labels[i].is_some()).collect::<Vec<_>>();
 let err=|i:usize|(f64::from(labels[i].unwrap())-f64::from(raw[i])).abs();
 order.sort_by(|&i,&j|err(j).total_cmp(&err(i)).then(i.cmp(&j)));
 for i in order{queues[(labels[i].unwrap()+1) as usize].push(i);}
 let mut out=Vec::new();
 while out.len()<4{
  let mut any=false;
  for q in &mut queues{if !q.is_empty()&&out.len()<4{out.push(q.remove(0));any=true}}
  if !any{break}
 }
 out
}
fn validate146<G:GameState>(root:&G,h:&[G::Move],r:&Expansion<G::Move>,engine:&MctsEngine<G>)->Option<u32>{
 let mut s=root.clone();let mut node=Some(&*engine.root);
 for &m in &r.path[h.len()..]{
  assert!(!s.is_terminal()&&s.legal_moves().contains(&m));node=hint::<G>(node,m);s=s.apply_move(m);
 }
 assert!(!s.is_terminal()&&s.current_player()==r.actor);
 let legal=s.legal_moves();let raw=r.policy.iter().copied().collect::<HashMap<_,_>>();
 if raw.len()!=legal.len()||raw.len()!=r.policy.len()||!legal.iter().all(|m|raw.contains_key(m))||!r.value.is_finite()||r.value.abs()>1.000001{return None}
 let mut total=0f64;
 for m in &legal{let v=raw[m];if !v.is_finite()||v<0.{return None}total+=f64::from(v);}
 if total<=0.{return None}
 Some(node.filter(|n|n.is_expanded()).map_or(0,|n|n.read_edges().iter().map(|e|e.n.load(Ordering::Relaxed)).sum::<u32>()))
}
fn export146<G:GameState>(root:&G,h:&[G::Move],engine:&MctsEngine<G>,mem:&Memory<G::Move>,facts:&[Fact<G::Move>],rs:&[Expansion<G::Move>])->Value{
 let mut labels=vec![None;rs.len()];let mut ordinary=vec![];let mut invalid=0;let mut exact_n=0;let mut zero=0;
 for (i,r) in rs.iter().enumerate(){
  let Some(visits)=validate146(root,h,r,engine)else{invalid+=1;continue};
  labels[i]=mem.facts.get(r.path.as_slice()).copied();
  if labels[i].is_some(){exact_n+=1;zero+=usize::from(visits==0);}else{ordinary.push(i)}
 }
 let ordinary_n=ordinary.len();
 let order=lazy_order(&labels,&rs.iter().map(|r|r.value).collect::<Vec<_>>());
 let mut pairs=vec![];
 for i in order{
  if ordinary.is_empty(){break}
  let depth=rs[i].path.len()-h.len();let actor=rs[i].actor;
  let j=(0..ordinary.len()).min_by_key(|&j|{let q=&rs[ordinary[j]];((q.path.len()-h.len()).abs_diff(depth),u8::from(q.actor!=actor),j)}).unwrap();
  let k=ordinary.remove(j);
  let x=expansion_row(root,h,&rs[i],mem,engine).expect("validated exact receipt");
  let y=expansion_row(root,h,&rs[k],mem,engine).expect("validated ordinary receipt");
  pairs.push(json!({"exact":x,"ordinary":y,"same_depth":rs[i].path.len()==rs[k].path.len()}));
 }
 let old=interior144(root,h,engine,mem,facts);
 json!({"pairs":pairs,"captures":rs.len(),"invalid":invalid,"exact_available":exact_n,"ordinary_available":ordinary_n,"exact_without_visits":zero,"legacy_visited":old["rows"].as_array().unwrap().len(),"proof_nonterminal":facts.iter().filter(|f|!f.terminal).count()})
}
"""
    + s[i:]
)
s = rep(
    s,
    "fn allocation<G: GameState>(engine: &MctsEngine<G>, h: usize)",
    "fn allocation<G: GameState>(engine: &MctsEngine<G>, h: usize,last:Option<usize>,fee:f64)",
)
s = rep(
    s,
    "    let chosen = (0..rows.len())\n        .filter(|&i| scores[i] > 1e-12)",
    """    let adjusted=scores.iter().enumerate().map(|(i,&v)|(v-if last.is_some_and(|j|j!=i){fee}else{0.}).max(0.)).collect::<Vec<_>>();
    let chosen = (0..rows.len())
        .filter(|&i| adjusted[i] > 1e-12)""",
)
s = rep(
    s,
    "            scores[i]\n                .total_cmp(&scores[j])",
    "            adjusted[i]\n                .total_cmp(&adjusted[j])",
)
s = rep(
    s,
    '"chosen":chosen,"horizon":h,"price":0.01',
    '"chosen":chosen,"horizon":h,"price":0.01,"adjusted":adjusted,"last":last,"switch_fee":fee',
)
s = s.replace('"OX" | "OS"', '"OX" | "LX" | "OS"').replace(
    '"OS" | "OX"', '"OS" | "OX" | "LX"'
)
s = rep(s, '"OX", "OS", "M0", "P"', '"OX", "LX", "OS", "M0", "P"')
s = rep(s, '        "A"\n    ]', '        "A","AH"\n    ]')
s = s.replace('| "A" |', '| "A" | "AH" |')
s = rep(
    s,
    '            } else if arm == "A" && at >= 32 {',
    '            } else if matches!(arm,"A"|"AH") && at >= 32 {',
)
s = rep(
    s,
    "                    for step in 0..8 {\n                        let (choice, mut receipt) = allocation(&engine, 8 - step);",
    """                    let mut last=None;
                    for step in 0..8 {
                        let fee=if arm=="AH"{0.02}else{0.};
                        let (choice, mut receipt) = allocation(&engine, 8 - step,last,fee);""",
)
s = rep(
    s,
    "                            allocations.push(receipt);\n                        } else {",
    "                            last=Some(i);allocations.push(receipt);\n                        } else {",
)
s = rep(s, 'capture: if arm == "OX" {', 'capture: if matches!(arm,"OX"|"LX") {')
s = rep(
    s,
    '    let interior = if arm == "OX" {',
    '    let interior = if matches!(arm,"OX"|"LX") {',
)
s = rep(
    s,
    """    let expansion145 = if arm == "OX" {
        Some(export145(s, h, &engine, mem, &events, &captures))
    } else {
        None
    };""",
    """    let expansion145 = match arm{
      "OX"=>Some(export145(s,h,&engine,mem,&events,&captures)),
      "LX"=>Some(export146(s,h,&engine,mem,&events,&captures)),
      _=>None
    };""",
)
s = rep(
    s,
    "    assert_eq!(calls, engine.evaluator_call_count());\n    let best_i",
    """    let zst=Instant::now();let zcpu=thread_ns();
    let encoded_bytes=expansion145.as_ref().map_or(0,|r|serde_json::to_vec(r).unwrap().len());
    let encoding_wall=zst.elapsed().as_nanos() as u64;let encoding_cpu=thread_ns().saturating_sub(zcpu);
    let capture_payload=captures.iter().map(|r|r.path.capacity()*std::mem::size_of::<G::Move>()+r.policy.capacity()*std::mem::size_of::<(G::Move,f32)>()).sum::<usize>();
    assert_eq!(calls, engine.evaluator_call_count());
    let best_i""",
)
s = rep(
    s,
    '"expansion145":expansion145,',
    '"expansion145":expansion145,"encoding_cpu_ns":encoding_cpu,"encoding_wall_ns":encoding_wall,"encoded_bytes":encoded_bytes,"capture_payload_bytes":capture_payload,',
)
s = (
    s.replace("1451000..1451064", "1461000..1461064")
    .replace("1452000..1452024", "1462000..1462024")
    .replace("1452500..1452524", "1462500..1462524")
    .replace("1453000..1453024", "1463000..1463024")
    .replace("1454000, 1454001", "1464000, 1464001")
    .replace("1455000..1455012", "1465000..1465012")
    .replace("1455000, 1455001", "1465000, 1465001")
    .replace("1456000, 1456001", "1466000, 1466001")
)
s = rep(s, 'for arm in ["O", "OS", "OX", "M0"]', 'for arm in ["OS","OX","LX","M0"]')
# Run both allocation mutations in calibration and test, fixed/paired test only.
a = s.index('                if split == "test" {\n                    let a = timed(')
b = s.index('                    for (name, cap) in [("F12", 12), ("F32", 32)]', a)
s = (
    s[:a]
    + """                if matches!(split,"calibration"|"test"){
                 for (arm,control) in [("A","C"),("AH","CH")]{
                  let x=timed(&s,&h,&eval,prepare,child,arm,64,seed,&mut Memory::default()).1;
                  let d=x["evals"].as_u64().unwrap();
                  let y=timed(&s,&h,&eval,prepare,child,&format!("K:{d}"),512,seed,&mut Memory::default()).1;
                  extra.insert(arm.into(),x);extra.insert(control.into(),y);
                 }
                }
                if split=="test"{
"""
    + s[b:]
)
s = rep(
    s,
    'let mut order = vec!["B", "M0", "O", "OS"];',
    'let mut order=vec!["M0","OS","OX","LX"];',
)
# actual balanced panel supplied by independent Python, not pseudo labels.
i = s.index("pub(crate) fn cli(args:")
s = (
    s[:i]
    + """fn balanced_ttt(path:&str){
 let hs:Vec<Vec<usize>>=serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
 let ev:Arc<dyn Evaluator<TicTacToe>>=Arc::new(ShortRollout{max_depth:6,draw_value:0.,seed:Some(139)});
 for (i,ids) in hs.into_iter().enumerate(){
  let mut s=TicTacToe::initial();let mut h=vec![];
  for id in &ids{assert!(!s.is_terminal());let m=s.legal_moves().into_iter().find(|&m|s.move_to_idx(m)==*id).unwrap();h.push(m);s=s.apply_move(m);}
  assert!(!s.is_terminal());
  let(_,q)=timed(&s,&h,&ev,&||{},&||0,"B",64,1469000+i as u64,&mut Memory::default());
  println!("{}",json!({"history":ids,"history_debug":hist_debug(&h),"player":s.current_player(),"x":nn::features(&s),"legal":q["legal"],"receipt":q}));
 }
}
"""
    + s[i:]
)
s = rep(
    s,
    "    let dir = args.get(2).map(String::as_str);\n    match name {",
    '    let dir = args.get(2).map(String::as_str);\n    if name=="tictactoe"&&split=="balanced"{balanced_ttt(dir.unwrap());return}\n    match name {',
)
s = s.replace(
    '"--hetero145 LANE SPLIT [MODEL_DIR]"', '"--hetero146 LANE SPLIT [MODEL_DIR]"'
).replace("fn hetero145_", "fn hetero146_")
i = s.index("    #[test]\n    fn hetero146_feedback")
s = (
    s[:i]
    + """    #[test]
    fn hetero146_lazy_order(){assert_eq!(lazy_order(&[Some(1),None,Some(-1),Some(1),Some(0)],&[0.,0.,1.,-1.,0.]),vec![2,4,3,0]);}
    #[test]
    fn hetero146_lazy_parity(){
      let ev:Arc<dyn Evaluator<TicTacToe>>=Arc::new(ShortRollout{max_depth:6,draw_value:0.,seed:Some(139)});
      let mut n=0;
      for h in [[4,0],[0,4],[1,4],[4,8]]{
       let s=TicTacToe::initial().apply_move(h[0]).apply_move(h[1]);
       let(_,o)=search(&s,&h,&ev,&||{},"OX",64,146,&mut Memory::default());
       let(_,x)=search(&s,&h,&ev,&||{},"LX",64,146,&mut Memory::default());
       for k in ["best_debug","counts","q_est","evals","visits","empirical_value","facts","bounds","expansion145","interior144","encoded_bytes"]{assert_eq!(o[k],x[k],"{k}");}
       n+=x["expansion145"]["pairs"].as_array().unwrap().len();
      }
      assert!(n>0);
    }
"""
    + s[i:]
)
(ROOT / "src/mcts/hetero146.rs").write_text(s)
p = ROOT / "src/main.rs"
s = subprocess.check_output(["git", "show", BASE + ":src/main.rs"], cwd=ROOT, text=True)
a = '    if args.get(1).is_some_and(|a|a=="--hetero145"){mcts::hetero145::cli(&args[2..]);return;}'
p.write_text(
    rep(
        s,
        a,
        a
        + '\n    if args.get(1).is_some_and(|a|a=="--hetero146"){mcts::hetero146::cli(&args[2..]);return;}',
    )
)
