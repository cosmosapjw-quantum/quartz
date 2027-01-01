from checkpoint148 import *


def rep(s, a, b, n=1):
    assert s.count(a) == n, (a[:140], s.count(a), n)
    return s.replace(a, b)


s = (ROOT / "src/mcts/hetero147.rs").read_text()
i = s.index("struct Observer<'a")
s = (
    s[:i]
    + """// Immutable offsets, not pointers into a growable Vec. Suffix is inline.
struct CompactRow<M:Copy>{
 suffix:smallvec::SmallVec<[M;3]>,span:std::ops::Range<usize>,
 actor:i8,value:f32,debit:u64,iteration:u32,token:PolicyToken,
}
struct CompactCapture<M:Copy>{rows:Vec<CompactRow<M>>,raw:Vec<(M,f32)>}
impl<M:Copy> CompactCapture<M>{
 fn new()->Self{Self{rows:vec![],raw:vec![]}}
}
fn push_span<M:Copy>(pool:&mut Vec<(M,f32)>,raw:&[(M,f32)])->std::ops::Range<usize>{
 let start=pool.len();pool.extend_from_slice(raw);start..pool.len()
}
"""
    + s[i:]
)
s = rep(
    s,
    "    tokenized: bool,\n    capture:",
    "    tokenized: bool,\n    compact:Option<&'a mut CompactCapture<G::Move>>,\n    capture:",
)
s = rep(
    s,
    "observer.as_ref().is_some_and(|o| o.capture.is_some())",
    "observer.as_ref().is_some_and(|o|o.capture.is_some()||o.compact.is_some())",
)
a = s.index("                let mut h = o.history.to_vec();")
b = s.index("            super::expand::expand_with_result_in_place(", a)
old = s[a:b]
assert old.endswith("            }\n")
s = (
    s[:a]
    + """                if let Some(c)=o.compact.as_deref_mut(){
                 if !scratch.state_mut().is_terminal(){
                  let mut suffix=smallvec::SmallVec::<[G::Move;3]>::new();
                  for edge in &sel.path{suffix.push(edge.parent.read_edges()[edge.edge_idx].mv);}
                  assert!(!suffix.spilled()&&!c.rows.iter().any(|r|r.suffix==suffix));
                  let token=if policy_valid(&scratch.state_mut().legal_moves(),evaluation.value,&evaluation.policy){PolicyToken::Valid}else{PolicyToken::Invalid};
                  let span=match token{PolicyToken::Valid=>push_span(&mut c.raw,&evaluation.policy),PolicyToken::Invalid=>c.raw.len()..c.raw.len()};
                  c.rows.push(CompactRow{suffix,span,actor:scratch.state_mut().current_player(),value:evaluation.value,debit,iteration:before,token});
                 }
                }else{
"""
    + old[: -len("            }\n")]
    + """                }
            }
"""
    + s[b:]
)
a = s.index("fn search<G:")
s = (
    s[:a]
    + """fn compact_row<G:GameState>(root:&G,h:&[G::Move],r:&CompactRow<G::Move>,raw:&[(G::Move,f32)],mem:&Memory<G::Move>,engine:&MctsEngine<G>)->Value{
 let mut path=h.to_vec();path.extend_from_slice(&r.suffix);
 let x=Expansion{path,actor:r.actor,value:r.value,policy:raw[r.span.clone()].to_vec(),debit:r.debit,iteration:r.iteration,token:Some(r.token)};
 expansion_row(root,h,&x,mem,engine).expect("validated compact row")
}
fn export148<G:GameState>(root:&G,h:&[G::Move],engine:&MctsEngine<G>,mem:&Memory<G::Move>,facts:&[Fact<G::Move>],c:&CompactCapture<G::Move>)->Value{
 let rs=&c.rows;let mut labels=vec![None;rs.len()];let mut ordinary=vec![];let mut invalid=0;let mut exact_n=0;let mut zero=0;
 let mut path=h.to_vec();let mut end=0;
 for(i,r)in rs.iter().enumerate(){
  assert_eq!(r.span.start,end);assert!(r.span.end<=c.raw.len());end=r.span.end;
  match r.token{PolicyToken::Invalid=>{assert!(r.span.is_empty());invalid+=1;continue},PolicyToken::Valid=>{}}
  path.extend_from_slice(&r.suffix);labels[i]=mem.facts.get(path.as_slice()).copied();path.truncate(h.len());
  if labels[i].is_some(){
   exact_n+=1;let mut node=Some(&*engine.root);
   for &m in &r.suffix{node=hint::<G>(node,m);}
   let visits=node.filter(|n|n.is_expanded()).map_or(0,|n|n.read_edges().iter().map(|e|e.n.load(Ordering::Relaxed)).sum::<u32>());
   zero+=usize::from(visits==0);
  }else{ordinary.push(i)}
 }
 assert_eq!(end,c.raw.len());
 let ordinary_n=ordinary.len();let order=lazy_order(&labels,&rs.iter().map(|r|r.value).collect::<Vec<_>>());let mut pairs=vec![];
 for i in order{
  if ordinary.is_empty(){break}
  let depth=rs[i].suffix.len();let actor=rs[i].actor;
  let j=(0..ordinary.len()).min_by_key(|&j|{let q=&rs[ordinary[j]];(q.suffix.len().abs_diff(depth),u8::from(q.actor!=actor),j)}).unwrap();
  let k=ordinary.remove(j);
  let x=compact_row(root,h,&rs[i],&c.raw,mem,engine);let y=compact_row(root,h,&rs[k],&c.raw,mem,engine);
  pairs.push(json!({"exact":x,"ordinary":y,"same_depth":rs[i].suffix.len()==rs[k].suffix.len()}));
 }
 let old=interior144(root,h,engine,mem,facts);
 json!({"pairs":pairs,"captures":rs.len(),"invalid":invalid,"exact_available":exact_n,"ordinary_available":ordinary_n,"exact_without_visits":zero,"legacy_visited":old["rows"].as_array().unwrap().len(),"proof_nonterminal":facts.iter().filter(|f|!f.terminal).count()})
}
"""
    + s[a:]
)
# Opt-in CA and exact same empirical path.
s = s.replace('"OX" | "LX" | "TL"', '"OX" | "LX" | "TL" | "CA"')
s = rep(s, '"OX", "LX", "TL", "OS"', '"OX", "LX", "TL", "CA", "OS"')
s = rep(
    s,
    "    let mut captures = vec![];",
    "    let mut captures=vec![];\n    let mut compact=CompactCapture::new();",
)
s = rep(
    s,
    '                    tokenized: arm == "TL",\n                    capture: if matches!(arm, "OX" | "LX" | "TL" | "CA") {',
    '                    tokenized:arm=="TL",\n                    compact:if arm=="CA"{Some(&mut compact)}else{None},\n                    capture:if matches!(arm,"OX"|"LX"|"TL"){',
)
s = rep(
    s,
    '        "TL" => Some(export147(s, h, &engine, mem, &events, &captures)),',
    '        "TL" => Some(export147(s,h,&engine,mem,&events,&captures)),\n        "CA" => Some(export148(s,h,&engine,mem,&events,&compact)),',
)
s = rep(
    s,
    "    assert_eq!(calls, engine.evaluator_call_count());\n    let best_i",
    """    let capture_owned_bytes=capture_payload+captures.capacity()*std::mem::size_of::<Expansion<G::Move>>()+compact.rows.capacity()*std::mem::size_of::<CompactRow<G::Move>>()+compact.raw.capacity()*std::mem::size_of::<(G::Move,f32)>();
    let capture_payload=if arm=="CA"{compact.raw.capacity()*std::mem::size_of::<(G::Move,f32)>()}else{capture_payload};
    assert_eq!(calls,engine.evaluator_call_count());
    let best_i""",
)
s = rep(
    s,
    '"capture_payload_bytes":capture_payload,',
    '"capture_payload_bytes":capture_payload,"capture_owned_bytes":capture_owned_bytes,',
)
# New direct probe: ordinary/forced at same prefix, candidate root move chosen by existing Bellman score once.
# Reuse A structure but expose actual prefix and fixed branch for four real visits.
s = rep(s, '"E", "N", "H", "A", "AH"', '"E", "N", "H", "A", "AH","PB","PF"')
s = s.replace('"A" | "AH" |', '"A" | "AH" | "PB" | "PF" |')
s = rep(
    s,
    '            } else if matches!(arm, "A" | "AH") && at >= 32 {',
    """            } else if matches!(arm,"PB"|"PF")&&at>=32{
                if engine.root.n_total.load(Ordering::Relaxed)==12{
                    let (choice,mut r)=allocation(&engine,4,None,0.);
                    let prior_calls=engine.evaluator_call_count();
                    r["prefix_calls"]=json!(prior_calls);r["prefix_visits"]=json!(12);
                    let chosen=choice.or_else(||engine.root.read_edges().iter().enumerate().filter(|(_,e)|e.child.terminal_value.is_none()).max_by_key(|(_,e)|e.n.load(Ordering::Relaxed)).map(|(i,_)|i));
                    r["intervention"]=json!(chosen);
                    let mut actual=vec![];let mut debit=vec![];
                    for _ in 0..4{
                      let before=engine.evaluator_call_count();
                      actual.push(iterate141(&engine,scratch.as_mut().unwrap(),if arm=="PF"{chosen}else{None},None));
                      debit.push(engine.evaluator_call_count()-before);
                    }
                    r["actual_steps"]=json!(actual);r["debits"]=json!(debit);allocations.push(r);
                }
                engine.run(&mut FixedIterations::new(at));
            } else if matches!(arm,"A"|"AH")&&at>=32 {""",
)
s = (
    s.replace("1471000..1471064", "1481000..1481064")
    .replace("1472000..1472024", "1482000..1482024")
    .replace("1472500..1472524", "1482500..1482524")
    .replace("1473000..1473024", "1483000..1483024")
    .replace("1474000, 1474001", "1484000, 1484001")
    .replace("1475000..1475012", "1485000..1485012")
    .replace("1475000, 1475001", "1485000, 1485001")
    .replace("1476000, 1476001", "1486000, 1486001")
    .replace("1478000..1478004", "1488000..1488004")
    .replace("1479000 +", "1489000 +")
    .replace("QUARTZ147_", "QUARTZ148_")
)
s = rep(
    s,
    'assert!(["LX", "TL"].contains(&arm.as_str()));',
    'assert!(["TL","CA"].contains(&arm.as_str()));',
)
s = rep(
    s,
    'for arm in ["OS", "OX", "LX", "TL", "M0"]',
    'for arm in ["OS","OX","LX","TL","CA","M0"]',
)
s = rep(
    s,
    'let mut order = vec!["M0", "OS", "LX", "TL"];',
    'let mut order=vec!["M0","OS","TL","CA"];',
)
# Independent bounded probe panel, not part of selection; actual ordinary matched control when debits match only.
s = rep(
    s,
    '        "profile" => (1488000..1488004).collect(),',
    '        "profile" => (1488000..1488004).collect(),\n        "probe" => (1488500..1488524).collect(),',
)
s = rep(
    s,
    "        let mut trajectory = vec![];",
    """        if split=="probe"{
          let b=timed(&s,&h,&eval,prepare,child,"PB",32,seed,&mut Memory::default()).1;
          let f=timed(&s,&h,&eval,prepare,child,"PF",32,seed,&mut Memory::default()).1;
          println!("{}",json!({"lane":name,"family":seed,"history":ids,"history_debug":hist_debug(&h),"legal":b["legal"],"PB":b,"PF":f}));continue
        }
        let mut trajectory=vec![];""",
)
s = s.replace(
    '"--hetero147 LANE SPLIT [MODEL_DIR]"', '"--hetero148 LANE SPLIT [MODEL_DIR]"'
).replace("fn hetero147_", "fn hetero148_")
i = s.index("    #[test]\n    fn hetero148_validation_token")
s = (
    s[:i]
    + """    #[test]
    fn hetero148_span(){
     let mut p=vec![];let a=push_span(&mut p,&[(3,0.25),(1,0.75)]);let b=push_span(&mut p,&[(2,1.)]);
     assert_eq!(a,0..2);assert_eq!(b,2..3);assert_eq!(&p[a],&[(3,0.25),(1,0.75)]);assert_eq!(&p[b],&[(2,1.)]);
    }
    #[test]
    fn hetero148_compact_parity(){
     let ev:Arc<dyn Evaluator<TicTacToe>>=Arc::new(ShortRollout{max_depth:6,draw_value:0.,seed:Some(139)});
     let mut n=0;
     for h in [[4,0],[0,4],[1,4],[4,8]]{
      let s=TicTacToe::initial().apply_move(h[0]).apply_move(h[1]);
      let(_,o)=search(&s,&h,&ev,&||{},"TL",256,148,&mut Memory::default());
      let(_,t)=search(&s,&h,&ev,&||{},"CA",256,148,&mut Memory::default());
      for k in ["best_debug","counts","q_est","evals","visits","facts","bounds","expansion145","interior144","encoded_bytes"]{assert_eq!(o[k],t[k],"{k}");}
      n+=t["expansion145"]["pairs"].as_array().unwrap().len();
     }
     assert!(n>0);
    }
"""
    + s[i:]
)
(ROOT / "src/mcts/hetero148.rs").write_text(s)
p = ROOT / "src/main.rs"
s = subprocess.check_output(["git", "show", BASE + ":src/main.rs"], cwd=ROOT, text=True)
a = '    if args.get(1).is_some_and(|a|a=="--hetero147"){mcts::hetero147::cli(&args[2..]);return;}'
p.write_text(
    rep(
        s,
        a,
        a
        + '\n    if args.get(1).is_some_and(|a|a=="--hetero148"){mcts::hetero148::cli(&args[2..]);return;}',
    )
)
