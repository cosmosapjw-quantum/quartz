from checkpoint145 import *


def rep(s, a, b, n=1):
    assert s.count(a) == n, (a[:150], s.count(a), n)
    return s.replace(a, b)


s = (ROOT / "src/mcts/hetero144.rs").read_text()
a = s.index("fn allocation<G:")
b = s.index("type Scratch", a)
s = (
    s[:a]
    + """// Conditional one-arm Bellman control: known fixed rival, optional termination.
fn bellman(a:f64,b:f64,o:f64,h:usize,price:f64)->f64{
 let mut v=[0f64;9];
 assert!(h<=8&&a>0.&&b>0.);
 for k in 0..=h{v[k]=((a-b+2.*k as f64-h as f64)/(a+b+h as f64)).max(o);}
 for t in (0..h).rev(){for k in 0..=t{
  let aa=a+k as f64;let bb=b+(t-k) as f64;
  let stop=((aa-bb)/(aa+bb)).max(o);
  v[k]=stop.max(-price+(aa*v[k+1]+bb*v[k])/(aa+bb));
 }}
 v[0]
}
fn allocation<G:GameState>(engine:&MctsEngine<G>,h:usize)->(Option<usize>,Value){
 let es=engine.root.read_edges();
 let rows=es.iter().map(|e|{
  let n=e.n.load(Ordering::Relaxed);let q=f64::from(e.q()).clamp(-1.,1.);
  let known=e.child.terminal_value.map(|v|-f64::from(v));
  let mu=known.unwrap_or(f64::from(n)*q/(f64::from(n)+2.));(n,q,known,mu,f64::from(e.p))
 }).collect::<Vec<_>>();
 let max=rows.iter().map(|r|r.3).fold(-1.,f64::max);
 let ties=rows.iter().filter(|r|r.3==max).count();
 let second=rows.iter().filter(|r|r.3<max).map(|r|r.3).fold(-1.,f64::max);
 let scores=rows.iter().map(|r|{
  if r.2.is_some(){return 0.}
  let w=f64::from(r.0)*r.1;let a=1.+(f64::from(r.0)+w)/2.;let b=1.+(f64::from(r.0)-w)/2.;
  let o=if r.3==max&&ties==1{second}else{max};
  (bellman(a,b,o,h,0.01)-r.3.max(o)).max(0.)
 }).collect::<Vec<_>>();
 let chosen=(0..rows.len()).filter(|&i|scores[i]>1e-12).max_by(|&i,&j|scores[i].total_cmp(&scores[j]).then(rows[i].4.total_cmp(&rows[j].4)).then(j.cmp(&i)));
 (chosen,json!({"rows":rows,"scores":scores,"chosen":chosen,"horizon":h,"price":0.01}))
}
"""
    + s[b:]
)
s = rep(
    s,
    "    observer: Option<&mut Observer<G>>,",
    "    mut observer: Option<&mut Observer<G>>,",
)
s = rep(
    s,
    """        super::expand_and_evaluate_in_place(
            &sel.leaf,
            scratch.state_mut(),
            e.evaluator.as_ref(),
            &e.tt,
            None,
        )""",
    """        if !was && sel.leaf.terminal_value.is_none() && sel.path.len()<=3 && observer.as_ref().is_some_and(|o|o.capture.is_some()) {
            let n=e.evaluator_call_count();
            let evaluation=e.evaluator.evaluate(scratch.state_mut());
            let debit=e.evaluator_call_count();
            assert_eq!(debit,n+1);
            if let Some(o)=observer.as_deref_mut(){
                let mut h=o.history.to_vec();
                for edge in &sel.path{h.push(edge.parent.read_edges()[edge.edge_idx].mv);}
                let capture=o.capture.as_deref_mut().unwrap();
                if !scratch.state_mut().is_terminal(){
                    assert!(!capture.iter().any(|r|r.path==h));
                    capture.push(Expansion{path:h,actor:scratch.state_mut().current_player(),value:evaluation.value,policy:evaluation.policy.clone(),debit,iteration:before});
                }
            }
            super::expand::expand_with_result_in_place(&sel.leaf,scratch.state_mut(),evaluation,&e.tt,None)
        }else{
            super::expand_and_evaluate_in_place(&sel.leaf,scratch.state_mut(),e.evaluator.as_ref(),&e.tt,None)
        }""",
)
s = rep(
    s,
    "struct Observer<'a, G: GameState> {",
    """struct Expansion<M>{path:Vec<M>,actor:i8,value:f32,policy:Vec<(M,f32)>,debit:u64,iteration:u32}
struct Observer<'a, G: GameState> {""",
)
s = rep(
    s,
    "    work: &'a mut Work,\n}",
    "    work: &'a mut Work,\n    stream:bool,\n    capture:Option<&'a mut Vec<Expansion<G::Move>>>,\n}",
)
a = s.index("        if !terminal\n            && !node")
b = s.index("        let mut h = self.history.to_vec();", a)
s = (
    s[:a]
    + """        let mut hints=Vec::new();
        if !terminal{
          if self.stream {
            for e in node.read_edges(){self.work.edge_reads+=1;if e.child.terminal_value.is_some(){hints.push(e.mv);}}
            if hints.is_empty(){return}
          }else if !node.read_edges().iter().any(|e|{self.work.edge_reads+=1;e.child.terminal_value.is_some()}){return}
        }
"""
    + s[b:]
)
a = s.index(
    "            for e in node.read_edges() {", s.index("impl<G: GameState> Observer")
)
b = s.index("        if self.events.len() == old", a)
s = (
    s[:a]
    + """            if self.stream{
              for m in hints{
                if self.work.nodes>=192{break}
                if !legal.contains(&m){continue}
                h.push(m);
                if !self.mem.facts.contains_key(h.as_slice())&&self.count(){let t=advance(s,m,self.work);if t.is_terminal(){self.mem.insert(&h,wdl(t.outcome()),true,self.events);}}
                h.pop();
              }
            }else{
              for e in node.read_edges(){
                self.work.edge_reads+=1;
                if self.work.nodes>=192{break}
                if e.child.terminal_value.is_none()||!legal.contains(&e.mv){continue}
                h.push(e.mv);
                if !self.mem.facts.contains_key(h.as_slice())&&self.count(){let t=advance(s,e.mv,self.work);if t.is_terminal(){self.mem.insert(&h,wdl(t.outcome()),true,self.events);}}
                h.pop();
              }
            }
        }
"""
    + s[b:]
)
# New first-expansion records use same raw evaluation before candidate clamping/sorting.
a = s.index("fn search<G:")
s = (
    s[:a]
    + """fn expansion_row<G:GameState>(root:&G,h:&[G::Move],r:&Expansion<G::Move>,mem:&Memory<G::Move>,engine:&MctsEngine<G>)->Option<Value>{
 let mut s=root.clone();let mut ids=vec![];let mut node=Some(&*engine.root);
 for &m in &r.path[h.len()..]{assert!(!s.is_terminal()&&s.legal_moves().contains(&m));ids.push(s.move_to_idx(m));node=hint::<G>(node,m);s=s.apply_move(m);}
 assert!(!s.is_terminal()&&s.current_player()==r.actor);
 let legal=s.legal_moves();let raw=r.policy.iter().copied().collect::<HashMap<_,_>>();
 if raw.len()!=legal.len()||raw.len()!=r.policy.len()||!legal.iter().all(|m|raw.contains_key(m))||!r.value.is_finite()||r.value.abs()>1.000001{return None}
 let p=legal.iter().map(|m|raw[m]).collect::<Vec<_>>();
 if p.iter().any(|v|!v.is_finite()||*v<0.){return None}
 let total:f64=p.iter().map(|&v|f64::from(v)).sum();if total<=0.{return None}
 let prior=p.iter().map(|&v|(f64::from(v)/total) as f32).collect::<Vec<_>>();
 let mut path=r.path.clone();let y=mem.facts.get(path.as_slice()).copied();
 let child=legal.iter().map(|&m|{path.push(m);let x=mem.facts.get(path.as_slice()).map(|v|-*v);path.pop();x}).collect::<Vec<_>>();
 let support=child.iter().map(|&x|y.is_some()&&x==y).collect::<Vec<_>>();
 let exact_policy=y.map(|v|{assert!(support.iter().any(|&x|x)&&child.iter().flatten().all(|&x|x<=v));conditional_optimal(&prior,&support)});
 let visits=node.filter(|n|n.is_expanded()).map_or(0,|n|n.read_edges().iter().map(|e|e.n.load(Ordering::Relaxed)).sum::<u32>());
 Some(json!({"suffix":hist_debug(&r.path[h.len()..]),"suffix_ids":ids,"player":r.actor,"x":nn::features(&s),"legal":legal.iter().map(|&m|s.move_to_idx(m)).collect::<Vec<_>>(),"legal_debug":hist_debug(&legal),"raw_policy":r.policy.iter().map(|(m,v)|(format!("{:?}",m),v)).collect::<Vec<_>>(),"empirical":prior,"value_empirical":r.value,"value_exact":y,"child_exact":child,"support":support,"policy_exact":exact_policy,"n_actions":s.num_actions(),"paid_ordinal":r.debit,"iteration":r.iteration,"child_visits":visits}))
}
fn export145<G:GameState>(root:&G,h:&[G::Move],engine:&MctsEngine<G>,mem:&Memory<G::Move>,facts:&[Fact<G::Move>],rs:&[Expansion<G::Move>])->Value{
 let mut exact=vec![];let mut ordinary=vec![];let mut invalid=0;
 // All captures are genuine paid first expansions; only selected states exported.
 for r in rs{
  match expansion_row(root,h,r,mem,engine){
   Some(q)=>if q["value_exact"].is_null(){ordinary.push(q)}else{exact.push(q)},
   None=>invalid+=1
  }
 }
 let exact_n=exact.len();let ordinary_n=ordinary.len();
 let old=interior144(root,h,engine,mem,facts);
 let mut order:Vec<usize>=(0..exact.len()).collect();
 // Stratify by known value, then maximize raw label disagreement within class.
 order.sort_by(|&i,&j|{
  let a=&exact[i];let b=&exact[j];
  let d=|x:&Value|(x["value_exact"].as_f64().unwrap()-x["value_empirical"].as_f64().unwrap()).abs();
  d(b).total_cmp(&d(a)).then(i.cmp(&j))
 });
 let mut queues=[Vec::new(),Vec::new(),Vec::new()];
 for i in order{queues[(exact[i]["value_exact"].as_i64().unwrap()+1) as usize].push(i);}
 let mut selected=vec![];
 while selected.len()<4{
  let mut any=false;
  for q in &mut queues{if !q.is_empty()&&selected.len()<4{selected.push(q.remove(0));any=true}}
  if !any{break}
 }
 let mut pairs=vec![];
 for i in selected{
  if ordinary.is_empty(){break}
  let x=&exact[i];let depth=x["suffix"].as_array().unwrap().len();let actor=x["player"].as_i64().unwrap();
  let j=(0..ordinary.len()).min_by_key(|&j|{
   let y=&ordinary[j];let d=y["suffix"].as_array().unwrap().len();
   (d.abs_diff(depth),u8::from(y["player"].as_i64().unwrap()!=actor),j)
  }).unwrap();
  let y=ordinary.remove(j);
  pairs.push(json!({"exact":x,"ordinary":y,"same_depth":x["suffix"].as_array().unwrap().len()==y["suffix"].as_array().unwrap().len()}));
 }
 json!({"pairs":pairs,"captures":rs.len(),"invalid":invalid,"exact_available":exact_n,"ordinary_available":ordinary_n,"exact_without_visits":exact.iter().filter(|q|q["child_visits"]==0).count(),"legacy_visited":old["rows"].as_array().unwrap().len(),"proof_nonterminal":facts.iter().filter(|f|!f.terminal).count()})
}
"""
    + s[a:]
)
s = rep(s, '"S_old", "O", "OX", "M0"', '"S_old", "O", "OX", "OS", "M0"')
# Check current formatting.
s = s.replace('"OX" | "M0"', '"OX" | "OS" | "M0"')
s = rep(
    s,
    "    let mut allocations = vec![];",
    "    let mut allocations = vec![];\n    let mut captures=vec![];",
)
s = rep(
    s,
    """                    work: &mut obs,
                };""",
    """                    work:&mut obs,
                    stream:matches!(arm,"OS"|"OX"),
                    capture:if arm=="OX"{Some(&mut captures)}else{None},
                };""",
)
a = s.index("                    let (choice, len, mut receipt) = allocation(&engine);")
b = s.index("                engine.run(&mut FixedIterations::new(at));", a)
s = (
    s[:a]
    + """                    for step in 0..8{
                      let (choice,mut receipt)=allocation(&engine,8-step);
                      let t=engine.root.n_total.load(Ordering::Relaxed);
                      receipt["t"]=json!(t);
                      if let Some(i)=choice{
                        let paid=engine.evaluator_call_count();
                        let actual=iterate141(&engine,scratch.as_mut().unwrap(),Some(i),None);
                        receipt["actual"]=json!(actual);receipt["debit"]=json!(engine.evaluator_call_count()-paid);
                        allocations.push(receipt);
                      }else{receipt["actual"]=Value::Null;receipt["debit"]=json!(0);allocations.push(receipt);break}
                    }
                }
"""
    + s[b:]
)
s = rep(
    s,
    """    let export_wall = exst.elapsed().as_nanos() as u64;""",
    """    let expansion145=if arm=="OX"{Some(export145(s,h,&engine,mem,&events,&captures))}else{None};
    let export_wall = exst.elapsed().as_nanos() as u64;""",
)
s = rep(
    s, '"interior144":interior,', '"interior144":interior,"expansion145":expansion145,'
)
s = (
    s.replace("1441000..1441064", "1451000..1451064")
    .replace("1442000..1442024", "1452000..1452024")
    .replace("1442500..1442524", "1452500..1452524")
    .replace("1443000..1443024", "1453000..1453024")
    .replace("1444000, 1444001", "1454000, 1454001")
    .replace("1445000..1445012", "1455000..1455012")
    .replace("1445000, 1445001", "1455000, 1455001")
    .replace("1446000, 1446001", "1456000, 1456001")
)
s = rep(s, 'for arm in ["S", "OX", "M0"]', 'for arm in ["O","OS","OX","M0"]')
s = rep(
    s,
    'let mut order = vec!["B", "S", "M0", "O"];',
    'let mut order=vec!["B","M0","O","OS"];',
)
s = s.replace(
    '"--hetero144 LANE SPLIT [MODEL_DIR]"', '"--hetero145 LANE SPLIT [MODEL_DIR]"'
).replace("fn hetero144_", "fn hetero145_")
i = s.index("    #[test]\n    fn hetero145_support")
s = (
    s[:i]
    + """    #[test]
    fn hetero145_feedback(){
      assert!((bellman(1.,1.,0.4,1,0.01)-0.4).abs()<1e-12);
      assert!(bellman(1.,1.,0.4,4,0.01)>0.4);
    }
    #[test]
    fn hetero145_capture_parity(){
      let ev:Arc<dyn Evaluator<TicTacToe>>=Arc::new(ShortRollout{max_depth:6,draw_value:0.,seed:Some(139)});
      let mut n=0;let mut z=0;
      for h in [[4,0],[0,4],[1,4],[4,8]]{
       let s=TicTacToe::initial().apply_move(h[0]).apply_move(h[1]);
       let(_,o)=search(&s,&h,&ev,&||{},"O",64,145,&mut Memory::default());
       let(_,x)=search(&s,&h,&ev,&||{},"OX",64,145,&mut Memory::default());
       let(_,v)=search(&s,&h,&ev,&||{},"OS",64,145,&mut Memory::default());
       for k in ["best_debug","counts","q_est","evals","visits","empirical_value","facts","bounds"]{assert_eq!(o[k],x[k],"{k}");assert_eq!(o[k],v[k],"{k}");}
       let r=&x["expansion145"];n+=r["captures"].as_u64().unwrap();z+=r["pairs"].as_array().unwrap().len();
      }
      assert!(n>0&&z>0);
    }
"""
    + s[i:]
)
# Ensure OS is accepted in array (rustfmt formatting may vary).
assert '"OS"' in s
a = s.index("    assert!([", s.index("fn search<G:"))
b = s.index("    let fast", a)
assert '"OS"' in s[a:b], s[a:b]
(ROOT / "src/mcts/hetero145.rs").write_text(s)
p = ROOT / "src/main.rs"
s = subprocess.check_output(["git", "show", BASE + ":src/main.rs"], cwd=ROOT, text=True)
a = '    if args.get(1).is_some_and(|a|a=="--hetero144"){mcts::hetero144::cli(&args[2..]);return;}'
p.write_text(
    rep(
        s,
        a,
        a
        + '\n    if args.get(1).is_some_and(|a|a=="--hetero145"){mcts::hetero145::cli(&args[2..]);return;}',
    )
)
