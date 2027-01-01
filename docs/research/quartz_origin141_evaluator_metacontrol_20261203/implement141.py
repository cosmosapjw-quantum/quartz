from checkpoint141 import *


def rep(s, a, b, n=1):
    assert s.count(a) == n, (a[:100], s.count(a), n)
    return s.replace(a, b)


s = (ROOT / "src/mcts/hetero140.rs").read_text()
i = s.index("fn gate138(")
s = (
    s[:i]
    + """// Conditional one-sample value in a frozen Beta(1,1) pseudo model.
fn kg(n:u32,q:f64,other:f64)->f64{
 let w=f64::from(n)*q;let m=w/(f64::from(n)+2.);
 let p=(1.+m)/2.;let up=(w+1.)/(f64::from(n)+3.);let dn=(w-1.)/(f64::from(n)+3.);
 (p*up.max(other)+(1.-p)*dn.max(other)-m.max(other)).max(0.)
}
fn allocation<G:GameState>(engine:&MctsEngine<G>)->(Option<usize>,Value){
 let es=engine.root.read_edges();
 let rows=es.iter().map(|e|{
   let n=e.n.load(Ordering::Relaxed);
   let q=f64::from(e.q());
   let known=e.child.terminal_value.map(|v|-f64::from(v));
   let m=known.unwrap_or(f64::from(n)*q/(f64::from(n)+2.));
   (n,q,known,m,f64::from(e.p))
 }).collect::<Vec<_>>();
 let max=rows.iter().map(|r|r.3).fold(-1.,f64::max);
 let ties=rows.iter().filter(|r|r.3==max).count();
 let second=rows.iter().filter(|r|r.3<max).map(|r|r.3).fold(-1.,f64::max);
 let scores=rows.iter().map(|r|if r.2.is_some(){0.}else{kg(r.0,r.1,if r.3==max&&ties==1{second}else{max})}).collect::<Vec<_>>();
 let chosen=(0..rows.len()).filter(|&i|scores[i]>1e-12).max_by(|&i,&j|scores[i].total_cmp(&scores[j]).then(rows[i].4.total_cmp(&rows[j].4)).then(j.cmp(&i)));
 (chosen,json!({"rows":rows,"scores":scores,"chosen":chosen}))
}
type Scratch<G>=super::select::SelectScratch<G>;
struct Frontier<M:Copy+Eq+Hash+Send+Sync+'static>{
 depth:HashMap<*const MctsNode<M>,u8>,sticky:bool,reads:u64,events:u64,expanded:u64,checks:u64
}
impl<M:Copy+Eq+Hash+Send+Sync+'static> Frontier<M>{
 fn new()->Self{Self{depth:HashMap::new(),sticky:false,reads:0,events:0,expanded:0,checks:0}}
 fn register(&mut self,n:&MctsNode<M>,d:u8){
  if self.sticky{return}
  if n.terminal_value.is_some(){self.sticky=true;return}
  if d>=3{return}
  let ptr=n as *const _;
  if self.depth.get(&ptr).is_some_and(|x|*x<=d){return}
  self.depth.insert(ptr,d);
  if n.is_expanded(){self.children(n,d);}
 }
 fn children(&mut self,n:&MctsNode<M>,d:u8){
  assert_eq!(n.materialized_count(),n.candidate_count(),"event registry requires full materialization");
  for e in n.read_edges(){self.reads+=1;self.register(&e.child,d+1);if self.sticky{break}}
 }
 fn expanded(&mut self,n:&MctsNode<M>){
  self.events+=1;
  if self.sticky{return}
  if let Some(&d)=self.depth.get(&(n as *const _)){self.expanded+=1;self.children(n,d)}
 }
 fn receipt(&self)->Value{json!({"events":self.events,"watched_expansions":self.expanded,"reads":self.reads,"entries":self.depth.len(),"capacity":self.depth.capacity(),"key_payload_bytes":self.depth.len()*std::mem::size_of::<(*const MctsNode<M>,u8)>(),"checks":self.checks,"sticky":self.sticky})}
}
// Actual native select, expansion and backup, only in this opt-in path.
// Pointer keys live only as long as engine; never dereferenced as evidence.
fn iterate141<G:GameState>(e:&MctsEngine<G>,scratch:&mut Scratch<G>,forced:Option<usize>,frontier:Option<&mut Frontier<G::Move>>)->usize{
 assert!(e.config.pw.is_none()&&e.config.quartz.is_none());
 let before=e.root.n_total.load(Ordering::Relaxed);
 let sel=super::select::select_in_place_filtered(&e.root,scratch,e.config.c_puct,e.root_noise.as_deref(),None,e.config.max_depth,&e.tt,None,e.config.exact_terminal_value,e.config.fpu_reduction,false,&e.par_ctrl,forced,false);
 assert!(!sel.path.is_empty());let idx=sel.path[0].edge_idx;
 if let Some(i)=forced{assert_eq!(idx,i)}
 let old=e.root.read_edges()[idx].n.load(Ordering::Relaxed);
 let was=sel.leaf.is_expanded();
 let v=if e.config.max_tt_size.map_or(true,|c|e.tt.size()<c){super::expand_and_evaluate_in_place(&sel.leaf,scratch.state_mut(),e.evaluator.as_ref(),&e.tt,None)}else{sel.leaf.terminal_value.unwrap_or(0.)};
 if !was&&sel.leaf.is_expanded(){if let Some(f)=frontier{f.expanded(&sel.leaf)}}
 super::backprop::<G>(&sel.path,v);
 scratch.reset_to_root();
 assert_eq!(e.root.n_total.load(Ordering::Relaxed),before+1);
 assert_eq!(e.root.read_edges()[idx].n.load(Ordering::Relaxed),old+1);
 idx
}
"""
    + s[i:]
)
s = rep(
    s,
    '    let x = std::env::var("QUARTZ140_STOP").unwrap_or_default();',
    '    let x = std::env::var("QUARTZ141_STOP").unwrap_or_default();',
)
s = rep(
    s,
    '["B", "S", "P", "T", "R", "M", "F", "J", "V", "E"].contains(&arm)',
    '["B", "S", "P", "T", "R", "M", "F", "J", "V", "E","N","A"].contains(&arm)',
)
s = rep(
    s,
    '    let fast = matches!(arm, "F" | "J" | "E");',
    '    let fast = matches!(arm, "F" | "J" | "E" | "N");',
)
s = rep(
    s,
    "    let mut skipped_scans = 0u32;",
    """    let mut skipped_scans = 0u32;
    let mut frontier=if arm=="N"{let mut f=Frontier::new();f.register(&engine.root,0);Some(f)}else{None};
    let mut scratch=if matches!(arm,"N"|"A"){Some(Scratch::new(s))}else{None};
    let mut allocations=vec![];
    if scratch.is_some(){engine.par_ctrl.set_n_threads(1);engine.par_ctrl.reset_for_search();}
""",
)
s = rep(
    s,
    "            engine.run(&mut FixedIterations::new(at));",
    """            if arm=="N"{
              while engine.root.n_total.load(Ordering::Relaxed)<at{iterate141(&engine,scratch.as_mut().unwrap(),None,frontier.as_mut());}
            }else if arm=="A" && at>=32{
              while (12..16).contains(&engine.root.n_total.load(Ordering::Relaxed)){
                let t=engine.root.n_total.load(Ordering::Relaxed);let paid=engine.evaluator_call_count();
                let (choice,mut receipt)=allocation(&engine);
                let i=iterate141(&engine,scratch.as_mut().unwrap(),choice,None);
                receipt["t"]=json!(t);receipt["actual"]=json!(i);
                receipt["debit"]=json!(engine.evaluator_call_count()-paid);
                allocations.push(receipt);
              }
              engine.run(&mut FixedIterations::new(at));
            }else{engine.run(&mut FixedIterations::new(at));}""",
)
s = rep(
    s,
    '            let mut scan = !matches!(arm, "B" | "V");',
    '            let mut scan = !matches!(arm, "B" | "V" | "A");',
)
s = rep(
    s,
    """            if scan {
                bs = root_scan(""",
    """            if arm=="N" && mem.facts.is_empty(){
                hint_checks+=1;let f=frontier.as_mut().unwrap();f.checks+=1;scan=f.sticky;
                if !scan{skipped_scans+=1;}
            }
            if scan {
                bs = root_scan(""",
)
s = rep(
    s,
    '            if matches!(arm, "B" | "V") {',
    '            if matches!(arm, "B" | "V" | "A") {',
)
s = rep(
    s,
    '"skips":skipped_scans}});',
    '"skips":skipped_scans},"frontier141":frontier.as_ref().map(|f|f.receipt()),"allocation141":allocations});',
)
# independent successor probes of predetermined set of recommendations;
# reference labels use two fixed independent rollout streams where applicable.
a = s.index("fn lane<G: GameState>(")
b = s.index("fn native<G: GameState>", a)
s = (
    s[:a]
    + """fn decision_ref<G:GameState>(s:&G,h:&[G::Move],evs:&[Arc<dyn Evaluator<G>>;2],prepare:&dyn Fn(),child:&dyn Fn()->u64,
 legal:&[G::Move],idx:usize,seed:u64)->Value{
 let m=legal[idx];let next=s.apply_move(m);assert_eq!(next.current_player(),-s.current_player());
 if next.is_terminal(){let v=-wdl(next.outcome());return json!({"index":idx,"terminal":true,"values":[v,v],"receipts":[]})}
 let mut path=h.to_vec();path.push(m);let mut r=vec![];let mut values=vec![];
 for i in 0..2{
  let(_,q)=timed(&next,&path,&evs[i],prepare,child,"B",64,seed^([0x141111,0x141222][i]),&mut Memory::default());
  values.push(-q["empirical_value"].as_f64().unwrap());r.push(q);
 }
 json!({"index":idx,"terminal":false,"values":values,"receipts":r})
}
fn lane<G: GameState>(name:&str,initial:G,eval:Arc<dyn Evaluator<G>>,prepare:&dyn Fn(),child:&dyn Fn()->u64,split:&str,model_dir:Option<&str>){
 let seeds:Vec<u64>=match split{
   "train"=>(1411000..1411096).collect(),
   "calibration"|"cal_small"=>(1412000..1412024).collect(),
   "test"|"test_small"|"neural"=>(1413000..1413024).collect(),
   "arena"=>vec![1414000,1414001],
   "arena_native"=>if name=="rapfi15"{(1415000..1415012).collect()}else{vec![1415000,1415001]},
   "arena_small"=>vec![1416000,1416001],_=>panic!("bad split")};
 let networks=if matches!(split,"neural"|"arena"){
  let d=std::path::Path::new(model_dir.unwrap());Some([nn::SmallNet::load(&d.join("B.bin"),initial.num_actions()),nn::SmallNet::load(&d.join("Q.bin"),initial.num_actions())])
 }else{None};
 let small=matches!(split,"cal_small"|"test_small"|"arena_small");
 let eval:Arc<dyn Evaluator<G>>=if small{
  Arc::new(nn::SmallNet::load(&std::path::Path::new(model_dir.unwrap()).join("B.bin"),initial.num_actions()))
 }else{eval};
 let refs:[Arc<dyn Evaluator<G>>;2]=if name=="rapfi15"||small{[eval.clone(),eval.clone()]}else{
  [Arc::new(ShortRollout{max_depth:6,draw_value:0.,seed:Some(14111)}),Arc::new(ShortRollout{max_depth:6,draw_value:0.,seed:Some(14112)})]
 };
 for (ix,seed) in seeds.into_iter().enumerate(){
  let (s,h,ids)=play(&initial,seed,plies(name,ix));
  if matches!(split,"train"|"calibration"|"test"|"cal_small"|"test_small"){
   let cap=64;
   let (_,b)=timed(&s,&h,&eval,prepare,child,"B",cap,seed,&mut Memory::default());
   let (_,j)=timed(&s,&h,&eval,prepare,child,"J",cap,seed,&mut Memory::default());
   let bs:Vec<Interval>=j["bounds"].as_array().unwrap().iter().map(|x|Interval(x[0].as_i64().unwrap() as i8,x[1].as_i64().unwrap() as i8)).collect();
   let p:Vec<f32>=serde_json::from_value(b["empirical"].clone()).unwrap();
   let q=corrected(&p,&bs);
   let lo=bs.iter().map(|b|b.0).max().unwrap();let hi=bs.iter().map(|b|b.1).max().unwrap();
   let target_value=if lo==hi{f32::from(lo)}else{b["empirical_value"].as_f64().unwrap() as f32};
   let mut extra=serde_json::Map::new();let mut pairs=vec![];let mut labels=vec![];
   let reference=if split!="train"{
    let (_,rf)=timed(&s,&h,&refs[0],prepare,child,"B",256,seed^0x141333,&mut Memory::default());
    let(_,a)=timed(&s,&h,&eval,prepare,child,"A",cap,seed,&mut Memory::default());
    extra.insert("A".into(),a);
    if matches!(split,"test"|"test_small"){
     let mut order=vec!["B","V"];order.shuffle(&mut StdRng::seed_from_u64(seed^141));
     for rep in 0..2{
      let mut rr=serde_json::Map::new();
      for &arm in &order{
       let(_,r)=timed(&s,&h,&eval,prepare,child,arm,64,seed,&mut Memory::default());
       rr.insert(arm.into(),r);
      }
      if rep==0{extra.insert("V".into(),rr["V"].clone());}
      pairs.push(json!({"kind":"BV","repeat":rep,"order":order,"arms":rr}));
      order.reverse();
     }
     if split=="test"{
      let mut order=vec!["E","N"];order.shuffle(&mut StdRng::seed_from_u64(seed^0x141));
      for rep in 0..2{
       let mut rr=serde_json::Map::new();
       for &arm in &order{let(_,r)=timed(&s,&h,&eval,prepare,child,arm,128,seed,&mut Memory::default());rr.insert(arm.into(),r);}
       if rep==0{extra.insert("E".into(),rr["E"].clone());extra.insert("N".into(),rr["N"].clone());}
       pairs.push(json!({"kind":"EN","repeat":rep,"order":order,"arms":rr}));order.reverse();
      }
     }
    }
    let legal=s.legal_moves();let mut ids=std::collections::BTreeSet::new();
    for r in [&b,&extra["A"],&rf]{ids.insert(r["best_index"].as_u64().unwrap() as usize);}
    for pr in b["meta140"].as_array().unwrap(){if matches!(pr["at"].as_u64().unwrap(),12|32){
     let i=b["legal_debug"].as_array().unwrap().iter().position(|v|v==&pr["best_debug"]).unwrap();ids.insert(i);
    }}
    for i in ids{labels.push(decision_ref(&s,&h,&refs,prepare,child,&legal,i,seed));}
    Some(rf)
   }else{None};
   println!("{}",json!({"type":"sample","lane":name,"split":split,"family":seed,"history":ids,"history_debug":hist_debug(&h),"player":s.current_player(),"n_actions":s.num_actions(),"x":nn::features(&s),"legal":b["legal"],"legal_debug":b["legal_debug"],"B":b,"J":j,"p":p,"q":q,"value_b":b["empirical_value"],"value_q":target_value,"reference":reference,"extra":extra,"pairs141":pairs,"decision141":labels,"eval_identity":if small{"B140_seed1407"}else if name=="rapfi15"{"rapfi_locked_nnue"}else{"ShortRollout6_seed139"}}));
  }else if split=="neural"{
   let nets=networks.as_ref().unwrap();let mut out=serde_json::Map::new();
   for (i,a) in ["B","Q"].iter().enumerate(){
    let net=Arc::new(nets[i].clone());let pred=net.predict(&s);
    let ev:Arc<dyn Evaluator<G>>=net;let (_,r)=timed(&s,&h,&ev,&||{},&||0,"B",32,seed,&mut Memory::default());
    out.insert((*a).into(),json!({"prior":pred.0,"value":pred.1,"search":r}));
   }
   println!("{}",json!({"type":"neural","lane":name,"family":seed,"history":ids,"legal":s.legal_moves().iter().map(|&m|s.move_to_idx(m)).collect::<Vec<_>>(),"arms":out}));
  }else{
   let training=split=="arena";
   for swap in [false,true]{
    let mut s=s.clone();let mut h=h.clone();let mut ids=ids.clone();let init_len=h.len();let mut turns=vec![];
    let qp=if swap{-1}else{1};let maxply=if name=="rapfi15"&&split=="arena_native"{160}else{96};
    let evs:[Arc<dyn Evaluator<G>>;2]=if training{let nets=networks.as_ref().unwrap();[Arc::new(nets[0].clone()),Arc::new(nets[1].clone())]}else{[eval.clone(),eval.clone()]};
    for _ in 0..maxply{
     if s.is_terminal(){break}
     let side=s.current_player();let i=usize::from(side==qp);
     let arm=if !training&&i==1{"V"}else{"B"};
     let(m,r)=if training{timed(&s,&h,&evs[i],&||{},&||0,arm,16,seed,&mut Memory::default())}else{timed(&s,&h,&evs[i],prepare,child,arm,64,seed,&mut Memory::default())};
     turns.push(json!({"player":side,"network":if i==1{"Q"}else{"B"},"receipt":r}));
     ids.push(s.move_to_idx(m));h.push(m);s=s.apply_move(m);
    }
    let result=if s.is_terminal(){Some(wdl(s.outcome())*s.current_player()*qp)}else{None};
    println!("{}",json!({"type":"game","lane":name,"split":split,"family":seed,"swap":swap,"candidate_player":qp,"history":ids,"history_debug":hist_debug(&h),"initial_plies":init_len,"moves":turns,"terminal":s.is_terminal(),"candidate_wdl":result}));
   }
  }
 }
}
"""
    + s[b:]
)
s = rep(
    s, '"--hetero140 LANE SPLIT [MODEL_DIR]"', '"--hetero141 LANE SPLIT [MODEL_DIR]"'
)
s = rep(
    s,
    'if matches!(split, "neural" | "arena" | "arena_v") {',
    'if matches!(split, "neural" | "arena" | "cal_small" | "test_small" | "arena_small") {',
)
s = s.replace("fn hetero140_", "fn hetero141_")
i = s.index("    #[test]\n    fn hetero141_calibrated_gate")
s = (
    s[:i]
    + """    #[test]
    fn hetero141_beta_kg(){
      assert!((kg(0,0.,0.)-1./6.).abs()<1e-12);
      assert_eq!(kg(0,0.,1.),0.);
      assert!(kg(8,0.5,0.4)>=0.);
    }
    #[test]
    fn hetero141_actual_frontier(){
      let s=TicTacToe::initial().apply_move(4).apply_move(0);
      let ev:Arc<dyn Evaluator<TicTacToe>>=Arc::new(ShortRollout::new(6));
      let mut cfg=MctsConfig::evaluation(2.0).with_seed(141);cfg.pw=None;cfg.root_forced_win=false;cfg.exact_terminal_value=true;
      let e=MctsEngine::new(s.clone(),ev,cfg);e.par_ctrl.set_n_threads(1);e.par_ctrl.reset_for_search();
      let mut f=Frontier::new();f.register(&e.root,0);let mut sc=Scratch::new(&s);
      for _ in 0..64{iterate141(&e,&mut sc,None,Some(&mut f));let mut n=0;assert_eq!(f.sticky,terminal_hint(&e.root,3,&mut n));}
    }
"""
    + s[i:]
)
(ROOT / "src/mcts/hetero141.rs").write_text(s)
p = ROOT / "src/main.rs"
s = p.read_text()
a = '    if args.get(1).is_some_and(|a|a=="--hetero140"){mcts::hetero140::cli(&args[2..]);return;}'
s = rep(
    s,
    a,
    a
    + '\n    if args.get(1).is_some_and(|a|a=="--hetero141"){mcts::hetero141::cli(&args[2..]);return;}',
)
p.write_text(s)
