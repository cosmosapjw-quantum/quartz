from checkpoint143 import *


def rep(s, a, b, n=1):
    assert s.count(a) == n, (a[:120], s.count(a), n)
    return s.replace(a, b)


s = (ROOT / "src/mcts/hetero142.rs").read_text()
i = s.index("// Approximate halt")
s = (
    s[:i]
    + """// Transfer strictly dominated mass to all best lower-bound recipients.
fn strict_transfer(p:&[f32],bs:&[(i8,i8)],inclusive:bool)->Vec<f32>{
 assert_eq!(p.len(),bs.len());let ell=bs.iter().map(|x|x.0).max().unwrap();
 let certified=ell>=bs.iter().map(|x|x.1).max().unwrap();
 let t:Vec<usize>=(0..p.len()).filter(|&i|bs[i].0==ell).collect();
 let d:Vec<usize>=(0..p.len()).filter(|&i|bs[i].1<ell || (inclusive&&certified&&bs[i].0<ell&&bs[i].1<=ell)).collect();
 let m:f32=d.iter().map(|&i|p[i]).sum();let z:f32=t.iter().map(|&i|p[i]).sum();
 let mut q=p.to_vec();if m==0.{return q}
 for i in d{q[i]=0.;}
 for &i in &t{q[i]+=m*if z>0.{p[i]/z}else{1./t.len() as f32};}
 q
}
fn risk_gate()->Option<(u32,f64)>{
 let x=std::env::var("QUARTZ143_RISK").unwrap_or_default();if x.is_empty(){return None}
 let (a,b)=x.split_once(':').expect("slot:price");let t=a.parse().unwrap();let p:f64=b.parse().unwrap();
 assert!(matches!(t,12|32)&&[0.005,0.01,0.02,0.04].contains(&p));Some((t,p))
}
fn residual<G:GameState>(e:&MctsEngine<G>,m:G::Move,at:u32,cap:u32,ec:u64)->Value{
 let es=e.root.read_edges();let rows=es.iter().map(|x|{
 let n=x.n.load(Ordering::Relaxed);let q=f64::from(x.q()).clamp(-1.,1.);
 let u=f64::from(n)*q/(f64::from(n)+2.);let r=((1.-u*u)/(f64::from(n)+3.)).max(0.).sqrt();
 let (l,h)=if n==0{(-1.,1.)}else{((u-r).max(-1.),(u+r).min(1.))};
 (format!("{:?}",x.mv),n,q,l,h,f64::from(x.p))
 }).collect::<Vec<_>>();
 let i=es.iter().position(|x|x.mv==m).unwrap();let lo=rows[i].3;
 let hi=rows.iter().enumerate().filter(|(j,_)|*j!=i).map(|(_,x)|x.4).fold(-1.,f64::max);
 let risk=(hi-lo).max(0.);let remaining=(f64::from(cap.saturating_sub(at))*ec as f64/f64::from(at+1)).max(1.);
 json!({"rows":rows,"chosen":i,"risk":risk,"estimated_remaining_calls":remaining,"price":risk/remaining,"unvisited":rows.iter().filter(|x|x.1==0).count(),"unvisited_prior":rows.iter().filter(|x|x.1==0).map(|x|x.5).sum::<f64>()})
}
"""
    + s[i:]
)
# Adaptive block KG with same conditional model as 142.
i = s.index("fn allocation<")
j = s.index("type Scratch", i)
s = (
    s[:i]
    + """fn kgm(n:u32,q:f64,o:f64,m:usize)->f64{
 let w=f64::from(n)*q.clamp(-1.,1.);let a=1.+(f64::from(n)+w)/2.;let b=1.+(f64::from(n)-w)/2.;
 let rise=|x:f64,k:usize|(0..k).fold(1.,|z,j|z*(x+j as f64));
 let mut choose=1.;let mut out=0.;
 for k in 0..=m{
  if k>0{choose*=((m-k+1) as f64)/(k as f64);}
  let p=choose*rise(a,k)*rise(b,m-k)/rise(a+b,m);
  out+=p*((w+2.*k as f64-m as f64)/(a+b+m as f64)).max(o);
 }
 ((out-(w/(a+b)).max(o))/m as f64).max(0.)
}
fn allocation<G:GameState>(engine:&MctsEngine<G>)->(Option<usize>,usize,Value){
 let es=engine.root.read_edges();
 let rows=es.iter().map(|e|{
  let n=e.n.load(Ordering::Relaxed);let q=f64::from(e.q()).clamp(-1.,1.);
  let known=e.child.terminal_value.map(|v|-f64::from(v));
  let m=known.unwrap_or(f64::from(n)*q/(f64::from(n)+2.));(n,q,known,m,f64::from(e.p))
 }).collect::<Vec<_>>();
 let max=rows.iter().map(|r|r.3).fold(-1.,f64::max);
 let ties=rows.iter().filter(|r|r.3==max).count();
 let second=rows.iter().filter(|r|r.3<max).map(|r|r.3).fold(-1.,f64::max);
 let ms=[1usize,2,4,8];
 let scores=rows.iter().map(|r|ms.map(|m|if r.2.is_some(){0.}else{kgm(r.0,r.1,if r.3==max&&ties==1{second}else{max},m)})).collect::<Vec<_>>();
 let chosen=(0..rows.len()).flat_map(|i|(0..4).map(move |j|(i,j))).filter(|&(i,j)|scores[i][j]>1e-12)
 .max_by(|&(i,j),&(k,l)|scores[i][j].total_cmp(&scores[k][l]).then(rows[i].4.total_cmp(&rows[k].4)).then(l.cmp(&j)).then(k.cmp(&i)));
 let len=chosen.map_or(0,|(_,j)|ms[j]);
 (chosen.map(|(i,_)|i),len,json!({"rows":rows,"scores":scores,"chosen":chosen.map(|(i,_)|i),"m":len}))
}
"""
    + s[j:]
)
# Online exact observation on actual selected path, independent from backup.
i = s.index("fn gate138(")
s = (
    s[:i]
    + """struct Observer<'a,G:GameState>{
 root:&'a G,history:&'a [G::Move],mem:&'a mut Memory<G::Move>,
 events:&'a mut Vec<Fact<G::Move>>,work:&'a mut Work,
}
impl<G:GameState> Observer<'_,G>{
 fn count(&mut self)->bool{
  if self.work.nodes>=192{return false}
  self.work.nodes+=1;self.work.fresh+=1;true
 }
 fn observe(&mut self,s:&G,path:&[super::node::PathEdge<G::Move>],node:&MctsNode<G::Move>,expanded:bool){
  let d=path.len();if d==0||d>3||self.work.nodes>=192{return}
  // Terminal values must be obtained from the actual scratch rule state.
  let terminal=s.is_terminal();
  if !terminal && (!expanded||d>=3){return}
  if !terminal && !node.read_edges().iter().any(|e|e.child.terminal_value.is_some()){return}
  let mut h=self.history.to_vec();
  for e in path{h.push(e.parent.read_edges()[e.edge_idx].mv);}
  let old=self.events.len();
  if terminal{
   if !self.mem.facts.contains_key(h.as_slice())&&self.count(){self.mem.insert(&h,wdl(s.outcome()),true,self.events);}
  }else{
   let legal=moves(s,self.work);
   for e in node.read_edges(){
    self.work.edge_reads+=1;
    if self.work.nodes>=192{break}
    if e.child.terminal_value.is_none()||!legal.contains(&e.mv){continue}
    h.push(e.mv);
    if !self.mem.facts.contains_key(h.as_slice())&&self.count(){
     let t=advance(s,e.mv,self.work);
     if t.is_terminal(){self.mem.insert(&h,wdl(t.outcome()),true,self.events);}
    }
    h.pop();
   }
  }
  if self.events.len()==old{return}
  // Only new evidence can make an ancestor exact. Replay bounded actual path.
  let depth=if terminal{d-1}else{d};
  for k in (1..=depth).rev(){
   h.truncate(self.history.len()+k);
   if self.mem.facts.contains_key(h.as_slice()){break}
   if !self.count(){break}
   let mut t=self.root.clone();
   for &m in &h[self.history.len()..]{t=advance(&t,m,self.work);}
   assert!(!t.is_terminal());
   let l=moves(&t,self.work);let mut n=0usize;let mut best=-1i8;
   for &m in &l{
    h.push(m);
    if let Some(&v)=self.mem.facts.get(h.as_slice()){n+=1;best=best.max(-v);}
    h.pop();
    if best==1{break}
   }
   if best==1||(!l.is_empty()&&n==l.len()){self.mem.insert(&h,best,false,self.events);}
   else{break}
  }
 }
}
"""
    + s[i:]
)
# Factor native iteration: same method as 142 with additional observer hook.
s = rep(s, "fn iterate141<G: GameState>(", "fn iterate143<G: GameState>(")
s = rep(
    s,
    "    frontier: Option<&mut Frontier<G::Move>>,\n) -> usize {",
    "    frontier: Option<&mut Frontier<G::Move>>,\n    observer:Option<&mut Observer<G>>,\n) -> usize {",
)
s = rep(
    s,
    "    super::backprop::<G>(&sel.path, v);",
    "    if let Some(o)=observer{o.observe(scratch.state_mut(),&sel.path,&sel.leaf,!was&&sel.leaf.is_expanded());}\n    super::backprop::<G>(&sel.path, v);",
)
i = s.index("fn gate138(")
s = (
    s[:i]
    + """fn iterate141<G:GameState>(e:&MctsEngine<G>,sc:&mut Scratch<G>,forced:Option<usize>,frontier:Option<&mut Frontier<G::Move>>)->usize{
 iterate143(e,sc,forced,frontier,None)
}
"""
    + s[i:]
)
# Existing native code is isolated, retain old N/H etc for regressions.
s = rep(
    s,
    '    let target = arm.strip_prefix("K:").map(|v| v.parse::<u64>().unwrap());\n    let arm = if target.is_some() { "B" } else { arm };',
    """    let target=arm.strip_prefix("K:").map(|v|v.parse::<u64>().unwrap());
    let time_target=arm.strip_prefix("T:").map(|v|v.parse::<u64>().unwrap());
    let arm=if target.is_some()||time_target.is_some(){"B"}else{arm};""",
)
s = rep(
    s,
    '["B", "S", "P", "T", "R", "M", "F", "J", "V", "E", "N", "H", "A"].contains(&arm)',
    '["B","S","O","P","T","R","M","F","J","V","E","N","H","A"].contains(&arm)',
)
s = rep(
    s,
    '    let stop_gate = if arm == "V" { read_gate() } else { None };',
    '    let stop_gate = if arm=="V"{risk_gate()}else{None};',
)
s = rep(
    s,
    '    let mut scratch = if matches!(arm, "N" | "H" | "A") || target.is_some() {',
    '    let mut scratch = if matches!(arm, "N" | "H" | "A" | "O") || target.is_some() || time_target.is_some() {',
)
s = rep(
    s,
    "    } else if witness.is_none() {\n        let mut slots",
    """    }else if witness.is_none() && time_target.is_some(){
      let wanted=time_target.unwrap();
      while (start.elapsed().as_nanos() as u64)<wanted && engine.root.n_total.load(Ordering::Relaxed)<cap{
        iterate141(&engine,scratch.as_mut().unwrap(),None,None);
      }
      stop=if engine.root.n_total.load(Ordering::Relaxed)>=cap{"time_visit_cap"}else{"time_budget"};
    } else if witness.is_none() {
        let mut slots""",
)
s = rep(
    s,
    '            if matches!(arm, "N" | "H") {\n                while',
    """            if arm=="O"{
               let mut o=Observer{root:s,history:h,mem,events:&mut events,work:&mut obs};
               while engine.root.n_total.load(Ordering::Relaxed)<at{
                 iterate143(&engine,scratch.as_mut().unwrap(),None,None,Some(&mut o));
               }
               bs=root_bounds(&legal,h,mem);
            }else if matches!(arm, "N" | "H") {
                while""",
)
s = rep(
    s,
    "                    let (choice, mut receipt) = allocation(&engine);",
    "                    let (choice,len,mut receipt)=allocation(&engine);",
)
s = rep(
    s,
    "                    while (12..16).contains(&engine.root.n_total.load(Ordering::Relaxed)) {",
    "                    while engine.root.n_total.load(Ordering::Relaxed)<12+len as u32 {",
)
s = rep(
    s,
    '            let mut scan = !matches!(arm, "B" | "V" | "A");',
    '            let mut scan = !matches!(arm,"B"|"V"|"A"|"S"|"O");',
)
s = rep(
    s,
    '            if matches!(arm, "B" | "V" | "A") {',
    '            if matches!(arm,"B"|"V"|"A"|"S"|"O") {',
)
s = rep(
    s,
    '                metaprefix.push(json!({"at":at,"best":s.move_to_idx(m),',
    '                let r=if matches!(at,12|32)&&at<cap{Some(residual(&engine,m,at,cap,ec))}else{None};\n                metaprefix.push(json!({"risk143":r,"at":at,"best":s.move_to_idx(m),',
)
s = rep(
    s,
    '                if arm == "V" && at < cap && allow_stop(at, share, stop_gate) {\n                    stop = "approximate_halt";',
    '                if arm=="V" && stop_gate.is_some_and(|(t,p)|t==at&&at<cap&&r.as_ref().is_some_and(|r|r["price"].as_f64().unwrap()<=p)){\n                    stop="risk_halt";',
)
s = rep(
    s,
    "    let best = witness\n",
    """    // S observes the completed ordinary trace once. Neither S nor O changes the chosen action.
    if arm=="S" && witness.is_none(){
      bs=root_scan(s,&engine.root,&legal,h,mem,&mut events,&mut obs,192,false,true);
    }
    let teacher_witness=linear_witness(&bs).map(|i|s.move_to_idx(legal[i]));
    let best = witness
""",
)
s = rep(
    s,
    "    let audited = verify_facts(s, h, audit_before, &events, &legal, &bs, witness);",
    """    let ast=Instant::now();let ac=thread_ns();
    let audited=verify_facts(s,h,audit_before,&events,&legal,&bs,witness);
    let audit_wall=ast.elapsed().as_nanos() as u64;let audit_cpu=thread_ns().saturating_sub(ac);""",
)
s = rep(
    s,
    'let receipt = json!({"arm":if target.is_some(){"K"}else{arm},',
    """let bounds=bs.iter().map(|b|(b.0,b.1)).collect::<Vec<_>>();
    let strict=strict_transfer(&empirical,&bounds,false);let inclusive=strict_transfer(&empirical,&bounds,true);
    let lv=bs.iter().map(|b|b.0).max().unwrap() as f32;let uv=bs.iter().map(|b|b.1).max().unwrap() as f32;
    let receipt = json!({"arm":if target.is_some(){"K"}else if time_target.is_some(){"T"}else{arm},"time_target143":time_target,"teacher_witness143":teacher_witness,"strict143":strict,"inclusive143":inclusive,"project143":value.clamp(lv,uv),"audit_wall_ns":audit_wall,"audit_cpu_ns":audit_cpu,"stop_gate143":stop_gate,""",
)
s = rep(s, '"stop_gate140":stop_gate,', '"stop_gate140":Value::Null,')
# replace lane sampling and paired experiments while retaining native neural / arena branches
s = (
    s.replace("1421000..1421064", "1431000..1431064")
    .replace("1422000..1422024", "1432000..1432024")
    .replace("1423000..1423024", "1433000..1433024")
    .replace("1424000, 1424001", "1434000, 1434001")
    .replace("1425000..1425012", "1435000..1435024")
    .replace("1425000, 1425001", "1435000, 1435001")
    .replace("1426000, 1426001", "1436000, 1436001")
)
s = rep(
    s,
    '        "calibration" | "cal_small" => (1432000..1432024).collect(),',
    '        "calibration" | "cal_small" => (1432000..1432024).collect(),\n        "acceptance" => (1432500..1432524).collect(),',
)
s = rep(
    s,
    'nn::SmallNet::load(&d.join("K.bin"), initial.num_actions()),',
    'nn::SmallNet::load(&d.join("B.bin"), initial.num_actions()),',
)
s = rep(
    s,
    '            "train" | "calibration" | "test" | "cal_small" | "test_small"',
    '            "train" | "calibration" | "acceptance" | "test" | "cal_small" | "test_small"',
)
a = s.index('            let alias = b["certificate"]')
b = s.index('        } else if split == "neural"', a)
s = (
    s[:a]
    + """            let mut teachers=serde_json::Map::new();
            teachers.insert("B".into(),b.clone());
            for arm in ["S","O"]{
              let(_,q)=timed(&s,&h,&eval,prepare,child,arm,64,seed,&mut Memory::default());
              teachers.insert(arm.into(),q);
            }
            let o=&teachers["O"];
            let wall=o["wall_ns"].as_u64().unwrap()+o["audit_wall_ns"].as_u64().unwrap();
            let t=timed(&s,&h,&eval,prepare,child,&format!("T:{wall}"),512,seed,&mut Memory::default()).1;
            teachers.insert("T".into(),t);
            let mut extra=serde_json::Map::new();let mut pairs=vec![];let mut labels=vec![];
            let reference=if split!="train"{
              let rf=timed(&s,&h,&refs[0],prepare,child,"B",256,seed^0x143333,&mut Memory::default()).1;
              if split=="test"{
                let a=timed(&s,&h,&eval,prepare,child,"A",64,seed,&mut Memory::default()).1;
                let debit=a["evals"].as_u64().unwrap();
                let c=timed(&s,&h,&eval,prepare,child,&format!("K:{debit}"),512,seed,&mut Memory::default()).1;
                extra.insert("A".into(),a);extra.insert("C".into(),c);
                let mut order=vec!["B","S","O"];order.shuffle(&mut StdRng::seed_from_u64(seed^143));
                for rep in 0..2{
                  let mut rr=serde_json::Map::new();
                  for &arm in &order{rr.insert(arm.into(),timed(&s,&h,&eval,prepare,child,arm,64,seed,&mut Memory::default()).1);}
                  pairs.push(json!({"repeat":rep,"order":order,"arms":rr}));order.reverse();
                }
              }
              if matches!(split,"acceptance"|"test"){extra.insert("V".into(),timed(&s,&h,&eval,prepare,child,"V",64,seed,&mut Memory::default()).1);}
              let legal=s.legal_moves();let mut ix=std::collections::BTreeSet::new();
              for r in [&b,&rf]{ix.insert(r["best_index"].as_u64().unwrap() as usize);}
              for r in extra.values(){ix.insert(r["best_index"].as_u64().unwrap() as usize);}
              for pr in b["meta140"].as_array().unwrap(){
                if pr["risk143"].is_object(){let i=b["legal_debug"].as_array().unwrap().iter().position(|v|v==&pr["best_debug"]).unwrap();ix.insert(i);}
              }
              for i in ix{labels.push(decision_ref(&s,&h,&refs,prepare,child,&legal,i,seed));}
              Some(rf)
            }else{None};
            println!("{}",json!({"type":"sample","lane":name,"split":split,"family":seed,"history":ids,"history_debug":hist_debug(&h),"player":s.current_player(),"n_actions":s.num_actions(),"x":nn::features(&s),"legal":b["legal"],"legal_debug":b["legal_debug"],"B":b,"teachers143":teachers,"reference":reference,"extra":extra,"pairs143":pairs,"decision143":labels,"trajectory142":trajectory,"eval_identity":if name=="rapfi15"{"rapfi_locked_nnue"}else{"ShortRollout6_seed139"}}));
"""
    + s[b:]
)
s = s.replace(
    '"--hetero142 LANE SPLIT [MODEL_DIR]"', '"--hetero143 LANE SPLIT [MODEL_DIR]"'
).replace("fn hetero142_", "fn hetero143_")
s = s.replace('["B","S","O","P"', '["B","S","S_old","O","P"').replace(
    '[("S", "F"), ("M", "J")]', '[("S_old", "F"), ("M", "J")]'
)
i = s.index("    #[test]\n    fn hetero143_block_gain")
s = (
    s[:i]
    + """    #[test]
    fn hetero143_strict_ties(){
      let q=strict_transfer(&[0.2,0.3,0.5],&[(1,1),(1,1),(-1,-1)],false);
      assert!((q[0]-0.4).abs()<1e-6&&(q[1]-0.6).abs()<1e-6&&q[2]==0.);
    }
    #[test]
    fn hetero143_online_parity(){
      let s=TicTacToe::initial().apply_move(4).apply_move(0);
      let ev:Arc<dyn Evaluator<TicTacToe>>=Arc::new(ShortRollout{max_depth:6,draw_value:0.,seed:Some(139)});
      let(_,b)=search(&s,&[4,0],&ev,&||{},"B",64,143,&mut Memory::default());
      let(_,o)=search(&s,&[4,0],&ev,&||{},"O",64,143,&mut Memory::default());
      let(_,a)=search(&s,&[4,0],&ev,&||{},"S",64,143,&mut Memory::default());
      for k in ["best_debug","counts","q_est","evals","visits","empirical_value"]{assert_eq!(b[k],o[k],"{k}");assert_eq!(b[k],a[k],"{k}");}
      assert_eq!(o["paid"]["nodes"],0);assert_eq!(a["paid"]["nodes"],0);
    }
"""
    + s[i:]
)
(ROOT / "src/mcts/hetero143.rs").write_text(s)
p = ROOT / "src/main.rs"
s = subprocess.check_output(["git", "show", BASE + ":src/main.rs"], cwd=ROOT, text=True)
a = '    if args.get(1).is_some_and(|a|a=="--hetero142"){mcts::hetero142::cli(&args[2..]);return;}'
p.write_text(
    rep(
        s,
        a,
        a
        + '\n    if args.get(1).is_some_and(|a|a=="--hetero143"){mcts::hetero143::cli(&args[2..]);return;}',
    )
)
