from checkpoint142 import *


def rep(s, a, b, n=1):
    assert s.count(a) == n, (a[:120], s.count(a), n)
    return s.replace(a, b)


# Request scope only on the original single-board search_nn route.
p = ROOT / "src/mcts_server.rs"
s = p.read_text()
i = s.index("fn handle_search_nn(line: &str)")
a = s[:i]
b = s[i:]
needle = "    let n_actions: usize = match game {"
idx = b.index(needle)
b = (
    b[:idx]
    + """    let g142=match (jint(line,"origin142_slot"),jint(line,"origin142_share_bp")){
        (None,None)=>None,
        (Some(t),Some(p)) if game=="gomoku7" && iters==64 && matches!(search_profile,SearchProfile::Quartz)
          && n_threads>1 && thread_spec.auto_policy.is_none() && matches!(t,16|32) && matches!(p,6500|8500)
          =>Some(crate::mcts::gate142::Config{slot:t as u32,share_bp:p as u32}),
        _=>return SearchCommandReply::Json(serde_json::json!({"error":"origin142 gate requires Gomoku7 parallel Quartz@64 and supported slot/share"})),
    };
    let _scope142=crate::mcts::gate142::Scope::new(g142);
"""
    + b[idx:]
)
needle = """            if let (Some(mut sc), Some(meta)) = ("""
idx = b.index(needle)
b = (
    b[:idx]
    + """            if let Some(r)=crate::mcts::gate142::take_report(){
                if r["halt"]==true{
                    result["stop_reason"]=serde_json::json!("Origin142ApproximateHalt");
                    if result["realized_budget"].is_object(){result["realized_budget"]["stop_reason"]=result["stop_reason"].clone();}
                }
                if !result["meta"].is_object(){result["meta"]=serde_json::json!({});}
                result["meta"]["origin142"]=r;
            }
"""
    + b[idx:]
)
p.write_text(a + b)
p = ROOT / "src/mcts/mod.rs"
s = p.read_text()
s = rep(
    s, "pub(crate) mod gate142;", "pub(crate) mod gate142;\npub(crate) mod hetero142;"
)
i = s.index("    pub fn run_par_quartz(")
a = s[:i]
b = s[i:]
idx = b.index("        let ctrl_ref: &QuartzController = &*ctrl;")
b = (
    b[:idx]
    + """        let gate142=gate142::config().filter(|_|ctrl.visit_limit_hint().is_none()).map(gate142::Gate::new);
        let gate142_ref=&gate142;
"""
    + b[idx:]
)
needle = """                            if ctrl_ref.should_stop(rv, ms) {
                                break;
                            }
                            if meta_on"""
b = rep(
    b,
    needle,
    """                            if ctrl_ref.should_stop(rv, ms) {
                                break;
                            }
                            if gate142_ref.as_ref().is_some_and(|g|g.poll(self,rv)){break;}
                            if meta_on""",
)
needle = """        let _ = ctrl.should_stop(rv, ms);
        SearchStats {"""
b = rep(
    b,
    needle,
    """        let _ = ctrl.should_stop(rv, ms);
        if let Some(g)=gate142.as_ref(){g.finish(self);}
        SearchStats {""",
)
p.write_text(a + b)
# Native portable research lane, preserving previous module.
s = (ROOT / "src/mcts/hetero141.rs").read_text()
i = s.index("fn allocation<")
s = (
    s[:i]
    + """fn kg4(n:u32,q:f64,o:f64)->f64{
 let w=f64::from(n)*q;let a=1.+(f64::from(n)+w)/2.;let b=1.+(f64::from(n)-w)/2.;
 let rise=|x:f64,k:usize|(0..k).fold(1.,|z,j|z*(x+j as f64));
 let p=[1.,4.,6.,4.,1.];let mut out=0.;
 for k in 0..=4{let prob=p[k]*rise(a,k)*rise(b,4-k)/rise(a+b,4);let v=(w+2.*k as f64-4.)/(a+b+4.);out+=prob*v.max(o);}
 ((out-(w/(a+b)).max(o))/4.).max(0.)
}
"""
    + s[i:]
)
s = rep(
    s,
    "                kg(r.0, r.1, if r.3 == max && ties == 1 { second } else { max })",
    "                kg4(r.0, r.1, if r.3 == max && ties == 1 { second } else { max })",
)
s = rep(
    s,
    "    depth: HashMap<*const MctsNode<M>, u8>,",
    """    depth: HashMap<*const MctsNode<M>, u8>,
    packed:Option<HashSet<usize>>,peak_entries:usize,peak_capacity:usize,""",
)
s = rep(
    s,
    "            depth: HashMap::new(),",
    "            depth: HashMap::new(),packed:None,peak_entries:0,peak_capacity:0,",
)
i = s.index("    fn register(&mut self, n: &MctsNode<M>, d: u8)")
s = (
    s[:i]
    + """    fn packed()->Self{let mut f=Self::new();f.packed=Some(HashSet::new());f}
    fn get(&self,p:*const MctsNode<M>)->Option<u8>{
     if let Some(set)=&self.packed{let k=p as usize;assert_eq!(k&3,0);(0..3u8).find(|&d|set.contains(&(k|d as usize)))}
     else{self.depth.get(&p).copied()}
    }
    fn put(&mut self,p:*const MctsNode<M>,d:u8){
     let old=self.get(p);
     if let Some(set)=&mut self.packed{let k=p as usize;assert_eq!(k&3,0);if let Some(x)=old{assert!(set.remove(&(k|x as usize)));}assert!(set.insert(k|d as usize));}
     else{self.depth.insert(p,d);}
     let (n,c)=self.size();self.peak_entries=self.peak_entries.max(n);self.peak_capacity=self.peak_capacity.max(c);
    }
    fn size(&self)->(usize,usize){self.packed.as_ref().map_or((self.depth.len(),self.depth.capacity()),|s|(s.len(),s.capacity()))}
"""
    + s[i:]
)
s = rep(
    s,
    "if self.depth.get(&ptr).is_some_and(|x| *x <= d)",
    "if self.get(ptr).is_some_and(|x| x <= d)",
)
s = rep(s, "        self.depth.insert(ptr, d);", "        self.put(ptr,d);")
s = rep(
    s,
    "        if let Some(&d) = self.depth.get(&(n as *const _)) {",
    "        if let Some(d) = self.get(n as *const _) {",
)
s = rep(
    s,
    '        json!({"events":self.events,"watched_expansions":self.expanded,"reads":self.reads,"entries":self.depth.len(),"capacity":self.depth.capacity(),"key_payload_bytes":self.depth.len()*std::mem::size_of::<(*const MctsNode<M>,u8)>(),"checks":self.checks,"sticky":self.sticky})',
    """        let (n,c)=self.size();
        let bytes=if self.packed.is_some(){std::mem::size_of::<usize>()}else{std::mem::size_of::<(*const MctsNode<M>,u8)>()};
        json!({"events":self.events,"watched_expansions":self.expanded,"reads":self.reads,"entries":n,"capacity":c,"key_payload_bytes":n*bytes,"peak_entries":self.peak_entries,"peak_capacity":self.peak_capacity,"peak_capacity_payload":self.peak_capacity*bytes,"packed":self.packed.is_some(),"checks":self.checks,"sticky":self.sticky})""",
)
s = rep(
    s,
    '    assert!(["B", "S", "P", "T", "R", "M", "F", "J", "V", "E", "N", "A"].contains(&arm));',
    """    let target=arm.strip_prefix("K:").map(|v|v.parse::<u64>().unwrap());
    let arm=if target.is_some(){"B"}else{arm};
    assert!(["B", "S", "P", "T", "R", "M", "F", "J", "V", "E", "N","H", "A"].contains(&arm));""",
)
s = rep(
    s,
    '    let fast = matches!(arm, "F" | "J" | "E" | "N");',
    '    let fast = matches!(arm, "F" | "J" | "E" | "N" | "H");',
)
s = rep(
    s,
    '    let mut frontier = if arm == "N" {\n        let mut f = Frontier::new();',
    '    let mut frontier = if matches!(arm,"N"|"H") {\n        let mut f = if arm=="H"{Frontier::packed()}else{Frontier::new()};',
)
s = rep(
    s,
    '    let mut scratch = if matches!(arm, "N" | "A") {',
    '    let mut scratch = if matches!(arm, "N" | "H" | "A") || target.is_some() {',
)
s = rep(
    s,
    "    if witness.is_none() {\n        let mut slots",
    """    if witness.is_none() && target.is_some(){
      let wanted=target.unwrap();assert!(engine.evaluator_call_count()<=wanted);
      while engine.evaluator_call_count()<wanted && engine.root.n_total.load(Ordering::Relaxed)<cap{
       let before=engine.evaluator_call_count();
       iterate141(&engine,scratch.as_mut().unwrap(),None,None);
       assert!(engine.evaluator_call_count()<=before+1 && engine.evaluator_call_count()<=wanted);
      }
      stop=if engine.evaluator_call_count()==wanted{"call_budget"}else{"call_budget_visit_cap"};
    }else if witness.is_none() {
        let mut slots""",
)
s = rep(s, '            if arm == "N" {', '            if matches!(arm,"N"|"H") {')
s = rep(
    s,
    '            if arm == "N" && mem.facts.is_empty() {',
    '            if matches!(arm,"N"|"H") && mem.facts.is_empty() {',
)
a = s.index("                while (12..16).contains(")
b = s.index("                engine.run(&mut FixedIterations::new(at));", a)
s = (
    s[:a]
    + """                if engine.root.n_total.load(Ordering::Relaxed)==12{
                    let (choice,mut receipt)=allocation(&engine);
                    let mut steps=vec![];
                    while (12..16).contains(&engine.root.n_total.load(Ordering::Relaxed)){
                      let t=engine.root.n_total.load(Ordering::Relaxed);let paid=engine.evaluator_call_count();
                      let i=iterate141(&engine,scratch.as_mut().unwrap(),choice,None);
                      steps.push(json!({"t":t,"actual":i,"debit":engine.evaluator_call_count()-paid}));
                    }
                    receipt["steps"]=json!(steps);allocations.push(receipt);
                }
"""
    + s[b:]
)
s = rep(
    s,
    'let receipt = json!({"arm":arm,',
    'let receipt = json!({"arm":if target.is_some(){"K"}else{arm},"target142":target,"matched142":target.map(|t|calls==t),',
)
s = rep(
    s,
    '    let x = std::env::var("QUARTZ141_STOP").unwrap_or_default();',
    '    let x = std::env::var("QUARTZ142_STOP").unwrap_or_default();',
)
s = (
    s.replace("1411000..1411096", "1421000..1421064")
    .replace("1412000..1412024", "1422000..1422024")
    .replace("1413000..1413024", "1423000..1423024")
    .replace("1414000, 1414001", "1424000, 1424001")
    .replace("1415000..1415012", "1425000..1425012")
    .replace("1415000, 1415001", "1425000, 1425001")
    .replace("1416000, 1416001", "1426000, 1426001")
)
s = rep(
    s,
    'nn::SmallNet::load(&d.join("B.bin"), initial.num_actions()),',
    'nn::SmallNet::load(&d.join("K.bin"), initial.num_actions()),',
)
s = rep(
    s,
    "        let (s, h, ids) = play(&initial, seed, plies(name, ix));",
    """        let nply=if split=="arena_native"&&name=="rapfi15"{[4,16,32][ix%3]}else{plies(name,ix)};
        let (mut s,mut h,mut ids)=play(&initial,seed,nply);
        let mut trajectory=vec![];
        if split=="train" && ix%2==1{
         for t in 0..2{
          let(m,r)=timed(&s,&h,&eval,prepare,child,"B",8,seed^(0x142000+t),&mut Memory::default());
          let next=s.apply_move(m);let applied=!next.is_terminal();
          trajectory.push(json!({"history":ids,"receipt":r,"applied":applied}));
          if !applied{break}
          ids.push(s.move_to_idx(m));h.push(m);s=next;
         }
        }""",
)
a = s.index("            let (_, j) = timed(")
b = s.index("            let bs: Vec<Interval>", a)
s = (
    s[:a]
    + """            let alias=b["certificate"]==true;
            let j=if alias{b.clone()}else{timed(&s,&h,&eval,prepare,child,"J",cap,seed,&mut Memory::default()).1};
            let debit=b["evals"].as_u64().unwrap()+if alias{0}else{j["evals"].as_u64().unwrap()};
            let k=if alias{b.clone()}else{timed(&s,&h,&eval,prepare,child,&format!("K:{debit}"),512,seed,&mut Memory::default()).1};
            let matched=k["evals"].as_u64().unwrap()==debit;
"""
    + s[b:]
)
s = rep(s, 'let mut order = vec!["E", "N"];', 'let mut order = vec!["E", "N","H"];')
s = rep(
    s,
    '                            extra.insert("N".into(), rr["N"].clone());',
    '                            extra.insert("N".into(), rr["N"].clone());extra.insert("H".into(),rr["H"].clone());',
)
needle = '"eval_identity":if small'
s = rep(
    s,
    needle,
    '"K":k,"teacher_alias142":alias,"teacher_debit142":debit,"matched142":matched,"trajectory142":trajectory,"eval_identity":if small',
)
s = s.replace("fn hetero141_", "fn hetero142_").replace(
    '"--hetero141 LANE SPLIT [MODEL_DIR]"', '"--hetero142 LANE SPLIT [MODEL_DIR]"'
)
i = s.index("    #[test]\n    fn hetero142_beta_kg")
s = (
    s[:i]
    + """    #[test]
    fn hetero142_block_gain(){
     assert_eq!(kg(0,0.,0.4),0.);assert!(kg4(0,0.,0.4)>0.);
    }
    #[test]
    fn hetero142_packed_native(){
      let s=TicTacToe::initial().apply_move(4).apply_move(0);
      let ev:Arc<dyn Evaluator<TicTacToe>>=Arc::new(ShortRollout{max_depth:6,draw_value:0.,seed:Some(139)});
      let(_,n)=search(&s,&[4,0],&ev,&||{},"N",128,142,&mut Memory::default());
      let(_,h)=search(&s,&[4,0],&ev,&||{},"H",128,142,&mut Memory::default());
      assert_eq!(sem(&n),sem(&h));
      assert_eq!(n["frontier141"]["entries"],h["frontier141"]["entries"]);
      let(_,k)=search(&s,&[4,0],&ev,&||{},"K:10",512,142,&mut Memory::default());
      assert_eq!(k["evals"],10);
    }
"""
    + s[i:]
)
(ROOT / "src/mcts/hetero142.rs").write_text(s)
p = ROOT / "src/main.rs"
s = p.read_text()
a = '    if args.get(1).is_some_and(|a|a=="--hetero141"){mcts::hetero141::cli(&args[2..]);return;}'
p.write_text(
    rep(
        s,
        a,
        a
        + '\n    if args.get(1).is_some_and(|a|a=="--hetero142"){mcts::hetero142::cli(&args[2..]);return;}',
    )
)
