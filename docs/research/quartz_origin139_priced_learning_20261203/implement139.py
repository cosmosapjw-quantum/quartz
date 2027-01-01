from checkpoint139 import *


def rep(s, a, b, n=1):
    assert s.count(a) == n, (a[:120], s.count(a), n)
    return s.replace(a, b)


old = ROOT / "src/mcts/hetero138.rs"
s = old.read_text()
s = rep(s, '#[path = "hetero138_gravity.rs"]', '#[path = "hetero139_gravity.rs"]')
s = rep(s, '#[path = "hetero138_rapfi.rs"]', '#[path = "hetero139_rapfi.rs"]')
s = rep(
    s,
    "use gravity::Gravity;",
    'use gravity::Gravity;\n#[path="hetero139_hex.rs"] mod hex;\n#[path="hetero139_nn.rs"] mod nn;\nuse hex::Hex;',
)
needle = "fn gate138(replies: usize, remaining: u32, known: bool) -> bool {"
s = rep(
    s,
    needle,
    """fn linear_witness(bs:&[Interval])->Option<usize>{
 let top=bs.iter().map(|b|b.1).max()?;
 let count=bs.iter().filter(|b|b.1==top).count();
 let second=bs.iter().filter(|b|b.1<top).map(|b|b.1).max().unwrap_or(-1);
 bs.iter().position(|b|b.0>=if b.1==top && count==1{second}else{top})
}
fn corrected(p:&[f32],bs:&[Interval])->Vec<f32>{
 assert_eq!(p.len(),bs.len());assert!(!p.is_empty());
 if let Some(i)=linear_witness(bs){let mut q=vec![0.;p.len()];q[i]=1.;return q;}
 let lb=bs.iter().map(|b|b.0).max().unwrap();
 let b=bs.iter().position(|x|x.0==lb).unwrap();
 let mut q=p.to_vec();let mut removed=0.;
 for (i,x) in bs.iter().enumerate(){if x.1<lb{removed+=q[i];q[i]=0.;}}
 q[b]+=removed;q
}
fn gate138(replies: usize, remaining: u32, known: bool) -> bool {""",
)
# One map per node, eligible subsequence sorted with the original rank and stable legal tie order.
needle = "// A typed history, not a TT key."
i = s.index(needle)
s = (
    s[:i]
    + """fn indexed<'a,G:GameState>(s:&G,node:Option<&'a MctsNode<G::Move>>,legal:&[G::Move],
    h:&mut Vec<G::Move>,mem:&Memory<G::Move>,w:&mut Work,probe:bool,guard:bool,root:bool)
    ->Vec<(G::Move,Option<&'a MctsNode<G::Move>>)>{
 let mut map=HashMap::new();
 if let Some(n)=node {for e in n.read_edges(){w.edge_reads+=1;
    map.insert(e.mv,(&*e.child,(e.child.terminal_value==Some(-1.),e.child.terminal_value.is_some(),e.child.is_expanded(),e.n.load(Ordering::Relaxed))));}}
 let mut out=Vec::new();
 for &m in legal {
    let c=map.get(&m);let child=c.map(|x|x.0);
    h.push(m);let cached=mem.facts.contains_key(h.as_slice());h.pop();
    let eligible=if guard{child.is_some_and(|x|x.terminal_value.is_some())}
        else{probe||cached||child.is_some_and(|x|x.terminal_value.is_some()||x.is_expanded())};
    if eligible&&(!root||!cached){out.push((m,child,c.map(|x|x.1).unwrap_or_default()));}
 }
 out.sort_by_key(|x|(std::cmp::Reverse(x.2),s.move_to_idx(x.0)));
 out.into_iter().map(|(m,c,_)|(m,c)).collect()
}
"""
    + s[i:]
)
s = rep(
    s,
    """    probe: bool,
) -> Option<i8> {""",
    """    probe: bool,
    fast:bool,
) -> Option<i8> {""",
)
s = rep(
    s,
    """    order(s, &mut legal, node, w);
    let mut n = 0usize;""",
    """    let count=legal.len();
    let ordered=if fast {indexed(s,node,&legal,h,mem,w,probe,false,false)}
        else {order(s,&mut legal,node,w);legal.iter().copied().map(|m|(m,hint::<G>(node,m))).collect()};
    let mut n = 0usize;""",
)
s = rep(
    s,
    """    for m in legal.iter().copied() {
        let child = hint::<G>(node, m);""",
    """    for (m,child) in ordered {""",
)
s = rep(
    s,
    """            solve(&x, child, h, mem, events, w, cap, depth - 1, probe)""",
    """            solve(&x, child, h, mem, events, w, cap, depth - 1, probe,fast)""",
)
s = rep(s, """    if n == legal.len() {""", """    if n == count {""")
s = rep(
    s,
    """    guard: bool,
) -> Vec<Interval> {
    let mut sorted = legal.to_vec();
    order(s, &mut sorted, Some(node), w);
    let mut h = history.to_vec();
    for m in sorted {
        let c = hint::<G>(Some(node), m);""",
    """    guard: bool,
    fast:bool,
) -> Vec<Interval> {
    let mut h=history.to_vec();
    let ordered=if fast{indexed(s,Some(node),legal,&mut h,mem,w,false,guard,true)}
        else {let mut sorted=legal.to_vec();order(s,&mut sorted,Some(node),w);sorted.into_iter().map(|m|(m,hint::<G>(Some(node),m))).collect()};
    for (m,c) in ordered {""",
)
s = rep(
    s,
    """                if guard { 0 } else { 2 },
                false,
            );""",
    """                if guard { 0 } else { 2 },
                false,fast,
            );""",
)
s = rep(
    s,
    """    assert!(["B", "S", "P", "T", "R", "M"].contains(&arm));
    let retain = matches!(arm, "R" | "M");""",
    """    assert!(["B", "S", "P", "T", "R", "M","F","J"].contains(&arm));
    let fast=matches!(arm,"F"|"J");
    let retain = matches!(arm, "R" | "M" | "J");
    let witness_fn=if fast{linear_witness}else{root_witness};""",
)
s = rep(
    s,
    """        legal.len() as u32,
        true,
    );
    let mut witness = root_witness(&bs);""",
    """        legal.len() as u32,
        true,fast,
    );
    let mut witness = witness_fn(&bs);""",
)
s = rep(
    s,
    """                    192,
                    false,
                );
                witness = root_witness(&bs);""",
    """                    192,
                    false,fast,
                );
                witness = witness_fn(&bs);""",
)
s = rep(
    s, """matches!(arm, "P" | "T" | "M")""", """matches!(arm, "P" | "T" | "M" | "J")"""
)
s = rep(
    s,
    """                            3,
                            true,
                        );""",
    """                            3,
                            true,fast,
                        );""",
)
s = rep(
    s,
    """                        witness = root_witness(&bs);""",
    """                        witness = witness_fn(&bs);""",
)
# Actual empirical training targets, timing excludes export, not added to empirical stats.
s = rep(
    s,
    """    let cert = witness.is_some();
    let receipt = json!""",
    """    let cert = witness.is_some();
    let mut ns=vec![0u32;legal.len()];let mut sum=0f64;
    for e in engine.root.read_edges(){
       let i=legal.iter().position(|&m|m==e.mv).unwrap();
       let n=e.n.load(Ordering::Relaxed);ns[i]=n;sum+=f64::from(n)*f64::from(e.q());
    }
    let total_n: u32=ns.iter().sum();
    let empirical:Vec<f32>=if total_n==0{(0..legal.len()).map(|i|f32::from(i==best_i)).collect()}
        else{ns.iter().map(|n|*n as f32/total_n as f32).collect()};
    let value=if total_n==0{let lo=bs.iter().map(|b|b.0).max().unwrap();let hi=bs.iter().map(|b|b.1).max().unwrap();if lo==hi{f32::from(lo)}else{0.}}
        else{(sum/f64::from(total_n)) as f32};
    let receipt = json!""",
)
s = rep(
    s,
    """        "wall_ns":wall,"thread_cpu_ns":cpu});""",
    """        "wall_ns":wall,"thread_cpu_ns":cpu,"counts":ns,"empirical":empirical,"empirical_value":value});""",
)
s = (
    s[: s.index("const ARMS:")]
    + """const ARMS:[&str;5]=["B","S","F","M","J"];
fn sem(q:&Value)->Value{json!([q["best_debug"],q["evals"],q["visits"],q["bounds"],q["certificate"],q["stop"],q["prefix"],q["facts"],q["counts"],q["empirical_value"],q["guard"],q["observed"],q["paid"],q["purchase"],q["memory_before"],q["memory_after"]])}
fn timed<G:GameState>(s:&G,h:&[G::Move],eval:&Arc<dyn Evaluator<G>>,prepare:&dyn Fn(),child:&dyn Fn()->u64,arm:&str,cap:u32,seed:u64,mem:&mut Memory<G::Move>)->(G::Move,Value){
 let c=child();let (m,mut r)=search(s,h,eval,prepare,arm,cap,seed,mem);r["child_cpu_ns"]=json!(child().saturating_sub(c));(m,r)
}
fn play<G:GameState>(initial:&G,seed:u64,plies:usize)->(G,Vec<G::Move>,Vec<usize>){
 opening(initial,seed,plies)
}
fn hist_debug<M:std::fmt::Debug>(h:&[M])->Vec<String>{h.iter().map(|m|format!("{:?}",m)).collect()}
fn plies(name:&str,i:usize)->usize{
 let k=i%3;
 if name=="tictactoe"{[2,4,6][k]}
 else if name=="gravity_connect4"{[8,18,28][k]}
 else if name=="hex5"{[6,12,20][k]}
 else if name=="gomoku7"{[6,12,22][k]}
 else if name=="gomoku9"{[10,22,40][k]}
 else if name.starts_with("gomoku15")||name=="rapfi15"{[10,32,64][k]}
 else if name.starts_with("chess"){[8,24,50][k]}
 else {let n=name[2..].split('_').next().unwrap().parse::<usize>().unwrap();[6,n*n/3,n*n*2/3][k]}
}
fn lane<G:GameState>(name:&str,initial:G,eval:Arc<dyn Evaluator<G>>,prepare:&dyn Fn(),child:&dyn Fn()->u64,split:&str,model_dir:Option<&str>){
 let seeds:Vec<u64>=match split{
  "calibration"=>(139100..139106).collect(),"holdout"=>(139200..139208).collect(),
  "train"=>(1391000..1391032).collect(),"test"|"neural"=>(1392000..1392012).collect(),
  "arena"=>vec![1393000,1393001],_=>panic!("bad split")};
 let networks=if matches!(split,"neural"|"arena"){
   let dir=std::path::Path::new(model_dir.unwrap());Some([nn::SmallNet::load(&dir.join("B.bin"),initial.num_actions()),nn::SmallNet::load(&dir.join("Q.bin"),initial.num_actions())])
 }else{None};
 for (ix,seed) in seeds.into_iter().enumerate(){
  let (s,h,ids)=play(&initial,seed,plies(name,ix));let cap=[16,32,128][ix%3];let mut rng=StdRng::seed_from_u64(seed^139);
  if split=="calibration"||split=="holdout"{
   let mut mem:HashMap<&str,Memory<G::Move>>=ARMS.iter().map(|&a|(a,Memory::default())).collect();
   let mut order=ARMS.to_vec();order.shuffle(&mut rng);
   let mut out=serde_json::Map::new();let mut bm=None;
   for &a in &order{let(m,r)=timed(&s,&h,&eval,prepare,child,a,cap,seed,mem.get_mut(a).unwrap());if a=="B"{bm=Some(m)}out.insert(a.into(),r);}
   assert_eq!(sem(&out["S"]),sem(&out["F"]));assert_eq!(sem(&out["M"]),sem(&out["J"]));
   println!("{}",json!({"type":"root","lane":name,"split":split,"family":seed,"root":0,"history":ids,"history_debug":hist_debug(&h),"cap":cap,"arms":out}));
   // Reverse-order timing on the same fresh roots, never extra statistical credit.
   if split=="calibration" {
    let mut rr=serde_json::Map::new();for &a in order.iter().rev(){let(_,r)=timed(&s,&h,&eval,prepare,child,a,cap,seed,&mut Memory::default());assert_eq!(sem(&r),sem(&out[a]));rr.insert(a.into(),r);}
    println!("{}",json!({"type":"repeat","lane":name,"split":split,"family":seed,"root":0,"history":ids,"cap":cap,"arms":rr}));
   }
   let m=bm.unwrap();let s1=s.apply_move(m);if s1.is_terminal(){continue}
   let mut h1=h.clone();h1.push(m);let mut ids1=ids.clone();ids1.push(s.move_to_idx(m));
   let (opp,r)=timed(&s1,&h1,&eval,prepare,child,"B",cap,seed,&mut Memory::default());
   println!("{}",json!({"type":"opponent","lane":name,"split":split,"family":seed,"history":ids1,"receipt":r}));
   let s2=s1.apply_move(opp);if s2.is_terminal(){continue}
   h1.push(opp);ids1.push(s1.move_to_idx(opp));
   let mut rr=serde_json::Map::new();order.shuffle(&mut rng);
   for a in order{let(_,r)=timed(&s2,&h1,&eval,prepare,child,a,cap,seed,mem.get_mut(a).unwrap());rr.insert(a.into(),r);}
   assert_eq!(sem(&rr["S"]),sem(&rr["F"]));assert_eq!(sem(&rr["M"]),sem(&rr["J"]));
   println!("{}",json!({"type":"root","lane":name,"split":split,"family":seed,"root":1,"history":ids1,"history_debug":hist_debug(&h1),"cap":cap,"arms":rr}));
  }else if split=="train"||split=="test"{
   let cap=if ix%2==0{32}else{64};
   let (_,b)=timed(&s,&h,&eval,prepare,child,"B",cap,seed,&mut Memory::default());
   let (_,j)=timed(&s,&h,&eval,prepare,child,"J",cap,seed,&mut Memory::default());
   let bs:Vec<Interval>=j["bounds"].as_array().unwrap().iter().map(|x|Interval(x[0].as_i64().unwrap() as i8,x[1].as_i64().unwrap() as i8)).collect();
   let p:Vec<f32>=serde_json::from_value(b["empirical"].clone()).unwrap();let q=corrected(&p,&bs);
   let lo=bs.iter().map(|b|b.0).max().unwrap();let hi=bs.iter().map(|b|b.1).max().unwrap();
   let target_value=if lo==hi{f32::from(lo)}else{b["empirical_value"].as_f64().unwrap() as f32};
   let reference=if split=="test"{Some(timed(&s,&h,&eval,prepare,child,"B",128,seed,&mut Memory::default()).1)}else{None};
   println!("{}",json!({"type":"sample","lane":name,"split":split,"family":seed,"history":ids,"history_debug":hist_debug(&h),"player":s.current_player(),"n_actions":s.num_actions(),"x":nn::features(&s),"legal":b["legal"],"legal_debug":b["legal_debug"],"B":b,"J":j,"p":p,"q":q,"value_b":b["empirical_value"],"value_q":target_value,"reference":reference}));
  }else if split=="neural"{
   let nets=networks.as_ref().unwrap();let mut out=serde_json::Map::new();
   for (i,a) in ["B","Q"].iter().enumerate(){
     let net=Arc::new(nets[i].clone());let pred=net.predict(&s);
     let ev:Arc<dyn Evaluator<G>>=net;let(_,r)=timed(&s,&h,&ev,&||{},&||0,"B",32,seed,&mut Memory::default());
     out.insert((*a).into(),json!({"prior":pred.0,"value":pred.1,"search":r}));
   }
   println!("{}",json!({"type":"neural","lane":name,"family":seed,"history":ids,"legal":s.legal_moves().iter().map(|&m|s.move_to_idx(m)).collect::<Vec<_>>(),"arms":out}));
  }else{
   let nets=networks.as_ref().unwrap();let evs:[Arc<dyn Evaluator<G>>;2]=[Arc::new(nets[0].clone()),Arc::new(nets[1].clone())];
   for swap in [false,true]{
    let mut s=s.clone();let mut h=h.clone();let mut ids=ids.clone();let init_len=h.len();let mut turns=vec![];
    let qp=if swap{-1}else{1};let maxply=if name.starts_with("chess"){64}else if name.starts_with("go"){48}else{64};
    for _ in 0..maxply{
      if s.is_terminal(){break}
      let side=s.current_player();let i=usize::from(side==qp);
      let (m,r)=timed(&s,&h,&evs[i],&||{},&||0,"B",16,seed,&mut Memory::default());
      turns.push(json!({"player":side,"network":if i==1{"Q"}else{"B"},"receipt":r}));
      ids.push(s.move_to_idx(m));h.push(m);s=s.apply_move(m);
    }
    let result=if s.is_terminal(){Some(wdl(s.outcome())*s.current_player()*qp)}else{None};
    println!("{}",json!({"type":"game","lane":name,"family":seed,"swap":swap,"candidate_player":qp,"history":ids,"history_debug":hist_debug(&h),"initial_plies":init_len,"moves":turns,"terminal":s.is_terminal(),"candidate_wdl":result}));
   }
  }
 }
}
fn native<G:GameState>(name:&str,s:G,split:&str,dir:Option<&str>){
 lane(name,s,Arc::new(ShortRollout{max_depth:6,draw_value:0.,seed:Some(139)}),&||{},&||0,split,dir);
}
pub(crate) fn cli(args:&[String]){
 assert!(args.len()==2||args.len()==3,"--hetero139 LANE SPLIT [MODEL_DIR]");
 let name=args[0].as_str();let split=args[1].as_str();let dir=args.get(2).map(String::as_str);
 match name{
 "tictactoe"=>native(name,TicTacToe::initial(),split,dir),
 "gomoku7"=>native(name,Gomoku::new_with_win(7,4),split,dir),
 "gomoku9"=>native(name,Gomoku::new(9),split,dir),
 "chess"=>native(name,Chess::standard(),split,dir),
 "chess960"=>native(name,Chess::from_960(137),split,dir),
 "gravity_connect4"=>native(name,Gravity::initial(),split,dir),
 "hex5"=>native(name,Hex::initial(),split,dir),
 "rapfi15"=>{
  if matches!(split,"neural"|"arena"){native(name,Gomoku15::new(GomokuVariant::Freestyle),split,dir);}
  else{
   let e=Arc::new(rapfi::SharedEval::open().expect("Rapfi bridge"));
   lane(name,Gomoku15::new(GomokuVariant::Freestyle),e.clone(),&||e.reset().unwrap(),&||e.cpu_ns(),split,dir);
  }
 }
 n if n.starts_with("gomoku15_")=>{let v=match n{"gomoku15_free"=>GomokuVariant::Freestyle,"gomoku15_std"=>GomokuVariant::Standard,"gomoku15_omok"=>GomokuVariant::Omok,"gomoku15_renju"=>GomokuVariant::Renju,"gomoku15_caro"=>GomokuVariant::Caro,_=>panic!("rule")};native(n,Gomoku15::new(v),split,dir);}
 n if n.starts_with("go")=>{let(sz,r)=n[2..].split_once('_').unwrap();let sz=sz.parse().unwrap();let rule=match r{"cn"=>GoRuleset::Chinese,"jp"=>GoRuleset::Japanese,"kr"=>GoRuleset::Korean,_=>panic!("rule")};native(n,Go::new_with_rules(sz,7.5,rule),split,dir);}
 _=>panic!("unknown lane {name}")
 }
}
#[cfg(test)]
mod tests{
 use super::*;
 #[test]fn hetero139_linear_ties(){
  assert_eq!(linear_witness(&[Interval(0,0),Interval(-1,0)]),Some(0));
  assert_eq!(linear_witness(&[Interval(-1,1),Interval(1,1)]),Some(1));
  assert_eq!(linear_witness(&[Interval(0,0),Interval(-1,1)]),None);
  assert_eq!(linear_witness(&[Interval(-1,1)]),Some(0));
 }
 #[test]fn hetero139_teacher_correction(){
  assert_eq!(corrected(&[0.25,0.25,0.5],&[Interval(0,1),Interval(-1,-1),Interval(-1,1)]),vec![0.5,0.,0.5]);
  assert_eq!(corrected(&[0.5,0.5],&[Interval(-1,0),Interval(1,1)]),vec![0.,1.]);
  assert_eq!(corrected(&[0.5,0.5],&[Interval(-1,1),Interval(-1,1)]),vec![0.5,0.5]);
 }
 #[test]fn hetero139_sparse_native_parity(){
   let s=TicTacToe::initial().apply_move(4).apply_move(0);
   let eval:Arc<dyn Evaluator<TicTacToe>>=Arc::new(ShortRollout::new(6));
   for(a,b) in [("S","F"),("M","J")]{
    let(_,x)=search(&s,&[4,0],&eval,&||{},a,32,139,&mut Memory::default());
    let(_,y)=search(&s,&[4,0],&eval,&||{},b,32,139,&mut Memory::default());
    assert_eq!(sem(&x),sem(&y));
   }
 }
}
"""
)
(ROOT / "src/mcts/hetero139.rs").write_text(s)
g = (ROOT / "src/mcts/hetero138_gravity.rs").read_text()
g = rep(
    g,
    "    fn num_actions(&self) -> usize {",
    "    fn encode_planes_into(&self,out:&mut Vec<f32>){out.clear();out.extend(self.board.iter().map(|&v|f32::from(v==self.side)));out.extend(self.board.iter().map(|&v|f32::from(v==-self.side)));}\n    fn num_actions(&self) -> usize {",
)
(ROOT / "src/mcts/hetero139_gravity.rs").write_text(
    g.replace("hetero138_gravity_rules", "hetero139_gravity_rules")
)
r = (ROOT / "src/mcts/hetero138_rapfi.rs").read_text()
# Insert a process CPU clock query via immutable locked Bridge.
pos = r.index("impl SharedEval")
pos = r.index("{", pos) + 1
r = (
    r[:pos]
    + """
    pub(super) fn cpu_ns(&self)->u64{
       let b=self.0.lock().unwrap();let mut clk:libc::clockid_t=0;
       assert_eq!(unsafe{libc::clock_getcpuclockid(b.child.id() as libc::pid_t,&mut clk)},0);
       let mut t=libc::timespec{tv_sec:0,tv_nsec:0};assert_eq!(unsafe{libc::clock_gettime(clk,&mut t)},0);
       t.tv_sec as u64*1_000_000_000+t.tv_nsec as u64
    }
"""
    + r[pos:]
)
(ROOT / "src/mcts/hetero139_rapfi.rs").write_text(r)
p = ROOT / "src/main.rs"
s = p.read_text()
a = """    if args.get(1).is_some_and(|a|a=="--hetero138"){mcts::hetero138::cli(&args[2..]);return;}"""
if a not in s:
    i = s.index('    if args.get(1).is_some_and(|a| a == "--hetero138")')
    s = (
        s[:i]
        + """    if args.get(1).is_some_and(|a|a=="--hetero139"){mcts::hetero139::cli(&args[2..]);return;}\n"""
        + s[i:]
    )
else:
    s = rep(
        s,
        a,
        """    if args.get(1).is_some_and(|a|a=="--hetero139"){mcts::hetero139::cli(&args[2..]);return;}\n"""
        + a,
    )
p.write_text(s)
