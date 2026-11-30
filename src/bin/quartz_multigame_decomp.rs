//! Opt-in research binary: actual native MctsEngine over an external rule/evaluator bridge.
//! No new search algorithm; cap, proof gate, and existing finite-vote lock isolated.
#![allow(dead_code, unused_imports, unused_variables)]
#![recursion_limit="256"]
#[path="../game.rs"] mod game;
#[path="../games/mod.rs"] mod games;
#[path="../mcts/mod.rs"] mod mcts;
#[path="../simd_utils.rs"] mod simd_utils;
#[path="../multigame_benchmark_proof.rs"] mod mcts_server;
#[cfg(test)]
#[path="../ablation_refresh.rs"] mod ablation_refresh;
use game::{GameState,Evaluator,EvalResult};
use mcts::{MctsConfig,MctsEngine};
use mcts::search::FixedIterations;
use serde::{Deserialize,Serialize};
use serde_json::{json,Value};
use std::{collections::HashMap,io::{self,Write},sync::{Arc,Mutex},time::Instant};

fn read()->Value { let mut s=String::new();assert!(io::stdin().read_line(&mut s).unwrap()>0,"bridge EOF");serde_json::from_str(&s).expect("JSON") }
fn emit(v:&Value){println!("{}",v);io::stdout().flush().unwrap();}
fn rpc(v:Value)->Value{emit(&v);let r=read();assert!(r.get("error").is_none(),"{r}");r}
#[derive(Debug,Clone,Deserialize)]
struct Info{id:u64,player:i8,legal:Vec<usize>,terminal:bool,value:f32}
type Cache=Arc<Mutex<HashMap<Vec<usize>,Info>>>;
#[derive(Clone)]
struct State{h:Vec<usize>,info:Info,cache:Cache,n:usize}
impl State{
 fn get(h:Vec<usize>,cache:Cache,n:usize)->Self{
   let old=cache.lock().unwrap().get(&h).cloned();
   let info=old.unwrap_or_else(||{
     let z:Info=serde_json::from_value(rpc(json!({"type":"state","h":h}))).unwrap();
     assert!(matches!(z.player,-1|1));assert!(z.value.is_finite()&&(-1.0..=1.0).contains(&z.value));
     assert_eq!(z.terminal,z.legal.is_empty());assert!(z.legal.iter().all(|&a|a<n));
     assert!(z.legal.windows(2).all(|a|a[0]<a[1]));
     cache.lock().unwrap().insert(h.clone(),z.clone());z
   });Self{h,info,cache,n}
 }
}
impl GameState for State{
 type Move=usize;type Undo=Self;
 fn initial()->Self{panic!("explicit game root required")}
 fn current_player(&self)->i8{self.info.player}
 fn legal_moves(&self)->Vec<usize>{self.info.legal.clone()}
 fn apply_move(&self,m:usize)->Self{assert!(self.info.legal.binary_search(&m).is_ok());let mut h=self.h.clone();h.push(m);let s=Self::get(h,self.cache.clone(),self.n);assert_eq!(s.current_player(),-self.current_player());s}
 fn apply_move_in_place(&mut self,m:usize)->Self{let old=self.clone();*self=self.apply_move(m);old}
 fn undo_move(&mut self,old:Self){*self=old}
 fn is_terminal(&self)->bool{self.info.terminal}
 fn outcome(&self)->f32{assert!(self.is_terminal());self.info.value}
 fn hash(&self)->u64{self.info.id}
 fn num_actions(&self)->usize{self.n}
 fn move_to_idx(&self,m:usize)->usize{m}
 fn idx_to_move(&self,m:usize)->Option<usize>{self.info.legal.binary_search(&m).ok().map(|_|m)}
 fn is_winning_move(&self,m:usize)->bool{let c=self.apply_move(m);c.is_terminal()&&c.outcome()==-1.0}
}
struct Eval;
impl Evaluator<State> for Eval{
 fn evaluate(&self,s:&State)->EvalResult<usize>{
   assert!(!s.is_terminal());let r=rpc(json!({"type":"eval","h":s.h,"legal":s.info.legal,"player":s.info.player}));
   let p:Vec<f32>=serde_json::from_value(r["prior"].clone()).unwrap();
   let v=r["value"].as_f64().unwrap() as f32;
   assert!(v.is_finite()&&(-1.0..=1.0).contains(&v));assert_eq!(p.len(),s.info.legal.len());
   assert!(p.iter().all(|x|x.is_finite()&&*x>=0.0));assert!((p.iter().sum::<f32>()-1.0).abs()<1e-4);
   EvalResult{policy:s.info.legal.iter().copied().zip(p).collect(),value:v}
 }
}
#[derive(Deserialize)]
struct Req{h:Vec<usize>,n:usize,cap:u32,lock:bool,proof:String,post:bool,seed:u64}
fn search(q:Req)->Value{
 let t=Instant::now();assert!(q.cap<=64);assert!(!q.lock||q.cap>0);
 let s=State::get(q.h.clone(),Arc::new(Mutex::new(HashMap::new())),q.n);assert!(!s.is_terminal());
 let pt=Instant::now();let mut receipt=Value::Null;let mut certified=None;let mut route="CAP";
 match q.proof.as_str(){
  "none"=>{},
  "generic"=>{
   if s.info.legal.len()==1{certified=Some(s.info.legal[0]);route="SOLE";}
   else if let Some(a)=s.info.legal.iter().copied().find(|&a|s.is_winning_move(a)){certified=Some(a);route="WIN1";}
  },
  "k47"=>{
   assert_eq!(q.n,49);
   let mut b=vec![0u8;49];
   for (i,&a) in q.h.iter().enumerate(){assert_eq!(b[a],0);b[a]=if i%2==q.h.len()%2{1}else{2};}
   receipt=mcts_server::combined(&b);
   if let Some(a)=receipt["cold"]["receipt"]["gate"].as_u64(){certified=Some(a as usize);route="GATE47";}
   else if let Some(a)=receipt["cert"].as_u64(){certified=Some(a as usize);route="PARTIAL47";}
  },
  _=>panic!("unknown proof")
 }
 let proof_ns=pt.elapsed().as_nanos() as u64;
 if let Some(a)=certified{
   assert!(s.info.legal.binary_search(&a).is_ok());
   return json!({"move":a,"original":a,"calls":0,"visits":0,"route":route,"proof":receipt,"proof_ns":proof_ns,"rust_wall_ns":t.elapsed().as_nanos() as u64});
 }
 let mut cfg=MctsConfig::evaluation(2.0);cfg.seed=Some(q.seed);cfg.root_forced_win=false;cfg.exact_terminal_value=false;cfg.fpu_reduction=0.;cfg.temperature=0.;cfg.dirichlet=None;cfg.gvoc=None;
 cfg.vl_mode=mcts::parallel::VlMode::Disabled;
 let e=MctsEngine::new(s.clone(),Arc::new(Eval),cfg);
 if q.cap==0 {route="PRIOR";}
 else {
   // Same cumulative visits and selection kernel for both arms. Only certificate test differs.
   for c in (8..=q.cap).step_by(8){
     e.run(&mut FixedIterations::new(c));
     if q.lock&&c<q.cap&&e.vote_certificate_quiescent(q.cap){route="VOTE_LOCK";break;}
   }
 }
 let r=e.four_axis_snapshot();let visits=r["root_n"].as_u64().unwrap();assert!(visits<=q.cap as u64);
 let original=if q.cap==0{
   r["candidates"].as_array().unwrap()[0][0].as_u64().unwrap() as usize
 }else{e.best_move().unwrap()};
 let mut a=original;
 if q.post&&q.proof=="k47" {
   let edges=r["edges"].as_array().unwrap();
   let votes=r["candidates"].as_array().unwrap().iter().map(|c|{
    let m=c[0].as_u64().unwrap();let n=edges.iter().find(|x|x["move"]==m).map(|x|x["n"].as_u64().unwrap()).unwrap_or(0);
    (m as u16,n as u32)
   }).collect::<Vec<_>>();
   a=mcts_server::replace(original as u16,&votes,&receipt["bounds"]) as usize;
 }
 assert!(s.info.legal.binary_search(&a).is_ok());let calls=e.evaluator_call_count();
 assert!(calls<=visits+1);
 json!({"move":a,"original":original,"calls":calls,"visits":visits,"route":route,"proof":receipt,"proof_ns":proof_ns,"rust_wall_ns":t.elapsed().as_nanos() as u64,"root":r})
}
fn main(){loop{let v=read();if v["cmd"]=="quit"{break}assert_eq!(v["cmd"],"search");let q:Req=serde_json::from_value(v).unwrap();let mut r=search(q);r["type"]=json!("result");emit(&r);}}
