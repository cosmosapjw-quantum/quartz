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
#[serde(deny_unknown_fields)]
struct Resident100Req {
    delta:f64,guard:bool,#[serde(default)]audit:bool,
    #[serde(default="resident_mask100")]mask:u8,
    #[serde(default)]cell_deltas:Option<[f64;4]>,
    #[serde(default)]guard_delta:Option<f64>,
    #[serde(default)]completion102:Option<String>,
}
fn resident_mask100()->u8{15}
impl Resident100Req {
    fn valid(&self)->bool{matches!(self.completion102.as_deref(),None|Some("early"|"full"))&&self.delta.is_finite()&&(0.0..=1.0).contains(&self.delta)&&self.mask<=15&&self.guard_delta.is_none_or(|x|x.is_finite()&&(0.0..=1.0).contains(&x))&&self.cell_deltas.is_none_or(|x|x.iter().all(|d|d.is_finite()&&(0.0..=1.0).contains(d)))}
}
#[derive(Clone,Deserialize)]
#[serde(deny_unknown_fields)]
struct Paid109{feature:String,buy_mask:u8}
fn paid109_stats(root:&Value,b:usize,r:usize)->[(u64,f64);2]{
 [b,r].map(|m| root["edges"].as_array().unwrap().iter().find(|x|x["move"].as_u64()==Some(m as u64)).map(|x|(x["n"].as_u64().unwrap(),x["w"].as_f64().unwrap())).unwrap_or((0,0.)))
}
fn paid109_cell(old:[(u64,f64);2],legal:usize,feature:&str)->usize {
 let [(n,w),(k,v)]=old;
 let x=if n==0{0.}else{w/n as f64};let y=if k==0{0.}else{v/k as f64};
 let p=if n+k==0{0.5}else{n as f64/(n+k) as f64};
 let ent=-(if p>0.{p*p.ln()}else{0.})-(if p<1.{(1.-p)*(1.-p).ln()}else{0.});
 let q=usize::from(y>x);let vote=usize::from(n>=2*k);
 match feature{"global"=>0,"qsign"=>q,"vote"=>vote,"gap"=>usize::from(x-y>=0.25),"joint"=>q+2*vote,"legal"=>usize::from(legal<=16),"entropy"=>usize::from(ent>=0.5),_=>panic!("invalid feature")}
}
fn paid109_cert(old:[(u64,f64);2],d:f64,gd:f64)->(Option<usize>,&'static str){
 let [(n,w),(k,v)]=old;
 if (gd*w-2.)/(gd*n as f64+2.)-(gd*v+2.)/(gd*k as f64+2.)>1e-10{return (Some(0),"legacy_guard")}
 let ints=old.map(|(n,w)|{
  let f=|s:f64|{(if d==0.{(s-w)/2.}else if d==1.{s/(n+2) as f64}else{(d*w+(s-w))/(d*n as f64+2.)}).clamp(-1.,1.)};
  [f((w-1.)-1.),f((w+1.)+1.)]
 });
 if ints[0][0]>=ints[1][1]{(Some(0),"exact")}else if ints[1][0]>ints[0][1]{(Some(1),"exact")}else{(None,"uncertain")}
}
#[derive(Deserialize)]
struct Req{h:Vec<usize>,n:usize,cap:u32,lock:bool,proof:String,post:bool,seed:u64,#[serde(default)]target98:Option<String>,#[serde(default)]resident100:Option<Resident100Req>,#[serde(default)]cap107:bool,#[serde(default)]paid109:Option<Paid109>,#[serde(default)]seq110:Option<String>}
fn search(q:Req)->Value{
 let t=Instant::now();assert!(q.cap<=64);assert!(!q.lock||q.cap>0);
 let mode=q.target98.as_deref().unwrap_or("none");
 assert!(matches!(mode,"none"|"paired"|"direct"|"inc"|"pool"|"guard"|"broad"));
 assert!(mode=="none"||(q.cap==32&&q.lock&&q.proof=="generic"&&!q.post));
 assert!(!q.cap107||(q.resident100.as_ref().is_some_and(|z|matches!(z.completion102.as_deref(),Some("early"|"full")))&&matches!(q.cap,16|24|32)&&q.lock&&q.proof=="generic"&&!q.post&&mode=="none"),"invalid cap107 request");
 if let Some(z)=&q.resident100{assert!(z.valid()&&z.mask==15&&z.cell_deltas.is_none()&&mode=="none"&&(q.cap==32||q.cap107)&&q.lock&&q.proof=="generic"&&!q.post,"invalid resident100 request");}
 if let Some(p)=&q.paid109{assert!(q.cap107&&p.buy_mask<=15&&matches!(p.feature.as_str(),"global"|"qsign"|"vote"|"gap"|"joint"|"legal"|"entropy")&&q.resident100.as_ref().is_some_and(|z|z.guard&&z.guard_delta==Some(1.)&&z.completion102.as_deref()==Some("early")),"invalid paid109 request");}
 if let Some(m)=&q.seq110{assert!(q.paid109.is_none()&&q.cap107&&matches!(m.as_str(),"SAFE"|"PAIR1"|"B1"|"R1"|"Q0"|"KG1"|"KG2"|"KG3")&&q.resident100.as_ref().is_some_and(|z|z.guard&&z.guard_delta==Some(1.)&&z.completion102.as_deref()==Some("early")),"invalid seq110 request");}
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
 let e=MctsEngine::new(s.clone(),Arc::new(Eval),cfg.clone());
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
 let base_calls=e.evaluator_call_count();assert!(base_calls<=visits+1);
 let mut extra=0u64;let mut target=Value::Null;let mut resident=Value::Null;let mut resident100=Value::Null;let mut paid109=Value::Null;let mut seq110=Value::Null;
 if mode!="none"||q.resident100.is_some(){
   let b=a;let cs=r["candidates"].as_array().unwrap();let es=r["edges"].as_array().unwrap();
   let votes=|m:usize|es.iter().find(|x|x["move"].as_u64()==Some(m as u64)).map(|x|x["n"].as_u64().unwrap()).unwrap_or(0);
   let rival=cs.iter().filter(|c|c[0].as_u64()!=Some(b as u64)).max_by(|x,y|{
     let a=x[0].as_u64().unwrap() as usize;let b=y[0].as_u64().unwrap() as usize;
     votes(a).cmp(&votes(b)).then(x[1].as_f64().unwrap().total_cmp(&y[1].as_f64().unwrap())).then(b.cmp(&a))
   }).map(|c|c[0].as_u64().unwrap() as usize);
   if let Some(c)=rival{
     let mut vals=Vec::new();let mut children=Vec::new();
     if let Some(z)=&q.resident100{
         let mut buy=true;
         if let Some(p)=&q.paid109{
           let started=Instant::now();
           let old=paid109_stats(&r,b,c);
           let cell=paid109_cell(old,s.info.legal.len(),&p.feature);
           let (certificate,reason)=paid109_cert(old,z.delta,z.guard_delta.unwrap_or(z.delta));
           buy=certificate.is_none()&&(p.buy_mask&(1<<cell)!=0);
           if let Some(i)=certificate{a=[b,c][i];}
           paid109=json!({"old":old,"incumbent":b,"rival":c,"cell":cell,"feature":p.feature,"mask":p.buy_mask,"certificate":certificate,"reason":reason,"buy":buy,"controller_ns":started.elapsed().as_nanos() as u64});
         }
         if let Some(m)=&q.seq110{
           seq110=e.resident_pair110(b,c,z.delta,m,z.audit);
           a=seq110["chosen"].as_u64().unwrap() as usize;extra=seq110["extra"].as_u64().unwrap();
         }else if buy{
           resident100=e.resident_pair102(b,c,z.delta,z.guard_delta,z.guard,z.audit,[[-1.,1.];2],false,z.completion102.as_deref());
           a=resident100["chosen"].as_u64().unwrap() as usize;extra=resident100["extra"].as_u64().unwrap();
         }
     }else if matches!(mode,"inc"|"pool"|"guard"|"broad"){
         let k=match mode{"inc"=>1,"pool"=>2,"guard"=>3,_=>4};
         resident=e.resident_pair99(b,c,k,[[-1.,1.];2],false);
         a=resident["chosen"].as_u64().unwrap() as usize;
         extra=resident["extra"].as_u64().unwrap();
     }else if mode=="direct"{a=c;}else{
       for m in [b,c]{
         let ch=s.apply_move(m);
         if ch.is_terminal(){
           let v=-(ch.outcome() as f64);vals.push(v);children.push(json!({"move":m,"value":v,"calls":0,"visits":0,"terminal":true}));continue;
         }
         let ce=MctsEngine::new(ch,Arc::new(Eval),cfg.clone());
         ce.run(&mut FixedIterations::new(2));
         let snap=ce.four_axis_snapshot();let n=snap["root_n"].as_u64().unwrap();
         assert!(n>0&&n<=2);
         let v=-snap["edges"].as_array().unwrap().iter().map(|x|x["w"].as_f64().unwrap()).sum::<f64>()/n as f64;
         let calls=ce.evaluator_call_count();assert!(calls<=n+1&&v.is_finite());
         vals.push(v);extra+=calls;children.push(json!({"move":m,"value":v,"calls":calls,"visits":n,"terminal":false,"root":snap}));
       }
       if vals[1]>vals[0]{a=c;}
     }
     assert!(extra<=6);
     if resident.is_null()&&resident100.is_null()&&seq110.is_null(){target=json!({"mode":mode,"incumbent":b,"rival":c,"extra":extra,"base_calls":base_calls,"values":vals,"children":children,"switched":a!=b});}
   }
 }
 assert!(s.info.legal.binary_search(&a).is_ok());let calls=base_calls+extra;
 let mut out=json!({"move":a,"original":original,"calls":calls,"visits":visits,"route":route,"proof":receipt,"proof_ns":proof_ns,"rust_wall_ns":t.elapsed().as_nanos() as u64,"root":r});
 if !target.is_null(){out["target98"]=target;}
 if !resident.is_null(){out["resident99"]=resident;}
 if !resident100.is_null(){out["resident100"]=resident100;}
 if !paid109.is_null(){out["paid109"]=paid109;}
 if !seq110.is_null(){out["seq110"]=seq110;}
 out
}
fn main(){loop{let v=read();if v["cmd"]=="quit"{break}assert_eq!(v["cmd"],"search");let q:Req=serde_json::from_value(v).unwrap();let mut r=search(q);r["type"]=json!("result");emit(&r);}}
