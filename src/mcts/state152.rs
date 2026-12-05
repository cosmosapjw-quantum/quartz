//! Origin152: owned dormant structural memory over typed native states.
//! Reuses existing game rules, SmallNet and MCTS. No board-only state replacement.
use crate::game::{GameState, Evaluator};
use crate::games::{TicTacToe, Gomoku, Gomoku15, Go, Chess};
use crate::games::go::GoRuleset;
use crate::games::gomoku15::GomokuVariant;
use super::memory152;
use super::memory152::memory153;
use super::memory152::memory153::memory154;
use super::memory152::memory153::memory155;
use serde_json::{json, Value};
use std::{collections::HashMap, io::{self, BufRead, Write}, sync::Arc,
    time::Instant};
#[path="hetero139_gravity.rs"] mod gravity;
#[path="hetero139_hex.rs"] mod hex;
#[path="hetero139_nn.rs"] mod nn;
use gravity::Gravity;
use hex::Hex;

const SCHEMA: &str = "quartz_state152_v1";
pub(crate) const LANES: &[&str] = &["tictactoe","gomoku7","gomoku9","gomoku15_free",
 "gomoku15_std","gomoku15_omok","gomoku15_renju","gomoku15_caro","rapfi15",
 "chess","chess960","go5_cn","go9_cn","go9_jp","go9_kr","go13_cn","go13_jp",
 "go13_kr","go19_cn","go19_jp","go19_kr","gravity_connect4","hex5"];

fn cpu_ns() -> u64 {
    let mut t = libc::timespec { tv_sec:0, tv_nsec:0 };
    let ok = unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut t) };
    assert_eq!(ok,0,"CLOCK_PROCESS_CPUTIME_ID unavailable");
    (t.tv_sec as u64)*1_000_000_000 + t.tv_nsec as u64
}
fn process_memory()->(u64,u64){
    let s=std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let val=|key:&str|s.lines().find(|l|l.starts_with(key)).and_then(|l|l.split_whitespace().nth(1))
        .and_then(|x|x.parse::<u64>().ok()).unwrap_or(0)*1024;
    (val("VmRSS:"),val("VmHWM:"))
}
fn digest(bytes: &[u8]) -> String {
    let mut h=0xcbf29ce484222325u64;
    for &b in bytes { h ^= b as u64; h=h.wrapping_mul(0x100000001b3); }
    format!("{h:016x}")
}
fn get_u64(v:&Value,k:&str) -> Result<u64,String> {
    v.get(k).and_then(Value::as_u64).ok_or_else(||format!("{k} must be an unsigned integer"))
}
fn plain_meta<G:GameState>(s:&G)->Value {
    json!({"board_record":s.board_state_record(),"board_record_kind":"GameState::board_state_record"})
}
fn plain_wire<G:GameState>(_:&G,m:G::Move)->String {format!("{m:?}")}

struct Session<G:GameState> {
    state:G, lane:String, config:Value, history:Vec<G::Move>, version:u64,
    memory:memory152::Memory152<G::Move>,
    memory153:memory153::Memory153<G::Move>,
    memory154:memory153::Memory153<G::Move>,
    memory155:memory153::Memory153<G::Move>, query_index155:u64,
    describe:fn(&G)->Value, wire:fn(&G,G::Move)->String,
}
trait StateApi: Send {
    fn inspect(&self,features:bool)->Value;
    fn step(&mut self,v:&Value)->Result<Value,String>;
    fn search(&mut self,v:&Value)->Result<Value,String>;
    fn lifecycle(&mut self,v:&Value)->Result<Value,String>;
    fn certify(&self,v:&Value)->Result<Value,String>;
}
impl<G:GameState> Session<G> where usize:From<G::Move> {
    fn descriptor(&self,m:G::Move)->Value {
        json!({"move_id":usize::from(m),"policy_idx":self.state.move_to_idx(m),
            "display":format!("{m:?}"),"wire":(self.wire)(&self.state,m)})
    }
    fn resolve(&self,token:&Value)->Result<G::Move,String> {
        if self.state.is_terminal(){return Err("TERMINAL_STATE: no further action is legal".into());}
        let moves=self.state.legal_moves();
        let found:Vec<_>=moves.into_iter().filter(|&m|{
            if let Some(id)=token.as_u64(){return usize::from(m) as u64==id;}
            if let Some(text)=token.as_str(){return format!("{m:?}")==text;}
            let Some(obj)=token.as_object() else{return false};
            if !["move_id","policy_idx","display","wire"].iter().any(|k|obj.contains_key(*k)){return false;}
            obj.get("move_id").map_or(true,|v|v.as_u64()==Some(usize::from(m) as u64))
            && obj.get("policy_idx").map_or(true,|v|v.as_u64()==Some(self.state.move_to_idx(m) as u64))
            && obj.get("display").map_or(true,|v|v.as_str()==Some(format!("{m:?}").as_str()))
            && obj.get("wire").map_or(true,|v|v.as_str()==Some((self.wire)(&self.state,m).as_str()))
        }).collect();
        match found.as_slice() {
            [m]=>Ok(*m),
            []=>Err(format!("ILLEGAL_ACTION: {token}")),
            _=>Err(format!("AMBIGUOUS_ACTION: {token}; {} typed matches",found.len()))
        }
    }
    fn apply(&mut self,t:&Value)->Result<(),String> {
        let m=self.resolve(t)?;
        let next=self.state.apply_move(m); // assign only after validation + complete transition
        self.state=next;self.history.push(m);self.version+=1;Ok(())
    }
    fn check_version(&self,v:&Value)->Result<(),String>{
        let expected=get_u64(v,"state_version")?;
        if expected!=self.version {Err(format!("STALE_STATE_VERSION: expected {}, got {expected}",self.version))}
        else {Ok(())}
    }
    fn receipt(&self,features:bool)->Value {
        let terminal=self.state.is_terminal();
        let cp=self.state.current_player();
        let oc=if terminal{Some(self.state.outcome())}else{None};
        let ids:Vec<usize>=self.history.iter().copied().map(usize::from).collect();
        let transcript=json!({"config":self.config,"typed_history":ids});
        let mut r=json!({"schema":SCHEMA,"lane":self.lane,"config":self.config,
          "state_version":self.version,"history":ids,"history_debug":self.history.iter().map(|m|format!("{m:?}")).collect::<Vec<_>>(),
          "history_digest":digest(&serde_json::to_vec(&transcript).unwrap()),
          "history_digest_kind":"fnv1a64_noncryptographic_transcript_index",
          "native_hash":format!("{:016x}",self.state.hash()),"tt_hash":format!("{:016x}",self.state.tt_hash()),
          "encoder_revision":self.state.eval_encoder_revision(),"n_actions":self.state.num_actions(),"terminal":terminal,
          "current_player":cp,"outcome_current":oc,"outcome_first":oc.map(|x|x*f32::from(cp)),
          "player_plus_one":if self.lane.starts_with("chess"){"white"}else{"black_or_X"},
          "outcome_black":oc.map(|x|x*f32::from(cp)*if self.lane.starts_with("chess"){-1.0}else{1.0}),
          "outcome_provenance":"native_GameState_rules_not_external_adjudication",
          "legal":if terminal{Vec::new()}else{self.state.legal_moves().into_iter().map(|m|self.descriptor(m)).collect()},
          "metadata":(self.describe)(&self.state),"evaluator_calls":0});
        if features {
            let planes=self.state.encode_planes();
            let bytes:Vec<u8>=planes.iter().flat_map(|x|x.to_le_bytes()).collect();
            r["raw_planes"]=json!(planes);r["x256"]=json!(nn::features(&self.state));
            r["feature_digest"]=json!(digest(&bytes));
        }
        r
    }
}
fn prove<G:GameState>(s:&G,depth:u32,left:&mut u64,used:&mut u64)->Option<f32>{
    if s.is_terminal(){return Some(s.outcome());}
    if depth==0 || *left==0 {return None}
    *left-=1;*used+=1;
    let legal=s.legal_moves();
    if legal.is_empty(){return None;}
    let mut best=-1f32;let mut all=true;
    for m in legal {
        let n=s.apply_move(m);
        let v=prove(&n,depth-1,left,used).map(|v|v*f32::from(n.current_player()*s.current_player()));
        match v {Some(v)=>{best=best.max(v);if best==1.0{return Some(1.0)}},None=>all=false}
    }
    if all{Some(best)}else{None}
}
impl<G:GameState> StateApi for Session<G> where usize:From<G::Move> {
    fn inspect(&self,features:bool)->Value {self.receipt(features)}
    fn step(&mut self,v:&Value)->Result<Value,String>{
        self.check_version(v)?;
        let token=v.get("action").or_else(||v.get("move_id")).ok_or("move_id or typed action required")?;
        self.apply(token)?;
        Ok(self.receipt(v["include_features"].as_bool().unwrap_or(false)))
    }
    fn certify(&self,v:&Value)->Result<Value,String>{
        self.check_version(v)?;
        let depth=v.get("max_depth").and_then(Value::as_u64).unwrap_or(1);
        let cap=v.get("node_cap").and_then(Value::as_u64).unwrap_or(10000);
        if depth>4 || cap>1_000_000 {return Err("proof bounds exceed max_depth4/node_cap1000000".into());}
        let mut left=cap;let mut nodes=0u64;
        let legal=if self.state.is_terminal(){vec![]}else{self.state.legal_moves()};
        let next:Vec<G>=legal.iter().map(|&m|self.state.apply_move(m)).collect();
        // Read every immediate terminal before spending the bounded deeper proof budget.
        let mut child:Vec<Option<f32>>=next.iter().map(|n|if n.is_terminal(){Some(n.outcome()*f32::from(n.current_player()*self.state.current_player()))}else{None}).collect();
        for(i,n)in next.iter().enumerate(){
            if child[i].is_none() && depth>1 {
                child[i]=prove(n,depth as u32-1,&mut left,&mut nodes)
                    .map(|x|x*f32::from(n.current_player()*self.state.current_player()));
            }
        }
        let value=if self.state.is_terminal(){Some(self.state.outcome())}
            else if child.iter().any(|x|*x==Some(1.0)){Some(1.0)}
            else if !child.is_empty() && child.iter().all(Option::is_some){
                child.iter().flatten().copied().reduce(f32::max)
            } else {None};
        let support:Vec<bool>=child.iter().map(|x|value.is_some() && *x==value).collect();
        let old_diff:Vec<_>=next.iter().enumerate().filter(|(_,n)|n.is_terminal() && n.outcome()!=0.0
            && n.outcome()*f32::from(n.current_player()*self.state.current_player())<0.0)
            .map(|(i,_)|self.descriptor(legal[i])).collect();
        let mut r=self.receipt(v["include_features"].as_bool().unwrap_or(false));
        r["proof"]=json!({"method":"bounded_native_minimax","value_exact":value,"child_exact":child,
            "support":support,"max_depth":depth,"node_cap":cap,"nodes":nodes,
            "complete":value.is_some(),"all_children_known":child.iter().all(Option::is_some),
            "budget_exhausted":left==0,"legacy_default_false_winning_moves":old_diff,
            "value_perspective":"current_player_at_queried_state",
            "child_value_perspective":"current_player_at_queried_state",
            "native_rules_only":true,"evaluator_calls":0});
        Ok(r)
    }
    fn search(&mut self,v:&Value)->Result<Value,String>{
        self.check_version(v)?;
        let t=Instant::now();let c=cpu_ns();
        let arm=v.get("arm").and_then(Value::as_str).unwrap_or("baseline");
        let mode155=memory155::Mode155::parse(arm);
        let request155=mode155.map(|m|memory155::request155(v,m)).transpose()?;
        let next155=mode155.map(|_|self.query_index155.checked_add(1).ok_or("controller query index overflow155")).transpose()?;
        let mode154=memory154::Mode154::parse(arm);
        let request154=mode154.map(|m|memory154::Request154::parse(v,m)).transpose()?;
        let mode153=memory153::Mode153::parse(arm);
        let mode=if mode153.is_none() && mode154.is_none() && mode155.is_none(){Some(memory152::Mode::parse(arm)?)}else{None};
        let semantics=if let Some(new)=mode155{new.semantics()}else if let Some(new)=mode154{new.semantics()}else if let Some(new)=mode153{new.semantics()}else{match mode.unwrap(){
            memory152::Mode::Baseline=>"baseline_PUCT152_history_exact",
            memory152::Mode::StoreOnly=>"store_only152_capture_no_retrieve",
            memory152::Mode::Stm=>"stm152_eager_structural",
            memory152::Mode::Adaptive=>"adaptive152_eager_structural"}};
        if self.state.is_terminal(){
            let mut r=self.receipt(false);
            r["search"]=json!({"arm":arm,"arm_semantics":semantics,"chosen":null,"policy":[],
                "n_actions":self.state.num_actions(),"root_value":self.state.outcome(),
                "value_target_type":"native_terminal_exact","policy_target_type":"terminal_none",
                "fallback_type":"terminal_none","evaluator_calls":0,"root_evaluator_calls":0,
                "revalidation_forwards":0,"work_tokens_used":0,"root_visits":0,"root_visits_delta":0,
                "iterations":0,"requested_iters":v["iters"],"certificate":null,
                "root_certificate_checked":false,"root_certificate_probes":0,
                "model_load_policy":"skipped_terminal","model_load_cpu_ns":0,"model_load_wall_ns":0,
                "memory":{"initial_live_visits":0,"initial_live_w":0,"initial_live_m2":0,
                    "stale_evaluator_hits":0,"epoch_forks":0,"revalidated_nodes":0},
                "process_cpu_ns":cpu_ns()-c,"wall_ns":t.elapsed().as_nanos() as u64,
                "stop_reason":"native_terminal"});
            if let Some(new)=mode153{
                let cap=get_u64(v,"iters")?;
                if cap==0||cap>4096{return Err("B153 must be1..4096".into())}
                let search=&mut r["search"];
                search["physical_budget_used"]=json!(0);
                search["iteration_evaluator_calls"]=json!(0);
                search["physical_cap"]=json!(new.physical_cap(cap as u32));
                search["logical_limit"]=json!(new.logical_limit(cap as u32));
                search["memory"]["historical_visits_imported"]=json!(0);
                search["memory"]["promotions"]=json!(0);
                search["memory"]["source_arena_alive_after_drop"]=json!(false);
            }
            if let Some(req)=request154.or(request155){
                let search=&mut r["search"];
                for(k,value)in memory154::terminal_budget(req).as_object().unwrap(){search[k]=value.clone();}
                search["physical_budget_used"]=json!(0);search["iteration_evaluator_calls"]=json!(0);
                search["physical_cap"]=json!(req.physical_cap);search["logical_limit"]=json!(req.logical_limit);
                search["memory"]["historical_visits_imported"]=json!(0);search["memory"]["promotions"]=json!(0);
                search["memory"]["memory_admit"]=json!(req.memory_admit);
                search["memory"]["source_arena_alive_after_drop"]=json!(false);
                if req.include_root_action_scores{
                    search["root_action_scores"]=json!([]);
                    add_score_metadata154(search,0,0);
                }
            }
            if let Some(new)=mode155{
                r["search"]["controller155"]=memory155::empty_receipt155(new,self.query_index155,next155.unwrap(),true);
                r["search"]["memory_admit"]=Value::Null;
                r["search"]["memory"]["memory_admit"]=Value::Null;
                self.query_index155=next155.unwrap();
            }
            return Ok(r)
        }
        let cap=get_u64(v,"iters")?;
        if cap==0||cap>4096{return Err("iters must be1..4096 current work tokens".into())}
        let seed=v.get("seed").and_then(Value::as_u64).unwrap_or(if mode155.is_some(){155}else if mode154.is_some(){154}else if mode153.is_some(){153}else{152});
        let model=v.get("model_path").and_then(Value::as_str).ok_or("model_path required")?;
        let mt=Instant::now();let mc=cpu_ns();
        let bytes:Arc<[u8]>=std::fs::read(model).map_err(|e|format!("model read: {e}"))?.into();
        if bytes.len()<20||&bytes[..8]!=b"QZ139MLP"{return Err("invalid QZ139MLP header".into())}
        if mode155.is_some(){memory155::validate_model155(&bytes,self.state.num_actions())?;}
        let net=nn::SmallNet::from_bytes(&bytes,self.state.num_actions());
        let model_cpu=cpu_ns()-mc;let model_wall=mt.elapsed().as_nanos() as u64;
        let eval:Arc<dyn Evaluator<G>>=Arc::new(net);
        let mut extra154=None;
        let mut extra155=None;
        let q=if let Some(mut req)=request155{
            let origin:Arc<[u8]>=serde_json::to_vec(&self.config).map_err(|e|e.to_string())?.into();
            let (admit,receipt)=memory155::decide155(mode155.unwrap(),&self.state,&self.history,
                bytes.as_ref(),origin.as_ref(),&self.memory155,req,v,self.query_index155,next155.unwrap())?;
            req.memory_admit=admit;
            let result=memory154::search154(&self.state,&self.history,eval,bytes.clone(),origin,
                seed,req,&mut self.memory155,c)?;
            extra154=Some((result.budget,result.root_action_scores));extra155=Some(receipt);
            result.common
        }else if let Some(req)=request154{
            let origin:Arc<[u8]>=serde_json::to_vec(&self.config).map_err(|e|e.to_string())?.into();
            let result=memory154::search154(&self.state,&self.history,eval,bytes.clone(),origin,
                seed,req,&mut self.memory154,c)?;
            extra154=Some((result.budget,result.root_action_scores));
            result.common
        }else if let Some(new)=mode153{
            let origin:Arc<[u8]>=serde_json::to_vec(&self.config).map_err(|e|e.to_string())?.into();
            memory153::search153(&self.state,&self.history,eval,bytes.clone(),origin,
                seed,cap as u32,new,&mut self.memory153)?
        }else{
            memory152::search152(&self.state,&self.history,eval,bytes.clone(),
                seed,cap as u32,mode.unwrap(),&mut self.memory)?
        };
        let policy:Vec<_>=q.policy.iter().map(|&(m,p,n)|json!({"move_id":usize::from(m),
            "policy_idx":self.state.move_to_idx(m),"prob":p,"visits":n})).collect();
        let root_policy:Vec<_>=q.root_eval.iter().map(|&(m,p)|json!({"move_id":usize::from(m),
            "policy_idx":self.state.move_to_idx(m),"prob":p})).collect();
        let mut r=self.receipt(false);
        let mut m=q.memory;let(rss,peak)=process_memory();m["rss_bytes"]=json!(rss);m["peak_rss_bytes"]=json!(peak);
        r["search"]=json!({"arm":arm,"arm_semantics":semantics,
            "chosen":q.chosen.map(|m|self.descriptor(m)),"policy":policy,"n_actions":self.state.num_actions(),
            "policy_target_type":if q.fallback_type=="none"{"fresh_visits"}else{"validated_current_epoch_prior"},
            "fallback_type":q.fallback_type,"root_value":q.root_value,"value_target_type":q.value_target_type,
            "root_value_perspective":"current_player_at_queried_state",
            "root_evaluation":{"value":q.root_nn_value,"policy":root_policy,"source":q.root_eval_source},
            "evaluator_calls":q.evaluator_calls,"root_evaluator_calls":q.root_evaluator_calls,
            "iteration_evaluator_calls":q.evaluator_calls-q.root_evaluator_calls-q.revalidation_forwards,
            "revalidation_forwards":q.revalidation_forwards,"work_tokens_used":q.iterations as u64+q.revalidation_forwards,
            "iterations":q.iterations,"requested_iters":cap,"root_visits":q.root_visits,
            "root_visits_delta":q.root_visits,"seed":seed,"certificate":null,
            "root_certificate_checked":false,"root_certificate_probes":0,"memory":m,
            "model_path":model,"model_bytes":bytes.len(),"model_digest":digest(&bytes),
            "model_digest_kind":"fnv1a64_noncryptographic_bytes_index",
            "model_compatibility":"exact_full_bytes_and_encoder_architecture_contract",
            "encoder_revision":self.state.eval_encoder_revision(),
            "evaluator_contract":"QZ139MLP_D256_H32_signedfeatures139_aliasmass_cpu_f32",
            "model_load_policy":"per_search_exact_bytes","model_load_cpu_ns":model_cpu,"model_load_wall_ns":model_wall,
            "config":{"c_puct":2.0,"n_threads":1,"vl_mode":"off","tt_enabled":true,"history_identity":"exact_interned_typed_path",
                "meta_flags":0,"root_forced_win":true,"historical_NN7_A1_identity":false},
            "process_cpu_ns":cpu_ns()-c,"wall_ns":t.elapsed().as_nanos() as u64,"stop_reason":"work_token_cap"});
        if mode153.is_some() || mode154.is_some() || mode155.is_some(){
            let search=&mut r["search"];
            search["physical_budget_used"]=json!(q.evaluator_calls);
            search["physical_cap"]=search["memory"]["physical_cap"].clone();
            search["logical_limit"]=search["memory"]["logical_limit"].clone();
            search["stop_reason"]=search["memory"]["stop_reason"].clone();
            search["work_tokens_used"]=json!(q.iterations);
        }
        if let Some((budget,scores))=extra154{
            let search=&mut r["search"];
            for(k,value)in budget.as_object().unwrap(){search[k]=value.clone();}
            if let Some(rows)=scores{
                let visited=rows.iter().filter(|e|e.visits>0).count();
                let count=rows.len();
                search["root_action_scores"]=json!(rows.iter().map(|e|json!({
                    "move_id":usize::from(e.mv),"policy_idx":self.state.move_to_idx(e.mv),
                    "visits":e.visits,"q":e.q,"materialized":e.materialized,
                    "q_source":if e.visits>0{"fresh_edge_w_over_n"}else{"unvisited"}})).collect::<Vec<_>>());
                add_score_metadata154(search,count,visited);
            }
        }
        if let Some(receipt)=extra155{
            r["search"]["controller155"]=receipt;
            self.query_index155=next155.unwrap();
        }
        Ok(r)
    }
    fn lifecycle(&mut self,v:&Value)->Result<Value,String>{
        self.check_version(v)?;
        if self.state.is_terminal(){return Err("lifecycle needs nonterminal state".into())}
        let model=v["model_path"].as_str().ok_or("model_path required")?;
        let bytes:Arc<[u8]>=std::fs::read(model).map_err(|e|e.to_string())?.into();
        let eval:Arc<dyn Evaluator<G>>=Arc::new(nn::SmallNet::from_bytes(&bytes,self.state.num_actions()));
        let cap=|k:&str,default:u32|->Result<u32,String>{
            let x=v.get(k).and_then(Value::as_u64).unwrap_or(default as u64);
            if x==0||x>512{Err(format!("{k} must be1..512"))}else{Ok(x as u32)}
        };
        let variant153=v["variant153"].as_bool().unwrap_or(false)
            ||v["arm"].as_str().and_then(memory153::Mode153::parse).is_some();
        let z=if variant153{
            let origin:Arc<[u8]>=serde_json::to_vec(&self.config).map_err(|e|e.to_string())?.into();
            memory153::lifecycle153(&self.state,&self.history,eval,bytes,origin,
                v["seed"].as_u64().unwrap_or(153),cap("prefix_iters",64)?,cap("dormant_iters",8)?,cap("wake_iters",64)?)?
        }else{
            memory152::lifecycle152(&self.state,&self.history,eval,bytes,
                v["seed"].as_u64().unwrap_or(152),cap("prefix_iters",64)?,cap("dormant_iters",8)?,cap("wake_iters",64)?)?
        };
        let mut r=self.receipt(false);r["lifecycle"]=z;Ok(r)
    }
}
fn add_score_metadata154(search:&mut Value,count:usize,visited:usize){
    search["root_action_scores_perspective"]=json!("current_player_at_queried_state");
    search["root_action_scores_precision"]=json!("f64_sum_over_integer_visits");
    search["root_action_scores_source"]=json!("fresh_native_root_edge_statistics");
    search["root_action_scores_unvisited_imputation"]=json!("none_native");
    search["root_action_scores_legal_count"]=json!(count);
    search["root_action_scores_visited_count"]=json!(visited);
}
fn boxed<G:GameState>(lane:&str,state:G,config:Value,v:&Value,
    describe:fn(&G)->Value,wire:fn(&G,G::Move)->String)->Result<Box<dyn StateApi>,String>
where usize:From<G::Move>{
    let mut s=Session{state,lane:lane.into(),config,history:vec![],version:0,describe,wire,
        memory:memory152::Memory152::new(memory152::Limits::parse(&v["memory_limits"])?),
        memory153:memory153::Memory153::new(memory152::Limits::parse(&v["memory_limits"])?),
        memory154:memory153::Memory153::new(memory152::Limits::parse(&v["memory_limits"])?),
        memory155:memory153::Memory153::new(memory152::Limits::parse(&v["memory_limits"])?),query_index155:0 };
    if let Some(history)=v.get("history"){
        let history=history.as_array().ok_or("history must be array")?;
        if history.len()>4096{return Err("history exceeds4096moves".into());}
        for (i,m) in history.iter().enumerate(){s.apply(m).map_err(|e|format!("history ply{i}: {e}"))?;}
    }
    Ok(Box::new(s))
}
fn new_session(v:&Value)->Result<Box<dyn StateApi>,String>{
    let lane=v.get("lane").and_then(Value::as_str).ok_or("lane required")?;
    if !LANES.contains(&lane){return Err(format!("unknown lane {lane}"));}
    let initial=v.get("initial_options").cloned().unwrap_or(json!({}));
    let mut cfg=json!({"lane":lane,"origin":"native_initial","initial_options":initial});
    match lane {
      "tictactoe"=>boxed(lane,TicTacToe::initial(),cfg,v,plain_meta,plain_wire),
      "gomoku7"=>{cfg["win_length"]=json!(4);boxed(lane,Gomoku::new_with_win(7,4),cfg,v,plain_meta,plain_wire)},
      "gomoku9"=>{cfg["win_length"]=json!(5);boxed(lane,Gomoku::new(9),cfg,v,plain_meta,plain_wire)},
      "gravity_connect4"=>{cfg["geometry"]=json!([7,6]);boxed(lane,Gravity::initial(),cfg,v,plain_meta,plain_wire)},
      "hex5"=>{cfg["size"]=json!(5);cfg["swap"]=json!(false);boxed(lane,Hex::initial(),cfg,v,plain_meta,plain_wire)},
      "chess"|"chess960"=>{
        let index=initial.get("chess960_index").and_then(Value::as_u64).unwrap_or(137);
        if index>959{return Err("chess960_index exceeds959".into());}
        let state=if let Some(fen)=initial.get("fen").and_then(Value::as_str){
            cfg["origin"]=json!("explicit_FEN_snapshot_history_starts_here");
            Chess::from_fen(fen).map_err(str::to_owned)?
        } else if lane=="chess960"{Chess::from_960(index as u16)}else{Chess::standard()};
        cfg["chess960_index"]=if lane=="chess960"{json!(index)}else{Value::Null};
        boxed(lane,state,cfg,v,|s|json!({"fen":s.to_fen(),"history_hashes":s.history_hashes(),"scoring":"native_chess_terminal"}),
            |s,m|s.state151_wire_move(m))
      },
      n if n.starts_with("go") && !n.starts_with("gomoku")=>{
        let (sz,rule)=n[2..].split_once('_').ok_or("Go lane requires rules")?;
        let size=sz.parse::<usize>().map_err(|_|"invalid Go size")?;
        let rules=match rule{"cn"=>GoRuleset::Chinese,"jp"=>GoRuleset::Japanese,"kr"=>GoRuleset::Korean,_=>return Err("unknown Go rules".into())};
        let komi=initial.get("komi").and_then(Value::as_f64).unwrap_or(7.5);
        if !komi.is_finite() || komi.abs()>1000.0{return Err("invalid komi".into());}
        cfg["size"]=json!(size);cfg["komi"]=json!(komi);cfg["rules"]=json!(rule);
        boxed(lane,Go::new_with_rules(size,komi as f32,rules),cfg,v,|s|s.state151_metadata(),plain_wire)
      },
      _=>{
        let variant=match lane{"gomoku15_free"|"rapfi15"=>GomokuVariant::Freestyle,
          "gomoku15_std"=>GomokuVariant::Standard,"gomoku15_omok"=>GomokuVariant::Omok,
          "gomoku15_renju"=>GomokuVariant::Renju,"gomoku15_caro"=>GomokuVariant::Caro,
          _=>return Err("unsupported lane".into())};
        cfg["rule"]=json!(format!("{variant:?}"));cfg["size"]=json!(15);
        boxed(lane,Gomoku15::new(variant),cfg,v,plain_meta,plain_wire)
      }
    }
}
struct Server { sessions:HashMap<u64,Box<dyn StateApi>>, next:u64 }
impl Server {
    fn new()->Self{Self{sessions:HashMap::new(),next:1}}
    fn request(&mut self,v:&Value)->Result<Value,String>{
        let cmd=v.get("cmd").and_then(Value::as_str).ok_or("cmd required")?;
        if cmd=="capabilities"{return Ok(json!({"schema":SCHEMA,"lanes":LANES,
            "commands":["open","inspect","step","search","certify","close","lifecycle"],"typed_move_id":"native packed integer",
            "cpu_clock":"CLOCK_PROCESS_CPUTIME_ID","model_format":"QZ139MLP_D256_H32",
            "explicit_research_arms":["fresh153","lazy153","physical153","reinvest153",
                "cpu_fresh154","cpu_memory154","cpu_gate154","cpu_fresh155","cpu_memory155",
                "cpu_gate155","cpu_blind155","cpu_gate_bypass155","cpu_gate_memory155"]}));}
        if cmd=="open"{
            let session=new_session(v)?;let id=self.next;self.next+=1;
            let mut r=session.inspect(v["include_features"].as_bool().unwrap_or(false));
            self.sessions.insert(id,session);r["session_id"]=json!(id);return Ok(r)
        }
        let id=get_u64(v,"session_id")?;
        if cmd=="close"{
            if self.sessions.remove(&id).is_none(){return Err("unknown session_id".into());}
            return Ok(json!({"schema":SCHEMA,"session_id":id,"closed":true,"evaluator_calls":0}))
        }
        let s=self.sessions.get_mut(&id).ok_or("unknown session_id")?;
        let mut r=match cmd {
            "inspect"=>s.inspect(v["include_features"].as_bool().unwrap_or(false)),
            "step"=>s.step(v)?,"search"=>s.search(v)?,"certify"=>s.certify(v)?,"lifecycle"=>s.lifecycle(v)?,
            _=>return Err(format!("unknown command {cmd}"))
        };
        r["session_id"]=json!(id);Ok(r)
    }
}
pub(crate) fn serve(){
    let stdin=io::stdin();let mut out=io::stdout().lock();let mut server=Server::new();
    for line in stdin.lock().lines(){
        let line=match line{Ok(x)=>x,Err(_)=>break};
        let t=Instant::now();let c=cpu_ns();
        let call=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||{
            let v:Value=serde_json::from_str(&line).map_err(|e|format!("JSON: {e}"))?;
            server.request(&v)
        }));
        let mut r=match call {
            Ok(Ok(mut r))=>{r["ok"]=json!(true);r},
            Ok(Err(e))=>json!({"ok":false,"schema":SCHEMA,"error":e}),
            Err(_)=>json!({"ok":false,"schema":SCHEMA,"error":"native request panic; see stderr"})
        };
        r["operation_process_cpu_ns"]=json!(cpu_ns()-c);
        r["operation_wall_ns"]=json!(t.elapsed().as_nanos() as u64);
        r["cpu_clock"]=json!("CLOCK_PROCESS_CPUTIME_ID");
        if writeln!(out,"{r}").and_then(|_|out.flush()).is_err(){break;}
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::mcts::meta::CertKind;
    #[test]
    fn losing_second_pass_is_not_win() {
        let mut s=Go::new_with_rules(9,7.5,GoRuleset::Chinese);
        let h=[40,39,48,74,30,65,38,54,67,4,24,41,50,43,61,66,76,13,11,56,58,12,20,69,25,36,46,2,22,0,14,78,70,10,45,52,60,15,5,27,28,9,21,51,33,16,7,32,42,26,35,81];
        for m in h {assert!(s.legal_moves().contains(&m));s=s.apply_move(m);}
        assert_eq!(s.current_player(),1);
        let t=s.apply_move(81);assert!(t.is_terminal());
        assert_eq!(t.outcome()*f32::from(t.current_player()),-1.0);
        assert!(!s.is_winning_move(81),"losing Black second pass is not a Black win");
        assert!(!super::super::meta::is_safe_move(&s,81),"losing terminal is not safe");
        if let Some(c)=super::super::meta::tactical_certificate(&s,true){
            assert!(!(c.mv==81 && matches!(c.kind,CertKind::Win|CertKind::Win3|CertKind::Block)));
        }
    }
    #[test]
    fn typed_chess960_alias_survives() {
        let mut s=Server::new();
        let r=s.request(&json!({"cmd":"open","lane":"chess960","initial_options":{"fen":"4k3/8/8/8/8/8/8/5K1R w H - 0 1"}})).unwrap();
        let legal=r["legal"].as_array().unwrap();
        let aliases:Vec<_>=legal.iter().filter(|m|m["display"]=="f1g1").collect();
        assert_eq!(aliases.len(),2);assert_ne!(aliases[0]["move_id"],aliases[1]["move_id"]);
        assert_eq!(aliases[0]["policy_idx"],aliases[1]["policy_idx"]);assert_ne!(aliases[0]["wire"],aliases[1]["wire"]);
        assert!(s.request(&json!({"cmd":"step","session_id":r["session_id"],"state_version":0,"action":{"display":"f1g1"}})).is_err());
        assert_eq!(s.request(&json!({"cmd":"inspect","session_id":r["session_id"]})).unwrap()["history_digest"],r["history_digest"]);
    }
    #[test]
    fn typed_terminal_and_atomic_rejection() {
        let mut s=Server::new();
        let r=s.request(&json!({"cmd":"open","lane":"tictactoe","history":[0,3,1,4,2]})).unwrap();
        assert_eq!(r["terminal"],true);assert_eq!(r["outcome_black"],1.0);
        assert!(s.request(&json!({"cmd":"step","session_id":r["session_id"],"state_version":5,"move_id":6})).is_err());
        let q=s.request(&json!({"cmd":"search","session_id":r["session_id"],"state_version":5,"arm":"adaptive","iters":16})).unwrap();
        assert_eq!(q["search"]["evaluator_calls"],0);assert!(q["search"]["chosen"].is_null());
        assert_eq!(q["history_digest"],r["history_digest"]);
    }
    #[test]
    fn all_lanes_open_and_illegal_go_is_atomic() {
        let mut s=Server::new();
        for lane in LANES {let r=s.request(&json!({"cmd":"open","lane":lane,"include_features":true})).unwrap();assert!(!r["legal"].as_array().unwrap().is_empty());assert_eq!(r["x256"].as_array().unwrap().len(),256);}
        let r=s.request(&json!({"cmd":"open","lane":"go5_cn","history":[0]})).unwrap();
        assert!(s.request(&json!({"cmd":"step","session_id":r["session_id"],"state_version":1,"move_id":0})).is_err());
        let q=s.request(&json!({"cmd":"inspect","session_id":r["session_id"]})).unwrap();
        assert_eq!(r["history_digest"],q["history_digest"]);
    }
    #[test]
    fn c4_hex_terminal_replay() {
        for (lane,h) in [("gravity_connect4",vec![0,1,0,1,0,1,0]),("hex5",vec![0,1,5,2,10,3,15,4,20])] {
            let r=new_session(&json!({"lane":lane,"history":h})).unwrap().inspect(false);
            assert_eq!(r["terminal"],true);assert_eq!(r["outcome_black"],1.0);
        }
    }

    #[test]
    fn state153_terminal_arms_keep_root_inclusive_contract_without_model_load(){
        let mut server=Server::new();
        let opened=server.request(&json!({"cmd":"open","lane":"tictactoe",
            "history":[0,3,1,4,2]})).unwrap();
        let id=opened["session_id"].as_u64().unwrap();
        assert_eq!(opened["terminal"],true);
        for arm in ["fresh153","lazy153","physical153","reinvest153"]{
            let output=server.request(&json!({"cmd":"search","session_id":id,
                "state_version":5,"arm":arm,"iters":8})).unwrap();
            let search=&output["search"];
            for key in ["iterations","root_visits","work_tokens_used","evaluator_calls",
                "physical_budget_used","root_evaluator_calls","iteration_evaluator_calls"]{
                assert_eq!(search[key],0,"{arm}/{key}");
            }
            let paid=matches!(arm,"physical153"|"reinvest153");
            assert_eq!(search["physical_cap"],if paid{json!(8)}else{Value::Null});
            assert_eq!(search["logical_limit"],if paid{json!(16)}else{json!(8)});
            assert_eq!(search["stop_reason"],"native_terminal");
            assert_eq!(search["model_load_policy"],"skipped_terminal");
            assert_eq!(search["memory"]["historical_visits_imported"],0);
            assert_eq!(search["memory"]["stale_evaluator_hits"],0);
            assert_eq!(search["memory"]["promotions"],0);
            assert_eq!(search["chosen"],Value::Null);
            assert_eq!(search["policy"],json!([]));
        }
    }
    #[test]
    fn state154_terminal_and_budget_errors_precede_model_loading(){
        let mut server=Server::new();
        let opened=server.request(&json!({"cmd":"open","lane":"tictactoe","history":[0,3,1,4,2]})).unwrap();
        let id=opened["session_id"].as_u64().unwrap();
        for arm in ["cpu_fresh154","cpu_memory154","cpu_gate154"]{
            let mut request=json!({"cmd":"search","session_id":id,"state_version":5,"arm":arm,
                "iters":4,"logical_limit":8,"cpu_budget_ns":1,"model_path":"/no-such-model154", "include_root_action_scores":true});
            if arm=="cpu_gate154"{request["memory_admit"]=json!(false);}
            let response=server.request(&request).unwrap();let search=&response["search"];
            assert_eq!(search["stop_reason"],"native_terminal");assert_eq!(search["model_load_policy"],"skipped_terminal");
            assert_eq!(search["cpu_controller_applicable"],false);assert_eq!(search["root_action_scores"],json!([]));
            for k in ["iterations","root_visits","work_tokens_used","evaluator_calls","root_evaluator_calls",
                "iteration_evaluator_calls","physical_budget_used"]{assert_eq!(search[k],0);}
            request["cpu_budget_ns"]=json!(0);
            assert!(server.request(&request).unwrap_err().contains("cpu_budget_ns"));
        }
        let opened=server.request(&json!({"cmd":"open","lane":"tictactoe"})).unwrap();
        let id=opened["session_id"].as_u64().unwrap();
        let bad=server.request(&json!({"cmd":"search","session_id":id,"state_version":0,"arm":"cpu_fresh154",
            "iters":0,"logical_limit":8,"cpu_budget_ns":1,"model_path":"/no-such-model154"})).unwrap_err();
        assert!(bad.contains("iters"));assert!(!bad.contains("model read"));
    }

    fn fixture155(dir:&std::path::Path)->(String,String){
        let model=dir.join("model155.bin");let gate=dir.join("gate155.json");
        let mut bytes=b"QZ139MLP".to_vec();for n in [256u32,32,9]{bytes.extend(n.to_le_bytes());}
        bytes.resize(20+4*(8257+33*9),0);std::fs::write(&model,bytes).unwrap();
        let data=json!({"schema":"quartz_gate155_tanh12x8_v1","feature_schema":"quartz_memory_header155_v1",
            "input_dimension":12,"hidden_dimension":8,"trainable_parameters":113,
            "w1":vec![vec![0.0;12];8],"b1":vec![0.0;8],"w2":vec![0.0;8],"b2":0.0,
            "output_units":"milliseconds","routing_threshold_ms":0.0,"revival_period":16,"revival_phase":0});
        std::fs::write(&gate,serde_json::to_vec(&data).unwrap()).unwrap();
        (model.to_string_lossy().into_owned(),gate.to_string_lossy().into_owned())
    }
    fn search_request155(id:Value,version:u64,arm:&str,model:&str,gate:&str)->Value{
        json!({"cmd":"search","session_id":id,"state_version":version,"arm":arm,
            "model_path":model,"gate_path":gate,"iters":4096,"logical_limit":8,
            "cpu_budget_ns":1_000_000_000_000u64,"include_root_action_scores":true,"seed":155777})
    }
    #[test]
    fn state155_same_search_seed_has_periodic_ordinal_revival_and_blind_paid_parity(){
        let dir=tempfile::tempdir().unwrap();let(model,gate)=fixture155(dir.path());let mut server=Server::new();
        for arm in ["cpu_gate155","cpu_blind155"]{
            let opened=server.request(&json!({"cmd":"open","lane":"tictactoe"})).unwrap();
            for ordinal in 0..17u64{
                let response=server.request(&search_request155(opened["session_id"].clone(),0,arm,&model,&gate)).unwrap();
                let c=&response["search"]["controller155"];
                assert_eq!(c["controller_query_index"],ordinal);assert_eq!(c["controller_next_query_index"],ordinal+1);
                assert_eq!(c["learned_memory_admit"],false);assert_eq!(c["revival_due"],ordinal%16==0);
                assert_eq!(c["revival_selected"],ordinal%16==0);assert_eq!(c["memory_admit"],ordinal%16==0);
                assert_eq!(c["controller_applicable"],true);assert_eq!(response["search"]["seed"],155777);
                assert_eq!(c["raw_header"]["evaluator_calls"],0);assert_eq!(c["feature_vector_used"].as_array().unwrap().len(),12);
                if arm=="cpu_blind155"{assert!(c["feature_vector_used"].as_array().unwrap()[4..].iter().all(|x|x==&json!(0.0)));}
            }
        }
    }
    #[test]
    fn state155_all_six_arms_and_old154_have_equal_fixed_logical_outputs(){
        let dir=tempfile::tempdir().unwrap();let(model,gate)=fixture155(dir.path());let mut server=Server::new();
        let mut baseline=None;
        for arm in ["cpu_fresh155","cpu_memory155","cpu_gate155","cpu_blind155","cpu_gate_bypass155","cpu_gate_memory155","cpu_fresh154"]{
            let opened=server.request(&json!({"cmd":"open","lane":"tictactoe"})).unwrap();
            for ordinal in 0..2u64{
                let response=server.request(&search_request155(opened["session_id"].clone(),0,arm,&model,&gate)).unwrap();
                let search=&response["search"];
                let selected=json!([search["chosen"],search["policy"],search["root_value"],search["root_action_scores"]]);
                if let Some(expected)=&baseline{assert_eq!(&selected,expected,"{arm}/{ordinal}");}else{baseline=Some(selected);}
                if arm.ends_with("155"){
                    let c=&search["controller155"];
                    let bare=matches!(arm,"cpu_fresh155"|"cpu_memory155");assert_eq!(c["controller_applicable"],!bare);
                    if bare{assert_eq!(c["raw_header"],Value::Null);assert_eq!(c["gate_artifact_load_cpu_ns"],0);}
                    if arm=="cpu_gate_bypass155"{assert_eq!(c["memory_admit"],false);assert_eq!(c["revival_selected"],false);}
                    if arm=="cpu_gate_memory155"{assert_eq!(c["memory_admit"],true);assert_eq!(c["revival_selected"],false);}
                }
            }
        }
    }
    #[test]
    fn state155_invalid_and_legacy_queries_do_not_advance_step_preserves_and_open_resets(){
        let dir=tempfile::tempdir().unwrap();let(model,gate)=fixture155(dir.path());let mut server=Server::new();
        let opened=server.request(&json!({"cmd":"open","lane":"tictactoe"})).unwrap();let id=opened["session_id"].clone();
        let mut request=search_request155(id.clone(),0,"cpu_gate155",&model,&gate);
        let valid=request.clone();request["gate_path"]=json!("/no-such-gate155");assert!(server.request(&request).is_err());
        request=valid.clone();request["model_path"]=json!("/no-such-model155");assert!(server.request(&request).is_err());
        request=valid.clone();request["plastic_state"]=json!({});assert!(server.request(&request).is_err());
        request=valid.clone();request["cpu_budget_ns"]=json!(0);assert!(server.request(&request).is_err());
        for arm in ["baseline","fresh153","cpu_fresh154"]{
            request=valid.clone();request["arm"]=json!(arm);request["iters"]=json!(8);assert!(server.request(&request).is_ok());
        }
        let first=server.request(&valid).unwrap();assert_eq!(first["search"]["controller155"]["controller_query_index"],0);
        let stepped=server.request(&json!({"cmd":"step","session_id":id,"state_version":0,"move_id":0})).unwrap();
        request=valid;request["state_version"]=stepped["state_version"].clone();
        let second=server.request(&request).unwrap();assert_eq!(second["search"]["controller155"]["controller_query_index"],1);
        let fresh=server.request(&json!({"cmd":"open","lane":"tictactoe"})).unwrap();
        let third=server.request(&search_request155(fresh["session_id"].clone(),0,"cpu_gate155",&model,&gate)).unwrap();
        assert_eq!(third["search"]["controller155"]["controller_query_index"],0);
    }
    #[test]
    fn state155_terminal_skips_model_and_gate_but_validates_budgets_and_consumes_ordinal(){
        let mut server=Server::new();let opened=server.request(&json!({"cmd":"open","lane":"tictactoe","history":[0,3,1,4,2]})).unwrap();
        for (ordinal,arm) in ["cpu_fresh155","cpu_memory155","cpu_gate155","cpu_blind155","cpu_gate_bypass155","cpu_gate_memory155"].iter().enumerate(){
            let mut request=search_request155(opened["session_id"].clone(),5,arm,"/no-model155","/no-gate155");
            request["cpu_budget_ns"]=json!(0);assert!(server.request(&request).is_err());request["cpu_budget_ns"]=json!(1);
            let response=server.request(&request).unwrap();let search=&response["search"];let c=&search["controller155"];
            assert_eq!(search["stop_reason"],"native_terminal");assert_eq!(search["evaluator_calls"],0);
            assert_eq!(search["model_load_cpu_ns"],0);assert_eq!(c["gate_artifact_load_cpu_ns"],0);
            assert_eq!(c["controller_query_index"],ordinal);assert_eq!(c["controller_next_query_index"],ordinal+1);
            assert_eq!(c["memory_admit"],Value::Null);assert_eq!(search["memory_admit"],Value::Null);
            assert_eq!(c["controller_applicable"],false);assert_eq!(c["terminal_has_no_admission"],true);
        }
    }
    #[test]
    fn state155_ordinal_exhaustion_rejects_before_model_or_gate_access(){
        let mut session=Session{state:TicTacToe::initial(),lane:"tictactoe".into(),config:json!({}),history:vec![],version:0,
            memory:memory152::Memory152::new(memory152::Limits::default()),
            memory153:memory153::Memory153::new(memory152::Limits::default()),
            memory154:memory153::Memory153::new(memory152::Limits::default()),
            memory155:memory153::Memory153::new(memory152::Limits::default()),query_index155:u64::MAX,
            describe:plain_meta,wire:plain_wire};
        let request=search_request155(json!(1),0,"cpu_gate155","/no-model155","/no-gate155");
        let error=session.search(&request).unwrap_err();assert!(error.contains("overflow155"));assert_eq!(session.query_index155,u64::MAX);
    }

}
