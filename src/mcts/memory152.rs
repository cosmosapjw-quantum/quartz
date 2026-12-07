//! Origin152: owned bounded retired expansions, fresh live statistics.
//! Serial research path. The enabled native TT owns each temporary live arena.
#[path="memory153.rs"] pub(crate) mod memory153;
use crate::game::{EvalResult,Evaluator,GameState,tt_mix64};
use super::{MctsConfig,MctsEngine,node::{ArenaRef,MctsNode,atomic_f64_load},
    expand::expand_with_result,search::FixedIterations,parallel::VlMode};
use parking_lot::Mutex;
use serde_json::{json,Value};
use std::{collections::{HashMap,VecDeque},hash::Hash,mem::size_of,
    sync::{Arc,atomic::{AtomicU64,Ordering}},time::Instant};

pub(crate) fn cpu_ns()->u64{
    let mut t=libc::timespec{tv_sec:0,tv_nsec:0};
    assert_eq!(unsafe{libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID,&mut t)},0);
    t.tv_sec as u64*1_000_000_000+t.tv_nsec as u64
}
pub(crate) fn digest(b:&[u8])->String{
    let mut h=0xcbf29ce484222325u64;
    for &x in b{h^=x as u64;h=h.wrapping_mul(0x100000001b3);}
    format!("{h:016x}")
}
static GENERATION:AtomicU64=AtomicU64::new(1);
#[derive(Clone,Copy,PartialEq,Eq,Debug)]
pub(crate) enum Mode{Baseline,StoreOnly,Stm,Adaptive}
impl Mode{
    pub(crate) fn parse(s:&str)->Result<Self,String>{match s{
        "baseline"|"baseline_PUCT"=>Ok(Self::Baseline),"store_only"=>Ok(Self::StoreOnly),
        "stm"=>Ok(Self::Stm),"adaptive"=>Ok(Self::Adaptive),_=>Err(format!("unknown152 arm {s}"))}}
    fn retrieve(self)->bool{matches!(self,Self::Stm|Self::Adaptive)}
    fn store(self)->bool{self!=Self::Baseline}
}
#[derive(Clone,Debug)]
pub(crate) struct Limits{
    pub max_expanded_records:usize,pub max_store_bytes:usize,pub stm_records:usize,
    pub ltm_records:usize,pub capture_limit:usize,pub restore_limit:usize,
}
impl Default for Limits{
    fn default()->Self{Self{max_expanded_records:128,max_store_bytes:2*1024*1024,
        stm_records:64,ltm_records:64,capture_limit:64,restore_limit:32}}
}
impl Limits{
    pub(crate) fn parse(v:&Value)->Result<Self,String>{
        let mut x=Self::default();
        for(k,p)in [("max_expanded_records",&mut x.max_expanded_records),("max_store_bytes",&mut x.max_store_bytes),
            ("stm_records",&mut x.stm_records),("ltm_records",&mut x.ltm_records),
            ("capture_limit",&mut x.capture_limit),("restore_limit",&mut x.restore_limit)]{
            if let Some(z)=v.get(k){*p=z.as_u64().ok_or_else(||format!("invalid {k}"))? as usize;}
        }
        if x.max_expanded_records>1024||x.max_store_bytes>16*1024*1024||x.capture_limit>256||x.restore_limit>128{
            return Err("memory limits exceed152 pilot ceiling".into())
        }
        Ok(x)
    }
}
/// Origin160 switch: `QUARTZ160_HASH=fx` (or `QUARTZ160_V=1`) hashes the exact
/// (parent id, move) keys of the history interner with a deterministic
/// multiply-rotate hasher instead of SipHash. The map is only queried by exact key
/// (get/insert) and by capacity, so path ids, TT keys and charged bytes are unchanged.
pub(crate) fn hash160()->bool{
    static ON:std::sync::OnceLock<bool>=std::sync::OnceLock::new();
    *ON.get_or_init(||matches!(std::env::var("QUARTZ160_HASH").as_deref(),Ok("fx"))
        ||std::env::var("QUARTZ160_V").as_deref()==Ok("1")||memory153::memory154::v2_161())
}
/// Same size as `RandomState`, so `size_of::<HistoryRegistry>()` and the charged bytes do not change.
#[derive(Clone,Default)]
pub(crate) struct State160{sip:std::collections::hash_map::RandomState}
pub(crate) enum Hasher160{Sip(std::collections::hash_map::DefaultHasher),Fx(u64)}
impl std::hash::BuildHasher for State160{
    type Hasher=Hasher160;
    fn build_hasher(&self)->Hasher160{if hash160(){Hasher160::Fx(0)}else{Hasher160::Sip(self.sip.build_hasher())}}
}
impl Hasher160{
    #[inline] fn add(h:&mut u64,w:u64){*h=(h.rotate_left(5)^w).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);}
}
impl std::hash::Hasher for Hasher160{
    #[inline] fn finish(&self)->u64{match self{Self::Sip(s)=>s.finish(),Self::Fx(h)=>*h}}
    #[inline] fn write(&mut self,bytes:&[u8]){match self{Self::Sip(s)=>s.write(bytes),Self::Fx(h)=>{
        for c in bytes.chunks(8){let mut b=[0u8;8];b[..c.len()].copy_from_slice(c);Self::add(h,u64::from_le_bytes(b));}}}}
    #[inline] fn write_u8(&mut self,i:u8){match self{Self::Sip(s)=>s.write_u8(i),Self::Fx(h)=>Self::add(h,i as u64)}}
    #[inline] fn write_u16(&mut self,i:u16){match self{Self::Sip(s)=>s.write_u16(i),Self::Fx(h)=>Self::add(h,i as u64)}}
    #[inline] fn write_u32(&mut self,i:u32){match self{Self::Sip(s)=>s.write_u32(i),Self::Fx(h)=>Self::add(h,i as u64)}}
    #[inline] fn write_u64(&mut self,i:u64){match self{Self::Sip(s)=>s.write_u64(i),Self::Fx(h)=>Self::add(h,i)}}
    #[inline] fn write_usize(&mut self,i:usize){match self{Self::Sip(s)=>s.write_usize(i),Self::Fx(h)=>Self::add(h,i as u64)}}
}
#[derive(Clone)]
struct PathEntry<M>{parent:u64,mv:Option<M>}
struct HistoryRegistry<M:Copy+Eq+Hash>{
    base:Vec<M>,paths:Vec<PathEntry<M>>,children:HashMap<(u64,M),u64,State160>,
}
impl<M:Copy+Eq+Hash> HistoryRegistry<M>{
    fn new(base:Vec<M>)->Self{Self{base,paths:vec![PathEntry{parent:0,mv:None},
        PathEntry{parent:0,mv:None}],children:HashMap::with_hasher(State160::default())}}
    fn child(&mut self,parent:u64,mv:M)->u64{
        if let Some(&id)=self.children.get(&(parent,mv)){return id}
        let id=u64::try_from(self.paths.len()).expect("history identity exhaustion");
        self.paths.push(PathEntry{parent,mv:Some(mv)});self.children.insert((parent,mv),id);id
    }
    fn history(&self,mut id:u64)->Vec<M>{
        let mut suffix=Vec::new();
        while id>1{let p=&self.paths[id as usize];suffix.push(p.mv.unwrap());id=p.parent;}
        let mut out=self.base.clone();out.extend(suffix.into_iter().rev());out
    }
    fn charged_bytes(&self)->usize{
        size_of::<Self>()+self.base.capacity()*size_of::<M>()
        +self.paths.capacity()*size_of::<PathEntry<M>>()
        +self.children.capacity()*(size_of::<(u64,M)>()+size_of::<u64>()+1)
    }
}
#[derive(Clone)]
pub(crate) struct History152<G:GameState>{
    pub inner:G,id:u64,registry:Arc<Mutex<HistoryRegistry<G::Move>>>,
}
impl<G:GameState> History152<G>{
    fn new(inner:G,history:Vec<G::Move>)->Self{
        Self{inner,id:1,registry:Arc::new(Mutex::new(HistoryRegistry::new(history)))}
    }
    fn history(&self)->Vec<G::Move>{self.registry.lock().history(self.id)}
    /// Interned exact-path id; the query root is always id 1 (Origin160 root identity).
    pub(crate) fn path_id(&self)->u64{self.id}
}
impl<G:GameState> GameState for History152<G>{
    type Move=G::Move;type Undo=(G::Undo,u64);
    fn initial()->Self{Self::new(G::initial(),vec![])}
    fn current_player(&self)->i8{self.inner.current_player()}
    fn legal_moves(&self)->Vec<Self::Move>{self.inner.legal_moves()}
    fn apply_move(&self,m:Self::Move)->Self{
        let id=self.registry.lock().child(self.id,m);
        Self{inner:self.inner.apply_move(m),id,registry:self.registry.clone()}
    }
    fn apply_move_in_place(&mut self,m:Self::Move)->Self::Undo{
        let old=self.id;self.id=self.registry.lock().child(old,m);
        (self.inner.apply_move_in_place(m),old)
    }
    fn undo_move(&mut self,u:Self::Undo){self.inner.undo_move(u.0);self.id=u.1;}
    fn uses_reusable_select_scratch()->bool{G::uses_reusable_select_scratch()}
    fn is_terminal(&self)->bool{self.inner.is_terminal()}
    fn outcome(&self)->f32{self.inner.outcome()}
    fn hash(&self)->u64{self.inner.hash()}
    fn tt_hash(&self)->u64{tt_mix64(self.id)}
    fn num_actions(&self)->usize{self.inner.num_actions()}
    fn move_to_idx(&self,m:Self::Move)->usize{self.inner.move_to_idx(m)}
    fn idx_to_move(&self,n:usize)->Option<Self::Move>{self.inner.idx_to_move(n)}
    fn encode_planes(&self)->Vec<f32>{self.inner.encode_planes()}
    fn encode_planes_into(&self,out:&mut Vec<f32>){self.inner.encode_planes_into(out)}
    fn eval_encoder_revision(&self)->u32{self.inner.eval_encoder_revision()}
    fn is_winning_move(&self,m:Self::Move)->bool{self.inner.is_winning_move(m)}
    fn legal_move_count(&self)->usize{self.inner.legal_move_count()}
    fn board_state_record(&self)->Vec<i64>{self.inner.board_state_record()}
}
#[derive(Clone)]
pub(crate) struct EpochBytes{bytes:Arc<[u8]>,encoder:u32,actions:usize}
impl EpochBytes{
    fn same(&self,o:&Self)->bool{self.encoder==o.encoder&&self.actions==o.actions&&self.bytes.as_ref()==o.bytes.as_ref()}
}
#[derive(Clone)]
struct Evaluation<M>{policy:Vec<(M,f32)>,value:f32,cpu:u64}
#[derive(Clone)]
struct EdgeFact<M>{mv:M,hash:u64,player:i8,terminal:Option<f32>}
#[derive(Clone)]
struct ExpandedRecord<M>{
    id:u64,history:Vec<M>,epoch:EpochBytes,eval:Evaluation<M>,edges:Vec<EdgeFact<M>>,
    historical_n:u32,historical_w:f64,last:u64,uses:u32,last_use:u64,
    tier:u8,fast:f64,slow:f64,parent_epoch:Option<String>,
}
impl<M> ExpandedRecord<M>{
    fn heap_bytes(&self)->usize{
        self.history.capacity()*size_of::<M>()+self.eval.policy.capacity()*size_of::<(M,f32)>()
        +self.edges.capacity()*size_of::<EdgeFact<M>>()
        +self.parent_epoch.as_ref().map_or(0,String::capacity)
    }
}
pub(crate) struct Memory152<M:Copy+Eq+Hash>{
    pub limits:Limits,records:Vec<ExpandedRecord<M>>,clock:u64,next:u64,
}
impl<M:Copy+Eq+Hash> Memory152<M>{
    pub(crate) fn new(limits:Limits)->Self{Self{limits,records:Vec::new(),clock:0,next:1}}
    fn epoch(&self,bytes:Arc<[u8]>,encoder:u32,actions:usize)->EpochBytes{
        for r in &self.records{
            if r.epoch.encoder==encoder&&r.epoch.actions==actions&&r.epoch.bytes.as_ref()==bytes.as_ref(){
                return r.epoch.clone()
            }
        }
        EpochBytes{bytes,encoder,actions}
    }
    fn charged(&self)->(usize,usize,usize){
        let metadata=self.records.capacity()*size_of::<ExpandedRecord<M>>();
        let payload=self.records.iter().map(ExpandedRecord::heap_bytes).sum::<usize>();
        let mut unique:Vec<*const u8>=Vec::new();let mut model=0;
        for r in &self.records{let p=r.epoch.bytes.as_ptr();if !unique.contains(&p){
            unique.push(p);model+=r.epoch.bytes.len()+2*size_of::<usize>();
        }}
        (metadata+payload+model,payload,model)
    }
    fn enforce_caps(&mut self,mode:Mode)->usize{
        let mut evicted=0;
        loop{
            let short=self.records.iter().filter(|r|r.tier==0).count();
            let long=self.records.len()-short;
            let stm_cap=if mode==Mode::Stm{self.limits.max_expanded_records}else{self.limits.stm_records};
            let over_tier=if short>stm_cap{Some(0)}else if long>self.limits.ltm_records{Some(1)}else{None};
            if self.records.is_empty(){self.records.shrink_to_fit();break}
            if over_tier.is_none()&&self.records.len()<=self.limits.max_expanded_records
                &&self.charged().0<=self.limits.max_store_bytes{break}
            let i=self.records.iter().enumerate().filter(|(_,r)|over_tier.map_or(true,|t|r.tier==t))
                .min_by(|(_,a),(_,b)|{
                    if a.tier==0&&b.tier==0{a.last.cmp(&b.last)}
                    else{(a.fast+a.slow).partial_cmp(&(b.fast+b.slow)).unwrap().then(a.last.cmp(&b.last))}
                }).map(|x|x.0).unwrap_or(0);
            self.records.remove(i);self.records.shrink_to_fit();evicted+=1;
        }
        evicted
    }
    fn admit(&mut self,mut r:ExpandedRecord<M>,mode:Mode)->Result<(bool,usize),String>{
        if let Some(old)=self.records.iter_mut().find(|q|q.history==r.history&&q.epoch.same(&r.epoch)){
            if old.eval.value.to_bits()!=r.eval.value.to_bits()||old.eval.policy.len()!=r.eval.policy.len()
                ||old.eval.policy.iter().any(|(m,p)|!r.eval.policy.iter().any(|(x,q)|x==m&&p.to_bits()==q.to_bits())){
                return Err("EXACT_EVALUATOR_CONFLICT on duplicate expansion".into())
            }
            for edge in &r.edges{
                if let Some(x)=old.edges.iter().find(|x|x.mv==edge.mv){
                    if x.hash!=edge.hash||x.player!=edge.player||x.terminal!=edge.terminal{
                        return Err("STRUCTURAL_SUCCESSOR_CONFLICT".into())
                    }
                }else{old.edges.push(edge.clone());}
            }
            old.historical_n=r.historical_n;old.historical_w=r.historical_w;old.last=self.clock;
            return Ok((false,self.enforce_caps(mode)))
        }
        r.id=self.next;self.next+=1;r.last=self.clock;self.records.push(r);
        Ok((true,self.enforce_caps(mode)))
    }
    fn used(&mut self,id:u64,payoff:f64,mode:Mode)->bool{
        if let Some(r)=self.records.iter_mut().find(|r|r.id==id){
            if r.last_use!=self.clock{r.uses+=1;r.last_use=self.clock;}
            r.last=self.clock;r.fast=0.75*r.fast+0.25*payoff;r.slow=(31.*r.slow+payoff)/32.;
            if mode==Mode::Adaptive&&r.uses>=2&&r.fast>0.&&r.slow>0.&&r.tier==0{
                r.tier=1;return true
            }
        }
        false
    }
}
struct CaptureEvaluator<G:GameState>{
    inner:Arc<dyn Evaluator<G>>,calls:AtomicU64,
    captured:Mutex<HashMap<Vec<G::Move>,Evaluation<G::Move>>>,
}
impl<G:GameState> Evaluator<History152<G>> for CaptureEvaluator<G>{
    fn evaluate(&self,s:&History152<G>)->EvalResult<G::Move>{
        let t=cpu_ns();let r=self.inner.evaluate(&s.inner);let c=cpu_ns()-t;
        self.calls.fetch_add(1,Ordering::Relaxed);
        self.captured.lock().insert(s.history(),Evaluation{policy:r.policy.clone(),value:r.value,cpu:c});
        r
    }
}
fn config(seed:u64)->MctsConfig{
    let mut c=MctsConfig::evaluation(2.).with_seed(seed);c.vl_mode=VlMode::Disabled;
    c.tt_enabled=true;c
}
fn validate<G:GameState>(r:&ExpandedRecord<G::Move>,s:&History152<G>)->Result<(),String>{
    if r.history!=s.history(){return Err("HISTORY_MISMATCH".into())}
    let legal=s.legal_moves();
    if legal.len()!=r.eval.policy.len()||legal.iter().any(|m|r.eval.policy.iter().filter(|x|x.0==*m).count()!=1){
        return Err("TYPED_LEGAL_SET_MISMATCH".into())
    }
    for e in &r.edges{
        if !legal.contains(&e.mv){return Err("ILLEGAL_RETAINED_EDGE".into())}
        let next=s.apply_move(e.mv);
        let terminal=if next.is_terminal(){Some(next.outcome())}else{None};
        if next.hash()!=e.hash||next.current_player()!=e.player||terminal!=e.terminal{
            return Err("REPLAY_SUCCESSOR_MISMATCH".into())
        }
    }
    Ok(())
}
fn find_node<G:GameState>(engine:&MctsEngine<History152<G>>,suffix:&[G::Move])
 ->Option<(ArenaRef<MctsNode<G::Move>>,History152<G>)>{
    let mut node=engine.root;let mut state=engine.root_state().clone();
    for &m in suffix{
        let edge=node.read_edges().iter().find(|e|e.mv==m)?;
        node=edge.child;state=state.apply_move(m);
    }
    Some((node,state))
}
fn publish<G:GameState>(engine:&MctsEngine<History152<G>>,node:ArenaRef<MctsNode<G::Move>>,
    state:&History152<G>,e:&Evaluation<G::Move>){
    expand_with_result(&node,state,EvalResult{policy:e.policy.clone(),value:e.value},&engine.tt,None);
}
fn capture<G:GameState>(engine:&MctsEngine<History152<G>>,recorder:&CaptureEvaluator<G>,
    epoch:&EpochBytes,limit:usize,parent_epoch:Option<String>)->Vec<ExpandedRecord<G::Move>>{
    let mut todo=VecDeque::from([(engine.root,engine.root_state().clone())]);let mut out=vec![];
    while let Some((node,state))=todo.pop_front(){
        if out.len()>=limit{break}
        if !node.is_expanded()||state.is_terminal(){continue}
        let history=state.history();
        let eval=match recorder.captured.lock().get(&history).cloned(){Some(v)=>v,None=>continue};
        let mut edges=Vec::with_capacity(node.materialized_count());
        for e in node.read_edges(){
            let child=state.apply_move(e.mv);
            edges.push(EdgeFact{mv:e.mv,hash:child.hash(),player:child.current_player(),
                terminal:if child.is_terminal(){Some(child.outcome())}else{None}});
            if e.child.is_expanded()&&!child.is_terminal(){todo.push_back((e.child,child));}
        }
        out.push(ExpandedRecord{id:0,history,epoch:epoch.clone(),eval,edges,
            historical_n:node.n_total.load(Ordering::Relaxed),historical_w:atomic_f64_load(&node.w_total),
            last:0,uses:0,last_use:0,tier:0,fast:0.,slow:0.,parent_epoch:parent_epoch.clone()});
    }
    out
}
pub(crate) struct Search152<M>{
    pub chosen:Option<M>,pub policy:Vec<(M,f32,u32)>,pub root_value:f32,
    pub root_eval:Vec<(M,f32)>,pub root_nn_value:f32,pub root_eval_source:&'static str,
    pub value_target_type:&'static str,pub fallback_type:&'static str,
    pub iterations:u32,pub root_visits:u32,pub evaluator_calls:u64,pub root_evaluator_calls:u64,
    pub revalidation_forwards:u64,pub memory:Value,
}
pub(crate) fn search152<G:GameState>(state:&G,history:&[G::Move],eval:Arc<dyn Evaluator<G>>,
    bytes:Arc<[u8]>,seed:u64,iters:u32,mode:Mode,memory:&mut Memory152<G::Move>)->Result<Search152<G::Move>,String>{
    if state.is_terminal(){return Ok(Search152{chosen:None,policy:vec![],root_value:state.outcome(),
        root_eval:vec![],root_nn_value:state.outcome(),root_eval_source:"native_terminal",
        value_target_type:"native_terminal_exact",fallback_type:"terminal_none",iterations:0,root_visits:0,
        evaluator_calls:0,root_evaluator_calls:0,revalidation_forwards:0,memory:json!({"mode":format!("{mode:?}"),
        "initial_live_visits":0,"initial_live_w":0,"initial_live_m2":0,"retired_nodes":0,
        "restored_nodes":0,"restored_edges":0,"stale_evaluator_hits":0,"epoch_forks":0,"revalidated_nodes":0})})}
    memory.clock+=1;let start=Instant::now();let start_cpu=cpu_ns();
    let epoch=memory.epoch(bytes,state.eval_encoder_revision(),state.num_actions());
    let base=History152::new(state.clone(),history.to_vec());
    let recorder=Arc::new(CaptureEvaluator{inner:eval,calls:AtomicU64::new(0),captured:Mutex::new(HashMap::new())});
    let evaluator:Arc<dyn Evaluator<History152<G>>>=recorder.clone();
    let generation=GENERATION.fetch_add(1,Ordering::Relaxed);
    let engine=MctsEngine::new_unexpanded152(base.clone(),evaluator,config(seed));
    let owner=Arc::downgrade(&engine.tt);
    let lookup_cpu=cpu_ns();
    let mut eligible:Vec<_>=if mode.retrieve()&&memory.limits.restore_limit>0{memory.records.iter().filter(|r|
        r.history.starts_with(history)&&(mode==Mode::Adaptive||r.tier==0)).cloned().collect()}else{vec![]};
    eligible.sort_by(|a,b|a.history.len().cmp(&b.history.len()).then_with(||{
        b.epoch.same(&epoch).cmp(&a.epoch.same(&epoch))}).then(b.last.cmp(&a.last)));
    let eligible_count=eligible.len();
    let lookup_cpu_ns=cpu_ns()-lookup_cpu;
    let mut root_record=eligible.iter().find(|r|r.history==history&&r.epoch.same(&epoch)).cloned();
    let stale_root=eligible.iter().find(|r|r.history==history&&!r.epoch.same(&epoch)).cloned();
    let mut restored=0usize;let mut restored_edges=0usize;let mut restored_depth=0usize;
    let mut revalidated=0usize;let mut epoch_forks=0usize;let mut rejected=0usize;let mut promotions=0usize;
    let mut compatible_hits=0usize;let mut stale_seen=0usize;let mut reused_ids=vec![];
    let restore_t=Instant::now();let restore_c=cpu_ns();
    if let Some(r)=root_record.as_ref(){if validate(r,&base).is_err(){rejected+=1;root_record=None;}}
    let root_source;
    if let Some(r)=root_record.as_ref(){
        publish(&engine,engine.root,&base,&r.eval);recorder.captured.lock().insert(history.to_vec(),r.eval.clone());
        restored+=1;restored_edges+=engine.root.materialized_count();compatible_hits+=1;reused_ids.push(r.id);
        root_source="compatible_capsule";
    }else{
        if let Some(r)=stale_root.as_ref(){
            validate(r,&base)?;stale_seen+=1;epoch_forks+=1;revalidated+=1;
        }
        let e=engine.evaluator.evaluate(&base);
        expand_with_result(&engine.root,&base,e,&engine.tt,None);root_source="physical_root_forward";
    }
    let root_calls=recorder.calls.load(Ordering::Relaxed);
    let mut revalidation_forwards=0u64;
    let reval_cap=((iters/4).max(1)).min(iters.saturating_sub(1)) as u64;
    let mut consumed=std::collections::HashSet::new();consumed.insert(history.to_vec());
    for r in &eligible{
        if restored+revalidation_forwards as usize>=memory.limits.restore_limit.max(1){break}
        if consumed.contains(&r.history)||r.history.len()<=history.len(){continue}
        let Some((node,s))=find_node(&engine,&r.history[history.len()..])else{continue};
        if node.is_expanded()||s.is_terminal(){continue}
        if validate(r,&s).is_err(){rejected+=1;continue}
        if r.epoch.same(&epoch){
            let c=cpu_ns();publish(&engine,node,&s,&r.eval);
            recorder.captured.lock().insert(r.history.clone(),r.eval.clone());
            if memory.used(r.id,r.eval.cpu as f64-(cpu_ns()-c) as f64,mode){promotions+=1}
            restored+=1;restored_edges+=node.materialized_count();compatible_hits+=1;reused_ids.push(r.id);
            restored_depth=restored_depth.max(r.history.len()-history.len());
        }else{
            stale_seen+=1;
            if revalidation_forwards>=reval_cap{continue}
            let e=engine.evaluator.evaluate(&s);expand_with_result(&node,&s,e,&engine.tt,None);
            revalidation_forwards+=1;revalidated+=1;epoch_forks+=1;
        }
        consumed.insert(r.history.clone());
    }
    if let Some(r)=root_record.as_ref(){
        if memory.used(r.id,r.eval.cpu as f64-(cpu_ns()-restore_c) as f64,mode){promotions+=1}
    }
    let restore_cpu=cpu_ns()-restore_c;let restore_wall=restore_t.elapsed().as_nanos() as u64;
    assert_eq!(engine.root.n_total.load(Ordering::Relaxed),0);
    let root_eval=recorder.captured.lock().get(history).cloned().ok_or("missing root evaluation")?;
    let requested=iters-revalidation_forwards as u32;
    let search_c=cpu_ns();let search_t=Instant::now();
    let stats=engine.run(&mut FixedIterations::new(requested));
    let search_cpu=cpu_ns()-search_c;let search_wall=search_t.elapsed().as_nanos() as u64;
    let root_visits=engine.root.n_total.load(Ordering::Relaxed);
    let edges=engine.root.edge_snapshot(engine.root.materialized_count());
    let sum:u32=edges.iter().map(|e|e.n).sum();
    if sum!=root_visits{return Err("FRESH_EDGE_ROOT_VISIT_MISMATCH".into())}
    let priors:f32=edges.iter().map(|e|e.p).sum();
    let policy=edges.iter().map(|e|(e.mv,if sum>0{e.n as f32/sum as f32}else{e.p/priors},e.n)).collect();
    let chosen=engine.best_move();
    let value=if root_visits>0{engine.root.mean_q()}else{root_eval.value};
    let capture_c=cpu_ns();let capture_t=Instant::now();
    let parent_epoch=stale_root.as_ref().map(|r|digest(&r.epoch.bytes));
    let records=if mode.store(){capture(&engine,&recorder,&epoch,memory.limits.capture_limit,parent_epoch)}else{vec![]};
    let retired=records.len();let retired_edges:usize=records.iter().map(|r|r.edges.len()).sum();
    let offpath=records.iter().filter(|r|r.history.len()>history.len()
        &&chosen.is_some_and(|m|r.history[history.len()]!=m)).count();
    let mut inserted=0;let mut duplicates=0;let mut evicted=0;
    for r in records{let(a,e)=memory.admit(r,mode)?;if a{inserted+=1}else{duplicates+=1}evicted+=e;}
    evicted+=memory.enforce_caps(mode);
    let capture_cpu=cpu_ns()-capture_c;let capture_wall=capture_t.elapsed().as_nanos() as u64;
    let physical=recorder.calls.load(Ordering::Relaxed);
    let registry_bytes=base.registry.lock().charged_bytes();
    let tt_slots=engine.tt.size();
    drop(engine);
    let old_alive=owner.upgrade().is_some();
    assert!(!old_alive,"capsule store must not retain a live TT");
    let(charged,payload,model_bytes)=memory.charged();
    let stm=memory.records.iter().filter(|r|r.tier==0).count();
    let mem=json!({"mode":format!("{mode:?}"),"generation":generation,
        "retirement_reason":"whole_arena_budget_retirement","rehydration_semantics":"eager_structural_warm_search",
        "eligible":eligible_count,"miss":mode.retrieve()&&eligible_count==0,"rejected":rejected,
        "duplicate_records":duplicates,"epoch_forks":epoch_forks,"stale_seen":stale_seen,
        "stale_evaluator_hits":0,"compatible_evaluator_hits":compatible_hits,"revalidated_nodes":revalidated,
        "restored_nodes":restored,"restored_edges":restored_edges,"restored_depth":restored_depth,
        "retired_nodes":retired,"retired_edges":retired_edges,"retired_offpath_nodes":offpath,
        "structural_union_new_records":inserted,"reused_source_ids":reused_ids,
        "initial_live_visits":0,"initial_live_w":0,"initial_live_m2":0,"historical_visits_imported":0,
        "fresh_root_visits":root_visits,"source_arena_alive_after_drop":old_alive,
        "store_records":memory.records.len(),"stm_records":stm,"ltm_records":memory.records.len()-stm,
        "promotions":promotions,"evicted_records":evicted,"store_charged_bytes":charged,
        "store_payload_bytes":payload,"unique_retained_model_bytes":model_bytes,
        "store_metadata_bytes":charged-payload-model_bytes,"max_store_bytes":memory.limits.max_store_bytes,
        "max_records":memory.limits.max_expanded_records,"history_interner_charged_bytes":registry_bytes,
        "tt_slots_before_drop":tt_slots,"tt_enabled":true,"tt_reservation_floor_bytes":20*1024*1024,
        "byte_accounting":"owned vector capacities plus struct/model/Arc metadata; allocator bookkeeping and RSS separate",
        "payoff_semantics":"recorded old forward CPU minus observed restore CPU; forecast proxy, not paired causal saving",
        "lookup_cpu_ns":lookup_cpu_ns,"restore_cpu_ns":restore_cpu,"restore_wall_ns":restore_wall,
        "capture_cpu_ns":capture_cpu,"capture_wall_ns":capture_wall,
        "search_cpu_ns":search_cpu,"search_wall_ns":search_wall,
        "native_lifecycle_cpu_ns":cpu_ns()-start_cpu,"native_lifecycle_wall_ns":start.elapsed().as_nanos() as u64});
    Ok(Search152{chosen,policy,root_value:value,root_eval:root_eval.policy,root_nn_value:root_eval.value,
        root_eval_source:root_source,value_target_type:if root_visits>0{"fresh_backup_mean"}else{"current_epoch_leaf_value"},
        fallback_type:if sum>0{"none"}else{"validated_current_epoch_prior"},iterations:stats.iterations,
        root_visits,evaluator_calls:physical,root_evaluator_calls:root_calls,revalidation_forwards,memory:mem})
}

fn rebuild<G:GameState>(state:&G,history:&[G::Move],recorder:&Arc<CaptureEvaluator<G>>,
    records:&[ExpandedRecord<G::Move>],seed:u64,exclude:Option<G::Move>)
    ->Result<(MctsEngine<History152<G>>,u64),String>{
    let base=History152::new(state.clone(),history.to_vec());
    let mut cfg=config(seed);cfg.root_forced_win=false;
    let evaluator:Arc<dyn Evaluator<History152<G>>>=recorder.clone();
    let engine=MctsEngine::new_unexpanded152(base.clone(),evaluator,cfg);
    let root=records.iter().find(|r|r.history==history).ok_or("missing retained root")?;
    validate(root,&base)?;
    let mut eval=root.eval.clone();
    if let Some(m)=exclude{
        eval.policy.retain(|x|x.0!=m);let sum:f32=eval.policy.iter().map(|x|x.1).sum();
        if eval.policy.is_empty()||sum<=0.{return Err("cannot retire final active branch".into())}
        for x in &mut eval.policy{x.1/=sum;}
    }
    publish(&engine,engine.root,&base,&eval);
    recorder.captured.lock().insert(history.to_vec(),eval);
    let mut order:Vec<_>=records.iter().filter(|r|r.history.len()>history.len()
        &&r.history.starts_with(history)).collect();
    order.sort_by_key(|r|r.history.len());
    for r in order{
        let Some((node,s))=find_node(&engine,&r.history[history.len()..])else{continue};
        if node.is_expanded()||s.is_terminal(){continue}
        validate(r,&s)?;publish(&engine,node,&s,&r.eval);
        recorder.captured.lock().insert(r.history.clone(),r.eval.clone());
    }
    Ok((engine,GENERATION.fetch_add(1,Ordering::Relaxed)))
}
pub(crate) fn lifecycle152<G:GameState>(state:&G,history:&[G::Move],eval:Arc<dyn Evaluator<G>>,
    bytes:Arc<[u8]>,seed:u64,prefix:u32,dormant:u32,wake:u32)->Result<Value,String>
    where usize:From<G::Move>{
    let started=Instant::now();let cpu=cpu_ns();
    let epoch=EpochBytes{bytes,encoder:state.eval_encoder_revision(),actions:state.num_actions()};
    let recorder=Arc::new(CaptureEvaluator{inner:eval,calls:AtomicU64::new(0),
        captured:Mutex::new(HashMap::new())});
    let base=History152::new(state.clone(),history.to_vec());
    let mut cfg=config(seed);cfg.root_forced_win=false;
    let evaluator:Arc<dyn Evaluator<History152<G>>>=recorder.clone();
    let engine=MctsEngine::new(base,evaluator,cfg);
    let gen1=GENERATION.fetch_add(1,Ordering::Relaxed);let owner1=Arc::downgrade(&engine.tt);
    let first=engine.run(&mut FixedIterations::new(prefix));
    let active_before:Vec<_>=engine.root.read_edges().iter().map(|e|usize::from(e.mv)).collect();
    let target=engine.root.read_edges().iter().filter(|e|e.child.is_expanded()
        &&e.child.materialized_count()>0&&e.n.load(Ordering::Relaxed)>0)
        .min_by_key(|e|e.n.load(Ordering::Relaxed)).map(|e|e.mv)
        .ok_or("NOT_APPLICABLE: prefix did not materialize a retired branch")?;
    let records=capture(&engine,&recorder,&epoch,256,None);
    let cut:Vec<_>=records.iter().filter(|r|r.history.len()>history.len()
        &&r.history[history.len()]==target).cloned().collect();
    if cut.is_empty(){return Err("actual expanded cut missing".into())}
    let retired_edges:usize=cut.iter().map(|r|r.edges.len()).sum();
    drop(engine);let source_alive=owner1.upgrade().is_some();
    if source_alive{return Err("SOURCE_ARENA_STILL_OWNED".into())}
    let(active,gen2)=rebuild(state,history,&recorder,&records,seed,Some(target))?;
    let owner2=Arc::downgrade(&active.tt);
    let active_dormant:Vec<_>=active.root.read_edges().iter().map(|e|usize::from(e.mv)).collect();
    if active_dormant.contains(&usize::from(target)){return Err("RETIRED_EDGE_STILL_ACTIVE".into())}
    let middle=active.run(&mut FixedIterations::new(dormant));
    let mut newer=capture(&active,&recorder,&epoch,256,None);
    newer.retain(|r|r.history.len()>history.len());
    // Preserve the full original root record; the temporary partial root is not
    // allowed to masquerade as a complete legal expansion.
    let mut union=records;
    for r in newer{
        if let Some(i)=union.iter().position(|x|x.history==r.history){union[i]=r}else{union.push(r)}
    }
    drop(active);let dormant_alive=owner2.upgrade().is_some();
    if dormant_alive{return Err("DORMANT_GENERATION_STILL_OWNED".into())}
    let(revived,gen3)=rebuild(state,history,&recorder,&union,seed,None)?;
    let active_after:Vec<_>=revived.root.read_edges().iter().map(|e|usize::from(e.mv)).collect();
    let initial=revived.root.n_total.load(Ordering::Relaxed);
    let restored=cut.iter().filter(|r|find_node(&revived,&r.history[history.len()..])
        .is_some_and(|(n,_)|n.is_expanded())).count();
    let last=revived.run(&mut FixedIterations::new(wake));
    let visits=revived.root.read_edges().iter().find(|e|e.mv==target)
        .ok_or("reattached action missing")?.n.load(Ordering::Relaxed);
    let chosen=revived.best_move().map(usize::from);
    let final_policy:Vec<_>=revived.root.read_edges().iter().map(|e|json!({
        "move_id":usize::from(e.mv),"visits":e.n.load(Ordering::Relaxed)})).collect();
    if initial!=0||restored==0||visits==0{return Err("WAKE_DID_NOT_RESTORE_AND_TRAVERSE_CUT".into())}
    drop(revived);
    Ok(json!({"diagnostic":true,"status":"completed","reason":"heuristic_soft_retirement",
        "wake_context":"explicit_later_budget_release_at_same_root",
        "retired_action":{"move_id":usize::from(target)},"active_before":active_before,
        "active_dormant":active_dormant,"active_after_wake":active_after,
        "retired_nodes":cut.len(),"retired_edges":retired_edges,"restored_nodes":restored,
        "revived_edge_fresh_visits":visits,"initial_live_visits_after_wake":initial,
        "source_arena_alive_after_drop":source_alive,"dormant_arena_alive_after_drop":dormant_alive,
        "generations":[gen1,gen2,gen3],"prefix_iterations":first.iterations,
        "dormant_iterations":middle.iterations,"wake_iterations":last.iterations,
        "evaluator_calls":recorder.calls.load(Ordering::Relaxed),"final_chosen":chosen,
        "final_fresh_policy":final_policy,"historical_visits_imported":0,
        "process_cpu_ns":cpu_ns()-cpu,"wall_ns":started.elapsed().as_nanos() as u64}))
}
#[cfg(test)]
mod tests{
    use super::*;
    use crate::games::TicTacToe;
    struct TestEval(f32);
    impl Evaluator<TicTacToe> for TestEval{
        fn evaluate(&self,s:&TicTacToe)->EvalResult<usize>{EvalResult::uniform(&s.legal_moves(),self.0)}
    }
    fn eval(x:f32)->Arc<dyn Evaluator<TicTacToe>>{Arc::new(TestEval(x))}
    #[test]
    fn history152_equal_board_different_transcripts_are_distinct(){
        let root=History152::new(TicTacToe::initial(),vec![]);
        let mut a=root.clone();for m in [0,1,2,3]{a=a.apply_move(m);}
        let mut b=root;for m in [2,3,0,1]{b=b.apply_move(m);}
        assert_eq!(a.board_state_record(),b.board_state_record());
        assert_ne!(a.tt_hash(),b.tt_hash());assert_ne!(a.history(),b.history());
        let a2=b.apply_move(8);assert_ne!(a2.tt_hash(),a.tt_hash());
    }
    #[test]
    fn memory152_owned_multilevel_cut_survives_actual_tt_drop(){
        let s=TicTacToe::initial();
        let recorder=Arc::new(CaptureEvaluator{inner:eval(0.2),calls:AtomicU64::new(0),
            captured:Mutex::new(HashMap::new())});
        let epoch=EpochBytes{bytes:Arc::from(&b"model-a"[..]),encoder:1,actions:9};
        let evaluator:Arc<dyn Evaluator<History152<TicTacToe>>>=recorder.clone();
        let engine=MctsEngine::new(History152::new(s.clone(),vec![]),evaluator,config(152));
        engine.run(&mut FixedIterations::new(32));
        let weak=Arc::downgrade(&engine.tt);
        let records=capture(&engine,&recorder,&epoch,64,None);
        assert!(records.len()>1);assert!(records.iter().any(|r|!r.history.is_empty()&&!r.edges.is_empty()));
        assert_eq!(records[0].historical_n,32);
        drop(engine);assert!(weak.upgrade().is_none(),"owned cuts must not keep arena alive");
        let mut memory=Memory152::new(Limits::default());memory.clock=1;
        for r in records{memory.admit(r,Mode::Adaptive).unwrap();}
        let out=search152(&s,&[],eval(0.2),Arc::from(&b"model-a"[..]),152,16,Mode::Adaptive,&mut memory).unwrap();
        assert!(out.memory["restored_nodes"].as_u64().unwrap()>1);
        assert!(out.memory["restored_depth"].as_u64().unwrap()>0);
        assert_eq!(out.memory["initial_live_visits"],0);
        assert_eq!(out.root_visits,16);assert_eq!(out.policy.iter().map(|x|x.2).sum::<u32>(),16);
    }
    #[test]
    fn memory152_repeated_merge_and_epoch_fork_do_not_import_visits(){
        let s=TicTacToe::initial();let mut memory=Memory152::new(Limits::default());
        let a=search152(&s,&[],eval(0.2),Arc::from(&b"model-a"[..]),152,16,Mode::Adaptive,&mut memory).unwrap();
        let b=search152(&s,&[],eval(0.2),Arc::from(&b"model-a"[..]),152,16,Mode::Adaptive,&mut memory).unwrap();
        assert_eq!(a.root_visits,16);assert_eq!(b.root_visits,16);
        assert!(b.memory["duplicate_records"].as_u64().unwrap()>0);
        let c=search152(&s,&[],eval(-0.3),Arc::from(&b"model-b"[..]),152,16,Mode::Adaptive,&mut memory).unwrap();
        assert_eq!(c.root_nn_value,-0.3);assert_eq!(c.memory["stale_evaluator_hits"],0);
        assert!(c.memory["epoch_forks"].as_u64().unwrap()>0);
        assert!(c.memory["revalidated_nodes"].as_u64().unwrap()>0);
        assert!(c.evaluator_calls<=17);assert!(c.iterations as u64+c.revalidation_forwards<=16);
    }
    #[test]
    fn memory152_limits_bound_charged_owned_storage(){
        let limits=Limits{max_expanded_records:2,max_store_bytes:4096,stm_records:1,ltm_records:1,
            capture_limit:32,restore_limit:8};
        let mut m=Memory152::new(limits);
        let o=search152(&TicTacToe::initial(),&[],eval(0.),Arc::from(&b"x"[..]),152,32,Mode::Adaptive,&mut m).unwrap();
        assert!(m.records.len()<=2);assert!(m.charged().0<=4096);
        assert!(o.memory["evicted_records"].as_u64().unwrap()>0);
    }
    #[test]
    fn memory152_same_root_soft_retire_really_excludes_then_restores(){
        let s=TicTacToe::initial().apply_move(0).apply_move(4);
        let z=lifecycle152(&s,&[0,4],eval(0.2),Arc::from(&b"a"[..]),152,64,8,64).unwrap();
        let a=&z["retired_action"]["move_id"];
        assert!(z["active_before"].as_array().unwrap().contains(a));
        assert!(!z["active_dormant"].as_array().unwrap().contains(a));
        assert!(z["active_after_wake"].as_array().unwrap().contains(a));
        assert!(z["revived_edge_fresh_visits"].as_u64().unwrap()>0);
        assert_eq!(z["source_arena_alive_after_drop"],false);
        assert_eq!(z["initial_live_visits_after_wake"],0);
    }
}
