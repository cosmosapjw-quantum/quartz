from pathlib import Path


def edit(p, a, b):
    p = Path(p)
    s = p.read_text()
    assert s.count(a) == 1, (p, a[:100], s.count(a))
    p.write_text(s.replace(a, b))


p = "src/mcts/mod.rs"
edit(
    p,
    "pub(crate) mod identity127;",
    "pub(crate) mod identity127;\npub(crate) mod resident128;",
)
p = "src/mcts/tt.rs"
edit(
    p,
    "    pub(crate) fn snapshot127(&self)->Option<super::identity127::Stats>{",
    """    // Serial quiescent operation only: include the entire live TT graph,
    // not just the promoted subtree; future expansion can reconnect old nodes.
    pub(crate) fn clear_stats128(&self,root:ArenaRef<MctsNode<M>>)->(usize,usize,u64){
        let mut todo=vec![root];
        for b in &self.buckets{
            let b=b.read();
            todo.extend(b.slots.iter().filter_map(|s|s.node));
        }
        let mut seen=std::collections::HashSet::new();let mut edges=0;let mut visits=0u64;
        while let Some(n)=todo.pop(){
            if !seen.insert(ArenaRef::as_ptr(&n) as usize){continue;}
            visits+=u64::from(n.n_total.swap(0,Ordering::Relaxed));
            n.w_total.store(0,Ordering::Relaxed);
            n.rtt_n.store(0,Ordering::Relaxed);n.rtt_w.store(0,Ordering::Relaxed);n.rtt_m2.store(0,Ordering::Relaxed);
            for e in n.read_edges(){
                assert_eq!(e.virtual_losses.load(Ordering::Relaxed),0);
                assert_eq!(f64::from_bits(e.virtual_value.load(Ordering::Relaxed)),0.);
                e.n.store(0,Ordering::Relaxed);e.w.store(0,Ordering::Relaxed);e.m2.store(0,Ordering::Relaxed);
                todo.push(e.child);edges+=1;
            }
        }
        (seen.len(),edges,visits)
    }
    pub(crate) fn snapshot127(&self)->Option<super::identity127::Stats>{""",
)
p = "src/mcts_server.rs"
edit(
    p,
    "fn handle_search_nn(line: &str) -> SearchCommandReply {",
    """// Single scoped session per serial server. Caller binds one frozen evaluator
// and explicitly resets at the start of each game; never shares across sides.
struct Resident128Session{
    history:Vec<usize>,signature:serde_json::Value,engine:MctsEngine<Gomoku>,
}
thread_local!{
    static RESIDENT128:std::cell::RefCell<Option<Resident128Session>>=const{std::cell::RefCell::new(None)};
}
fn handle_resident128(line:&str,state:Gomoku,mut cfg:MctsConfig,profile:SearchProfile,threads:SearchThreadSpec,iters:u32)->SearchCommandReply{
    let fail=|s:&str|SearchCommandReply::Json(serde_json::json!({"error":s}));
    let Ok(mut req)=serde_json::from_str::<serde_json::Value>(line)else{return fail("resident128 invalid JSON");};
    let Some(mode)=req.get("resident128").and_then(|v|v.as_u64()).filter(|&v|v<=4)else{return fail("resident128 mode");};
    let Some(b)=req.get("budget128").and_then(|v|v.as_u64()).filter(|&v|v==16||v==32||v==64||v==128)else{return fail("resident128 budget");};
    if threads.requested_threads!=1||threads.auto_policy.is_some()||state.identity127().map(|x|x.0)!=Some(2)
        ||cfg.meta.map(|x|x.flags)!=Some(3761283095)||!cfg.tt_enabled{
        return fail("resident128 requires serial W124 and strict typed identity");
    }
    if !req.get("model128").and_then(|v|v.as_str()).is_some_and(|x|x.len()==64&&x.bytes().all(|c|c.is_ascii_hexdigit())){
        return fail("resident128 model identity required");
    }
    let Some(h)=req.get("moves126").and_then(|v|v.as_array())else{return fail("resident128 full history required");};
    let history:Vec<usize>=h.iter().map(|v|v.as_u64().unwrap() as usize).collect();
    let reset=req.get("reset128").and_then(|v|v.as_bool()).unwrap_or(false);
    for k in ["board","player","moves126","reset128"]{req.as_object_mut().unwrap().remove(k);}
    // New common fixed-PUCT contract. Do not invoke old fresh-only W loop.
    cfg.quartz=None;cfg.gvoc=None;cfg.pw=None;cfg.dirichlet=None;cfg.max_depth=0;
    cfg.max_tt_size=None;cfg.search_policy=None;
    let b=b as u32;let mode=mode as u8;
    RESIDENT128.with(|cell|{
        let mut slot=cell.borrow_mut();
        if reset{*slot=None;}
        if let Some(s)=slot.as_ref(){
            if s.signature!=req||history.len()<=s.history.len()||!history.starts_with(&s.history){
                return fail("resident128 signature or history extension mismatch");
            }
        }
        let (cert,ns)=meta_root_certificate(&state,&cfg);
        if let Some(c)=cert.as_ref().filter(|c|meta_cert_acts(&cfg,c)){
            *slot=None;
            let mut result=meta_cert_reply(&state,&cfg,c,ns,profile,iters);
            result["meta"]["resident128"]=serde_json::json!({"mode":mode,"budget":b,"certificate":true,"calls":0,"additional":0,"retained":false,"key":state.identity127().unwrap().1});
            result["realized_budget"]["meta"]=result["meta"].clone();
            return SearchCommandReply::Search(SearchResponsePayload::Single{result});
        }
        let prior=slot.take();
        let mut matched=0;let mut attempted=0;let mut previous_len=None;
        let mut retained=false;let mut was_expanded=false;let mut before=0u64;
        let mut engine=if let Some(mut s)=prior.filter(|_|mode!=0){
            previous_len=Some(s.history.len());let suffix=&history[s.history.len()..];attempted=suffix.len();
            let (ok,m)=s.engine.promote128(suffix,&state);matched=m;
            if ok{
                retained=true;was_expanded=s.engine.root.is_expanded();before=s.engine.evaluator_call_count();
                s.engine.complete_root128();s.engine
            }else{
                MctsEngine::new(state.clone(),make_eval::<Gomoku>(profile,1,1,1500,49,false),cfg.clone())
            }
        }else{
            MctsEngine::new(state.clone(),make_eval::<Gomoku>(profile,1,1,1500,49,false),cfg.clone())
        };
        let root_calls=engine.evaluator_call_count()-before;assert!(root_calls<=1);
        assert_eq!(engine.root_state().identity127(),state.identity127());
        let mut r=engine.run128(b,mode);
        let calls=engine.evaluator_call_count()-before;
        assert_eq!(calls,root_calls+r["loop_calls"].as_u64().unwrap());assert!(calls<=u64::from(b)+1);
        let best=r["best"].as_u64().unwrap();let value=r["value"].as_f64().unwrap();
        let additional=r["additional"].as_u64().unwrap();
        let mut counts=vec![0u32;49];
        for e in engine.root.read_edges(){counts[e.mv]=e.n.load(Ordering::Relaxed);}
        let (policy,_)=sparse_policy_from_visits(&counts);
        let tt=engine.tt.snapshot127().unwrap();assert_eq!(tt.alias_bind,0);assert_eq!(tt.alias_visit,0);
        r["mode"]=serde_json::json!(mode);r["budget"]=serde_json::json!(b);r["calls"]=serde_json::json!(calls);
        r["retained"]=serde_json::json!(retained);r["was_expanded"]=serde_json::json!(was_expanded);
        r["attempted"]=serde_json::json!(attempted);r["matched"]=serde_json::json!(matched);r["previous_len"]=serde_json::json!(previous_len);
        r["root_calls"]=serde_json::json!(root_calls);r["key"]=serde_json::json!(state.identity127().unwrap().1);
        r["tt_bound_nodes"]=serde_json::json!(tt.bound_nodes);r["tt_alias_bind"]=serde_json::json!(tt.alias_bind);r["tt_alias_visit"]=serde_json::json!(tt.alias_visit);
        r["certificate"]=serde_json::json!(false);
        let meta=serde_json::json!({"acted":false,"resident128":r});
        let mut result=serde_json::json!({"best_move":best,"policy":policy,"value":value,"iterations":additional,
            "p_flip":0.0,"sigma_q":0.0,"hbar_eff":0.0,"requested_threads":1,"effective_threads":1,
            "n_threads":1,"stop_reason":"Resident128","evaluator_calls":calls,"meta":meta});
        attach_search_metadata(&mut result,profile,b,1,search_evaluator_path(profile,1,false),None);
        if mode!=0{*slot=Some(Resident128Session{history,signature:req,engine});}
        SearchCommandReply::Search(SearchResponsePayload::Single{result})
    })
}
fn handle_search_nn(line: &str) -> SearchCommandReply {""",
)
# Insert at the unique Gomoku7 single-search root certificate block.
a = """            // P2 rebuild: exact root certificate before any NN evaluation.
            let (cert, cert_ns) = meta_root_certificate(&state, &cfg);"""
edit(
    p,
    a,
    """            if line.contains("\\"resident128\\""){
                return handle_resident128(line,state,cfg,search_profile,thread_spec,iters);
            }
"""
    + a,
)
