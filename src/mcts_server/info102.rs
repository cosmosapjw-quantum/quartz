//! An opt-in two-action callback on the existing resident node and exact cache.
use super::*;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Request {
    max_visits: u32,
}

pub(super) fn present<'de, D>(d: D) -> Result<Option<Request>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Request::deserialize(d).map(Some)
}

impl Request {
    pub(super) fn validate(&self, q: &Origin65Req) -> Result<(), String> {
        if !matches!(self.max_visits, 2 | 4)
            || q.cmd != "research_gomoku7_origin76"
            || !q.prefix87 || !q.compact90 || !q.history_encoding
            || q.geom89_seed.is_none() || q.teacher91 || q.seq92.is_some()
            || q.seq93_id.is_some() || q.options96_id.is_some() || q.options96_audit
            || q.readout101_id.is_some() || q.readout101_audit
            || q.readout101_full_variance || q.readout101_reference
        {
            return Err("invalid information102 configuration".into());
        }
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum Choice {
    Stop { cmd: String, #[serde(rename = "move")] action: u16 },
    Batch { cmd: String, actions: [u16; 2] },
}

fn validate_pair(es: &[Edge], safe: &[bool], bd: &Value, actions: [u16; 2],
                 k: u32, max_visits: u32) -> Result<[usize; 2], String> {
    if actions[0] == actions[1] || k + 2 > max_visits {
        return Err("information102 duplicate action or exhausted budget".into());
    }
    let locate = |m| {
        es.iter().zip(safe).position(|(e, &ok)| {
            if !ok || e.m != m { return false; }
            let (l, u) = k52_bound(bd, m);
            l < u
        }).ok_or_else(|| "information102 requires safe unresolved legal actions".to_string())
    };
    Ok([locate(actions[0])?, locate(actions[1])?])
}

// Capture the returned sample before adding it to an existing floating-point sum.
fn visit(root: &mut Node, idx: usize, ev: &mut External) -> Result<Value, String> {
    let e = &mut root.edges.as_mut().unwrap()[idx];
    let before = (e.n, e.w);
    let (logical, physical) = (ev.calls, ev.physical);
    let child = e.child.get_or_insert_with(|| {
        Box::new(Node::child(root.a, root.b, root.p, e.m, &root.recent))
    });
    let mut path = vec![e.m];
    let (child_return, terminal) = child.visit_path(ev, &mut path)?;
    let value = -child_return;
    e.n += 1;
    e.w += value;
    let calls = ev.calls - logical;
    let evals = ev.physical - physical;
    Ok(json!({"action":e.m, "root_return":value, "terminal":terminal, "path":path,
              "before":before, "after":[e.n,e.w], "logical":calls, "physical":evals,
              "cache_hits":calls-evals}))
}

pub(super) struct Outcome {
    pub(super) chosen: u16,
    pub(super) steps: Vec<Value>,
    pub(super) terminal: u32,
    pub(super) receipt: Value,
}

pub(super) fn run(q: &Origin65Req, request: &Request, root: &mut Node, safe: &[bool],
                  bd: &Value, ev: &mut External) -> Result<Outcome, String> {
    let es = root.edges.as_ref().unwrap();
    let safe_actions: Vec<_> = es.iter().zip(safe).filter_map(|(e,&ok)| ok.then_some(e.m)).collect();
    let prior = es.iter().zip(safe).filter(|(_,ok)| **ok).map(|(e,_)| e)
        .max_by(|a,b| a.prior.total_cmp(&b.prior).then_with(|| b.m.cmp(&a.m))).unwrap().m;
    let mask = safe_actions.iter().fold(0u64, |v,&m| v | (1u64 << m));
    let (own, opp) = if root.p == 1 {(root.a, root.b)} else {(root.b, root.a)};
    let g = geometry7::geometry(own, opp, mask);
    let geometry: Vec<_> = safe_actions.iter().map(|&m| (m, g[m as usize])).collect();
    let mut paths = Vec::new();
    let mut steps = Vec::new();
    let mut batches: Vec<Value> = Vec::new();
    let mut terminal = 0;
    loop {
        let es = root.edges.as_ref().unwrap();
        let k = steps.len() as u32;
        let fallback = if k == 0 { prior } else {
            let votes: Vec<_> = es.iter().map(|e| (e.m, e.n)).collect();
            pf::replace(es[leader(es)].m, &votes, bd, 7)
        };
        let inc = origin65_read(es, safe, bd, fallback);
        let inc = if safe_actions.contains(&inc) {inc} else {prior};
        let snapshot = json!({"type":"information102_mid", "k":k, "history":q.history,
            "max_visits":request.max_visits, "safe":safe_actions, "incumbent":inc,
            "edges":es.iter().map(|e|json!([e.m,e.n,e.w,e.prior])).collect::<Vec<_>>(),
            "bounds":bd, "geometry":geometry, "physical":ev.physical, "logical":ev.calls,
            "paths":paths, "steps":steps, "last_batch":batches.last()});
        emit_stdout_json_value(&snapshot);
        let Some(ServerCommandInput::Json(line)) = read_stdin_command() else {
            return Err("missing information102 choice".into());
        };
        match serde_json::from_str::<Choice>(&line).map_err(|e| e.to_string())? {
            Choice::Stop {cmd, action} if cmd == "information102_choice" && safe_actions.contains(&action) => {
                return Ok(Outcome { chosen:action, steps, terminal,
                    receipt:json!({"max_visits":request.max_visits,"chosen":action,"batches":batches}) });
            }
            Choice::Batch {cmd, actions} if cmd == "information102_choice" => {
                let indices = validate_pair(es, safe, bd, actions, k, request.max_visits)?;
                let (logical, physical) = (ev.calls, ev.physical);
                let mut visits = Vec::with_capacity(2);
                for idx in indices {
                    let v = visit(root, idx, ev)?;
                    terminal += u32::from(v["terminal"].as_bool().unwrap());
                    paths.push(v["path"].clone());
                    steps.push(json!([v["action"],v["root_return"],v["terminal"],ev.calls,ev.physical]));
                    visits.push(v);
                }
                let calls = ev.calls-logical;
                let evals = ev.physical-physical;
                batches.push(json!({"k_before":k,"k_after":k+2,"actions":actions,"visits":visits,
                                    "logical":calls,"physical":evals,"cache_hits":calls-evals}));
            }
            _ => return Err("invalid information102 choice".into()),
        }
    }
}

pub(super) struct Anchor103 {
    pub(super) chosen:u16,
    pub(super) steps:Vec<Value>,
    pub(super) paths:Vec<Vec<u16>>,
    pub(super) terminal:u32,
    pub(super) receipt:Value,
}

// First child visit already exists. Select one legal opponent reply using its
// frozen prior and zero-query shallow proof intervals. No new evaluator call
// is hidden in reply selection. Two plies preserve the root-actor sign.
fn reply_visit105(root: &mut Node, idx: usize, ev: &mut External) -> Result<Value, String> {
    let e = &mut root.edges.as_mut().unwrap()[idx];
    let child = e.child.as_mut().ok_or("reply105 requires expanded child")?;
    let Some(edges) = child.edges.as_mut() else {
        return Ok(json!({"action":e.m,"status":"terminal_child","physical":0,"logical":0}));
    };
    let t = Instant::now();
    let board:Vec<u8>=(0..49).map(|m| {
        let (own,opp)=if child.p==1 {(child.a,child.b)} else {(child.b,child.a)};
        if own>>m&1!=0 {1} else if opp>>m&1!=0 {2} else {0}
    }).collect();
    let proof=pf::probe(&board,7,3,0)?;
    let ns=t.elapsed().as_nanos() as u64;
    let bounds=&proof["bounds"];
    let safe:Vec<_>=edges.iter().filter(|x| k52_bound(bounds,x.m).1 > -1.0).map(|x|x.m).collect();
    let priors:Vec<_>=edges.iter().map(|x|json!([x.m,x.prior])).collect();
    let Some(j)=edges.iter().enumerate().filter(|(_,x)|safe.contains(&x.m))
        .max_by(|(_,a),(_,b)|a.prior.total_cmp(&b.prior).then_with(||b.m.cmp(&a.m))).map(|(j,_)|j) else {
        return Ok(json!({"action":e.m,"status":"all_proven_losing","physical":0,"logical":0,
          "proof":proof,"proof_ns":ns,"safe":safe,"priors":priors}));
    };
    let r=&mut edges[j];
    if r.n!=0 || r.child.is_some() || e.n!=1 {return Err("reply105 requires a fresh reply after one visit".into())}
    let before=(e.n,e.w);let rb=(r.n,r.w);
    let (logical,physical)=(ev.calls,ev.physical);
    let grand=r.child.insert(Box::new(Node::child(child.a,child.b,child.p,r.m,&child.recent)));
    let (value,terminal)=grand.expand(ev)?;
    r.n+=1;r.w-=value;
    e.n+=1;e.w+=value;
    let calls=ev.calls-logical;let evals=ev.physical-physical;
    Ok(json!({"action":e.m,"status":"observed","reply":r.m,"root_return":value,
      "terminal":terminal,"path":[e.m,r.m],"before":before,"after":[e.n,e.w],
      "reply_before":rb,"reply_after":[r.n,r.w],"logical":calls,"physical":evals,
      "cache_hits":calls-evals,"proof":proof,"proof_ns":ns,"safe":safe,"priors":priors}))
}

// This function is reachable only after the parent has actually elected to stop at k=0.
pub(super) fn anchor103(mut snapshot:Value,b:u16,root:&mut Node,safe:&[bool],
    bd:&Value,ev:&mut External,reply105:bool)->Result<Option<Anchor103>,String>{
    let es=root.edges.as_ref().unwrap();
    if es.iter().any(|e|e.n!=0){return Err("anchor103 requires first returns".into())}
    let eligible=|e:&Edge,ok:bool| {let(l,u)=k52_bound(bd,e.m);ok&&l<u};
    if !es.iter().zip(safe).any(|(e,&ok)|e.m==b&&eligible(e,ok)){return Ok(None)}
    let r=match es.iter().zip(safe).filter(|(e,ok)|e.m!=b&&eligible(e,**ok))
        .map(|(e,_)|e).max_by(|a,b|a.prior.total_cmp(&b.prior).then_with(||b.m.cmp(&a.m))){
        Some(e)=>e.m,None=>return Ok(None)
    };
    let pair=[b,r];
    let indices=validate_pair(es,safe,bd,pair,0,2)?;
    let before=ev.physical;
    snapshot["type"]=json!("anchor103_mid");snapshot["pair"]=json!(pair);
    emit_stdout_json_value(&snapshot);
    let Some(ServerCommandInput::Json(line))=read_stdin_command() else{return Err("missing anchor103 choice".into())};
    #[derive(Deserialize)]#[serde(deny_unknown_fields)]
    struct Buy{cmd:String,buy:bool,#[serde(default,rename="move")]action:Option<u16>}
    let q:Buy=serde_json::from_str(&line).map_err(|e|e.to_string())?;
    if q.cmd!="anchor103_choice"{return Err("invalid anchor103 command".into())}
    let mut steps=vec![];let mut paths=vec![];let mut visits=vec![];let mut terminal=0;
    let mut replies105=vec![];
    let chosen=if q.buy{
        if q.action.is_some(){return Err("anchor103 buy cannot also choose".into())}
        for idx in indices{
            let v=visit(root,idx,ev)?;
            terminal+=u32::from(v["terminal"].as_bool().unwrap());
            paths.push(serde_json::from_value::<Vec<u16>>(v["path"].clone()).map_err(|e|e.to_string())?);
            steps.push(json!([v["action"],v["root_return"],v["terminal"],ev.calls,ev.physical]));
            visits.push(v);
        }
        if reply105 {
            for idx in indices {
                let v=reply_visit105(root,idx,ev)?;
                if v["status"]=="observed" {
                    terminal+=u32::from(v["terminal"].as_bool().unwrap());
                    paths.push(serde_json::from_value::<Vec<u16>>(v["path"].clone()).map_err(|e|e.to_string())?);
                    steps.push(json!([v["action"],v["root_return"],v["terminal"],ev.calls,ev.physical]));
                }
                replies105.push(v);
            }
        }
        let mut observation=json!({"type":"anchor103_observed","pair":pair,"history":snapshot["history"],"visits":visits,"physical":ev.physical});
        if reply105 {observation["replies105"]=json!(replies105);}
        emit_stdout_json_value(&observation);
        let Some(ServerCommandInput::Json(line))=read_stdin_command() else{return Err("missing anchor103 readout".into())};
        #[derive(Deserialize)]#[serde(deny_unknown_fields)]
        struct Readout{cmd:String,#[serde(rename="move")]action:u16}
        let x:Readout=serde_json::from_str(&line).map_err(|e|e.to_string())?;
        if x.cmd!="anchor103_readout"||!pair.contains(&x.action){return Err("invalid anchor103 readout".into())}
        x.action
    }else{
        q.action.filter(|m|pair.contains(m)).ok_or("invalid anchor103 stop")?
    };
    let mut receipt=json!({"pair":pair,"parent":b,"chosen":chosen,
        "bought":q.buy,"physical_before":before,"physical_after":ev.physical,"visits":visits});
    if reply105 {receipt["replies105"]=json!(replies105);}
    Ok(Some(Anchor103{chosen,steps,paths,terminal,receipt}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reply105_depth_two_sign_and_cache() {
        let mut ev=External {calls:0,physical:0,traced:false,trace:vec![],keys:vec![],hits:vec![],cache:Some(ExactCache54::default())};
        let mut root=Node::new(0,0,1);root.recent=Some(Recent82::new());
        let mut child=Node::child(0,0,1,0,&root.recent);
        child.edges=Some((1..49).map(|m|Edge{m,n:0,w:0.0,prior:1.0/48.0,child:None}).collect());
        let grand=Node::child(child.a,child.b,child.p,1,&child.recent);
        let key=(grand.a,grand.b,grand.p,(2..49).collect(),grand.recent);
        ev.cache.as_mut().unwrap().insert(key,(vec![1.0/47.0;47],0.375));
        root.edges=Some(vec![Edge{m:0,n:1,w:-0.125,prior:1.0,child:Some(Box::new(child))}]);
        let v=reply_visit105(&mut root,0,&mut ev).unwrap();
        assert_eq!(v["path"],json!([0,1]));
        assert_eq!(v["root_return"],0.375);
        assert_eq!(v["reply_after"],json!([1,-0.375]));
        assert_eq!(v["after"],json!([2,0.25]));
        assert_eq!((ev.calls,ev.physical),(1,0));
        assert_eq!(v["cache_hits"],1);
        assert!(reply_visit105(&mut root,0,&mut ev).is_err());
    }

    #[test]
    fn information102_rejects_unsafe_and_fixed_pair_before_search() {
        let edges: Vec<_> = (0..4).map(|m| Edge {m, n:0, w:0.0, prior:0.25, child:None}).collect();
        let bd = json!([[0,-1,1],[1,-1,-1],[2,0,0],[3,-1,1]]);
        let safe = [true,false,true,true];
        assert_eq!(validate_pair(&edges,&safe,&bd,[0,3],0,2),Ok([0,3]));
        for bad in [[0,0],[0,1],[0,2],[0,49]] {
            assert!(validate_pair(&edges,&safe,&bd,bad,0,2).is_err());
        }
        assert!(validate_pair(&edges,&safe,&bd,[0,3],2,2).is_err());
    }

    #[test]
    fn information102_direct_cache_and_terminal_signed_returns() {
        let mut ev = External {calls:0,physical:0,traced:false,trace:vec![],keys:vec![],
                               hits:vec![],cache:Some(ExactCache54::default())};
        let mut node = Node::new(0,0,1);
        node.recent = Some(Recent82::new());
        node.edges = Some(vec![Edge {m:0,n:2,w:1.0,prior:1.0,child:None}]);
        let child = Node::child(0,0,1,0,&node.recent);
        let key = (1,0,-1,(1..49).collect(),child.recent);
        let tiny = f64::EPSILON/8.0;
        ev.cache.as_mut().unwrap().insert(key,(vec![1.0/48.0;48],-tiny));
        let r = visit(&mut node,0,&mut ev).unwrap();
        assert_eq!(r["root_return"],tiny);
        assert_eq!(r["after"],json!([3,1.0]));
        assert_eq!(r["cache_hits"],1);
        assert_eq!((ev.calls,ev.physical),(1,0));
        node.a = 7;
        node.edges = Some(vec![Edge {m:3,n:0,w:0.0,prior:1.0,child:None}]);
        let r = visit(&mut node,0,&mut ev).unwrap();
        assert_eq!(r["terminal"],true);
        assert_eq!(r["root_return"],1.0);
        assert_eq!(r["logical"],0);
        assert_eq!((ev.calls,ev.physical),(1,0));
    }
}
