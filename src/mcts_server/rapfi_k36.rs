use super::*;
use crate::mcts::four_axis::Hooks;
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
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request36{cmd:String,history:Vec<u16>,cap:Option<u32>,horizons:Option<[u32;8]>,lock:bool,seed:u64,#[serde(default)]trace:bool,#[serde(default)]pre_gate84:bool,#[serde(default)]budget88:bool,#[serde(default)]post93:bool,#[serde(default)]probe94:bool,#[serde(default)]target98:Option<[u16;2]>,#[serde(default)]target98_direct:bool,#[serde(default)]target99:Option<[u8;2]>,#[serde(default)]resident100:Option<Resident100Req>}
fn valid_cap(h:u32)->bool{matches!(h,80|96|112|128|256)}
fn inner(line:&str)->Result<Value,String>{
    let started=Instant::now();let q:Request36=serde_json::from_str(line).map_err(|e|e.to_string())?;
    let k53=q.cmd=="research_rapfi_k53";let k52=q.cmd=="research_rapfi_k52";let hybrid=matches!(q.cmd.as_str(),"research_rapfi_k47"|"research_rapfi_k48")||k52||k53;
    let ext=q.budget88&&q.cmd=="research_rapfi_k48";
    if let Some(z)=&q.resident100 {
        if !ext||q.cap!=Some(64)||!q.lock||q.horizons.is_some()||q.post93||q.probe94||q.trace||q.target98.is_some()||q.target98_direct||q.target99.is_some()||!z.valid(){return Err("invalid resident100 request".into());}
    }
    if let Some([mode,mask])=q.target99{
        if !ext||q.cap!=Some(64)||!q.lock||q.horizons.is_some()||q.post93||q.probe94||q.trace||q.target98.is_some()||q.target98_direct||!(1..=4).contains(&mode)||mask>15{return Err("invalid resident99 mode/mask".into());}
    }
    if q.target98_direct&&q.target98.is_none(){return Err("target98_direct requires target98".into());}
    if let Some([buy,switch])=q.target98{
        if !ext||q.cap!=Some(64)||!q.lock||q.horizons.is_some()||q.post93||q.probe94||q.trace||buy>15||switch>255{return Err("invalid target98 requires locked K48 cap64 and bounded masks".into());}
    }
    if q.budget88&&!ext{return Err("budget88 requires K48".into());}
    if q.probe94&&(!ext||q.cap!=Some(64)||!q.lock||q.horizons.is_some()||q.post93){return Err("invalid probe94 requires locked K48 cap64 and no post93".into())}
    if q.post93&&(!ext||q.cap!=Some(64)||!q.lock||q.horizons.is_some()){return Err("invalid post93 requires locked K48 cap64".into())}
    if ext&&(!q.lock||q.cap.is_some_and(|h|!matches!(h,64|80|96))||q.horizons.is_some_and(|hs|hs.iter().any(|h|!matches!(h,64|80|96)))){return Err("invalid budget88 cap/table".into());}
    if hybrid&&!k52&&!k53&&!ext&&((q.cmd=="research_rapfi_k47"&&q.cap!=Some(128))||(q.cmd=="research_rapfi_k48"&&!q.cap.is_some_and(|v|matches!(v,80|96|112|128)))||!q.lock||q.horizons.is_some()){return Err("K47 Rapfi requires locked128".into());}
    if (!hybrid&&q.cmd!="research_rapfi_k36")||q.history.len()>224{return Err("bad K36 request".into());}
    if q.pre_gate84&&!k53{return Err("pre_gate84 requires K53".into());}
    if k53&&(!q.lock||q.cap!=Some(96)||q.horizons.is_some()){return Err("invalid K53 Rapfi target".into());}
    if k52&&(!q.lock||!(q.cap.is_some_and(|v|matches!(v,104|112))&&q.horizons.is_none()||q.cap.is_none()&&q.horizons==Some([128,128,128,128,96,96,96,96]))){return Err("invalid K52 Rapfi cap".into());}
    if q.cap.is_some()==q.horizons.is_some()||q.cap.is_some_and(|h|!valid_cap(h)&&!(k52&&h==104)&&!(ext&&h==64))||q.horizons.is_some_and(|hs|hs.iter().any(|h|!valid_cap(*h)&&!(ext&&*h==64)))||q.horizons.is_some()&&!q.lock{return Err("bad K36 options".into());}
    let(mut cap,locked,threads)=(q.cap.unwrap_or(256),q.lock,1usize);
    let eval=session().lock().unwrap().as_ref().cloned().ok_or("session not open")?;
    let mut s=Gomoku15::new(GomokuVariant::Freestyle);
    for &m in &q.history{if m>=225||s.is_terminal()||!s.legal_moves().contains(&m){return Err("illegal history".into());}s=s.apply_move(m);}
    if s.is_terminal(){return Err("terminal root".into());}
    let t=Instant::now();let proof=super::k34::scan(s.board_as_12(),if s.current_player()==1{1}else{2});
    let proof_us=t.elapsed().as_micros();
    let mut out=json!({"schema":"quartz_rapfi_k36_v1","history":q.history,"request_mask":0,"table":Value::Null,"requested_cap":q.cap,"horizons":q.horizons,"locked":locked,"seed":q.seed,"cap":cap,"threads":threads,
        "player":s.current_player(),"proof":proof,"proof_us":proof_us});
    if hybrid{out["partial"]=Value::Null;out["original_move"]=Value::Null;out["replacement"]=json!(false);}
    if let Some(m)=proof["gate"].as_u64(){
        out["best"]=json!(m);out["cause"]=proof["kind"].clone();out["visits"]=json!(0);out["NN_calls"]=json!(0);
        out["root_eval"]=Value::Null;out["initial"]=Value::Null;out["prefix"]=Value::Null;out["waves"]=json!([]);out["result"]=Value::Null;
        out["hooks"]=Value::Null;out["cap"]=json!(q.cap.unwrap_or(128));out["probe"]=Value::Null;out["probe_wave"]=Value::Null;out["bin"]=Value::Null;out["selected_mask"]=Value::Null;out["bridge_wait_ns"]=json!(0);out["eval_ipc_ns"]=json!(0);out["whole_us"]=json!(started.elapsed().as_micros());return Ok(out)
    }
    if hybrid{
        let p=if s.current_player()==1{1}else{2};
        let b:Vec<u8>=s.board_as_12().iter().map(|&x|if x==0{0}else if x==p{1}else{2}).collect();
        let part=crate::mcts_server::k47_proof::combined(&b,15)?;
        if !part["cold"]["receipt"]["gate"].is_null(){return Err("K34/K47 common gate mismatch".into());}
        out["partial"]=part;
        if let Some(m)=out["partial"]["cert"].as_u64(){
            out["best"]=json!(m);out["cause"]=json!("PARTIAL47");out["visits"]=json!(0);out["NN_calls"]=json!(0);
            out["root_eval"]=Value::Null;out["initial"]=Value::Null;out["prefix"]=Value::Null;out["probe"]=Value::Null;out["result"]=Value::Null;
            out["waves"]=json!([]);out["hooks"]=Value::Null;out["bin"]=Value::Null;out["selected_mask"]=Value::Null;
            out["bridge_wait_ns"]=json!(0);out["eval_ipc_ns"]=json!(0);out["certificate_checks"]=json!(0);
            out["whole_us"]=json!(started.elapsed().as_micros());return Ok(out)
        }
    }
    eval.0.lock().unwrap().reset()?;
    let mut cfg=gomoku15_quartz(GomokuVariant::Freestyle).with_seed(q.seed);
    cfg.root_forced_win=false;cfg.exact_terminal_value=false;cfg.fpu_reduction=0.;cfg.dirichlet=None;cfg.temperature=0.;
    cfg.vl_mode=crate::mcts::parallel::VlMode::Disabled;cfg.gvoc=None;cfg.quartz=None;
    let engine=MctsEngine::new(s.clone(),eval.clone(),cfg.clone());let init=engine.four_axis_snapshot();
    assert_eq!(engine.evaluator_call_count(),1);
    let mut hook=Hooks::new_modes(0,0,0,false).with_k34_rapfi(q.trace);
    let a=engine.four_axis_k26_budget(15,16,1,false,&hook);let mid=engine.four_axis_snapshot();
    let prefix=json!({"budget":a,"result":mid,"hooks":hook.k25_report(false)});
    hook.set_k25_mask(0);
    let mut probe=None;
    out["selected_mask"]=json!(0);
    let mut waves=Vec::new();let mut cause="VISIT_CAP";let mut certificate_checks=0u64;let mut post93=None;let mut probe94=None;
    loop{
        let (n,nn,_)=engine.k34_progress();
        if probe.is_none()&&(n>=32||nn>=32){
            assert!(n<=39&&n+1<80-n);
            let r=engine.four_axis_snapshot();let best=r["best"].as_u64().unwrap();
            let prior=r["candidates"][0][0].as_u64().unwrap();
            let anchor=prefix["result"]["best"].as_u64().unwrap();
            let d=engine.vote_min_distance();
            let bin=usize::from(prior!=best)+2*usize::from(anchor!=best)+4*usize::from(d.is_none_or(|d|d>=8));
            if let Some(hs)=q.horizons{cap=hs[bin];}
            if q.probe94{
                let pre=json!({"type":"rapfi94_prefix","history":q.history,"seed":q.seed,"result":r,"anchor":anchor,"distance":d,"root_nn":nn,"visits":n,"wave":waves.len(),"bounds":out["partial"]["bounds"],"bin":bin});
                emit_stdout_json_value(&pre);
                let Some(ServerCommandInput::Json(line))=read_stdin_command() else{return Err("missing probe94 choice".into())};
                #[derive(Deserialize)]#[serde(deny_unknown_fields)]struct Choice94{cmd:String,buy:bool}
                let c:Choice94=serde_json::from_str(&line).map_err(|e|e.to_string())?;
                if c.cmd!="rapfi94_choice"{return Err("bad probe94 choice".into())}
                if c.buy{cap=96;}
                probe94=Some(json!({"prefix":pre,"buy":c.buy}));
            }
            probe=Some(r);out["bin"]=json!(bin);out["probe_wave"]=json!(waves.len());out["cap"]=json!(cap);
        }
        // Stop only when the entire finite remaining visit allowance cannot change winner.
        let d=engine.vote_min_distance();
        let stop=if nn>=cap as u64{Some("NN_TARGET")}else if n>=cap{Some("VISIT_CAP")}else{
            let certified=engine.vote_certificate_quiescent(cap);certificate_checks+=1;
            assert_eq!(certified,d.is_none_or(|x|x>cap-n));
            if locked&&certified{Some("VOTE_LOCK")}else{None}
        };
        if let Some(reason)=stop{
            if q.post93&&post93.is_none(){
                let r=engine.four_axis_snapshot();
                let pre=json!({"type":"rapfi93_prefix","history":q.history,"seed":q.seed,"result":r,"probe":probe.as_ref().expect("probe"),"distance":d,"root_nn":nn,"visits":n,"wave":waves.len(),"cause":reason,"bounds":out["partial"]["bounds"],"bin":out["bin"]});
                emit_stdout_json_value(&pre);
                let Some(ServerCommandInput::Json(line))=read_stdin_command() else{return Err("missing post93 choice".into())};
                #[derive(Deserialize)]#[serde(deny_unknown_fields)]struct Choice93{cmd:String,buy:bool}
                let c:Choice93=serde_json::from_str(&line).map_err(|e|e.to_string())?;
                if c.cmd!="rapfi93_choice"{return Err("bad post93 choice".into())}
                post93=Some(json!({"prefix":pre,"buy":c.buy}));
                if c.buy{cap=96;out["cap"]=json!(cap);continue}
            }
            cause=reason;break
        }
        let v=(cap-n).min(8);let t=Instant::now();
        let budget=engine.four_axis_k26_budget(cap as u64-nn,v,threads,false,&hook);
        let (pn,pc,pb)=engine.k34_progress();
        waves.push(json!({"before_n":n,"before_nn":nn,"before_d":d,"budget":budget,
            "after_n":pn,"after_nn":pc,"after_best":pb,"after_d":engine.vote_min_distance(),"step_us":t.elapsed().as_micros()}));
    }
    if let Some(z)=post93{out["post93"]=z;}
    if let Some(z)=probe94{out["probe94"]=z;}
    out["certificate_checks"]=json!(certificate_checks);
    out["probe"]=probe.expect("common probe completed");
    let result=engine.four_axis_snapshot();let best=result["best"].as_u64().ok_or("missing best")?;
    let (calls,ipc,wait,first)={let b=eval.0.lock().unwrap();(b.calls,b.elapsed_ns,b.wait_ns,b.first.as_ref().ok_or("missing root NN")?.json())};
    assert_eq!(calls,engine.evaluator_call_count());assert!(calls<=cap as u64);
    let visits=result["root_n"].as_u64().unwrap();assert!(visits<=cap as u64);
    let mut chosen=best;
    if hybrid{
        let candidates=result["candidates"].as_array().ok_or("missing candidates")?;
        let edges=result["edges"].as_array().ok_or("missing edges")?;
        let vs:Vec<(u16,u32)>=candidates.iter().enumerate().map(|(i,c)|(c[0].as_u64().unwrap() as u16,edges.get(i).map(|e|{assert_eq!(e["move"],c[0]);e["n"].as_u64().unwrap() as u32}).unwrap_or(0))).collect();
        chosen=crate::mcts_server::k47_proof::replace(best as u16,&vs,&out["partial"]["bounds"],15) as u64;
        out["original_move"]=json!(best);out["replacement"]=json!(chosen!=best);
    }
    if let Some([mode,mask])=q.target99{
        let incumbent=chosen;
        let d=engine.vote_min_distance();
        let bd=out["partial"]["bounds"].as_array().unwrap();
        let bound=|m:u64|{let a=bd.iter().find(|r|r[0]==m).unwrap();[a[1].as_f64().unwrap(),a[2].as_f64().unwrap()]};
        let candidates=result["candidates"].as_array().unwrap();let es=result["edges"].as_array().unwrap();
        let prior=candidates[0][0].as_u64().unwrap();
        let n=|m:u64|es.iter().find(|e|e["move"]==m).map(|e|e["n"].as_u64().unwrap()).unwrap_or(0);
        let rival=candidates.iter().filter(|c|{let m=c[0].as_u64().unwrap();m!=incumbent&&bound(m)[1]> -1.&&bound(m)[1]>bound(incumbent)[0]})
            .max_by(|a,b|{let x=a[0].as_u64().unwrap();let y=b[0].as_u64().unwrap();n(x).cmp(&n(y)).then(a[1].as_f64().unwrap().total_cmp(&b[1].as_f64().unwrap())).then(y.cmp(&x))})
            .map(|c|c[0].as_u64().unwrap());
        let cell=usize::from(prior!=incumbent)+2*usize::from(d.is_some_and(|v|v<=8));
        if let Some(r)=rival.filter(|_|mask&(1<<cell)!=0){
            let mut z=engine.resident_pair99(incumbent as usize,r as usize,mode,[bound(incumbent),bound(r)],true);
            chosen=z["chosen"].as_u64().unwrap();
            if mode==4{
                let a=&z["after"];let es=a["edges"].as_array().unwrap();
                let vs:Vec<(u16,u32)>=candidates.iter().enumerate().map(|(i,c)|(c[0].as_u64().unwrap() as u16,es.get(i).map(|e|{assert_eq!(e["move"],c[0]);e["n"].as_u64().unwrap() as u32}).unwrap_or(0))).collect();
                chosen=crate::mcts_server::k47_proof::replace(chosen as u16,&vs,&out["partial"]["bounds"],15) as u64;
            }
            z["played"]=json!(chosen);z["cell"]=json!(cell);z["mask"]=json!(mask);
            assert_eq!(eval.0.lock().unwrap().calls-calls,z["extra"].as_u64().unwrap());
            out["resident99"]=z;
        }else{
            out["resident99"]=json!({"mode":mode,"mask":mask,"cell":cell,"incumbent":incumbent,"rival":rival,"played":incumbent,"extra":0,"inactive":true});
        }
        out["physical_nn"]=json!(eval.0.lock().unwrap().calls);
    }
    if let Some(z)=&q.resident100 {
        let incumbent=chosen;let d=engine.vote_min_distance();
        let bd=out["partial"]["bounds"].as_array().unwrap();
        let bound=|m:u64|{let a=bd.iter().find(|r|r[0]==m).unwrap();[a[1].as_f64().unwrap(),a[2].as_f64().unwrap()]};
        let candidates=result["candidates"].as_array().unwrap();let es=result["edges"].as_array().unwrap();
        let prior=candidates[0][0].as_u64().unwrap();
        let n=|m:u64|es.iter().find(|e|e["move"]==m).map(|e|e["n"].as_u64().unwrap()).unwrap_or(0);
        let rival=candidates.iter().filter(|c|{let m=c[0].as_u64().unwrap();m!=incumbent&&bound(m)[1]> -1.&&bound(m)[1]>bound(incumbent)[0]})
            .max_by(|a,b|{let x=a[0].as_u64().unwrap();let y=b[0].as_u64().unwrap();n(x).cmp(&n(y)).then(a[1].as_f64().unwrap().total_cmp(&b[1].as_f64().unwrap())).then(y.cmp(&x))})
            .map(|c|c[0].as_u64().unwrap());
        let cell=usize::from(prior!=incumbent)+2*usize::from(d.is_some_and(|v|v<=8));
        let delta=z.cell_deltas.map(|x|x[cell]).unwrap_or(z.delta);
        if let Some(r)=rival.filter(|_|z.mask&(1<<cell)!=0){
            let mut v=engine.resident_pair102(incumbent as usize,r as usize,delta,z.guard_delta,z.guard,z.audit,[bound(incumbent),bound(r)],true,z.completion102.as_deref());
            chosen=v["chosen"].as_u64().unwrap();v["played"]=json!(chosen);v["cell"]=json!(cell);v["mask"]=json!(z.mask);
            assert_eq!(eval.0.lock().unwrap().calls-calls,v["extra"].as_u64().unwrap());out["resident100"]=v;
        }else{out["resident100"]=json!({"delta":delta,"guard":z.guard,"audit":z.audit,"mask":z.mask,"cell":cell,"incumbent":incumbent,"rival":rival,"played":incumbent,"extra":0,"inactive":true});}
        if let Some(gd)=z.guard_delta{out["resident100"]["guard_delta"]=json!(gd);out["resident100"]["policy"]=json!("guard returns incumbent; purchased states use readout delta");}
        out["physical_nn"]=json!(eval.0.lock().unwrap().calls);
    }
    if let Some([buy_mask,switch_mask])=q.target98{
        let incumbent=chosen;
        let d=engine.vote_min_distance();
        let bd=out["partial"]["bounds"].as_array().unwrap();
        let bound=|m:u64|{let r=bd.iter().find(|r|r[0]==m).unwrap();(r[1].as_f64().unwrap(),r[2].as_f64().unwrap())};
        let candidates=result["candidates"].as_array().unwrap();let es=result["edges"].as_array().unwrap();
        let prior=candidates[0][0].as_u64().unwrap();
        let n=|m:u64|es.iter().find(|e|e["move"]==m).map(|e|e["n"].as_u64().unwrap()).unwrap_or(0);
        let rival=candidates.iter().filter(|c|{let m=c[0].as_u64().unwrap();m!=incumbent&&bound(m).1> -1.&&bound(m).1>bound(incumbent).0})
            .max_by(|a,b|{let x=a[0].as_u64().unwrap();let y=b[0].as_u64().unwrap();n(x).cmp(&n(y)).then(a[1].as_f64().unwrap().total_cmp(&b[1].as_f64().unwrap())).then(y.cmp(&x))})
            .map(|c|c[0].as_u64().unwrap());
        let cell=usize::from(prior!=incumbent)+2*usize::from(d.is_some_and(|v|v<=8));
        let requested=rival.is_some()&&buy_mask&(1<<cell)!=0;
        let direct=q.target98_direct&&requested&&switch_mask&(3<<(2*cell))==(3<<(2*cell));
        let buy=requested&&!direct;
        let mut children=Vec::new();let mut vals=Vec::new();let mut post=None;let mut switched=false;
        if let Some(r)=rival.filter(|_|buy){
            for m in [incumbent,r]{
                let(l,u)=bound(m);
                if l==u{children.push(json!({"raw":l,"nn":0,"visits":0,"exact":true}));vals.push(l);continue;}
                let child=s.apply_move(m as u16);
                if child.is_terminal(){let raw=-child.outcome() as f64;vals.push(raw.clamp(l,u));children.push(json!({"raw":raw,"nn":0,"visits":0,"terminal":true}));continue;}
                let e=MctsEngine::new(child,eval.clone(),cfg.clone());
                let mut h=Hooks::new_modes(0,0,0,false).with_k34_rapfi(false);h.set_k25_mask(0);
                let z=e.four_axis_k26_budget(2,2,1,false,&h);
                let snap=e.four_axis_snapshot();let n=snap["root_n"].as_u64().unwrap();assert!(n>0&&n<=2);
                let raw=-snap["edges"].as_array().unwrap().iter().map(|x|x["w"].as_f64().unwrap()).sum::<f64>()/n as f64;
                let nn=e.evaluator_call_count();assert_eq!(nn,1+z["used_nn"].as_u64().unwrap());assert!(nn<=3);
                children.push(json!({"raw":raw,"nn":nn,"visits":n,"edges":snap["edges"],"budget":z}));
                vals.push(raw.clamp(l,u));
            }
            let c=2*cell+usize::from(vals[1]>vals[0]);post=Some(c);
            switched=switch_mask&(1<<c)!=0;
            if switched{chosen=r;}
        }
        if direct{chosen=rival.unwrap();switched=true;}
        let physical=eval.0.lock().unwrap().calls;let extra=physical-calls;
        assert_eq!(extra,children.iter().map(|x|x["nn"].as_u64().unwrap()).sum::<u64>());assert!(extra<=6);
        out["physical_nn"]=json!(physical);
        out["target98"]=json!({"incumbent":incumbent,"rival":rival,"prior":prior,"distance":d,"cell":cell,"post":post,"buy":buy,"switched":switched,"values":vals,"children":children,"extra_nn":extra,"n_inc":n(incumbent),"n_rival":rival.map(n),"buy_mask":buy_mask,"switch_mask":switch_mask});
        if direct{out["target98"]["direct"]=json!(true);}
    }
    if k53{
        out["physical_nn"]=json!(calls);
        let d=engine.vote_min_distance().unwrap_or(u32::MAX);
        let prior=result["candidates"][0][0].as_u64().unwrap();
        if d<=8&&prior!=best{
            let t=Instant::now();
            let bd=out["partial"]["bounds"].as_array().unwrap();
            let bound=|m:u64|{let r=bd.iter().find(|r|r[0]==m).unwrap();(r[1].as_f64().unwrap(),r[2].as_f64().unwrap())};
            let candidates=result["candidates"].as_array().unwrap();let es=result["edges"].as_array().unwrap();
            let rival=candidates.iter().enumerate().filter(|(_,c)|{let m=c[0].as_u64().unwrap();m!=chosen&&bound(m).1!=-1.0}).max_by_key(|(i,_)|(es.get(*i).map(|e|e["n"].as_u64().unwrap()).unwrap_or(0),*i)).map(|(_,c)|c[0].as_u64().unwrap());
            let rival=rival.filter(|m|bound(chosen).1!=-1.0&&bound(chosen).0<bound(*m).1);
            let incumbent=chosen;let mut vals=Vec::new();let mut children=Vec::new();
            let mut purchase=true;let mut purchase_receipt=None;
            if q.pre_gate84 {
                if let Some(b)=rival{
                    let n=|m:u64|es.iter().find(|e|e["move"]==m).map(|e|e["n"].as_u64().unwrap()).unwrap_or(0);
                    let pre=json!({"type":"rapfi84_prefix","history":q.history,"seed":q.seed,"incumbent":incumbent,"rival":b,"distance":d,"prior_best":prior,"root_nn":calls,"visits":visits,"n_inc":n(incumbent),"n_rival":n(b),"bounds_inc":bound(incumbent),"bounds_rival":bound(b)});
                    emit_stdout_json_value(&pre);
                    let Some(ServerCommandInput::Json(line))=read_stdin_command() else{return Err("missing rapfi84 purchase".into())};
                    #[derive(Deserialize)]#[serde(deny_unknown_fields)]
                    struct Choice84{cmd:String,buy:bool}
                    let c:Choice84=serde_json::from_str(&line).map_err(|e|e.to_string())?;
                    if c.cmd!="rapfi84_choice"{return Err("bad rapfi84 purchase".into())}
                    purchase=c.buy;purchase_receipt=Some(json!({"prefix":pre,"buy":purchase}));
                }
            }
            if let Some(b)=rival.filter(|_|purchase){
                for m in [chosen,b]{
                    let(l,u)=bound(m);
                    if l==u{children.push(Value::Null);vals.push(l);continue}
                    let child=s.apply_move(m as u16);
                    if child.is_terminal(){let raw=-child.outcome() as f64;vals.push(raw.clamp(l,u));children.push(json!({"raw":raw,"nn":0,"visits":0,"terminal":true,"edges":[]}));continue}
                    let e=MctsEngine::new(child,eval.clone(),cfg.clone());
                    let mut h=Hooks::new_modes(0,0,0,false).with_k34_rapfi(false);
                    h.set_k25_mask(0);
                    let z=e.four_axis_k26_budget(5,5,1,false,&h);
                    let snap=e.four_axis_snapshot();let n=snap["root_n"].as_u64().unwrap();assert_eq!(n,5);
                    let raw=-snap["edges"].as_array().unwrap().iter().map(|x|x["w"].as_f64().unwrap()).sum::<f64>()/5.0;
                    let nn=e.evaluator_call_count();assert_eq!(nn,1+z["used_nn"].as_u64().unwrap());assert!(nn<=6);
                    children.push(json!({"raw":raw,"nn":nn,"visits":n,"terminal":false,"edges":snap["edges"],"root_w":snap["root_w"],"budget":z}));
                    vals.push(raw.clamp(l,u));
                }
                if vals[1]>vals[0]{chosen=b;}
            }
            let physical=eval.0.lock().unwrap().calls;let extra=physical-calls;assert!(extra<=12);
            if let Some(receipt)=purchase_receipt{out["purchase84"]=receipt;}
            out["physical_nn"]=json!(physical);
            if purchase{out["target"]=json!({"incumbent":incumbent,"rival":rival,"chosen":chosen,"children":children,"values":vals,"extra_nn":extra,"distance":d,"prior_best":prior,"wall_ns":t.elapsed().as_nanos() as u64});}else{assert_eq!(extra,0);}
        }
    }
    out["best"]=json!(chosen);out["cause"]=json!(cause);out["NN_calls"]=json!(calls);out["visits"]=json!(visits);
    out["root_eval"]=first;out["initial"]=init;out["prefix"]=prefix;out["waves"]=json!(waves);out["result"]=result;
    out["hooks"]=hook.k25_report(q.trace);out["eval_ipc_ns"]=json!(ipc);out["bridge_wait_ns"]=json!(wait);
    if k53{let b=eval.0.lock().unwrap();out["total_eval_ipc_ns"]=json!(b.elapsed_ns);out["total_bridge_wait_ns"]=json!(b.wait_ns);}out["whole_us"]=json!(started.elapsed().as_micros());
    Ok(out)
}
pub(super) fn handle(line:&str)->Value{match inner(line){Ok(v)=>v,Err(e)=>json!({"error":e})}}
