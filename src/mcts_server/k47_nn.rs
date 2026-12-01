// Opt-in serial 7x7 reference-PUCT substrate with external frozen NN evaluation.
// Not the generic parallel MctsEngine or training path.
use super::*;
use super::k47_proof::{self as pf,FULL,won};
use serde::Deserialize;
use serde_json::{json,Value};
#[path="../mcts/geometry7.rs"]
mod geometry7;
#[path="frontier75.rs"]
mod frontier75;
#[path="evolve_native76.rs"]
mod evolve_native76;
#[path="geom89.rs"]
mod geom89;
#[path="options96.rs"]
mod options96;
#[path="readout101.rs"]
mod readout101;
#[path="info102.rs"]
mod info102;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Req{cmd:String,history:Vec<u16>,cap:u32,quartz:bool,#[serde(default)]trace:bool,#[serde(default)]atlas:bool,#[serde(default)]mask:Option<u8>,#[serde(default)]cache:bool,#[serde(default)]table:Option<[u8;4]>,#[serde(default)]voc:Option<Voc56>,#[serde(default)]early:Option<Early57>,#[serde(default)]stop60:Option<[bool;16]>,#[serde(default)]extend61:Option<[bool;5]>,#[serde(default)]table63:Option<[u8;6]>,#[serde(default)]table64:Option<[u8;6]>,#[serde(default)]history_encoding:bool,#[serde(default)]nominee107:bool}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EvalReply{cmd:String,id:u32,a:u64,b:u64,p:i8,prior:Vec<f64>,value:f64}
type Recent82=smallvec::SmallVec<[u16;7]>;
type EvalKey54=(u64,u64,i8,Vec<u16>,Option<Recent82>);
type EvalValue54=(Vec<f64>,f64);
#[derive(Default)]
struct ExactCache54{data:std::collections::HashMap<EvalKey54,EvalValue54>}
impl ExactCache54{
    fn lookup(&self,key:&EvalKey54)->Option<EvalValue54>{self.data.get(key).cloned()}
    fn insert(&mut self,key:EvalKey54,v:EvalValue54){self.data.insert(key,v);}
}
struct External{calls:u32,physical:u32,trace:Vec<Value>,traced:bool,cache:Option<ExactCache54>,keys:Vec<Value>,hits:Vec<u32>}
impl External{
    fn eval(&mut self,a:u64,b:u64,p:i8,legal:&[u16],recent:&Option<Recent82>)->Result<(Vec<f64>,f64),String>{
        let key=(a,b,p,legal.to_vec(),recent.clone());
        let cached=self.cache.as_ref().and_then(|c|c.lookup(&key));
        let (prior,value)=if let Some(v)=cached{
            self.hits.push(self.calls);v
        }else{
            let id=self.physical+1;
            let mut request=json!({"type":"k47_eval","id":id,"a":a,"b":b,"p":p,"legal":legal});
            if let Some(path)=recent {
                request["recent_moves"]=json!(path.as_slice());
                request["features"]=json!(history_planes82(a,b,p,path.as_slice())?);
            }
            emit_stdout_json_value(&request);
            let Some(ServerCommandInput::Json(s))=read_stdin_command() else{return Err("missing evaluator response".into())};
            let r:EvalReply=serde_json::from_str(&s).map_err(|e|e.to_string())?;
            if r.cmd!="k47_eval_reply"||r.id!=id||r.a!=a||r.b!=b||r.p!=p||r.prior.len()!=legal.len()||r.prior.iter().any(|x|!x.is_finite()||*x<0.0)||(r.prior.iter().sum::<f64>()-1.0).abs()>1e-9||!r.value.is_finite()||!(-1.0..=1.0).contains(&r.value){return Err("invalid evaluator response".into())}
            self.physical+=1;
            let v=(r.prior,r.value);
            if let Some(c)=&mut self.cache{c.insert(key,v.clone());}
            v
        };
        self.calls+=1;
        if self.cache.is_some(){self.keys.push(if let Some(path)=recent{json!([a,b,p,path.as_slice()])}else{json!([a,b,p])});}
        if self.traced{self.trace.push(json!({"a":a,"b":b,"p":p,"legal":legal,"prior":prior,"value":value}));}
        Ok((prior,value))
    }
}
struct Edge{m:u16,prior:f64,n:u32,w:f64,child:Option<Box<Node>>}
// Reconstruct the original generic engine's board-only root plus its search suffix.
fn history_planes82(a:u64,b:u64,p:i8,recent:&[u16])->Result<Vec<f32>,String>{
    if recent.len()>7 || a&b!=0 || !matches!(p,-1|1){return Err("invalid history encoding state".into())}
    let mut board:Vec<i64>=(0..49).map(|i|if a>>i&1!=0{1}else if b>>i&1!=0{2}else{0}).collect();
    let first=if recent.len()%2==0{p}else{-p};
    for (i,&m) in recent.iter().enumerate(){
        let expected=if (if i%2==0{first}else{-first})==1{1}else{2};
        if m>=49||board[m as usize]!=expected{return Err("invalid recent path".into())}
        board[m as usize]=0;
    }
    let mut g=Gomoku::from_board_12(7,4,&board,if first==1{1}else{2});
    for &m in recent{
        let mv=g.idx_to_move(m as usize).ok_or("invalid move index")?;
        g=g.apply_move(mv);
    }
    Ok(g.encode_planes())
}
struct Node{a:u64,b:u64,p:i8,edges:Option<Vec<Edge>>,recent:Option<Recent82>}
impl Node{
    fn new(a:u64,b:u64,p:i8)->Self{Self{a,b,p,edges:None,recent:None}}
    fn child(a:u64,b:u64,p:i8,m:u16,recent:&Option<Recent82>)->Self{
        let bit=1u64<<m;
        let mut n=if p==1{Self::new(a|bit,b,-1)}else{Self::new(a,b|bit,1)};
        if let Some(old)=recent{
            let mut path=old.clone();
            if path.len()==7{path.remove(0);}
            path.push(m);n.recent=Some(path);
        }
        n
    }
    fn expand(&mut self,ev:&mut External)->Result<(f64,bool),String>{
        assert!(self.edges.is_none());
        if won(if self.p==1{self.b}else{self.a}){return Ok((-1.0,true))}
        if self.a|self.b==FULL{return Ok((0.0,true))}
        let legal:Vec<u16>=(0..49).filter(|&m|(self.a|self.b)>>m&1==0).collect();
        let (prior,v)=ev.eval(self.a,self.b,self.p,&legal,&self.recent)?;
        self.edges=Some(legal.into_iter().zip(prior).map(|(m,prior)|Edge{m,prior,n:0,w:0.0,child:None}).collect());
        Ok((v,false))
    }
    fn visit(&mut self,ev:&mut External)->Result<(f64,bool),String>{
        if self.edges.is_none(){return self.expand(ev)}
        let es=self.edges.as_mut().unwrap();
        let n=es.iter().map(|e|e.n).sum::<u32>();let f=(n.max(1) as f64).sqrt();
        let mut idx=0;let mut best=f64::NEG_INFINITY;
        for (i,e) in es.iter().enumerate(){
            let q=if e.n>0{e.w/e.n as f64}else{0.0};
            let s=q+(2.0*e.prior)*f/(1+e.n) as f64;
            if s>best{best=s;idx=i}
        }
        let e=&mut es[idx];
        let child=e.child.get_or_insert_with(||Box::new(Node::child(self.a,self.b,self.p,e.m,&self.recent)));
        let (v,t)=child.visit(ev)?;let v=-v;e.n+=1;e.w+=v;Ok((v,t))
    }
    fn visit_path(&mut self,ev:&mut External,path:&mut Vec<u16>)->Result<(f64,bool),String>{
        if self.edges.is_none(){return self.expand(ev)}
        let es=self.edges.as_mut().unwrap();
        let n=es.iter().map(|e|e.n).sum::<u32>();let f=(n.max(1) as f64).sqrt();
        let mut idx=0;let mut best=f64::NEG_INFINITY;
        for (i,e) in es.iter().enumerate(){
            let q=if e.n>0{e.w/e.n as f64}else{0.0};
            let s=q+(2.0*e.prior)*f/(1+e.n) as f64;
            if s>best{best=s;idx=i}
        }
        let e=&mut es[idx];
        let child=e.child.get_or_insert_with(||Box::new(Node::child(self.a,self.b,self.p,e.m,&self.recent)));
        path.push(e.m);let (v,t)=child.visit_path(ev,path)?;let v=-v;e.n+=1;e.w+=v;Ok((v,t))
    }
    fn terminal_bound(&self)->[i32;2]{
        if won(if self.p==1{self.b}else{self.a}){return [-1,-1]}
        if self.a|self.b==FULL{return [0,0]}
        let Some(es)=self.edges.as_ref() else{return [-1,1]};
        let mut l=-1;let mut u=-1;
        for e in es{let x=e.child.as_ref().map_or([-1,1],|c|c.terminal_bound());l=l.max(-x[1]);u=u.max(-x[0]);}
        [l,u]
    }

}
fn leader(es:&[Edge])->usize{(0..es.len()).max_by_key(|&i|(es[i].n,std::cmp::Reverse(es[i].m))).unwrap()}
fn distance(es:&[Edge])->u32{let i=leader(es);es.iter().enumerate().filter(|(j,_)|*j!=i).map(|(_,e)|es[i].n-e.n+u32::from(e.m>es[i].m)).min().unwrap_or(1_000_000_000)}
pub(super) fn parse_history(h:&[u16],n:usize)->Result<Vec<u8>,String>{
    if !matches!(n,7|15)||h.len()>=n*n{return Err("invalid history length".into())}
    let mut b=vec![0;n*n];let k=if n==7{4}else{5};
    for (i,&mm) in h.iter().enumerate(){
        let m=mm as usize;if m>=n*n||b[m]!=0{return Err("illegal move".into())}let p=1+(i%2) as u8;b[m]=p;
        let x=(m%n) as i32;let y=(m/n) as i32;
        for (dx,dy) in [(1,0),(0,1),(1,1),(1,-1)]{
            let mut count=1;for sg in [-1,1]{for j in 1..k{
                let xx=x+sg*j*dx;let yy=y+sg*j*dy;
                if xx<0||xx>=n as i32||yy<0||yy>=n as i32||b[(yy*n as i32+xx) as usize]!=p{break}count+=1;
            }}
            if count>=k{return Err("terminal history".into())}
        }
    }
    Ok(b)
}
pub(super) fn oriented(b:&[u8],p:u8)->Vec<u8>{b.iter().map(|&x|if x==0{0}else if x==p{1}else{2}).collect()}
fn inner(line:&str)->Result<Value,String>{
    let q:Req=serde_json::from_str(line).map_err(|e|e.to_string())?;
    if q.nominee107 && (q.cmd!="research_gomoku7_k47" || q.quartz || !q.history_encoding || !q.cache || !matches!(q.cap,8|32|64)){return Err("invalid nominee107 baseline request".into())}
    if q.history_encoding && (q.cmd!="research_gomoku7_k47" || q.quartz){return Err("history_encoding only supported for B32 and origin76".into())}
    let k64=q.cmd=="research_gomoku7_k64";let k63=q.cmd=="research_gomoku7_k63";let k62=q.cmd=="research_gomoku7_k62";let k61=q.cmd=="research_gomoku7_k61";let k60=q.cmd=="research_gomoku7_k60";let k58=q.cmd=="research_gomoku7_k58";let k57=q.cmd=="research_gomoku7_k57"||k58||k60||k61||k62||k63||k64;let k56=q.cmd=="research_gomoku7_k56";let k55=q.cmd=="research_gomoku7_k55";let k53=q.cmd=="research_gomoku7_k53";let k52=q.cmd=="research_gomoku7_k52"||k53||k55||k56;let k48=q.cmd=="research_gomoku7_k48"||k52||k57;
    if (k52&&(q.atlas||q.mask!=Some(0)))||!(q.cmd=="research_gomoku7_k47"||k48)||(!q.quartz&&q.cap!=32&&!q.nominee107)||(q.quartz&&q.cap!=20&&q.cap!=32)||(!k48&&(q.atlas||q.mask.is_some()))||(k48&&(!q.quartz||q.cap!=20||q.atlas==q.mask.is_some())){return Err("invalid K47/K48 NN request".into())}
    if k55!=q.table.is_some()||q.table.is_some_and(|t|t.iter().any(|&x|x>2)){return Err("invalid K55 operation table".into())}
    if k56!=q.voc.is_some()||q.voc.as_ref().is_some_and(|m|!m.lambda.is_finite()||m.lambda<0.0||m.gain.iter().chain(m.cost.iter()).flatten().any(|v|!v.is_finite())){return Err("invalid K56 model".into())}
    if k57!=q.early.is_some()||q.early.as_ref().is_some_and(|e|!matches!(e.horizon,4|8|12|16)||e.op>3+u8::from(k58)+2*u8::from(k60)+3*u8::from(k61)+4*u8::from(k62)+6*u8::from(k63)+8*u8::from(k64))||k57&&(!q.cache||q.atlas||q.mask!=Some(0)){return Err("invalid K57 early request".into())}
    if k58&&q.early.as_ref().is_none_or(|e|e.op!=4||e.horizon!=16){return Err("invalid K58 stable request".into())}
    if k60!=q.stop60.is_some()||k60&&q.early.as_ref().is_none_or(|e|e.op!=5||e.horizon!=16){return Err("invalid K60 adaptive request".into())}
    if k61!=q.extend61.is_some()||k61&&q.early.as_ref().is_none_or(|e|e.op!=6||e.horizon!=8){return Err("invalid K61 selective request".into())}
    if k62&&q.early.as_ref().is_none_or(|e|e.op!=7||e.horizon!=4){return Err("invalid K62 paired target request".into())}
    if k63&&q.early.as_ref().is_none_or(|e|!matches!(e.op,8|9)||e.horizon!=4)||q.table63.is_some()!= (k63&&q.early.as_ref().is_some_and(|e|e.op==9))||q.table63.is_some_and(|t|t.iter().any(|&x|x>2)){return Err("invalid K63 selective request".into())}
    if k64&&q.early.as_ref().is_none_or(|e|!matches!(e.op,10|11)||e.horizon!=4)||q.table64.is_some()!=(k64&&q.early.as_ref().is_some_and(|e|e.op==11))||q.table64.is_some_and(|t|t.iter().any(|&x|x>2)){return Err("invalid K64 marginal request".into())}
    let started=Instant::now();let b=parse_history(&q.history,7)?;
    let p=1-2*(q.history.len()%2) as i8;let ob=oriented(&b,if p==1{1}else{2});
    let mut a=0;let mut bb=0;for (m,&x) in b.iter().enumerate(){if x==1{a|=1u64<<m}else if x==2{bb|=1u64<<m}}
    let t=Instant::now();
    let mut part=if q.quartz{pf::combined(&ob,7)?}else{Value::Null};
    let base=if q.quartz{part["cold"]["receipt"].clone()}else{pf::probe(&ob,7,7,0)?};
    let proof_ns=t.elapsed().as_nanos() as u64;
    let g=base["gate"].as_u64().map(|x|x as u16);
    let mut out=json!({"schema":"quartz_gomoku7_k47_v1","history":q.history,"cap":q.cap,"lock":q.quartz,"partial":Value::Null,"replacement":false,"original_move":Value::Null,"nn":0,"visits":0,"terminal_leaves":0,"votes":[],"distance":Value::Null,"prior_best":Value::Null,"proof_ns":proof_ns});
    if let Some(m)=g{
        let bd=base["bounds"].as_array().unwrap().iter().find(|r|r[0]==m).unwrap();
        let stone=if p==1{a}else{bb};let kind=if won(stone|1u64<<m){"WIN1"}else if bd[1]==1{"WIN3"}else if bd[1]==0{"DRAW"}else if bd[2]==-1{"LOSE2"}else{"UNKNOWN"};
        out["move"]=json!(m);out["kind"]=json!("CERTIFICATE");out["proof"]=json!(kind);out["original_move"]=json!(m);
    }else if q.quartz&&!part["cert"].is_null(){
        out["move"]=part["cert"].clone();out["kind"]=json!("PARTIAL47");out["proof"]=json!(if part["exact"]["complete"]==true{"EXACT42"}else{"INTERVAL"});
        out["partial"]=part;
    }else{
        let mut ev=External{calls:0,physical:0,trace:vec![],traced:q.trace,cache:if q.cache{Some(ExactCache54::default())}else{None},keys:vec![],hits:vec![]};let mut root=Node::new(a,bb,p);
        if q.history_encoding{root.recent=Some(Recent82::new());}
        let (_,term)=root.expand(&mut ev)?;assert!(!term);
        let mut n=0;let mut terminal=0;
        let snap=|root:&Node,ev:&External,n:u32,terminal:u32,cap:u32|->Value{
            let es=root.edges.as_ref().unwrap();
            assert_eq!(es.iter().map(|e|e.n).sum::<u32>(),n);assert_eq!(ev.calls,1+n-terminal);
            let m=es[leader(es)].m;let votes:Vec<_>=es.iter().map(|e|(e.m,e.n)).collect();
            let mut pi=0;for i in 1..es.len(){if es[i].prior>es[pi].prior{pi=i}}
            let mv=if q.quartz{pf::replace(m,&votes,&part["bounds"],7)}else{m};
            json!({"move":mv,"original_move":m,"replacement":mv!=m,"kind":if n<cap{"VOTE_LOCK"}else{"CAP"},"proof":"UNRESOLVED","nn":ev.calls,"visits":n,"terminal_leaves":terminal,"votes":votes,"distance":distance(es),"prior_best":es[pi].m,"cap":cap})
        };
        let mut horizon=q.cap;
        let mut early_snaps=Vec::new();let mut early_reached=false;let mut extended61=false;
        let mut early_reason="lock_before_horizon";let mut early_snapshot=Value::Null;
        loop{
            while n<horizon{
                if let Some(e)=&q.early{
                    if matches!(n,4|8|12|16){
                        let ss=snap(&root,&ev,n,terminal,20);
                        let es=root.edges.as_ref().unwrap();
                        let vs:Vec<_>=es.iter().map(|v|(v.m,v.n)).collect();
                        let a=ss["move"].as_u64().unwrap() as u16;
                        let rival=if k52_bound(&part["bounds"],a).1==-1.0{None}else{k52_candidate(a,&vs,&part["bounds"])};
                        let mut x=ss.clone();
                        x["edges"]=json!(es.iter().map(|v|json!([v.m,v.n,v.w,v.prior])).collect::<Vec<_>>());
                        x["rival"]=json!(rival);x["physical"]=json!(ev.physical);
                        x["locked20"]=json!(distance(es)>20-n);
                        let stable=k58&&early_snaps.last().is_some_and(|prev|k58_stable(prev,&x));
                        let stop60=if k60{let cell=k60_cell(&x);let stop=cell.is_some_and(|i|q.stop60.unwrap()[i]);x["cell60"]=json!(cell);x["stop60"]=json!(stop);stop}else{false};
                        let cell61=if k61&&n==4{k61_cell(&x,&part["bounds"])}else{None};
                        if k61&&n==4{extended61=cell61.is_some_and(|i|q.extend61.unwrap()[i]);x["cell61"]=json!(cell61);x["extend61"]=json!(extended61);}
                        early_snaps.push(x.clone());
                        if k61{
                            let stop=(n==4&&cell61.is_some()&&!extended61)||(n==8&&extended61&&k57_event(n,8,distance(es),rival.is_some()));
                            if stop{early_reached=true;early_snapshot=x;early_reason="select61";horizon=n;break}
                            early_reason="continue61";
                        }else if k60{
                            if stop60{early_reached=true;early_snapshot=x;early_reason="voc60";horizon=n;break}
                            early_reason="continue60";
                        }else if k58{
                            if stable{early_reached=true;early_snapshot=x;early_reason="stable";horizon=n;break}
                            early_reason="no_stability";
                        }else if n==e.horizon{
                            early_reached=k57_event(n,e.horizon,distance(es),rival.is_some());
                            early_snapshot=x;
                            early_reason=if early_reached{"eligible"}else if distance(es)>20-n{"locked_at_horizon"}else{"no_rival"};
                            if early_reached&&e.op!=0{horizon=n;break}
                        }
                    }
                }
                if q.quartz&&distance(root.edges.as_ref().unwrap())>horizon-n{break}
                let (_,t)=root.visit(&mut ev)?;n+=1;terminal+=u32::from(t);
            }
            if k57||!k48||horizon==32{break}
            let low=snap(&root,&ev,n,terminal,20);
            let z=usize::from(low["distance"].as_u64().unwrap()<=3)+2*usize::from(low["original_move"]!=low["prior_best"])+4*usize::from(part["bounds"].as_array().unwrap().iter().any(|r|r[2]==-1));
            let extend=k48_extend(q.atlas,q.mask,z);
            out["low"]=low;out["bin"]=json!(z);out["extended"]=json!(extend);out["low_wall_ns"]=json!(started.elapsed().as_nanos() as u64);
            if !extend{break}horizon=32;
        }
        let final_snap=snap(&root,&ev,n,terminal,horizon);
        let chosen=if q.atlas{out["high"]=final_snap;out["low"].clone()}else{final_snap};
        for (k,v) in chosen.as_object().unwrap(){out[k]=v.clone()}
        if let Some(e)=&q.early{
            out["root_nn"]=json!(ev.calls);
            out["early"]=json!({"horizon":e.horizon,"op":e.op,"reached":early_reached,"reason":early_reason,"at":early_snapshot,"snapshots":early_snaps});
            if early_reached&&e.op!=0{
                let low=snap(&root,&ev,n,terminal,horizon);
                out["low"]=low.clone();
                out["cap"]=json!(horizon);
                if k64{
                    let ss=&out["early"]["at"];
                    let a=ss["move"].as_u64().unwrap() as u16;let b=ss["rival"].as_u64().unwrap() as u16;
                    let cell=k63_cell(ss,a,b);let op=if e.op==10{1}else{q.table64.unwrap()[cell]};
                    let vals=k63_values(ss,&part["bounds"],a,b);
                    let free=k63_free(a,b,vals);let mut chosen=free;let before=ev.calls;let physical=ev.physical;
                    if op!=0{
                        let t=if op==1{k64_target(&mut root,&low,&part["bounds"],&mut ev)?}else{k62_target(&mut root,&low,&part["bounds"],&mut ev)?};
                        chosen=t["chosen"].as_u64().unwrap() as u16;out["target"]=t;
                    }
                    assert!(ev.calls-before<=2*op as u32);
                    out["move"]=json!(chosen);out["nn"]=json!(ev.calls);
                    out["select64"]=json!({"cell":cell,"op":op,"incumbent":a,"rival":b,"free":free,"values":vals,"chosen":chosen,"extra_logical":ev.calls-before,"extra_physical":ev.physical-physical});
                }else if k63{
                    let ss=&out["early"]["at"];
                    let a=ss["move"].as_u64().unwrap() as u16;let b=ss["rival"].as_u64().unwrap() as u16;
                    let cell=k63_cell(ss,a,b);
                    let op=if e.op==8{1}else{q.table63.unwrap()[cell]};
                    let vals=k63_values(ss,&part["bounds"],a,b);
                    let mut chosen=a;let before=ev.calls;let physical=ev.physical;
                    if op==1{chosen=k63_free(a,b,vals);}
                    if op==2{
                        let t=k62_target(&mut root,&low,&part["bounds"],&mut ev)?;
                        chosen=t["chosen"].as_u64().unwrap() as u16;out["target"]=t;
                    }
                    assert!(ev.calls-before<=4&&(op==2||ev.calls==before));
                    out["move"]=json!(chosen);out["nn"]=json!(ev.calls);
                    out["select63"]=json!({"cell":cell,"op":op,"incumbent":a,"rival":b,"values":vals,"chosen":chosen,"extra_logical":ev.calls-before,"extra_physical":ev.physical-physical});
                }else if matches!(e.op,2|3|7){
                    let t=if e.op==7{k62_target(&mut root,&low,&part["bounds"],&mut ev)?}else if e.op==3{k53_target(&mut root,&low,&part["bounds"],&mut ev)?}else{k52_target(&root,&low,&part["bounds"],&mut ev)?};
                    out["move"]=t["chosen"].clone();out["target"]=t;out["nn"]=json!(ev.calls);
                }
            }
        }
        if k52{
            out["root_nn"]=json!(ev.calls);
            if matches!(out["bin"].as_u64(),Some(3|7)){
                let op=if let Some(table)=q.table{
                    let cell=k55_cell(out["bin"].as_u64().unwrap(),q.history.len());
                    let op=table[cell];
                    out["selection"]=json!({"cell":cell,"op":op,"table":table});op
                }else if let Some(model)=&q.voc{
                    let x=k56_features(&out["low"],&part["bounds"],q.history.len());
                    let (op,g,k)=k56_decide(model,&x);
                    out["voc"]=json!({"op":op,"features":x,"gain":g,"cost":k,"lambda":model.lambda,"stop":model.stop});op
                }else if k53{2}else{1};
                if op!=0{
                    let t=if op==2{k53_target(&mut root,&out["low"],&part["bounds"],&mut ev)?}else{k52_target(&root,&out["low"],&part["bounds"],&mut ev)?};
                    out["move"]=t["chosen"].clone();out["target"]=t;out["nn"]=json!(ev.calls);
                }
            }
        }
        if k48{out["physical_nn"]=json!(ev.calls);out["mask"]=json!(q.mask);out["atlas"]=json!(q.atlas)}
        out["partial"]=if q.quartz{part.take()}else{Value::Null};
        if q.cache{
            let root=out["root_nn"].as_u64().unwrap_or(ev.calls as u64);
            let root_hits=ev.hits.iter().filter(|&&i|(i as u64)<root).count() as u64;
            assert_eq!(ev.calls as usize,ev.keys.len());assert_eq!(ev.calls,ev.physical+ev.hits.len() as u32);
            out["physical_nn"]=json!(ev.physical);
            out["cache_receipt"]=json!({"logical":ev.calls,"physical":ev.physical,"hits":ev.hits.len(),"hit_indices":ev.hits,"keys":ev.keys,"root_logical":root,"root_physical":root-root_hits});
        }
        if q.trace{out["eval_trace"]=json!(ev.trace)}
    }
    if q.cache&&out.get("cache_receipt").is_none(){out["physical_nn"]=json!(0);out["cache_receipt"]=json!({"logical":0,"physical":0,"hits":0,"hit_indices":[],"keys":[],"root_logical":0,"root_physical":0});}
    if q.trace&&out.get("eval_trace").is_none(){out["eval_trace"]=json!([])}
    out["whole_ns"]=json!(started.elapsed().as_nanos() as u64);Ok(out)
}
pub(super) fn handle(line:&str)->Value{inner(line).unwrap_or_else(|e|json!({"error":e}))}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ProbeReq{cmd:String,history:Vec<u16>,n:usize,cap:u64,depth:i32,#[serde(default)]exact:bool}
pub(super) fn inspect(line:&str)->Value{
    let f=||->Result<Value,String>{
        let r:ProbeReq=serde_json::from_str(line).map_err(|e|e.to_string())?;if r.cmd!="research_k47_proof"||r.cap>1000000{return Err("invalid inspect".into())}
        let b=oriented(&parse_history(&r.history,r.n)?,1+(r.history.len()%2) as u8);
        if r.exact{
            if r.n!=7{return Err("exact only 7x7".into())}
            let mut a=0;let mut bb=0;for (i,&x) in b.iter().enumerate(){if x==1{a|=1u64<<i}else if x==2{bb|=1u64<<i}}pf::exact(a,bb,r.cap)
        }else{pf::probe(&b,r.n,r.depth,r.cap)}
    };f().unwrap_or_else(|e|json!({"error":e}))
}

fn k48_extend(atlas:bool,mask:Option<u8>,z:usize)->bool{atlas||mask.is_some_and(|m|(m>>z)&1==1)}
#[cfg(test)]
mod k48_tests {
    use super::*;
    #[test]fn k48_extension_contract(){
        assert!(k48_extend(true,None,3));
        assert!(k48_extend(false,Some(8),3));
        assert!(!k48_extend(false,Some(8),7));
        assert!(!k48_extend(false,None,0));
    }
}

fn k52_bound(bounds:&Value,m:u16)->(f64,f64){
    let r=bounds.as_array().unwrap().iter().find(|r|r[0]==m).unwrap();
    (r[1].as_f64().unwrap(),r[2].as_f64().unwrap())
}
fn k52_candidate(a:u16,votes:&[(u16,u32)],bounds:&Value)->Option<u16>{
    let (b,_)=votes.iter().filter(|(m,_)|*m!=a&&k52_bound(bounds,*m).1!=-1.0).max_by_key(|(m,n)|(*n,std::cmp::Reverse(*m)))?;
    let (l,u)=k52_bound(bounds,a);assert_ne!(u,-1.0);
    if l>=k52_bound(bounds,*b).1{None}else{Some(*b)}
}
fn k52_child(root:&Node,m:u16,ev:&mut External)->Result<Value,String>{
    let t=Instant::now();let calls=ev.calls;let bit=1u64<<m;
    let mut child=if root.p==1{Node::new(root.a|bit,root.b,-1)}else{Node::new(root.a,root.b|bit,1)};
    let (init,term)=child.expand(ev)?;
    if term{
        assert_eq!(ev.calls,calls);
        return Ok(json!({"raw":-init,"visits":0,"nn":0,"terminal":true,"terminal_leaves":0,"samples":[],"wall_ns":t.elapsed().as_nanos() as u64}))
    }
    let mut samples=Vec::with_capacity(5);let mut ends=0u32;
    for _ in 0..5{let(v,e)=child.visit(ev)?;samples.push(v);ends+=u32::from(e);}
    let es=child.edges.as_ref().unwrap();assert_eq!(es.iter().map(|e|e.n).sum::<u32>(),5);
    let sum=samples.iter().sum::<f64>();assert!((sum-es.iter().map(|e|e.w).sum::<f64>()).abs()<1e-12);
    let edges:Vec<_>=es.iter().map(|e|json!([e.m,e.n,e.w])).collect();
    assert_eq!(ev.calls-calls,6-ends);
    Ok(json!({"raw":-sum/5.0,"visits":5,"nn":ev.calls-calls,"terminal":false,"terminal_leaves":ends,"samples":samples,"edges":edges,"wall_ns":t.elapsed().as_nanos() as u64}))
}
fn k52_target(root:&Node,low:&Value,bounds:&Value,ev:&mut External)->Result<Value,String>{
    let t=Instant::now();let calls=ev.calls;
    let a=low["move"].as_u64().unwrap() as u16;
    let votes:Vec<_>=root.edges.as_ref().unwrap().iter().map(|e|(e.m,e.n)).collect();
    let b=k52_candidate(a,&votes,bounds);
    let mut chosen=a;let mut values=vec![];let mut children=vec![];
    if let Some(b)=b{
        for m in [a,b]{
            let(l,u)=k52_bound(bounds,m);
            if l==u{children.push(Value::Null);values.push(l)}
            else{let z=k52_child(root,m,ev)?;values.push(z["raw"].as_f64().unwrap().clamp(l,u));children.push(z);}
        }
        if values[1]>values[0]{chosen=b;}
    }
    assert!(ev.calls-calls<=12);
    Ok(json!({"incumbent":a,"rival":b,"chosen":chosen,"children":children,"values":values,"extra_nn":ev.calls-calls,"reason":if b.is_some(){"compared"}else{"no_nondominated_rival"},"wall_ns":t.elapsed().as_nanos() as u64}))
}
#[cfg(test)]
mod k52_tests{
    use super::*;
    #[test]fn k52_rival_and_dominance(){
        let votes=vec![(1,5),(2,5),(3,7),(4,8)];
        assert_eq!(k52_candidate(4,&votes,&json!([[1,-1,1],[2,-1,1],[3,-1,-1],[4,-1,1]])),Some(1));
        assert_eq!(k52_candidate(4,&votes,&json!([[1,-1,0],[2,-1,-1],[3,-1,-1],[4,0,1]])),None);
    }
}

fn k53_new_mean(samples:&[f64])->f64{assert_eq!(samples.len(),5);-samples.iter().sum::<f64>()/5.0}
fn k53_child(root:&mut Node,m:u16,ev:&mut External)->Result<Value,String>{
    let t=Instant::now();let calls=ev.calls;let bit=1u64<<m;
    let edge=root.edges.as_mut().unwrap().iter_mut().find(|e|e.m==m).unwrap();
    let old_root_n=edge.n;
    let child=edge.child.get_or_insert_with(||Box::new(if root.p==1{Node::new(root.a|bit,root.b,-1)}else{Node::new(root.a,root.b|bit,1)}));
    let initialized=child.edges.is_none();
    if initialized{
        let(init,term)=child.expand(ev)?;
        if term{return Ok(json!({"raw":-init,"nn":0,"visits":0,"terminal":true,"terminal_leaves":0,"samples":[],"initial_eval":false,"old_root_n":old_root_n,"pre_edges":[],"edges":[],"wall_ns":t.elapsed().as_nanos() as u64}))}
    }
    let pre:Vec<_>=child.edges.as_ref().unwrap().iter().map(|e|json!([e.m,e.n,e.w])).collect();
    let mut samples=Vec::with_capacity(5);let mut ends=0u32;
    for _ in 0..5{let(v,e)=child.visit(ev)?;samples.push(v);ends+=u32::from(e);}
    let es=child.edges.as_ref().unwrap();let edges:Vec<_>=es.iter().map(|e|json!([e.m,e.n,e.w])).collect();
    assert_eq!(ev.calls-calls,u32::from(initialized)+5-ends);
    Ok(json!({"raw":k53_new_mean(&samples),"nn":ev.calls-calls,"visits":5,"terminal":false,"terminal_leaves":ends,"samples":samples,"initial_eval":initialized,"old_root_n":old_root_n,"pre_edges":pre,"edges":edges,"wall_ns":t.elapsed().as_nanos() as u64}))
}
fn k53_target(root:&mut Node,low:&Value,bounds:&Value,ev:&mut External)->Result<Value,String>{
    let t=Instant::now();let calls=ev.calls;let a=low["move"].as_u64().unwrap() as u16;
    let votes:Vec<_>=root.edges.as_ref().unwrap().iter().map(|e|(e.m,e.n)).collect();
    let b=k52_candidate(a,&votes,bounds);let mut chosen=a;let mut children=vec![];let mut values=vec![];
    if let Some(b)=b{
        for m in [a,b]{let(l,u)=k52_bound(bounds,m);
            if l==u{children.push(Value::Null);values.push(l)}
            else{let z=k53_child(root,m,ev)?;values.push(z["raw"].as_f64().unwrap().clamp(l,u));children.push(z);}
        }
        if values[1]>values[0]{chosen=b;}
    }
    assert!(ev.calls-calls<=12);
    Ok(json!({"incumbent":a,"rival":b,"chosen":chosen,"children":children,"values":values,"extra_nn":ev.calls-calls,"reason":if b.is_some(){"compared"}else{"no_nondominated_rival"},"wall_ns":t.elapsed().as_nanos() as u64}))
}
#[cfg(test)]
mod k53_tests{
    use super::*;
    #[test]fn k53_mean_sign_and_tie(){
        assert!((k53_new_mean(&[0.5,0.5,-0.5,1.0,0.5])+0.4).abs()<1e-15);
        assert_eq!(k53_new_mean(&[1.0,-1.0,0.0,0.0,0.0]),0.0);
    }
}


#[cfg(test)]
mod k54_tests{
    use super::*;
    #[test]fn k54_exact_cache_full_key(){
        let mut c=ExactCache54::default();let k=(1,2,-1,vec![3,4],None);let v=(vec![0.25,0.75],0.125);
        assert!(c.lookup(&k).is_none());c.insert(k.clone(),v.clone());
        assert_eq!(c.lookup(&k),Some(v));
        assert!(c.lookup(&(1,2,1,vec![3,4],None)).is_none());
        assert!(c.lookup(&(1,2,-1,vec![4,3],None)).is_none());
        assert!(c.lookup(&(2,1,-1,vec![3,4],None)).is_none());
        assert!(c.lookup(&(1,2,-1,vec![3,4],Some(Recent82::new()))).is_none());
    }
    #[test]fn history82_matches_actual_game_suffix(){
        let mut g=Gomoku::from_board_12(7,4,&(0..49).map(|i|if i==0||i==25{1}else if i==8||i==40{2}else{0}).collect::<Vec<i64>>(),1);
        let mut n=Node::new((1<<0)|(1<<25),(1<<8)|(1<<40),1);
        n.recent=Some(Recent82::new());
        for m in [1,7,17,24,35,42,46,12,30]{
            assert_eq!(history_planes82(n.a,n.b,n.p,n.recent.as_ref().unwrap()).unwrap(),g.encode_planes());
            g=g.apply_move(g.idx_to_move(m).unwrap());
            n=Node::child(n.a,n.b,n.p,m as u16,&n.recent);
        }
        assert_eq!(history_planes82(n.a,n.b,n.p,n.recent.as_ref().unwrap()).unwrap(),g.encode_planes());
    }
}


fn k55_cell(bin:u64,ply:usize)->usize{assert!(matches!(bin,3|7));2*usize::from(bin==7)+usize::from(ply>8)}
#[cfg(test)]
mod k55_tests{
    use super::*;
    #[test]fn k55_cell_indices(){
        assert_eq!(k55_cell(3,8),0);assert_eq!(k55_cell(3,9),1);
        assert_eq!(k55_cell(7,8),2);assert_eq!(k55_cell(7,9),3);
    }
}


#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Voc56{
    gain:[[f64;8];2],cost:[[f64;8];2],stop:bool,lambda:f64,
}
fn k56_decide(m:&Voc56,x:&[f64;8])->(u8,[f64;3],[f64;3]){
    let mut g=[0.;3];let mut k=[0.;3];let mut op=0;
    for i in 0..2{
        let mut a=0.;let mut b=0.;
        for j in 0..8{a+=m.gain[i][j]*x[j];b+=m.cost[i][j]*x[j];}
        g[i+1]=a.clamp(-1.,1.);k[i+1]=b.clamp(0.,12.);
    }
    if !m.stop{for i in 1..3{if g[i]-m.lambda*k[i]>g[op]-m.lambda*k[op]+1e-12{op=i;}}}
    (op as u8,g,k)
}
fn k56_features(low:&Value,bounds:&Value,ply:usize)->[f64;8]{
    let n=low["visits"].as_u64().unwrap() as f64;
    let pv=low["prior_best"].as_u64().unwrap();
    let vs=low["votes"].as_array().unwrap();
    let sum2: u64=vs.iter().map(|v|v[1].as_u64().unwrap().pow(2)).sum();
    let pn=vs.iter().find(|v|v[0].as_u64()==Some(pv)).unwrap()[1].as_u64().unwrap();
    let bs=bounds.as_array().unwrap();
    let f=bs.iter().filter(|v|v[2]==-1).count() as f64/bs.len() as f64;
    [1.,ply as f64/49.,low["distance"].as_u64().unwrap() as f64/3.,n/20.,if n>0.{sum2 as f64/(n*n)}else{0.},if n>0.{pn as f64/n}else{0.},f,if low["replacement"]==true{1.}else{0.}]
}
#[cfg(test)]
mod k56_tests{
    use super::*;
    #[test]fn k56_physical_net_selection(){
        let mut m=Voc56{gain:[[0.;8];2],cost:[[0.;8];2],stop:false,lambda:0.01};
        m.gain[0][0]=0.12;m.cost[0][0]=10.;m.gain[1][0]=0.1;m.cost[1][0]=5.;
        assert_eq!(k56_decide(&m,&[1.;8]).0,2);
        m.lambda=0.03;assert_eq!(k56_decide(&m,&[1.;8]).0,0);
    }
}

// Strict synchronous real NN adapter. Request-local model namespace, no fallback.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GenericReq56{cmd:String,history:Vec<u16>,identity:String}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GenericReply56{cmd:String,id:u64,identity:String,prior:Vec<f32>,value:f32}
struct Strict56{identity:String,state:Mutex<(u64,Vec<Value>)>}
impl Evaluator<Gomoku> for Strict56{
    fn evaluate(&self,g:&Gomoku)->EvalResult<<Gomoku as GameState>::Move>{
        let mut s=self.state.lock().unwrap();let id=s.0+1;
        let planes=g.encode_planes();let legal=g.legal_moves();
        let ids:Vec<usize>=legal.iter().map(|&m|g.move_to_idx(m)).collect();
        assert_eq!(planes.len(),833);assert!(!ids.is_empty());
        emit_stdout_json_value(&json!({"type":"k56_generic_eval","id":id,"identity":self.identity,"planes":planes,"legal":ids}));
        let Some(ServerCommandInput::Json(line))=read_stdin_command() else{panic!("K56 missing strict reply")};
        let r:GenericReply56=serde_json::from_str(&line).expect("K56 invalid strict reply");
        assert!(r.cmd=="k56_generic_reply"&&r.id==id&&r.identity==self.identity&&r.prior.len()==legal.len());
        assert!(r.prior.iter().all(|x|x.is_finite()&&*x>=0.)&&(r.prior.iter().sum::<f32>()-1.).abs()<1e-5&&r.value.is_finite()&&(-1.0..=1.0).contains(&r.value));
        s.0=id;s.1.push(json!({"id":id,"planes":planes,"legal":ids,"prior":r.prior,"value":r.value}));
        EvalResult{policy:legal.into_iter().zip(r.prior).collect(),value:r.value}
    }
}
pub(super) fn generic56(line:&str)->Value{
    let f=||->Result<Value,String>{
        let q:GenericReq56=serde_json::from_str(line).map_err(|e|e.to_string())?;
        if q.cmd!="research_gomoku7_generic_k56"||q.identity.len()!=64||!q.identity.bytes().all(|b|b.is_ascii_hexdigit()){return Err("invalid strict identity".into())}
        parse_history(&q.history,7)?;
        let mut g=Gomoku::new_with_win(7,4);
        for &m in &q.history{let a=g.idx_to_move(m as usize).ok_or("invalid generic move")?;g=g.apply_move(a);}
        if g.is_terminal(){return Err("terminal generic root".into())}
        let e=Arc::new(Strict56{identity:q.identity.clone(),state:Mutex::new((0,vec![]))});
        let key=|g:&Gomoku|->Vec<u8>{
            let mut k=vec![g.current_player() as u8];
            k.extend_from_slice(&(g.num_actions() as u64).to_le_bytes());k.extend_from_slice(&(g.win_len_dim() as u64).to_le_bytes());
            for x in g.encode_planes(){k.extend_from_slice(&x.to_bits().to_le_bytes());}
            for m in g.legal_moves(){k.extend_from_slice(&(g.move_to_idx(m) as u64).to_le_bytes());}k
        };
        let mut cfg=MctsConfig::default();cfg.tt_enabled=false;
        let plain=MctsEngine::new(g.clone(),e.clone(),cfg.clone());plain.run(&mut FixedIterations::new(20));let a=plain.four_axis_snapshot();let n0=e.state.lock().unwrap().0;
        let cache=Arc::new(crate::mcts::eval::FrozenExactEval55::new(q.identity.clone(),e.clone(),Box::new(key),256));
        let first=MctsEngine::new(g.clone(),cache.clone(),cfg.clone());first.run(&mut FixedIterations::new(20));let b=first.four_axis_snapshot();let c0=cache.counts();
        let second=MctsEngine::new(g.clone(),cache.clone(),cfg);second.run(&mut FixedIterations::new(20));let c=second.four_axis_snapshot();let c1=cache.counts();
        assert_eq!(a,b);assert_eq!(a,c);assert_eq!(c0.1,c1.1);assert_eq!(c1.0-c0.0,c1.2-c0.2);
        let s=e.state.lock().unwrap();assert_eq!(s.0,n0+c1.1);
        Ok(json!({"identity":q.identity,"history":q.history,"root_planes":g.encode_planes(),"plain":a,"first":b,"second":c,"plain_calls":n0,"first_counts":c0,"second_counts":c1,"physical":s.0,"trace":s.1}))
    };
    f().unwrap_or_else(|e|json!({"error":e}))
}


#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Early57{horizon:u32,op:u8}
fn k57_event(n:u32,h:u32,d:u32,rival:bool)->bool{n==h&&n<20&&d<=20-n&&rival}
#[cfg(test)]
mod k57_tests{
    use super::*;
    #[test]fn k57_early_event_lock_boundary(){
        assert!(k57_event(4,4,3,true));
        assert!(k57_event(16,16,4,true));
        assert!(!k57_event(16,16,5,true));
        assert!(!k57_event(8,12,1,true));
        assert!(!k57_event(8,8,1,false));
    }
}

fn k58_stable(a:&Value,b:&Value)->bool{
    if b["locked20"]!=false||a["locked20"]!=false||
       a["visits"].as_u64().zip(b["visits"].as_u64()).is_none_or(|(n,m)|m!=n+4||!matches!(m,8|12|16))||
       a["move"]!=b["move"]||a["original_move"]!=a["move"]||b["original_move"]!=b["move"]||
       a["rival"]!=b["rival"]||b["rival"].is_null()||
       b["distance"].as_u64().unwrap()<a["distance"].as_u64().unwrap(){return false}
    [a,b].iter().all(|x|{
        let Some(es)=x["edges"].as_array()else{return false};
        let aa=es.iter().find(|e|e[0]==x["move"]);
        let bb=es.iter().find(|e|e[0]==x["rival"]);
        let (Some(u),Some(v))=(aa,bb)else{return false};
        let n=u[1].as_u64().unwrap();let m=v[1].as_u64().unwrap();
        n>0&&m>0&&u[2].as_f64().unwrap()*m as f64>=v[2].as_f64().unwrap()*n as f64
    })
}
#[cfg(test)]
mod k58_tests{
    use super::*;
    #[test]fn k58_stability_requires_both_visited_and_consistent_order(){
        let a=json!({"visits":4,"move":1,"original_move":1,"rival":2,"distance":2,"locked20":false,"edges":[[1,3,0.6,0.3],[2,1,0.1,0.2]]});
        let b=json!({"visits":8,"move":1,"original_move":1,"rival":2,"distance":3,"locked20":false,"edges":[[1,5,1.0,0.3],[2,3,0.3,0.2]]});
        assert!(k58_stable(&a,&b));
        let mut c=b.clone();c["locked20"]=json!(true);assert!(!k58_stable(&a,&c));
        let mut c=b.clone();c["rival"]=json!(3);assert!(!k58_stable(&a,&c));
        let mut c=b.clone();c["edges"][1][1]=json!(0);assert!(!k58_stable(&a,&c));
        let mut c=b.clone();c["edges"][0][2]=json!(-1.0);assert!(!k58_stable(&a,&c));
    }
}

fn k60_cell(x:&Value)->Option<usize>{
    let h=x["visits"].as_u64()?;
    let d=x["distance"].as_u64()?;
    if !matches!(h,4|8|12|16)||x["locked20"]!=false||x["rival"].is_null()||d>20-h{return None}
    Some(((h/4-1)*4+2*u64::from(2*d>=20-h)+u64::from(x["move"]==x["prior_best"])) as usize)
}
#[cfg(test)]
mod k60_tests{
    use super::*;
    #[test]fn cells_and_fallback(){
        let mut x=json!({"visits":4,"distance":8,"move":1,"prior_best":1,"rival":2,"locked20":false});
        assert_eq!(k60_cell(&x),Some(3));
        x["distance"]=json!(7);assert_eq!(k60_cell(&x),Some(1));
        x["prior_best"]=json!(3);assert_eq!(k60_cell(&x),Some(0));
        x["visits"]=json!(16);x["distance"]=json!(2);assert_eq!(k60_cell(&x),Some(14));
        x["locked20"]=json!(true);assert_eq!(k60_cell(&x),None);
        x["locked20"]=json!(false);x["rival"]=Value::Null;assert_eq!(k60_cell(&x),None);
    }
}

fn k61_cell(x:&Value,bounds:&Value)->Option<usize>{
    if x["visits"]!=4||x["locked20"]!=false||x["rival"].is_null(){return None}
    let a=x["move"].as_u64()? as u16;
    let es=x["edges"].as_array()?;
    let e=es.iter().find(|e|e[0].as_u64()==Some(a as u64))?;
    let n=e[1].as_u64()?;let w=e[2].as_f64()?;
    if n==0{return Some(0)}
    let l=k52_bound(bounds,a).0;
    let superior=es.iter().any(|r|{
        let m=r[0].as_u64().unwrap() as u16;
        let nn=r[1].as_u64().unwrap();let ww=r[2].as_f64().unwrap();
        let u=k52_bound(bounds,m).1;
        m!=a&&nn>0&&u!=-1.0&&u>l&&ww*n as f64>w*nn as f64
    });
    Some((if w<0.0{1}else{3})+usize::from(superior))
}
#[cfg(test)]
mod k61_tests{
    use super::*;
    #[test]fn observed_contrast_classes(){
        let bounds=json!([[1,-1,1],[2,-1,1],[3,-1,-1]]);
        let mut x=json!({"visits":4,"distance":1,"move":1,"rival":2,"locked20":false,"edges":[[1,0,0.0,0.3],[2,2,-0.5,0.4],[3,2,1.0,0.3]]});
        assert_eq!(k61_cell(&x,&bounds),Some(0));
        x["edges"][0][1]=json!(2);x["edges"][2][1]=json!(0);x["edges"][2][2]=json!(0.0);
        x["edges"][0][2]=json!(-1.0);assert_eq!(k61_cell(&x,&bounds),Some(2));
        x["edges"][1][2]=json!(-1.5);assert_eq!(k61_cell(&x,&bounds),Some(1));
        x["edges"][0][2]=json!(0.0);assert_eq!(k61_cell(&x,&bounds),Some(3));
        x["edges"][1][2]=json!(0.5);assert_eq!(k61_cell(&x,&bounds),Some(4));
        x["locked20"]=json!(true);assert_eq!(k61_cell(&x,&bounds),None);
        x["locked20"]=json!(false);x["rival"]=Value::Null;assert_eq!(k61_cell(&x,&bounds),None);
    }
}

fn k62_pooled(n:u32,w:f64,samples:[f64;2],l:f64,u:f64)->f64{
    ((w-samples[0]-samples[1])/(n+2) as f64).clamp(l,u)
}
fn k62_child(root:&mut Node,m:u16,ev:&mut External,l:f64,u:f64)->Result<Value,String>{
    let calls=ev.calls;let bit=1u64<<m;
    let edge=root.edges.as_mut().unwrap().iter_mut().find(|e|e.m==m).unwrap();
    let n=edge.n;let w=edge.w;
    let child=edge.child.get_or_insert_with(||Box::new(if root.p==1{Node::new(root.a|bit,root.b,-1)}else{Node::new(root.a,root.b|bit,1)}));
    let unexpanded=child.edges.is_none();
    let snapshot=|node:&Node|->Vec<Value>{node.edges.as_ref().map_or_else(Vec::new,|es|es.iter().map(|e|json!([e.m,e.n,e.w])).collect())};
    let pre=snapshot(child);let mut samples=[0.0;2];let mut terminal=0;
    for z in &mut samples{let(v,t)=child.visit(ev)?;*z=v;terminal+=u32::from(t);}
    let post=snapshot(child);assert_eq!(ev.calls-calls,2-terminal);
    Ok(json!({"old_root_n":n,"old_root_w":w,"starts_unexpanded":unexpanded,"pre_edges":pre,"edges":post,"samples":samples,"terminal_leaves":terminal,"visits":2,"nn":ev.calls-calls,"raw":(w-samples[0]-samples[1])/(n+2) as f64,"value":k62_pooled(n,w,samples,l,u)}))
}
fn k62_target(root:&mut Node,low:&Value,bounds:&Value,ev:&mut External)->Result<Value,String>{
    let t=Instant::now();let calls=ev.calls;let a=low["move"].as_u64().unwrap() as u16;
    let votes:Vec<_>=root.edges.as_ref().unwrap().iter().map(|e|(e.m,e.n)).collect();
    let b=k52_candidate(a,&votes,bounds);let mut chosen=a;let mut children=vec![];let mut values=vec![];
    if let Some(b)=b{
        for m in [a,b]{let(l,u)=k52_bound(bounds,m);
            if l==u{children.push(Value::Null);values.push(l)}
            else{let z=k62_child(root,m,ev,l,u)?;values.push(z["value"].as_f64().unwrap());children.push(z);}
        }
        if values[1]>values[0]{chosen=b;}
    }
    assert!(ev.calls-calls<=4);
    Ok(json!({"mode":"pooled62","incumbent":a,"rival":b,"chosen":chosen,"children":children,"values":values,"extra_nn":ev.calls-calls,"reason":if b.is_some(){"compared"}else{"no_nondominated_rival"},"wall_ns":t.elapsed().as_nanos() as u64}))
}
#[cfg(test)]
mod k62_tests{
    use super::*;
    #[test]fn pooled_sign_and_bounds(){
        assert!((k62_pooled(2,1.0,[-0.5,0.5],-1.0,1.0)-0.25).abs()<1e-15);
        assert_eq!(k62_pooled(0,0.0,[0.5,0.5],-1.0,1.0),-0.5);
        assert_eq!(k62_pooled(0,0.0,[-1.0,-1.0],-1.0,0.0),0.0);
        assert_eq!(k62_pooled(0,0.0,[1.0,1.0],0.0,1.0),0.0);
    }
}

fn k63_free(a:u16,b:u16,q:[Option<f64>;2])->u16{
    if matches!(q,[Some(x),Some(y)] if y>x){b}else{a}
}
fn k63_edge(s:&Value,m:u16)->(u64,f64){
    let z=s["edges"].as_array().unwrap().iter().find(|z|z[0]==m).unwrap();
    (z[1].as_u64().unwrap(),z[2].as_f64().unwrap())
}
fn k63_cell(s:&Value,a:u16,b:u16)->usize{
    let(n,w)=k63_edge(s,a);let(m,v)=k63_edge(s,b);
    if n==0{0}else if m==0{if w<0.0{1}else{2}}else if v*n as f64>w*m as f64{3}else if w<0.0{4}else{5}
}
fn k63_values(s:&Value,bd:&Value,a:u16,b:u16)->[Option<f64>;2]{
    [a,b].map(|m|{let(n,w)=k63_edge(s,m);let(l,u)=k52_bound(bd,m);
        if l==u{Some(l)}else if n>0{Some((w/n as f64).clamp(l,u))}else{None}})
}
#[cfg(test)]
mod k63_tests{
    use super::*;
    #[test]fn free_unknown_tie_and_superior(){
        assert_eq!(k63_free(3,5,[Some(-0.4),Some(0.2)]),5);
        assert_eq!(k63_free(3,5,[Some(0.2),Some(0.2)]),3);
        assert_eq!(k63_free(3,5,[None,Some(0.2)]),3);
        assert_eq!(k63_free(3,5,[Some(-0.2),None]),3);
    }
}

fn k64_pooled(n:u32,w:f64,sample:f64,l:f64,u:f64)->f64{
    ((w-sample)/(n+1) as f64).clamp(l,u)
}
fn k64_child(root:&mut Node,m:u16,ev:&mut External,l:f64,u:f64)->Result<Value,String>{
    let calls=ev.calls;let bit=1u64<<m;
    let edge=root.edges.as_mut().unwrap().iter_mut().find(|e|e.m==m).unwrap();
    let n=edge.n;let w=edge.w;
    let child=edge.child.get_or_insert_with(||Box::new(if root.p==1{Node::new(root.a|bit,root.b,-1)}else{Node::new(root.a,root.b|bit,1)}));
    let unexpanded=child.edges.is_none();
    let snapshot=|node:&Node|->Vec<Value>{node.edges.as_ref().map_or_else(Vec::new,|es|es.iter().map(|e|json!([e.m,e.n,e.w])).collect())};
    let pre=snapshot(child);let(v,t)=child.visit(ev)?;let terminal=u32::from(t);let post=snapshot(child);
    assert_eq!(ev.calls-calls,1-terminal);
    Ok(json!({"old_root_n":n,"old_root_w":w,"starts_unexpanded":unexpanded,"pre_edges":pre,"edges":post,"samples":[v],"terminal_leaves":terminal,"visits":1,"nn":ev.calls-calls,"raw":(w-v)/(n+1) as f64,"value":k64_pooled(n,w,v,l,u)}))
}
fn k64_target(root:&mut Node,low:&Value,bounds:&Value,ev:&mut External)->Result<Value,String>{
    let t=Instant::now();let calls=ev.calls;let a=low["move"].as_u64().unwrap() as u16;
    let votes:Vec<_>=root.edges.as_ref().unwrap().iter().map(|e|(e.m,e.n)).collect();
    let b=k52_candidate(a,&votes,bounds);let mut chosen=a;let mut children=vec![];let mut values=vec![];
    if let Some(b)=b{
        for m in [a,b]{let(l,u)=k52_bound(bounds,m);
            if l==u{children.push(Value::Null);values.push(l)}
            else{let z=k64_child(root,m,ev,l,u)?;values.push(z["value"].as_f64().unwrap());children.push(z);}
        }
        if values[1]>values[0]{chosen=b;}
    }
    assert!(ev.calls-calls<=2);
    Ok(json!({"mode":"pooled64","incumbent":a,"rival":b,"chosen":chosen,"children":children,"values":values,"extra_nn":ev.calls-calls,"reason":if b.is_some(){"compared"}else{"no_nondominated_rival"},"wall_ns":t.elapsed().as_nanos() as u64}))
}
#[cfg(test)]
mod k64_tests{
    use super::*;
    #[test]fn one_visit_pooled_sign_and_clamp(){
        assert_eq!(k64_pooled(0,0.0,-0.5,-1.0,1.0),0.5);
        assert_eq!(k64_pooled(1,-0.5,0.5,-1.0,1.0),-0.5);
        assert_eq!(k64_pooled(0,0.0,-1.0,-1.0,0.0),0.0);
        assert_eq!(k64_pooled(3,3.0,-1.0,-1.0,1.0),1.0);
    }
}

fn origin65_index(es:&[Edge],safe:&[bool],mode:u8)->usize{
    let n=es.iter().map(|e|e.n).sum::<u32>();let f=(n.max(1) as f64).sqrt();
    let unseen=mode==4&&es.iter().zip(safe).any(|(e,&ok)|ok&&e.n==0);
    let mut best=f64::NEG_INFINITY;let mut idx=None;
    for (i,e) in es.iter().enumerate(){
        if mode>=2&&!safe[i]||unseen&&e.n>0{continue}
        let q=if e.n>0{e.w/e.n as f64}else{0.0};
        let score=if unseen{e.prior}else{q+(2.0*e.prior)*f/(1+e.n) as f64};
        if score>best{best=score;idx=Some(i)}
    }
    idx.expect("nonempty allocation set")
}
fn origin65_value(e:&Edge,bd:(f64,f64))->Option<f64>{
    let(l,u)=bd;if l==u{Some(l)}else if e.n>0{Some((e.w/e.n as f64).clamp(l,u))}else{None}
}
fn origin65_read(es:&[Edge],safe:&[bool],bounds:&Value,fallback:u16)->u16{
    es.iter().zip(safe).filter_map(|(e,&ok)|if ok{origin65_value(e,k52_bound(bounds,e.m)).map(|q|(e,q))}else{None})
      .max_by(|(a,x),(b,y)|x.partial_cmp(y).unwrap().then_with(||a.n.cmp(&b.n)).then_with(||a.prior.partial_cmp(&b.prior).unwrap()).then_with(||b.m.cmp(&a.m)))
      .map_or(fallback,|(e,_)|e.m)
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Origin65Req{cmd:String,history:Vec<u16>,cap:u32,quartz:bool,cache:bool,allocation:u8,#[serde(default)]history_encoding:bool,#[serde(default)]prefix87:bool,#[serde(default)]geom89_seed:Option<u32>,#[serde(default)]compact90:bool,#[serde(default)]teacher91:bool,#[serde(default)]seq92:Option<Seq92Req>,#[serde(default)]seq93_id:Option<u8>,#[serde(default)]options96_id:Option<u8>,#[serde(default)]options96_audit:bool,#[serde(default)]readout101_id:Option<u8>,#[serde(default)]readout101_audit:bool,#[serde(default)]readout101_full_variance:bool,#[serde(default)]readout101_reference:bool,#[serde(default,deserialize_with="info102::present")]information102:Option<info102::Request>,#[serde(default)]anchor103:bool,#[serde(default)]reply105:bool}
#[derive(Deserialize,Clone,Copy)]#[serde(deny_unknown_fields)]
struct Seq92Req{teacher:bool,retention:bool,buy:[[f64;20];3],retain:[[f64;20];3]}
// Process-local immutable slots in the single server command thread. No hot-loop JSON coefficient parsing.
thread_local! {static SEQ93:std::cell::RefCell<[Option<Seq92Req>;8]>=const{std::cell::RefCell::new([None;8])};}
fn valid_seq93(m:&Seq92Req)->bool{m.buy.iter().chain(m.retain.iter()).flatten().all(|x|x.is_finite()&&x.abs()<=1e6)}
fn equal_seq93(a:&Seq92Req,b:&Seq92Req)->bool{
    a.teacher==b.teacher&&a.retention==b.retention&&a.buy.iter().chain(a.retain.iter()).flatten().zip(b.buy.iter().chain(b.retain.iter()).flatten()).all(|(x,y)|x.to_bits()==y.to_bits())
}
pub(super) fn register93(line:&str)->Value{
    #[derive(Deserialize)]#[serde(deny_unknown_fields)]
    struct Register{cmd:String,id:u8,model:Seq92Req}
    let r: Register=match serde_json::from_str(line){Ok(r)=>r,Err(e)=>return json!({"error":e.to_string()})};
    if r.cmd!="research_seq93_register"||r.id>=8||!valid_seq93(&r.model){return json!({"error":"invalid seq93 registration"})}
    SEQ93.with(|s|{let mut slots=s.borrow_mut();let z=&mut slots[r.id as usize];match z{
        Some(m) if equal_seq93(m,&r.model)=>json!({"status":"EXISTS","id":r.id}),
        Some(_)=>json!({"error":"seq93 registration conflict"}),
        None=>{*z=Some(r.model);json!({"status":"REGISTERED","id":r.id})}
    }})
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Origin70Choice{cmd:String,op:u8}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Origin76Choice{cmd:String,visits:u32,genes:Vec<String>,anchor:u16,#[serde(default)]target84:Option<u16>,#[serde(default)]trace85:bool,#[serde(default)]pair86:Option<[u16;2]>}
fn origin65_inner(line:&str)->Result<Value,String>{
    let mut q:Origin65Req=serde_json::from_str(line).map_err(|e|e.to_string())?;
    if let Some(request)=&q.information102{request.validate(&q)?;}
    if q.reply105 && !q.anchor103 {return Err("reply105 requires anchor103".into())}
    if q.anchor103 && (q.readout101_id!=Some(0)||!q.readout101_audit||q.information102.is_some()||q.readout101_reference||q.readout101_full_variance){
        return Err("anchor103 requires audited parent readout101_id=0 and no conflicting controller".into())
    }
    let registered93=q.seq93_id.is_some();
    if let Some(id)=q.seq93_id{
        if q.seq92.is_some(){return Err("seq93 dynamic/registered conflict".into())}
        q.seq92=Some(SEQ93.with(|s|s.borrow().get(id as usize).copied().flatten()).ok_or("unknown seq93 id")?);
    }
    if q.history_encoding && q.cmd!="research_gomoku7_origin76"{return Err("history_encoding only supported for origin76".into())}
    let k76=q.cmd=="research_gomoku7_origin76";let k75=q.cmd=="research_gomoku7_origin75";let k66=q.cmd=="research_gomoku7_origin66";let k72=q.cmd=="research_gomoku7_origin72";let k70=q.cmd=="research_gomoku7_origin70";let mut mode=q.allocation;
    if !q.quartz||!q.cache||(if k76{q.cap!=16||q.allocation!=3}else if k72||k75{q.cap!=6||q.allocation!=3}else if k70{q.cap!=5||q.allocation!=3}else if k66{q.cap!=5||!matches!(q.allocation,5|6)}else{q.cmd!="research_gomoku7_origin65"||q.cap!=4||q.allocation>4}){return Err("invalid origin65/66 allocation request".into())}
    if q.prefix87&&(!k76||!q.history_encoding){return Err("prefix87 requires history-aware origin76".into())}
    if q.geom89_seed.is_some()&&(!q.prefix87||!q.history_encoding||!k76||!matches!(q.geom89_seed,Some(101|41|211))){return Err("invalid geom89 request".into())}
    if let Some(m)=&q.seq92{
        if q.geom89_seed.is_none()||q.teacher91||(!registered93&&!valid_seq93(m)){return Err("invalid seq92 configuration".into())}
    }
    if q.teacher91&&q.geom89_seed.is_none(){return Err("teacher91 requires native geom89 request".into())}
    if q.compact90&&q.geom89_seed.is_none(){return Err("compact90 requires native geom89 request".into())}
    let model96=if let Some(id)=q.options96_id{
        if q.geom89_seed.is_none()||!q.compact90||q.teacher91||q.seq92.is_some(){return Err("options96 requires compact geom89 and excludes other controllers".into())}
        Some(options96::model(id).ok_or("unknown options96 model")?)
    }else{if q.options96_audit{return Err("options96 audit without model".into())}None};
    let model101=if let Some(id)=q.readout101_id{
        if q.geom89_seed.is_none()||!q.compact90||q.teacher91||q.seq92.is_some()||q.options96_id.is_some(){return Err("readout101 requires compact geom89 and excludes other controllers".into())}
        Some(readout101::model(id).ok_or("unknown readout101 model")?)
    }else{if q.readout101_audit||q.readout101_full_variance||q.readout101_reference{return Err("readout101 flags without model".into())}None};
    let started=Instant::now();let b=parse_history(&q.history,7)?;
    let p=1-2*(q.history.len()%2) as i8;let ob=oriented(&b,if p==1{1}else{2});
    let mut a=0;let mut bb=0;for(m,&x) in b.iter().enumerate(){if x==1{a|=1u64<<m}else if x==2{bb|=1u64<<m}}
    let t=Instant::now();let part=pf::combined(&ob,7)?;let proof_ns=t.elapsed().as_nanos() as u64;
    let base=&part["cold"]["receipt"];
    let mut out=json!({"schema":if k76{"quartz_gomoku7_origin76_v1"}else if k75{"quartz_gomoku7_origin75_v1"}else if k72{"quartz_gomoku7_origin72_v1"}else if k70{"quartz_gomoku7_origin70_v1"}else if k66{"quartz_gomoku7_origin66_v1"}else{"quartz_gomoku7_origin65_v1"},"history":q.history,"cap":if k70||k72||k75||k76{4}else{q.cap},"lock":true,"partial":Value::Null,"replacement":false,"original_move":Value::Null,"nn":0,"visits":0,"terminal_leaves":0,"votes":[],"distance":Value::Null,"prior_best":Value::Null,"proof_ns":proof_ns});
    if let Some(m)=base["gate"].as_u64().map(|x|x as u16){
        let bd=base["bounds"].as_array().unwrap().iter().find(|r|r[0]==m).unwrap();
        let stone=if p==1{a}else{bb};let kind=if won(stone|1u64<<m){"WIN1"}else if bd[1]==1{"WIN3"}else if bd[1]==0{"DRAW"}else if bd[2]==-1{"LOSE2"}else{"UNKNOWN"};
        out["move"]=json!(m);out["kind"]=json!("CERTIFICATE");out["proof"]=json!(kind);out["original_move"]=json!(m);
    }else if !part["cert"].is_null(){
        out["move"]=part["cert"].clone();out["kind"]=json!("PARTIAL47");out["proof"]=json!(if part["exact"]["complete"]==true{"EXACT42"}else{"INTERVAL"});
        if !q.compact90{out["partial"]=part;}
    }else{
        let mut ev=External{calls:0,physical:0,trace:vec![],traced:false,cache:Some(ExactCache54::default()),keys:vec![],hits:vec![]};
        let mut root=Node::new(a,bb,p);if q.history_encoding{root.recent=Some(Recent82::new());}let (_,term)=root.expand(&mut ev)?;assert!(!term);
        let bd=&part["bounds"];let es=root.edges.as_ref().unwrap();
        let mut safe:Vec<_>=es.iter().map(|e|k52_bound(bd,e.m).1>-1.0).collect();
        if !safe.iter().any(|&x|x){safe.fill(true)}
        let mut steps=Vec::with_capacity(q.cap as usize);let mut terminal=0;let mut paths:Vec<Vec<u16>>=vec![];
        let mut stop87=None;
        if let Some(request)=&q.information102{
            let result=info102::run(&q,request,&mut root,&safe,bd,&mut ev)?;
            stop87=Some(result.chosen);
            steps=result.steps;
            terminal=result.terminal;
            out["cap"]=json!(steps.len());
            out["information102"]=result.receipt;
        }else if q.prefix87{
            let mask=root.edges.as_ref().unwrap().iter().zip(&safe).filter(|(_,ok)|**ok).fold(0u64,|v,(e,_)|v|1u64<<e.m);
            let(own,opp)=if p==1{(a,bb)}else{(bb,a)};let g=geometry7::geometry(own,opp,mask);
            let mut trace87=Vec::new();let mut chosen87=None;let mut decisions89=Vec::new();let mut rescued91=false;let mut teacher_trace91=Vec::new();let mut seq_active92=false;let mut seq_prev92:Option<u16>=None;let mut seq_trace92=Vec::new();let mut state96=options96::State::default();let mut trace96=Vec::new();
            let mut initial101=[geom89::Cell::default();49];let mut count101=0usize;let mut trace101=Vec::new();
            for k in 0..=4{
                if matches!(k,0|1|2|4){
                    let es=root.edges.as_ref().unwrap();
                    let prior=es.iter().zip(&safe).filter(|(_,ok)|**ok).map(|(e,_)|e).max_by(|a,b|a.prior.partial_cmp(&b.prior).unwrap().then_with(||b.m.cmp(&a.m))).unwrap().m;
                    let vs:Vec<_>=es.iter().map(|e|(e.m,e.n)).collect();
                    let fallback=if k==0{prior}else{pf::replace(es[leader(es)].m,&vs,bd,7)};
                    let inc=origin65_read(es,&safe,bd,fallback);
                    let inc=if es.iter().zip(&safe).any(|(e,&ok)|ok&&e.m==inc){inc}else{prior};
                    if let Some(model)=model101{
                        let seed=q.geom89_seed.unwrap();
                        let mut cells=[geom89::Cell::default();49];
                        for (i,e) in es.iter().enumerate(){let(l,u)=k52_bound(bd,e.m);let mut gg=[0;6];gg.copy_from_slice(&g[e.m as usize][..6]);cells[i]=geom89::Cell{m:e.m,safe:u16::from(safe[i]),n:e.n,w:e.w,p:e.prior,l,u,g:gg};}
                        let cells=&cells[..es.len()];
                        if k==0{count101=cells.len();initial101[..count101].copy_from_slice(cells);}
                        let d=geom89::decide(cells,q.history.len(),k,seed,inc);
                        let selected=if d.fallback==0&&d.go==0&&!q.readout101_reference{readout101::select(model,cells,&initial101[..count101],q.history.len(),k,seed,d.m,q.readout101_full_variance)}else{None};
                        let accepted=d.fallback==0&&(d.go!=0||selected.is_some());
                        let snapshot=||{
                            let targets:Vec<(u8,u16)>=[5u8,6].into_iter().filter_map(|op|origin66_target(es,&safe,bd,inc,op).map(|i|es[i].m).filter(|&m|m!=inc).map(|m|(op,m))).collect();
                            let pair_ok=targets.len()==2&&es.iter().any(|e|e.m==inc&&e.n>0&&{let(l,u)=k52_bound(bd,e.m);l!=u});
                            json!({"type":"prefix87_mid","k":k,"history":q.history,"edges":es.iter().map(|e|json!([e.m,e.n,e.w,e.prior])).collect::<Vec<_>>(),"bounds":bd,"safe":es.iter().zip(&safe).filter_map(|(e,&ok)|ok.then_some(e.m)).collect::<Vec<_>>(),"incumbent":inc,"targets":targets,"geometry":es.iter().zip(&safe).filter_map(|(e,&ok)|ok.then_some((e.m,g[e.m as usize]))).collect::<Vec<_>>(),"logical":ev.calls,"physical":ev.physical,"pair_ok":pair_ok,"paths":paths,"steps":steps})
                        };
                        let (base,go,played,detail)=if accepted{
                            if q.readout101_audit{trace87.push(snapshot());}
                            (d.m,d.go!=0,selected.as_ref().map_or(d.m,|x|x.m),selected.as_ref().map_or(Value::Null,|x|x.receipt()))
                        }else{
                            let mut snap=snapshot();if q.readout101_audit{trace87.push(snap.clone());}
                            snap["type"]=json!("readout101_mid");
                            snap["initial"]=json!({"k":0,"history":q.history,"edges":initial101[..count101].iter().map(|e|json!([e.m,e.n,e.w,e.p])).collect::<Vec<_>>(),"bounds":bd,"safe":initial101[..count101].iter().filter(|e|e.safe!=0).map(|e|e.m).collect::<Vec<_>>(),"geometry":initial101[..count101].iter().filter(|e|e.safe!=0).map(|e|json!([e.m,e.g])).collect::<Vec<_>>()});
                            snap["base"]=if d.fallback==0{json!(d.m)}else{Value::Null};
                            snap["basego"]=if d.fallback==0{json!(d.go!=0)}else{Value::Null};
                            snap["reason"]=json!(if d.fallback!=0{"GEOM_REFERENCE"}else if q.readout101_reference{"FORCED_REFERENCE"}else{"READOUT_BOUNDARY"});
                            emit_stdout_json_value(&snap);
                            let Some(ServerCommandInput::Json(line))=read_stdin_command() else{return Err("missing readout101 choice".into())};
                            #[derive(Deserialize)]#[serde(deny_unknown_fields)]
                            struct Reply101{cmd:String,base:u16,go:bool,#[serde(rename="move")]m:u16}
                            let r:Reply101=serde_json::from_str(&line).map_err(|e|e.to_string())?;
                            let allowed=|m:u16|es.iter().zip(&safe).any(|(e,&ok)|ok&&e.m==m);
                            if r.cmd!="readout101_choice"||!allowed(r.base)||!allowed(r.m)||(k==4&&r.go)||(r.go&&r.m!=r.base)||(d.fallback==0&&(r.base!=d.m||r.go!=(d.go!=0))){return Err("invalid readout101 choice".into())}
                            (r.base,r.go,r.m,json!({"extra_calls":0,"reason":snap["reason"]}))
                        };
                        trace101.push(json!({"k":k,"base":base,"move":played,"go":go,"native":accepted,"physical":ev.physical,"detail":detail}));
                        decisions89.push(json!({"k":k,"native":d.fallback==0,"move":base,"go":go,"gain":d.gain,"margin":d.margin,"fallback":d.fallback}));
                        if !go{
                            chosen87=Some(played);
                            if q.anchor103 && k==0 {
                                let snap=snapshot();
                                if let Some(result)=info102::anchor103(snap,played,&mut root,&safe,bd,&mut ev,q.reply105)?{
                                    chosen87=Some(result.chosen);
                                    terminal+=result.terminal;
                                    paths.extend(result.paths);
                                    steps.extend(result.steps);
                                    out["anchor103"]=result.receipt;
                                }
                            }
                            break
                        }
                    }else if let Some(model)=model96{
                        let seed=q.geom89_seed.unwrap();
                        let mut cells=[geom89::Cell::default();49];
                        for (i,e) in es.iter().enumerate(){let(l,u)=k52_bound(bd,e.m);let mut gg=[0;6];gg.copy_from_slice(&g[e.m as usize][..6]);cells[i]=geom89::Cell{m:e.m,safe:u16::from(safe[i]),n:e.n,w:e.w,p:e.prior,l,u,g:gg};}
                        let cells=&cells[..es.len()];
                        let d=geom89::decide(cells,q.history.len(),k,seed,inc);
                        let before=state96;
                        let choice=if d.fallback==0{options96::decide(model,cells,q.history.len(),k,seed,ev.physical,d.m,d.go!=0,inc,&mut state96)}else{None};
                        let native=choice.is_some();
                        let snapshot=||{
                            let targets:Vec<(u8,u16)>=[5u8,6].into_iter().filter_map(|op|origin66_target(es,&safe,bd,inc,op).map(|i|es[i].m).filter(|&m|m!=inc).map(|m|(op,m))).collect();
                            let pair_ok=targets.len()==2&&es.iter().any(|e|e.m==inc&&e.n>0&&{let(l,u)=k52_bound(bd,e.m);l!=u});
                            json!({"type":"prefix87_mid","k":k,"history":q.history,"edges":es.iter().map(|e|json!([e.m,e.n,e.w,e.prior])).collect::<Vec<_>>(),"bounds":bd,"safe":es.iter().zip(&safe).filter_map(|(e,&ok)|ok.then_some(e.m)).collect::<Vec<_>>(),"incumbent":inc,"targets":targets,"geometry":es.iter().zip(&safe).filter_map(|(e,&ok)|ok.then_some((e.m,g[e.m as usize]))).collect::<Vec<_>>(),"logical":ev.calls,"physical":ev.physical,"pair_ok":pair_ok,"paths":paths,"steps":steps})
                        };
                        let x=if let Some(x)=choice{
                            if q.options96_audit{trace87.push(snapshot());}x
                        }else{
                            let mut snap=snapshot();if q.options96_audit{trace87.push(snap.clone());}
                            snap["type"]=json!("options96_mid");
                            snap["options96_state"]=json!({"bases":&before.bases[..before.count],"prior":if before.count>0{Some(before.prior)}else{None},"target":if before.count>0{Some(before.target)}else{None},"reason":if d.fallback!=0{"GEOM_REFERENCE"}else{"OPTION_TIE"}});
                            emit_stdout_json_value(&snap);
                            let Some(ServerCommandInput::Json(line))=read_stdin_command() else{return Err("missing options96 choice".into())};
                            #[derive(Deserialize)]#[serde(deny_unknown_fields)]
                            struct Reply96{cmd:String,base:u16,#[serde(rename="move")]m:u16,go:bool,target:u32}
                            let r:Reply96=serde_json::from_str(&line).map_err(|e|e.to_string())?;
                            let x=options96::Choice{base:r.base,m:r.m,go:r.go,target:r.target};
                            if r.cmd!="options96_choice"||!state96.accept(model,cells,k,inc,x){return Err("invalid options96 choice".into())}x
                        };
                        trace96.push(json!({"k":k,"base":x.base,"move":x.m,"go":x.go,"target":x.target,"native":native,"physical":ev.physical,"reason":if native{"NATIVE"}else if d.fallback!=0{"GEOM_REFERENCE"}else{"OPTION_TIE"}}));
                        if !x.go{chosen87=Some(x.m);break}
                    }else{
                    let mut native89=false;let mut d89=None;let before91=rescued91;let mut tg91=None;let mut sd92=None;
                    if let Some(seed)=q.geom89_seed{
                        let mut cells=[geom89::Cell::default();49];
                        for (i,e) in es.iter().enumerate(){let(l,u)=k52_bound(bd,e.m);let mut gg=[0;6];gg.copy_from_slice(&g[e.m as usize][..6]);cells[i]=geom89::Cell{m:e.m,safe:u16::from(safe[i]),n:e.n,w:e.w,p:e.prior,l,u,g:gg};}
                        let d=if let Some(m)=&q.seq92{
                            let(mut d,x)=geom89::decide_features(&cells[..es.len()],q.history.len(),k,seed,inc);
                            if let Some(v)=x.and_then(|x|geom89::seq_decide92(d,&x,k,seq_active92,seq_prev92,m.teacher,m.retention,&m.buy,&m.retain)){
                                assert!(es.iter().zip(&safe).any(|(e,&ok)|ok&&e.m==v.m));
                                sd92=Some(json!({"k":k,"base":v.base,"basego":v.basego,"prev":seq_prev92,"before":seq_active92,"after":v.active,"go":v.go,"move":v.m,"gain":v.gain,"retain_gain":v.retain_gain,"teacher_gain":v.teacher_gain,"native":true}));
                                seq_active92=v.active;seq_prev92=Some(v.base);d.m=v.m;d.go=u16::from(v.go);
                            }else if d.fallback==0{d.fallback=4;}
                            d
                        }else if q.teacher91{geom89::decide_teacher(&cells[..es.len()],q.history.len(),k,seed,inc,&mut rescued91,&mut tg91)}else{geom89::decide(&cells[..es.len()],q.history.len(),k,seed,inc)};
                        native89=d.fallback==0;d89=Some(d);
                    }
                    // Compact mode skips output-only JSON for accepted native decisions.
                    // Fallback snapshots retain their complete original callback contract.
                    let snap=if !q.compact90||!native89 {Some({
                    let targets:Vec<(u8,u16)>=[5u8,6].into_iter().filter_map(|op|origin66_target(es,&safe,bd,inc,op).map(|i|es[i].m).filter(|&m|m!=inc).map(|m|(op,m))).collect();
                    let pair_ok=targets.len()==2&&es.iter().any(|e|e.m==inc&&e.n>0&&{let(l,u)=k52_bound(bd,e.m);l!=u});
                    json!({"type":"prefix87_mid","k":k,"history":q.history,"edges":es.iter().map(|e|json!([e.m,e.n,e.w,e.prior])).collect::<Vec<_>>(),"bounds":bd,"safe":es.iter().zip(&safe).filter_map(|(e,&ok)|ok.then_some(e.m)).collect::<Vec<_>>(),"incumbent":inc,"targets":targets,"geometry":es.iter().zip(&safe).filter_map(|(e,&ok)|ok.then_some((e.m,g[e.m as usize]))).collect::<Vec<_>>(),"logical":ev.calls,"physical":ev.physical,"pair_ok":pair_ok,"paths":paths,"steps":steps})
                    })}else{None};
                    if native89{
                        let d=d89.unwrap();assert!(es.iter().zip(&safe).any(|(e,&ok)|ok&&e.m==d.m));
                        if let Some(snap)=snap{trace87.push(snap)}decisions89.push(json!({"k":k,"native":true,"move":d.m,"go":d.go!=0,"gain":d.gain,"margin":d.margin,"fallback":0}));
                        if q.teacher91{teacher_trace91.push(json!({"k":k,"before":before91,"after":rescued91,"gain":tg91}));}
                        if let Some(v)=sd92{seq_trace92.push(v);}
                        if d.go==0{chosen87=Some(d.m);break}
                    }else{
                    let mut snap=snap.expect("fallback snapshot");if q.teacher91{snap["rescued91"]=json!(rescued91);}if q.seq92.is_some(){snap["seq92_state"]=json!({"active":seq_active92,"prev":seq_prev92});}emit_stdout_json_value(&snap);trace87.push(snap);
                    let Some(ServerCommandInput::Json(line))=read_stdin_command() else{return Err("missing prefix87 choice".into())};
                    #[derive(Deserialize)]#[serde(deny_unknown_fields)]struct Prefix87Choice{cmd:String,go:bool,#[serde(rename="move")]m:u16,#[serde(default)]rescued91:Option<bool>,#[serde(default)]seq92_reply:Option<Value>}
                    let x:Prefix87Choice=serde_json::from_str(&line).map_err(|e|e.to_string())?;
                    if x.cmd!="prefix87_choice"||!es.iter().zip(&safe).any(|(e,&ok)|ok&&e.m==x.m)||(k==4&&x.go){return Err("invalid prefix87 choice".into())}
                    if q.teacher91{
                        let flag=x.rescued91.ok_or("teacher91 fallback requires rescued91 flag")?;
                        if rescued91&&!flag || flag&&!rescued91&&(!x.go||k==4){return Err("invalid teacher91 fallback state".into())}
                        rescued91=flag;teacher_trace91.push(json!({"k":k,"before":before91,"after":rescued91,"gain":tg91}));
                    }else if x.rescued91.is_some(){return Err("rescued91 only for teacher91".into())}
                    if q.seq92.is_some(){
                        let mut v=x.seq92_reply.ok_or("seq92 fallback requires seq92_reply")?;
                        let base=v["base"].as_u64().filter(|m|*m<49).ok_or("invalid seq92 base")? as u16;
                        let bgo=v["basego"].as_bool().ok_or("invalid seq92 basego")?;
                        let after=v["after"].as_bool().ok_or("invalid seq92 after")?;
                        if v["k"]!=json!(k)||v["prev"]!=json!(seq_prev92)||v["before"]!=json!(seq_active92)||v["move"]!=json!(x.m)||v["go"]!=json!(x.go)||!es.iter().zip(&safe).any(|(e,&ok)|ok&&e.m==base)||after!=(seq_active92||(x.go&&!bgo))||(!seq_active92&&bgo&&!x.go)||["gain","retain_gain","teacher_gain"].iter().any(|a|v[*a].as_f64().is_none_or(|f|!f.is_finite())){
                            return Err("invalid seq92 fallback state".into())
                        }
                        v["native"]=json!(false);seq_trace92.push(v);seq_active92=after;seq_prev92=Some(base);
                    }else if x.seq92_reply.is_some(){return Err("seq92_reply only for seq92".into())}
                    if let Some(d)=d89{decisions89.push(json!({"k":k,"native":false,"move":x.m,"go":x.go,"gain":d.gain,"margin":d.margin,"fallback":d.fallback}));}
                    if !x.go{chosen87=Some(x.m);break}
                    }
                    }
                }
                let es=root.edges.as_mut().unwrap();let i=origin65_index(es,&safe,3);let e=&mut es[i];
                let child=e.child.get_or_insert_with(||Box::new(Node::child(a,bb,p,e.m,&root.recent)));
                let mut path=vec![e.m];let(v,t)=child.visit_path(&mut ev,&mut path)?;paths.push(path);let v=-v;e.n+=1;e.w+=v;terminal+=u32::from(t);
                steps.push(json!([e.m,v,t,ev.calls,ev.physical]));
            }
            stop87=chosen87;out["cap"]=json!(steps.len());out["prefix87"]=json!({"trace":trace87,"chosen":stop87});
            if q.compact90{out["prefix87"]["paths"]=json!(paths);}
            if let Some(id)=q.readout101_id{out["readout101"]=json!({"id":id,"trace":trace101,"full_variance":q.readout101_full_variance,"audit":q.readout101_audit,"reference":q.readout101_reference,"roundoff_scope":"empirical 1e-10 near-tie guard; reference fallback; no universal libm bound"});}
            if let Some(id)=q.options96_id{out["options96"]=json!({"id":id,"trace":trace96});}
            else if let Some(seed)=q.geom89_seed{out["geom89"]=json!({"source":geom89::SOURCE_SHA,"seed":seed,"decisions":decisions89});}
            if q.teacher91{out["teacher91"]=json!({"rescued":rescued91,"trace":teacher_trace91});}
            if q.seq92.is_some(){out["seq92"]=json!({"active":seq_active92,"prev":seq_prev92,"trace":seq_trace92});}
        }else{
        for _ in 0..4{
            let es=root.edges.as_mut().unwrap();let i=origin65_index(es,&safe,if k66||k70||k72||k75||k76{3}else{q.allocation});let e=&mut es[i];
            let child=e.child.get_or_insert_with(||Box::new(Node::child(a,bb,p,e.m,&root.recent)));
            let (v,t)=if k75||k76{let mut path=vec![e.m];let z=child.visit_path(&mut ev,&mut path)?;paths.push(path);z}else{child.visit(&mut ev)?};let v=-v;e.n+=1;e.w+=v;terminal+=u32::from(t);
            steps.push(json!([e.m,v,t,ev.calls,ev.physical]));
        }
        if k70||k72||k75||k76{
            let es=root.edges.as_ref().unwrap();
            let m=es[leader(es)].m;let vs:Vec<_>=es.iter().map(|e|(e.m,e.n)).collect();
            let fallback=pf::replace(m,&vs,bd,7);let inc=origin65_read(es,&safe,bd,fallback);
            let targets:Vec<(u8,u16)>=[5u8,6].into_iter().filter_map(|op|{
                origin66_target(es,&safe,bd,inc,op).map(|i|es[i].m).filter(|&m|m!=inc).map(|m|(op,m))
            }).collect();
            let mask=es.iter().zip(&safe).filter(|(_,ok)|**ok).fold(0u64,|v,(e,_)|v|1u64<<e.m);
            let (own,opp)=if p==1{(a,bb)}else{(bb,a)};
            let g=geometry7::geometry(own,opp,mask);
            let geom:Vec<_>=es.iter().zip(&safe).filter_map(|(e,&ok)|ok.then_some((e.m,g[e.m as usize]))).collect();
            let mut prefix=json!({"type":if k76{"origin76_prefix"}else if k75{"origin75_prefix"}else if k72{"origin72_prefix"}else{"origin70_prefix"},"history":q.history,"edges":es.iter().map(|e|json!([e.m,e.n,e.w,e.prior])).collect::<Vec<_>>(),"bounds":bd,"safe":es.iter().zip(&safe).filter_map(|(e,&ok)|ok.then_some(e.m)).collect::<Vec<_>>(),"incumbent":inc,"targets":targets,"geometry":geom,"logical":ev.calls,"physical":ev.physical});
            let pair_ok=targets.len()==2&&es.iter().any(|e|e.m==inc&&e.n>0&&{let(l,u)=k52_bound(bd,e.m);l!=u});
            if k72||k75||k76{prefix["pair_ok"]=json!(pair_ok);}
            emit_stdout_json_value(&prefix);
            let Some(ServerCommandInput::Json(line))=read_stdin_command() else{return Err("missing resident choice".into())};
            if k76{
                let c:Origin76Choice=serde_json::from_str(&line).map_err(|e|e.to_string())?;
                if c.cmd!="origin76_choice"||!(4..=16).contains(&c.visits)||!evolve_native76::valid(&c.genes)||!es.iter().zip(&safe).any(|(e,&ok)|ok&&e.m==c.anchor){return Err("invalid origin76 choice".into())}
                if let Some([f,b])=c.pair86{
                    if !q.history_encoding||c.visits!=7||c.target84.is_some()||c.trace85||!c.genes.is_empty()||f==b||![f,b].iter().all(|m|es.iter().zip(&safe).any(|(e,&ok)|ok&&e.m==*m)){return Err("invalid pair86 choice".into())}
                }
                if c.trace85&&c.target84.is_none(){return Err("trace85 requires target84".into())}
                if let Some(m)=c.target84 {
                    if !q.history_encoding||!(if c.trace85{matches!(c.visits,5|6|8)}else{c.visits==8})||!c.genes.is_empty()||m==c.anchor||!es.iter().zip(&safe).any(|(e,&ok)|ok&&e.m==m){return Err("invalid target84 choice".into())}
                }
                let mut pq=[0.;49];let mut pn=[0;49];for e in es{pn[e.m as usize]=e.n;if e.n>0{pq[e.m as usize]=e.w/e.n as f64;}}
                let mut front=Value::Null;let mut resolved=None;
                if c.visits>4&&pair_ok&&c.genes.iter().any(|s|s=="FRONT"){
                    let target=origin66_target(es,&safe,bd,c.anchor,5).map_or(c.anchor,|i|es[i].m);
                    let v=g[target as usize];
                    if v[0]>0||v[2]>0||v[3]>0||v[5]>0||v[1]>=2||v[4]>=2{
                        let t=Instant::now();front=frontier75::frontier(own,opp,target);front["wall_ns"]=json!(t.elapsed().as_nanos() as u64);
                        if front["bound"][0]==front["bound"][1]{resolved=Some(target)}
                    }
                }
                let mut trace85=Vec::new();let mut pair_trace86=Vec::new();let mut pair_go86=Vec::new();
                let snap85=|e:&Edge,k:u32,ev:&External|->Value{
                    let ch=e.child.as_ref().and_then(|c|c.edges.as_ref());
                    json!({"k":k,"n":e.n,"w":e.w,"physical":ev.physical,"logical":ev.calls,"expanded":ch.is_some(),"replies":ch.map_or_else(Vec::new,|es|es.iter().filter(|e|e.n>0).map(|e|json!([e.m,e.n,e.w])).collect())})
                };
                if c.trace85{let e=root.edges.as_ref().unwrap().iter().find(|e|Some(e.m)==c.target84).unwrap();trace85.push(snap85(e,0,&ev));}
                for j in 4..c.visits{
                    let es=root.edges.as_mut().unwrap();
                    let i=if let Some([f,b])=c.pair86{let m=if j==4{f}else{b};es.iter().position(|e|e.m==m).ok_or("pair86 missing")?}else if let Some(m)=c.target84{es.iter().position(|e|e.m==m).ok_or("target84 missing")?}else{evolve_native76::choose(es,&safe,bd,c.anchor,&c.genes,&pq,&pn,j,resolved)};let e=&mut es[i];
                    let child=e.child.get_or_insert_with(||Box::new(Node::child(a,bb,p,e.m,&root.recent)));
                    let mut path=vec![e.m];let(v,t)=child.visit_path(&mut ev,&mut path)?;paths.push(path);let v=-v;e.n+=1;e.w+=v;terminal+=u32::from(t);
                    steps.push(json!([e.m,v,t,ev.calls,ev.physical]));
                    if c.trace85&&matches!(j-3,1|2|4){trace85.push(snap85(e,j-3,&ev));}
                    if let Some(pair)=c.pair86{
                        let es=root.edges.as_ref().unwrap();
                        let snapshot=json!({"type":"pair86_mid","k":j-3,"pair":pair,"physical":ev.physical,"logical":ev.calls,"states":pair.iter().map(|m|snap85(es.iter().find(|e|e.m==*m).unwrap(),j-3,&ev)).collect::<Vec<_>>(),"steps":steps,"paths":paths});
                        pair_trace86.push(snapshot.clone());
                        if j<6{
                            emit_stdout_json_value(&snapshot);
                            let Some(ServerCommandInput::Json(line))=read_stdin_command() else{return Err("missing pair86 continuation".into())};
                            #[derive(Deserialize)]#[serde(deny_unknown_fields)]
                            struct Pair86Continue{cmd:String,go:bool}
                            let x:Pair86Continue=serde_json::from_str(&line).map_err(|e|e.to_string())?;
                            if x.cmd!="pair86_continue"{return Err("invalid pair86 continuation".into())}
                            pair_go86.push(x.go);
                            if !x.go{break;}
                        }
                    }
                }
                mode=3;out["cap"]=json!(steps.len());
                out["resident76"]=json!({"prefix":prefix,"choice":{"visits":c.visits,"genes":c.genes,"anchor":c.anchor},"paths":paths,"frontier":front,"resolved":resolved});
                if let Some(m)=c.target84{out["resident76"]["target84"]=json!(m);}
                if c.trace85{out["resident76"]["trace85"]=json!(trace85);}
                if let Some(pair)=c.pair86{out["resident76"]["pair86"]=json!(pair);out["resident76"]["pair_trace86"]=json!(pair_trace86);out["resident76"]["pair_go86"]=json!(pair_go86);}
            }else{
            let c:Origin70Choice=serde_json::from_str(&line).map_err(|e|e.to_string())?;
            if k75{
                if c.cmd!="origin75_choice"||c.op>9||(c.op!=0&&!pair_ok){return Err("invalid origin75 choice".into())}
                let mut ms=vec![inc];ms.extend(targets.iter().map(|x|x.1));
                let bounds=|root:&Node|->Vec<[i32;3]>{
                    ms.iter().map(|&m|{let e=root.edges.as_ref().unwrap().iter().find(|e|e.m==m).unwrap();
                    let z=e.child.as_ref().map_or([-1,1],|c|{let x=c.terminal_bound();[-x[1],-x[0]]});
                    let(l,u)=k52_bound(bd,m);let l=(l as i32).max(z[0]);let u=(u as i32).min(z[1]);assert!(l<=u);[m as i32,l,u]}).collect()
                };
                let before=bounds(&root);let mut front=Value::Null;
                let schedule:Vec<u16>=if c.op==0||c.op>=7{vec![]}else{vec![ms[((c.op-1)%3) as usize];if c.op<=3{1}else{2}]};
                mode=3;
                for &target in &schedule{
                    let es=root.edges.as_mut().unwrap();let e=es.iter_mut().find(|e|e.m==target).unwrap();
                    let child=e.child.get_or_insert_with(||Box::new(Node::child(a,bb,p,e.m,&root.recent)));
                    let mut path=vec![e.m];let(v,t)=child.visit_path(&mut ev,&mut path)?;paths.push(path);let v=-v;e.n+=1;e.w+=v;terminal+=u32::from(t);
                    steps.push(json!([e.m,v,t,ev.calls,ev.physical]));
                }
                let mut after=bounds(&root);
                if c.op>=7{
                    let i=(c.op-7) as usize;let start=Instant::now();front=frontier75::frontier(own,opp,ms[i]);front["wall_ns"]=json!(start.elapsed().as_nanos() as u64);
                    let x=&front["bound"];after[i][1]=after[i][1].max(x[0].as_i64().unwrap() as i32);after[i][2]=after[i][2].min(x[1].as_i64().unwrap() as i32);assert!(after[i][1]<=after[i][2]);
                }
                out["resident75"]=json!({"prefix":prefix,"op":c.op,"schedule":schedule});
                out["typed75"]=json!({"paths":paths,"before":before,"after":after,"frontier":front});
                out["cap"]=json!(steps.len());
            }else if k72{
                if c.cmd!="origin72_choice"||(c.op!=0&&(!pair_ok||!matches!(c.op,5|6|7|8))){return Err("invalid origin72 choice".into())}
                let schedule:Vec<u16>=if c.op==0{vec![]}else{let target=targets.iter().find(|(o,_)|*o==if c.op>=7{c.op-2}else{c.op}).unwrap().1;if c.op>=7{vec![target,inc]}else{vec![target]}};
                mode=if c.op==0{3}else{c.op};
                out["resident72"]=json!({"prefix":prefix,"op":c.op,"schedule":schedule});
                for target in schedule{
                    let es=root.edges.as_mut().unwrap();let e=es.iter_mut().find(|e|e.m==target).unwrap();
                    let child=e.child.get_or_insert_with(||Box::new(Node::child(a,bb,p,e.m,&root.recent)));
                    let before=ev.physical;let(v,t)=child.visit(&mut ev)?;let v=-v;e.n+=1;e.w+=v;terminal+=u32::from(t);
                    assert!(ev.physical-before<=1);steps.push(json!([e.m,v,t,ev.calls,ev.physical]));
                }
                out["cap"]=json!(steps.len());
            }else{
                if c.cmd!="origin70_choice" || (c.op!=0&&!targets.iter().any(|(o,_)|*o==c.op)){return Err("invalid origin70 choice".into())}
                mode=if c.op==0{3}else{c.op};
                out["resident70"]=json!({"prefix":prefix,"op":c.op});
            }
            }
        }
        if k66||(k70&&mode>=5){
            let es=root.edges.as_ref().unwrap();let m=es[leader(es)].m;let vs:Vec<_>=es.iter().map(|e|(e.m,e.n)).collect();
            let fallback=pf::replace(m,&vs,bd,7);let inc=origin65_read(es,&safe,bd,fallback);
            let target=origin66_target(es,&safe,bd,inc,mode);
            let before=ev.calls;let phys=ev.physical;
            let pre=es.iter().map(|e|json!([e.m,e.n,e.w,e.prior])).collect::<Vec<_>>();
            let target_move=target.map(|i|es[i].m);
            if let Some(i)=target{
                let e=&mut root.edges.as_mut().unwrap()[i];
                let child=e.child.get_or_insert_with(||Box::new(Node::child(a,bb,p,e.m,&root.recent)));
                let(v,t)=child.visit(&mut ev)?;let v=-v;e.n+=1;e.w+=v;terminal+=u32::from(t);
                steps.push(json!([e.m,v,t,ev.calls,ev.physical]));
            }
            assert!(ev.calls-before<=1&&ev.physical-phys<=1);
            out["operation66"]=json!({"prefix_edges":pre,"prefix_move":inc,"prefix_logical":before,"prefix_physical":phys,"target":target_move,"extra_logical":ev.calls-before,"extra_physical":ev.physical-phys});
            out["cap"]=json!(steps.len());
        }
        }
        let es=root.edges.as_ref().unwrap();let m=es[leader(es)].m;let votes:Vec<_>=es.iter().map(|e|(e.m,e.n)).collect();
        let fallback=pf::replace(m,&votes,bd,7);let chosen=stop87.unwrap_or_else(||if k66||k70||k72||k75||k76||matches!(mode,1|3|4){origin65_read(es,&safe,bd,fallback)}else{fallback});
        let mut pi=0;for i in 1..es.len(){if es[i].prior>es[pi].prior{pi=i}}
        assert_eq!(ev.calls,1+steps.len() as u32-terminal);assert_eq!(ev.calls,ev.physical+ev.hits.len() as u32);
        if !q.compact90{out["partial"]=part;}out["move"]=json!(chosen);out["original_move"]=json!(m);out["replacement"]=json!(fallback!=m);
        out["nn"]=json!(ev.calls);out["visits"]=json!(steps.len());out["terminal_leaves"]=json!(terminal);out["votes"]=json!(votes);out["distance"]=json!(distance(es));out["prior_best"]=json!(es[pi].m);out["kind"]=json!("CAP");out["proof"]=json!("UNRESOLVED");
        if !q.compact90{out["allocation65"]=json!({"mode":mode,"safe":es.iter().zip(&safe).filter_map(|(e,&ok)|ok.then_some(e.m)).collect::<Vec<_>>(),"steps":steps,"edges":es.iter().map(|e|json!([e.m,e.n,e.w,e.prior])).collect::<Vec<_>>(),"fallback":fallback,"chosen":chosen});}
        out["cache_receipt"]=json!({"logical":ev.calls,"physical":ev.physical,"hits":ev.hits.len(),"hit_indices":ev.hits,"keys":ev.keys,"root_logical":ev.calls,"root_physical":ev.physical});
        out["physical_nn"]=json!(ev.physical);
    }
    if out.get("cache_receipt").is_none(){out["physical_nn"]=json!(0);out["cache_receipt"]=json!({"logical":0,"physical":0,"hits":0,"hit_indices":[],"keys":[],"root_logical":0,"root_physical":0});}
    if q.compact90{out.as_object_mut().unwrap().remove("partial");out["compact90"]=json!(true);}
    out["whole_ns"]=json!(started.elapsed().as_nanos() as u64);Ok(out)
}
pub(super) fn origin65(line:&str)->Value{origin65_inner(line).unwrap_or_else(|e|json!({"error":e}))}
#[cfg(test)]
mod origin65_tests{
    use super::*;
    fn e(m:u16,p:f64,n:u32,w:f64)->Edge{Edge{m,prior:p,n,w,child:None}}
    #[test]
    fn known_loss_is_excluded_and_expand_visits_distinct(){
        let es=vec![e(0,0.8,0,0.0),e(1,0.15,3,2.7),e(2,0.05,0,0.0)];
        let safe=[false,true,true];
        assert_eq!(origin65_index(&es,&safe,2),1);
        assert_eq!(origin65_index(&es,&safe,4),2);
        assert_eq!(origin65_index(&es,&safe,0),0);
    }
}

fn origin66_target(es:&[Edge],safe:&[bool],bd:&Value,inc:u16,mode:u8)->Option<usize>{
    let eligible=|i:usize|{let(l,u)=k52_bound(bd,es[i].m);safe[i]&&l!=u};
    if mode==6{
        return (0..es.len()).filter(|&i|eligible(i)&&es[i].n==0)
          .max_by(|&i,&j|es[i].prior.partial_cmp(&es[j].prior).unwrap().then_with(||es[j].m.cmp(&es[i].m)));
    }
    assert_eq!(mode,5);
    let value=|i:usize|origin65_value(&es[i],k52_bound(bd,es[i].m)).unwrap();
    (0..es.len()).filter(|&i|eligible(i)&&es[i].n>0&&es[i].m!=inc)
      .max_by(|&i,&j|value(i).partial_cmp(&value(j)).unwrap().then_with(||es[i].n.cmp(&es[j].n)).then_with(||es[i].prior.partial_cmp(&es[j].prior).unwrap()).then_with(||es[j].m.cmp(&es[i].m)))
      .or_else(||(0..es.len()).find(|&i|eligible(i)&&es[i].m==inc&&es[i].n>0))
}
#[cfg(test)]
mod origin66_tests{
    use super::*;
    fn e(m:u16,p:f64,n:u32,w:f64)->Edge{Edge{m,prior:p,n,w,child:None}}
    #[test]
    fn disjoint_information_actions(){
        let es=vec![e(0,0.5,0,0.0),e(1,0.2,3,2.4),e(2,0.1,1,0.4),e(3,0.2,0,0.0)];
        let bd=json!([[0,-1,-1],[1,-1,1],[2,-1,1],[3,-1,1]]);
        let safe=[false,true,true,true];
        assert_eq!(origin66_target(&es,&safe,&bd,1,5),Some(2));
        assert_eq!(origin66_target(&es,&safe,&bd,1,6),Some(3));
        let safe=[false,true,false,false];
        assert_eq!(origin66_target(&es,&safe,&bd,1,5),Some(1));
        assert_eq!(origin66_target(&es,&safe,&bd,1,6),None);
    }
}
