from paths84 import D,T
import json
from pathlib import Path
p=Path('src/mcts_server/rapfi_k36.rs')
s=p.read_text()
old='#[serde(default)]trace:bool}'
assert s.count(old)==1
s=s.replace(old,'#[serde(default)]trace:bool,#[serde(default)]pre_gate84:bool}')
old='    if k53&&(!q.lock||q.cap!=Some(96)||q.horizons.is_some())'
assert s.count(old)==1
s=s.replace(old,'    if q.pre_gate84&&!k53{return Err("pre_gate84 requires K53".into());}\n'+old)
old='let incumbent=chosen;let mut vals=Vec::new();let mut children=Vec::new();\n            if let Some(b)=rival{'
assert s.count(old)==1
s=s.replace(old,'''let incumbent=chosen;let mut vals=Vec::new();let mut children=Vec::new();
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
            if let Some(b)=rival.filter(|_|purchase){''')
old='out["target"]=json!({"incumbent":incumbent,"rival":rival,"chosen":chosen,"children":children,"values":vals,"extra_nn":extra,"distance":d,"prior_best":prior,"wall_ns":t.elapsed().as_nanos() as u64});'
assert s.count(old)==1
s=s.replace(old,'if purchase{'+old+'}else{assert_eq!(extra,0);}')
s=s.replace('out["physical_nn"]=json!(physical);','if let Some(receipt)=purchase_receipt{out["purchase84"]=receipt;}\n            out["physical_nn"]=json!(physical);')
p.write_text(s)
