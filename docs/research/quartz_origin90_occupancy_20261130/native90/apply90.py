from pathlib import Path
import hashlib
p=Path('/home/cosmosapjw/quantum/research/quartz_origin77_context_20261129/src/mcts_server/k47_nn.rs')
s=p.read_text()
assert hashlib.sha256(s.encode()).hexdigest()=='dfcaa5d2f90b55eb90f52d922fd0967413c1f4e914a884ef9987b2c8136b7a60'
i=s.index('struct Origin65Req');prefix,s=s[:i],s[i:]
def repl(a,b,n=1):
 global s
 assert s.count(a)==n,(a,s.count(a));s=s.replace(a,b)
repl('#[serde(default)]geom89_seed:Option<u32>}', '#[serde(default)]geom89_seed:Option<u32>,#[serde(default)]compact90:bool}')
needle='    if q.geom89_seed.is_some()&&(!q.prefix87||!q.history_encoding||!k76||!matches!(q.geom89_seed,Some(101|41|211))){return Err("invalid geom89 request".into())}'
repl(needle,needle+'\n    if q.compact90&&q.geom89_seed.is_none(){return Err("compact90 requires native geom89 request".into())}')
start=s.index('                    let targets:Vec<(u8,u16)>=[5u8,6].into_iter().filter_map',s.index('if q.prefix87{'))
end=s.index('                    let mut native89=false;',start)
snap=s[start:end]
s=s[:start]+s[end:]
snap=snap.replace('                    let snap=json!(', '                    json!(')
assert snap.endswith('});\n')
snap=snap[:-3]+')\n'
# Only fallback needs the full snapshot at runtime; default audit still retains every snapshot.
needle='                    if native89{\n'
block='''                    // Compact mode skips output-only JSON for accepted native decisions.
                    // Fallback snapshots retain their complete original callback contract.
                    let snap=if !q.compact90||!native89 {Some({
'''+snap+'''                    })}else{None};
'''
repl(needle,block+needle)
repl('                        trace87.push(snap);decisions89.push(', '                        if let Some(snap)=snap{trace87.push(snap)}decisions89.push(')
repl('                    emit_stdout_json_value(&snap);trace87.push(snap);', '                    let snap=snap.expect("fallback snapshot");emit_stdout_json_value(&snap);trace87.push(snap);')
repl('        out["partial"]=part;', '        if !q.compact90{out["partial"]=part;}',2)
line='        out["allocation65"]=json!({"mode":mode,"safe":es.iter().zip(&safe).filter_map(|(e,&ok)|ok.then_some(e.m)).collect::<Vec<_>>(),"steps":steps,"edges":es.iter().map(|e|json!([e.m,e.n,e.w,e.prior])).collect::<Vec<_>>(),"fallback":fallback,"chosen":chosen});'
repl(line,'        if !q.compact90{'+line.strip()+'}')
repl('    out["whole_ns"]=json!(started.elapsed().as_nanos() as u64);Ok(out)\n}\npub(super) fn origin65', '    if q.compact90{out.as_object_mut().unwrap().remove("partial");out["compact90"]=json!(true);}\n    out["whole_ns"]=json!(started.elapsed().as_nanos() as u64);Ok(out)\n}\npub(super) fn origin65')
repl('            stop87=chosen87;out["cap"]=json!(steps.len());out["prefix87"]=json!({"trace":trace87,"chosen":stop87});','            stop87=chosen87;out["cap"]=json!(steps.len());out["prefix87"]=json!({"trace":trace87,"chosen":stop87});\n            if q.compact90{out["prefix87"]["paths"]=json!(paths);}')
s=prefix+s
p.write_text(s)
print('SOURCE_SHA256',hashlib.sha256(s.encode()).hexdigest())
