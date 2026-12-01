"""Apply the bounded C05 native API integration to the inspected Origin100 source."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
p=ROOT/'src/mcts_server/k47_nn.rs'
s=p.read_text()
assert 'mod readout101;' not in s
s=s.replace('mod options96;', 'mod options96;\n#[path="readout101.rs"]\nmod readout101;',1)
s=s.replace('#[serde(default)]options96_audit:bool}', '#[serde(default)]options96_audit:bool,#[serde(default)]readout101_id:Option<u8>,#[serde(default)]readout101_audit:bool,#[serde(default)]readout101_full_variance:bool,#[serde(default)]readout101_reference:bool}',1)
anchor='    let started=Instant::now();let b=parse_history(&q.history,7)?;'
insert='''    let model101=if let Some(id)=q.readout101_id{
        if q.geom89_seed.is_none()||!q.compact90||q.teacher91||q.seq92.is_some()||q.options96_id.is_some(){return Err("readout101 requires compact geom89 and excludes other controllers".into())}
        Some(readout101::model(id).ok_or("unknown readout101 model")?)
    }else{if q.readout101_audit||q.readout101_full_variance||q.readout101_reference{return Err("readout101 flags without model".into())}None};
'''
pos=s.index('fn origin65_inner');assert anchor in s[pos:];s=s[:pos]+s[pos:].replace(anchor,insert+anchor,1)
anchor='            for k in 0..=4{'
insert='''            let mut initial101=[geom89::Cell::default();49];let mut count101=0usize;let mut trace101=Vec::new();
'''
assert anchor in s;s=s.replace(anchor,insert+anchor,1)
anchor='                    if let Some(model)=model96{'
branch='''                    if let Some(model)=model101{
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
                        if !go{chosen87=Some(played);break}
                    }else if let Some(model)=model96{'''
assert anchor in s;s=s.replace(anchor,branch,1)
anchor='            if let Some(id)=q.options96_id{out["options96"]='
insert='''            if let Some(id)=q.readout101_id{out["readout101"]=json!({"id":id,"trace":trace101,"full_variance":q.readout101_full_variance,"audit":q.readout101_audit,"reference":q.readout101_reference,"roundoff_scope":"empirical 1e-10 near-tie guard; reference fallback; no universal libm bound"});}
'''
assert anchor in s;s=s.replace(anchor,insert+anchor,1)
p.write_text(s)
# Split guard core preserves the old signature and default output fields.
p=ROOT/'src/mcts/four_axis.rs';s=p.read_text()
anchor='''        assert!(b!=r && delta.is_finite() && (0.0..=1.0).contains(&delta));
        let ca=self.root.candidates.get().expect("initialized candidates");'''
replacement='''        self.resident_pair101(b,r,delta,None,guard,audit,bounds,rapfi)
    }
    /// Explicit conditional guard/readout policy. An omitted guard discount
    /// retains Origin100 behavior; a distinct discount is not a certificate for
    /// the discounted readout on skipped states.
    pub fn resident_pair101(&self,b:usize,r:usize,delta:f64,guard_delta:Option<f64>,guard:bool,audit:bool,
        bounds:[[f64;2];2],rapfi:bool)->Value {
        assert!(b!=r && delta.is_finite() && (0.0..=1.0).contains(&delta));
        assert!(guard_delta.is_none_or(|x|x.is_finite()&&(0.0..=1.0).contains(&x)));
        let ca=self.root.candidates.get().expect("initialized candidates");'''
assert anchor in s;s=s.replace(anchor,replacement,1)
anchor='''        let skipped=guard&&intervals[0][0]-intervals[1][1]>1e-10;'''
replacement='''        let gd=guard_delta.unwrap_or(delta);
        let guard_intervals=if gd==delta{intervals}else{std::array::from_fn::<_,2,_>(|i|{
            let(n,w)=old[i];let[l,u]=bounds[i];let den=gd*n as f64+2.;
            [((gd*w-2.)/den).clamp(l,u),((gd*w+2.)/den).clamp(l,u)]
        })};
        let skipped=guard&&guard_intervals[0][0]-guard_intervals[1][1]>1e-10;'''
assert anchor in s;s=s.replace(anchor,replacement,1)
anchor='''        if audit{out["after"]=self.four_axis_snapshot();}
        out
    }
    pub fn four_axis_snapshot'''
replacement='''        if guard_delta.is_some(){out["guard_delta"]=json!(gd);out["guard_intervals"]=json!(guard_intervals);out["policy"]=json!("guard returns incumbent; purchased states use readout delta");}
        if audit{out["after"]=self.four_axis_snapshot();}
        out
    }
    pub fn four_axis_snapshot'''
assert anchor in s;s=s.replace(anchor,replacement,1);p.write_text(s)
for name in ('src/mcts_server/rapfi_k36.rs','src/bin/quartz_multigame_decomp.rs'):
 p=ROOT/name;s=p.read_text()
 s=s.replace('#[serde(default)]cell_deltas:Option<[f64;4]>,','#[serde(default)]cell_deltas:Option<[f64;4]>,\n    #[serde(default)]guard_delta:Option<f64>,',1)
 s=s.replace('self.mask<=15&&self.cell_deltas','self.mask<=15&&self.guard_delta.is_none_or(|x|x.is_finite()&&(0.0..=1.0).contains(&x))&&self.cell_deltas',1)
 if 'rapfi_k36' in name:
  s=s.replace('engine.resident_pair100(incumbent as usize,r as usize,delta,z.guard,z.audit,','engine.resident_pair101(incumbent as usize,r as usize,delta,z.guard_delta,z.guard,z.audit,',1)
  anchor='''        out["physical_nn"]=json!(eval.0.lock().unwrap().calls);
    }
    if let Some([buy_mask,switch_mask])'''
  replacement='''        if let Some(gd)=z.guard_delta{out["resident100"]["guard_delta"]=json!(gd);out["resident100"]["policy"]=json!("guard returns incumbent; purchased states use readout delta");}
        out["physical_nn"]=json!(eval.0.lock().unwrap().calls);
    }
    if let Some([buy_mask,switch_mask])'''
  assert anchor in s;s=s.replace(anchor,replacement,1)
 else:
  s=s.replace('e.resident_pair100(b,c,z.delta,z.guard,z.audit,','e.resident_pair101(b,c,z.delta,z.guard_delta,z.guard,z.audit,',1)
 p.write_text(s)
# Fix one mechanically obvious literal/borrow issue before compiler execution.
p=ROOT/'src/mcts_server/readout101.rs';s=p.read_text().replace('x[12..17].copy_from_slice(&[mu, sigma, residual, residual * residual, x[2] * mu]);','let observed_mu=x[2]*mu;\n            x[12..17].copy_from_slice(&[mu, sigma, residual, residual * residual, observed_mu]);')
s=s.replace('es[0].p=.7;es[1].p=.1;es[1].n=1;es[1].w=.2;','es[0].p=0.7;es[1].p=0.1;es[1].n=1;es[1].w=0.2;');p.write_text(s)
print('PATCH_NATIVE101_APPLIED')
