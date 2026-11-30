from pathlib import Path
import hashlib,json,difflib
ROOT=Path('/home/cosmosapjw/quantum/research/quartz_multigame_decomp_20261130');T=Path('/home/cosmosapjw/quantum/research/quartz_origin100_audit_tmp/native_patch100');T.mkdir(exist_ok=True)
files=['src/mcts/four_axis.rs','src/mcts_server/rapfi_k36.rs','src/bin/quartz_multigame_decomp.rs'];old={f:(ROOT/f).read_text() for f in files};new=old.copy()
assert "pub fn resident_pair100" not in old[files[0]], "native100 already present; refuse duplicate patch"
method=r'''    /// Origin100: opt-in discounted pair readout on the same resident tree.
    /// Typed pair statistics avoid JSON snapshots and quadratic scans on the hot path.
    /// Full nonpair invariants and snapshot are enabled by audit; bounds are fixed proofs.
    pub fn resident_pair100(&self, b:usize, r:usize, delta:f64, guard:bool, audit:bool,
        bounds:[[f64;2];2], rapfi:bool)->Value {
        assert!(b!=r && delta.is_finite() && (0.0..=1.0).contains(&delta));
        let ca=self.root.candidates.get().expect("initialized candidates");
        let ranks=[b,r].map(|m|ca.iter().position(|&(mv,_)|self.root_state.move_to_idx(mv)==m).expect("pair in candidates"));
        let pair=|| {
            let es=self.root.read_edges();
            std::array::from_fn::<_,2,_>(|i|es.get(ranks[i]).map(|e|{
                assert_eq!(self.root_state.move_to_idx(e.mv),[b,r][i]);
                assert_eq!(e.virtual_losses.load(Ordering::Acquire),0);
                assert_eq!(atomic_f64_load(&e.virtual_value),0.);
                (e.n.load(Ordering::Acquire) as u64,atomic_f64_load(&e.w))
            }).unwrap_or((0,0.)))
        };
        let all=||self.root.read_edges().iter().map(|e|{
            assert_eq!(e.virtual_losses.load(Ordering::Acquire),0);
            assert_eq!(atomic_f64_load(&e.virtual_value),0.);
            (self.root_state.move_to_idx(e.mv),e.n.load(Ordering::Acquire),atomic_f64_load(&e.w))
        }).collect::<Vec<_>>();
        let old=pair();let audit_before=if audit{Some(all())}else{None};
        let intervals=std::array::from_fn::<_,2,_>(|i| {
            let(n,w)=old[i];let[l,u]=bounds[i];
            assert!(w.is_finite()&&l.is_finite()&&u.is_finite()&&l<=u&&l>= -1.&&u<=1.&&w.abs()<=n as f64+1e-10);
            let den=delta*n as f64+2.;
            [((delta*w-2.)/den).clamp(l,u),((delta*w+2.)/den).clamp(l,u)]
        });
        let skipped=guard&&intervals[0][0]-intervals[1][1]>1e-10;
        let root_before=self.root.n_total.load(Ordering::Acquire);
        let nn_before=self.evaluator_call_count();let mut block_calls=[0u64;2];
        if !skipped {
            let mut h=Hooks::new_modes(0,0,0,false);
            if rapfi{h=h.with_k34_rapfi(false);h.set_k25_mask(0);}
            for i in 0..2 {
                let lo=root_before+2*i as u32;
                h.set_decision_force(Some((ranks[i],[b,r][i])),lo,lo+2);
                let c=self.evaluator_call_count();
                if rapfi{self.four_axis_k25_block(2,1,&h);}else{self.four_axis_block(2,1,&h);}
                block_calls[i]=self.evaluator_call_count()-c;
            }
            h.set_decision_force(None,0,0);
        }
        let new=pair();let root_after=self.root.n_total.load(Ordering::Acquire);
        let extra=self.evaluator_call_count()-nn_before;
        assert_eq!(root_after,root_before+if skipped{0}else{4});
        assert_eq!(extra,block_calls.iter().sum::<u64>());assert!(extra<=4);
        let mut values=Vec::with_capacity(2);let mut chosen=b;
        for i in 0..2 {
            assert_eq!(new[i].0,old[i].0+if skipped{0}else{2});
            assert!((new[i].1-old[i].1).abs()<=if skipped{0.}else{2.+1e-10});
            if !skipped {
                let[l,u]=bounds[i];
                // Match the historical endpoints byte-for-byte in arithmetic order.
                let v=if delta==0.{(new[i].1-old[i].1)/2.}
                    else if delta==1.{new[i].1/new[i].0 as f64}
                    else{(delta*old[i].1+(new[i].1-old[i].1))/(delta*old[i].0 as f64+2.)};
                values.push(v.clamp(l,u));
            }
        }
        if !skipped&&values[1]>values[0]{chosen=r;}
        if let Some(before)=audit_before {
            let after=all();
            for (i,&(mv,_)) in ca.iter().enumerate() {
                let m=self.root_state.move_to_idx(mv);
                let get=|z:&Vec<(usize,u32,f64)>|z.get(i).map(|&(mm,n,w)|{assert_eq!(mm,m);(n,w)}).unwrap_or((0,0.));
                let (n,w)=get(&before);let(nn,ww)=get(&after);
                if m==b||m==r{assert_eq!(nn,n+if skipped{0}else{2});assert!((ww-w).abs()<=if skipped{0.}else{2.+1e-10});}
                else{assert_eq!((nn,ww),(n,w));}
            }
        }
        let mut out=json!({"delta":delta,"guard":guard,"audit":audit,"incumbent":b,"rival":r,"ranks":ranks,
            "old":old,"new":new,"bounds":bounds,"intervals":intervals,"skipped":skipped,"values":values,
            "extra":extra,"block_calls":block_calls,"chosen":chosen,"root_n_before":root_before,"root_n_after":root_after,
            "nn_before":nn_before,"nn_after":self.evaluator_call_count()});
        if audit{out["after"]=self.four_axis_snapshot();}
        out
    }
'''
s=new[files[0]];anchor='    pub fn four_axis_snapshot(&self)->Value{';assert s.count(anchor)==1;new[files[0]]=s.replace(anchor,method+anchor)
req=r'''#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Resident100Req {
    delta:f64,guard:bool,#[serde(default)]audit:bool,
    #[serde(default="resident_mask100")]mask:u8,
    #[serde(default)]cell_deltas:Option<[f64;4]>,
}
fn resident_mask100()->u8{15}
impl Resident100Req {
    fn valid(&self)->bool{self.delta.is_finite()&&(0.0..=1.0).contains(&self.delta)&&self.mask<=15&&self.cell_deltas.is_none_or(|x|x.iter().all(|d|d.is_finite()&&(0.0..=1.0).contains(d)))}
}
'''
s=new[files[1]];needle='#[derive(Deserialize)]\n#[serde(deny_unknown_fields)]\nstruct Request36';assert s.count(needle)==1;s=s.replace(needle,req+needle)
s=s.replace('target99:Option<[u8;2]>}', 'target99:Option<[u8;2]>,#[serde(default)]resident100:Option<Resident100Req>}')
needle='    if let Some([mode,mask])=q.target99{';pos=s.index(needle)
s=s[:pos]+'''    if let Some(z)=&q.resident100 {
        if !ext||q.cap!=Some(64)||!q.lock||q.horizons.is_some()||q.post93||q.probe94||q.trace||q.target98.is_some()||q.target98_direct||q.target99.is_some()||!z.valid(){return Err("invalid resident100 request".into());}
    }
'''+s[pos:]
needle='    if let Some([buy_mask,switch_mask])=q.target98{';assert s.count(needle)==1
block=r'''    if let Some(z)=&q.resident100 {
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
            let mut v=engine.resident_pair100(incumbent as usize,r as usize,delta,z.guard,z.audit,[bound(incumbent),bound(r)],true);
            chosen=v["chosen"].as_u64().unwrap();v["played"]=json!(chosen);v["cell"]=json!(cell);v["mask"]=json!(z.mask);
            assert_eq!(eval.0.lock().unwrap().calls-calls,v["extra"].as_u64().unwrap());out["resident100"]=v;
        }else{out["resident100"]=json!({"delta":delta,"guard":z.guard,"audit":z.audit,"mask":z.mask,"cell":cell,"incumbent":incumbent,"rival":rival,"played":incumbent,"extra":0,"inactive":true});}
        out["physical_nn"]=json!(eval.0.lock().unwrap().calls);
    }
'''
s=s.replace(needle,block+needle);new[files[1]]=s
s=new[files[2]];needle='#[derive(Deserialize)]\nstruct Req';assert s.count(needle)==1;s=s.replace(needle,req+needle)
s=s.replace('target98:Option<String>}','target98:Option<String>,#[serde(default)]resident100:Option<Resident100Req>}')
needle=' assert!(mode=="none"||(q.cap==32&&q.lock&&q.proof=="generic"&&!q.post));';assert s.count(needle)==1
s=s.replace(needle,needle+'\n if let Some(z)=&q.resident100{assert!(z.valid()&&z.mask==15&&z.cell_deltas.is_none()&&mode=="none"&&q.cap==32&&q.lock&&q.proof=="generic"&&!q.post,"invalid resident100 request");}')
s=s.replace('let mut resident=Value::Null;','let mut resident=Value::Null;let mut resident100=Value::Null;')
s=s.replace(' if mode!="none"{',' if mode!="none"||q.resident100.is_some(){')
needle='     if matches!(mode,"inc"|"pool"|"guard"|"broad"){';assert s.count(needle)==1
s=s.replace(needle,'''     if let Some(z)=&q.resident100{
         resident100=e.resident_pair100(b,c,z.delta,z.guard,z.audit,[[-1.,1.];2],false);
         a=resident100["chosen"].as_u64().unwrap() as usize;extra=resident100["extra"].as_u64().unwrap();
     }else if matches!(mode,"inc"|"pool"|"guard"|"broad"){''')
s=s.replace('     if resident.is_null(){target=', '     if resident.is_null()&&resident100.is_null(){target=')
needle=' if !resident.is_null(){out["resident99"]=resident;}';s=s.replace(needle,needle+'\n if !resident100.is_null(){out["resident100"]=resident100;}');new[files[2]]=s
manifest={}
for f in files:
 p=T/f;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(new[f]);manifest[f]={'before':hashlib.sha256(old[f].encode()).hexdigest(),'after':hashlib.sha256(new[f].encode()).hexdigest()}
(T/'MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
(T/'native100.patch').write_text(''.join(''.join(difflib.unified_diff(old[f].splitlines(True),new[f].splitlines(True),fromfile='a/'+f,tofile='b/'+f)) for f in files))
print(json.dumps(manifest,indent=2))
