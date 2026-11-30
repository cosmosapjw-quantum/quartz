from pathlib import Path
p=Path('src/mcts/four_axis.rs');s=p.read_text()
anchor='    pub fn four_axis_snapshot(&self)->Value{'
assert s.count(anchor)==1
code='''    /// Research-only quiescent paired root allocation. Retains the original tree.
    /// Modes: 1 incremental, 2 pooled, 3 pooled with exact-range guard, 4 broad.
    /// Root receipt remains baseline; caller accounts this separately.
    pub fn resident_pair99(&self, b:usize, r:usize, mode:u8, bounds:[[f64;2];2], rapfi:bool)->Value{
        assert!(matches!(mode,1..=4) && b!=r);
        let before=self.four_axis_snapshot();
        let ca=before["candidates"].as_array().unwrap();
        let rank=|m:usize|ca.iter().position(|c|c[0].as_u64()==Some(m as u64)).unwrap();
        let stat=|z:&Value,m:usize|->(u64,f64){
            z["edges"].as_array().unwrap().iter().find(|e|e["move"].as_u64()==Some(m as u64))
                .map(|e|(e["n"].as_u64().unwrap(),e["w"].as_f64().unwrap())).unwrap_or((0,0.))
        };
        let old=[stat(&before,b),stat(&before,r)];
        let intervals=std::array::from_fn::<_,2,_>(|i|{
            let (n,w)=old[i];let [l,u]=bounds[i];
            assert!(l<=u&&l>= -1.&&u<=1.&&w.abs()<=n as f64+1e-10);
            [((w-2.)/(n+2) as f64).clamp(l,u),((w+2.)/(n+2) as f64).clamp(l,u)]
        });
        // Strict numerical margin, not a claim about the unknown minimax value.
        let skip=mode==3 && intervals[0][0]-intervals[1][1]>1e-10;
        let base=self.evaluator_call_count();
        let start=before["root_n"].as_u64().unwrap() as u32;
        let mut h=Hooks::new_modes(0,0,0,false);
        if rapfi{h=h.with_k34_rapfi(false);h.set_k25_mask(0);}
        let mut blocks=Vec::new();
        if !skip {
            if mode==4{
                if rapfi{self.four_axis_k25_block(4,1,&h);}else{self.four_axis_block(4,1,&h);}
                blocks.push(json!({"move":Value::Null,"visits":4}));
            }else{
                for (i,m) in [b,r].into_iter().enumerate(){
                    let lo=start+2*i as u32;
                    h.set_decision_force(Some((rank(m),m)),lo,lo+2);
                    let c=self.evaluator_call_count();
                    if rapfi{self.four_axis_k25_block(2,1,&h);}else{self.four_axis_block(2,1,&h);}
                    blocks.push(json!({"move":m,"visits":2,"calls":self.evaluator_call_count()-c}));
                }
                h.set_decision_force(None,0,0);
            }
        }
        let after=self.four_axis_snapshot();
        let extra=self.evaluator_call_count()-base;
        assert!(extra<=4);
        assert_eq!(after["candidates"],before["candidates"]);
        assert_eq!(after["root_n"].as_u64().unwrap(),start as u64+if skip{0}else{4});
        let new=[stat(&after,b),stat(&after,r)];
        let mut values=Vec::new();
        let mut chosen=b;
        if !skip && mode!=4 {
            for c in ca{
                let m=c[0].as_u64().unwrap() as usize;
                let (n,w)=stat(&before,m);let (nn,ww)=stat(&after,m);
                if m==b||m==r{assert_eq!(nn,n+2);assert!((ww-w).abs()<=2.+1e-10);}
                else{assert_eq!((nn,ww),(n,w));}
            }
            for i in 0..2{
                let [l,u]=bounds[i];
                let v=if mode==1{(new[i].1-old[i].1)/2.}else{new[i].1/new[i].0 as f64};
                values.push(v.clamp(l,u));
            }
            if values[1]>values[0]{chosen=r;}
        }else if mode==4{
            chosen=after["best"].as_u64().unwrap() as usize;
        }
        json!({"mode":mode,"incumbent":b,"rival":r,"old":old,"new":new,"bounds":bounds,
            "intervals":intervals,"skipped":skip,"values":values,"extra":extra,
            "blocks":blocks,"chosen":chosen,"after":after})
    }
'''
p.write_text(s.replace(anchor,code+anchor))
p=Path('src/bin/quartz_multigame_decomp.rs');s=p.read_text()
def sub(a,b):
 global s
 assert s.count(a)==1,(a[:100],s.count(a));s=s.replace(a,b)
sub('matches!(mode,"none"|"paired"|"direct")','matches!(mode,"none"|"paired"|"direct"|"inc"|"pool"|"guard"|"broad")')
sub(' let mut extra=0u64;let mut target=Value::Null;',' let mut extra=0u64;let mut target=Value::Null;let mut resident=Value::Null;')
sub('     if mode=="direct"{a=c;}else{','''     if matches!(mode,"inc"|"pool"|"guard"|"broad"){
         let k=match mode{"inc"=>1,"pool"=>2,"guard"=>3,_=>4};
         resident=e.resident_pair99(b,c,k,[[-1.,1.];2],false);
         a=resident["chosen"].as_u64().unwrap() as usize;
         extra=resident["extra"].as_u64().unwrap();
     }else if mode=="direct"{a=c;}else{''')
sub('     target=json!({"mode":mode,"incumbent":b,"rival":c,"extra":extra,"base_calls":base_calls,"values":vals,"children":children,"switched":a!=b});','''     if resident.is_null(){target=json!({"mode":mode,"incumbent":b,"rival":c,"extra":extra,"base_calls":base_calls,"values":vals,"children":children,"switched":a!=b});}''')
sub(' if !target.is_null(){out["target98"]=target;}',' if !target.is_null(){out["target98"]=target;}\n if !resident.is_null(){out["resident99"]=resident;}')
p.write_text(s)
p=Path('src/mcts_server/rapfi_k36.rs');s=p.read_text()
sub('target98_direct:bool}', 'target98_direct:bool,#[serde(default)]target99:Option<[u8;2]>}')
sub('    if q.target98_direct&&q.target98.is_none()', '''    if let Some([mode,mask])=q.target99{
        if !ext||q.cap!=Some(64)||!q.lock||q.horizons.is_some()||q.post93||q.probe94||q.trace||q.target98.is_some()||q.target98_direct||!(1..=4).contains(&mode)||mask>15{return Err("invalid resident99 mode/mask".into());}
    }
    if q.target98_direct&&q.target98.is_none()''')
sub('    if let Some([buy_mask,switch_mask])=q.target98{','''    if let Some([mode,mask])=q.target99{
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
    if let Some([buy_mask,switch_mask])=q.target98{''')
p.write_text(s)
