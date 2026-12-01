from pathlib import Path
p=Path("src/mcts/four_axis.rs");s=p.read_text()
anchor="fn certificate102([[lb,ub],[lr,ur]]:[[f64;2];2])->Option<usize>{"
assert s.count(anchor)==1
# Isolated module-level helpers, avoid heap use in Bellman recursion.
idx=s.index("#[cfg(test)]",s.index(anchor))
s=s[:idx]+'''// Origin110: bounded endpoint predictive model; NOT a calibrated MCTS posterior.
fn seq110_mean((s,n):(f64,f64))->f64{(s/n).clamp(-1.,1.)}
fn seq110_model(old:[(u64,f64);2],now:[(u64,f64);2],used:[u32;2],d:f64)->[(f64,f64);2]{
    std::array::from_fn(|i|{
        let(n,w)=old[i];let den=if d*n as f64>0.{d*n as f64}else{1.}+used[i] as f64;
        ((d*w+(now[i].1-w)).clamp(-den,den),den)
    })
}
fn seq110_bellman(st:[(f64,f64);2],used:[u32;2],h:u32,c:f64)->(f64,Option<usize>){
    let mut best=seq110_mean(st[0]).max(seq110_mean(st[1]));let mut arm=None;
    if h>0{
        for i in 0..2{
            if used[i]>=2{continue}
            let q=seq110_mean(st[i]);let mut val=-c;
            for x in [-1.,1.]{
                let p=(1.+x*q)/2.;
                let mut next=st;next[i].0+=x;next[i].1+=1.;
                let mut k=used;k[i]+=1;
                val+=p*seq110_bellman(next,k,h-1,c).0;
            }
            if val>best+1e-12{best=val;arm=Some(i);}
        }
    }
    (best,arm)
}
fn seq110_cert(old:[(u64,f64);2],now:[(u64,f64);2],used:[u32;2],d:f64)->Option<usize>{
    certificate102(std::array::from_fn(|i|{
        let mut l=now[i].1;let mut u=l;
        for _ in used[i]..2{l-=1.;u+=1.;}
        [retained102(old[i],l,d,[-1.,1.]),retained102(old[i],u,d,[-1.,1.])]
    }))
}
#[test]
fn origin110_nonmyopic_and_prefix_certificate(){
    let st=[(0.,1.),(-1.,2.)];
    assert_eq!(seq110_bellman(st,[0,0],1,0.01),(0.,None));
    let (v,a)=seq110_bellman(st,[0,0],2,0.01);
    assert_eq!(a,Some(1));assert!((v-0.05).abs()<1e-12);
    assert_eq!(seq110_cert([(8,8.),(8,-8.)],[(8,8.),(8,-8.)],[0,0],0.5),Some(0));
    assert_eq!(seq110_cert([(0,0.),(0,0.)],[(2,0.),(2,0.)],[2,2],0.5),Some(0));
}
'''+s[idx:]
anchor="    pub fn four_axis_snapshot(&self)->Value{"
assert s.count(anchor)==1
s=s.replace(anchor,'''    /// Opt-in serial resident micro-scheduler; does not modify ordinary search.
    pub fn resident_pair110(&self,b:usize,r:usize,d:f64,mode:&str,audit:bool)->Value{
        assert!(b!=r && d.is_finite() && (0.0..=1.0).contains(&d));
        assert!(matches!(mode,"SAFE"|"PAIR1"|"B1"|"R1"|"Q0"|"KG1"|"KG2"|"KG3"));
        let moves=[b,r];
        let ca=self.root.candidates.get().expect("initialized candidates");
        let ranks=moves.map(|m|ca.iter().position(|&(mv,_)|self.root_state.move_to_idx(mv)==m).expect("pair"));
        let pair=||{
            let es=self.root.read_edges();
            std::array::from_fn::<_,2,_>(|i|es.get(ranks[i]).map(|e|{
                assert_eq!(self.root_state.move_to_idx(e.mv),moves[i]);
                assert_eq!(e.virtual_losses.load(Ordering::Acquire),0);
                assert_eq!(atomic_f64_load(&e.virtual_value),0.);
                (e.n.load(Ordering::Acquire) as u64,atomic_f64_load(&e.w))
            }).unwrap_or((0,0.)))
        };
        let old=pair();let mut now=old;let mut used=[0u32;2];
        let [(n,w),(k,v)]=old;
        assert!(old.iter().all(|&(n,w)|w.is_finite()&&w.abs()<=n as f64+1e-10));
        let legacy=(w-2.)/(n as f64+2.)-(v+2.)/(k as f64+2.)>1e-10;
        let before=self.root.n_total.load(Ordering::Acquire);let nn=self.evaluator_call_count();
        let mut steps=Vec::with_capacity(4);let mut extra=0;let mut decision_ns=0u64;
        let audit_before=if audit{Some(self.four_axis_snapshot())}else{None};
        let mut h=Hooks::new_modes(0,0,0,false);
        let mut chosen=b;let reason;
        if legacy{reason="legacy_guard";}
        else{
            loop{
                let start=std::time::Instant::now();
                let t=used.iter().sum::<u32>();
                let model=seq110_model(old,now,used,d);
                let q=[seq110_mean(model[0]),seq110_mean(model[1])];
                let mut certified=None;
                let arm=match mode{
                    "SAFE"=>{certified=seq110_cert(old,now,used,d);if certified.is_some(){None}else{assert!(t<4);Some((t%2)as usize)}},
                    "Q0"=>None,
                    "B1"=>if t==0{Some(0)}else{None},
                    "R1"=>if t==0{Some(1)}else{None},
                    "PAIR1"=>if t<2{Some(t as usize)}else{None},
                    _=>{let horizon=(mode.as_bytes()[2]-b'0')as u32;seq110_bellman(model,used,horizon.saturating_sub(t),0.01).1}
                };
                decision_ns+=start.elapsed().as_nanos() as u64;
                let Some(i)=arm else{
                    chosen=moves[certified.unwrap_or(usize::from(q[1]>q[0]))];
                    reason=if mode=="SAFE"{"certificate"}else{"partial"};
                    break;
                };
                assert!(used[i]<2);
                h.set_decision_force(Some((ranks[i],moves[i])),before+t,before+t+1);
                let pre=self.evaluator_call_count();
                self.four_axis_block(1,1,&h);
                let calls=self.evaluator_call_count()-pre;
                let next=pair();
                assert_eq!(next[1-i],now[1-i]);assert_eq!(next[i].0,now[i].0+1);
                assert!(next[i].1>=now[i].1-1.&&next[i].1<=now[i].1+1.&&calls<=1);
                steps.push(json!({"arm":i,"before":now,"after":next,"calls":calls}));
                extra+=calls;used[i]+=1;now=next;
            }
        }
        h.set_decision_force(None,0,0);
        let after=self.root.n_total.load(Ordering::Acquire);
        assert_eq!(after,before+used.iter().sum::<u32>());
        assert_eq!(self.evaluator_call_count()-nn,extra);
        if let Some(a)=audit_before{
            let z=self.four_axis_snapshot();
            let edge_map=|x:&Value|x["edges"].as_array().unwrap().iter().map(|e|(e["move"].as_u64().unwrap(),(e["n"].as_u64().unwrap(),e["w"].as_f64().unwrap()))).collect::<std::collections::HashMap<_,_>>();
            let (x,y)=(edge_map(&a),edge_map(&z));
            for m in x.keys().chain(y.keys()){
                if !moves.contains(&(*m as usize)){assert_eq!(x.get(m).copied().unwrap_or((0,0.)),y.get(m).copied().unwrap_or((0,0.)));}
            }
        }
        json!({"mode":mode,"incumbent":b,"rival":r,"old":old,"new":now,"used":used,"steps":steps,"chosen":chosen,"reason":reason,"extra":extra,"root_n_after":after,"root_n_before":before,"decision_ns":decision_ns,"audit":audit})
    }
'''+anchor)
p.write_text(s)
p=Path("src/bin/quartz_multigame_decomp.rs");s=p.read_text()
s=s.replace("paid109:Option<Paid109>}","paid109:Option<Paid109>,#[serde(default)]seq110:Option<String>}")
needle=" let s=State::get(q.h.clone()"
assert s.count(needle)==1
s=s.replace(needle,''' if let Some(m)=&q.seq110{assert!(q.paid109.is_none()&&q.cap107&&matches!(m.as_str(),"SAFE"|"PAIR1"|"B1"|"R1"|"Q0"|"KG1"|"KG2"|"KG3")&&q.resident100.as_ref().is_some_and(|z|z.guard&&z.guard_delta==Some(1.)&&z.completion102.as_deref()==Some("early")),"invalid seq110 request");}
'''+needle)
s=s.replace("let mut paid109=Value::Null;","let mut paid109=Value::Null;let mut seq110=Value::Null;")
needle="         if buy{\n           resident100=e.resident_pair102"
assert s.count(needle)==1
s=s.replace(needle,'''         if let Some(m)=&q.seq110{
           seq110=e.resident_pair110(b,c,z.delta,m,z.audit);
           a=seq110["chosen"].as_u64().unwrap() as usize;extra=seq110["extra"].as_u64().unwrap();
         }else if buy{
           resident100=e.resident_pair102''')
s=s.replace('if resident.is_null()&&resident100.is_null(){target=', 'if resident.is_null()&&resident100.is_null()&&seq110.is_null(){target=')
s=s.replace(' if !paid109.is_null(){out["paid109"]=paid109;}',' if !paid109.is_null(){out["paid109"]=paid109;}\n if !seq110.is_null(){out["seq110"]=seq110;}')
p.write_text(s)
