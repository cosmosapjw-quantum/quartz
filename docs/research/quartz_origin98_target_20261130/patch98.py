from pathlib import Path
p=Path('src/mcts_server/options96.rs');s=p.read_text()
def sub(a,b):
 global s
 assert s.count(a)==1,(a[:100],s.count(a));s=s.replace(a,b)
sub('    #[serde(default)] retained: bool,','    #[serde(default)] retained: bool,\n    #[serde(default)] challenge98: bool,')
sub('        z.extend(r);\n        for (m, name) in z.iter().zip(["M3", "O02", "MUT0", "MUT1","R0","R1","R2","R3"]) {','''        z.extend(r);
        let c: Vec<Model> = serde_json::from_str(include_str!(
            "../../docs/research/quartz_origin98_target_20261130/PROJECTED98.json"
        )).expect("frozen challenger98 model");
        assert_eq!(c.len(),4);
        assert!(z.iter().all(|m| !m.challenge98) && c.iter().all(|m|m.challenge98&&m.retained&&m.short));
        z.extend(c);
        for (m, name) in z.iter().zip(["M3", "O02", "MUT0", "MUT1","R0","R1","R2","R3","C0","C1","C2","C3"]) {''')
sub('    pub count: usize,\n    pub target: u32,\n}', '    pub count: usize,\n    pub target: u32,\n    challenge_only:bool,\n    challenge:Option<u16>,\n}')
sub('impl State {','''// Exclude the original stage-zero GEOM candidate pool, not just its winner.
fn challenger98(es:&[Cell],inc:u16,base:u16)->Option<u16>{
    let b=es.iter().find(|e|e.m==base&&e.safe!=0)?;
    let mut ix=[0usize;49];let mut n=0;
    for (i,e) in es.iter().enumerate().filter(|(_,e)|e.safe!=0){
        if e.m>=49||n>=49||!e.p.is_finite(){return None;}
        ix[n]=i;n+=1;
    }
    let ix=&mut ix[..n];let mut mask=(1u64<<inc)|(1u64<<base);
    ix.sort_unstable_by(|&i,&j|es[j].p.total_cmp(&es[i].p).then(es[i].m.cmp(&es[j].m)));
    for &i in ix.iter().take(3){mask|=1u64<<es[i].m;}
    let sumg=|i:usize|es[i].g.iter().map(|&x|x as u32).sum::<u32>();
    ix.sort_unstable_by(|&i,&j|sumg(j).cmp(&sumg(i)).then(es[j].p.total_cmp(&es[i].p)).then(es[i].m.cmp(&es[j].m)));
    for &i in ix.iter().take(2){mask|=1u64<<es[i].m;}
    let key=|e:&Cell|(-(e.g[3] as i32),-(e.g[5] as i32),e.g[0],e.g[2],e.g[1],-(e.g[4] as i32));
    ix.iter().map(|&i|&es[i]).filter(|e|mask&(1u64<<e.m)==0&&e.u>b.l&&e.u> -1.)
        .max_by(|a,b|key(a).cmp(&key(b)).then(a.p.total_cmp(&b.p)).then(b.m.cmp(&a.m))).map(|e|e.m)
}
impl State {
    fn set_challenge(&mut self,m:&Model,es:&[Cell],k:u32,inc:u16,base:u16){
        if k==0&&m.challenge98{self.challenge_only=true;self.challenge=challenger98(es,inc,base);}
    }''')
sub('        let mut m=1u64<<self.prior;', '        let mut m=if self.challenge_only{self.challenge.map_or(0,|a|1u64<<a)}else{1u64<<self.prior};')
sub('pub fn accept(&mut self, model:&Model, es:&[Cell],k:u32,x:Choice)->bool {\n        let Some(mut z)=self.add(es,k,x.base) else{return false;};','''pub fn accept(&mut self, model:&Model, es:&[Cell],k:u32,inc:u16,x:Choice)->bool {
        let Some(mut z)=self.add(es,k,x.base) else{return false;};
        z.set_challenge(model,es,k,inc,x.base);
        if model.challenge98&&k==0&&x.target!=0&&x.target!=5{return false;}''')
sub('physical:u32,base:u16,basego:bool,st:&mut State)->Option<Choice>{\n    let mut z=st.add(es,k,base)?;', '''physical:u32,base:u16,basego:bool,inc:u16,st:&mut State)->Option<Choice>{
    let mut z=st.add(es,k,base)?;
    z.set_challenge(m,es,k,inc,base);''')
sub('    if m.retained{\n        if k==0 {','''    if m.challenge98{
        if k!=0{return None;}
        z.target=0;let x=Choice{base,m:a,go:false,target:0};*st=z;return Some(x)
    }
    if m.retained{
        if k==0 {''')
s=s.replace('assert_eq!(models().len(),8);','assert_eq!(models().len(),12);')
import re
s,n=re.subn(r'(&cells,[0124],)(Choice\{)',r'\g<1>0,\2',s);assert n>=10,n
sub('    #[test] fn retained_delegate_and_one_extra_contract(){','''    #[test] fn challenge98_excludes_shortlist_and_proved_loss(){
        let m=model(8).unwrap();let mut cells=[Cell::default();8];
        for (i,e) in cells.iter_mut().enumerate(){e.m=i as u16;e.safe=1;e.p=(8-i) as f64/36.;e.l=-1.;e.u=1.;}
        cells[3].g[1]=8;cells[4].g[1]=7;cells[5].g[2]=1;cells[5].u=-1.;
        assert_eq!(challenger98(&cells,0,0),Some(6));
        let mut st=State::default();
        assert!(!st.accept(m,&cells,0,0,Choice{base:0,m:2,go:false,target:0}));
        assert!(!st.accept(m,&cells,0,0,Choice{base:0,m:6,go:true,target:1}));
        assert!(st.accept(m,&cells,0,0,Choice{base:0,m:6,go:false,target:0}));
    }
    #[test] fn retained_delegate_and_one_extra_contract(){''')
p.write_text(s)
p=Path('src/mcts_server/k47_nn.rs');s=p.read_text()
a='ev.physical,d.m,d.go!=0,&mut state96)';assert s.count(a)==1;s=s.replace(a,'ev.physical,d.m,d.go!=0,inc,&mut state96)')
a='state96.accept(model,cells,k,x)';assert s.count(a)==1;s=s.replace(a,'state96.accept(model,cells,k,inc,x)');p.write_text(s)
p=Path('src/mcts_server/rapfi_k36.rs');s=p.read_text()
sub('#[serde(default)]probe94:bool}', '#[serde(default)]probe94:bool,#[serde(default)]target98:Option<[u16;2]>}')
sub('    if q.budget88&&!ext', '''    if let Some([buy,switch])=q.target98{
        if !ext||q.cap!=Some(64)||!q.lock||q.horizons.is_some()||q.post93||q.probe94||q.trace||buy>15||switch>255{return Err("invalid target98 requires locked K48 cap64 and bounded masks".into());}
    }
    if q.budget88&&!ext''')
sub('    if k53{\n        out["physical_nn"]=json!(calls);','''    if let Some([buy_mask,switch_mask])=q.target98{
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
        let buy=rival.is_some()&&buy_mask&(1<<cell)!=0;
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
        let physical=eval.0.lock().unwrap().calls;let extra=physical-calls;
        assert_eq!(extra,children.iter().map(|x|x["nn"].as_u64().unwrap()).sum::<u64>());assert!(extra<=6);
        out["physical_nn"]=json!(physical);
        out["target98"]=json!({"incumbent":incumbent,"rival":rival,"prior":prior,"distance":d,"cell":cell,"post":post,"buy":buy,"switched":switched,"values":vals,"children":children,"extra_nn":extra,"n_inc":n(incumbent),"n_rival":rival.map(n),"buy_mask":buy_mask,"switch_mask":switch_mask});
    }
    if k53{
        out["physical_nn"]=json!(calls);''')
p.write_text(s)
