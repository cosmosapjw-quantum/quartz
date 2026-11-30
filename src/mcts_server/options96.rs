//! Opt-in Origin96 finite options, using preprojected utility coefficients.
//! All coefficients are loaded once. Per-decision features and memory use fixed arrays.
use super::geom89::Cell;
use serde::Deserialize;
use std::sync::OnceLock;

const STAGES: [u32; 4] = [0, 1, 2, 4];
const GUARD: f64 = 1e-10;
const MAX_D: usize = 38;
#[derive(Deserialize)]
struct Score {
    w: Vec<f64>,
    p: Vec<Vec<f64>>,
    sigma: f64,
}
#[derive(Deserialize)]
pub(super) struct Model {
    name: String,
    features: u8,
    gate: u8,
    short: bool,
    #[serde(default)] retained: bool,
    #[serde(default)] challenge98: bool,
    #[serde(default)] time_tax: f64,
    read: Vec<Option<Score>>,
    gain: Vec<Option<Score>>,
}
static MODELS: OnceLock<Vec<Model>> = OnceLock::new();
fn models() -> &'static [Model] {
    MODELS.get_or_init(|| {
        let mut z: Vec<Model> = serde_json::from_str(include_str!(
            "../../docs/research/quartz_origin96_native_20261130/PROJECTED96.json"
        )).expect("frozen options96 model");
        assert_eq!(z.len(), 4);
        let r: Vec<Model> = serde_json::from_str(include_str!(
            "../../docs/research/quartz_origin97_retain_20261130/PROJECTED97.json"
        )).expect("frozen retained97 model");
        assert_eq!(r.len(), 4);
        assert!(z.iter().all(|m| !m.retained) && r.iter().all(|m| m.retained && m.short && m.time_tax.is_finite() && m.time_tax >= 0.));
        z.extend(r);
        let c: Vec<Model> = serde_json::from_str(include_str!(
            "../../docs/research/quartz_origin98_target_20261130/PROJECTED98.json"
        )).expect("frozen challenger98 model");
        assert_eq!(c.len(),4);
        assert!(z.iter().all(|m| !m.challenge98) && c.iter().all(|m|m.challenge98&&m.retained&&m.short));
        z.extend(c);
        for (m, name) in z.iter().zip(["M3", "O02", "MUT0", "MUT1","R0","R1","R2","R3","C0","C1","C2","C3"]) {
            assert_eq!(m.name, name);
            let d = match m.features { 0 => 28, 1 => 36, 2 => 38, _ => panic!("features") };
            assert!(m.gate <= 3 && m.read.len() == 4 && m.gain.len() == 3);
            for s in m.read.iter().chain(&m.gain).flatten() {
                assert_eq!(s.w.len(), d);
                assert!(s.w.iter().all(|x| x.is_finite()) && s.sigma.is_finite() && s.sigma >= 0.);
                if m.gate == 0 { assert!(s.p.is_empty()); }
                else { assert!(s.p.len() == d && s.p.iter().all(|r| r.len() == d && r.iter().all(|x| x.is_finite()))); }
            }
        }
        z
    })
}
pub(super) fn model(id: u8) -> Option<&'static Model> { models().get(id as usize) }
#[derive(Clone, Copy, Default)]
pub(super) struct State {
    pub prior: u16,
    pub bases: [u16; 4],
    pub count: usize,
    pub target: u32,
    challenge_only:bool,
    challenge:Option<u16>,
}
#[derive(Clone, Copy, Debug)]
pub(super) struct Choice {
    pub base: u16,
    pub m: u16,
    pub go: bool,
    pub target: u32,
}
fn safe(es: &[Cell], m: u16) -> bool { es.iter().any(|e| e.safe != 0 && e.m == m) }
fn prior(es: &[Cell]) -> Option<u16> {
    es.iter().filter(|e| e.safe != 0)
        .max_by(|a,b| a.p.total_cmp(&b.p).then_with(|| b.m.cmp(&a.m))).map(|e| e.m)
}
// Exclude the original stage-zero GEOM candidate pool, not just its winner.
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
    }
    fn add(&self, es: &[Cell], k: u32, base: u16) -> Option<Self> {
        if self.count >= STAGES.len() || STAGES[self.count] != k || !safe(es,base) { return None; }
        let mut z=*self;
        if k==0 { z.prior=prior(es)?; }
        z.bases[z.count]=base; z.count+=1; Some(z)
    }
    fn mask(&self,es:&[Cell])->u64 {
        let mut m=if self.challenge_only{self.challenge.map_or(0,|a|1u64<<a)}else{1u64<<self.prior};
        for &x in &self.bases[..self.count] {m|=1u64<<x;}
        es.iter().filter(|e|e.safe!=0 && m&(1u64<<e.m)!=0).fold(0,|a,e|a|1u64<<e.m)
    }
    pub fn accept(&mut self, model:&Model, es:&[Cell],k:u32,inc:u16,x:Choice)->bool {
        let Some(mut z)=self.add(es,k,x.base) else{return false;};
        z.set_challenge(model,es,k,inc,x.base);
        if model.challenge98&&k==0&&x.target!=0&&x.target!=5{return false;}
        if model.retained {
            if x.m>=49 || z.mask(es)&(1u64<<x.m)==0 {return false;}
            let valid=if k==0 {
                if x.target==5 {x.go && x.m==x.base}
                else {x.target<=1 && x.go==(x.target==1)}
            } else if self.target==5 {
                x.m==x.base && if x.go {k<4 && x.target==5} else {x.target==k}
            } else {k==1 && self.target==1 && x.target==1 && !x.go};
            if !valid{return false;}
            z.target=x.target;*self=z;return true;
        }
        if !STAGES.contains(&x.target)|| (model.short && x.target==4) || k>x.target ||
           (k>0 && x.target!=self.target) || x.go!=(k<x.target) ||
           x.m>=49 || z.mask(es)&(1u64<<x.m)==0 {return false;}
        z.target=x.target;*self=z;true
    }
}
struct Context {
    p_sum:f64, n_sum:f64, n_safe:usize, hp:f64,hv:f64,js:f64,gap:f64
}
fn context(es:&[Cell])->Option<Context>{
    let mut p_sum=0.;let mut n_sum=0.;let mut n_safe=0;
    for e in es.iter().filter(|e|e.safe!=0){
        if e.m>=49||!e.p.is_finite()||e.p<0.||!e.w.is_finite()||!e.l.is_finite()||!e.u.is_finite()||e.l>e.u{return None}
        p_sum+=e.p;n_sum+=e.n as f64;n_safe+=1;
    }
    if n_safe==0||p_sum<=0.||!p_sum.is_finite(){return None;}
    let mut hp=0.;let mut hv=0.;let mut hm=0.;let mut max=0.;let mut second=0.;
    let ent=|x:f64|if x>0.{-x*x.ln()}else{0.};
    for e in es.iter().filter(|e|e.safe!=0){
        let p=e.p/p_sum;let v=e.n as f64/n_sum.max(1.);
        hp+=ent(p);hv+=ent(v);hm+=ent((p+v)/2.);
        if p>max{second=max;max=p;}else if p>second{second=p;}
    }
    let norm=49f64.ln();hp/=norm;hv/=norm;hm/=norm;
    let js=if n_sum>0.{(hm-(hp+hv)/2.).max(0.)}else{0.};
    Some(Context{p_sum,n_sum,n_safe,hp,hv,js,gap:max-second})
}
fn local(e:&Cell,c:&Context)->[f64;12]{
    let q=if e.n>0{e.w/e.n as f64}else{0.};
    let mut z=[0.;12];
    z[..6].copy_from_slice(&[e.p/c.p_sum,e.n as f64/c.n_sum.max(1.),(e.n>0) as u8 as f64,q.clamp(e.l,e.u),e.l,e.u]);
    for j in 0..6{let g=e.g[j] as f64;z[6+j]=g/(1.+g.abs());}
    z
}
fn features(c:&Context,a:&Cell,b:&Cell,hlen:usize,k:u32,physical:u32,seed:u32,kind:u8)->[f64;MAX_D]{
    let aa=local(a,c);let bb=local(b,c);let mut d=[0.;12];
    for i in 0..12{d[i]=aa[i]-bb[i];}
    let mut x=[0.;MAX_D];
    x[..8].copy_from_slice(&[1.,hlen as f64/49.,c.n_safe as f64/49.,k as f64/4.,physical as f64/5.,(seed==41) as u8 as f64,(seed==211) as u8 as f64,c.gap]);
    x[8..20].copy_from_slice(&d);x[20..24].copy_from_slice(&aa[..4]);x[24..28].copy_from_slice(&bb[..4]);
    if kind==1{x[28..36].copy_from_slice(&[c.hp,c.hv,c.js,aa[0].sqrt()-bb[0].sqrt(),aa[0].sqrt(),bb[0].sqrt(),c.hp*d[0],c.js*d[3]]);}
    if kind==2{x[28..38].copy_from_slice(&[c.hp,c.hv,c.js,c.hp*d[0],c.hp*d[3],c.js*d[0],c.js*d[3],d[0]*d[3],d[1]*d[3],c.gap*d[3]]);}
    x
}
fn score(s:Option<&Score>,x:&[f64;MAX_D],gate:u8)->f64{
    let Some(s)=s else{return 0.;};
    let mut mu=s.w.iter().zip(x).map(|(w,v)|w*v).sum::<f64>();
    if gate!=0{
        let mut quad=0.;
        for (i,row) in s.p.iter().enumerate(){quad+=x[i]*row.iter().zip(x).map(|(p,v)|p*v).sum::<f64>();}
        let var=(quad*s.sigma).max(0.);
        mu-=if gate==3{var}else{var.sqrt()};
    }
    mu
}
fn select(m:&Model,c:&Context,es:&[Cell],st:&State,k:u32,hlen:usize,physical:u32,seed:u32)->Option<u16>{
    let anchor=if m.retained{st.bases[0]}else if safe(es,st.prior){st.prior}else{st.bases[st.count-1]};
    let b=es.iter().find(|e|e.safe!=0&&e.m==anchor)?;
    let s=m.read.get(st.count-1)?.as_ref();
    if s.is_none(){return Some(anchor);}
    let mask=st.mask(es);let mut best=anchor;let mut v=0.;let mut second=f64::NEG_INFINITY;
    for e in es.iter().filter(|e|e.safe!=0&&e.m!=anchor&&mask&(1u64<<e.m)!=0){
        let z=score(s,&features(c,e,b,hlen,k,physical,seed,m.features),m.gate);
        if !z.is_finite(){return None}
        if z>v{second=v;v=z;best=e.m;}else{second=second.max(z);}
    }
    // This is a conservative near-tie fallback, not a certified global error bound.
    if second.is_finite() && v-second<=GUARD{return None;}
    Some(best)
}
pub(super) fn decide(m:&Model,es:&[Cell],hlen:usize,k:u32,seed:u32,physical:u32,base:u16,basego:bool,inc:u16,st:&mut State)->Option<Choice>{
    let mut z=st.add(es,k,base)?;
    z.set_challenge(m,es,k,inc,base);
    if m.retained && ((k==0 && basego) || (k>0 && st.target==5)){
        if k==4 && basego{return None;}
        z.target=if basego{5}else{k};
        let x=Choice{base,m:base,go:basego,target:z.target};
        *st=z;return Some(x)
    }
    let c=context(es)?;
    let a=select(m,&c,es,&z,k,hlen,physical,seed)?;
    if m.challenge98{
        if k!=0{return None;}
        z.target=0;let x=Choice{base,m:a,go:false,target:0};*st=z;return Some(x)
    }
    if m.retained{
        if k==0 {
            let aa=es.iter().find(|e|e.m==a&&e.safe!=0)?;
            let bb=es.iter().find(|e|e.m==base&&e.safe!=0)?;
            let x=features(&c,aa,bb,hlen,k,physical,seed,m.features);
            let g=score(m.gain[0].as_ref(),&x,m.gate)-m.time_tax;
            if !g.is_finite()||g.abs()<=GUARD{return None;}
            z.target=u32::from(g>0.);
        }else if k!=1 || st.target!=1{return None;}
        let x=Choice{base,m:a,go:k<z.target,target:z.target};
        *st=z;return Some(x)
    }
    if k==0{
        let aa=es.iter().find(|e|e.m==a&&e.safe!=0)?;
        let bb=es.iter().find(|e|e.m==z.prior&&e.safe!=0)?;
        let x=features(&c,aa,bb,hlen,k,physical,seed,m.features);
        let mut best=0.;let mut second=f64::NEG_INFINITY;let mut target=0;
        for (i,&h) in STAGES[1..].iter().enumerate(){
            if m.short&&h==4{continue;}
            let v=score(m.gain[i].as_ref(),&x,m.gate);
            if !v.is_finite(){return None;}
            if v>best{second=best;best=v;target=h;}else{second=second.max(v);}
        }
        if second.is_finite()&&best-second<=GUARD{return None;}
        z.target=target;
    }
    if k>z.target{return None;}
    let x=Choice{base,m:a,go:k<z.target,target:z.target};
    *st=z;Some(x)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn model_table_and_projection_shapes(){assert_eq!(models().len(),12);}
    #[test] fn challenge98_excludes_shortlist_and_proved_loss(){
        let m=model(8).unwrap();let mut cells=[Cell::default();8];
        for (i,e) in cells.iter_mut().enumerate(){e.m=i as u16;e.safe=1;e.p=(8-i) as f64/36.;e.l=-1.;e.u=1.;}
        cells[3].g[1]=8;cells[4].g[1]=7;cells[5].g[2]=1;cells[5].u=-1.;
        assert_eq!(challenger98(&cells,0,0),Some(6));
        let mut st=State::default();
        assert!(!st.accept(m,&cells,0,0,Choice{base:0,m:2,go:false,target:0}));
        assert!(!st.accept(m,&cells,0,0,Choice{base:0,m:6,go:true,target:1}));
        assert!(st.accept(m,&cells,0,0,Choice{base:0,m:6,go:false,target:0}));
    }
    #[test] fn retained_delegate_and_one_extra_contract(){
        let m=model(4).unwrap();
        let cells=[Cell{m:0,safe:1,p:0.7,..Cell::default()},Cell{m:1,safe:1,p:0.3,..Cell::default()},Cell{m:2,safe:0,p:0.9,..Cell::default()}];
        let mut s=State::default();
        assert!(s.accept(m,&cells,0,0,Choice{base:1,m:1,go:true,target:5}));
        assert!(!s.accept(m,&cells,1,0,Choice{base:0,m:1,go:false,target:1}));
        assert!(s.accept(m,&cells,1,0,Choice{base:0,m:0,go:true,target:5}));
        assert!(s.accept(m,&cells,2,0,Choice{base:1,m:1,go:false,target:2}));
        let mut z=State::default();
        assert!(z.accept(m,&cells,0,0,Choice{base:1,m:1,go:true,target:1}));
        assert!(!z.accept(m,&cells,1,0,Choice{base:0,m:2,go:false,target:1}));
        assert!(!z.accept(m,&cells,1,0,Choice{base:0,m:0,go:true,target:5}));
        assert!(z.accept(m,&cells,1,0,Choice{base:0,m:1,go:false,target:1}));
    }
    #[test] fn reject_unsafe_reply_and_late_target_change(){
        let m=model(0).unwrap();let cells=[Cell{m:0,safe:1,p:0.7,..Cell::default()},Cell{m:1,safe:1,p:0.3,..Cell::default()},Cell{m:2,safe:0,p:0.9,..Cell::default()}];
        let mut s=State::default();
        assert!(!s.accept(m,&cells,0,0,Choice{base:0,m:2,go:false,target:0}));
        assert!(!s.accept(m,&cells,0,0,Choice{base:0,m:0,go:true,target:4}));
        assert!(s.accept(m,&cells,0,0,Choice{base:1,m:0,go:true,target:1}));
        assert!(!s.accept(m,&cells,1,0,Choice{base:1,m:0,go:true,target:2}));
        assert!(s.accept(m,&cells,1,0,Choice{base:1,m:0,go:false,target:1}));
    }
}
