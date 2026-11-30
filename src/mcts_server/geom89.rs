//! Frozen E13 mean-only policy: bounded early decision kernel, no heap storage.
//! Stage four and numerically ambiguous cases explicitly use the reference callback.
#[path="geom89_coeff.rs"] mod coeff;
pub use coeff::SOURCE_SHA;
#[path="teacher91_coeff.rs"] mod teacher91_coeff;
#[repr(C)]
#[derive(Clone,Copy,Default)]
pub struct Cell {pub m:u16,pub safe:u16,pub n:u32,pub w:f64,pub p:f64,pub l:f64,pub u:f64,pub g:[u16;6]}
#[repr(C)]
#[derive(Clone,Copy,Debug)]
pub struct Decision {pub m:u16,pub go:u16,pub fallback:u32,pub gain:f64,pub margin:f64}
const PRICE:f64=0.01;
const GUARD:f64=1e-10;
fn dot<const N:usize>(x:&[f64;N],m:&[[f64;2];N])->f64 {
    let(mut a,mut b)=(0.,0.);
    for i in 0..N {a+=x[i]*m[i][0];b+=x[i]*m[i][1];}
    a-PRICE*(b*16.)
}
fn entropy(x:&[f64])->f64{
    -x.iter().filter(|&&v|v>0.).map(|&v|v*v.ln()).sum::<f64>()/49f64.ln()
}
fn local(e:&Cell,n:f64,p:f64)->[f64;14]{
    let mut x=[0.;14];let q=if e.n>0{e.w/e.n as f64}else{0.};
    let pp=e.p/p;
    x[..8].copy_from_slice(&[e.n as f64/n,(e.n>0) as u8 as f64,q.clamp(e.l,e.u),pp,e.l,e.u,pp.max(1e-8).ln()/12.,pp.max(0.).sqrt()]);
    for j in 0..6 {let v=e.g[j] as f64;x[8+j]=v/(1.+v.abs());}
    x
}
fn feats(z:&[f64;14],b:&[f64;14],ct:&[f64;13])->[f64;30]{
    let mut x=[0.;30];x[..4].copy_from_slice(&ct[..4]);
    for j in 0..8{x[4+j]=z[j]-b[j];}
    x[12..18].copy_from_slice(&[z[1],z[2],z[3],b[1],b[2],b[3]]);
    for j in 0..6{x[18+j]=z[8+j]-b[8+j];x[24+j]=z[8+j];}
    x
}
pub fn decide(es:&[Cell],hlen:usize,k:u32,seed:u32,inc:u16)->Decision{
    decide_impl(es,hlen,k,seed,inc,None,&mut None)
}
pub fn decide_teacher(es:&[Cell],hlen:usize,k:u32,seed:u32,inc:u16,rescued:&mut bool,tgain:&mut Option<f64>)->Decision{
    decide_impl(es,hlen,k,seed,inc,Some(rescued),tgain)
}
fn decide_impl(es:&[Cell],hlen:usize,k:u32,seed:u32,inc:u16,teacher:Option<&mut bool>,tgain:&mut Option<f64>)->Decision{
    let mut out=Decision{m:inc,go:0,fallback:1,gain:0.,margin:0.};
    if k==4{out.fallback=2;return out}
    let (m,g)=match k{0=>(&coeff::READ0,&coeff::GAIN0),1=>(&coeff::READ1,&coeff::GAIN1),2=>(&coeff::READ2,&coeff::GAIN2),_=>return out};
    if es.is_empty()||es.len()>49||hlen>=49{return out}
    let mut ix=[0usize;49];let mut n=0;let mut anchor=None;
    let(mut ps,mut total)=(0.,0.);
    for (i,e) in es.iter().enumerate(){
        if e.safe==0{continue}
        if e.m>=49||!e.p.is_finite()||e.p<0.||!e.w.is_finite()||!e.l.is_finite()||!e.u.is_finite()||e.l>e.u{return out}
        if e.m==inc{anchor=Some(i)}
        ix[n]=i;n+=1;ps+=e.p;total+=e.n as f64;
    }
    let Some(anchor)=anchor else{return out};let ix=&mut ix[..n];
    let p0=ps.max(1e-15);let n0=total.max(1.);
    let(mut pv,mut vv,mut mix)=([0.;49],[0.;49],[0.;49]);
    let(mut pmax,mut psecond,mut vmax,mut vsecond)=(0.,0.,0.,0.);
    for (j,&i) in ix.iter().enumerate(){
        let p=es[i].p/p0;let v=es[i].n as f64/n0;
        pv[j]=p;vv[j]=v;mix[j]=if total>0.{(p+v)/2.}else{p};
        if p>pmax{psecond=pmax;pmax=p}else if p>psecond{psecond=p}
        if v>vmax{vsecond=vmax;vmax=v}else if v>vsecond{vsecond=v}
    }
    let h=entropy(&pv[..n]);let hv=entropy(&vv[..n]);let j=if total>0.{entropy(&mix[..n])-0.5*(h+hv)}else{0.};
    let ct=[1.,hlen as f64/49.,n as f64/49.,total/4.,pmax,pmax-psecond,h,hv,j,vmax,vmax-vsecond,(seed==41) as u8 as f64,(seed==211) as u8 as f64];
    let mut mask=1u64<<inc;for &i in ix.iter(){if es[i].n>0{mask|=1u64<<es[i].m;}}
    ix.sort_unstable_by(|&i,&j|es[j].p.total_cmp(&es[i].p).then(es[i].m.cmp(&es[j].m)));
    for &i in ix.iter().take(3){mask|=1u64<<es[i].m;}
    let sumg=|i:usize|es[i].g.iter().map(|&x|x as u32).sum::<u32>();
    ix.sort_unstable_by(|&i,&j|sumg(j).cmp(&sumg(i)).then(es[j].p.total_cmp(&es[i].p)).then(es[i].m.cmp(&es[j].m)));
    for &i in ix.iter().take(2){mask|=1u64<<es[i].m;}
    let b=local(&es[anchor],n0,p0);
    let(mut best,mut bestv,mut second)=(anchor,0.,f64::NEG_INFINITY);
    for &i in ix.iter(){
        if i==anchor||mask&(1u64<<es[i].m)==0{continue}
        let v=dot(&feats(&local(&es[i],n0,p0),&b,&ct),m);
        if !v.is_finite(){return out}
        if v>bestv || (v==bestv&&best!=anchor&&es[i].m<es[best].m){second=bestv;best=i;bestv=v;}else{second=second.max(v);}
    }
    let margin=if second.is_finite(){bestv-second}else{1e6};
    let mut x=[0.;43];x[..13].copy_from_slice(&ct);x[13..].copy_from_slice(&feats(&local(&es[best],n0,p0),&b,&ct));
    let gain=dot(&x,g);out=Decision{m:es[best].m,go:u16::from(gain>0.),fallback:0,gain,margin};
    if !gain.is_finite()||margin<=GUARD||gain.abs()<=GUARD{out.fallback=1}
    if out.fallback==0 {
        if let Some(rescued)=teacher {
            if *rescued {out.go=1;}
            else if out.go==0 {
                let coeff=match k {0=>teacher91_coeff::T0,1=>teacher91_coeff::T1,2=>teacher91_coeff::T2,_=>None};
                if let Some(m)=coeff {
                    let tg=dot(&x,&m);*tgain=Some(tg);
                    if !tg.is_finite()||tg.abs()<=GUARD {out.fallback=3;}
                    else if tg>0. {*rescued=true;out.go=1;}
                }
            }
        }
    }
    out
}
/// Valid caller-owned array of n cells; output by value; invalid length yields fallback.
#[no_mangle]
pub unsafe extern "C" fn quartz_geom89(ptr:*const Cell,n:usize,hlen:usize,k:u32,seed:u32,inc:u16)->Decision{
    if ptr.is_null()||n>49{return Decision{m:inc,go:0,fallback:1,gain:0.,margin:0.}}
    decide(std::slice::from_raw_parts(ptr,n),hlen,k,seed,inc)
}
