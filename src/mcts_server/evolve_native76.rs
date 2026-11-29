// Opt-in ordered instruction program for root PUCT allocation.
// No changes to generic engine, NN evaluator or legacy endpoints.
use super::*;
pub(super) const GENES:[&str;17]=["GAP","SUSC","JSD","GEOM","PREC","LATE","DUAL","CLIP","SHRINK","PRIOR","FISH","RESID","NOVEL","FOCUS","FRONT","RETAIN","VOTE"];
pub(super) fn valid(g:&[String])->bool{
 g.len()<=7&&g.iter().enumerate().all(|(i,x)|GENES.contains(&x.as_str())&&!g[..i].contains(x))
}
pub(super) fn choose(es:&[Edge],safe:&[bool],bd:&Value,anchor:u16,genes:&[String],prefix_q:&[f64;49],prefix_n:&[u32;49],j:u32,resolved:Option<u16>)->usize{
 if j==4{
  for g in genes{
   let op=match g.as_str(){"NOVEL"=>6,"FOCUS"=>5,_=>continue};
   if let Some(i)=origin66_target(es,safe,bd,anchor,op){if es[i].m!=anchor{return i}}
  }
 }
 let mut q=[0.;49];let mut pri=[0.;49];
 let sum=es.iter().map(|e|e.n).sum::<u32>().max(1) as f64;
 for (i,e) in es.iter().enumerate(){
  q[i]=if e.n>0{e.w/e.n as f64}else{0.};pri[i]=e.prior;
 }
 for g in genes{
  match g.as_str(){
   "CLIP"=>for (i,e) in es.iter().enumerate(){if e.n>0{let(l,u)=k52_bound(bd,e.m);q[i]=q[i].clamp(l,u)}},
   "SHRINK"=>for (i,e) in es.iter().enumerate(){q[i]*=e.n as f64/(e.n as f64+2.)},
   "PRIOR"=>for(i,e)in es.iter().enumerate(){pri[i]=0.5_f64*(pri[i]+e.n as f64/sum)},
   _=>{}
  }
 }
 let fish=genes.iter().any(|g|g=="FISH");let resid=genes.iter().any(|g|g=="RESID");
 let maxq=q[..es.len()].iter().zip(safe).filter_map(|(&v,&ok)|ok.then_some(v)).fold(f64::NEG_INFINITY,f64::max);
 let z=if fish{q[..es.len()].iter().zip(safe).filter_map(|(&v,&ok)|ok.then_some(((v-maxq)/0.3).exp())).sum()}else{1.};
 let mut best=f64::NEG_INFINITY;let mut idx=None;
 for (i,e) in es.iter().enumerate(){
  if !safe[i]{continue}
  let n=1.+e.n as f64;let mut prior=pri[i];if resolved==Some(e.m){prior*=0.5}
  let mut s=q[i]+2.*prior*sum.sqrt()/n;
  if fish{let x=((q[i]-maxq)/0.3).exp()/z;s+=0.6*(x*(1.-x)/n).max(0.).sqrt()}
  if resid&&e.n>0&&prefix_n[e.m as usize]>0{s+=0.35*(e.w/e.n as f64-prefix_q[e.m as usize]).abs()/n}
  if s>best{best=s;idx=Some(i)}
 }
 idx.expect("nonempty safe set")
}
#[cfg(test)]
mod tests{
 use super::*;
 fn e(m:u16,p:f64,n:u32,w:f64)->Edge{Edge{m,prior:p,n,w,child:None}}
 #[test]fn program_safe_and_novel(){
  let es=vec![e(0,0.7,0,0.),e(1,0.1,4,1.),e(2,0.2,0,0.)];let safe=[false,true,true];let bd=json!([[0,-1,-1],[1,-1,1],[2,-1,1]]);
  assert_eq!(choose(&es,&safe,&bd,1,&["NOVEL".into()],&[0.;49],&[0;49],4,None),2);
  assert_eq!(choose(&es,&safe,&bd,1,&[],&[0.;49],&[0;49],4,None),origin65_index(&es,&safe,3));
  assert!(!valid(&["FISH".into(),"FISH".into()]));
 }
}
