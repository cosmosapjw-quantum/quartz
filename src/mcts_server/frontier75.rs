// Bounded, full legal reply frontier for unrestricted 7x7 four-in-row.
// Every node interval is side-to-move; reply rows are original root-side.
use super::{pf,FULL,won};
use serde_json::{json,Value};
type I=[i32;2];
const UNKNOWN:I=[-1,1];
fn neg(x:I)->I{[-x[1],-x[0]]}
fn immediate(a:u64,b:u64)->u64{
    let mut w=0;for &l in pf::masks(){if b&l==0&&(a&l).count_ones()==3{w|=l&!a}}w
}
fn order(a:u64,b:u64)->Vec<u16>{
    let mut x:Vec<u16>=(0..49).filter(|&m|(a|b)>>m&1==0).collect();
    x.sort_by_key(|&m|(m.div_euclid(7).abs_diff(3)+m.rem_euclid(7).abs_diff(3),m));x
}
struct Search{nodes:u32,trace:Vec<Value>}
impl Search{
 fn bound(&mut self,a:u64,b:u64,d:u8,path:&mut Vec<u16>,phase:u8)->I{
    if self.nodes==192{return UNKNOWN}self.nodes+=1;
    let mut kind="unknown";let v;
    if won(b){kind="terminal";v=[-1,-1]}
    else if a|b==FULL{kind="draw";v=[0,0]}
    else if immediate(a,b)!=0{kind="immediate";v=[1,1]}
    else{
      let q=immediate(b,a);
      if q.count_ones()>=2{kind="double";v=[-1,-1]}
      else if d==0{v=UNKNOWN}
      else if q!=0{
        kind="forced";let m=q.trailing_zeros() as u16;path.push(m);
        v=neg(self.bound(b,a|q,d-1,path,phase));path.pop();
      }else{
        kind="branch";let mut lo=-1;let mut hi=-1;let ms=order(a,b);let mut n=0;
        for &m in &ms{
          if self.nodes==192||lo==1{break}
          path.push(m);let z=neg(self.bound(b,a|1u64<<m,d-1,path,phase));path.pop();n+=1;
          lo=lo.max(z[0]);hi=hi.max(z[1]);
        }
        if n<ms.len(){hi=1}v=[lo,hi]
      }
    }
    self.trace.push(json!([phase,path,d,kind,v]));v
 }
}
pub(super) fn frontier(own:u64,opp:u64,m:u16)->Value{
 let a=own|1u64<<m;let b=opp;let mut s=Search{nodes:0,trace:Vec::with_capacity(192)};
 let mut rows=vec![];
 if won(a){return json!({"target":m,"nodes":0,"depth":3,"budget":192,"replies":rows,"trace":s.trace,"bound":[1,1]})}
 if a|b==FULL{return json!({"target":m,"nodes":0,"depth":3,"budget":192,"replies":rows,"trace":s.trace,"bound":[0,0]})}
 for r in order(a,b){let z=s.bound(a,b|1u64<<r,0,&mut vec![r],0);rows.push([r as i32,z[0],z[1]])}
 for row in &mut rows{
   if row[1]==row[2]||s.nodes==192{continue}
   let r=row[0] as u16;let z=s.bound(a,b|1u64<<r,3,&mut vec![r],1);
   row[1]=row[1].max(z[0]);row[2]=row[2].min(z[1]);assert!(row[1]<=row[2]);
 }
 let v=[rows.iter().map(|x|x[1]).min().unwrap(),rows.iter().map(|x|x[2]).min().unwrap()];
 json!({"target":m,"nodes":s.nodes,"depth":3,"budget":192,"replies":rows,"trace":s.trace,"bound":v})
}
#[cfg(test)]
mod tests{
 use super::*;
 #[test]fn all_replies_and_terminal_witness(){
   let z=frontier(1u64<<20,(1u64<<0)|(1u64<<1)|(1u64<<2),21);
   assert_eq!(z["bound"],json!([-1,-1]));assert!(z["replies"].as_array().unwrap().iter().any(|x|*x==json!([3,-1,-1])));
   assert_eq!(z["nodes"].as_u64().unwrap() as usize,z["trace"].as_array().unwrap().len());
   assert_eq!(z["replies"].as_array().unwrap().len(),44);
 }
 #[test]fn terminal_candidate(){
   let z=frontier(7,1u64<<40,3);assert_eq!(z["bound"],json!([1,1]));assert_eq!(z["nodes"],0);
 }
}
