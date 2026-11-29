// Independent executable adapter for the exact committed frontier module.
// Reconstructs the board-rule mask utility, not the search or interval algorithm.
use std::io::{self,BufRead};
mod pf{
 use std::sync::OnceLock;
 pub(super) fn masks()->&'static Vec<u64>{
  static W:OnceLock<Vec<u64>>=OnceLock::new();W.get_or_init(||{
   let mut w=vec![];
   for r in 0i32..7{for c in 0i32..7{for (dr,dc) in [(0,1),(1,0),(1,1),(1,-1)]{
    if (0..7).contains(&(r+3*dr))&&(0..7).contains(&(c+3*dc)){
     let mut m=0;for i in 0..4{m|=1u64<<((r+i*dr)*7+c+i*dc)}w.push(m);
    }
   }}}
   w
  })
 }
}
const FULL:u64=(1u64<<49)-1;
fn won(x:u64)->bool{pf::masks().iter().any(|&m|x&m==m)}
#[path="../frontier75.rs"]
mod frontier75;
fn main(){
 for line in io::stdin().lock().lines(){
  let line=line.unwrap();let v:Vec<u64>=line.split_whitespace().map(|s|s.parse().unwrap()).collect();
  assert!(v.len()==3&&v[0]&v[1]==0&&(v[0]|v[1])&!FULL==0&&v[2]<49&&(v[0]|v[1])&(1u64<<v[2])==0);
  println!("{}",frontier75::frontier(v[0],v[1],v[2] as u16));
 }
}
