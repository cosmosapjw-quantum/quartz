//! Research-only proof service, reusing the existing K47 interval implementation.
#[allow(dead_code)]
#[path="../multigame_benchmark_proof.rs"] mod mcts_server;
use serde_json::{Value,json};
use std::io::{self,BufRead,Write};
fn main(){
 for l in io::stdin().lock().lines(){
  let v:Value=serde_json::from_str(&l.unwrap()).unwrap();
  if v["cmd"]=="quit"{break}
  let h:Vec<usize>=serde_json::from_value(v["h"].clone()).unwrap();
  let mut b=vec![0u8;49];
  for (i,&a) in h.iter().enumerate(){assert!(a<49&&b[a]==0);b[a]=if i%2==h.len()%2{1}else{2};}
  let r=mcts_server::combined(&b);
  println!("{}",json!({"proof":r}));io::stdout().flush().unwrap();
 }
}
