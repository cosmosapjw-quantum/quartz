#[path="../../../src/mcts_server/geom89.rs"]
mod geom89;
use std::alloc::{GlobalAlloc,Layout,System};
use std::sync::atomic::{AtomicUsize,Ordering};
struct Counter;
static N:AtomicUsize=AtomicUsize::new(0);
unsafe impl GlobalAlloc for Counter{
 unsafe fn alloc(&self,l:Layout)->*mut u8{N.fetch_add(1,Ordering::Relaxed);System.alloc(l)}
 unsafe fn alloc_zeroed(&self,l:Layout)->*mut u8{N.fetch_add(1,Ordering::Relaxed);System.alloc_zeroed(l)}
 unsafe fn realloc(&self,p:*mut u8,l:Layout,n:usize)->*mut u8{N.fetch_add(1,Ordering::Relaxed);System.realloc(p,l,n)}
 unsafe fn dealloc(&self,p:*mut u8,l:Layout){System.dealloc(p,l)}
}
#[global_allocator] static A:Counter=Counter;
fn main(){
 let s=std::fs::read_to_string(std::env::args().nth(1).unwrap()).unwrap();
 let mut cases=Vec::new();
 for l in s.lines(){
  let mut it=l.split_whitespace();
  let n:usize=it.next().unwrap().parse().unwrap();
  let h:usize=it.next().unwrap().parse().unwrap();
  let k:u32=it.next().unwrap().parse().unwrap();
  let seed:u32=it.next().unwrap().parse().unwrap();
  let inc:u16=it.next().unwrap().parse().unwrap();
  let mut es=Vec::new();
  for _ in 0..n{
   macro_rules! get{()=>{it.next().unwrap().parse().unwrap()}}
   es.push(geom89::Cell{m:get!(),safe:get!(),n:get!(),w:get!(),p:get!(),l:get!(),u:get!(),g:[get!(),get!(),get!(),get!(),get!(),get!()]});
  }
  assert!(it.next().is_none());cases.push((es,h,k,seed,inc));
 }
 let mut sum=0u64;let before=N.load(Ordering::Relaxed);let t=std::time::Instant::now();
 for _ in 0..250{for (es,h,k,seed,inc) in &cases{
  let d=geom89::decide(std::hint::black_box(es),*h,*k,*seed,*inc);
  sum=sum.wrapping_add(std::hint::black_box(d.m as u64));
 }}
 let elapsed=t.elapsed();let after=N.load(Ordering::Relaxed);
 assert_eq!(before,after);
 println!("kernel calls={} allocations={} ns_per_call={} checksum={}",cases.len()*250,after-before,elapsed.as_nanos()/(cases.len()*250) as u128,sum);
}
