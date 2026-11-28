// Single-thread, warm-state allocation counter for the public Rust computation.
extern crate geometry7;
use std::alloc::{GlobalAlloc,Layout,System};
use std::sync::atomic::{AtomicUsize,Ordering::Relaxed};
use std::hint::black_box;
struct Counter;
static N:AtomicUsize=AtomicUsize::new(0);
unsafe impl GlobalAlloc for Counter{
    unsafe fn alloc(&self,l:Layout)->*mut u8{N.fetch_add(1,Relaxed);unsafe{System.alloc(l)}}
    unsafe fn alloc_zeroed(&self,l:Layout)->*mut u8{N.fetch_add(1,Relaxed);unsafe{System.alloc_zeroed(l)}}
    unsafe fn realloc(&self,p:*mut u8,l:Layout,s:usize)->*mut u8{N.fetch_add(1,Relaxed);unsafe{System.realloc(p,l,s)}}
    unsafe fn dealloc(&self,p:*mut u8,l:Layout){unsafe{System.dealloc(p,l)}}
}
#[global_allocator] static A:Counter=Counter;
fn main(){
    let _=geometry7::geometry(1,2,4);
    let mut seed=0x49136c63cbea7d2du64;let mut runs=0;let mut checksum=0u64;
    let mut rng=||{seed^=seed<<13;seed^=seed>>7;seed^=seed<<17;seed};
    let before=N.load(Relaxed);
    for _ in 0..4096{
        let a=rng()&geometry7::FULL;let b=rng()&geometry7::FULL&!a;let m=geometry7::FULL&!(a|b);
        if m==0{continue}
        let r=black_box(geometry7::geometry(black_box(a),b,m));
        checksum=checksum.wrapping_add(r.iter().flatten().map(|x|*x as u64).sum::<u64>());runs+=1;
    }
    let delta=N.load(Relaxed)-before;assert_eq!(delta,0);
    println!("warm_state_geometry_calls {runs} alloc/realloc {delta} checksum {checksum}");
}
