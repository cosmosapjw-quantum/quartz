//! Experimental game-agnostic certificate metacontrol. No default activation.
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
struct Interval(i8,i8);
fn root_witness(_bs:&[Interval])->Option<usize>{None}
fn gate138(_replies:usize,_remaining:u32,_known:bool)->bool{true}
#[cfg(test)]
mod tests {
 use super::*;
 #[test] fn hetero138_witness_requires_all_rivals_bounded(){
   assert_eq!(root_witness(&[Interval(0,0),Interval(-1,1)]),None);
   assert_eq!(root_witness(&[Interval(0,0),Interval(-1,0)]),Some(0));
   assert_eq!(root_witness(&[Interval(-1,1),Interval(1,1)]),Some(1));
   assert_eq!(root_witness(&[Interval(-1,1)]),Some(0));
 }
 #[test] fn hetero138_gate_bounds_purchase(){
   assert!(!gate138(361,28,false));
   assert!(!gate138(6,0,true));
   assert!(gate138(6,28,false));
   assert!(gate138(361,28,true));
 }
}
