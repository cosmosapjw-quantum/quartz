fn allow_stop(_slot:u32,_share:f64,_gate:Option<(u32,f64)>)->bool{false}
#[cfg(test)]
mod tests{
 use super::*;
 #[test]fn hetero140_calibrated_gate(){
  assert!(allow_stop(12,0.7,Some((12,0.65))));
  assert!(!allow_stop(12,0.6,Some((12,0.65))));
  assert!(!allow_stop(32,0.9,Some((12,0.65))));
  assert!(!allow_stop(12,1.,None));
 }
}
