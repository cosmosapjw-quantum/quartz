fn kg(_n:u32,_q:f64,_other:f64)->f64{0.}
#[cfg(test)]mod tests{use super::*;#[test]fn hetero141_beta_kg(){
assert!((kg(0,0.,0.)-1./6.).abs()<1e-12);
assert_eq!(kg(0,0.,1.),0.);
assert!(kg(8,0.5,0.4)>=0.);
}}
