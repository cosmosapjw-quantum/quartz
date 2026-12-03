fn bellman(_a:f64,_b:f64,o:f64,_h:usize,_price:f64)->f64{o}
#[cfg(test)]mod tests{use super::*;
#[test]fn hetero145_feedback(){
 assert!((bellman(1.,1.,0.4,1,0.01)-0.4).abs()<1e-12);
 assert!(bellman(1.,1.,0.4,4,0.01)>0.4);
}}
