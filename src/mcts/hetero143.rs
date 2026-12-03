fn strict_transfer(p:&[f32],_b:&[(i8,i8)],_inclusive:bool)->Vec<f32>{p.to_vec()}
#[cfg(test)]mod tests{use super::*;#[test]fn hetero143_strict_ties(){
 let q=strict_transfer(&[0.2,0.3,0.5],&[(1,1),(1,1),(-1,-1)],false);
 assert!((q[0]-0.4).abs()<1e-6&&(q[1]-0.6).abs()<1e-6&&q[2]==0.);
}}
