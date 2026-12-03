fn conditional_optimal(p:&[f32],_support:&[bool])->Vec<f32>{p.to_vec()}
#[cfg(test)]mod tests{use super::*;#[test]fn hetero144_support(){
 let q=conditional_optimal(&[0.2,0.3,0.5],&[true,true,false]);
 assert!((q[0]-0.4).abs()<1e-6&&(q[1]-0.6).abs()<1e-6&&q[2]==0.);
 let q=conditional_optimal(&[0.,0.,1.],&[true,true,false]);
 assert_eq!(q,vec![0.5,0.5,0.]);
}}
