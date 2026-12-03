fn policy_valid<M:Copy+Eq+std::hash::Hash>(_legal:&[M],_value:f32,_policy:&[(M,f32)])->bool{false}
#[cfg(test)]mod tests{use super::*;
#[test]fn hetero147_validation_token(){assert!(policy_valid(&[1,2],0.5,&[(2,0.3),(1,0.7)]));assert!(!policy_valid(&[1,2],0.5,&[(1,0.3),(1,0.7)]));assert!(!policy_valid(&[1,2],f32::NAN,&[(1,0.3),(2,0.7)]));assert!(!policy_valid(&[1,2],0.,&[(1,0.),(2,0.)]));}}
