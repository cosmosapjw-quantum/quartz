fn push_span<M:Copy>(_pool:&mut Vec<(M,f32)>,_raw:&[(M,f32)])->std::ops::Range<usize>{0..0}
#[cfg(test)]mod tests{use super::*;
#[test]fn hetero148_span(){let mut p=vec![];let a=push_span(&mut p,&[(3,0.25),(1,0.75)]);let b=push_span(&mut p,&[(2,1.)]);assert_eq!(a,0..2);assert_eq!(b,2..3);assert_eq!(&p[a],&[(3,0.25),(1,0.75)]);assert_eq!(&p[b],&[(2,1.)]);}}
