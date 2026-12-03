fn lazy_order(_labels:&[Option<i8>],_raw:&[f32])->Vec<usize>{vec![]}
#[cfg(test)] mod tests{use super::*;
#[test]fn hetero146_lazy_order(){assert_eq!(lazy_order(&[Some(1),None,Some(-1),Some(1),Some(0)],&[0.,0.,1.,-1.,0.]),vec![2,4,3,0]);}
}
