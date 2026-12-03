#[derive(Clone,Copy,Debug,PartialEq,Eq)]
struct Interval(i8,i8);
fn linear_witness(_bs:&[Interval])->Option<usize>{None}
fn corrected(_p:&[f32],_bs:&[Interval])->Vec<f32>{_p.to_vec()}
#[cfg(test)]
mod tests{
 use super::*;
 #[test]fn hetero139_linear_ties(){
  assert_eq!(linear_witness(&[Interval(0,0),Interval(-1,0)]),Some(0));
  assert_eq!(linear_witness(&[Interval(-1,1),Interval(1,1)]),Some(1));
  assert_eq!(linear_witness(&[Interval(0,0),Interval(-1,1)]),None);
  assert_eq!(linear_witness(&[Interval(-1,1)]),Some(0));
 }
 #[test]fn hetero139_teacher_correction(){
  assert_eq!(corrected(&[0.25,0.25,0.5],&[Interval(0,1),Interval(-1,-1),Interval(-1,1)]),vec![0.5,0.,0.5]);
  assert_eq!(corrected(&[0.5,0.5],&[Interval(-1,0),Interval(1,1)]),vec![0.,1.]);
  assert_eq!(corrected(&[0.5,0.5],&[Interval(-1,1),Interval(-1,1)]),vec![0.5,0.5]);
 }
}
