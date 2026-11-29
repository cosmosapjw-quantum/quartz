//! Bounded allocation-free numerical readout kernel. Input storage is owned by caller.
//! Compiled separately for research C ABI; no change to legacy generic controller.
pub fn select84(ids:&[u16],anchor:u16,x:&[f64],w:&[f64],p:&[f64],sigma:f64,risk:u8,out:&mut[f64])->Option<u16>{
    let n=ids.len();let d=w.len();
    if n==0||n>49||d==0||d>64||x.len()!=n*d||p.len()!=d*d||out.len()!=n||risk>1||!sigma.is_finite()||sigma<0.||!ids.contains(&anchor)||ids.iter().enumerate().any(|(i,a)|*a>=49||ids[..i].contains(a))||x.iter().chain(w).chain(p).any(|v|!v.is_finite()){return None}
    let mut best=anchor;let mut bestscore=0.;
    for (i,&a) in ids.iter().enumerate(){
        let row=&x[i*d..(i+1)*d];
        let mut s=0.;
        if a!=anchor {
            s=row.iter().zip(w).map(|(a,b)|a*b).sum::<f64>();
            if risk==1{
                let mut q=0.;for j in 0..d{for k in 0..d{q+=row[j]*p[j*d+k]*row[k];}}
                s-=(q.max(0.)*sigma).sqrt();
            }
        }
        if !s.is_finite(){return None}out[i]=s;
        let z=(s*1e12).round_ties_even()/1e12;
        if z>bestscore||(z==bestscore&&best!=anchor&&(a==anchor||a<best)){
            bestscore=z;best=a;
        }
    }
    Some(best)
}
/// Caller must supply non-overlapping valid arrays of declared lengths.
#[no_mangle]
pub unsafe extern "C" fn quartz_readout84(n:usize,d:usize,anchor:u16,ids:*const u16,x:*const f64,w:*const f64,p:*const f64,sigma:f64,risk:u8,out:*mut f64)->i32{
    if n==0||n>49||d==0||d>64||ids.is_null()||x.is_null()||w.is_null()||p.is_null()||out.is_null(){return -1}
    let a=std::slice::from_raw_parts(ids,n);let x=std::slice::from_raw_parts(x,n*d);let w=std::slice::from_raw_parts(w,d);
    let p=std::slice::from_raw_parts(p,d*d);let out=std::slice::from_raw_parts_mut(out,n);
    select84(a,anchor,x,w,p,sigma,risk,out).map_or(-1,i32::from)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn mean_and_retain(){
        let mut o=[0.;3];
        assert_eq!(select84(&[0,2,1],0,&[0.,2.,1.],&[1.],&[1.],1.,0,&mut o),Some(2));
        assert_eq!(o,[0.,2.,1.]);
        assert_eq!(select84(&[0,2,1],0,&[0.,2.,1.],&[-1.],&[1.],1.,0,&mut o),Some(0));
    }
    #[test] fn risk_and_tie(){
        let mut o=[0.;3];
        assert_eq!(select84(&[0,2,1],0,&[0.,1.,1.],&[1.],&[1.],1.,1,&mut o),Some(0));
        assert_eq!(select84(&[0,2,1],0,&[0.,1.,1.],&[1.],&[1.],1.,0,&mut o),Some(1));
        assert!(select84(&[0,0,1],0,&[0.,1.,1.],&[1.],&[1.],1.,0,&mut o).is_none());
        assert!(select84(&[0,2,1],0,&[0.,f64::NAN,1.],&[1.],&[1.],1.,0,&mut o).is_none());
    }
}
