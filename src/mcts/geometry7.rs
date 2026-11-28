//! Reversible exact completion-graph counts for 7x7 four-in-row.
//! Independent of evaluator or MCTS policy. Caller supplies legal candidate mask.
use std::sync::OnceLock;
pub const FULL:u64=(1u64<<49)-1;
pub type Row=[u16;8];
pub type Rows=[Row;49];
struct Tables { windows:[u64;88], incident:[u128;49] }
fn tables()->&'static Tables {
    static T:OnceLock<Tables>=OnceLock::new();
    T.get_or_init(|| {
        let mut t=Tables{windows:[0;88],incident:[0;49]};let mut n=0;
        for r in 0i32..7 {for c in 0i32..7 {for (dr,dc) in [(0,1),(1,0),(1,1),(1,-1)] {
            if !(0..7).contains(&(r+3*dr))||!(0..7).contains(&(c+3*dc)){continue}
            let mut w=0;
            for k in 0..4 {let i=(7*(r+k*dr)+c+k*dc) as usize;w|=1u64<<i;t.incident[i]|=1u128<<n;}
            t.windows[n]=w;n+=1;
        }}}
        assert_eq!(n,88);t
    })
}
fn pop(x:&mut u64)->usize{let i=x.trailing_zeros() as usize;*x&=*x-1;i}
fn contribution(own:u64,opp:u64,w:u64)->u64 {
    if w&opp!=0 {return 0}
    let e=w&!own;
    if matches!(e.count_ones(),1|2){e}else{0}
}
#[derive(Clone,Debug,PartialEq,Eq)]
struct Side {
    single:[u8;49], pair:[[u8;49];49], adj:[u64;49], wins:u64, forks:u64, pairs:u16, dirty:u64
}
impl Side {
    fn new()->Self{Self{single:[0;49],pair:[[0;49];49],adj:[0;49],wins:0,forks:0,pairs:0,dirty:0}}
    fn alter(&mut self,e:u64,add:bool) {
        if e==0{return}
        let i=e.trailing_zeros() as usize;let x=1u64<<i;
        if e==x {
            let old=self.single[i];let v=if add {old+1}else{old.checked_sub(1).expect("singleton underflow")};self.single[i]=v;
            if (old==0)!=(v==0) {
                self.wins^=x;self.dirty|=x|self.adj[i];
            }
        } else {
            let j=(e^x).trailing_zeros() as usize;let y=1u64<<j;
            debug_assert_eq!(e.count_ones(),2);
            let old=self.pair[i][j];let v=if add {old+1}else{old.checked_sub(1).expect("pair underflow")};
            self.pair[i][j]=v;self.pair[j][i]=v;
            if (old==0)!=(v==0) {
                self.adj[i]^=y;self.adj[j]^=x;self.dirty|=x|y;
                if v==0{self.pairs-=1}else{self.pairs+=1}
            }
        }
    }
    fn change(&mut self,old:u64,new:u64){if old!=new{self.alter(old,false);self.alter(new,true)}}
    fn refresh(&mut self){
        while self.dirty!=0 {
            let i=pop(&mut self.dirty);let b=1u64<<i;
            if self.wins&b==0 && (self.adj[i]&!self.wins).count_ones()>=2{self.forks|=b}else{self.forks&=!b}
        }
    }
    fn counts(&self)->[u16;3]{[self.wins.count_ones() as u16,self.pairs,self.forks.count_ones() as u16]}
}
#[derive(Clone,Debug,PartialEq,Eq)]
struct State { own:u64,opp:u64,sides:[Side;2] }
impl State{
    fn new(own:u64,opp:u64)->Self {
        let mut s=Self{own,opp,sides:[Side::new(),Side::new()]};
        for &w in &tables().windows {
            s.sides[0].alter(contribution(own,opp,w),true);
            s.sides[1].alter(contribution(opp,own,w),true);
        }
        for x in &mut s.sides{x.refresh()}
        s
    }
    /// Set or clear one own stone. Only incident windows can change.
    fn set(&mut self,i:usize,add:bool) {
        let b=1u64<<i;debug_assert_eq!(self.own&b==0,add);debug_assert_eq!(self.opp&b,0);
        let old=self.own;let new=old^b;let t=tables();let mut m=t.incident[i];
        while m!=0{
            let j=m.trailing_zeros() as usize;m&=m-1;let w=t.windows[j];
            self.sides[0].change(contribution(old,self.opp,w),contribution(new,self.opp,w));
            self.sides[1].change(contribution(self.opp,old,w),contribution(self.opp,new,w));
        }
        self.own=new;for x in &mut self.sides{x.refresh()}
    }
    fn row(&self)->Row {
        row(self.sides[0].counts(),self.sides[1].counts(),self.sides[0].wins,self.sides[1].wins,(FULL&!(self.own|self.opp)).count_ones() as u16)
    }
}
fn row(a:[u16;3],b:[u16;3],wa:u64,wb:u64,n:u16)->Row {
    let reply=if wa==0{n}else{(wb|if wa.count_ones()==1{wa}else{0}).count_ones() as u16};
    [a[0],a[1],a[2],b[0],b[1],b[2],reply,n]
}
/// Reference full scan: union adjacency and winning cells, no incremental refcounts.
fn full_side(a:u64,b:u64)->([u16;3],u64) {
    let mut wins=0;let mut adj=[0u64;49];
    for &w in &tables().windows{
        let e=contribution(a,b,w);
        if e==0{continue}
        let i=e.trailing_zeros() as usize;let v=1u64<<i;
        if e==v{wins|=v}else{
            let j=(e^v).trailing_zeros() as usize;adj[i]|=1u64<<j;adj[j]|=v;
        }
    }
    let pairs=adj.iter().map(|x|x.count_ones()).sum::<u32>()/2;
    let forks=adj.iter().enumerate().filter(|(i,x)|wins&(1u64<<i)==0&&(**x&!wins).count_ones()>=2).count();
    ([wins.count_ones() as u16,pairs as u16,forks as u16],wins)
}
fn valid(a:u64,b:u64,mask:u64)->bool{a&b==0&&(a|b|mask)&!FULL==0&&mask!=0&&mask&(a|b)==0}
pub fn geometry(own:u64,opp:u64,mut mask:u64)->Rows{
    assert!(valid(own,opp,mask));
    let mut s=State::new(own,opp);let mut out=[[0;8];49];
    while mask!=0 {let i=pop(&mut mask);s.set(i,true);out[i]=s.row();s.set(i,false)}
    out
}
pub fn geometry_full(own:u64,opp:u64,mut mask:u64)->Rows {
    assert!(valid(own,opp,mask));let mut out=[[0;8];49];
    while mask!=0 {
        let i=pop(&mut mask);let own=own|1u64<<i;
        let (a,wa)=full_side(own,opp);let (b,wb)=full_side(opp,own);
        out[i]=row(a,b,wa,wb,(FULL&!(own|opp)).count_ones() as u16)
    }
    out
}
/// Safety: output must point to 392 writable, aligned u16s, non-overlapping with active references.
/// Integer domain and length validated before write. Caller owns output buffer.
unsafe fn ffi(a:u64,b:u64,p:i32,mask:u64,out:*mut u16,len:usize,full:bool)->i32 {
    if !valid(a,b,mask)||!matches!(p,1|-1)||out.is_null()||len!=392||out.align_offset(std::mem::align_of::<u16>())!=0{return -1}
    let (own,opp)=if p==1{(a,b)}else{(b,a)};
    let r=if full{geometry_full(own,opp,mask)}else{geometry(own,opp,mask)};
    unsafe{std::ptr::copy_nonoverlapping(r.as_ptr().cast::<u16>(),out,len)};0
}
#[no_mangle]
pub unsafe extern "C" fn quartz_geometry7_v1(a:u64,b:u64,p:i32,mask:u64,out:*mut u16,len:usize)->i32{
    unsafe{ffi(a,b,p,mask,out,len,false)}
}
#[no_mangle]
pub unsafe extern "C" fn quartz_geometry7_full_v1(a:u64,b:u64,p:i32,mask:u64,out:*mut u16,len:usize)->i32{
    unsafe{ffi(a,b,p,mask,out,len,true)}
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn overlapping_windows_and_fork() {
        let r=geometry((1<<1)|(1<<2),0,1<<3);
        assert_eq!(r[3][0],2);assert_eq!(r[3][6],0);assert_eq!(r[3][7],46);
        assert_eq!(geometry(1<<1,0,1<<2)[2][2],1);
        // Center of five consecutive cells is shared by two windows.
        let mut s=Side::new();s.alter(1<<3,true);s.alter(1<<3,true);s.alter(1<<3,false);
        assert_eq!(s.wins,1<<3);assert_eq!(s.single[3],1);
        s.alter((1<<4)|(1<<5),true);s.alter((1<<4)|(1<<5),true);s.alter((1<<4)|(1<<5),false);assert_eq!(s.pairs,1);
    }
    #[test]
    fn reversible_random_all_legal() {
        let mut rng=0x8ca2d37e217fc9d3u64;
        let mut next=||{rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;rng};
        let mut cases=0;
        for _ in 0..4096 {
            let own=next()&FULL;let opp=next()&FULL&!own;let mut m=FULL&!(own|opp);
            if m==0{continue}
            let r=geometry(own,opp,m);assert_eq!(r,geometry_full(own,opp,m));
            let mut s=State::new(own,opp);let original=s.clone();
            while m!=0 {let i=pop(&mut m);s.set(i,true);assert_eq!(s.row(),r[i]);assert_eq!(s,State::new(s.own,s.opp));s.set(i,false);assert_eq!(s,original);cases+=1;}
        }
        println!("reversible candidates {cases}");
    }
    #[test]
    fn abi_rejects_bad_inputs(){
        let mut out=[0u16;392];let p=out.as_mut_ptr();
        unsafe{
            assert_eq!(quartz_geometry7_v1(1,1,1,2,p,392),-1);
            assert_eq!(quartz_geometry7_v1(1,0,0,2,p,392),-1);
            assert_eq!(quartz_geometry7_v1(1,0,1,1,p,392),-1);
            assert_eq!(quartz_geometry7_v1(1,0,1,2,p,391),-1);
            assert_eq!(quartz_geometry7_v1(1,0,1,2,std::ptr::null_mut(),392),-1);
            assert_eq!(quartz_geometry7_v1(1,0,1,2,p,392),0);
        }
        assert_eq!(&out[8..16],&geometry(1,0,2)[1]);
    }
}
