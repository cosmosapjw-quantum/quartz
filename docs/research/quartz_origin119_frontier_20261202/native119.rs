// Origin119: a bounded, resumable exact interval frontier. No TT mutation.
// Nodes are path identities (not a deduplicated transposition graph).
#[derive(Clone, Debug, PartialEq, Eq)]
struct Node119 {
    a:u64,b:u64,c:Classes,depth:u8,
    lo:i8,hi:i8,queried:bool,
    order:Vec<usize>,children:Vec<usize>,
}
impl Node119 {
    fn new(a:u64,b:u64,c:Classes,depth:u8)->Self {
        Self{a,b,c,depth,lo:-1,hi:1,queried:false,order:Vec::new(),children:Vec::new()}
    }
}
pub(crate) struct Frontier119 {
    nodes:Vec<Node119>,
    pub work:LocalProofWork117,
}
impl Frontier119 {
    pub fn new(a:u64,b:u64,depth:u8)->Self {
        debug_assert_eq!(a&b,0);
        let mut work=LocalProofWork117::default();
        work.classification_window_visits=88;
        Self{nodes:vec![Node119::new(a,b,classify(a,b),depth)],work}
    }
    pub fn bounds(&self)->[i8;2]{[self.nodes[0].lo,self.nodes[0].hi]}
    pub fn root_bounds(&self)->[i8;2]{let [l,u]=self.bounds();[-u,-l]}
    fn query(&mut self,i:usize,cap:u32){
        let t=&mut self.nodes[i];
        assert!(!t.queried&&self.work.queries<cap);
        t.queried=true;
        let v=goal_leaf118(t.a,t.b,&t.c,cap,&mut self.work).expect("admitted query");
        if let Some(v)=v{t.lo=v;t.hi=v;return;}
        if t.depth==0{return;}
        let e=BOARD&!(t.a|t.b);let mut ids=t.c[1][1];let mut opp=0;
        while ids!=0{opp|=WINDOWS[pop128(&mut ids)]&e;}
        debug_assert_eq!(t.c[0][1],0);debug_assert!(opp.count_ones()<=1);
        let mut mask=if opp!=0{self.work.forced_skips+=u64::from(e.count_ones()-1);opp}else{e};
        let mut order=[(0usize,0u32,0u32);49];let mut n=0;
        while mask!=0{
            let m=pop(&mut mask);let x=INCIDENCE[m];
            order[n]=(m,(t.c[0][2]&x).count_ones(),(t.c[0][3]&x).count_ones());n+=1;
        }
        self.work.ordering_candidates+=n as u64;
        order[..n].sort_unstable_by(|x,y|y.1.cmp(&x.1).then(y.2.cmp(&x.2)).then(x.0.cmp(&y.0)));
        t.order.extend(order[..n].iter().map(|x|x.0));
    }
    fn refresh(&mut self,i:usize){
        let t=&self.nodes[i];
        if t.order.is_empty(){return;}
        let mut lo=-1i8;let mut hi=if t.children.len()<t.order.len(){1}else{-1};
        for &j in &t.children{
            let c=&self.nodes[j];lo=lo.max(-c.hi);hi=hi.max(-c.lo);
        }
        assert!(t.lo<=lo&&lo<=hi&&hi<=t.hi);
        self.nodes[i].lo=lo;self.nodes[i].hi=hi;
    }
    fn step(&mut self,i:usize,g:i8,cap:u32)->bool {
        let t=&self.nodes[i];
        if t.lo==t.hi||(g!=0&&(g<t.lo||g>t.hi)){return false;}
        if !t.queried{self.query(i,cap);return true;}
        if t.children.len()<t.order.len(){
            let m=t.order[t.children.len()];
            let c=Node119::new(t.b,t.a|(1<<m),child_classes(&t.c,m),t.depth-1);
            let j=self.nodes.len();self.nodes.push(c);self.nodes[i].children.push(j);
            self.query(j,cap);self.refresh(i);return true;
        }
        for k in 0..self.nodes[i].children.len(){
            let j=self.nodes[i].children[k];
            if self.step(j,-g,cap){self.refresh(i);return true;}
        }
        false
    }
    pub fn run(&mut self,g:i8,budget:u32)->u32{
        assert!((-1..=1).contains(&g));
        let before=self.work.queries;let cap=before.checked_add(budget).unwrap();
        while self.work.queries<cap{
            if !self.step(0,g,cap){break;}
        }
        assert!(self.work.queries<=cap);
        debug_assert!(self.work.queries==0||self.nodes.len()==self.work.queries as usize);
        self.work.queries-before
    }
}
