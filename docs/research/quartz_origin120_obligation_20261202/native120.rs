// Origin120: separate constructive +1 and -1 obligations.
// These counts concern abstract exposed leaves, not measured future effort.
pub(crate) const INF120:u32=1_000_000;
impl Frontier119 {
    fn work_table120(&self)->Vec<[u32;2]>{
        let mut w=vec![[INF120;2];self.nodes.len()];
        for i in (0..self.nodes.len()).rev(){
            let t=&self.nodes[i];
            w[i]=if t.lo==t.hi{
                [if t.lo==1{0}else{INF120},if t.lo==-1{0}else{INF120}]
            }else if !t.queried{[1,1]}
            else if t.order.is_empty(){[INF120,INF120]}
            else{
                let missing=(t.order.len()-t.children.len()) as u32;
                let mut p=if missing>0{1}else{INF120};let mut m=missing;
                for &j in &t.children{
                    p=p.min(w[j][1]);m=m.saturating_add(w[j][0]).min(INF120);
                }
                [p,m]
            };
        }
        w
    }
    pub(crate) fn pair120(&self)->[u32;2]{self.work_table120()[0]}
    pub(crate) fn trace120(&self)->Vec<[u64;3]>{
        self.nodes.iter().filter(|t|t.queried).map(|t|[t.a,t.b,u64::from(t.depth)]).collect()
    }
    fn directed120(&mut self,i:usize,mut g:i8,cap:u32,w:&[[u32;2]])->bool{
        let t=&self.nodes[i];
        if g==0{g=if w[i][0]<=w[i][1]{1}else{-1};}
        let k=usize::from(g==-1);let need=w[i][k];
        if need==0||need>=INF120{return false;}
        if !t.queried{self.query(i,cap);return true;}
        let mut best=None::<(u32,usize)>;
        let child_k=1-k;
        for (j,&id) in t.children.iter().enumerate(){
            let cost=w[id][child_k];
            if cost==0||cost>=INF120{continue;}
            if best.is_none_or(|(v,_)|if g==1{cost<v}else{cost>v}){best=Some((cost,j));}
        }
        if t.children.len()<t.order.len()&&best.is_none_or(|(v,_)|if g==1{1<v}else{1>v}){
            best=Some((1,t.children.len()));
        }
        let j=best.expect("finite nonzero obligation has a query path").1;
        if j==t.children.len(){
            let m=t.order[j];let c=Node119::new(t.b,t.a|(1<<m),child_classes(&t.c,m),t.depth-1);
            let id=self.nodes.len();self.nodes.push(c);self.nodes[i].children.push(id);
            self.query(id,cap);
        }else{
            let id=t.children[j];assert!(self.directed120(id,-g,cap,w));
        }
        self.refresh(i);true
    }
    pub(crate) fn run120(&mut self,g:i8,budget:u32)->u32{
        assert!((-1..=1).contains(&g));let before=self.work.queries;let cap=before.checked_add(budget).unwrap();
        while self.work.queries<cap{
            let w=self.work_table120();
            if !self.directed120(0,g,cap,&w){break;}
        }
        debug_assert!(self.work.queries==0||self.nodes.len()==self.work.queries as usize);
        self.work.queries-before
    }
}
