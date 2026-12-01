// Incremental exact work recurrence. Only the queried node and its
// ancestors change; preserve identical path identity and ordering to 120.
impl Frontier119 {
    fn pair_at124(&self,i:usize,w:&[[u32;2];65])->[u32;2] {
        let t=&self.nodes[i];
        if t.lo==t.hi {
            [if t.lo==1{0}else{INF120},if t.lo==-1{0}else{INF120}]
        }else if !t.queried{[1,1]}
        else if t.order.is_empty(){[INF120,INF120]}
        else{
            let missing=(t.order.len()-t.children.len()) as u32;
            let mut p=if missing>0{1}else{INF120};let mut m=missing;
            for &j in &t.children{p=p.min(w[j][1]);m=m.saturating_add(w[j][0]).min(INF120);}
            [p,m]
        }
    }
    fn update124(&mut self,i:usize,w:&mut [[u32;2];65]){
        w[i]=self.pair_at124(i,w);self.work.table_nodes124+=1;
    }
    fn directed124(&mut self,i:usize,g:i8,cap:u32,w:&mut [[u32;2];65])->bool{
        let t=&self.nodes[i];
        let k=usize::from(g==-1);let need=w[i][k];
        if need==0||need>=INF120{return false;}
        if !t.queried{
            self.query(i,cap);self.update124(i,w);return true;
        }
        let mut best=None::<(u32,usize)>;
        let child_k=1-k;
        for(j,&id)in t.children.iter().enumerate(){
            let cost=w[id][child_k];if cost==0||cost>=INF120{continue;}
            if best.is_none_or(|(v,_)|if g==1{cost<v}else{cost>v}){best=Some((cost,j));}
        }
        if t.children.len()<t.order.len()&&best.is_none_or(|(v,_)|if g==1{1<v}else{1>v}){
            best=Some((1,t.children.len()));
        }
        let j=best.expect("finite nonzero obligation has a query path").1;
        if j==t.children.len(){
            let m=t.order[j];let c=Node119::new(t.b,t.a|(1<<m),child_classes(&t.c,m),t.depth-1);
            let id=self.nodes.len();self.nodes.push(c);self.nodes[i].children.push(id);
            self.query(id,cap);self.update124(id,w);
        }else{
            let id=t.children[j];assert!(self.directed124(id,-g,cap,w));
        }
        self.refresh(i);self.update124(i,w);true
    }
    pub(crate) fn run124(&mut self,g:i8,budget:u32)->u32{
        assert!(g==-1||g==1);
        let before=self.work.queries;let cap=before.checked_add(budget).unwrap();
        assert!(cap<=64);
        let mut w=[[INF120;2];65];
        for i in (0..self.nodes.len()).rev(){self.update124(i,&mut w);}
        while self.work.queries<cap{
            self.work.table_checks124+=1;
            if !self.directed124(0,g,cap,&mut w){break;}
        }
        debug_assert_eq!(w[0],self.pair120());
        debug_assert!(self.work.queries==0||self.nodes.len()==self.work.queries as usize);
        self.work.queries-before
    }
    pub(crate) fn possible124(&self,rem:u32)->u8{
        let [l,u]=self.bounds();if l==u{return match -l{-1=>2,0=>4,1=>8,_=>unreachable!()};}
        let [p,m]=self.pair120();let t=&self.nodes[0];
        let draw=rem>0&&(t.a|t.b).count_ones()+u32::from(t.depth)>=49&&l<=0&&u>=0;
        1|if p<=rem{2}else{0}|if m<=rem{8}else{0}|if draw{4}else{0}
    }
}
