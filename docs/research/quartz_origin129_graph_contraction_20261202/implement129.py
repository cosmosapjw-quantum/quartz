from pathlib import Path


def edit(p, a, b):
    p = Path(p)
    s = p.read_text()
    assert s.count(a) == 1, (p, a[:100], s.count(a))
    p.write_text(s.replace(a, b))


p = "src/mcts/mod.rs"
edit(
    p,
    "pub(crate) mod resident128;",
    "pub(crate) mod resident128;\npub(crate) mod contract129;",
)
p = "src/mcts/identity127.rs"
edit(
    p,
    "    pub fn snapshot(&self) -> Stats {",
    """    // Only a previously certified strict path can use this shortcut.
    pub fn visit_repeat129(&mut self,ptr:usize,k:Key,tv:Option<f32>,expanded:bool,n:u32){
        assert!(self.mode==2&&n>0);
        self.visit(ptr,k,tv,expanded);
        self.stats.visits+=u64::from(n-1);
    }
    pub fn snapshot(&self) -> Stats {""",
)
p = "src/mcts/tt.rs"
edit(
    p,
    "    // Serial quiescent operation only: include the entire live TT graph,",
    """    pub(crate) fn visit129_repeat(&self,node:&ArenaRef<MctsNode<M>>,k:[u64;3],n:u32){
        self.identity127.get().unwrap().lock().visit_repeat129(ArenaRef::as_ptr(node) as usize,k,node.terminal_value,node.is_expanded(),n);
    }
    // Canonical slot + graph traversal, pointer IDs assigned by first encounter.
    // Diagnostic noncryptographic fingerprint; no use for state equality.
    pub(crate) fn digest129(&self,root:ArenaRef<MctsNode<M>>)->serde_json::Value where M:std::hash::Hash{
        use std::hash::{Hash,Hasher};
        let mut h=std::collections::hash_map::DefaultHasher::new();
        let mut nodes=Vec::new();let mut ids=std::collections::HashMap::<usize,usize>::new();
        let add=|n:ArenaRef<MctsNode<M>>,nodes:&mut Vec<ArenaRef<MctsNode<M>>>,ids:&mut std::collections::HashMap<usize,usize>|{
            let k=ArenaRef::as_ptr(&n) as usize;
            if let Some(i)=ids.get(&k){*i}else{let i=nodes.len();nodes.push(n);ids.insert(k,i);i}
        };
        add(root,&mut nodes,&mut ids).hash(&mut h);
        for (i,b) in self.buckets.iter().enumerate(){
            let b=b.read();
            for (j,s) in b.slots.iter().enumerate(){
                if let Some(n)=s.node{(i,j,s.hash,add(n,&mut nodes,&mut ids)).hash(&mut h);}
            }
        }
        let mut i=0;let mut edges=0;
        while i<nodes.len(){
            let n=nodes[i];i+=1;
            (n.hash,n.terminal_value.map(f32::to_bits),n.n_total.load(Ordering::Relaxed),n.w_total.load(Ordering::Relaxed),
                n.rtt_n.load(Ordering::Relaxed),n.rtt_w.load(Ordering::Relaxed),n.rtt_m2.load(Ordering::Relaxed),n.is_expanded(),n.candidate_count(),n.materialized_count()).hash(&mut h);
            if let Some(c)=n.candidates.get(){for (m,p) in c.iter(){(m,p.to_bits()).hash(&mut h);}}
            for e in n.read_edges(){
                (e.mv,e.p.to_bits(),e.n.load(Ordering::Relaxed),e.w.load(Ordering::Relaxed),e.m2.load(Ordering::Relaxed),
                 e.virtual_losses.load(Ordering::Relaxed),e.virtual_value.load(Ordering::Relaxed),add(e.child,&mut nodes,&mut ids)).hash(&mut h);
                edges+=1;
            }
        }
        let s=self.snapshot127().unwrap();
        (s.lookups,s.bindings,s.visits,s.unique_inputs,s.unique_games,s.interned,s.bound_nodes).hash(&mut h);
        s.visited_inputs.hash(&mut h);
        for a in &self.proof111_stats{a.load(Ordering::Relaxed).hash(&mut h);}
        serde_json::json!({"hash":format!("{:016x}",h.finish()),"nodes":nodes.len(),"edges":edges,"tt_visits":s.visits})
    }
    // Serial quiescent operation only: include the entire live TT graph,""",
)
p = "src/mcts/select.rs"
edit(
    p,
    "struct SelectCoreResult<M: Copy + Send + Sync + 'static> {",
    """// Full materialization, strict Gomoku7 identity, serial plain PUCT only.
pub(crate) fn graph129(root:&ArenaRef<MctsNode<usize>>,mut k:[u64;3],c:f32,tt:&TranspositionTable<usize>,exact:bool,fpu:f32)
    ->(SmallVec<[PathEdge<usize>;32]>,ArenaRef<MctsNode<usize>>,[u64;3]){
    let mut path=SmallVec::new();let mut node=*root;
    loop{
        tt.visit127(&node,Some((2,k)));
        if node.terminal_value.is_some()||!node.is_expanded(){break;}
        let edges=node.read_edges();assert_eq!(edges.len(),node.candidate_count());
        if edges.is_empty(){break;}
        let N=node.n_total.load(Ordering::Acquire);
        let parent_q=if N>=4&&fpu>1e-6{node.mean_q()}else{0.};
        let sq=(N as f32).sqrt();let depth=path.len();
        let exclude=depth==0&&edges.iter().any(|e|e.child.terminal_value!=Some(1.));
        let mut best=0;let mut score=f32::NEG_INFINITY;let mut any=false;
        for (i,e) in edges.iter().enumerate(){
            if exclude&&e.child.terminal_value==Some(1.){continue;}
            let s=score_snapshot(snapshot_edge_no_vl(e,0.,false,exact),depth,parent_q,N,sq,c,fpu,None);
            if !any||i==0||should_replace_best(score,best,s,i){any=true;best=i;score=s;}
        }
        assert!(any);
        let e=&edges[best];k=super::contract129::next(k,e.mv);
        path.push(PathEdge{parent:node,edge_idx:best,applied_vl:(0.,0.)});node=e.child;
    }
    (path,node,k)
}
struct SelectCoreResult<M: Copy + Send + Sync + 'static> {""",
)
p = "src/mcts/resident128.rs"
edit(
    p,
    "pub(crate) fn run128(&self, b: u32, mode: u8) -> serde_json::Value {",
    "pub(crate) fn run128(&self, b: u32, mode: u8, contract:Option<u8>, audit:bool) -> serde_json::Value {",
)
s = Path(p).read_text()
a = s.index("        for _ in 0..planned {")
z = s.index("        let end = self.snapshot128();", a)
s = (
    s[:a]
    + """        let c=contract.unwrap_or(0);
        let tick=std::time::Instant::now();
        let root_key=self.root_state.identity127().unwrap().1;
        let mut walks=0u32;let mut avoided=0usize;let mut replayed=0usize;
        let mut blocks=Vec::new();let mut checks=0u32;let mut contracted=0u32;
        while steps.len()<(planned as usize){
            let arms:Vec<Arm>=self.root.read_edges().iter().map(Arm::from_edge).collect();
            if arms.iter().any(|a|a.exact==Some(1.))||arms.iter().all(|a|a.exact.is_some()){break;}
            let paid=self.evaluator_call_count();
            let (path,leaf,leaf_key)=if c==0{
                let s=super::select::select_in_place_filtered(&self.root,&mut scratch,self.config.c_puct,
                    None,None,0,&self.tt,None,self.config.exact_terminal_value,self.config.fpu_reduction,false,&self.par_ctrl,None,true);
                (s.path,s.leaf,scratch.state_mut().identity127().unwrap().1)
            }else{
                walks+=1;super::select::graph129(&self.root,root_key,self.config.c_puct,&self.tt,self.config.exact_terminal_value,self.config.fpu_reduction)
            };
            assert!(!path.is_empty());
            let i=path[0].edge_idx;
            let moves:Vec<usize>=path.iter().map(|p|p.parent.read_edges()[p.edge_idx].mv).collect();
            let a=Arm::from_edge(&self.root.read_edges()[i]);
            let v=if c==0{
                let v=super::expand::expand_and_evaluate_in_place(&leaf,scratch.state_mut(),self.evaluator.as_ref(),&self.tt,None);
                scratch.reset_to_root();v
            }else if let Some(v)=leaf.terminal_value{
                avoided+=2*path.len();v
            }else{
                let mut s=self.root_state.clone();
                for &m in &moves{s.apply_move_in_place(m);}
                assert_eq!(s.identity127().unwrap().1,leaf_key);
                replayed+=path.len();avoided+=path.len();
                super::expand::expand_and_evaluate_in_place(&leaf,&mut s,self.evaluator.as_ref(),&self.tt,None)
            };
            super::backup::backprop::<Gomoku>(&path,v);
            let z=Arm::from_edge(&self.root.read_edges()[i]);let nn=self.evaluator_call_count()-paid;
            assert!(nn<=1&&z.n==a.n+1);
            let repeated=c==2&&nn==0&&steps.last().is_some_and(|s|s.nn==0&&s.path==moves&&s.leaf_value==v);
            steps.push(Step{path:moves,leaf_key,leaf_value:v,n_before:a.n,n_after:z.n,w_before:a.w,w_after:z.w,nn});
            if repeated&&leaf.terminal_value==Some(v){
                let moves=steps.last().unwrap().path.clone();
                let mut k=(planned-steps.len() as u32).min(16);
                // Smallest admitted block is two logical visits; avoid guards
                // on the overwhelmingly common isolated free path.
                while k>=2{
                    checks+=1;
                    if super::contract129::certified(&path,v,k,self.config.c_puct,self.config.exact_terminal_value,self.config.fpu_reduction){
                        let at=steps.len();let mut n=z.n;let mut w=z.w;
                        let reward=if path.len()%2==0{v as f64}else{-(v as f64)};
                        super::contract129::replay(&path,v,k);
                        super::contract129::audit_repeat(&self.tt,root_key,&path,leaf,k);
                        for _ in 0..k{
                            let old=w;w+=reward;
                            steps.push(Step{path:moves.clone(),leaf_key,leaf_value:v,n_before:n,n_after:n+1,w_before:old,w_after:w,nn:0});n+=1;
                        }
                        let end=Arm::from_edge(&self.root.read_edges()[i]);assert_eq!(end.n,n);assert_eq!(end.w.to_bits(),w.to_bits());
                        blocks.push(serde_json::json!({"at":at,"k":k,"path":moves,"leaf_key":leaf_key,"value":v}));
                        contracted+=k;avoided+=2*path.len()*k as usize;break;
                    }
                    k/=2;
                }
            }
        }
        let loop_ns=tick.elapsed().as_nanos().min(u64::MAX as u128) as u64;
"""
    + s[z:]
)
# preserve reference code's arithmetic and root proof readout. Add optional metadata.
a = '        serde_json::json!({"inherited":inherited,'
assert s.count(a) == 1
s = s.replace(a, '        let mut receipt=serde_json::json!({"inherited":inherited,')
a = '            "best":end[i].mv,"recommended_idx":i,"value":arms[i].q(),"proof":decision})'
assert s.count(a) == 1
s = s.replace(
    a,
    """            "best":end[i].mv,"recommended_idx":i,"value":arms[i].q(),"proof":decision});
        if contract.is_some(){
            receipt["contraction129"]=serde_json::json!({"mode":c,"walks":walks,"avoided_board_actions":avoided,"replayed_board_actions":replayed,"checks":checks,"contracted":contracted,"blocks":blocks,"loop_ns":loop_ns,"digest":if audit{self.tt.digest129(self.root)}else{serde_json::Value::Null}});
        }
        receipt""",
)
Path(p).write_text(s)
p = "src/mcts_server.rs"
edit(
    p,
    "    let b=b as u32;let mode=mode as u8;\n    RESIDENT128.with",
    """    let contract=if let Some(v)=req.get("contraction129"){
        let Some(k)=v.as_u64().filter(|&k|k<=2)else{return fail("contraction129 mode");};Some(k as u8)
    }else{None};
    let audit=req.get("audit129").and_then(|v|v.as_bool()).unwrap_or(false);
    let b=b as u32;let mode=mode as u8;
    RESIDENT128.with""",
)
edit(
    p,
    "let mut r=engine.run128(b,mode);",
    "let mut r=engine.run128(b,mode,contract,audit);",
)
