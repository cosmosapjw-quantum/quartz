from pathlib import Path

root = Path(__file__).resolve().parents[3]
p = root / "src/mcts/proof130.rs"
s = p.read_text()


def rep(a, b):
    global s
    assert s.count(a) == 1, (a[:80], s.count(a))
    s = s.replace(a, b)


rep(
    "use super::proof111::{Frontier119, INF120};",
    "use super::proof111::{Frontier119, INF120};\nuse super::proof132 as meta132;",
)
rep(
    """                if let Some(old) = ent.bounds {
                    assert_eq!(old, v);
                } else {
                    ent.bounds = Some(v);
                    seeds.extend(ent.parents.iter().copied());
                }""",
    """                if let Some(old) = ent.bounds {
                    assert!(old.0 <= v.0 && v.1 <= old.1);
                    if old != v {
                        ent.bounds = Some(v);
                        seeds.extend(ent.parents.iter().copied());
                    }
                } else {
                    ent.bounds = Some(v);
                    seeds.extend(ent.parents.iter().copied());
                }""",
)
rep(
    """    certs: HashMap<RuleKey131, Certificate131>,
}
#[derive(Debug, Serialize)]""",
    """    certs: HashMap<RuleKey131, Certificate131>,
    aliases: HashMap<RuleKey131, RuleKey131>,
    symmetric: bool,
}
impl Memory131 {
    pub(crate) fn new132(symmetric:bool)->Self {Self{symmetric,..Self::default()}}
    fn lookup(&self,k:RuleKey131)->Option<&Certificate131>{
        if self.symmetric {self.aliases.get(&k).and_then(|r|self.certs.get(r))}
        else{self.certs.get(&k)}
    }
    fn insert132(&mut self,c:Certificate131)->bool{
        let k=rule_key(c.key);
        if let Some(old)=self.lookup(k){assert_eq!(old.value,c.value);return false;}
        if self.certs.len()>=4096{return false;}
        if !self.symmetric{self.certs.insert(k,c);return true;}
        let orbit=meta132::orbit(k);let canonical=*orbit.iter().min().unwrap();
        assert!(!self.certs.contains_key(&canonical));
        self.certs.insert(canonical,c);
        for a in orbit {if let Some(old)=self.aliases.insert(a,canonical){assert_eq!(old,canonical);}}
        true
    }
}
#[derive(Debug, Serialize)]""",
)
rep(
    """        let old = self.bound(k);
        assert!(old.0 <= v && v <= old.1);
        if old.exact() {
            return false;
        }
        let e = self.nodes.get_mut(&k).expect("materialized child");
        e.bounds = Some(Bounds(v, v));""",
    """        self.refine132(k, Bounds(v,v))
    }
    fn refine132(&mut self,k:Key,v:Bounds)->bool{
        let old=self.bound(k);
        let new=Bounds(old.0.max(v.0),old.1.min(v.1));
        assert!(new.0<=new.1);
        if new==old{return false;}
        let e = self.nodes.get_mut(&k).expect("materialized child");
        e.bounds = Some(new);""",
)
rep("mem.certs.get(&rule_key(child))", "mem.lookup(rule_key(child))")
rep(
    """            let r = rule_key(k);
            if let Some(c) = memory.certs.get(&r) {
                assert_eq!(c.value, v.0);
                continue;
            }
            if memory.certs.len() >= 4096 {
                break;
            }
            let c = Certificate131 {
                key: k,
                value: v.0,
                ply,
                probe: probes.contains(&k),
            };
            memory.certs.insert(r, c);
            out.push(c);""",
    """            let c=Certificate131{key:k,value:v.0,ply,probe:probes.contains(&k)};
            if memory.insert132(c){out.push(c);}""",
)
rep(
    """impl MctsEngine<Gomoku> {
    pub(crate) fn run130(""",
    """// Probe a fresh independent child frontier. Both goal signs are allowed as
// computation policies; the actual returned interval, not the requested sign,
// is evidence. This routine never writes MCTS statistics or requests NN rows.
fn probe132(key:Key,mv:usize,a:usize)->(meta132::Obs,serde_json::Value){
    let k=super::contract129::next(key,mv);
    let r=rule_key(k);let (x,y)=if r[2]==0{(r[0],r[1])}else{(r[1],r[0])};
    let goal=if a%2==0{-1}else{1};
    let mut t=Frontier119::new(x,y,3);
    let paid=t.run124(goal,16);let [l,u]=t.bounds();assert!(paid<=16);
    let o=meta132::Obs(l,u,paid as u8);
    (o,serde_json::json!({"action":a,"goal":goal,"key":k,"obs":o,"work_after":t.pair120(),"trace":t.trace120(),"work":t.work}))
}
fn purchase132(ctrl:&mut Controller,key:Key,arms:&[Arm],moves:&[usize],mode:u8,proof_keys:&mut HashSet<Key>)->serde_json::Value {
    let bs=ctrl.actions(key);
    let mut pool:Vec<_>=(0..bs.len()).filter(|&i|meta132::eligible(&bs,i)).collect();
    pool.sort_unstable_by_key(|&i|std::cmp::Reverse((arms[i].n,i)));
    let viable=pool.len();
    if pool.len()<2{return serde_json::json!({"at":4,"skipped":"less_than_two","paid":0,"shadow_paid":0});}
    let pool=[pool[0],pool[1]];
    let f=meta132::feature(&bs,pool,(key[0]|key[1]).count_ones(),viable);
    let a0=arms[pool[0]];let a1=arms[pool[1]];
    let mut jobs=Vec::new();
    let mut paid=0u32;let mut shadow_paid=0u32;let mut second_support=0;let mut scores=[0.;4];let mut support=0;
    if mode==10{
        for a in 0..4 {
            let (o,j)=probe132(key,moves[pool[a/2]],a);
            shadow_paid+=u32::from(o.2);jobs.push(j);
        }
    }else{
        let first=if mode==14{Some(0)}else{
            let (a,v,n)=meta132::first(meta132::PANEL,f,&bs,pool,mode==13);scores=v;support=n;a
        };
        if let Some(a)=first{
            let (o,j)=probe132(key,moves[pool[a/2]],a);
            paid+=u32::from(o.2);jobs.push(j);
            let k=super::contract129::next(key,moves[pool[a/2]]);
            ctrl.refine132(k,Bounds(o.0,o.1));
            if ctrl.bound(k).exact(){proof_keys.insert(k);}
            let after=ctrl.actions(key);
            let second=if mode==14 && meta132::eligible(&after,pool[1-a/2]){Some((1-a/2)*2)}
                else if mode==13{let (a2,n)=meta132::second(meta132::PANEL,f,&after,pool,a,o);second_support=n;a2}
                else{None};
            if let Some(a2)=second{
                assert_ne!(a2/2,a/2);
                let (o2,j2)=probe132(key,moves[pool[a2/2]],a2);
                paid+=u32::from(o2.2);jobs.push(j2);
                let k2=super::contract129::next(key,moves[pool[a2/2]]);
                ctrl.refine132(k2,Bounds(o2.0,o2.1));
                if ctrl.bound(k2).exact(){proof_keys.insert(k2);}
            }
        }
    }
    let after=ctrl.actions(key);
    assert!(paid<=32 && shadow_paid<=64 && meta132::regret(&after)<=meta132::regret(&bs));
    serde_json::json!({"at":4,"feature":f,"pool":pool,"viable":viable,"pool_n":[a0.n,a1.n],"pool_w":[a0.w,a1.w],
        "before":bs,"after":after,"jobs":jobs,"paid":paid,"shadow_paid":shadow_paid,"scores":scores,"support":support,
        "second_support":second_support,"regret_before":meta132::regret(&bs),"regret_after":meta132::regret(&after)})
}
impl MctsEngine<Gomoku> {
    pub(crate) fn run130(""",
)
rep("assert!((3..=9).contains(&mode));", "assert!((3..=14).contains(&mode));")
rep(
    "        let mut slots = 0;",
    "        let mut slots = 0;\n        let mut acquisition132=None;",
)
rep(
    "            if mode >= 7 && slots < 2 && steps.len() == [4, 12][slots] {",
    """            if (mode==10 || mode>=12) && slots==0 && steps.len()==4 {
                slots=1;
                acquisition132=Some(purchase132(&mut ctrl,key,&arms,&moves_root,mode,&mut proof_keys));
                continue;
            }
            if (7..=9).contains(&mode) && slots < 2 && steps.len() == [4, 12][slots] {""",
)
rep(
    """        result
    }
}
#[cfg(test)]""",
    """        if mode>=10 {
            result["proof132"]=serde_json::json!({"acquisition":acquisition132,"symmetry":true,
                "aliases":memory.as_ref().unwrap().aliases.len()});
        }
        result
    }
}
#[cfg(test)]""",
)
p.write_text(s)
p = root / "src/mcts_server.rs"
s = p.read_text()
rep(
    'filter(|&k|k<=9)else{return fail("contraction129 mode");};',
    'filter(|&k|k<=14)else{return fail("contraction129 mode");};',
)
rep(
    "memory:Default::default()});}",
    "memory:crate::mcts::proof130::Memory131::new132(contract.is_some_and(|k|k>=10))});}",
)
p.write_text(s)
