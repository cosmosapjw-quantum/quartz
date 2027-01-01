from pathlib import Path


def edit(p, a, b):
    p = Path(p)
    s = p.read_text()
    assert s.count(a) == 1, (p, a[:100], s.count(a))
    p.write_text(s.replace(a, b))


p = "src/mcts/reinvest114.rs"
edit(
    p,
    "    pub policy115:Option<crate::mcts::causal115::Policy>,",
    "    pub policy115:Option<crate::mcts::causal115::Policy>,\n    pub policy116:Option<crate::mcts::adaptive116::Policy>,\n    pub decision116:Option<crate::mcts::adaptive116::Decision>,",
)
p = "src/mcts/mod.rs"
edit(p, "pub mod causal115;", "pub mod causal115;\npub mod adaptive116;")
edit(
    p,
    "        let raw=policy115.is_some_and(|p|p.raw);",
    """        let policy116=self.config.meta.and_then(|m|adaptive116::Policy::from_flags(m.flags))
            .filter(|_|(&self.root_state as &dyn std::any::Any).downcast_ref::<crate::games::Gomoku>().and_then(|g|g.proof111_masks()).is_some());
        let raw=policy116.map_or(policy115.is_some_and(|p|p.raw),|p|p.kind==4);
        let early=policy116.map_or(!raw,|p|p.kind<3);
        let mut decision116:Option<adaptive116::Decision>=None;""",
)
edit(
    p,
    '            if !raw&&reinvest114::exact_win(&arms).is_some(){break "exact_win";}\n            if !raw&&arms.len()==legal&&arms.iter().all(|a|a.exact.is_some()){break "all_exact";}',
    '            if early&&reinvest114::exact_win(&arms).is_some(){break "exact_win";}\n            if early&&arms.len()==legal&&arms.iter().all(|a|a.exact.is_some()){break "all_exact";}',
)
edit(
    p,
    """            if !fixed&&paid>=cap {break "nn_cap";}
            if t>=visit_cap {break "visit_cap";}
            let visible=self.config.pw.as_ref().map_or(arms.len(),|p|p.k(t).max(1).min(arms.len()));
            let before=rec(&arms);
            let forced=reinvest114::choose(&arms,&costs,visible,mode,t);""",
    """            let visible=self.config.pw.as_ref().map_or(arms.len(),|p|p.k(t).max(1).min(arms.len()));
            if t==16&&decision116.is_none(){
                if let Some(p)=policy116{
                    let d=adaptive116::decide(&arms,&costs,visible,legal,paid,p,requested);
                    let stop=p.kind==2&&d.action==0;
                    decision116=Some(d);
                    if stop{break "adaptive_stop";}
                }
            }
            if !fixed&&paid>=cap {break "nn_cap";}
            if t>=visit_cap {break "visit_cap";}
            let before=rec(&arms);
            let focused=decision116.as_ref().filter(|d|d.action==2&&(16..18).contains(&t))
                .and_then(|d|d.focus).filter(|&i|i<visible&&arms[i].exact.is_none());
            let forced=focused.or_else(||reinvest114::choose(&arms,&costs,visible,mode,t));""",
)
edit(
    p,
    "materialized:arms.len(),legal,steps,policy115});",
    "materialized:arms.len(),legal,steps,policy115,policy116,decision116});",
)
# Add independent flag aliases, using exact arithmetic.
p = "scripts/p2/p2bench.py"
base = 3186711 + 16777216
flags = {
    "P116": base,
    "C116": base,
    "F116": base + 134217728,
    "A116": base + 268435456,
    "R116": base + 33554432,
    "U116": base + 33554432 + 67108864,
}
edit(
    p,
    '    "PN": {"meta_cert": 9478167},',
    '    "PN": {"meta_cert": 9478167},\n'
    + "\n".join(f'    "{k}": {{"meta_cert": {v}}},' for k, v in flags.items()),
)
