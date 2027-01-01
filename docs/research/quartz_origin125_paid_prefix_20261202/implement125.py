from pathlib import Path


def edit(p, a, b):
    p = Path(p)
    s = p.read_text()
    assert s.count(a) == 1, (p, a[:100], s.count(a))
    p.write_text(s.replace(a, b))


d = Path("docs/research/quartz_origin125_paid_prefix_20261202")
Path("src/mcts/prefix125.rs").write_text((d / "prefix125.rs").read_text())
p = "src/mcts/mod.rs"
edit(p, "pub mod adaptive117;", "pub mod adaptive117;\nmod prefix125;")
edit(
    p,
    "        let mut decision117:Option<adaptive117::Decision>=None;",
    """        let mut decision117:Option<adaptive117::Decision>=None;
        let prefix_kind=policy117.filter(|p|(35..=37).contains(&p.kind));
        let mut pre125=Vec::<adaptive117::Branch>::new();
        let mut prefix125=prefix_kind.map(|_|prefix125::Prefix::default());""",
)
edit(
    p,
    "            if t==16&&decision117.is_none(){",
    """            if let Some(p)=prefix_kind{
                let supported=fixed&&!raw&&mode==1&&requested==32&&self.root.is_expanded()
                    &&self.root.terminal_value.is_none()&&self.root.candidate_count()==legal;
                // Mode H is an explicit non-certified short-horizon control.
                // E/F fall back to W at16 without any speculative work when
                // the full immutable edge set is not available.
                if t<=16&&t>0&&(supported||t==16){
                    let moves:Vec<usize>=self.root.read_edges().iter().map(|e|self.root_state.move_to_idx(e.mv)).collect();
                    let k=if !supported&&p.kind==37{35}else{p.kind};
                    if let Some(d)=prefix125::advance(&arms,&costs,visible,legal,paid,t,k,
                            root_masks117.unwrap(),&moves,&mut pre125,prefix125.as_mut().unwrap(),supported){
                        decision117=Some(d);assert_eq!(self.evaluator_call_count(),paid);
                        break "prefix125";
                    }
                }
            }
            if t==16&&decision117.is_none()&&prefix_kind.is_none(){""",
)
# Avoid a partially-visible H at t=8 getting stuck at16: fallback to W
edit(
    p,
    "let k=if !supported&&p.kind==37{35}else{p.kind};",
    "let k=if p.kind==37&&(!supported||t>8){35}else{p.kind};",
)
edit(
    p,
    "policy115,policy116,decision116,policy117,decision117});",
    "policy115,policy116,decision116,policy117,decision117,prefix125});",
)
p = "src/mcts/reinvest114.rs"
edit(
    p,
    "    pub decision117:Option<crate::mcts::adaptive117::Decision>,",
    "    pub decision117:Option<crate::mcts::adaptive117::Decision>,\n    pub prefix125:Option<super::prefix125::Prefix>,",
)
p = "scripts/p2/p2bench.py"
flags = {
    a + "125": 540057623 + (1 << 31) + (1 << 30) + ((i + 3) << 25)
    for i, a in enumerate("EFH")
}
edit(
    p,
    '    "I124": {"meta_cert": 3828391959},',
    '    "I124": {"meta_cert": 3828391959},\n'
    + "\n".join(f'    "{k}": {{"meta_cert": {v}}},' for k, v in flags.items()),
)
