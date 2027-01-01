from pathlib import Path

root = Path(__file__).resolve().parents[3]
p = root / "src/mcts/proof130.rs"
s = p.read_text()


def rep(a, b):
    global s
    assert s.count(a) == 1, (a[:90], s.count(a))
    s = s.replace(a, b)


rep(
    "use super::proof132 as meta132;",
    'use super::proof132 as meta132;\n#[path="proof130_graph133.rs"]\nmod graph133;',
)
rep(
    "#[derive(Default)]\nstruct Entry {",
    "#[derive(Clone,Default)]\nstruct Entry {\n    tag133: Option<Option<i8>>,",
)
rep(
    "#[derive(Default)]\npub(crate) struct Controller {",
    "#[derive(Clone,Default)]\npub(crate) struct Controller {",
)
rep(
    "            let ent = self.nodes.entry(c).or_default();\n            if let Some(v) = t {",
    """            let ent = self.nodes.entry(c).or_default();
            let local=t.map(|v|v.0);
            if let Some(old)=ent.tag133{assert_eq!(old,local);}else{ent.tag133=Some(local);}
            if let Some(v) = t {""",
)
rep("assert!((3..=14).contains(&mode));", "assert!((3..=20).contains(&mode));")
rep(
    "        let memory_before = memory.as_ref().map_or(0, |m| m.certs.len());",
    """        let prune133=if mode>=15{Some(memory.as_deref_mut().unwrap().prune133(key))}else{None};
        let memory_before = memory.as_ref().map_or(0, |m| m.certs.len());""",
)
rep(
    "        let mut acquisition132 = None;",
    "        let mut acquisition132 = None;\n        let mut acquisitions133=Vec::new();",
)
rep(
    "            if (mode == 10 || mode >= 12) && slots == 0 && steps.len() == 4 {",
    """            if mode>=17 && slots<2 && steps.len()==[4,12][slots] {
                slots+=1;
                let x=if mode==20{graph133::shadow133(&ctrl,key,&arms,steps.len())}
                else{graph133::purchase133(&mut ctrl,key,&arms,mode,steps.len(),&mut proof_keys)};
                acquisitions133.push(x);continue;
            }
            if (mode == 10 || (12..=14).contains(&mode)) && slots == 0 && steps.len() == 4 {""",
)
rep(
    """        if mode >= 10 {
            result["proof132"]""",
    """        if (10..=14).contains(&mode) {
            result["proof132"]""",
)
rep(
    """        result
    }
}
#[cfg(test)]""",
    """        if mode>=15 {
            let paid=acquisitions133.iter().map(|x|x["paid"].as_u64().unwrap()).sum::<u64>();
            let logical=acquisitions133.iter().map(|x|x["logical"].as_u64().unwrap()).sum::<u64>();
            assert!(paid<=logical&&logical<=16);
            result["proof133"]=serde_json::json!({"prune":prune133,"aliases":memory.as_ref().unwrap().aliases.len(),
              "acquisitions":acquisitions133,"paid":paid,"logical":logical});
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
    'filter(|&k|k<=14)else{return fail("contraction129 mode");};',
    'filter(|&k|k<=20)else{return fail("contraction129 mode");};',
)
rep(
    "Memory131::new132(contract.is_some_and(|k|k>=10))",
    "Memory131::new132(contract.is_some_and(|k|(10..=14).contains(&k)||k==16))",
)
p.write_text(s)
