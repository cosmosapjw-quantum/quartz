from checkpoint147 import *


def rep(s, a, b, n=1):
    assert s.count(a) == n, (a[:120], s.count(a), n)
    return s.replace(a, b)


s = (ROOT / "src/mcts/hetero146.rs").read_text()
i = s.index("struct Expansion<M>")
s = (
    s[:i]
    + """// Private token bound to the genuine selected scratch state and paid raw response.
#[derive(Clone,Copy)]
enum PolicyToken { Valid, Invalid }
fn policy_valid<M:Copy+Eq+Hash>(legal:&[M],value:f32,policy:&[(M,f32)])->bool{
 if !value.is_finite()||value.abs()>1.000001{return false}
 let raw=policy.iter().copied().collect::<HashMap<_,_>>();
 if raw.len()!=legal.len()||raw.len()!=policy.len()||!legal.iter().all(|m|raw.contains_key(m)){return false}
 let mut total=0f64;
 for m in legal{let v=raw[m];if !v.is_finite()||v<0.{return false}total+=f64::from(v);}
 total>0.
}
"""
    + s[i:]
)
s = rep(
    s,
    "    iteration: u32,\n}\nstruct Observer",
    "    iteration: u32,\n    token:Option<PolicyToken>,\n}\nstruct Observer",
)
s = rep(
    s,
    "    stream: bool,\n    capture:",
    "    stream: bool,\n    tokenized:bool,\n    capture:",
)
s = rep(
    s,
    "                        iteration: before,\n                    });",
    """                        iteration:before,
                        token:if o.tokenized{Some(if policy_valid(&scratch.state_mut().legal_moves(),evaluation.value,&evaluation.policy){PolicyToken::Valid}else{PolicyToken::Invalid})}else{None},
                    });""",
)
a = s.index("fn export146<G:")
b = s.index("fn search<G:", a)
new = s[a:b].replace("fn export146<G:", "fn export147<G:")
new = rep(
    new,
    """        let Some(visits) = validate146(root, h, r, engine) else {
            invalid += 1;
            continue;
        };
        labels[i] = mem.facts.get(r.path.as_slice()).copied();
        if labels[i].is_some() {
            exact_n += 1;
            zero += usize::from(visits == 0);""",
    """        match r.token.expect("tokenized capture"){
          PolicyToken::Invalid=>{invalid+=1;continue},
          PolicyToken::Valid=>{}
        }
        labels[i]=mem.facts.get(r.path.as_slice()).copied();
        if labels[i].is_some(){
            exact_n+=1;
            let mut node=Some(&*engine.root);
            for &m in &r.path[h.len()..]{node=hint::<G>(node,m);}
            let visits=node.filter(|n|n.is_expanded()).map_or(0,|n|n.read_edges().iter().map(|e|e.n.load(Ordering::Relaxed)).sum::<u32>());
            zero+=usize::from(visits==0);""",
)
s = s[:b] + new + s[b:]
s = s.replace('"OX" | "LX"', '"OX" | "LX" | "TL"')
s = rep(s, '"O", "OX", "LX", "OS", "M0"', '"O", "OX", "LX", "TL", "OS", "M0"')
s = rep(
    s,
    '                    stream: matches!(arm, "OS" | "OX" | "LX" | "TL"),',
    '                    stream:matches!(arm,"OS"|"OX"|"LX"|"TL"),\n                    tokenized:arm=="TL",',
)
s = rep(
    s,
    '        "LX" => Some(export146(s, h, &engine, mem, &events, &captures)),',
    '        "LX" => Some(export146(s,h,&engine,mem,&events,&captures)),\n        "TL" => Some(export147(s,h,&engine,mem,&events,&captures)),',
)
s = (
    s.replace("1461000..1461064", "1471000..1471064")
    .replace("1462000..1462024", "1472000..1472024")
    .replace("1462500..1462524", "1472500..1472524")
    .replace("1463000..1463024", "1473000..1473024")
    .replace("1464000, 1464001", "1474000, 1474001")
    .replace("1465000..1465012", "1475000..1475012")
    .replace("1465000, 1465001", "1475000, 1475001")
    .replace("1466000, 1466001", "1476000, 1476001")
    .replace("1469000 +", "1479000 +")
)
s = rep(
    s,
    '        "arena_small" => vec![1476000, 1476001],',
    '        "arena_small" => vec![1476000, 1476001],\n        "profile" => (1478000..1478004).collect(),',
)
s = rep(
    s,
    "        let (mut s, mut h, mut ids) = play(&initial, seed, nply);",
    """        let (mut s, mut h, mut ids) = play(&initial, seed, nply);
        if split=="profile"{
          let arm=std::env::var("QUARTZ147_PROFILE_ARM").unwrap();assert!(["LX","TL"].contains(&arm.as_str()));
          let(_,q)=timed(&s,&h,&eval,prepare,child,&arm,256,seed,&mut Memory::default());
          println!("{}",json!({"type":"profile","lane":name,"family":seed,"history":ids,"receipt":q}));continue;
        }""",
)
s = rep(
    s, 'for arm in ["OS", "OX", "LX", "M0"]', 'for arm in ["OS","OX","LX","TL","M0"]'
)
s = rep(
    s,
    'let mut order = vec!["M0", "OS", "OX", "LX"];',
    'let mut order = vec!["M0","OS","LX","TL"];',
)
s = rep(
    s,
    """                if split == "test" {
                    for (name, cap) in [("F12", 12), ("F32", 32)]""",
    """                if split=="test"{
                    let config=std::env::var("QUARTZ147_ALLOC").unwrap_or_else(|_|"B:B".into());
                    let (small,large)=config.split_once(':').expect("small:large");assert!(["B","A","AH"].contains(&small)&&["B","A","AH"].contains(&large));
                    let chosen=if s.legal_moves().len()<=32{small}else{large};
                    let x=timed(&s,&h,&eval,prepare,child,chosen,64,seed,&mut Memory::default()).1;
                    let d=x["evals"].as_u64().unwrap();
                    let cc=if chosen=="B"{"B".to_string()}else{format!("K:{d}")};
                    let y=timed(&s,&h,&eval,prepare,child,&cc,if chosen=="B"{64}else{512},seed,&mut Memory::default()).1;
                    extra.insert("AC".into(),x);extra.insert("CC".into(),y);
                    for (name, cap) in [("F12", 12), ("F32", 32)]""",
)
s = s.replace(
    '"--hetero146 LANE SPLIT [MODEL_DIR]"', '"--hetero147 LANE SPLIT [MODEL_DIR]"'
).replace("fn hetero146_", "fn hetero147_")
i = s.index("    #[test]\n    fn hetero147_lazy_order")
s = (
    s[:i]
    + """    #[test]
    fn hetero147_validation_token(){
     assert!(policy_valid(&[1,2],0.5,&[(2,0.3),(1,0.7)]));
     assert!(!policy_valid(&[1,2],0.5,&[(1,0.3),(1,0.7)]));
     assert!(!policy_valid(&[1,2],f32::NAN,&[(1,0.3),(2,0.7)]));
     assert!(!policy_valid(&[1,2],0.,&[(1,0.),(2,0.)]));
    }
    #[test]
    fn hetero147_token_parity(){
     let ev:Arc<dyn Evaluator<TicTacToe>>=Arc::new(ShortRollout{max_depth:6,draw_value:0.,seed:Some(139)});
     let mut n=0;
     for h in [[4,0],[0,4],[1,4],[4,8]]{
      let s=TicTacToe::initial().apply_move(h[0]).apply_move(h[1]);
      let(_,o)=search(&s,&h,&ev,&||{},"LX",256,147,&mut Memory::default());
      let(_,t)=search(&s,&h,&ev,&||{},"TL",256,147,&mut Memory::default());
      for k in ["best_debug","counts","q_est","evals","visits","facts","bounds","expansion145","interior144","encoded_bytes"]{assert_eq!(o[k],t[k],"{k}");}
      n+=t["expansion145"]["pairs"].as_array().unwrap().len();
     }
     assert!(n>0);
    }
"""
    + s[i:]
)
(ROOT / "src/mcts/hetero147.rs").write_text(s)
p = ROOT / "src/main.rs"
s = subprocess.check_output(["git", "show", BASE + ":src/main.rs"], cwd=ROOT, text=True)
a = '    if args.get(1).is_some_and(|a|a=="--hetero146"){mcts::hetero146::cli(&args[2..]);return;}'
p.write_text(
    rep(
        s,
        a,
        a
        + '\n    if args.get(1).is_some_and(|a|a=="--hetero147"){mcts::hetero147::cli(&args[2..]);return;}',
    )
)
