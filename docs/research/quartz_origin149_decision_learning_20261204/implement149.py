from checkpoint149 import *


def rep(s, a, b, n=1):
    assert s.count(a) == n, (a[:140], s.count(a), n)
    return s.replace(a, b)


s = (ROOT / "src/mcts/hetero148.rs").read_text()
a = s.index("fn expansion_row<G:")
b = s.index("fn export145<G:", a)
old = s[a:b]
new = (
    old.replace("fn expansion_row<G:", "fn expansion_view<G:")
    .replace("r: &Expansion<G::Move>", "r: &ExpansionView<'_,G::Move>")
    .replace("let mut path = r.path.clone();", "let mut path=r.path.to_vec();")
)
s = (
    s[:a]
    + """struct ExpansionView<'a,M>{
 path:&'a[M],actor:i8,value:f32,policy:&'a[(M,f32)],debit:u64,iteration:u32,
}
fn expansion_row<G:GameState>(root:&G,h:&[G::Move],r:&Expansion<G::Move>,mem:&Memory<G::Move>,engine:&MctsEngine<G>)->Option<Value>{
 let view=ExpansionView{path:&r.path,actor:r.actor,value:r.value,policy:&r.policy,debit:r.debit,iteration:r.iteration};
 expansion_view(root,h,&view,mem,engine)
}
"""
    + new
    + s[b:]
)
a = s.index("fn export148<G:")
s = (
    s[:a]
    + """fn borrowed_row<G:GameState>(root:&G,h:&[G::Move],r:&CompactRow<G::Move>,raw:&[(G::Move,f32)],mem:&Memory<G::Move>,engine:&MctsEngine<G>)->Value{
 let mut path=h.to_vec();path.extend_from_slice(&r.suffix);
 let x=ExpansionView{path:&path,actor:r.actor,value:r.value,policy:&raw[r.span.clone()],debit:r.debit,iteration:r.iteration};
 expansion_view(root,h,&x,mem,engine).expect("validated borrowed row")
}
fn legacy_count(row:&Value)->usize{row["rows"].as_array().expect("legacy rows").len()}
"""
    + s[a:]
)
a = s.index("fn export148<G:")
b = s.index("fn search<G:", a)
new = s[a:b]
new = rep(
    new,
    "    c: &CompactCapture<G::Move>,\n",
    "    c: &CompactCapture<G::Move>,\n    borrowed:bool,\n    legacy:Option<usize>,\n",
)
new = rep(
    new,
    "        let x = compact_row(root, h, &rs[i], &c.raw, mem, engine);\n        let y = compact_row(root, h, &rs[k], &c.raw, mem, engine);",
    "        let materialize=if borrowed{borrowed_row::<G>}else{compact_row::<G>};\n        let x=materialize(root,h,&rs[i],&c.raw,mem,engine);\n        let y=materialize(root,h,&rs[k],&c.raw,mem,engine);",
)
new = rep(
    new,
    "    let old = interior144(root, h, engine, mem, facts);",
    "    let old=legacy.unwrap_or_else(||legacy_count(&interior144(root,h,engine,mem,facts)));",
)
new = rep(new, 'old["rows"].as_array().unwrap().len()', "old")
s = s[:a] + new + s[b:]
s = s.replace('"TL" | "CA"', '"TL" | "CA" | "BV" | "DV"')
s = rep(s, '"TL", "CA", "OS", "M0"', '"TL", "CA", "BV", "DV", "OS", "M0"')
s = rep(s, 'compact: if arm == "CA" {', 'compact: if matches!(arm,"CA"|"BV"|"DV") {')
s = rep(
    s,
    '        "CA" => Some(export148(s, h, &engine, mem, &events, &compact)),',
    """        "CA"=>Some(export148(s,h,&engine,mem,&events,&compact,false,None)),
        "BV"=>Some(export148(s,h,&engine,mem,&events,&compact,true,None)),
        "DV"=>Some(export148(s,h,&engine,mem,&events,&compact,true,Some(legacy_count(interior.as_ref().unwrap())))),""",
)
s = rep(
    s,
    'let capture_payload = if arm == "CA" {',
    'let capture_payload = if matches!(arm,"CA"|"BV"|"DV") {',
)
# Add exclusion to branch scan list which is formatted over lines.
s = rep(
    s,
    '                    | "CA"\n                    | "OS"',
    '                    | "CA"\n                    | "BV"\n                    | "DV"\n                    | "OS"',
    2,
)
s = (
    s.replace("1481000..1481064", "1491000..1491064")
    .replace("1482000..1482024", "1492000..1492024")
    .replace("1482500..1482524", "1492500..1492524")
    .replace("1483000..1483024", "1493000..1493024")
    .replace("1484000, 1484001", "1494000, 1494001")
    .replace("1485000..1485012", "1495000..1495012")
    .replace("1485000, 1485001", "1495000, 1495001")
    .replace("1486000, 1486001", "1496000, 1496001")
    .replace("1488000..1488004", "1498000..1498004")
    .replace("1488500..1488524", "1498500..1498596")
    .replace("1489000 +", "1499000 +")
    .replace("QUARTZ148_", "QUARTZ149_")
)
s = rep(
    s,
    '        let nply = if split == "arena_native" && name == "rapfi15" {',
    """        let nply = if split=="probe"{
            match name{"tictactoe"=>[3,4,5,6,7][ix%5],"hex5"=>[19,20,21][ix%3],"gravity_connect4"=>[28,30,32][ix%3],_=>plies(name,ix)}
        }else if split == "arena_native" && name == "rapfi15" {""",
)
s = rep(
    s,
    'assert!(["TL", "CA"].contains(&arm.as_str()));',
    'assert!(["CA","BV","DV"].contains(&arm.as_str()));',
)
s = rep(
    s,
    'for arm in ["OS", "OX", "LX", "TL", "CA", "M0"]',
    'for arm in ["OS","OX","LX","TL","CA","DV","M0"]',
)
s = rep(
    s,
    'let mut order = vec!["M0", "OS", "TL", "CA"];',
    'let mut order=vec!["OS","CA","BV","DV"];',
)
s = rep(
    s,
    '"legal":b["legal"],"PB":b,"PF":f',
    '"legal":b["legal"],"x":nn::features(&s),"player":s.current_player(),"n_actions":s.num_actions(),"PB":b,"PF":f',
)
s = s.replace(
    '"--hetero148 LANE SPLIT [MODEL_DIR]"', '"--hetero149 LANE SPLIT [MODEL_DIR]"'
).replace("fn hetero148_", "fn hetero149_")
i = s.index("    #[test]\n    fn hetero149_span")
s = (
    s[:i]
    + """    #[test]
    fn hetero149_legacy_count(){let q=json!({"rows":[{"a":1},{"a":2}],"examined":3});assert_eq!(legacy_count(&q),2);assert_eq!(legacy_count(&json!({"rows":[]})),0);}
    #[test]
    fn hetero149_borrowed_parity(){
     let ev:Arc<dyn Evaluator<TicTacToe>>=Arc::new(ShortRollout{max_depth:6,draw_value:0.,seed:Some(139)});
     let mut n=0;
     for h in [[4,0],[0,4],[1,4],[4,8]]{
      let s=TicTacToe::initial().apply_move(h[0]).apply_move(h[1]);
      let(_,ca)=search(&s,&h,&ev,&||{},"CA",256,149,&mut Memory::default());
      for a in ["BV","DV"]{
       let(_,t)=search(&s,&h,&ev,&||{},a,256,149,&mut Memory::default());
       for k in ["best_debug","counts","q_est","evals","visits","facts","bounds","expansion145","interior144","encoded_bytes"]{assert_eq!(ca[k],t[k],"{a}:{k}");}
       n+=t["expansion145"]["pairs"].as_array().unwrap().len();
      }
     }
     assert!(n>0);
    }
"""
    + s[i:]
)
(ROOT / "src/mcts/hetero149.rs").write_text(s)
p = ROOT / "src/main.rs"
s = subprocess.check_output(["git", "show", BASE + ":src/main.rs"], cwd=ROOT, text=True)
a = '    if args.get(1).is_some_and(|a|a=="--hetero148"){mcts::hetero148::cli(&args[2..]);return;}'
p.write_text(
    rep(
        s,
        a,
        a
        + '\n    if args.get(1).is_some_and(|a|a=="--hetero149"){mcts::hetero149::cli(&args[2..]);return;}',
    )
)
