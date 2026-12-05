#![recursion_limit="256"]
#![allow(dead_code,unused_imports,unused_variables,unused_mut)]
#[path="source_snapshot/game.rs"] mod game;
#[path="source_snapshot/games/mod.rs"] mod games;
#[path="source_snapshot/simd_utils.rs"] mod simd_utils;
#[path="source_snapshot/mcts/mod.rs"] mod mcts;
use crate::game::GameState;
use crate::games::go::{Go,GoRuleset};
use serde_json::{json,Value};
use std::panic::{catch_unwind,AssertUnwindSafe};

fn identity(g:&Go)->Value {
    json!({"hash":format!("{:016x}",g.hash()),"tt_hash":format!("{:016x}",g.tt_hash()),
        "board":g.board_state_record(),"metadata":g.state151_metadata(),
        "player":g.current_player(),"legal":g.legal_moves(),"planes":g.encode_planes()})
}

fn replay(input:&Value,in_place:bool)->Go {
    let mut g=Go::new_with_rules(19,7.5,GoRuleset::Chinese);
    for (ply,action) in input["history"].as_array().unwrap().iter().enumerate() {
        let action=action.as_u64().unwrap() as u16;
        assert!(g.legal_moves().contains(&action),"retained prefix illegal at ply {}",ply);
        if in_place {let _=g.apply_move_in_place(action);} else {g=g.apply_move(action);}
    }
    assert_eq!(g.board_state_record(),serde_json::from_value::<Vec<i64>>(input["native_before_board"].clone()).unwrap());
    assert_eq!(format!("{:016x}",g.hash()),input["native_before_hash"].as_str().unwrap());
    assert_eq!(g.current_player(),1);
    g
}

fn observed_snapback(input:&Value,in_place:bool) {
    let mut g=replay(input,in_place);
    let before=identity(&g);
    assert!(g.is_legal(358),"observed two-stone snapback was falsely marked ko");
    assert!(g.legal_moves().contains(&358));
    assert!(g.idx_to_move(358).is_some());
    assert_eq!(g.state151_metadata()["ko_point"],Value::Null);
    let expected=serde_json::from_value::<Vec<i64>>(input["gnu_after_board"].clone()).unwrap();
    if in_place {
        let undo=g.apply_move_in_place(358);
        assert_eq!(g.board_state_record(),expected);
        assert_eq!(format!("{:016x}",g.hash()),"511b3bd4d42ba4e3");
        assert_eq!(g.current_player(),-1);
        assert_eq!(g.state151_metadata()["black_captures"],18);
        g.undo_move(undo);
        assert_eq!(identity(&g),before,"snapback undo must restore history, hash, legal set and feature planes");
    } else {
        let after=g.apply_move(358);
        assert_eq!(after.board_state_record(),expected);
        assert_eq!(format!("{:016x}",after.hash()),"511b3bd4d42ba4e3");
        assert_eq!(after.current_player(),-1);
        assert_eq!(after.state151_metadata()["black_captures"],18);
        assert_eq!(identity(&g),before,"pure move mutated its input");
    }
}

fn true_ko(rules:GoRuleset,in_place:bool) {
    // The existing native 9x9 singleton-ko fixture, reconstructed through its
    // public board constructor rather than privileged field modification.
    let mut board=vec![0u8;81];
    for p in [2usize,20,12] {board[p]=1;}
    for p in [9usize,1,19,11] {board[p]=2;}
    let mut g=Go::from_board_with_options(9,7.5,&board,1,rules,rules.scoring(),false,0,None,0,0);
    assert!(g.is_legal(10));
    let before=identity(&g);
    let mut check=|after:&Go| {
        assert_eq!(after.board_state_record()[11],0);
        assert_eq!(after.state151_metadata()["black_captures"],1);
        assert_eq!(after.state151_metadata()["ko_point"],11);
        assert!(!after.is_legal(11),"true singleton ko must remain forbidden");
        assert!(!after.legal_moves().contains(&11));
        // The actual Go adapter converts bounded indices; legality is separate.
        assert_eq!(after.idx_to_move(11),Some(11));
    };
    if in_place {
        let undo=g.apply_move_in_place(10);check(&g);
        g.undo_move(undo);assert_eq!(identity(&g),before);
    } else {
        let after=g.apply_move(10);check(&after);assert_eq!(identity(&g),before);
    }
}

fn prefix_path_parity(input:&Value) {
    let mut a=Go::new_with_rules(19,7.5,GoRuleset::Chinese);
    let mut b=a.clone();
    for action in input["history"].as_array().unwrap() {
        let m=action.as_u64().unwrap() as u16;
        a=a.apply_move(m);let _=b.apply_move_in_place(m);
        assert_eq!(identity(&a),identity(&b));
    }
}

fn run_case<F:FnOnce()>(rows:&mut Vec<Value>,name:&str,f:F) {
    let result=catch_unwind(AssertUnwindSafe(f));
    let error=result.err().map(|e| {
        if let Some(s)=e.downcast_ref::<&str>() {s.to_string()}
        else if let Some(s)=e.downcast_ref::<String>() {s.clone()}
        else {"non-string panic".to_string()}
    });
    rows.push(json!({"name":name,"passed":error.is_none(),"error":error}));
}

fn main() {
    let input:Value=serde_json::from_slice(&std::fs::read(std::env::args().nth(1).expect("input JSON path")).unwrap()).unwrap();
    let mut rows=Vec::new();
    run_case(&mut rows,"observed_snapback_pure",||observed_snapback(&input,false));
    run_case(&mut rows,"observed_snapback_in_place_undo",||observed_snapback(&input,true));
    run_case(&mut rows,"observed_258_prefix_path_parity",||prefix_path_parity(&input));
    for (name,rules) in [("Chinese",GoRuleset::Chinese),("Japanese",GoRuleset::Japanese),("Korean",GoRuleset::Korean)] {
        run_case(&mut rows,&format!("true_singleton_ko_pure_{}",name),||true_ko(rules,false));
        run_case(&mut rows,&format!("true_singleton_ko_in_place_undo_{}",name),||true_ko(rules,true));
    }
    let failed=rows.iter().filter(|r|r["passed"]==false).count();
    println!("{}",json!({"schema":"origin157_native_go_regression/v1","cases":rows,"failed":failed,
        "passed":9-failed,"total":9,"observed_history_plies":258,"new_games":0,"new_evaluator_calls":0}));
    if failed!=0 {std::process::exit(1);}
}
