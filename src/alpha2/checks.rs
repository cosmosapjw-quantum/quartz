use super::*;

#[test]
fn dominance_exhaustive() {
    let terms = [[-1, -1], [-1, 0], [-1, 1], [0, 0], [0, 1], [1, 1]];
    for n in 1..=5 {
        for mut i in 0..terms.len().pow(n) {
            let z: Vec<_> = (0..n)
                .map(|a| {
                    let [lo, hi] = terms[i % terms.len()];
                    i /= terms.len();
                    [a as i32, lo, hi]
                })
                .collect();
            assert_eq!(
                certified(&z),
                z.iter()
                    .position(|&[a, lo, _]| z.iter().all(|&[b, _, hi]| a == b || lo >= hi))
            );
        }
    }
}

#[test]
fn refutation_preserves_first_and_order() {
    let mut req = json!({"game":"gomoku7","moves":[0,17,4,3,10,25,16,22],"gq4":"veto","gq4_trace":true,
                       "chosen_idx":39,"visit_probs":[[39,0.4642857015132904],[18,0.4285714328289032],
                       [47,0.0357142873108387],[1,0.01785714365541935],[37,0.01785714365541935],
                       [14,0.01785714365541935],[7,0.01785714365541935]]});
    let parse = |x: &Value| {
        serde_json::from_str::<Value>(&replay(x.as_object().unwrap()).unwrap()).unwrap()
    };
    let q = parse(&req);
    assert_eq!(q["chosen_idx"], 8);
    assert_eq!(q["gq4"]["first"], 39);
    let probes = q["gq4"]["probes"].as_array().unwrap();
    assert_eq!(
        probes
            .iter()
            .map(|p| p[0].as_u64().unwrap())
            .collect::<Vec<_>>(),
        vec![39, 18, 47, 1, 7, 14, 37, 2, 5, 6, 8]
    );
    req["gq4_trace"] = json!(false);
    let quiet = parse(&req);
    assert_eq!(quiet["chosen_idx"], 8);
    assert!(quiet["gq4"].get("probes").is_none());
    req["gq4"] = json!("proof");
    assert_eq!(parse(&req)["chosen_idx"], 39);
}

#[test]
fn rejects_invalid_histories_and_policy() {
    for (k, v) in [
        ("chosen_idx", json!(49)),
        ("gq4", json!(true)),
        ("gq4_trace", json!(1)),
        ("game", json!("chess")),
        ("moves", json!([0, 0])),
        ("moves", json!([0, 7, 1, 8, 2, 16, 3])),
        ("moves", json!([64])),
        ("board", json!([])),
        ("visit_probs", json!([[0, 0.5], [0, 0.5]])),
        ("visit_probs", json!([[0, 0.9]])),
        ("visit_probs", json!([[88, 1.0]])),
    ] {
        let mut r = json!({"game":"gomoku7","moves":[],"gq4":"veto","chosen_idx":0,"visit_probs":[[0,1.0]]});
        r[k] = v;
        assert!(replay(r.as_object().unwrap()).is_err(), "{r}");
    }
}
#[test]
fn cached_position_agrees_with_solve() {
    let mut x = 11215u64;
    let mut passes = 0;
    for game in [
        "gomoku7",
        "hex5",
        "gravity_connect4",
        "othello6",
        "othello8",
    ] {
        for _ in 0..16 {
            let mut history = Vec::new();
            while let Ok((_, n, z)) = kernel::solve(game, &history) {
                let state = kernel::Position::replay(game, &history).unwrap();
                assert_eq!(state.table().unwrap(), (n, z.clone()));
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let a = z[x as usize % z.len()][0] as usize;
                if game == "othello8" && a == 64 || game == "othello6" && a == 36 {
                    passes += 1;
                }
                history.push(a);
                assert_eq!(
                    state.after(a).table(),
                    kernel::solve(game, &history).map(|(_, n, z)| (n, z))
                );
            }
        }
    }
    assert!(passes > 0);
}

#[test]
fn native_dispatch_skip_work_and_fail_closed() {
    use super::super::{handle_move_request_origin174, ServerProdRuntime174};
    let mut rt = ServerProdRuntime174::new();
    let mut send = |v: &Value| {
        let s = handle_move_request_origin174(
            &mut rt,
            v.as_object().unwrap(),
            &v.to_string(),
            Instant::now(),
            0,
        );
        serde_json::from_str::<Value>(&s).unwrap()
    };
    let mut v = json!({"cmd":"move","game":"gomoku7","moves":[0,7,1,8,2,16],"gq4":"veto","controller_mode":"quartz_prod","include_visit_probs":true,"require_evaluator":false,"virtual_clock_blocks":1});
    let r = send(&v);
    assert_eq!(r["gq4"]["skipped"], true);
    assert_eq!(r["chosen_idx"], 3);
    assert_eq!(r["next_is_terminal"], true);
    assert_eq!(r["sims_total"], 0);
    assert_eq!(r["gpu_blocks"], 0);
    assert_eq!(r["visit_probs"], json!([]));
    assert_eq!(r["root_value"], Value::Null);
    v["require_evaluator"] = json!(true);
    assert_eq!(send(&v)["error_code"], "evaluator_not_loaded");
    v["controller_mode"] = json!("baseline");
    assert_eq!(send(&v)["error_code"], "gq4_error");
    v["controller_mode"] = json!("quartz_prod");
    v["cmd"] = json!("search");
    assert_eq!(send(&v)["error_code"], "gq4_error");
}
