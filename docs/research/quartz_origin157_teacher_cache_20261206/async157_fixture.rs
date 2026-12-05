#[derive(Clone)]
struct OneActionState { depth: u64 }

impl GameState for OneActionState {
    type Move = usize;
    type Undo = u64;
    fn initial() -> Self { Self { depth: 0 } }
    fn current_player(&self) -> i8 { if self.depth % 2 == 0 { 1 } else { -1 } }
    fn legal_moves(&self) -> Vec<usize> { if self.is_terminal() { vec![] } else { vec![0] } }
    fn apply_move(&self, mv: usize) -> Self {
        assert_eq!(mv, 0); Self { depth: self.depth + 1 }
    }
    fn apply_move_in_place(&mut self, mv: usize) -> u64 {
        assert_eq!(mv, 0); let old = self.depth; self.depth += 1; old
    }
    fn undo_move(&mut self, undo: u64) { self.depth = undo; }
    fn is_terminal(&self) -> bool { self.depth >= 100 }
    fn outcome(&self) -> f32 { assert!(self.is_terminal()); 0.0 }
    fn hash(&self) -> u64 { self.depth + 1 }
    fn num_actions(&self) -> usize { 1 }
    fn move_to_idx(&self, mv: usize) -> usize { mv }
    fn idx_to_move(&self, idx: usize) -> Option<usize> {
        if idx == 0 && !self.is_terminal() { Some(0) } else { None }
    }
    fn encode_planes_into(&self, out: &mut Vec<f32>) {
        out.clear(); out.push(self.depth as f32);
    }
}

struct RootOnlyEvaluator;
impl crate::game::Evaluator<OneActionState> for RootOnlyEvaluator {
    fn evaluate(&self, state: &OneActionState) -> crate::game::EvalResult<usize> {
        assert_eq!(state.depth, 0, "Only root expansion is synchronous");
        state.uniform_eval(0.0)
    }
}

fn new_job<'a>(mode: crate::mcts::parallel::VlMode) -> AsyncBatchJob<'a, OneActionState> {
    let mut cfg = crate::mcts::MctsConfig::default();
    cfg.vl_mode = mode;
    cfg.root_forced_win = false;
    cfg.seed = Some(0);
    let engine = MctsEngine::new(OneActionState::initial(), std::sync::Arc::new(RootOnlyEvaluator), cfg);
    AsyncBatchJob { slot_idx: 0, model_tag: 0, engine, launched: 0, completed: 0,
        pending: Vec::new(), policy_halted: false }
}

fn observe(job: &AsyncBatchJob<'_, OneActionState>, credit: &GlobalInflightCredit) -> serde_json::Value {
    let mut nodes = Vec::new();
    let mut cursor = Some(job.engine.root);
    while let Some(node) = cursor {
        let edges = node.read_edges();
        assert!(edges.len() <= 1);
        let edge = edges.first().map(|edge| {
            let mut owned_visits = 0;
            let mut owned_value = 0.0f64;
            for pending in &job.pending {
                for step in &pending.selection.path {
                    if crate::mcts::node::ArenaRef::ptr_eq(&step.parent, &node) {
                        assert_eq!(step.edge_idx, 0);
                        owned_visits += step.applied_vl.0.max(0.0).round() as i32;
                        if step.applied_vl.1.abs() > 1e-9 {
                            owned_value += step.applied_vl.1 as f64;
                        }
                    }
                }
            }
            serde_json::json!({
                "child_hash": edge.child.hash,
                "virtual_visits": edge.virtual_losses.load(Ordering::Acquire),
                "owned_virtual_visits": owned_visits,
                "virtual_value": f64::from_bits(edge.virtual_value.load(Ordering::Acquire)),
                "owned_virtual_value": owned_value,
                "n": edge.n.load(Ordering::Acquire),
                "w_bits": edge.w.load(Ordering::Acquire),
                "m2_bits": edge.m2.load(Ordering::Acquire)
            })
        });
        nodes.push(serde_json::json!({
            "hash": node.hash, "expanded": node.is_expanded(),
            "n": node.n_total.load(Ordering::Acquire),
            "w_bits": node.w_total.load(Ordering::Acquire),
            "edge": edge
        }));
        cursor = edges.first().map(|edge| edge.child);
        assert!(nodes.len() <= 4, "bounded fixture depth");
    }
    serde_json::json!({
        "nodes": nodes, "pending": job.pending.len(),
        "pending_leaf_depths": job.pending.iter().map(|p| p.selection.leaf_state.depth).collect::<Vec<_>>(),
        "pending_path_lengths": job.pending.iter().map(|p| p.selection.path.len()).collect::<Vec<_>>(),
        "remaining_credit": credit.remaining.load(Ordering::Acquire),
        "credit_capacity": credit.capacity, "credit_peak": credit.peak(),
        "launched": job.launched, "completed": job.completed,
        "root_state_hash": job.engine.root_state().hash()
    })
}

fn assert_conserved(snapshot: &serde_json::Value) {
    assert_eq!(snapshot["remaining_credit"].as_u64().unwrap() + snapshot["pending"].as_u64().unwrap(),
        snapshot["credit_capacity"].as_u64().unwrap(), "physical credit conservation");
    assert_eq!(snapshot["root_state_hash"], 1, "search must preserve root state");
    for node in snapshot["nodes"].as_array().unwrap() {
        let edge = &node["edge"];
        if edge.is_null() { continue; }
        assert_eq!(edge["virtual_visits"], edge["owned_virtual_visits"],
            "reservation conservation at node {}", node["hash"]);
        let actual = edge["virtual_value"].as_f64().unwrap();
        let owned = edge["owned_virtual_value"].as_f64().unwrap();
        assert!((actual - owned).abs() <= 1e-12, "virtual value conservation: {actual} != {owned}");
    }
}

fn committed(snapshot: &serde_json::Value) -> serde_json::Value {
    serde_json::Value::Array(snapshot["nodes"].as_array().unwrap().iter().map(|node| {
        let edge = &node["edge"];
        serde_json::json!({"hash": node["hash"], "expanded": node["expanded"],
            "n": node["n"], "w_bits": node["w_bits"],
            "edge": if edge.is_null() { serde_json::Value::Null } else {
                serde_json::json!({"n": edge["n"], "w_bits": edge["w_bits"], "m2_bits": edge["m2_bits"]})
            }})
    }).collect())
}

fn run_case(mode: crate::mcts::parallel::VlMode, eval: &BatchStdioEval<usize>) -> serde_json::Value {
    let credit = GlobalInflightCredit::new(2);
    let mut job = new_job(mode);
    let mut counters = TickCounters { immediate_terminal: 0, immediate_tt_cap: 0 };
    let mut snapshots = Vec::new();
    assert!(process_job_tick(&mut job, 5, 3, &credit, eval, &None, &mut counters));
    let first = observe(&job, &credit);
    eprintln!("ASYNC157_OBSERVATION={}", first);
    assert_conserved(&first);
    assert_eq!(first["pending"], 2);
    assert_eq!(first["launched"], 2);
    assert_eq!(first["completed"], 0);
    assert_eq!(first["pending_leaf_depths"], serde_json::json!([1,1]));
    assert_eq!(first["nodes"][0]["n"], 0);
    assert_eq!(first["nodes"][0]["edge"]["n"], 0);
    assert_eq!(first["nodes"][0]["edge"]["w_bits"], 0);
    assert_eq!(first["nodes"][0]["edge"]["m2_bits"], 0);
    assert_eq!(first["nodes"][1]["expanded"], false);
    snapshots.push(first.clone());
    // Repeated denied preparation may not accumulate an orphan or fake a backup.
    for _ in 0..4 {
        assert!(!process_job_tick(&mut job, 5, 3, &credit, eval, &None, &mut counters));
        let current = observe(&job, &credit);
        assert_conserved(&current);
        assert_eq!(committed(&current), committed(&first));
        assert_eq!(current, first);
    }
    // Complete one admitted selection through the production engine API. This
    // deliberately supplies a finite result directly; broker replies stay zero.
    let AsyncBatchPending { selection, ticket, _permit: permit } = job.pending.swap_remove(0);
    assert_eq!(selection.leaf_state.depth, 1);
    job.engine.complete_iteration_async(selection, crate::game::EvalResult { policy: vec![(0, 1.0)], value: 0.25 });
    job.completed += 1;
    drop(ticket);
    drop(permit);
    let after_complete = observe(&job, &credit);
    assert_conserved(&after_complete);
    assert_eq!(after_complete["nodes"][0]["n"], 1);
    assert_eq!(after_complete["nodes"][0]["edge"]["n"], 1);
    assert_eq!(after_complete["nodes"][1]["expanded"], true);
    assert_eq!(after_complete["remaining_credit"], 1);
    snapshots.push(after_complete);
    // The next admitted and denied selections traverse a two-edge path.
    assert!(process_job_tick(&mut job, 5, 3, &credit, eval, &None, &mut counters));
    let deeper = observe(&job, &credit);
    assert_conserved(&deeper);
    assert_eq!(deeper["pending_leaf_depths"], serde_json::json!([1,2]));
    assert_eq!(deeper["pending_path_lengths"], serde_json::json!([1,2]));
    assert_eq!(deeper["launched"], 3);
    assert_eq!(deeper["completed"], 1);
    snapshots.push(deeper.clone());
    for _ in 0..4 {
        assert!(!process_job_tick(&mut job, 5, 3, &credit, eval, &None, &mut counters));
        let current = observe(&job, &credit);
        assert_conserved(&current);
        assert_eq!(current, deeper);
    }
    // Fixture-only teardown of admitted work. This is not a claim that normal
    // AsyncBatchJob drop cancels selections; only the denied-admission path is repaired.
    for pending in job.pending.drain(..) {
        for step in &pending.selection.path {
            step.parent.read_edges()[step.edge_idx].remove_vl(step.applied_vl.0, step.applied_vl.1);
        }
        drop(pending);
    }
    let cancelled = observe(&job, &credit);
    assert_conserved(&cancelled);
    assert_eq!(cancelled["pending"], 0);
    assert_eq!(cancelled["remaining_credit"], 2);
    assert_eq!(committed(&cancelled), committed(&deeper));
    assert_eq!(counters.immediate_terminal, 0);
    assert_eq!(counters.immediate_tt_cap, 0);
    snapshots.push(cancelled);
    serde_json::json!({"mode": format!("{mode:?}"), "snapshots": snapshots,
        "repeated_denial_checks": 8, "status": "pass"})
}

fn main() {
    std::panic::set_hook(Box::new(|info| {
        eprintln!("ASYNC157_ASSERTION_FAILURE: {info}");
        std::process::exit(101);
    }));
    let eval = BatchStdioEval::<usize>::new(1, crate::mcts::eval::BatchConfig {
        max_batch_size: 8, timeout_us: 1500,
    });
    let cases = [crate::mcts::parallel::VlMode::VvisitOnly,
                 crate::mcts::parallel::VlMode::Fixed,
                 crate::mcts::parallel::VlMode::Disabled]
        .into_iter().map(|mode| run_case(mode, &eval)).collect::<Vec<_>>();
    eprintln!("ASYNC157_RESULT={}", serde_json::json!({
        "schema": "origin157_native_async_regression/v1", "status": "pass_scoped",
        "cases": cases, "broker_reply_count": 0, "native_production_tick": true,
        "normal_broker_shutdown_tested": false, "general_job_drop_cancellation_tested": false
    }));
    // The real broker is deliberately blocked on the driver's silent open pipe.
    std::process::exit(0);
}
