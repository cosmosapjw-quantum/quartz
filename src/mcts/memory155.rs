//! Origin155: paid, read-only causal memory observations and native admission.
//! Search/evaluator reconstruction is the unchanged154/153 implementation.
use super::memory154::{Mode154, Request154};
use super::*;
use serde::Deserialize;

pub(crate) const FEATURE_SCHEMA155: &str = "quartz_memory_header155_v1";
const GATE_SCHEMA155: &str = "quartz_gate155_tanh12x8_v1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode155 {
    Fresh,
    Memory,
    Gate,
    Blind,
    Bypass,
    Acquire,
}
impl Mode155 {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        match s {
            "cpu_fresh155" => Some(Self::Fresh),
            "cpu_memory155" => Some(Self::Memory),
            "cpu_gate155" => Some(Self::Gate),
            "cpu_blind155" => Some(Self::Blind),
            "cpu_gate_bypass155" => Some(Self::Bypass),
            "cpu_gate_memory155" => Some(Self::Acquire),
            _ => None,
        }
    }
    fn paid(self) -> bool {
        !matches!(self, Self::Fresh | Self::Memory)
    }
    pub(crate) fn semantics(self) -> &'static str {
        match self {
            Self::Fresh => "cpu155_fresh_exact_history",
            Self::Memory => "cpu155_exact_demand_memory",
            Self::Gate => "cpu155_fused_causal_header_gate_exact_demand_memory",
            Self::Blind => "cpu155_paid_blind_resident_feature_gate",
            Self::Bypass => "cpu155_paid_header_gate_forced_fresh",
            Self::Acquire => "cpu155_paid_header_gate_forced_memory",
        }
    }
}

/// Request validation performs no model, gate, or resident access.
pub(crate) fn request155(v: &Value, mode: Mode155) -> Result<Request154, String> {
    if v.get("memory_admit").is_some() {
        return Err(
            "memory_admit is selected by the explicit155 arm, not supplied by client".into(),
        );
    }
    for key in [
        "plastic_state",
        "plastic_evaluator_state",
        "evaluator_fast_state",
        "fast_weights",
        "plastic_ctm_state",
        "evaluator_state",
    ] {
        if v.get(key).is_some() {
            return Err(format!("unsupported plastic evaluator state155: {key}"));
        }
    }
    let mut request = Request154::parse(v, Mode154::Fresh)?;
    request.memory_admit = mode == Mode155::Memory;
    Ok(request)
}

/// Stateless SmallNet payload validation before its assert-based legacy decoder.
pub(crate) fn validate_model155(bytes: &[u8], actions: usize) -> Result<(), String> {
    if bytes.len() < 20 || &bytes[..8] != b"QZ139MLP" {
        return Err("invalid QZ139MLP header155".into());
    }
    let number = |i| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap()) as usize;
    // Origin159: the hidden width is declared by the header; 32 remains the inherited value.
    let hidden = number(12);
    if number(8) != 256 || ![2usize, 4, 8, 16, 32, 64, 128].contains(&hidden) || number(16) != actions || actions == 0 {
        return Err("model architecture/action dimension mismatch155".into());
    }
    // 256*h + h (hidden) + actions*h + actions (policy) + h + 1 (value); 8257 + 33*actions at h=32.
    let parameter_count = actions
        .checked_mul(hidden + 1)
        .and_then(|x| x.checked_add(258 * hidden + 1))
        .ok_or("model dimension overflow155")?;
    let expected = parameter_count
        .checked_mul(4)
        .and_then(|x| x.checked_add(20))
        .ok_or("model length overflow155")?;
    if bytes.len() != expected {
        return Err("model payload length mismatch155".into());
    }
    if bytes[20..]
        .chunks_exact(4)
        .any(|x| !f32::from_le_bytes(x.try_into().unwrap()).is_finite())
    {
        return Err("nonfinite model parameter155".into());
    }
    Ok(())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Gate155 {
    schema: String,
    feature_schema: String,
    input_dimension: usize,
    hidden_dimension: usize,
    trainable_parameters: usize,
    w1: [[f64; 12]; 8],
    b1: [f64; 8],
    w2: [f64; 8],
    b2: f64,
    output_units: String,
    routing_threshold_ms: f64,
    revival_period: u64,
    revival_phase: u64,
    #[serde(default)]
    metadata: Option<serde_json::Map<String, Value>>,
}
impl Gate155 {
    pub(super) fn parse(bytes: &[u8]) -> Result<Self, String> {
        let gate: Self = serde_json::from_slice(bytes).map_err(|e| format!("gate JSON155: {e}"))?;
        if gate.schema != GATE_SCHEMA155
            || gate.feature_schema != FEATURE_SCHEMA155
            || gate.input_dimension != 12
            || gate.hidden_dimension != 8
            || gate.trainable_parameters != 113
            || gate.output_units != "milliseconds"
            || gate.routing_threshold_ms != 0.0
            || gate.revival_period != 16
            || gate.revival_phase != 0
        {
            return Err("gate schema/units/shape/revival contract mismatch155".into());
        }
        if !gate
            .w1
            .iter()
            .flatten()
            .chain(gate.b1.iter())
            .chain(gate.w2.iter())
            .chain(std::iter::once(&gate.b2))
            .all(|x| x.is_finite())
        {
            return Err("nonfinite gate parameter155".into());
        }
        // Metadata is provenance only; it never participates in inference.
        let _ = &gate.metadata;
        Ok(gate)
    }
    pub(super) fn predict(&self, features: &[f64; 12]) -> Result<f64, String> {
        if !features
            .iter()
            .all(|x| x.is_finite() && (-16.0..=16.0).contains(x))
        {
            return Err("nonfinite or out-of-contract gate feature155".into());
        }
        let mut prediction = self.b2;
        for row in 0..8 {
            let mut activation = self.b1[row];
            for (weight, input) in self.w1[row].iter().zip(features) {
                activation += weight * input;
            }
            if !activation.is_finite() {
                return Err("gate hidden accumulation overflow155".into());
            }
            prediction += self.w2[row] * activation.tanh();
        }
        if !prediction.is_finite() {
            return Err("gate output accumulation overflow155".into());
        }
        Ok(prediction)
    }
}

/// Only borrowed metadata is inspected. No identity interning, payload cloning,
/// evaluator call, LRU/tier mutation or quadratic prefix-link work occurs here.
pub(super) fn header155<G: GameState>(
    state: &G,
    history: &[G::Move],
    bytes: &[u8],
    origin: &[u8],
    memory: &Memory153<G::Move>,
    request: Request154,
) -> Result<(Value, [f64; 12]), String> {
    let store = memory.store.lock();
    let mut seen_origins = HashSet::new();
    let mut seen_epochs = HashSet::new();
    let mut origins = HashSet::new();
    let mut epochs = HashSet::new();
    for record in &store.records {
        if seen_origins.insert(record.origin.id) && record.origin.bytes.as_ref() == origin {
            origins.insert(record.origin.id);
        }
        if seen_epochs.insert(record.epoch.id)
            && record.epoch.encoder == state.eval_encoder_revision()
            && record.epoch.actions == state.num_actions()
            && record.epoch.bytes.as_ref() == bytes
        {
            epochs.insert(record.epoch.id);
        }
    }
    let mut matching = 0usize;
    let mut eligible = 0usize;
    let mut eligible_bytes = 0usize;
    let mut root = false;
    let mut root_cpu = 0u64;
    let mut fast = 0.0;
    let mut slow = 0.0;
    for record in &store.records {
        if !origins.contains(&record.origin.id) || !epochs.contains(&record.epoch.id) {
            continue;
        }
        matching += 1;
        if !record.history.starts_with(history) {
            continue;
        }
        eligible += 1;
        eligible_bytes += record.heap_bytes();
        fast += record.fast;
        slow += record.slow;
        if record.history == history && record.player == state.current_player() {
            root = true;
            root_cpu = record.eval.cpu;
        }
    }
    let mean_fast = fast / eligible.max(1) as f64;
    let mean_slow = slow / eligible.max(1) as f64;
    let raw = json!({
        "n_actions":state.num_actions(),"logical_limit":request.logical_limit,
        "physical_cap":request.physical_cap,"cpu_budget_ns":request.cpu_budget_ns,
        "root_key_candidate":root,"eligible_prefix_records":eligible,
        "eligible_payload_bytes":eligible_bytes,"current_origin_epoch_records":matching,
        "resident_records":store.records.len(),"restore_limit":store.limits.restore_limit,
        "max_store_bytes":store.limits.max_store_bytes,
        "max_expanded_records":store.limits.max_expanded_records,
        "historical_root_forward_cpu_ns":root_cpu,
        "mean_eligible_fast_ns":mean_fast,"mean_eligible_slow_ns":mean_slow,
        "distinct_origins_checked":seen_origins.len(),"distinct_epochs_checked":seen_epochs.len(),
        "candidate_authorizes_cache_hit":false,"resident_mutation":false,
        "evaluator_calls":0,"sample_time":"before_initialize153_and_selected_search"
    });
    let mut features = [
        (state.num_actions() as f64).log2() / 12.0,
        f64::from(request.logical_limit).log2() / 13.0,
        f64::from(request.physical_cap).log2() / 12.0,
        (request.cpu_budget_ns as f64 / 1e6).ln_1p() / 20.0,
        if root { 1.0 } else { 0.0 },
        eligible as f64 / store.limits.restore_limit.max(1) as f64,
        eligible_bytes as f64 / store.limits.max_store_bytes.max(1) as f64,
        matching as f64 / store.records.len().max(1) as f64,
        store.records.len() as f64 / store.limits.max_expanded_records.max(1) as f64,
        (root_cpu as f64 / 1000.0).ln_1p() / 16.0,
        mean_fast / 1e6,
        mean_slow / 1e6,
    ];
    if !features.iter().all(|x| x.is_finite()) {
        return Err("nonfinite causal header155".into());
    }
    for value in &mut features {
        *value = value.clamp(-16.0, 16.0);
    }
    Ok((raw, features))
}

pub(crate) fn empty_receipt155(mode: Mode155, index: u64, next: u64, terminal: bool) -> Value {
    let admission = if terminal {
        None
    } else {
        Some(mode == Mode155::Memory)
    };
    json!({
        "feature_schema":FEATURE_SCHEMA155,"raw_header":null,
        "feature_vector_before_blinding":null,"feature_vector_used":null,
        "header_cpu_ns":0,"gate_artifact_load_cpu_ns":0,"gate_inference_cpu_ns":0,
        "learned_score_ms":null,"controller_query_index":index,"controller_next_query_index":next,
        "controller_applicable":false,"learned_memory_admit":null,
        "revival_due":index%16==0,"revival_selected":false,
        "revival_period":16,"revival_phase":0,"routing_override":if terminal{"terminal"}else{"bare_arm"},
        "memory_admit":admission,"gate_artifact_digest":null,"gate_artifact_digest_kind":null,
        "gate_artifact_bytes":0,"evaluator_identity_scope":"complete_model_bytes_encoder_actions_and_origin_typed_history",
        "terminal_has_no_admission":terminal,"diagnostic_timers_nested_not_additive":true,
        "original_clock_start_retained":true
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decide155<G: GameState>(
    mode: Mode155,
    state: &G,
    history: &[G::Move],
    bytes: &[u8],
    origin: &[u8],
    memory: &Memory153<G::Move>,
    request: Request154,
    v: &Value,
    index: u64,
    next: u64,
) -> Result<(bool, Value), String> {
    let mut receipt = empty_receipt155(mode, index, next, false);
    if !mode.paid() {
        return Ok((mode == Mode155::Memory, receipt));
    }
    let load_started = cpu_ns();
    let path = v
        .get("gate_path")
        .and_then(Value::as_str)
        .ok_or("gate_path required for active paid155 arm")?;
    let gate_bytes = std::fs::read(path).map_err(|e| format!("gate read155: {e}"))?;
    let gate = Gate155::parse(&gate_bytes)?;
    let gate_digest = super::super::digest(&gate_bytes);
    let load_cpu = cpu_ns() - load_started;
    let header_started = cpu_ns();
    let (header, original_features) = header155(state, history, bytes, origin, memory, request)?;
    let mut features = original_features;
    if mode == Mode155::Blind {
        features[4..].fill(0.0);
    }
    let header_cpu = cpu_ns() - header_started;
    let inference_started = cpu_ns();
    let score = gate.predict(&features)?;
    let learned = score > 0.0;
    let due = index % gate.revival_period == gate.revival_phase;
    let selected = matches!(mode, Mode155::Gate | Mode155::Blind) && due && !learned;
    let (admit, override_kind) = match mode {
        Mode155::Bypass => (false, "forced_fresh"),
        Mode155::Acquire => (true, "forced_memory"),
        Mode155::Gate | Mode155::Blind => (learned || due, "none"),
        _ => unreachable!(),
    };
    let inference_cpu = cpu_ns() - inference_started;
    receipt["raw_header"] = header;
    receipt["feature_vector_before_blinding"] = json!(original_features);
    receipt["feature_vector_used"] = json!(features);
    receipt["header_cpu_ns"] = json!(header_cpu);
    receipt["gate_artifact_load_cpu_ns"] = json!(load_cpu);
    receipt["gate_inference_cpu_ns"] = json!(inference_cpu);
    receipt["learned_score_ms"] = json!(score);
    receipt["learned_memory_admit"] = json!(learned);
    receipt["revival_due"] = json!(due);
    receipt["revival_selected"] = json!(selected);
    receipt["routing_override"] = json!(override_kind);
    receipt["memory_admit"] = json!(admit);
    receipt["controller_applicable"] = json!(true);
    receipt["gate_artifact_digest"] = json!(gate_digest);
    receipt["gate_artifact_digest_kind"] = json!("fnv1a64_noncryptographic_bytes_index");
    receipt["gate_artifact_bytes"] = json!(gate_bytes.len());
    Ok((admit, receipt))
}

#[cfg(test)]
mod tests155 {
    use super::*;
    use crate::games::TicTacToe;

    fn fixture() -> Value {
        json!({"schema":GATE_SCHEMA155,"feature_schema":FEATURE_SCHEMA155,
            "input_dimension":12,"hidden_dimension":8,"trainable_parameters":113,
            "w1":vec![vec![0.0;12];8],"b1":vec![0.0;8],"w2":vec![0.0;8],"b2":0.0,
            "output_units":"milliseconds","routing_threshold_ms":0.0,
            "revival_period":16,"revival_phase":0,"metadata":{"fixture":true}})
    }
    fn req() -> Request154 {
        Request154 {
            physical_cap: 4096,
            logical_limit: 16,
            cpu_budget_ns: 1_000_000_000_000,
            memory_admit: true,
            include_root_action_scores: true,
        }
    }
    struct Constant155;
    impl<G: GameState> Evaluator<G> for Constant155 {
        fn evaluate(&self, s: &G) -> EvalResult<G::Move> {
            EvalResult::uniform(&s.legal_moves(), 0.25)
        }
    }
    fn query(
        state: &TicTacToe,
        memory: &mut Memory153<usize>,
        request: Request154,
    ) -> memory154::Search154<usize> {
        memory154::search154(
            state,
            &[],
            Arc::new(Constant155),
            Arc::from(b"model155".as_slice()),
            Arc::from(b"origin155".as_slice()),
            155,
            request,
            memory,
            cpu_ns(),
        )
        .unwrap()
    }
    fn snapshot(memory: &Memory153<usize>) -> Value {
        let store = memory.store.lock();
        json!({"clock":store.clock,"next_record":store.next_record,"next_origin":store.next_origin,
            "next_epoch":store.next_epoch,"capacity":store.records.capacity(),"charged":store.charged(),
            "limits":[store.limits.max_expanded_records,store.limits.max_store_bytes,
                store.limits.stm_records,store.limits.ltm_records,store.limits.capture_limit,store.limits.restore_limit],
            "records":store.records.iter().map(|r|json!({"id":r.id,"origin_id":r.origin.id,
                "origin":r.origin.bytes.as_ref(),"epoch_id":r.epoch.id,"model":r.epoch.bytes.as_ref(),
                "encoder":r.epoch.encoder,"actions":r.epoch.actions,"history":r.history,
                "history_capacity":r.history.capacity(),"player":r.player,"generation":r.source_generation,
                "last":r.last,"last_use":r.last_use,"uses":r.uses,"tier":r.tier,"fast":r.fast.to_bits(),
                "slow":r.slow.to_bits(),"parent":r.parent_record,"value":r.eval.value.to_bits(),
                "cpu":r.eval.cpu,"policy_capacity":r.eval.policy.capacity(),
                "policy":r.eval.policy.iter().map(|(m,p)|(*m,p.to_bits())).collect::<Vec<_>>()
            })).collect::<Vec<_>>()})
    }
    #[test]
    fn memory155_gate_contract_rejects_shape_schema_units_nonfinite_and_unknown_parameters() {
        let valid = fixture();
        let gate = Gate155::parse(&serde_json::to_vec(&valid).unwrap()).unwrap();
        assert_eq!(gate.predict(&[0.0; 12]).unwrap(), 0.0);
        for (key, value) in [
            ("schema", json!("other")),
            ("feature_schema", json!("other")),
            ("input_dimension", json!(13)),
            ("hidden_dimension", json!(9)),
            ("trainable_parameters", json!(112)),
            ("output_units", json!("nanoseconds")),
            ("routing_threshold_ms", json!(1.0)),
            ("revival_period", json!(0)),
            ("revival_phase", json!(1)),
            ("b1", json!(vec![0.0; 7])),
            ("b2", Value::Null),
            ("unknown_weight", json!(1)),
        ] {
            let mut invalid = valid.clone();
            invalid[key] = value;
            assert!(
                Gate155::parse(&serde_json::to_vec(&invalid).unwrap()).is_err(),
                "{key}"
            );
        }
        let mut absent = valid.clone();
        absent.as_object_mut().unwrap().remove("w1");
        assert!(Gate155::parse(&serde_json::to_vec(&absent).unwrap()).is_err());
        let mut inputs = [0.0; 12];
        inputs[0] = f64::NAN;
        assert!(gate.predict(&inputs).is_err());
        inputs[0] = 17.0;
        assert!(gate.predict(&inputs).is_err());
        let mut huge = valid;
        huge["w1"][0][0] = json!(f64::MAX);
        let gate = Gate155::parse(&serde_json::to_vec(&huge).unwrap()).unwrap();
        inputs[0] = 16.0;
        assert!(gate.predict(&inputs).is_err());
    }
    #[test]
    fn memory155_gate_signed_score_matches_known_affine_tanh_calculation() {
        let mut data = fixture();
        data["w1"][0][0] = json!(0.75);
        data["b1"][0] = json!(-0.5);
        data["w2"][0] = json!(2.0);
        data["b2"] = json!(-0.125);
        let gate = Gate155::parse(&serde_json::to_vec(&data).unwrap()).unwrap();
        let mut input = [0.0; 12];
        input[0] = 2.0;
        assert_eq!(gate.predict(&input).unwrap(), 2.0 * 1.0f64.tanh() - 0.125);
    }
    #[test]
    fn memory155_header_is_deeply_readonly_and_sensitive_to_actual_identity_and_prefix() {
        let state = TicTacToe::initial();
        let mut memory = Memory153::new(Limits::default());
        let empty = header155(&state, &[], b"model155", b"origin155", &memory, req()).unwrap();
        assert_eq!(empty.0["root_key_candidate"], false);
        assert_eq!(empty.0["resident_records"], 0);
        let search = query(&state, &mut memory, req());
        let before = snapshot(&memory);
        let a = header155(&state, &[], b"model155", b"origin155", &memory, req()).unwrap();
        let b = header155(&state, &[], b"model155", b"origin155", &memory, req()).unwrap();
        assert_eq!(a, b);
        assert_eq!(before, snapshot(&memory));
        assert_eq!(a.0["root_key_candidate"], true);
        assert!(a.0["eligible_prefix_records"].as_u64().unwrap() > 0);
        assert_eq!(a.1[4], 1.0);
        for (model, origin) in [
            (b"model155-new".as_slice(), b"origin155".as_slice()),
            (b"model155".as_slice(), b"origin155-new".as_slice()),
        ] {
            let q = header155(&state, &[], model, origin, &memory, req()).unwrap();
            assert_eq!(q.0["eligible_prefix_records"], 0);
            assert_eq!(q.0["root_key_candidate"], false);
        }
        let mv = search.common.chosen.unwrap();
        let child = state.apply_move(mv);
        let prefix = header155(&child, &[mv], b"model155", b"origin155", &memory, req()).unwrap();
        assert!(
            prefix.0["eligible_prefix_records"].as_u64().unwrap()
                < a.0["eligible_prefix_records"].as_u64().unwrap()
        );
        assert_eq!(before, snapshot(&memory));
        let gate_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(gate_file.path(), serde_json::to_vec(&fixture()).unwrap()).unwrap();
        let v = json!({"gate_path":gate_file.path()});
        let (admit, receipt) = decide155(
            Mode155::Bypass,
            &state,
            &[],
            b"model155",
            b"origin155",
            &memory,
            req(),
            &v,
            0,
            1,
        )
        .unwrap();
        assert!(!admit);
        assert_eq!(receipt["revival_due"], true);
        assert_eq!(receipt["revival_selected"], false);
        assert_eq!(before, snapshot(&memory));
        let mut bypass = req();
        bypass.memory_admit = admit;
        let off = query(&state, &mut memory, bypass);
        assert_eq!(before, snapshot(&memory));
        assert_eq!(off.common.memory["lookup_requests"], 0);
        let on = query(&state, &mut memory, req());
        assert_eq!(on.common.root_evaluator_calls, 0);
    }
    #[test]
    fn memory155_request_and_model_validation_do_not_accept_implicit_overrides() {
        let v = json!({"iters":16,"logical_limit":32,"cpu_budget_ns":1000});
        for mode in [
            Mode155::Fresh,
            Mode155::Memory,
            Mode155::Gate,
            Mode155::Blind,
            Mode155::Bypass,
            Mode155::Acquire,
        ] {
            assert!(request155(&v, mode).is_ok());
            let mut invalid = v.clone();
            invalid["memory_admit"] = json!(false);
            assert!(request155(&invalid, mode).is_err());
            invalid = v.clone();
            invalid["plastic_evaluator_state"] = json!({});
            assert!(request155(&invalid, mode).is_err());
            invalid = v.clone();
            invalid["cpu_budget_ns"] = json!(0);
            assert!(request155(&invalid, mode).is_err());
        }
        let mut bytes = b"QZ139MLP".to_vec();
        for n in [256u32, 32, 9] {
            bytes.extend(n.to_le_bytes());
        }
        bytes.resize(20 + 4 * (8257 + 33 * 9), 0);
        assert!(validate_model155(&bytes, 9).is_ok());
        assert!(validate_model155(&bytes, 10).is_err());
        bytes[20..24].copy_from_slice(&f32::INFINITY.to_le_bytes());
        assert!(validate_model155(&bytes, 9).is_err());
        bytes.truncate(19);
        assert!(validate_model155(&bytes, 9).is_err());
    }
}
