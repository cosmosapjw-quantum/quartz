//! Origin156: immutable gate snapshots and causal controller-only coactivation.
//! Evaluator arithmetic and the154/153 search/reconstruction path are unchanged.
use super::memory154::Request154;
use super::memory155::{self, Gate155, Mode155};
use super::*;
use serde::Deserialize;

pub(crate) const GATE_SCHEMA156: &str = "quartz_gate156_paircorr14x7_v1";
pub(crate) const FEATURE_SCHEMA156: &str = "quartz_memory_header156_paircorr_v1";
const PAIRS: [[usize; 2]; 2] = [[4, 5], [7, 9]];
const DECAYS: [f64; 2] = [0.5, 0.9];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode156 { Fresh, Memory, Gate, Bypass, Acquire, Trace, TraceBlind, TraceBypass, TraceAcquire }
impl Mode156 {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        match s {
            "cpu_fresh156" => Some(Self::Fresh), "cpu_memory156" => Some(Self::Memory),
            "cpu_gate156" => Some(Self::Gate), "cpu_gate_bypass156" => Some(Self::Bypass),
            "cpu_gate_memory156" => Some(Self::Acquire), "cpu_trace156" => Some(Self::Trace),
            "cpu_trace_blind156" => Some(Self::TraceBlind),
            "cpu_trace_bypass156" => Some(Self::TraceBypass),
            "cpu_trace_memory156" => Some(Self::TraceAcquire), _ => None,
        }
    }
    pub(crate) fn paid(self) -> bool { !matches!(self, Self::Fresh | Self::Memory) }
    pub(crate) fn trace(self) -> bool { matches!(self, Self::Trace | Self::TraceBlind | Self::TraceBypass | Self::TraceAcquire) }
    pub(crate) fn semantics(self) -> &'static str {
        match self {
            Self::Fresh => "cpu156_bound_fresh_exact_history",
            Self::Memory => "cpu156_bound_exact_demand_memory",
            Self::Gate => "cpu156_bound_static155_causal_gate",
            Self::Bypass => "cpu156_paid_static_gate_forced_fresh",
            Self::Acquire => "cpu156_paid_static_gate_forced_memory",
            Self::Trace => "cpu156_bound_causal_pair_coactivation_gate",
            Self::TraceBlind => "cpu156_paid_pair_trace_blind_gate",
            Self::TraceBypass => "cpu156_paid_pair_trace_gate_forced_fresh",
            Self::TraceAcquire => "cpu156_paid_pair_trace_gate_forced_memory",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Scope156 { Model, Gate, ModelGate }
impl Scope156 {
    pub(crate) fn parse(value: &Value) -> Result<Self, String> {
        match value.as_str() {
            Some("model") => Ok(Self::Model), Some("gate") => Ok(Self::Gate),
            Some("model_gate") => Ok(Self::ModelGate), _ => Err("invalid binding scope156".into()),
        }
    }
    pub(crate) fn name(self) -> &'static str { match self { Self::Model => "model", Self::Gate => "gate", Self::ModelGate => "model_gate" } }
    pub(crate) fn model(self) -> bool { self != Self::Gate }
    pub(crate) fn gate(self) -> bool { self != Self::Model }
}

pub(crate) fn request156(v: &Value, mode: Mode156) -> Result<Request154, String> {
    for key in ["trace", "trace_state", "trace_before", "trace_event_index", "controller_state"] {
        if v.get(key).is_some() { return Err(format!("client controller override forbidden156: {key}")); }
    }
    let mut request = memory155::request155(v, if mode == Mode156::Memory { Mode155::Memory } else { Mode155::Fresh })?;
    request.memory_admit = mode == Mode156::Memory;
    Ok(request)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TraceGate156 {
    schema: String, feature_schema: String, base_feature_schema: String,
    input_dimension: usize, hidden_dimension: usize, trainable_parameters: usize,
    w1: [[f64; 14]; 7], b1: [f64; 7], w2: [f64; 7], b2: f64,
    output_units: String, routing_threshold_ms: f64, revival_period: u64, revival_phase: u64,
    trace_pairs: [[usize; 2]; 2], trace_decays: [f64; 2], trace_normalization: String,
    trace_update_clock: String, trace_input_lag: u64,
    #[serde(default)] metadata: Option<serde_json::Map<String, Value>>,
}
impl TraceGate156 {
    fn parse(bytes: &[u8]) -> Result<Self, String> {
        let gate: Self = serde_json::from_slice(bytes).map_err(|e| format!("trace gate JSON156: {e}"))?;
        if gate.schema != GATE_SCHEMA156 || gate.feature_schema != FEATURE_SCHEMA156
            || gate.base_feature_schema != memory155::FEATURE_SCHEMA155
            || gate.input_dimension != 14 || gate.hidden_dimension != 7 || gate.trainable_parameters != 113
            || gate.output_units != "milliseconds" || gate.routing_threshold_ms != 0.0
            || gate.revival_period != 16 || gate.revival_phase != 0
            || gate.trace_pairs != PAIRS || gate.trace_decays != DECAYS
            || gate.trace_normalization != "softsign_x_over_1_plus_abs_x"
            || gate.trace_update_clock != "successful_active_trace_query" || gate.trace_input_lag != 1 {
            return Err("trace schema/units/shape/recurrence/revival mismatch156".into());
        }
        if !gate.w1.iter().flatten().chain(gate.b1.iter()).chain(gate.w2.iter())
            .chain(std::iter::once(&gate.b2)).all(|v| v.is_finite()) {
            return Err("nonfinite trace gate parameter156".into());
        }
        let _ = &gate.metadata;
        Ok(gate)
    }
    fn predict(&self, features: &[f64; 14]) -> Result<f64, String> {
        if !features.iter().enumerate().all(|(i, x)| x.is_finite() && x.abs() <= if i < 12 { 16.0 } else { 1.0 }) {
            return Err("nonfinite or out-of-contract trace feature156".into());
        }
        let mut prediction = self.b2;
        for row in 0..7 {
            let mut activation = self.b1[row];
            for (weight, input) in self.w1[row].iter().zip(features) { activation += weight * input; }
            if !activation.is_finite() { return Err("trace gate hidden accumulation overflow156".into()); }
            prediction += self.w2[row] * activation.tanh();
        }
        if !prediction.is_finite() { return Err("trace gate output accumulation overflow156".into()); }
        Ok(prediction)
    }
}

enum ParsedGate156 { Static(Gate155), Trace(TraceGate156) }
pub(crate) struct GateArtifact156 {
    pub(crate) bytes: Arc<[u8]>, pub(crate) digest: String, pub(crate) source_path: String,
    parsed: ParsedGate156,
}
impl GateArtifact156 {
    pub(crate) fn read(path: &str, static_only: bool) -> Result<Self, String> {
        let bytes: Arc<[u8]> = std::fs::read(path).map_err(|e| format!("gate read156: {e}"))?.into();
        Self::from_bytes(bytes, path.to_owned(), static_only)
    }
    fn from_bytes(bytes: Arc<[u8]>, source_path: String, static_only: bool) -> Result<Self, String> {
        let parsed = if static_only { ParsedGate156::Static(Gate155::parse(&bytes)?) } else {
            let tag: Value = serde_json::from_slice(&bytes).map_err(|e| format!("gate tag JSON156: {e}"))?;
            match tag["schema"].as_str() {
                Some("quartz_gate155_tanh12x8_v1") => ParsedGate156::Static(Gate155::parse(&bytes)?),
                Some(GATE_SCHEMA156) => ParsedGate156::Trace(TraceGate156::parse(&bytes)?),
                _ => return Err("unsupported gate artifact schema156".into()),
            }
        };
        let digest = super::super::digest(&bytes);
        Ok(Self { bytes, digest, source_path, parsed })
    }
    pub(crate) fn trace(&self) -> bool { matches!(self.parsed, ParsedGate156::Trace(_)) }
    pub(crate) fn schema(&self) -> &'static str { if self.trace() { GATE_SCHEMA156 } else { "quartz_gate155_tanh12x8_v1" } }
    pub(crate) fn feature_schema(&self) -> &'static str { if self.trace() { FEATURE_SCHEMA156 } else { memory155::FEATURE_SCHEMA155 } }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct TraceState156 { pub(crate) value: [f64; 2], pub(crate) event_index: u64 }
impl TraceState156 {
    fn propose(self, features: &[f64; 12]) -> Result<Self, String> {
        let event_index = self.event_index.checked_add(1).ok_or("trace event index overflow156")?;
        if !features.iter().all(|x| x.is_finite() && x.abs() <= 16.0)
            || !self.value.iter().all(|x| x.is_finite() && x.abs() <= 1.0) {
            return Err("trace state or header outside bounded contract156".into());
        }
        let mut value = [0.0; 2];
        for k in 0..2 {
            let a = features[PAIRS[k][0]]; let b = features[PAIRS[k][1]];
            let za = a / (1.0 + a.abs()); let zb = b / (1.0 + b.abs());
            let product = za * zb;
            value[k] = DECAYS[k] * self.value[k] + (1.0 - DECAYS[k]) * product;
        }
        // [-1,1] is a conservative floating enclosure of the stricter ideal-real
        //256/289 bound. Do not clamp and silently alter the declared recurrence.
        if !value.iter().all(|x| x.is_finite() && x.abs() <= 1.0) { return Err("trace update overflow156".into()); }
        Ok(Self { value, event_index })
    }
}

pub(crate) fn empty_receipt156(mode: Mode156, index: u64, next: u64, terminal: bool, trace: TraceState156) -> Value {
    json!({"feature_schema":if mode.trace(){FEATURE_SCHEMA156}else{memory155::FEATURE_SCHEMA155},
        "raw_header":null,"feature_vector_before_blinding":null,"feature_vector_used":null,
        "header_cpu_ns":0,"gate_artifact_load_cpu_ns":0,"gate_inference_cpu_ns":0,
        "learned_score_ms":null,"controller_query_index":index,"controller_next_query_index":next,
        "controller_applicable":false,"learned_memory_admit":null,"revival_due":index%16==0,
        "revival_selected":false,"revival_period":16,"revival_phase":0,
        "routing_override":if terminal{"terminal"}else{"bare_arm"},
        "memory_admit":if terminal{None}else{Some(mode==Mode156::Memory)},
        "gate_artifact_digest":null,"gate_artifact_digest_kind":null,"gate_artifact_bytes":0,
        "evaluator_identity_scope":"complete_model_bytes_encoder_actions_and_origin_typed_history",
        "terminal_has_no_admission":terminal,"diagnostic_timers_nested_not_additive":true,
        "original_clock_start_retained":true,"binding_id":null,"binding_scope":null,
        "model_bound":false,"gate_bound":false,"trace_before":trace.value,
        "trace_proposed":trace.value,"trace_after":trace.value,"trace_event_index":trace.event_index,
        "trace_next_event_index":trace.event_index,"trace_updated":false})
}

pub(crate) struct Decision156 { pub(crate) admit: bool, pub(crate) receipt: Value, pub(crate) next_trace: Option<TraceState156> }

#[allow(clippy::too_many_arguments)]
pub(crate) fn decide156<G: GameState>(mode: Mode156, state: &G, history: &[G::Move],
    bytes: &[u8], origin: &[u8], memory: &Memory153<G::Move>, request: Request154,
    gate: Option<&GateArtifact156>, index: u64, next: u64, trace: TraceState156,
    gate_load_cpu_ns: u64) -> Result<Decision156, String> {
    let mut receipt = empty_receipt156(mode, index, next, false, trace);
    if !mode.paid() { return Ok(Decision156 { admit: mode == Mode156::Memory, receipt, next_trace: None }); }
    let gate = gate.ok_or("paid gate missing156")?;
    if gate.trace() != mode.trace() { return Err("gate kind does not match156 arm".into()); }
    // Check a prospective event counter before reading resident metadata.
    if mode.trace() { trace.event_index.checked_add(1).ok_or("trace event index overflow156")?; }
    let hstart = cpu_ns();
    let (header, original) = memory155::header155(state, history, bytes, origin, memory, request)?;
    let next_trace = if mode.trace() { Some(trace.propose(&original)?) } else { None };
    let header_cpu = cpu_ns() - hstart;
    let istart = cpu_ns();
    let score = match &gate.parsed {
        ParsedGate156::Static(g) => {
            receipt["feature_vector_before_blinding"] = json!(original);
            receipt["feature_vector_used"] = json!(original);
            g.predict(&original)?
        }
        ParsedGate156::Trace(g) => {
            let mut features = [0.0; 14]; features[..12].copy_from_slice(&original);
            features[12..].copy_from_slice(&trace.value);
            receipt["feature_vector_before_blinding"] = json!(features);
            if mode == Mode156::TraceBlind { features[12..].fill(0.0); }
            receipt["feature_vector_used"] = json!(features);
            g.predict(&features)?
        }
    };
    let learned = score > 0.0; let due = index % 16 == 0;
    let forced = match mode { Mode156::Bypass | Mode156::TraceBypass => Some(false),
        Mode156::Acquire | Mode156::TraceAcquire => Some(true), _ => None };
    let admit = forced.unwrap_or(learned || due);
    let selected = forced.is_none() && due && !learned;
    receipt["raw_header"] = header; receipt["header_cpu_ns"] = json!(header_cpu);
    receipt["gate_artifact_load_cpu_ns"] = json!(gate_load_cpu_ns);
    receipt["gate_inference_cpu_ns"] = json!(cpu_ns() - istart);
    receipt["learned_score_ms"] = json!(score); receipt["learned_memory_admit"] = json!(learned);
    receipt["revival_due"] = json!(due); receipt["revival_selected"] = json!(selected);
    receipt["routing_override"] = json!(match forced { Some(true) => "forced_memory", Some(false) => "forced_fresh", None => "none" });
    receipt["memory_admit"] = json!(admit); receipt["controller_applicable"] = json!(true);
    receipt["gate_artifact_digest"] = json!(gate.digest);
    receipt["gate_artifact_digest_kind"] = json!("fnv1a64_noncryptographic_bytes_index");
    receipt["gate_artifact_bytes"] = json!(gate.bytes.len());
    if let Some(proposed) = next_trace { receipt["trace_proposed"] = json!(proposed.value); }
    Ok(Decision156 { admit, receipt, next_trace })
}

#[cfg(test)]
mod tests156 {
    use super::*;

    fn fixture() -> Value {
        json!({"schema":GATE_SCHEMA156,"feature_schema":FEATURE_SCHEMA156,
            "base_feature_schema":memory155::FEATURE_SCHEMA155,"input_dimension":14,
            "hidden_dimension":7,"trainable_parameters":113,"w1":vec![vec![0.0;14];7],
            "b1":vec![0.0;7],"w2":vec![0.0;7],"b2":0.0,"output_units":"milliseconds",
            "routing_threshold_ms":0.0,"revival_period":16,"revival_phase":0,
            "trace_pairs":PAIRS,"trace_decays":DECAYS,"trace_normalization":"softsign_x_over_1_plus_abs_x",
            "trace_update_clock":"successful_active_trace_query","trace_input_lag":1})
    }
    #[test]
    fn memory156_strict_trace_artifact_and_arithmetic() {
        let mut data = fixture(); data["w1"][0][12]=json!(2.0); data["w2"][0]=json!(3.0); data["b2"]=json!(-0.125);
        let gate=TraceGate156::parse(&serde_json::to_vec(&data).unwrap()).unwrap();
        let mut x=[0.0;14];x[12]=0.25;
        assert_eq!(gate.predict(&x).unwrap(),3.0*0.5f64.tanh()-0.125);
        for (key,value) in [("unknown",json!(1)),("trace_input_lag",json!(0)),
            ("trace_pairs",json!([[4,6],[7,9]])),("trace_decays",json!([0.5,0.8])),
            ("base_feature_schema",json!("wrong")),("hidden_dimension",json!(8)),
            ("trace_update_clock",json!("all_queries")),("output_units",json!("seconds"))] {
            let mut invalid=data.clone();invalid[key]=value;
            assert!(TraceGate156::parse(&serde_json::to_vec(&invalid).unwrap()).is_err(),"{key}");
        }
        x[12]=1.1;assert!(gate.predict(&x).is_err());x[12]=f64::NAN;assert!(gate.predict(&x).is_err());
        let mut huge=fixture();huge["w1"][0][0]=json!(f64::MAX);
        let huge=TraceGate156::parse(&serde_json::to_vec(&huge).unwrap()).unwrap();
        x=[0.0;14];x[0]=16.0;assert!(huge.predict(&x).is_err());
    }
    #[test]
    fn memory156_trace_is_lagged_bounded_and_counter_checked() {
        let mut trace=TraceState156::default();let mut x=[0.0;12];
        x[4]=1.0;x[5]=1.0;x[7]=1.0;x[9]=1.0;
        let proposed=trace.propose(&x).unwrap();
        assert_eq!(trace.value,[0.0,0.0]);assert_eq!(proposed.value,[0.125,(1.0-0.9)*0.25]);
        assert_eq!(proposed.event_index,1);
        for i in 0..10000 { for k in [4,5,7,9] { x[k]=if (i+k)%3==0 {-16.0}else{16.0}; }
            trace=trace.propose(&x).unwrap();assert!(trace.value.iter().all(|v|v.abs()<=1.0)); }
        assert_eq!(trace.event_index,10000);
        trace.event_index=u64::MAX;assert!(trace.propose(&x).unwrap_err().contains("overflow156"));
        trace=TraceState156::default();x[0]=f64::INFINITY;assert!(trace.propose(&x).is_err());
    }
    #[test]
    fn memory156_bound_static_uses_identical155_predictor() {
        let data=json!({"schema":"quartz_gate155_tanh12x8_v1","feature_schema":memory155::FEATURE_SCHEMA155,
            "input_dimension":12,"hidden_dimension":8,"trainable_parameters":113,
            "w1":vec![vec![0.125;12];8],"b1":vec![-0.25;8],"w2":vec![0.75;8],"b2":-1.0,
            "output_units":"milliseconds","routing_threshold_ms":0.0,"revival_period":16,"revival_phase":0});
        let bytes=serde_json::to_vec(&data).unwrap();let fresh=Gate155::parse(&bytes).unwrap();
        let bound=GateArtifact156::from_bytes(bytes.into(),"fixture".into(),false).unwrap();
        let ParsedGate156::Static(retained)=bound.parsed else {panic!("wrong gate")};
        for n in 0..32 {let x=std::array::from_fn(|i| (n as f64-i as f64)/4.0);
            assert_eq!(fresh.predict(&x).unwrap().to_bits(),retained.predict(&x).unwrap().to_bits());}
    }
}
