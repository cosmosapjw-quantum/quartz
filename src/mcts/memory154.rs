//! Origin154: process-CPU stopping over the exact153 demand-memory path.
//! A clock threshold is not a hard bound on nonpreemptible work or cleanup.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode154 { Fresh, Memory, Gate }
impl Mode154 {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        match s { "cpu_fresh154" => Some(Self::Fresh),
            "cpu_memory154" => Some(Self::Memory), "cpu_gate154" => Some(Self::Gate), _ => None }
    }
    pub(crate) fn semantics(self) -> &'static str {
        match self { Self::Fresh => "cpu154_fresh_exact_history", Self::Memory => "cpu154_exact_demand_memory",
            Self::Gate => "cpu154_paid_client_gate_exact_demand_memory" }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Request154 {
    pub physical_cap: u32,
    pub logical_limit: u32,
    pub cpu_budget_ns: u64,
    pub memory_admit: bool,
    pub include_root_action_scores: bool,
}
impl Request154 {
    pub(crate) fn parse(v: &Value, mode: Mode154) -> Result<Self, String> {
        let field = |k: &str| v.get(k).and_then(Value::as_u64)
            .ok_or_else(|| format!("{k} must be an unsigned integer154"));
        let physical = field("iters")?;
        let logical = field("logical_limit")?;
        let cpu = field("cpu_budget_ns")?;
        if !(1..=4096).contains(&physical) { return Err("iters must be1..4096 physical safety cap154".into()); }
        if !(1..=8192).contains(&logical) { return Err("logical_limit must be1..8192 for154".into()); }
        if cpu == 0 { return Err("cpu_budget_ns must be positive154".into()); }
        let supplied = v.get("memory_admit").map(|x| x.as_bool().ok_or("memory_admit must be bool154")).transpose()?;
        let admit = match mode { Mode154::Gate => supplied.ok_or("memory_admit bool required for cpu_gate154")?,
            Mode154::Fresh => false, Mode154::Memory => true };
        if supplied.is_some_and(|b| b != admit) { return Err("memory_admit contradicts154 arm".into()); }
        let scores = v.get("include_root_action_scores").map(|x| x.as_bool().ok_or("include_root_action_scores must be bool154")).transpose()?.unwrap_or(false);
        Ok(Self { physical_cap: physical as u32, logical_limit: logical as u32, cpu_budget_ns: cpu,
            memory_admit: admit, include_root_action_scores: scores })
    }
}

/// Origin160 switch `QUARTZ160_POLL=deadline` (or `QUARTZ160_V=1`): counter conditions
/// are checked after every simulation; the process CPU clock is read at entry, at the
/// stop, and after m_j = max(1, floor(theta (B - e_j) / qbar_j)) simulations (theta = 1/2,
/// qbar = largest mean simulation cost over a read interval, initially the entry CPU).
/// In this mode the quantum fields hold the CPU between consecutive clock reads.
pub(crate) fn deadline160() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QUARTZ160_POLL").as_deref() == Ok("deadline")
        || std::env::var("QUARTZ160_V").as_deref() == Ok("1") || robust161())
}
/// Origin160 switch `QUARTZ160_ROOT_MINIMUM=1`: the CPU condition cannot stop a search
/// before its first simulation; the first simulation is followed by a clock read.
pub(crate) fn root_minimum160() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QUARTZ160_ROOT_MINIMUM").as_deref() == Ok("1") || v2_161())
}
/// Origin161 bundle switch `QUARTZ161_V2=1` (R08): package V, the root minimum, the robust
/// deadline rule and allocator residency together. Every part keeps its own switch.
pub(crate) fn v2_161() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QUARTZ161_V2").as_deref() == Ok("1")
        || crate::mcts::tie162::v3_162()
        || crate::mcts::tie162::v4_163()
        || crate::mcts::tie162::v5_164()
        || crate::mcts::tie162::v5_eb_165())
}
/// Origin161 switch `QUARTZ161_DEADLINE=robust` (or `QUARTZ161_V2=1`), R02 rule. Within deadline
/// polling: (a) an interval of fewer than S_MIN161 simulations may raise qbar but never replaces
/// the entry prior; while qbar is still the prior, the next interval is lengthened to S_MIN161
/// simulations when S_MIN161 times the last interval mean is at most theta times the remaining
/// budget; (b) every wait is capped at RHO161 times the previous interval, starting from one
/// simulation after the entry read. Counter conditions are still checked after every simulation,
/// so fixed-N searches are unchanged; CPU-budgeted searches change only where the clock is read.
pub(crate) fn robust161() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QUARTZ161_DEADLINE").as_deref() == Ok("robust") || v2_161())
}
const S_MIN161: u64 = 2;
const RHO161: u64 = 2;
/// Origin161 switch `QUARTZ161_RESIDENT=1` (or `QUARTZ161_V2=1`), R03: glibc malloc keeps the
/// per-query transposition-table arrays resident across queries (mmap threshold 32 MiB, trim
/// threshold 1 GiB, top pad 64 MiB), the same setting as the GLIBC_TUNABLES residency profile.
/// Allocation addresses change, decisions do not (identity panel, C02).
pub(crate) fn resident161() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QUARTZ161_RESIDENT").as_deref() == Ok("1") || v2_161())
}
pub(crate) static RESIDENCY161: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
/// Applied once at process start, before any search allocates; records whether glibc accepted
/// all three parameters (mallopt returns 1 on success).
pub(crate) fn apply_residency161() {
    if !resident161() { return; }
    let ok = unsafe {
        libc::mallopt(libc::M_MMAP_THRESHOLD, 32 << 20) == 1
            && libc::mallopt(libc::M_TRIM_THRESHOLD, 1 << 30) == 1
            && libc::mallopt(libc::M_TOP_PAD, 64 << 20) == 1
    };
    let _ = RESIDENCY161.set(ok);
}
const THETA160: f64 = 0.5;
#[derive(Clone, Debug, Default)]
struct Poll154 {
    initial_cpu: Option<u64>, previous_cpu: Option<u64>, stop_cpu: Option<u64>,
    final_quantum: u64, max_quantum: u64, last_visits: u32,
    cpu_met: bool, physical_met: bool, logical_met: bool,
    // Origin160 deadline polling and root-minimum state
    clock_reads: u64, wait: u64, since: u64, qbar: u64, final_interval_iterations: u64,
    first_simulation_cpu: Option<u64>, observed: bool,
    // Origin161 robust rule state: mean of the last interval and its length in simulations
    last_mean: u64, prev_interval: u64,
}
struct Budget154 {
    start: u64, request: Request154, calls: Arc<AtomicU64>, poll: Mutex<Poll154>,
    deadline: bool, root_minimum: bool, robust: bool,
}
impl Budget154 {
    fn new(start: u64, request: Request154, calls: Arc<AtomicU64>) -> Self {
        let deadline = deadline160();
        Self { start, request, calls, poll: Mutex::new(Poll154::default()),
            deadline, root_minimum: root_minimum160(), robust: robust161() }
    }
    /// Deadline-scheduled poll: exact counters every simulation, clock reads on schedule.
    fn poll_deadline(&self, visits: u32, clock: impl FnOnce() -> u64) -> bool {
        let mut p = self.poll.lock();
        p.last_visits = visits;
        p.physical_met = self.calls.load(Ordering::Relaxed) >= u64::from(self.request.physical_cap);
        p.logical_met = visits >= self.request.logical_limit;
        let counter_stop = p.physical_met || p.logical_met;
        let first = p.previous_cpu.is_none();
        if !first { p.since += 1; }
        if !(first || counter_stop || p.since >= p.wait) { return false; }
        let now = clock();
        p.clock_reads += 1;
        assert!(now >= self.start, "nonmonotone CPU clock160");
        let elapsed = now - self.start;
        if let Some(previous) = p.previous_cpu {
            assert!(now >= previous, "nonmonotone CPU poll160");
            let interval = now - previous;
            p.final_quantum = interval;
            p.max_quantum = p.max_quantum.max(interval);
            p.final_interval_iterations = p.since;
            if p.since > 0 {
                // The entry CPU schedules only the first interval; afterwards qbar is the
                // largest observed mean simulation cost (R03). Origin161 robust rule: an interval
                // shorter than S_MIN161 only raises qbar and never replaces the entry prior.
                let mean = (interval / p.since).max(1);
                if self.robust && p.since < S_MIN161 {
                    p.qbar = p.qbar.max(mean);
                } else {
                    p.qbar = if p.observed { p.qbar.max(mean) } else { mean };
                    p.observed = true;
                }
                p.last_mean = mean;
            }
            if p.first_simulation_cpu.is_none() && p.since == 1 && visits == 1 { p.first_simulation_cpu = Some(interval); }
            p.prev_interval = p.since;
        } else {
            p.initial_cpu = Some(elapsed);
            p.qbar = elapsed.max(1);
            p.prev_interval = 0;
        }
        p.previous_cpu = Some(now);
        p.since = 0;
        p.cpu_met = elapsed >= self.request.cpu_budget_ns;
        let cpu_stop = p.cpu_met && !(self.root_minimum && visits == 0);
        if cpu_stop || counter_stop { p.stop_cpu = Some(now); return true; }
        let remaining = self.request.cpu_budget_ns.saturating_sub(elapsed) as f64;
        let m = (THETA160 * remaining / p.qbar.max(1) as f64).floor();
        let mut wait = if self.root_minimum && visits == 0 { 1 } else if m.is_finite() && m >= 1.0 { m.min(u32::MAX as f64) as u64 } else { 1 };
        if self.robust {
            if p.prev_interval == 0 {
                wait = 1; // the first interval after the entry read holds one simulation
            } else {
                // guard sample: replace the entry prior by an interval of S_MIN161 simulations
                if !p.observed && wait < S_MIN161 && (S_MIN161 * p.last_mean) as f64 <= THETA160 * remaining {
                    wait = S_MIN161;
                }
                wait = wait.min(RHO161 * p.prev_interval); // geometric cap
            }
        }
        p.wait = wait;
        false
    }
    fn poll_at(&self, visits: u32, now: u64) -> bool {
        assert!(now >= self.start, "nonmonotone CPU clock154");
        let elapsed = now - self.start;
        let mut p = self.poll.lock();
        if let Some(previous) = p.previous_cpu {
            assert!(now >= previous, "nonmonotone CPU poll154");
            // Every real poll after the initial one follows exactly one completed
            // serial simulation. Controlled tests also exercise zero-cost work.
            p.final_quantum = now - previous;
            p.max_quantum = p.max_quantum.max(p.final_quantum);
            if visits == 1 && p.first_simulation_cpu.is_none() { p.first_simulation_cpu = Some(p.final_quantum); }
        } else { p.initial_cpu = Some(elapsed); }
        p.clock_reads += 1;
        p.final_interval_iterations = u64::from(p.previous_cpu.is_some());
        p.previous_cpu = Some(now);
        p.last_visits = visits;
        p.cpu_met = elapsed >= self.request.cpu_budget_ns;
        p.physical_met = self.calls.load(Ordering::Relaxed) >= u64::from(self.request.physical_cap);
        p.logical_met = visits >= self.request.logical_limit;
        let cpu_stop = p.cpu_met && !(self.root_minimum && visits == 0);
        let stop = cpu_stop || p.physical_met || p.logical_met;
        if stop { p.stop_cpu = Some(now); }
        stop
    }
    fn reason(&self) -> &'static str {
        let p = self.poll.lock();
        if p.cpu_met {
            if p.last_visits == 0 { "cpu_budget_root_minimum" } else { "cpu_budget_exhausted" }
        } else if p.physical_met { "physical_safety_cap" } else { "logical_safety_cap" }
    }
    fn receipt(&self, tail_end: u64, retirement: u64, tree_drop: u64) -> Value {
        let p = self.poll.lock();
        let stop = p.stop_cpu.expect("missing stopping poll154");
        let mut value = self.receipt154(&p, stop, tail_end, retirement, tree_drop);
        if self.deadline || self.root_minimum {
            value["cpu_poll_mode"] = json!(if self.robust { "robust161_guard_cap_theta_half" }
                else if self.deadline { "deadline160_theta_half" } else { "every_simulation154" });
            value["quantum_semantics"] = json!(if self.deadline { "cpu_between_consecutive_clock_reads160" } else { "cpu_of_one_simulation154" });
            value["cpu_clock_reads"] = json!(p.clock_reads);
            value["final_interval_iterations"] = json!(p.final_interval_iterations);
            value["max_mean_simulation_cpu_ns"] = json!(if self.deadline { p.qbar } else { p.max_quantum });
            value["root_minimum_contract"] = json!(self.root_minimum);
            value["first_simulation_cpu_ns"] = json!(p.first_simulation_cpu);
            value["budget_overshoot_ns"] = json!((stop - self.start).saturating_sub(self.request.cpu_budget_ns));
        }
        value
    }
    fn receipt154(&self, p: &Poll154, stop: u64, tail_end: u64, retirement: u64, tree_drop: u64) -> Value {
        json!({"cpu_budget_ns":self.request.cpu_budget_ns,
            "cpu_clock":"CLOCK_PROCESS_CPUTIME_ID",
            "cpu_budget_scope":"state152_search_entry_before_model_read_through_stopping_poll",
            "cpu_used_at_stop_ns":stop-self.start,
            "initialization_cpu_ns":p.initial_cpu.unwrap(),
            "max_completed_quantum_cpu_ns":p.max_quantum,
            "final_completed_quantum_cpu_ns":p.final_quantum,
            "cpu_threshold_overrun_ns":(stop-self.start).saturating_sub(self.request.cpu_budget_ns),
            "cpu_exhausted_before_simulation":p.cpu_met && p.last_visits==0,
            "post_stop_cpu_ns":tail_end-stop,
            "post_stop_scope":"stopping_poll_through_engine_observer_scratch_cleanup_and_memory_receipt; outer_response_serialization_excluded",
            "retirement_cpu_ns":retirement,"tree_drop_cpu_ns":tree_drop,
            "cpu_condition_met":p.cpu_met,"physical_condition_met":p.physical_met,"logical_condition_met":p.logical_met,
            "cpu_controller_applicable":true,"memory_admit":self.request.memory_admit})
    }
}
impl SearchController for Budget154 {
    fn should_stop(&self, root_visits: u32, _: u64) -> bool {
        if self.deadline { self.poll_deadline(root_visits, cpu_ns) } else { self.poll_at(root_visits, cpu_ns()) }
    }
    fn reset(&mut self) { *self.poll.lock() = Poll154::default(); } // inherited start is deliberately retained
    fn needs_elapsed_ms(&self) -> bool { false }
    fn stop_reason(&self) -> StopReason { StopReason::BudgetExhausted { iterations: self.poll.lock().last_visits } }
}

pub(crate) fn terminal_budget(request: Request154) -> Value {
    json!({"cpu_budget_ns":request.cpu_budget_ns,"cpu_clock":"CLOCK_PROCESS_CPUTIME_ID",
        "cpu_budget_scope":"native_terminal_no_controller; outer_process_cpu_retained",
        "cpu_used_at_stop_ns":0,"initialization_cpu_ns":0,"max_completed_quantum_cpu_ns":0,
        "final_completed_quantum_cpu_ns":0,"cpu_threshold_overrun_ns":0,
        "cpu_exhausted_before_simulation":false,"post_stop_cpu_ns":0,"retirement_cpu_ns":0,"tree_drop_cpu_ns":0,
        "post_stop_scope":"not_applicable_terminal_no_controller","cpu_controller_applicable":false,
        "cpu_condition_met":false,"physical_condition_met":false,"logical_condition_met":false,
        "memory_admit":request.memory_admit})
}

pub(crate) struct ActionScore154<M> {
    pub mv: M, pub visits: u32, pub q: Option<f64>, pub materialized: bool,
}
pub(crate) struct Search154<M> {
    pub common: Search152<M>, pub budget: Value, pub root_action_scores: Option<Vec<ActionScore154<M>>>,
}

fn scores154<G: GameState>(state: &G, edges: &[crate::mcts::node::MctsEdgeSnapshot<G::Move>]) -> Vec<ActionScore154<G::Move>> {
    state.legal_moves().into_iter().map(|mv| {
        let edge = edges.iter().find(|e| e.mv == mv);
        ActionScore154 { mv, visits:edge.map_or(0, |e|e.n),
            q:edge.and_then(|e|(e.n>0).then(||e.w/f64::from(e.n))), materialized:edge.is_some() }
    }).collect()
}

#[cfg(test)]
mod tests154 {
    use super::*;
    use crate::games::TicTacToe;

    struct Constant154;
    impl<G:GameState> Evaluator<G> for Constant154 {
        fn evaluate(&self,s:&G)->EvalResult<G::Move>{EvalResult::uniform(&s.legal_moves(),0.25)}
    }
    fn req(admit:bool,logical:u32)->Request154 { Request154 {physical_cap:4096,
        logical_limit:logical,cpu_budget_ns:1_000_000_000_000,memory_admit:admit,include_root_action_scores:true} }
    fn query<G:GameState>(state:&G,memory:&mut Memory153<G::Move>,request:Request154,model:&'static[u8])->Search154<G::Move> where usize: From<G::Move> {
        search154(state,&[],Arc::new(Constant154),Arc::from(model),Arc::from(b"native154-test-origin".as_slice()),154,
            request,memory,cpu_ns()).unwrap()
    }
    fn resident(m:&Memory153<usize>)->Value{
        let s=m.store.lock();
        json!({"clock":s.clock,"next_record":s.next_record,"next_origin":s.next_origin,"next_epoch":s.next_epoch,
            "capacity":s.records.capacity(),"charge":s.charged(),
            "limits":[s.limits.max_expanded_records,s.limits.max_store_bytes,s.limits.stm_records,
                s.limits.ltm_records,s.limits.capture_limit,s.limits.restore_limit],
            "records":s.records.iter().map(|r|json!({"id":r.id,"origin_id":r.origin.id,"origin":r.origin.bytes.as_ref(),
                "epoch_id":r.epoch.id,"model":r.epoch.bytes.as_ref(),"encoder":r.epoch.encoder,"actions":r.epoch.actions,
                "history":r.history,"hcap":r.history.capacity(),"player":r.player,"generation":r.source_generation,
                "last":r.last,"last_use":r.last_use,"uses":r.uses,"tier":r.tier,"fast":r.fast.to_bits(),"slow":r.slow.to_bits(),
                "parent":r.parent_record,"value":r.eval.value.to_bits(),"cpu":r.eval.cpu,"pcap":r.eval.policy.capacity(),
                "policy":r.eval.policy.iter().map(|(m,p)|(*m,p.to_bits())).collect::<Vec<_>>() })).collect::<Vec<_>>()})
    }
    #[test]
    fn memory154_clock_keeps_start_quantum_and_simultaneous_stop_flags(){
        let calls=Arc::new(AtomicU64::new(1));let mut r=req(false,2);r.cpu_budget_ns=100;r.physical_cap=3;
        let mut b=Budget154::new(1000,r,calls.clone());b.reset();assert_eq!(b.start,1000);
        assert!(!b.poll_at(0,1020));assert!(!b.poll_at(1,1070));calls.store(3,Ordering::Relaxed);
        assert!(b.poll_at(2,1110));assert_eq!(b.reason(),"cpu_budget_exhausted");
        let q=b.receipt(1130,7,9);assert_eq!(q["initialization_cpu_ns"],20);assert_eq!(q["max_completed_quantum_cpu_ns"],50);
        assert_eq!(q["final_completed_quantum_cpu_ns"],40);assert_eq!(q["cpu_threshold_overrun_ns"],10);assert_eq!(q["post_stop_cpu_ns"],20);
        for k in ["cpu_condition_met","physical_condition_met","logical_condition_met"]{assert_eq!(q[k],true);}
        assert_eq!(q["cpu_exhausted_before_simulation"],false);
    }
    fn deadline_budget(start:u64,r:Request154,calls:Arc<AtomicU64>,root_minimum:bool)->Budget154{
        let mut b=Budget154::new(start,r,calls);b.deadline=true;b.root_minimum=root_minimum;b
    }
    #[test]
    fn memory160_deadline_fixed_logical_reads_clock_at_entry_and_stop_only(){
        let calls=Arc::new(AtomicU64::new(1));let b=deadline_budget(0,req(false,64),calls,false);
        let mut reads=0u64;let mut t=1000u64;
        let mut clock=|t:u64|{reads+=1;t};
        assert!(!b.poll_deadline(0,||clock(t)));
        for v in 1..64{t+=100;assert!(!b.poll_deadline(v,||clock(t)));}
        t+=100;assert!(b.poll_deadline(64,||clock(t)));
        assert_eq!(reads,2);assert_eq!(b.reason(),"logical_safety_cap");
        let q=b.receipt(t,0,0);assert_eq!(q["cpu_clock_reads"],2);assert_eq!(q["cpu_used_at_stop_ns"],7400);
        assert_eq!(q["final_interval_iterations"],64);assert_eq!(q["final_completed_quantum_cpu_ns"],6400);
    }
    #[test]
    fn memory160_deadline_cpu_budget_overshoot_within_one_simulation_and_few_reads(){
        // entry 1000, constant simulation cost 100, budget 1000 + 50*100
        let calls=Arc::new(AtomicU64::new(1));let mut r=req(false,8192);r.cpu_budget_ns=6000;
        let b=deadline_budget(0,r,calls,false);let mut reads=0u64;let mut t=1000u64;let mut v=0u32;
        let mut stopped=b.poll_deadline(0,||{reads+=1;t});
        while !stopped{v+=1;t+=100;stopped=b.poll_deadline(v,||{reads+=1;t});}
        assert_eq!(v,50);assert_eq!(b.reason(),"cpu_budget_exhausted");
        let q=b.receipt(t,0,0);
        assert!(q["cpu_threshold_overrun_ns"].as_u64().unwrap()<=q["final_completed_quantum_cpu_ns"].as_u64().unwrap());
        assert!(reads<=12,"reads {reads}");assert_eq!(q["cpu_threshold_overrun_ns"],0);
    }
    #[test]
    fn memory160_root_minimum_runs_one_simulation_after_exhausted_entry(){
        let calls=Arc::new(AtomicU64::new(1));let mut r=req(false,8192);r.cpu_budget_ns=500;
        for deadline in [true,false]{
            let mut b=deadline_budget(0,r,calls.clone(),true);b.deadline=deadline;
            let poll=|v:u32,t:u64|if deadline{b.poll_deadline(v,||t)}else{b.poll_at(v,t)};
            assert!(!poll(0,1000));assert!(poll(1,1100));
            assert_eq!(b.reason(),"cpu_budget_exhausted");
            let q=b.receipt(1100,0,0);assert_eq!(q["first_simulation_cpu_ns"],100);
            assert_eq!(q["cpu_exhausted_before_simulation"],false);assert_eq!(q["root_minimum_contract"],true);
            assert_eq!(q["budget_overshoot_ns"],600);
        }
    }
    fn robust_budget(start:u64,r:Request154,calls:Arc<AtomicU64>,root_minimum:bool)->Budget154{
        let mut b=deadline_budget(start,r,calls,root_minimum);b.robust=true;b
    }
    #[test]
    fn memory161_robust_constant_cost_stops_like_every_poll_with_logarithmic_reads(){
        // entry 1000, constant simulation cost 100, budget 6000: per-simulation polling stops at 50
        let calls=Arc::new(AtomicU64::new(1));let mut r=req(false,8192);r.cpu_budget_ns=6000;
        let b=robust_budget(0,r,calls,false);let mut reads=0u64;let mut t=1000u64;let mut v=0u32;
        let mut stopped=b.poll_deadline(0,||{reads+=1;t});
        while !stopped{v+=1;t+=100;stopped=b.poll_deadline(v,||{reads+=1;t});}
        assert_eq!(v,50);assert_eq!(b.reason(),"cpu_budget_exhausted");
        let q=b.receipt(t,0,0);assert_eq!(q["cpu_threshold_overrun_ns"],0);
        assert_eq!(q["cpu_poll_mode"],"robust161_guard_cap_theta_half");
        assert!(reads<=16,"reads {reads}");
    }
    #[test]
    fn memory161_robust_cheap_first_simulation_does_not_set_qbar(){
        // entry 1000, first simulation 2, then 100 each, budget 6000, root minimum on:
        // the Origin160 rule schedules 1,249 simulations from the cheap one; the robust rule does not
        for robust in [false,true]{
            let calls=Arc::new(AtomicU64::new(1));let mut r=req(false,8192);r.cpu_budget_ns=6000;
            let mut b=deadline_budget(0,r,calls,true);b.robust=robust;
            let mut t=1000u64;let mut v=0u32;let mut stopped=b.poll_deadline(0,||t);
            while !stopped{v+=1;t+=if v==1{2}else{100};stopped=b.poll_deadline(v,||t);}
            let over=t-6000;
            if robust{assert!(over<=200,"robust overshoot {over}");}else{assert!(over>=10_000,"deadline160 overshoot {over}");}
        }
    }
    #[test]
    fn memory161_robust_fixed_logical_stops_at_the_counter(){
        let calls=Arc::new(AtomicU64::new(1));let b=robust_budget(0,req(false,64),calls,false);
        let mut reads=0u64;let mut t=1000u64;
        assert!(!b.poll_deadline(0,||{reads+=1;t}));
        for v in 1..64{t+=100;assert!(!b.poll_deadline(v,||{reads+=1;t}));}
        t+=100;assert!(b.poll_deadline(64,||{reads+=1;t}));
        assert_eq!(b.reason(),"logical_safety_cap");assert!(reads<=9,"reads {reads}");
    }
    #[test]
    fn memory161_model_family_accepts_upward_widths(){
        for (h,ok) in [(64usize,true),(128,true),(48,false)]{
            let a=9usize;let params=256*h+h+a*h+a+h+1;
            let mut b=b"QZ139MLP".to_vec();b.extend(256u32.to_le_bytes());b.extend((h as u32).to_le_bytes());
            b.extend((a as u32).to_le_bytes());b.extend(std::iter::repeat(0u8).take(4*params));
            assert_eq!(crate::mcts::memory152::memory153::memory155::validate_model155(&b,a).is_ok(),ok,"width {h}");
        }
    }
    #[test]
    fn memory154_zero_cost_quanta_have_logical_stop_and_physical_precedence(){
        let calls=Arc::new(AtomicU64::new(0));let r=req(true,3);let b=Budget154::new(100,r,calls.clone());
        assert!(!b.poll_at(0,100));assert!(!b.poll_at(1,100));assert!(!b.poll_at(2,100));assert!(b.poll_at(3,100));
        assert_eq!(b.reason(),"logical_safety_cap");assert_eq!(b.receipt(100,0,0)["max_completed_quantum_cpu_ns"],0);
        let mut p=req(false,1);p.physical_cap=1;calls.store(1,Ordering::Relaxed);
        let b=Budget154::new(100,p,calls);assert!(b.poll_at(1,101));assert_eq!(b.reason(),"physical_safety_cap");
    }
    #[test]
    fn memory154_actual_tiny_cpu_budget_returns_evaluated_root_without_simulation(){
        let mut m=Memory153::new(Limits::default());let mut r=req(false,32);r.cpu_budget_ns=1;
        let q=query(&TicTacToe::initial(),&mut m,r,b"constant154");
        assert_eq!(q.common.iterations,0);assert_eq!(q.common.evaluator_calls,1);assert_eq!(q.common.root_nn_value,0.25);
        assert_eq!(q.common.memory["stop_reason"],"cpu_budget_root_minimum");
        assert_eq!(q.budget["cpu_exhausted_before_simulation"],true);assert!(q.budget["cpu_threshold_overrun_ns"].as_u64().unwrap()>0);
        assert!(q.root_action_scores.unwrap().iter().all(|e|e.visits==0&&e.q.is_none()));
    }
    #[test]
    fn memory154_gate_off_preserves_every_resident_field_and_later_recall(){
        let state=TicTacToe::initial();let mut m=Memory153::new(Limits::default());
        query(&state,&mut m,req(true,32),b"constant154");let before=resident(&m);
        let off=query(&state,&mut m,req(false,32),b"constant154");assert_eq!(before,resident(&m));
        assert_eq!(off.common.memory["lookup_requests"],0);assert_eq!(off.common.memory["retired_nodes"],0);
        let mut isolated=Memory153::new(Limits::default());let fresh=query(&state,&mut isolated,req(false,32),b"constant154");
        assert_eq!(off.common.policy,fresh.common.policy);assert_eq!(off.common.chosen,fresh.common.chosen);assert_eq!(off.common.root_value,fresh.common.root_value);
        let on=query(&state,&mut m,req(true,32),b"constant154");assert_eq!(on.common.root_evaluator_calls,0);
        assert!(on.common.memory["compatible_evaluator_hits"].as_u64().unwrap()>0);
        assert_eq!(on.common.policy,fresh.common.policy);assert_eq!(on.common.root_value,fresh.common.root_value);
        let changed=query(&state,&mut m,req(true,32),b"new-model154");assert_eq!(changed.common.root_evaluator_calls,1);
        assert_eq!(changed.common.memory["compatible_evaluator_hits"],0);assert_eq!(changed.common.memory["stale_evaluator_hits"],0);
        assert_eq!(changed.common.memory["historical_visits_imported"],0);
    }
    #[derive(Clone)]
    struct Line154 {depth:usize,alias:bool}
    impl GameState for Line154 {
        type Move=usize;type Undo=usize;
        fn initial()->Self{Self{depth:0,alias:false}}
        fn current_player(&self)->i8{if self.depth%2==0{1}else{-1}}
        fn legal_moves(&self)->Vec<usize>{if self.is_terminal(){vec![]}else if self.alias&&self.depth==0{vec![0,1,2]}else{vec![0]}}
        fn apply_move(&self,_:usize)->Self{Self{depth:self.depth+1,alias:self.alias}}
        fn apply_move_in_place(&mut self,_:usize)->usize{let old=self.depth;self.depth+=1;old}
        fn undo_move(&mut self,u:usize){self.depth=u}
        fn is_terminal(&self)->bool{self.depth>=2}
        fn outcome(&self)->f32{if self.is_terminal(){1.0}else{0.0}}
        fn hash(&self)->u64{self.depth as u64}
        fn num_actions(&self)->usize{2}
        fn move_to_idx(&self,m:usize)->usize{if self.alias{usize::from(m==2)}else{0}}
        fn idx_to_move(&self,i:usize)->Option<usize>{self.legal_moves().into_iter().find(|m|self.move_to_idx(*m)==i)}
    }
    #[test]
    fn memory154_root_edge_scores_have_parent_sign_and_two_ply_backup(){
        let mut m=Memory153::new(Limits::default());let state=Line154::initial();
        let one=query(&state,&mut m,req(false,1),b"constant154");assert_eq!(one.root_action_scores.unwrap()[0].q,Some(-0.25));
        let two=query(&state,&mut m,req(false,2),b"constant154");let rows=two.root_action_scores.unwrap();
        assert_eq!(rows[0].visits,2);assert_eq!(rows[0].q,Some(0.375));
        assert_eq!(two.common.evaluator_calls,2); // terminal second simulation has no forward
    }
    #[test]
    fn memory154_scores_keep_typed_aliases_and_explicit_unvisited_values(){
        let state=Line154{depth:0,alias:true};let mut m=Memory153::new(Limits::default());
        let q=query(&state,&mut m,req(false,1),b"constant154");let calls=q.common.evaluator_calls;let rows=q.root_action_scores.unwrap();
        assert_eq!(rows.iter().map(|r|r.mv).collect::<Vec<_>>(),vec![0,1,2]);assert_eq!(state.move_to_idx(rows[0].mv),state.move_to_idx(rows[1].mv));
        assert_eq!(rows.iter().filter(|r|r.q.is_none()).count(),2);assert!(rows.iter().all(|r|r.materialized));
        let mut no=req(false,1);no.include_root_action_scores=false;
        assert_eq!(query(&state,&mut m,no,b"constant154").common.evaluator_calls,calls);
    }
    #[test]
    fn memory154_request_parser_rejects_incomplete_and_contradictory_contracts(){
        let base=json!({"iters":64,"logical_limit":256,"cpu_budget_ns":1,"memory_admit":true});
        assert!(Request154::parse(&base,Mode154::Gate).is_ok());
        assert!(Request154::parse(&base,Mode154::Fresh).is_err());
        for (key,value) in [("iters",json!(0)),("iters",json!(4097)),("logical_limit",json!(0)),
            ("logical_limit",json!(8193)),("cpu_budget_ns",json!(0)),("cpu_budget_ns",json!(-1)),
            ("memory_admit",json!(1)),("include_root_action_scores",json!("yes"))]{
            let mut v=base.clone();v[key]=value;assert!(Request154::parse(&v,Mode154::Gate).is_err(),"{key}");
        }
        let mut absent=base;absent.as_object_mut().unwrap().remove("memory_admit");
        assert!(Request154::parse(&absent,Mode154::Gate).is_err());assert!(Request154::parse(&absent,Mode154::Fresh).is_ok());
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn search154<G: GameState>(
    state: &G, history: &[G::Move], eval: Arc<dyn Evaluator<G>>,
    bytes: Arc<[u8]>, origin: Arc<[u8]>, seed: u64, request: Request154,
    memory: &mut Memory153<G::Move>, cpu_start: u64,
) -> Result<Search154<G::Move>, String> where usize: From<G::Move> {
    if request.physical_cap == 0 || request.physical_cap > 4096 || request.logical_limit == 0
        || request.logical_limit > 8192 || request.cpu_budget_ns == 0 {
        return Err("INVALID_NATIVE_BUDGET154".into());
    }
    if state.is_terminal() {
        let mut common = search153(state, history, eval, bytes, origin, seed,
            request.physical_cap, Mode153::Fresh, memory)?;
        common.memory["physical_cap"] = json!(request.physical_cap);
        common.memory["logical_limit"] = json!(request.logical_limit);
        common.memory["memory_admit"] = json!(request.memory_admit);
        return Ok(Search154 {common, budget:terminal_budget(request),
            root_action_scores:request.include_root_action_scores.then(Vec::new)});
    }
    let mode = if request.memory_admit {Mode153::Lazy} else {Mode153::Fresh};
    // Even Fresh153 increments clock/identities and enforces store caps. It must
    // never operate on a dormant resident store when154 admission is disabled.
    let scratch = if request.memory_admit {None}
        else {Some(Memory153::new(memory.store.lock().limits.clone()))};
    let active = scratch.as_ref().unwrap_or(memory);
    let started = Instant::now();
    let native_cpu = cpu_start;
    let initialized = initialize153(
        state, history, eval, bytes, origin, seed, mode, active, None, false,
    )?;
    let Initialized153 {
        engine,
        observer,
        identity_cpu,
        eligible_records,
    } = initialized;
    let owner = Arc::downgrade(&engine.tt);
    let generation = observer.generation;
    let root_calls = observer.calls.load(Ordering::Relaxed);
    let mut controller = Budget154::new(cpu_start, request, observer.calls.clone());
    if root_calls > u64::from(request.physical_cap) {
        return Err("ROOT_EXCEEDS_PHYSICAL_CAP154".into());
    }
    let search_start = Instant::now();
    let search_cpu_start = cpu_ns();
    let stats = engine.run(&mut controller);
    let search_cpu = cpu_ns() - search_cpu_start;
    let search_wall = search_start.elapsed().as_nanos() as u64;
    let root_visits = engine.root.n_total.load(Ordering::Relaxed);
    let edges = engine.root.edge_snapshot(engine.root.materialized_count());
    let sum: u32 = edges.iter().map(|e| e.n).sum();
    if sum != root_visits || root_visits != stats.iterations {
        return Err("FRESH_EDGE_ROOT_LOGICAL_MISMATCH153".into());
    }
    let priors: f32 = edges.iter().map(|e| e.p).sum();
    let policy = edges
        .iter()
        .map(|e| {
            (
                e.mv,
                if sum > 0 {
                    e.n as f32 / sum as f32
                } else {
                    e.p / priors
                },
                e.n,
            )
        })
        .collect();
    let action_scores = request.include_root_action_scores.then(||scores154(state, &edges));
    let chosen = engine.best_move();
    // Origin162 R02/R04: the final-move rule over the finished root; the tree is unchanged.
    let tie = crate::mcts::tie162::tie162()?;
    let mut report162 = serde_json::Value::Null;
    let chosen = match tie {
        Some(rule) if chosen.is_some() => {
            let rows: Vec<crate::mcts::tie162::Edge162> = edges.iter()
                .map(|e| crate::mcts::tie162::Edge162 { id: usize::from(e.mv), p: e.p, n: e.n, w: e.w })
                .collect();
            let native = chosen.and_then(|m| edges.iter().position(|e| e.mv == m));
            match crate::mcts::tie162::decide162(&rows, native) {
                Some(d) => {
                    let id = |i: usize| if i < rows.len() { json!(rows[i].id) } else { serde_json::Value::Null };
                    let mut rep = json!({"rule": rule.name(), "native": chosen.map(usize::from), "last": id(d.last),
                        "prior": id(d.prior), "q": id(d.q), "hybrid": id(d.hybrid), "top": d.top, "tied": d.tied,
                        "overridden": d.overridden});
                    if rule == crate::mcts::tie162::Tie162::Eb || crate::mcts::tie162::eb_report164() {
                        rep["eb"] = id(d.eb);
                    }
                    report162 = rep;
                    if d.overridden { chosen } else { Some(edges[d.pick(rule)].mv) }
                }
                None => chosen,
            }
        }
        _ => chosen,
    };
    let (root_eval, root_hit) = {
        let q = observer.query.lock();
        (
            q.root_eval.clone().ok_or("MISSING_ROOT_OBSERVATION153")?,
            q.root_hit,
        )
    };
    let root_value = if root_visits > 0 {
        engine.root.mean_q()
    } else {
        root_eval.value
    };
    let tt_slots = engine.tt.size();
    let tt_buckets162 = engine.tt.materialized_buckets();
    let tt_reused163 = engine.tt.reused_buckets();
    let registry_bytes = engine.root_state().registry.lock().charged_bytes();
    // All durable records were observed at actual expansion requests. No graph
    // traversal, speculative successor replay, or eager child publication occurs.
    let retirement = retire153(&observer, chosen)?;
    let physical = observer.calls.load(Ordering::Relaxed);
    if physical > u64::from(request.physical_cap)
        || stats.iterations > request.logical_limit
    {
        return Err("BUDGET_INVARIANT153".into());
    }
    let drop_start = cpu_ns();
    drop(engine);
    let tree_drop = cpu_ns() - drop_start;
    let source_alive = owner.upgrade().is_some();
    if source_alive {
        return Err("SOURCE_ARENA_STILL_OWNED153".into());
    }
    let q = observer.query.lock();
    let store = active.store.lock();
    let (charged, payload, model_bytes, origin_bytes) = store.charged();
    let stm = store.records.iter().filter(|r| r.tier == 0).count();
    let avoided_cpu: u64 = q.hits.iter().map(|h| h.avoided_cpu).sum();
    let hit_cpu: u64 = q.hits.iter().map(|h| h.own_cpu).sum();
    let mut mem = json!({
        "mode": format!("cpu154_{mode:?}"), "memory_admit":request.memory_admit, "generation": generation,
        "retirement_reason": "whole_arena_drop_after_observed_expansions",
        "rehydration_semantics": "demand_time_expansion_reconstruction",
        "representation": "owned_replay_exact_history_prefixes_and_complete_ordered_legal_support",
        "identity_semantics": "exact_initial_native_config_and_complete_typed_history_player_encoder_actions",
        "epoch_identity_semantics": "complete_model_bytes_once_per_query_then_interned_identity",
        "eligible": eligible_records, "miss": q.lookup_requests > 0 && q.hits.is_empty(),
        "lookup_requests": q.lookup_requests, "lookup_misses": q.misses, "rejected": q.rejected,
        "evaluator_requests": q.requests, "compatible_evaluator_hits": q.hits.len(),
        "restored_nodes": q.hits.len(), "restored_edges": q.hit_edges, "restored_depth": q.hit_depth,
        "reused_source_ids": q.hits.iter().map(|h| h.id).collect::<Vec<_>>(),
        "retired_nodes": retirement.retired, "retired_edges": retirement.edges,
        "retired_offpath_nodes": retirement.offpath, "structural_union_new_records": retirement.inserted,
        "retained_prefix_links": store.prefix_links(), "duplicate_records": retirement.duplicates,
        "epoch_forks": retirement.forks, "stale_seen": q.stale_demands,
        "revalidated_nodes": q.stale_demands, "stale_evaluator_hits": 0,
        "initial_live_visits": 0, "initial_live_w": 0, "initial_live_m2": 0,
        "historical_visits_imported": 0, "fresh_root_visits": root_visits,
        "source_arena_alive_after_drop": source_alive, "tt_enabled": true,
        "tt_slots_before_drop": tt_slots, "tt_reservation_floor_bytes": 20 * 1024 * 1024,
        "history_interner_charged_bytes": registry_bytes,
        "store_records": store.records.len(), "stm_records": stm, "ltm_records": store.records.len()-stm,
        "promotions": retirement.promotions, "evicted_records": retirement.evicted,
        "store_charged_bytes": charged, "store_payload_bytes": payload,
        "unique_retained_model_bytes": model_bytes, "unique_retained_origin_bytes": origin_bytes,
        "store_metadata_bytes": charged-payload-model_bytes-origin_bytes,
        "store_fixed_owner_bytes": Store153::<G::Move>::fixed_bytes(),
        "transient_journal_charged_bytes": retirement.journal_bytes,
        "max_store_bytes": store.limits.max_store_bytes, "max_records": store.limits.max_expanded_records,
        "max_stm_records": store.limits.stm_records, "max_ltm_records": store.limits.ltm_records,
        "byte_accounting": "fixed owner+Mutex/Arc metadata+owned Vec capacities+unique complete origin/model bytes; temporary journal separate; allocator overhead/RSS separate",
        "payoff_semantics": "historical paid-forward CPU minus this hit's own observed retrieval CPU; forecast proxy, not paired causal saving",
        "avoided_forward_cpu_proxy_ns": avoided_cpu, "hit_own_cpu_ns": hit_cpu,
        "hit_marginal_gain_proxy_ns": avoided_cpu as i128 - hit_cpu as i128,
        "shared_identity_cpu_ns": identity_cpu, "retirement_shared_cpu_ns": retirement.cpu,
        "gain_attribution": "each hit debited once; identity and retirement shared costs separate; no descendant debit assigned to root",
        "lookup_cpu_ns": q.lookup_cpu, "restore_cpu_ns": hit_cpu,
        "journal_cpu_ns": q.journal_cpu, "wrapper_overhead_cpu_ns": q.wrapper_cpu,
        "physical_forward_cpu_ns": q.physical_cpu,
        "capture_cpu_ns": retirement.cpu, "capture_wall_ns": retirement.wall,
        "search_cpu_ns": search_cpu, "search_wall_ns": search_wall,
        "timer_scope": "search includes evaluator/wrapper; lookup and journal are nested diagnostics, never additive cost components",
        "physical_budget_used": physical, "physical_cap": request.physical_cap,
        "logical_limit": request.logical_limit, "stop_reason": controller.reason(),
        "native_lifecycle_cpu_ns": cpu_ns()-native_cpu,
        "native_lifecycle_wall_ns": started.elapsed().as_nanos() as u64,
    });
    let features160 = std::env::var("QUARTZ160_FEATURES").as_deref() == Ok("table")
        || std::env::var("QUARTZ160_V").as_deref() == Ok("1") || v2_161();
    if fast160() || crate::mcts::memory152::hash160() || features160 || prior_temperature160().is_some()
        || deadline160() || root_minimum160() {
        mem["origin160"] = json!({
            "receipt_clocks": if fast160() && !mode.memory() { "omitted_fresh160" } else { "measured" },
            "root_identity": if fast160() && !mode.memory() { "interned_path_id160" } else { "history_vector_equality" },
            "history_hasher": if crate::mcts::memory152::hash160() { "fx160_deterministic" } else { "sip_random_state" },
            "features": if features160 { "table160_scratch" } else { "inherited" },
            "prior_temperature": prior_temperature160(),
            "deadline_poll": deadline160(), "root_minimum": root_minimum160()});
    }
    if robust161() || v2_161() || resident161() {
        mem["origin161"] = json!({"robust_deadline": robust161(), "v2_bundle": v2_161(),
            "allocator_residency": resident161(), "residency_applied": RESIDENCY161.get().copied()});
    }
    if tie.is_some() || crate::mcts::tie162::lazy_tt162() {
        mem["origin162"] = json!({"v3_bundle": crate::mcts::tie162::v3_162(),
            "lazy_tt": crate::mcts::tie162::lazy_tt162(), "tt_materialized_buckets": tt_buckets162,
            "tie_rule": tie.map(|t| t.name()), "decision": report162});
    }
    if crate::mcts::tie162::v4_163() || crate::mcts::tie162::tt_reuse163() || crate::mcts::tie162::lazy_prefetch163() {
        mem["origin163"] = json!({
            "v4_bundle": crate::mcts::tie162::v4_163(),
            "tt_reuse": crate::mcts::tie162::tt_reuse163(),
            "tt_lazy_prefetch": crate::mcts::tie162::lazy_prefetch163(),
            "tt_reused_buckets": tt_reused163,
        });
    }
    if crate::mcts::tie162::v5_164() || crate::mcts::tie162::v5_eb_165() || crate::mcts::tt::tt_profile164() {
        let (hits, puts, drops, evicts, live_bytes) = crate::mcts::tt::tt_pool_stats164();
        mem["origin164"] = json!({
            "v5_bundle": crate::mcts::tie162::v5_164(),
            "tt_pool_cap_bytes": crate::mcts::tt::tt_pool_cap_bytes164(),
            "tt_pool_live_bytes": live_bytes,
            "tt_pool_hits": hits,
            "tt_pool_puts": puts,
            "tt_pool_drops": drops,
            "tt_pool_cap_evicts": evicts,
        });
    }
    if crate::mcts::tie162::v5_eb_165() {
        mem["origin165"] = json!({
            "v5_eb_bundle": true,
            "tt_reuse": crate::mcts::tie162::tt_reuse163(),
            "tie_rule": tie.map(|t| t.name()),
        });
    }
    // Release locks, observer/evaluator and scratch memory before sampling the
    // declared post-stop tail. The returned payload's serialization is outer work.
    drop(store);
    drop(q);
    drop(observer);
    drop(scratch);
    let tail_end = cpu_ns();
    let budget_receipt = controller.receipt(tail_end, retirement.cpu, tree_drop);
    mem["native_lifecycle_cpu_ns"] = json!(tail_end - native_cpu);
    Ok(Search154 { budget: budget_receipt, root_action_scores: action_scores, common: Search152 {
        chosen,
        policy,
        root_value,
        root_eval: root_eval.policy,
        root_nn_value: root_eval.value,
        root_eval_source: if root_hit {
            "compatible_dormant_observation154"
        } else {
            "physical_root_forward"
        },
        value_target_type: if root_visits > 0 {
            "fresh_backup_mean"
        } else {
            "current_epoch_leaf_value"
        },
        fallback_type: if sum > 0 {
            "none"
        } else {
            "validated_current_epoch_prior"
        },
        iterations: stats.iterations,
        root_visits,
        evaluator_calls: physical,
        root_evaluator_calls: root_calls,
        revalidation_forwards: 0,
        memory: mem,
    }})
}
