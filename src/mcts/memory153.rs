//! Origin153: demand-time reconstruction of retired, replay-exact expansions.
//! Research-only serial path. No live arena reference or historical statistic is retained.
#[path = "memory154.rs"]
pub(crate) mod memory154;
#[path = "memory155.rs"]
pub(crate) mod memory155;
#[path = "memory156.rs"]
pub(crate) mod memory156;
use super::{config, cpu_ns, Evaluation, History152, Limits, Search152, GENERATION};
use crate::game::{EvalResult, Evaluator, GameState};
use crate::mcts::{
    expand::expand_with_result,
    node::atomic_f64_load,
    search::{SearchController, StopReason},
    MctsEngine,
};
use parking_lot::Mutex;
use serde_json::{json, Value};
use std::{
    collections::HashSet,
    hash::Hash,
    mem::size_of,
    sync::{
        atomic::{AtomicU32, AtomicU64, Ordering},
        Arc,
    },
    time::Instant,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode153 {
    Fresh,
    Lazy,
    Physical,
    Reinvest,
}
impl Mode153 {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        match s {
            "fresh153" => Some(Self::Fresh),
            "lazy153" => Some(Self::Lazy),
            "physical153" => Some(Self::Physical),
            "reinvest153" => Some(Self::Reinvest),
            _ => None,
        }
    }
    fn memory(self) -> bool {
        matches!(self, Self::Lazy | Self::Reinvest)
    }
    fn physical(self) -> bool {
        matches!(self, Self::Physical | Self::Reinvest)
    }
    pub(crate) fn semantics(self) -> &'static str {
        match self {
            Self::Fresh => "fresh153_history_exact_logical",
            Self::Lazy => "lazy153_demand_reconstruction_logical",
            Self::Physical => "physical153_root_inclusive_cap",
            Self::Reinvest => "reinvest153_demand_reconstruction_physical",
        }
    }
    pub(crate) fn logical_limit(self, budget: u32) -> u32 {
        if self.physical() {
            budget.saturating_mul(2)
        } else {
            budget
        }
    }
    pub(crate) fn physical_cap(self, budget: u32) -> Option<u64> {
        self.physical().then_some(u64::from(budget))
    }
}

struct Origin153 {
    id: u64,
    bytes: Arc<[u8]>,
}
struct Epoch153 {
    id: u64,
    bytes: Arc<[u8]>,
    encoder: u32,
    actions: usize,
}
#[derive(Clone)]
struct Record153<M> {
    id: u64,
    origin: Arc<Origin153>,
    epoch: Arc<Epoch153>,
    history: Vec<M>,
    player: i8,
    eval: Evaluation<M>,
    source_generation: u64,
    last: u64,
    last_use: u64,
    uses: u32,
    tier: u8,
    fast: f64,
    slow: f64,
    parent_record: Option<u64>,
}
impl<M> Record153<M> {
    fn heap_bytes(&self) -> usize {
        self.history.capacity() * size_of::<M>()
            + self.eval.policy.capacity() * size_of::<(M, f32)>()
    }
}
struct Store153<M> {
    limits: Limits,
    records: Vec<Record153<M>>,
    clock: u64,
    next_record: u64,
    next_origin: u64,
    next_epoch: u64,
}
pub(crate) struct Memory153<M> {
    store: Arc<Mutex<Store153<M>>>,
}
impl<M: Copy + Eq + Hash> Memory153<M> {
    pub(crate) fn new(limits: Limits) -> Self {
        Self {
            store: Arc::new(Mutex::new(Store153 {
                limits,
                records: Vec::new(),
                clock: 0,
                next_record: 1,
                next_origin: 1,
                next_epoch: 1,
            })),
        }
    }
}
impl<M: Copy + Eq + Hash> Store153<M> {
    fn fixed_bytes() -> usize {
        size_of::<Memory153<M>>() + size_of::<Mutex<Self>>() + 2 * size_of::<usize>()
    }
    // Equality of complete origin/model bytes is established once per query.
    // IDs subsequently select borrowed headers; hashes never authorize a hit.
    fn identities(
        &mut self,
        origin: Arc<[u8]>,
        bytes: Arc<[u8]>,
        encoder: u32,
        actions: usize,
    ) -> (Arc<Origin153>, Arc<Epoch153>) {
        let mut seen = HashSet::new();
        let known_origin = self.records.iter().find_map(|r| {
            (seen.insert(r.origin.id) && r.origin.bytes.as_ref() == origin.as_ref())
                .then(|| r.origin.clone())
        });
        let origin = known_origin.unwrap_or_else(|| {
            let id = self.next_origin;
            self.next_origin += 1;
            Arc::new(Origin153 { id, bytes: origin })
        });
        seen.clear();
        let known_epoch = self.records.iter().find_map(|r| {
            (seen.insert(r.epoch.id)
                && r.epoch.encoder == encoder
                && r.epoch.actions == actions
                && r.epoch.bytes.as_ref() == bytes.as_ref())
            .then(|| r.epoch.clone())
        });
        let epoch = known_epoch.unwrap_or_else(|| {
            let id = self.next_epoch;
            self.next_epoch += 1;
            Arc::new(Epoch153 {
                id,
                bytes,
                encoder,
                actions,
            })
        });
        (origin, epoch)
    }
    fn charged(&self) -> (usize, usize, usize, usize) {
        let payload: usize = self.records.iter().map(Record153::heap_bytes).sum();
        let mut origins = HashSet::new();
        let mut epochs = HashSet::new();
        let mut origin_bytes = 0;
        let mut model_bytes = 0;
        for r in &self.records {
            if origins.insert(r.origin.id) {
                origin_bytes +=
                    size_of::<Origin153>() + 4 * size_of::<usize>() + r.origin.bytes.len();
            }
            if epochs.insert(r.epoch.id) {
                model_bytes += size_of::<Epoch153>() + 4 * size_of::<usize>() + r.epoch.bytes.len();
            }
        }
        let total = Self::fixed_bytes()
            + self.records.capacity() * size_of::<Record153<M>>()
            + payload
            + origin_bytes
            + model_bytes;
        (total, payload, model_bytes, origin_bytes)
    }
    fn enforce_caps(&mut self) -> usize {
        let mut evicted = 0;
        loop {
            let stm = self.records.iter().filter(|r| r.tier == 0).count();
            let ltm = self.records.len() - stm;
            let over_tier = if stm > self.limits.stm_records {
                Some(0)
            } else if ltm > self.limits.ltm_records {
                Some(1)
            } else {
                None
            };
            if self.records.is_empty() {
                self.records.shrink_to_fit();
                break;
            }
            if over_tier.is_none()
                && self.records.len() <= self.limits.max_expanded_records
                && self.charged().0 <= self.limits.max_store_bytes
            {
                break;
            }
            let victim = self
                .records
                .iter()
                .enumerate()
                .filter(|(_, r)| over_tier.map_or(true, |tier| r.tier == tier))
                .min_by(|(_, a), (_, b)| {
                    if a.tier == 0 && b.tier == 0 {
                        a.last.cmp(&b.last).then(a.id.cmp(&b.id))
                    } else {
                        (a.fast + a.slow)
                            .total_cmp(&(b.fast + b.slow))
                            .then(a.last.cmp(&b.last))
                            .then(a.id.cmp(&b.id))
                    }
                })
                .map(|(i, _)| i)
                .unwrap();
            self.records.remove(victim);
            self.records.shrink_to_fit();
            evicted += 1;
        }
        evicted
    }
    fn same_key(a: &Record153<M>, b: &Record153<M>) -> bool {
        a.origin.id == b.origin.id
            && a.epoch.id == b.epoch.id
            && a.history == b.history
            && a.player == b.player
    }
    fn same_eval(a: &Evaluation<M>, b: &Evaluation<M>) -> bool {
        a.value.to_bits() == b.value.to_bits()
            && a.policy.len() == b.policy.len()
            && a.policy
                .iter()
                .zip(&b.policy)
                .all(|((m, p), (n, q))| m == n && p.to_bits() == q.to_bits())
    }
    fn admit(&mut self, mut record: Record153<M>) -> Result<(bool, bool), String> {
        if let Some(old) = self
            .records
            .iter_mut()
            .find(|old| Self::same_key(old, &record))
        {
            if !Self::same_eval(&old.eval, &record.eval) {
                return Err("EXACT_ORDERED_EVALUATOR_CONFLICT153".into());
            }
            // Historical timing remains evidence from a paid physical request.
            // Merge preserves the single payload owner, tier, and inter-query uses.
            old.last = self.clock;
            return Ok((false, false));
        }
        record.id = self.next_record;
        self.next_record += 1;
        record.last = self.clock;
        let fork = record.parent_record.is_some();
        self.records.push(record);
        Ok((true, fork))
    }
    fn used(&mut self, id: u64, query: u64, payoff: f64) -> bool {
        let Some(r) = self.records.iter_mut().find(|r| r.id == id) else {
            return false;
        };
        if r.last_use != query {
            r.uses += 1;
            r.last_use = query;
        }
        r.last = query;
        r.fast = 0.75 * r.fast + 0.25 * payoff;
        r.slow = (31.0 * r.slow + payoff) / 32.0;
        if r.tier == 0 && r.uses >= 2 && r.fast > 0.0 && r.slow > 0.0 {
            r.tier = 1;
            true
        } else {
            false
        }
    }
    fn prefix_links(&self) -> usize {
        self.records
            .iter()
            .filter(|r| {
                !r.history.is_empty()
                    && self.records.iter().any(|p| {
                        p.origin.id == r.origin.id
                            && p.epoch.id == r.epoch.id
                            && p.history.len() + 1 == r.history.len()
                            && r.history.starts_with(&p.history)
                            && p.eval
                                .policy
                                .iter()
                                .any(|(m, _)| Some(m) == r.history.last())
                    })
            })
            .count()
    }
}
struct Hit153 {
    id: u64,
    avoided_cpu: u64,
    own_cpu: u64,
}
struct Query153<M> {
    journal: Vec<Record153<M>>,
    hits: Vec<Hit153>,
    root_eval: Option<Evaluation<M>>,
    root_hit: bool,
    requests: u64,
    lookup_requests: u64,
    misses: u64,
    rejected: u64,
    stale_demands: u64,
    hit_edges: usize,
    hit_depth: usize,
    lookup_cpu: u64,
    wrapper_cpu: u64,
    physical_cpu: u64,
    journal_cpu: u64,
    captured_edges: usize,
    error: Option<String>,
}
impl<M> Default for Query153<M> {
    fn default() -> Self {
        Self {
            journal: Vec::new(),
            hits: Vec::new(),
            root_eval: None,
            root_hit: false,
            requests: 0,
            lookup_requests: 0,
            misses: 0,
            rejected: 0,
            stale_demands: 0,
            hit_edges: 0,
            hit_depth: 0,
            lookup_cpu: 0,
            wrapper_cpu: 0,
            physical_cpu: 0,
            journal_cpu: 0,
            captured_edges: 0,
            error: None,
        }
    }
}
struct Observer153<G: GameState> {
    inner: Arc<dyn Evaluator<G>>,
    store: Arc<Mutex<Store153<G::Move>>>,
    origin: Arc<Origin153>,
    epoch: Arc<Epoch153>,
    root_history: Vec<G::Move>,
    query_id: u64,
    generation: u64,
    mode: Mode153,
    capture_limit: usize,
    restore_limit: usize,
    calls: Arc<AtomicU64>,
    query: Mutex<Query153<G::Move>>,
}
fn full_support<G: GameState>(s: &G, eval: &Evaluation<G::Move>) -> bool {
    if !eval.value.is_finite() || eval.policy.iter().any(|(_, p)| !p.is_finite()) {
        return false;
    }
    let legal = s.legal_moves();
    let support: HashSet<_> = eval.policy.iter().map(|(m, _)| *m).collect();
    support.len() == eval.policy.len()
        && legal.len() == support.len()
        && legal.iter().all(|m| support.contains(m))
}
/// Origin160 switch `QUARTZ160_FAST=1` (or `QUARTZ160_V=1`): in the fresh arm the
/// observer reads no receipt clocks and identifies the query root by its interned
/// path id. Fresh queries journal nothing, so the omitted clocks reach receipts only.
pub(crate) fn fast160() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("QUARTZ160_FAST").as_deref() == Ok("1")
            || std::env::var("QUARTZ160_V").as_deref() == Ok("1")
            || memory154::v2_161()
    })
}
/// Origin160 switch `QUARTZ160_PRIOR_TEMPERATURE=tau`: the priors handed to the search
/// become p^(1/tau)/Z; receipts keep the untempered network output. tau = 1 is identity.
pub(crate) fn prior_temperature160() -> Option<f64> {
    static TAU: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    *TAU.get_or_init(|| match std::env::var("QUARTZ160_PRIOR_TEMPERATURE") {
        Err(_) => None,
        Ok(s) => {
            let tau: f64 = s.parse().expect("QUARTZ160_PRIOR_TEMPERATURE must be a positive number");
            assert!(tau.is_finite() && tau > 0.0, "QUARTZ160_PRIOR_TEMPERATURE must be positive");
            if tau == 1.0 { None } else { Some(tau) }
        }
    })
}
fn temper160<M>(policy: &mut [(M, f32)]) {
    let Some(tau) = prior_temperature160() else { return };
    let inv = 1.0 / tau;
    let mut total = 0.0f64;
    let mut weights = Vec::with_capacity(policy.len());
    for (_, p) in policy.iter() {
        let w = if *p > 0.0 { (f64::from(*p).ln() * inv).exp() } else { 0.0 };
        total += w;
        weights.push(w);
    }
    assert!(total > 0.0 && total.is_finite(), "tempered prior has no mass160");
    for ((_, p), w) in policy.iter_mut().zip(weights) {
        *p = (w / total) as f32;
    }
}
impl<G: GameState> Observer153<G> {
    fn evaluate_fresh160(&self, s: &History152<G>) -> EvalResult<G::Move> {
        let is_root = s.path_id() == 1;
        let mut result = self.inner.evaluate(&s.inner);
        self.calls.fetch_add(1, Ordering::Relaxed);
        {
            let mut q = self.query.lock();
            q.requests += 1;
            if is_root {
                q.root_eval = Some(Evaluation { policy: result.policy.clone(), value: result.value, cpu: 0 });
                q.root_hit = false;
            }
            if s.eval_encoder_revision() != self.epoch.encoder || s.num_actions() != self.epoch.actions {
                q.error = Some("ENCODER_ACTION_CONTRACT_CHANGED153".into());
            }
        }
        temper160(&mut result.policy);
        result
    }
}
impl<G: GameState> Evaluator<History152<G>> for Observer153<G> {
    fn evaluate(&self, s: &History152<G>) -> EvalResult<G::Move> {
        if !self.mode.memory() && fast160() {
            return self.evaluate_fresh160(s);
        }
        let started = cpu_ns();
        let history = s.history();
        let player = s.current_player();
        let is_root = history == self.root_history;
        let may_lookup = self.mode.memory() && self.query.lock().hits.len() < self.restore_limit;
        let mut candidate = None;
        let mut parent_record = None;
        let lookup_start = cpu_ns();
        if may_lookup {
            let store = self.store.lock();
            // Inspect borrowed exact headers before cloning the demanded payload.
            if let Some(r) = store.records.iter().find(|r| {
                r.origin.id == self.origin.id
                    && r.epoch.id == self.epoch.id
                    && r.player == player
                    && r.history == history
            }) {
                candidate = Some((r.id, r.eval.clone()));
            } else {
                parent_record = store
                    .records
                    .iter()
                    .filter(|r| {
                        r.origin.id == self.origin.id
                            && r.epoch.id != self.epoch.id
                            && r.player == player
                            && r.history == history
                    })
                    .max_by_key(|r| r.last)
                    .map(|r| r.id);
            }
        }
        let lookup_cpu = cpu_ns() - lookup_start;
        let mut rejected = false;
        if candidate
            .as_ref()
            .is_some_and(|(_, e)| !full_support(&s.inner, e))
        {
            candidate = None;
            rejected = true;
        }
        let hit_id = candidate.as_ref().map(|(id, _)| *id);
        let (evaluation, physical_cpu) = if let Some((_, evaluation)) = candidate {
            (evaluation, 0)
        } else {
            let physical_start = cpu_ns();
            let result = self.inner.evaluate(&s.inner);
            let elapsed = cpu_ns() - physical_start;
            self.calls.fetch_add(1, Ordering::Relaxed);
            (
                Evaluation {
                    policy: result.policy,
                    value: result.value,
                    cpu: elapsed,
                },
                elapsed,
            )
        };
        let mut result = EvalResult {
            policy: evaluation.policy.clone(),
            value: evaluation.value,
        };
        temper160(&mut result.policy);
        let journal_start = cpu_ns();
        let mut q = self.query.lock();
        q.requests += 1;
        q.lookup_requests += u64::from(may_lookup);
        q.lookup_cpu += lookup_cpu;
        q.misses += u64::from(may_lookup && hit_id.is_none());
        q.rejected += u64::from(rejected);
        q.stale_demands += u64::from(parent_record.is_some() && hit_id.is_none());
        if is_root {
            q.root_eval = Some(evaluation.clone());
            q.root_hit = hit_id.is_some();
        }
        if s.eval_encoder_revision() != self.epoch.encoder || s.num_actions() != self.epoch.actions
        {
            q.error = Some("ENCODER_ACTION_CONTRACT_CHANGED153".into());
        }
        if self.mode.memory() && q.journal.len() < self.capture_limit {
            if hit_id.is_some() || full_support(&s.inner, &evaluation) {
                q.captured_edges += evaluation.policy.len();
                q.journal.push(Record153 {
                    id: 0,
                    origin: self.origin.clone(),
                    epoch: self.epoch.clone(),
                    history,
                    player,
                    eval: evaluation.clone(),
                    source_generation: self.generation,
                    last: self.query_id,
                    last_use: 0,
                    uses: 0,
                    tier: 0,
                    fast: 0.0,
                    slow: 0.0,
                    parent_record,
                });
            } else {
                q.error = Some("INCOMPLETE_TYPED_OUTGOING_SUPPORT153".into());
            }
        }
        q.journal_cpu += cpu_ns() - journal_start;
        if let Some(id) = hit_id {
            q.hit_edges += evaluation.policy.len();
            q.hit_depth = q
                .hit_depth
                .max(s.history().len().saturating_sub(self.root_history.len()));
            q.hits.push(Hit153 {
                id,
                avoided_cpu: evaluation.cpu,
                own_cpu: 0,
            });
        }
        let own_cpu = (cpu_ns() - started).saturating_sub(physical_cpu);
        q.wrapper_cpu += own_cpu;
        q.physical_cpu += physical_cpu;
        if hit_id.is_some() {
            q.hits.last_mut().unwrap().own_cpu = own_cpu;
        }
        result
    }
}

struct Initialized153<G: GameState> {
    engine: MctsEngine<History152<G>>,
    observer: Arc<Observer153<G>>,
    identity_cpu: u64,
    eligible_records: usize,
}
fn initialize153<G: GameState>(
    state: &G,
    history: &[G::Move],
    eval: Arc<dyn Evaluator<G>>,
    bytes: Arc<[u8]>,
    origin: Arc<[u8]>,
    seed: u64,
    mode: Mode153,
    memory: &Memory153<G::Move>,
    exclude: Option<G::Move>,
    diagnostic: bool,
) -> Result<Initialized153<G>, String> {
    let identity_start = cpu_ns();
    let (query_id, scope, epoch, capture_limit, restore_limit, eligible_records) = {
        let mut store = memory.store.lock();
        if store.limits.max_store_bytes < Store153::<G::Move>::fixed_bytes() {
            return Err("MEMORY153_CAP_BELOW_FIXED_OWNER_BYTES".into());
        }
        store.clock += 1;
        let (scope, epoch) = store.identities(
            origin,
            bytes,
            state.eval_encoder_revision(),
            state.num_actions(),
        );
        let eligible = if mode.memory() {
            store
                .records
                .iter()
                .filter(|r| {
                    r.origin.id == scope.id
                        && r.epoch.id == epoch.id
                        && r.history.starts_with(history)
                })
                .count()
        } else {
            0
        };
        (
            store.clock,
            scope,
            epoch,
            store.limits.capture_limit,
            store.limits.restore_limit,
            eligible,
        )
    };
    let identity_cpu = cpu_ns() - identity_start;
    let generation = GENERATION.fetch_add(1, Ordering::Relaxed);
    let observer = Arc::new(Observer153 {
        inner: eval,
        store: memory.store.clone(),
        origin: scope,
        epoch,
        root_history: history.to_vec(),
        query_id,
        generation,
        mode,
        capture_limit,
        restore_limit,
        calls: Arc::new(AtomicU64::new(0)),
        query: Mutex::new(Query153::default()),
    });
    let evaluator: Arc<dyn Evaluator<History152<G>>> = observer.clone();
    let base = History152::new(state.clone(), history.to_vec());
    let mut cfg = config(seed);
    if diagnostic {
        cfg.root_forced_win = false;
    }
    let engine = MctsEngine::new_unexpanded152(base.clone(), evaluator, cfg);
    let mut root_result = engine.evaluator.evaluate(&base);
    // Diagnostic-only active cut. The journal has the complete original payload;
    // a partial root policy is never admitted as a complete legal observation.
    if let Some(excluded) = exclude {
        root_result.policy.retain(|(m, _)| *m != excluded);
        let total: f32 = root_result.policy.iter().map(|(_, p)| p.max(0.0)).sum();
        if root_result.policy.is_empty() || !total.is_finite() || total <= 0.0 {
            return Err("CANNOT_EXCLUDE_FINAL_ACTIVE_BRANCH153".into());
        }
        for (_, p) in &mut root_result.policy {
            *p = p.max(0.0) / total;
        }
    }
    expand_with_result(&engine.root, &base, root_result, &engine.tt, None);
    if engine.root.n_total.load(Ordering::Relaxed) != 0
        || atomic_f64_load(&engine.root.w_total) != 0.0
        || engine.root.read_edges().iter().any(|e| {
            e.n.load(Ordering::Relaxed) != 0
                || atomic_f64_load(&e.w) != 0.0
                || atomic_f64_load(&e.m2) != 0.0
        })
    {
        return Err("NONFRESH_INITIAL_STATISTICS153".into());
    }
    Ok(Initialized153 {
        engine,
        observer,
        identity_cpu,
        eligible_records,
    })
}
struct Budget153 {
    physical_cap: Option<u64>,
    logical_limit: u32,
    calls: Arc<AtomicU64>,
    last_visits: AtomicU32,
}
impl Budget153 {
    fn new(mode: Mode153, budget: u32, calls: Arc<AtomicU64>) -> Self {
        Self {
            physical_cap: mode.physical_cap(budget),
            logical_limit: mode.logical_limit(budget),
            calls,
            last_visits: AtomicU32::new(0),
        }
    }
    fn reason(&self) -> &'static str {
        if self
            .physical_cap
            .is_some_and(|cap| self.calls.load(Ordering::Relaxed) >= cap)
        {
            "physical_evaluator_cap"
        } else if self.physical_cap.is_some() {
            "logical_safety_cap"
        } else {
            "logical_iteration_cap"
        }
    }
}
impl SearchController for Budget153 {
    fn should_stop(&self, root_visits: u32, _: u64) -> bool {
        self.last_visits.store(root_visits, Ordering::Relaxed);
        root_visits >= self.logical_limit
            || self
                .physical_cap
                .is_some_and(|cap| self.calls.load(Ordering::Relaxed) >= cap)
    }
    fn needs_elapsed_ms(&self) -> bool {
        false
    }
    // No hint: all four arms use the same native polling loop.
    fn stop_reason(&self) -> StopReason {
        StopReason::BudgetExhausted {
            iterations: self.last_visits.load(Ordering::Relaxed),
        }
    }
}
struct Retirement153 {
    inserted: usize,
    duplicates: usize,
    forks: usize,
    evicted: usize,
    promotions: usize,
    retired: usize,
    edges: usize,
    offpath: usize,
    cpu: u64,
    wall: u64,
    journal_bytes: usize,
}
fn retire153<G: GameState>(
    observer: &Observer153<G>,
    chosen: Option<G::Move>,
) -> Result<Retirement153, String> {
    let started = Instant::now();
    let cpu = cpu_ns();
    let mut q = observer.query.lock();
    if let Some(error) = &q.error {
        return Err(error.clone());
    }
    let journal_bytes = q.journal.capacity() * size_of::<Record153<G::Move>>()
        + q.journal.iter().map(Record153::heap_bytes).sum::<usize>()
        + q.hits.capacity() * size_of::<Hit153>();
    let retired = q.journal.len();
    let edges = q.captured_edges;
    let offpath = q
        .journal
        .iter()
        .filter(|r| {
            r.history.len() > observer.root_history.len()
                && chosen.is_some_and(|m| r.history[observer.root_history.len()] != m)
        })
        .count();
    let mut store = observer.store.lock();
    // Preflight duplicate conflicts before changing durable payloads.
    for (i, r) in q.journal.iter().enumerate() {
        let old = store
            .records
            .iter()
            .chain(q.journal[..i].iter())
            .find(|old| Store153::same_key(old, r));
        if old.is_some_and(|old| !Store153::same_eval(&old.eval, &r.eval)) {
            return Err("EXACT_ORDERED_EVALUATOR_CONFLICT153".into());
        }
    }
    let mut promotions = 0;
    for hit in &q.hits {
        if store.used(
            hit.id,
            observer.query_id,
            hit.avoided_cpu as f64 - hit.own_cpu as f64,
        ) {
            promotions += 1;
        }
    }
    let mut inserted = 0;
    let mut duplicates = 0;
    let mut forks = 0;
    for r in q.journal.drain(..) {
        let (new, fork) = store.admit(r)?;
        inserted += usize::from(new);
        duplicates += usize::from(!new);
        forks += usize::from(fork);
    }
    let evicted = store.enforce_caps();
    let counts = store.records.iter().filter(|r| r.tier == 0).count();
    if store.charged().0 > store.limits.max_store_bytes
        || store.records.len() > store.limits.max_expanded_records
        || counts > store.limits.stm_records
        || store.records.len() - counts > store.limits.ltm_records
    {
        return Err("POST_TRANSACTION_MEMORY_CAP153".into());
    }
    Ok(Retirement153 {
        inserted,
        duplicates,
        forks,
        evicted,
        promotions,
        retired,
        edges,
        offpath,
        cpu: cpu_ns() - cpu,
        wall: started.elapsed().as_nanos() as u64,
        journal_bytes,
    })
}
pub(crate) fn search153<G: GameState>(
    state: &G,
    history: &[G::Move],
    eval: Arc<dyn Evaluator<G>>,
    bytes: Arc<[u8]>,
    origin: Arc<[u8]>,
    seed: u64,
    budget: u32,
    mode: Mode153,
    memory: &mut Memory153<G::Move>,
) -> Result<Search152<G::Move>, String> {
    if budget == 0 || budget > 4096 {
        return Err("B153 must be 1..4096".into());
    }
    if state.is_terminal() {
        return Ok(Search152 {
            chosen: None,
            policy: vec![],
            root_value: state.outcome(),
            root_eval: vec![],
            root_nn_value: state.outcome(),
            root_eval_source: "native_terminal",
            value_target_type: "native_terminal_exact",
            fallback_type: "terminal_none",
            iterations: 0,
            root_visits: 0,
            evaluator_calls: 0,
            root_evaluator_calls: 0,
            revalidation_forwards: 0,
            memory: json!({
                "mode": format!("{mode:?}"), "initial_live_visits": 0,
                "initial_live_w": 0, "initial_live_m2": 0, "historical_visits_imported": 0,
                "stale_evaluator_hits": 0, "promotions": 0, "epoch_forks": 0,
                "physical_cap": mode.physical_cap(budget),
                "logical_limit": mode.logical_limit(budget), "stop_reason": "native_terminal",
            }),
        });
    }
    let started = Instant::now();
    let native_cpu = cpu_ns();
    let initialized = initialize153(
        state, history, eval, bytes, origin, seed, mode, memory, None, false,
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
    let mut controller = Budget153::new(mode, budget, observer.calls.clone());
    if mode
        .physical_cap(budget)
        .is_some_and(|cap| root_calls > cap)
    {
        return Err("ROOT_EXCEEDS_PHYSICAL_CAP153".into());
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
    let chosen = engine.best_move();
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
    let registry_bytes = engine.root_state().registry.lock().charged_bytes();
    // All durable records were observed at actual expansion requests. No graph
    // traversal, speculative successor replay, or eager child publication occurs.
    let retirement = retire153(&observer, chosen)?;
    let physical = observer.calls.load(Ordering::Relaxed);
    if physical > mode.physical_cap(budget).unwrap_or(u64::MAX)
        || stats.iterations > mode.logical_limit(budget)
    {
        return Err("BUDGET_INVARIANT153".into());
    }
    drop(engine);
    let source_alive = owner.upgrade().is_some();
    if source_alive {
        return Err("SOURCE_ARENA_STILL_OWNED153".into());
    }
    let q = observer.query.lock();
    let store = memory.store.lock();
    let (charged, payload, model_bytes, origin_bytes) = store.charged();
    let stm = store.records.iter().filter(|r| r.tier == 0).count();
    let avoided_cpu: u64 = q.hits.iter().map(|h| h.avoided_cpu).sum();
    let hit_cpu: u64 = q.hits.iter().map(|h| h.own_cpu).sum();
    let mem = json!({
        "mode": format!("{mode:?}"), "generation": generation,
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
        "physical_budget_used": physical, "physical_cap": mode.physical_cap(budget),
        "logical_limit": mode.logical_limit(budget), "stop_reason": controller.reason(),
        "native_lifecycle_cpu_ns": cpu_ns()-native_cpu,
        "native_lifecycle_wall_ns": started.elapsed().as_nanos() as u64,
    });
    Ok(Search152 {
        chosen,
        policy,
        root_value,
        root_eval: root_eval.policy,
        root_nn_value: root_eval.value,
        root_eval_source: if root_hit {
            "compatible_dormant_observation153"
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
    })
}

pub(crate) fn lifecycle153<G: GameState>(
    state: &G,
    history: &[G::Move],
    eval: Arc<dyn Evaluator<G>>,
    bytes: Arc<[u8]>,
    origin: Arc<[u8]>,
    seed: u64,
    prefix: u32,
    dormant: u32,
    wake: u32,
) -> Result<Value, String>
where
    usize: From<G::Move>,
{
    // This isolated proof diagnostic may recall each of its at most256
    // captured observations once. Search153's default32 and public limit128
    // remain unchanged; this larger diagnostic budget is exposed in the receipt.
    lifecycle153_bounded(
        state, history, eval, bytes, origin, seed, prefix, dormant, wake, 256,
    )
}

fn lifecycle153_bounded<G: GameState>(
    state: &G,
    history: &[G::Move],
    eval: Arc<dyn Evaluator<G>>,
    bytes: Arc<[u8]>,
    origin: Arc<[u8]>,
    seed: u64,
    prefix: u32,
    dormant: u32,
    wake: u32,
    recall_limit: usize,
) -> Result<Value, String>
where
    usize: From<G::Move>,
{
    if state.is_terminal() {
        return Err("lifecycle153 needs a nonterminal state".into());
    }
    let started = Instant::now();
    let cpu = cpu_ns();
    let limits = Limits {
        max_expanded_records: 512,
        max_store_bytes: 16 * 1024 * 1024,
        stm_records: 256,
        ltm_records: 256,
        capture_limit: 256,
        restore_limit: recall_limit,
    };
    let memory = Memory153::new(limits);
    let first = initialize153(
        state,
        history,
        eval.clone(),
        bytes.clone(),
        origin.clone(),
        seed,
        Mode153::Lazy,
        &memory,
        None,
        true,
    )?;
    let owner1 = Arc::downgrade(&first.engine.tt);
    let gen1 = first.observer.generation;
    let mut ctrl = Budget153::new(Mode153::Lazy, prefix, first.observer.calls.clone());
    let prefix_stats = first.engine.run(&mut ctrl);
    let chosen_before = first.engine.best_move();
    let active_before: Vec<_> = first
        .engine
        .root
        .read_edges()
        .iter()
        .map(|e| usize::from(e.mv))
        .collect();
    let target = {
        let q = first.observer.query.lock();
        first
            .engine
            .root
            .read_edges()
            .iter()
            .filter(|e| {
                chosen_before != Some(e.mv)
                    && e.child.is_expanded()
                    && e.child.materialized_count() > 0
                    && e.n.load(Ordering::Relaxed) > 0
                    && q.journal.iter().any(|r| {
                        r.history.len() == history.len() + 1
                            && r.history.starts_with(history)
                            && r.history.last() == Some(&e.mv)
                    })
            })
            .min_by_key(|e| e.n.load(Ordering::Relaxed))
            .map(|e| e.mv)
    }
    .ok_or("NOT_APPLICABLE153: prefix did not observe an expanded offpath branch")?;
    retire153(&first.observer, chosen_before)?;
    let (cut_ids, target_id, expected_policy, retired_edges) = {
        let store = memory.store.lock();
        let cut: Vec<_> = store
            .records
            .iter()
            .filter(|r| {
                r.source_generation == gen1
                    && r.history.len() > history.len()
                    && r.history.starts_with(history)
                    && r.history[history.len()] == target
            })
            .collect();
        let target_record = cut
            .iter()
            .find(|r| r.history.len() == history.len() + 1)
            .ok_or("RETIRED_TARGET_RECORD_MISSING153")?;
        (
            cut.iter().map(|r| r.id).collect::<Vec<_>>(),
            target_record.id,
            target_record.eval.policy.clone(),
            cut.iter().map(|r| r.eval.policy.len()).sum::<usize>(),
        )
    };
    let calls1 = first.observer.calls.load(Ordering::Relaxed);
    drop(first);
    let source_alive = owner1.upgrade().is_some();
    let owned_after_source_drop = cut_ids
        .iter()
        .all(|id| memory.store.lock().records.iter().any(|r| r.id == *id));
    if source_alive || !owned_after_source_drop {
        return Err("SOURCE_RETIREMENT_FAILED153".into());
    }

    let middle = initialize153(
        state,
        history,
        eval.clone(),
        bytes.clone(),
        origin.clone(),
        seed,
        Mode153::Lazy,
        &memory,
        Some(target),
        true,
    )?;
    let owner2 = Arc::downgrade(&middle.engine.tt);
    let gen2 = middle.observer.generation;
    let active_dormant: Vec<_> = middle
        .engine
        .root
        .read_edges()
        .iter()
        .map(|e| usize::from(e.mv))
        .collect();
    if active_dormant.contains(&usize::from(target)) {
        return Err("RETIRED_BRANCH_STILL_ACTIVE153".into());
    }
    let mut ctrl = Budget153::new(Mode153::Lazy, dormant, middle.observer.calls.clone());
    let dormant_stats = middle.engine.run(&mut ctrl);
    if middle.observer.query.lock().journal.iter().any(|r| {
        r.history.len() > history.len()
            && r.history.starts_with(history)
            && r.history[history.len()] == target
    }) {
        return Err("DORMANT_BRANCH_WAS_TRAVERSED153".into());
    }
    retire153(&middle.observer, middle.engine.best_move())?;
    let calls2 = middle.observer.calls.load(Ordering::Relaxed);
    drop(middle);
    let dormant_alive = owner2.upgrade().is_some();
    let target_still_owned = memory
        .store
        .lock()
        .records
        .iter()
        .any(|r| r.id == target_id);
    if dormant_alive || !target_still_owned {
        return Err("DORMANT_RETIREMENT_FAILED153".into());
    }

    let last = initialize153(
        state,
        history,
        eval,
        bytes,
        origin,
        seed,
        Mode153::Lazy,
        &memory,
        None,
        true,
    )?;
    let owner3 = Arc::downgrade(&last.engine.tt);
    let gen3 = last.observer.generation;
    let active_after: Vec<_> = last
        .engine
        .root
        .read_edges()
        .iter()
        .map(|e| usize::from(e.mv))
        .collect();
    let target_edge = last
        .engine
        .root
        .read_edges()
        .iter()
        .find(|e| e.mv == target)
        .ok_or("WAKE_ROOT_SUPPORT_MISSING153")?;
    let target_node = target_edge.child;
    let initial_root_visits = last.engine.root.n_total.load(Ordering::Relaxed);
    let initial_expanded = target_node.is_expanded();
    if initial_root_visits != 0
        || initial_expanded
        || target_edge.n.load(Ordering::Relaxed) != 0
        || atomic_f64_load(&target_edge.w) != 0.0
        || atomic_f64_load(&target_edge.m2) != 0.0
    {
        return Err("WAKE_WAS_EAGER_OR_IMPORTED_STATISTICS153".into());
    }
    let mut first_touch = None;
    let mut first_touch_fresh = false;
    let mut first_touch_candidates = 0;
    let mut first_touch_materialized = 0;
    let mut first_touch_hits = 0;
    for i in 1..=wake {
        // Ordinary native PUCT selects the branch. No direct expand or forced
        // target evaluation is allowed in the wake loop.
        last.engine.iterate();
        if first_touch.is_none() && target_node.is_expanded() {
            first_touch = Some(i);
            let edges = target_node.read_edges();
            let candidates = target_node
                .candidates
                .get()
                .ok_or("MISSING_RECONSTRUCTED_CANDIDATES153")?;
            first_touch_candidates = candidates.len();
            first_touch_materialized = edges.len();
            // The active153 configuration has pw=None. Keep the full-edge
            // assertion, and additionally inspect the complete candidate payload.
            // Each prior must match ordinary expansion's nonnegative clamp.
            let support_matches = candidates.len() == expected_policy.len()
                && edges.len() == expected_policy.len()
                && expected_policy.iter().all(|(m, p)| {
                    candidates
                        .iter()
                        .any(|(x, q)| *x == *m && q.to_bits() == p.max(0.0).to_bits())
                })
                && edges
                    .iter()
                    .zip(candidates.iter())
                    .all(|(e, (m, p))| e.mv == *m && e.p.to_bits() == p.to_bits());
            first_touch_fresh = edges.iter().all(|e| {
                e.n.load(Ordering::Relaxed) == 0
                    && atomic_f64_load(&e.w) == 0.0
                    && atomic_f64_load(&e.m2) == 0.0
            });
            let recalled_target = last
                .observer
                .query
                .lock()
                .hits
                .iter()
                .any(|h| h.id == target_id);
            first_touch_hits = last.observer.query.lock().hits.len();
            if !support_matches
                || !first_touch_fresh
                || !recalled_target
                || target_edge.n.load(Ordering::Relaxed) != 1
            {
                let facts=format!(
                    "support_matches={support_matches} expected_support={} candidates={} materialized={} fresh={first_touch_fresh} source_hit={recalled_target} edge_visits={} hits={first_touch_hits} restore_limit={} first_touch={i} target={target:?} source_id={target_id}",
                    expected_policy.len(), candidates.len(), edges.len(),
                    target_edge.n.load(Ordering::Relaxed), last.observer.restore_limit,
                );
                // Budget exhaustion must not masquerade as a structural error,
                // and it must never be counted as successful dormant recall.
                if support_matches
                    && first_touch_fresh
                    && !recalled_target
                    && target_edge.n.load(Ordering::Relaxed) == 1
                    && first_touch_hits >= last.observer.restore_limit
                {
                    return Err(format!(
                        "NOT_APPLICABLE153: diagnostic_recall_quota_exhausted {facts}"
                    ));
                }
                return Err(format!("FIRST_TOUCH_RECONSTRUCTION_FAILED153 {facts}"));
            }
        }
    }
    let visits = target_edge.n.load(Ordering::Relaxed);
    let restored = last
        .observer
        .query
        .lock()
        .hits
        .iter()
        .filter(|h| cut_ids.contains(&h.id))
        .count();
    if first_touch.is_none() || visits == 0 || restored == 0 {
        return Err(
            "NOT_APPLICABLE153: wake budget did not naturally revisit the retired cut".into(),
        );
    }
    let chosen = last.engine.best_move().map(usize::from);
    let final_policy: Vec<_> = last
        .engine
        .root
        .read_edges()
        .iter()
        .map(|e| json!({"move_id":usize::from(e.mv),"visits":e.n.load(Ordering::Relaxed)}))
        .collect();
    retire153(&last.observer, last.engine.best_move())?;
    let calls3 = last.observer.calls.load(Ordering::Relaxed);
    let wake_hits = last.observer.query.lock().hits.len();
    let (charged_bytes, stored_records) = {
        let store = memory.store.lock();
        (store.charged().0, store.records.len())
    };
    drop(last);
    let wake_alive = owner3.upgrade().is_some();
    if wake_alive {
        return Err("WAKE_ARENA_STILL_OWNED153".into());
    }
    Ok(json!({
        "diagnostic": true, "status": "completed", "variant": "153",
        "reason": "heuristic_soft_retirement",
        "wake_context": "full_root_support_then_natural_PUCT_first_touch",
        "retired_action": {"move_id":usize::from(target)},
        "offpath_from_chosen_action": chosen_before.map(usize::from),
        "active_before": active_before, "active_dormant": active_dormant,
        "active_after_wake": active_after,
        "retired_nodes": cut_ids.len(), "retired_edges": retired_edges,
        "restored_nodes": restored, "demanded_record_id": target_id,
        "retained_cut_record_ids": cut_ids, "first_touch_iteration": first_touch,
        "initial_live_visits_after_wake": initial_root_visits,
        "wake_child_initially_expanded": initial_expanded,
        "first_touch_outgoing_statistics_fresh": first_touch_fresh,
        "structural_support_reconstructed": true,
        "reconstructed_candidate_count": first_touch_candidates,
        "first_touch_materialized_edges": first_touch_materialized,
        "first_touch_deferred_candidates": first_touch_candidates-first_touch_materialized,
        "first_touch_compatible_hits": first_touch_hits,
        "wake_compatible_hits": wake_hits,
        "candidate_prior_contract": "native nonnegative clamp and ordered materialized prefix",
        "progressive_widening_enabled": false,
        "diagnostic_limits": {"capture_limit":256,"restore_limit":recall_limit,
            "max_records":512,"stm_records":256,"ltm_records":256,"max_store_bytes":16*1024*1024},
        "budget_scope": "diagnostic only; search defaults and public limits unchanged",
        "diagnostic_store_charged_bytes": charged_bytes,
        "diagnostic_store_records": stored_records,
        "revived_edge_fresh_visits": visits,
        "source_arena_alive_after_drop": source_alive,
        "dormant_arena_alive_after_drop": dormant_alive,
        "wake_arena_alive_after_drop": wake_alive,
        "owned_after_source_drop": owned_after_source_drop,
        "target_owned_after_dormant_drop": target_still_owned,
        "generations": [gen1,gen2,gen3],
        "prefix_iterations": prefix_stats.iterations,
        "dormant_iterations": dormant_stats.iterations,
        "wake_iterations": wake, "evaluator_calls": calls1+calls2+calls3,
        "phase_evaluator_calls": {"prefix":calls1,"dormant":calls2,"wake":calls3},
        "final_chosen": chosen, "final_fresh_policy": final_policy,
        "historical_visits_imported": 0, "stale_evaluator_hits": 0,
        "representation": "complete_ordered_policy_support_and_owned_history_prefixes",
        "process_cpu_ns": cpu_ns()-cpu, "wall_ns": started.elapsed().as_nanos() as u64,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::games::TicTacToe;
    use crate::mcts::node::{ArenaRef, MctsNode};

    struct TestEval {
        value: f32,
        spin: usize,
        reverse: bool,
    }
    impl<G: GameState> Evaluator<G> for TestEval {
        fn evaluate(&self, state: &G) -> EvalResult<G::Move> {
            let mut accumulator = 1.0_f64;
            for _ in 0..self.spin {
                accumulator = std::hint::black_box(accumulator.mul_add(1.00000001, 0.000001));
            }
            std::hint::black_box(accumulator);
            let mut legal = state.legal_moves();
            if self.reverse {
                legal.reverse();
            }
            EvalResult::uniform(&legal, self.value)
        }
    }
    fn evaluator(value: f32) -> Arc<dyn Evaluator<TicTacToe>> {
        Arc::new(TestEval {
            value,
            spin: 0,
            reverse: false,
        })
    }
    fn bytes(s: &'static [u8]) -> Arc<[u8]> {
        Arc::from(s)
    }
    fn origin() -> Arc<[u8]> {
        bytes(br#"{"lane":"tictactoe","origin":"native_initial"}"#)
    }
    fn generous() -> Limits {
        Limits {
            max_expanded_records: 256,
            max_store_bytes: 2 * 1024 * 1024,
            stm_records: 128,
            ltm_records: 128,
            capture_limit: 128,
            restore_limit: 128,
        }
    }
    fn query(
        state: &TicTacToe,
        history: &[usize],
        value: f32,
        model: &'static [u8],
        budget: u32,
        mode: Mode153,
        memory: &mut Memory153<usize>,
    ) -> Search152<usize> {
        search153(
            state,
            history,
            evaluator(value),
            bytes(model),
            origin(),
            153,
            budget,
            mode,
            memory,
        )
        .unwrap()
    }
    fn snapshot(engine: &MctsEngine<History152<TicTacToe>>) -> Value {
        fn visit(
            node: ArenaRef<MctsNode<usize>>,
            state: History152<TicTacToe>,
            out: &mut Vec<Value>,
        ) {
            let edges: Vec<_> = node.read_edges().iter().map(|e| json!({
                "move": e.mv, "p_bits": e.p.to_bits(), "n": e.n.load(Ordering::Relaxed),
                "w_bits": e.w.load(Ordering::Relaxed), "m2_bits": e.m2.load(Ordering::Relaxed),
                "child_hash": e.child.hash,
            })).collect();
            out.push(json!({
                "history": state.history(), "hash": node.hash, "expanded": node.is_expanded(),
                "n": node.n_total.load(Ordering::Relaxed), "w_bits": node.w_total.load(Ordering::Relaxed),
                "terminal_bits": node.terminal_value.map(f32::to_bits), "edges": edges,
                "candidates": node.candidates.get().map(|p| p.iter()
                    .map(|(m,q)| (*m,q.to_bits())).collect::<Vec<_>>()),
            }));
            for e in node.read_edges() {
                visit(e.child, state.apply_move(e.mv), out);
            }
        }
        let mut nodes = vec![];
        visit(engine.root, engine.root_state().clone(), &mut nodes);
        json!({"nodes":nodes,"chosen":engine.best_move()})
    }

    #[test]
    fn memory153_lazy_matches_every_logical_graph_trace_and_ordered_payload() {
        let state = TicTacToe::initial();
        let mut warm = Memory153::new(generous());
        query(&state, &[], 0.2, b"model-a", 40, Mode153::Lazy, &mut warm);
        let cold = Memory153::new(generous());
        let fresh = initialize153(
            &state,
            &[],
            evaluator(0.2),
            bytes(b"model-a"),
            origin(),
            153,
            Mode153::Fresh,
            &cold,
            None,
            false,
        )
        .unwrap();
        let lazy = initialize153(
            &state,
            &[],
            evaluator(0.2),
            bytes(b"model-a"),
            origin(),
            153,
            Mode153::Lazy,
            &warm,
            None,
            false,
        )
        .unwrap();
        assert_eq!(snapshot(&fresh.engine), snapshot(&lazy.engine));
        for iteration in 1..=32 {
            let mut a = Budget153::new(Mode153::Fresh, iteration, fresh.observer.calls.clone());
            let mut b = Budget153::new(Mode153::Lazy, iteration, lazy.observer.calls.clone());
            fresh.engine.run(&mut a);
            lazy.engine.run(&mut b);
            assert_eq!(
                snapshot(&fresh.engine),
                snapshot(&lazy.engine),
                "logical iteration {iteration}"
            );
        }
        assert!(lazy.observer.query.lock().hits.len() > 1);
        assert!(
            lazy.observer.calls.load(Ordering::Relaxed)
                < fresh.observer.calls.load(Ordering::Relaxed)
        );
    }

    #[derive(Clone)]
    struct Colliding(TicTacToe);
    impl GameState for Colliding {
        type Move = usize;
        type Undo = Self;
        fn initial() -> Self {
            Self(TicTacToe::initial())
        }
        fn current_player(&self) -> i8 {
            self.0.current_player()
        }
        fn legal_moves(&self) -> Vec<usize> {
            self.0.legal_moves()
        }
        fn apply_move(&self, m: usize) -> Self {
            Self(self.0.apply_move(m))
        }
        fn apply_move_in_place(&mut self, m: usize) -> Self {
            let previous = self.clone();
            *self = self.apply_move(m);
            previous
        }
        fn undo_move(&mut self, u: Self) {
            *self = u;
        }
        fn is_terminal(&self) -> bool {
            self.0.is_terminal()
        }
        fn outcome(&self) -> f32 {
            self.0.outcome()
        }
        fn hash(&self) -> u64 {
            7
        }
        fn tt_hash(&self) -> u64 {
            7
        }
        fn num_actions(&self) -> usize {
            9
        }
        fn move_to_idx(&self, m: usize) -> usize {
            m
        }
        fn idx_to_move(&self, m: usize) -> Option<usize> {
            self.0.idx_to_move(m)
        }
        fn encode_planes(&self) -> Vec<f32> {
            self.0.encode_planes()
        }
        fn board_state_record(&self) -> Vec<i64> {
            self.0.board_state_record()
        }
    }
    #[test]
    fn memory153_history_and_origin_survive_forced_native_hash_collision() {
        let root = History152::new(Colliding::initial(), vec![]);
        let mut a = root.clone();
        let mut b = root;
        for m in [0, 1, 2, 3] {
            a = a.apply_move(m);
        }
        for m in [2, 3, 0, 1] {
            b = b.apply_move(m);
        }
        assert_eq!(a.hash(), b.hash());
        assert_eq!(a.board_state_record(), b.board_state_record());
        assert_ne!(a.tt_hash(), b.tt_hash());
        let eval: Arc<dyn Evaluator<Colliding>> = Arc::new(TestEval {
            value: 0.1,
            spin: 0,
            reverse: false,
        });
        let mut memory = Memory153::new(generous());
        search153(
            &a.inner,
            &a.history(),
            eval.clone(),
            bytes(b"a"),
            origin(),
            153,
            1,
            Mode153::Lazy,
            &mut memory,
        )
        .unwrap();
        let distinct = search153(
            &b.inner,
            &b.history(),
            eval.clone(),
            bytes(b"a"),
            origin(),
            153,
            1,
            Mode153::Lazy,
            &mut memory,
        )
        .unwrap();
        assert_eq!(distinct.root_evaluator_calls, 1);
        assert_eq!(distinct.memory["compatible_evaluator_hits"], 0);
        let new_origin = search153(
            &a.inner,
            &a.history(),
            eval,
            bytes(b"a"),
            bytes(br#"{"lane":"tictactoe","origin":"explicit_snapshot"}"#),
            153,
            1,
            Mode153::Lazy,
            &mut memory,
        )
        .unwrap();
        assert_eq!(new_origin.root_evaluator_calls, 1);
        assert_eq!(new_origin.memory["compatible_evaluator_hits"], 0);
    }

    #[test]
    fn memory153_actual_offpath_drop_exclusion_and_natural_first_touch() {
        let state = TicTacToe::initial().apply_move(0).apply_move(4);
        let receipt = lifecycle153(
            &state,
            &[0, 4],
            evaluator(0.2),
            bytes(b"a"),
            origin(),
            153,
            64,
            8,
            64,
        )
        .unwrap();
        let action = &receipt["retired_action"]["move_id"];
        assert!(receipt["active_before"]
            .as_array()
            .unwrap()
            .contains(action));
        assert!(!receipt["active_dormant"]
            .as_array()
            .unwrap()
            .contains(action));
        assert!(receipt["active_after_wake"]
            .as_array()
            .unwrap()
            .contains(action));
        for key in [
            "source_arena_alive_after_drop",
            "dormant_arena_alive_after_drop",
            "wake_arena_alive_after_drop",
            "wake_child_initially_expanded",
        ] {
            assert_eq!(receipt[key], false, "{key}");
        }
        for key in [
            "owned_after_source_drop",
            "target_owned_after_dormant_drop",
            "structural_support_reconstructed",
            "first_touch_outgoing_statistics_fresh",
        ] {
            assert_eq!(receipt[key], true, "{key}");
        }
        assert!(receipt["first_touch_iteration"].as_u64().unwrap() > 0);
        assert!(receipt["revived_edge_fresh_visits"].as_u64().unwrap() > 0);
        assert!(receipt["restored_nodes"].as_u64().unwrap() > 0);
        assert_eq!(receipt["historical_visits_imported"], 0);
    }

    #[test]
    fn memory153_merge_and_changed_epoch_require_current_forward() {
        let state = TicTacToe::initial();
        let mut memory = Memory153::new(generous());
        let a = query(&state, &[], 0.2, b"model-a", 16, Mode153::Lazy, &mut memory);
        let b = query(&state, &[], 0.2, b"model-a", 16, Mode153::Lazy, &mut memory);
        assert_eq!(a.policy, b.policy);
        assert_eq!(a.root_value.to_bits(), b.root_value.to_bits());
        assert_eq!(b.root_evaluator_calls, 0);
        assert!(b.memory["duplicate_records"].as_u64().unwrap() > 0);
        let c = query(
            &state,
            &[],
            -0.35,
            b"model-b",
            16,
            Mode153::Lazy,
            &mut memory,
        );
        assert_eq!(c.root_evaluator_calls, 1);
        assert_eq!(c.root_nn_value.to_bits(), (-0.35_f32).to_bits());
        assert_eq!(c.memory["stale_evaluator_hits"], 0);
        assert_eq!(c.memory["compatible_evaluator_hits"], 0);
        assert!(c.memory["epoch_forks"].as_u64().unwrap() > 0);
        assert!(c.memory["revalidated_nodes"].as_u64().unwrap() > 0);
        assert_eq!(c.revalidation_forwards, 0);
        assert_eq!(c.root_visits, 16);
        let store = memory.store.lock();
        assert!(store
            .records
            .iter()
            .any(|r| r.epoch.bytes.as_ref() == b"model-a"));
        assert!(store
            .records
            .iter()
            .any(|r| r.epoch.bytes.as_ref() == b"model-b" && r.parent_record.is_some()));
    }

    #[test]
    fn memory153_ordered_duplicate_conflict_is_not_silently_merged() {
        let state = TicTacToe::initial();
        let mut limits = generous();
        limits.restore_limit = 0;
        let mut memory = Memory153::new(limits);
        query(
            &state,
            &[],
            0.2,
            b"same-model",
            1,
            Mode153::Lazy,
            &mut memory,
        );
        let reversed: Arc<dyn Evaluator<TicTacToe>> = Arc::new(TestEval {
            value: 0.2,
            spin: 0,
            reverse: true,
        });
        let error = match search153(
            &state,
            &[],
            reversed,
            bytes(b"same-model"),
            origin(),
            153,
            1,
            Mode153::Lazy,
            &mut memory,
        ) {
            Ok(_) => panic!("reordered payload was accepted under an unchanged exact model"),
            Err(error) => error,
        };
        assert_eq!(error, "EXACT_ORDERED_EVALUATOR_CONFLICT153");
    }

    #[test]
    fn memory153_repeated_queries_promote_from_measured_marginal_cpu() {
        let state = TicTacToe::initial();
        let mut memory = Memory153::new(generous());
        let costly: Arc<dyn Evaluator<TicTacToe>> = Arc::new(TestEval {
            value: 0.2,
            spin: 100_000,
            reverse: false,
        });
        let run = |memory: &mut Memory153<usize>| {
            search153(
                &state,
                &[],
                costly.clone(),
                bytes(b"costly"),
                origin(),
                153,
                4,
                Mode153::Lazy,
                memory,
            )
            .unwrap()
        };
        let first = run(&mut memory);
        let second = run(&mut memory);
        let third = run(&mut memory);
        assert_eq!(first.memory["promotions"], 0);
        assert_eq!(second.memory["promotions"], 0);
        assert!(third.memory["promotions"].as_u64().unwrap() > 0);
        assert!(third.memory["ltm_records"].as_u64().unwrap() > 0);
        assert_eq!(third.evaluator_calls, 0);
        assert!(memory
            .store
            .lock()
            .records
            .iter()
            .any(|r| r.tier == 1 && r.uses == 2));
        let avoided = third.memory["avoided_forward_cpu_proxy_ns"]
            .as_i64()
            .unwrap();
        let own = third.memory["hit_own_cpu_ns"].as_i64().unwrap();
        assert_eq!(third.memory["hit_marginal_gain_proxy_ns"], avoided - own);
        assert!(
            avoided > own,
            "test evaluator must have actual positive marginal CPU"
        );
    }

    #[test]
    fn memory153_record_byte_and_two_tier_caps_are_post_transaction_bounds() {
        let state = TicTacToe::initial();
        let limits = Limits {
            max_expanded_records: 3,
            max_store_bytes: 4096,
            stm_records: 2,
            ltm_records: 1,
            capture_limit: 32,
            restore_limit: 8,
        };
        let mut memory = Memory153::new(limits);
        let output = query(&state, &[], 0.0, b"tiny", 32, Mode153::Lazy, &mut memory);
        assert!(output.memory["evicted_records"].as_u64().unwrap() > 0);
        assert!(output.memory["store_charged_bytes"].as_u64().unwrap() <= 4096);
        assert!(output.memory["store_records"].as_u64().unwrap() <= 3);
        assert!(output.memory["stm_records"].as_u64().unwrap() <= 2);
        assert!(output.memory["ltm_records"].as_u64().unwrap() <= 1);
        let mut tiny = generous();
        tiny.max_store_bytes = Store153::<usize>::fixed_bytes();
        let mut memory = Memory153::new(tiny);
        let output = query(&state, &[], 0.0, b"tiny", 8, Mode153::Lazy, &mut memory);
        assert_eq!(output.memory["store_records"], 0);
        assert_eq!(
            output.memory["store_charged_bytes"],
            Store153::<usize>::fixed_bytes()
        );
    }

    #[test]
    fn memory153_physical_caps_include_root_and_share_terminal_safety_stop() {
        let state = TicTacToe::initial();
        let mut cold = Memory153::new(generous());
        let p = query(&state, &[], 0.2, b"a", 4, Mode153::Physical, &mut cold);
        assert_eq!(p.evaluator_calls, 4);
        assert_eq!(p.root_evaluator_calls, 1);
        assert_eq!(p.iterations, 3);
        assert_eq!(p.memory["physical_cap"], 4);
        assert_eq!(p.memory["logical_limit"], 8);
        assert_eq!(p.memory["stop_reason"], "physical_evaluator_cap");
        let mut warm = Memory153::new(generous());
        query(&state, &[], 0.2, b"a", 2, Mode153::Lazy, &mut warm);
        let r = query(&state, &[], 0.2, b"a", 4, Mode153::Reinvest, &mut warm);
        assert_eq!(r.evaluator_calls, 4);
        assert_eq!(r.root_evaluator_calls, 0);
        assert!(r.iterations > p.iterations && r.iterations <= 8);
        assert_eq!(r.memory["stop_reason"], "physical_evaluator_cap");
        let history = [0, 1, 2, 4, 3, 5, 7, 6];
        let mut late = TicTacToe::initial();
        for m in history {
            late = late.apply_move(m);
        }
        assert!(!late.is_terminal());
        assert_eq!(late.legal_moves().len(), 1);
        let mut late_memory = Memory153::new(generous());
        let p = query(
            &late,
            &history,
            0.0,
            b"a",
            4,
            Mode153::Physical,
            &mut late_memory,
        );
        assert_eq!(p.evaluator_calls, 1);
        assert_eq!(p.iterations, 8);
        assert_eq!(p.memory["stop_reason"], "logical_safety_cap");
        query(
            &late,
            &history,
            0.0,
            b"a",
            1,
            Mode153::Lazy,
            &mut late_memory,
        );
        let r = query(
            &late,
            &history,
            0.0,
            b"a",
            4,
            Mode153::Reinvest,
            &mut late_memory,
        );
        assert_eq!(r.evaluator_calls, 0);
        assert_eq!(r.iterations, 8);
        assert_eq!(r.memory["stop_reason"], "logical_safety_cap");
    }

    #[derive(Clone)]
    struct Wide153 {
        depth: usize,
    }
    impl GameState for Wide153 {
        type Move = usize;
        type Undo = usize;
        fn initial() -> Self {
            Self { depth: 0 }
        }
        fn current_player(&self) -> i8 {
            if self.depth % 2 == 0 {
                1
            } else {
                -1
            }
        }
        fn legal_moves(&self) -> Vec<usize> {
            match self.depth {
                0 => (0..362).collect(),
                1 => (0..361).collect(),
                2 | 3 => vec![0],
                _ => vec![],
            }
        }
        fn apply_move(&self, _: usize) -> Self {
            Self {
                depth: self.depth + 1,
            }
        }
        fn apply_move_in_place(&mut self, _: usize) -> usize {
            let old = self.depth;
            self.depth += 1;
            old
        }
        fn undo_move(&mut self, old: usize) {
            self.depth = old
        }
        fn is_terminal(&self) -> bool {
            self.depth >= 4
        }
        fn outcome(&self) -> f32 {
            0.0
        }
        fn hash(&self) -> u64 {
            self.depth as u64
        }
        fn num_actions(&self) -> usize {
            362
        }
        fn move_to_idx(&self, m: usize) -> usize {
            m
        }
        fn idx_to_move(&self, m: usize) -> Option<usize> {
            self.legal_moves().contains(&m).then_some(m)
        }
    }
    struct WideEval153;
    impl Evaluator<Wide153> for WideEval153 {
        fn evaluate(&self, s: &Wide153) -> EvalResult<usize> {
            // Root-positive0.08 keeps the first branch preferred until ordinary
            // PUCT's other362-way priors earn enough exploration score.
            EvalResult::uniform(&s.legal_moves(), 0.08 * f32::from(s.current_player()))
        }
    }
    #[test]
    fn memory153_wide_late_first_touch_requires_sufficient_diagnostic_recall_quota() {
        let receipt = lifecycle153(
            &Wide153::initial(),
            &[],
            Arc::new(WideEval153),
            bytes(b"wide-value008"),
            bytes(b"wide-native-origin"),
            153,
            256,
            8,
            256,
        )
        .unwrap();
        assert!(receipt["first_touch_iteration"].as_u64().unwrap() > 128);
        assert_eq!(receipt["first_touch_outgoing_statistics_fresh"], true);
        assert_eq!(receipt["structural_support_reconstructed"], true);
        assert!(receipt["restored_nodes"].as_u64().unwrap() > 0);
        assert_eq!(receipt["diagnostic_limits"]["restore_limit"], 256);
        assert_eq!(receipt["reconstructed_candidate_count"], 361);
        assert_eq!(receipt["first_touch_materialized_edges"], 361);
        assert_eq!(receipt["first_touch_deferred_candidates"], 0);
        assert!(receipt["first_touch_compatible_hits"].as_u64().unwrap() > 128);
        assert_eq!(receipt["progressive_widening_enabled"], false);
    }
    #[test]
    fn memory153_diagnostic_quota_miss_is_not_a_structural_failure_or_success() {
        let error = lifecycle153_bounded(
            &Wide153::initial(),
            &[],
            Arc::new(WideEval153),
            bytes(b"wide-value008"),
            bytes(b"wide-native-origin"),
            153,
            256,
            8,
            256,
            128,
        )
        .unwrap_err();
        assert!(error.starts_with("NOT_APPLICABLE153: diagnostic_recall_quota_exhausted"));
        assert!(error.contains("support_matches=true"));
        assert!(error.contains("candidates=361 materialized=361"));
        assert!(
            error.contains("fresh=true source_hit=false edge_visits=1 hits=128 restore_limit=128")
        );
    }
}
