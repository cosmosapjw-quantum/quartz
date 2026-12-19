//! TranspositionTable — lock-striped open-addressing
//!
//! Phase 7 F (2026-04-26): per-bucket storage migrated from
//! `HashMap<u64, ArenaRef<MctsNode<M>>>` to a fixed-size open-addressing
//! slot array (`Box<[TtSlot<M>]>`). The current production geometry keeps
//! the total slot budget at 256 K entries split across 256 lock stripes,
//! so each bucket owns 1024 slots (16 KiB / bucket).
//! Lookups linearly probe an 8-slot window starting from
//! `(hash >> BUCKET_INDEX_BITS) & SLOT_MASK`. Misses on a full window
//! evict the lowest-`n_total` slot
//! in the window (matches the pre-Phase-7 HashMap eviction policy
//! semantically — no body reclaim, the Bump retains the bytes until
//! `TtBucket::Drop`).
//!
//! Why: callgrind on the Phase 7 C bench shows
//! `TranspositionTable::get_or_create` at ~25 % Ir share. The HashMap
//! path traverses dozens of cycles per lookup (hash compute, bucket
//! redirection, entry walk). The open-addressing window touches at
//! most 8 16-byte slots = 2 cache lines, with a single comparison per
//! slot. Phase 7 plan target: get_or_create < 8 % Ir.
//!
//! 버킷 배분: low `BUCKET_INDEX_BITS` of the hash. Slot start within
//! bucket: the next bits above the bucket index. Different bits ensure
//! low-bucket-collision hashes still spread within a bucket.

use crate::mcts::node::{ArenaRef, MctsEdge, MctsNode};
use bumpalo::Bump;
use parking_lot::RwLock;
use smallvec::SmallVec;
use std::any::{Any, TypeId};
use std::cell::RefCell;
use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering};

// ─────────────────────────────────────────────
// § 설정
// ─────────────────────────────────────────────

/// Total open-addressing slots kept constant across geometry sweeps.
/// 256 K slots x 16 B/slot = 4 MiB of slot metadata, before per-bucket
/// bump chunks.
const TOTAL_TT_SLOTS: usize = 256 * 1024;

/// 버킷 수 — 2의 거듭제곱이면 % 연산이 & 연산으로 최적화됨.
/// Phase 7 G (2026-05-03): a 512×512 geometry was benchmarked because
/// hotpath telemetry showed TT write-lock wait dominating read-lock wait
/// on parallel Gomoku15. It reduced TT wait, but did not produce a clear
/// non-instrumented throughput win. Production therefore keeps the
/// previous 256×1024 geometry and preserves the read/write split
/// telemetry for future larger-budget comparisons.
pub const NUM_BUCKETS: usize = 256;

/// Number of low hash bits consumed by the bucket index. Keep slot
/// indexing on the next bits so bucket-local probe starts do not reuse
/// the same entropy as the lock stripe.
const BUCKET_INDEX_BITS: u32 = NUM_BUCKETS.trailing_zeros();

/// 버킷당 최대 엔트리 수. 초과 시 가장 적게 방문된 노드를 제거.
/// Phase 7 G (2026-05-03): cap remains 1024 with 256 buckets after an
/// inconclusive 512×512 geometry comparison. This preserves the Phase 7
/// F total slot budget of 256 K entries and the measured per-bucket
/// locality profile. Cap is a power of two so `& SLOT_MASK` stays
/// branch-free.
pub(crate) const MAX_ENTRIES_PER_BUCKET: usize = TOTAL_TT_SLOTS / NUM_BUCKETS;

const _: () = assert!(NUM_BUCKETS.is_power_of_two());
const _: () = assert!(MAX_ENTRIES_PER_BUCKET.is_power_of_two());

/// Phase 7 F (2026-04-26): per-slot record for the open-addressing TT.
///
/// Vacancy invariant (Phase 7 F semantics, sealed in next commit):
///   - `hash == 0 && node.is_none()` ↔ vacant slot.
///   - Insertion always populates `node = Some(...)` and any non-zero
///     hash. The TT bucket index uses the full 64-bit `hash`, so a
///     genuine `hash = 0` value would be a Zobrist collision with the
///     sentinel — the engine's Zobrist setup guarantees the empty
///     position hash is non-zero on every game type currently shipped
///     (verified in `zobrist_tt_parallel_verify::v1_zobrist_collision_rate`).
///
/// Layout (M = Copy + Send + Sync + 'static):
///   - `hash: u64` — 8 bytes
///   - `node: Option<ArenaRef<MctsNode<M>>>` — 8 bytes (niche-opt over
///     `NonNull<MctsNode<M>>`, so `None` == null pointer)
/// Total: 16 bytes. With default alignment (8), four slots fit per
/// 64-byte L1 line; the 8-slot probe window covers two adjacent cache
/// lines.
#[derive(Clone, Copy)]
pub(crate) struct TtSlot<M: Copy + Send + Sync + 'static> {
    pub hash: u64,
    pub node: Option<ArenaRef<MctsNode<M>>>,
}

impl<M: Copy + Send + Sync + 'static> TtSlot<M> {
    /// Sentinel for an empty slot. Used to initialize the slot array
    /// when the F commit replaces `HashMap` with `Box<[TtSlot<M>]>` of
    /// length `MAX_ENTRIES_PER_BUCKET`.
    pub const VACANT: Self = Self {
        hash: 0,
        node: None,
    };

    /// True iff this slot has no published node. Equivalent to
    /// `self.node.is_none()`; the helper exists for symmetry with the
    /// open-addressing probe-window scan in F.
    #[inline]
    pub fn is_vacant(&self) -> bool {
        self.node.is_none()
    }
}

// ─────────────────────────────────────────────
// § TT Bucket (Phase 7 F open-addressing)
// ─────────────────────────────────────────────

/// Bitmask for slot index reduction. `MAX_ENTRIES_PER_BUCKET` is a
/// power of two so `& SLOT_MASK` replaces `%` (cheaper, branch-free).
const SLOT_MASK: usize = MAX_ENTRIES_PER_BUCKET - 1;

/// Linear-probe window. A probe walks at most `PROBE_WINDOW` slots
/// before declaring "no match" (read path) or evicting the
/// lowest-`n_total` slot (write path). At 16 B / slot the window
/// covers two 64-byte cache lines, which is a tight working set even
/// under heavy concurrent probing.
const PROBE_WINDOW: usize = 8;

/// Maximum bumpalo arena capacity eligible for thread-local bucket recycling (512 KiB).
const MAX_RECYCLED_ARENA_BYTES: usize = 512 * 1024;
/// Default homeostatic per-thread cross-TypeId TT pool byte ceiling (Origin164 R03: 32 MiB).
const DEFAULT_TT_POOL_CAP_MIB164: usize = 32;

static TT_POOL_HITS164: AtomicU64 = AtomicU64::new(0);
static TT_POOL_PUTS164: AtomicU64 = AtomicU64::new(0);
static TT_POOL_DROPS164: AtomicU64 = AtomicU64::new(0);
static TT_POOL_CAP_EVICTS164: AtomicU64 = AtomicU64::new(0);
static TT_POOL_PEAK_BYTES164: AtomicUsize = AtomicUsize::new(0);

pub(crate) fn tt_pool_peak_bytes164() -> usize {
    TT_POOL_PEAK_BYTES164.load(Ordering::Relaxed)
}

pub(crate) fn tt_pool_cap_bytes164() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        let mib = std::env::var("QUARTZ164_TT_POOL_CAP_MIB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| v.clamp(1, 1024))
            .unwrap_or(DEFAULT_TT_POOL_CAP_MIB164);
        mib * 1024 * 1024
    })
}

extern "C" fn tt_profile_dump164() {
    let (hits, puts, drops, evicts, live) = tt_pool_stats164();
    eprintln!(
        "{{\"quartz164_tt_profile\":{{\"cap_bytes\":{},\"live_bytes\":{},\"peak_bytes\":{},\"hits\":{},\"puts\":{},\"drops\":{},\"cap_evicts\":{}}}}}",
        tt_pool_cap_bytes164(),
        live,
        tt_pool_peak_bytes164(),
        hits,
        puts,
        drops,
        evicts
    );
}

pub(crate) fn tt_profile164() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("QUARTZ164_TT_PROFILE").as_deref() == Ok("1");
        if on {
            unsafe {
                libc::atexit(tt_profile_dump164);
            }
        }
        on
    })
}

struct RecycledBucket<M: Copy + Send + Sync + 'static> {
    slots: Box<[TtSlot<M>]>,
    occupied: Vec<u16>,
    arena: Bump,
}

struct PoolEntry164 {
    bytes: usize,
    seq: u64,
    payload: Box<dyn Any>,
}

#[derive(Default)]
struct TtPool164 {
    buckets: HashMap<TypeId, Vec<PoolEntry164>>,
    total_bytes: usize,
    next_seq: u64,
}

impl TtPool164 {
    fn pop<M: Copy + Send + Sync + 'static>(&mut self) -> Option<Box<RecycledBucket<M>>> {
        let tid = TypeId::of::<M>();
        let entry = self.buckets.get_mut(&tid)?.pop()?;
        self.total_bytes = self.total_bytes.saturating_sub(entry.bytes);
        TT_POOL_HITS164.fetch_add(1, Ordering::Relaxed);
        entry.payload.downcast::<RecycledBucket<M>>().ok()
    }

    fn evict_one_oldest(&mut self, prefer_not: TypeId) -> bool {
        let mut victim: Option<(TypeId, usize, u64)> = None;
        for (&tid, list) in &self.buckets {
            if tid == prefer_not || list.is_empty() {
                continue;
            }
            if let Some(first) = list.first() {
                if victim.map_or(true, |(_, _, s)| first.seq < s) {
                    victim = Some((tid, 0, first.seq));
                }
            }
        }
        if victim.is_none() {
            if let Some(list) = self.buckets.get(&prefer_not) {
                if let Some(first) = list.first() {
                    victim = Some((prefer_not, 0, first.seq));
                }
            }
        }
        if let Some((tid, idx, _)) = victim {
            if let Some(list) = self.buckets.get_mut(&tid) {
                let removed = list.remove(idx);
                self.total_bytes = self.total_bytes.saturating_sub(removed.bytes);
                TT_POOL_CAP_EVICTS164.fetch_add(1, Ordering::Relaxed);
                return true;
            }
        }
        false
    }

    fn push<M: Copy + Send + Sync + 'static>(&mut self, bucket: RecycledBucket<M>, cap: usize) {
        let entry_bytes = bucket.slots.len() * std::mem::size_of::<TtSlot<M>>() + bucket.arena.allocated_bytes();
        let tid = TypeId::of::<M>();
        if entry_bytes > cap {
            TT_POOL_DROPS164.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let existing_len = self.buckets.get(&tid).map_or(0, Vec::len);
        if existing_len >= NUM_BUCKETS {
            TT_POOL_DROPS164.fetch_add(1, Ordering::Relaxed);
            return;
        }
        while self.total_bytes.saturating_add(entry_bytes) > cap && self.total_bytes > 0 {
            if !self.evict_one_oldest(tid) {
                break;
            }
        }
        if self.total_bytes.saturating_add(entry_bytes) <= cap {
            self.next_seq = self.next_seq.wrapping_add(1);
            let seq = self.next_seq;
            let list = self.buckets.entry(tid).or_default();
            if list.len() < NUM_BUCKETS {
                list.push(PoolEntry164 {
                    bytes: entry_bytes,
                    seq,
                    payload: Box::new(bucket),
                });
                self.total_bytes += entry_bytes;
                TT_POOL_PEAK_BYTES164.fetch_max(self.total_bytes, Ordering::Relaxed);
                TT_POOL_PUTS164.fetch_add(1, Ordering::Relaxed);
                return;
            }
        }
        TT_POOL_DROPS164.fetch_add(1, Ordering::Relaxed);
    }

    fn clear(&mut self) -> usize {
        let freed = self.total_bytes;
        self.buckets.clear();
        self.total_bytes = 0;
        freed
    }
}

thread_local! {
    static TT_POOL163: RefCell<TtPool164> = RefCell::new(TtPool164::default());
}

/// Origin164 R03: release all thread-local recycled TT buckets on the calling thread and return freed bytes.
pub fn clear_thread_local_tt_pool164() -> usize {
    TT_POOL163
        .try_with(|cell| cell.try_borrow_mut().map(|mut p| p.clear()).unwrap_or(0))
        .unwrap_or(0)
}

/// Origin164 R03: current recycled TT pool bytes retained on the calling thread across all TypeIds.
pub fn thread_local_tt_pool_bytes164() -> usize {
    TT_POOL163
        .try_with(|cell| cell.try_borrow().map(|p| p.total_bytes).unwrap_or(0))
        .unwrap_or(0)
}

/// Origin164 R03: process-wide pool hit/put/drop/evict counts plus calling thread's live bytes.
pub fn tt_pool_stats164() -> (u64, u64, u64, u64, usize) {
    (
        TT_POOL_HITS164.load(Ordering::Relaxed),
        TT_POOL_PUTS164.load(Ordering::Relaxed),
        TT_POOL_DROPS164.load(Ordering::Relaxed),
        TT_POOL_CAP_EVICTS164.load(Ordering::Relaxed),
        thread_local_tt_pool_bytes164(),
    )
}

struct TtBucket<M: Copy + Send + Sync + 'static> {
    /// Phase 7 F: fixed-size open-addressing slot array.
    /// `len() == MAX_ENTRIES_PER_BUCKET`. Each slot is `TtSlot::VACANT`
    /// at construction; insertion sets `(hash, Some(node))` and
    /// eviction overwrites in place (the displaced node body is left
    /// in the Bump until `TtBucket::Drop`).
    slots: Box<[TtSlot<M>]>,
    /// Origin163 R03 (`QUARTZ163_TT_REUSE=1`): exact list of occupied slot
    /// indices for O(occupied) Drop reset and O(256) `tt.size()`.
    occupied: Vec<u16>,
    reuse_track: bool,
    reused_from_pool: bool,
    /// Bumpalo arena: all `MctsNode<M>` bodies AND per-node edge slabs
    /// (Phase 7 C, 2026-04-26) for this bucket are allocated here.
    /// Bumpalo guarantees pointer stability for the life of the Bump,
    /// so `ArenaRef`s and `edges_ptr`s into it remain valid until the
    /// containing TT is dropped.
    arena: Bump,
}

#[repr(align(64))]
struct TtBucketStats {
    hits: AtomicU64,
    misses: AtomicU64,
    get_or_create_calls: AtomicU64,
    get_calls: AtomicU64,
}

impl TtBucketStats {
    fn new() -> Self {
        Self {
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            get_or_create_calls: AtomicU64::new(0),
            get_calls: AtomicU64::new(0),
        }
    }
}

// SAFETY (Phase 6.2 → Phase 7 F): `TtBucket` contains a `Bump` (!Sync)
// AND a `Box<[TtSlot<M>]>` of plain (Copy, no interior mutability) records.
// Wrapping in `parking_lot::RwLock` requires `Sync`; soundness rests on
// the per-bucket access discipline:
//
//   - Read guards (`buckets[i].read()`) may concurrently load fields
//     from `bucket.slots[..]` (plain reads of Copy data — no race) and
//     MUST NOT touch `bucket.arena` (`&Bump` aliasing across readers
//     would be UB).
//   - Write guards (`buckets[i].write()`) hold exclusive access by
//     RwLock contract and may mutate either field freely.
//
// Phase 7 F adds one new caller: `allocate_edge_slab` (write guard,
// touches arena). The original `get_or_create` paths remain (read for
// probe, write on miss).
unsafe impl<M: Copy + Send + Sync + 'static> Sync for TtBucket<M> {}

impl<M: Copy + Send + Sync + 'static> TtBucket<M> {
    fn new() -> Self {
        let slots = vec![TtSlot::<M>::VACANT; MAX_ENTRIES_PER_BUCKET].into_boxed_slice();
        TtBucket {
            slots,
            occupied: Vec::new(),
            reuse_track: false,
            reused_from_pool: false,
            arena: Bump::with_capacity(64 * 1024),
        }
    }

    /// Origin162 `QUARTZ162_LAZY_TT=1` / Origin163 `QUARTZ163_TT_REUSE=1` (R03): an untouched
    /// bucket holds an empty slot slice and an empty arena; `ensure` gives it the eager layout
    /// (fresh or popped from `TT_POOL163`) at its first insertion and publishes `slot_ptr`.
    fn lazy(reuse_track: bool) -> Self {
        TtBucket {
            slots: Vec::new().into_boxed_slice(),
            occupied: Vec::new(),
            reuse_track,
            reused_from_pool: false,
            arena: Bump::new(),
        }
    }

    #[inline]
    fn ensure(&mut self, slot_ptr: &AtomicPtr<TtSlot<M>>) {
        if self.slots.is_empty() {
            if self.reuse_track {
                let _ = tt_profile164();
                let recycled = TT_POOL163
                    .try_with(|cell| cell.try_borrow_mut().ok().and_then(|mut pool| pool.pop::<M>()))
                    .ok()
                    .flatten();
                if let Some(r) = recycled {
                    self.slots = r.slots;
                    self.occupied = r.occupied;
                    self.arena = r.arena;
                    self.reused_from_pool = true;
                } else {
                    self.slots = vec![TtSlot::<M>::VACANT; MAX_ENTRIES_PER_BUCKET].into_boxed_slice();
                    self.occupied = Vec::with_capacity(64);
                    self.arena = Bump::with_capacity(64 * 1024);
                }
            } else {
                self.slots = vec![TtSlot::<M>::VACANT; MAX_ENTRIES_PER_BUCKET].into_boxed_slice();
                self.arena = Bump::with_capacity(64 * 1024);
            }
            slot_ptr.store(self.slots.as_ptr() as *mut TtSlot<M>, Ordering::Release);
        }
    }
}

impl<M: Copy + Send + Sync + 'static> Drop for TtBucket<M> {
    fn drop(&mut self) {
        if self.reuse_track {
            if self.slots.is_empty() {
                return;
            }
            for idx in self.occupied.drain(..) {
                let slot = unsafe { self.slots.get_unchecked_mut(idx as usize) };
                if let Some(node_ref) = slot.node {
                    let raw: *mut MctsNode<M> =
                        crate::mcts::node::ArenaRef::as_ptr(&node_ref) as *mut MctsNode<M>;
                    unsafe {
                        std::ptr::drop_in_place(raw);
                    }
                }
                *slot = TtSlot::VACANT;
            }
            debug_assert!(self.slots.iter().all(|s| s.is_vacant()));
            if self.arena.allocated_bytes() <= MAX_RECYCLED_ARENA_BYTES {
                self.arena.reset();
                let slots = std::mem::replace(&mut self.slots, Vec::new().into_boxed_slice());
                let occupied = std::mem::take(&mut self.occupied);
                let arena = std::mem::replace(&mut self.arena, Bump::new());
                let cap = tt_pool_cap_bytes164();
                let _ = TT_POOL163.try_with(|cell| {
                    if let Ok(mut pool) = cell.try_borrow_mut() {
                        pool.push(
                            RecycledBucket::<M> {
                                slots,
                                occupied,
                                arena,
                            },
                            cap,
                        );
                    }
                });
            } else {
                TT_POOL_DROPS164.fetch_add(1, Ordering::Relaxed);
            }
            return;
        }
        for slot in self.slots.iter() {
            if let Some(node_ref) = slot.node {
                let raw: *mut MctsNode<M> =
                    crate::mcts::node::ArenaRef::as_ptr(&node_ref) as *mut MctsNode<M>;
                unsafe {
                    std::ptr::drop_in_place(raw);
                }
            }
        }
    }
}

// ─────────────────────────────────────────────
// § Per-bucket bumpalo storage
// ─────────────────────────────────────────────
//
// Each `TtBucket` owns its own `bumpalo::Bump`. All `MctsNode<M>` bodies
// inserted via `get_or_create` are allocated in the bucket's Bump and
// returned as `ArenaRef<MctsNode<M>>`. Allocations are serialized
// through the existing per-bucket `Mutex<TtBucket>` (Bump is `!Sync` —
// the lock is the synchronization mechanism).
//
// Lifetime safety
//   The TT owns the Bumps. Edges/snapshots/path entries hold
//   `ArenaRef`s into those Bumps. The engine holds `Arc<TT>` and ensures
//   the TT outlives every `ArenaRef` reachable through the engine's
//   internal state. When the last `Arc<TT>` drops, both the map (which
//   contains `ArenaRef`s with no Drop impl) and the Bumps drop. After
//   that point no `ArenaRef` is reachable.
//
// Eviction note: removing an entry from the map does NOT free its
// Bump-allocated body (bumpalo never reclaims individual allocations).
// This is a deliberate trade — eviction is rare under scenario A and
// the per-bucket cap (`MAX_ENTRIES_PER_BUCKET`) bounds total bytes.

/// Test/standalone helper: allocate an `MctsNode` body on the heap and
/// leak it, returning an `ArenaRef`. Used by detached test setups in
/// `mcts/quartz.rs` and similar places that previously called
/// `Arc::new(MctsNode::new(...))` outside of an engine. Production hot
/// paths (engine select/expand/backup) MUST go through
/// `TranspositionTable::get_or_create`.
pub fn leak_node<M: Copy + Send + Sync + 'static>(
    hash: u64,
    terminal_value: Option<f32>,
) -> ArenaRef<MctsNode<M>> {
    let boxed = Box::new(MctsNode::new(hash, terminal_value));
    let raw = Box::into_raw(boxed);
    // SAFETY: `raw` is a valid heap pointer (non-null, aligned). It is
    // intentionally leaked; this helper is for test scaffolding only and
    // its leak is acceptable in those contexts.
    unsafe { ArenaRef::from_raw(NonNull::new_unchecked(raw)) }
}

/// v1.2 C1: batches up to this size use the v1.1 rescan; larger ones the one-pass grouping.
const SCAN_BATCH_MAX: usize = 16;

/// v1.2 C1: per-thread bucket-grouping scratch for `TranspositionTable::get_or_create_batch`. An entry
/// of `last` is meaningful only while its `stamp` equals the current call's epoch, so no call clears it.
struct BatchGroupScratch {
    epoch: u32,
    stamp: [u32; NUM_BUCKETS],
    last: [u32; NUM_BUCKETS],
}

impl BatchGroupScratch {
    #[inline]
    fn next_epoch(&mut self) -> u32 {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.stamp = [0; NUM_BUCKETS];
            self.epoch = 1;
        }
        self.epoch
    }
}

thread_local! {
    static BATCH_GROUP_SCRATCH: RefCell<BatchGroupScratch> = const {
        RefCell::new(BatchGroupScratch { epoch: 0, stamp: [0; NUM_BUCKETS], last: [0; NUM_BUCKETS] })
    };
}

// ─────────────────────────────────────────────
// § TranspositionTable
// ─────────────────────────────────────────────

pub struct TranspositionTable<M: Copy + Send + Sync + 'static> {
    enabled: bool,
    /// Origin162 R03: buckets are materialized at their first insertion (`TtBucket::lazy`).
    lazy: bool,
    /// Origin163 R03: lock-free prefetch on materialized lazy buckets via `slot_ptrs`.
    lazy_prefetch: bool,
    /// Origin163 R03: thread-local bucket reuse with O(occupied) reset and O(256) size.
    reuse: bool,
    /// Per-bucket `RwLock<TtBucket>` (Phase 6.2, 2026-04-25). The hit path
    /// in `get_or_create` and `get` takes a read lock so multiple threads
    /// can probe the same bucket in parallel; the miss path of
    /// `get_or_create` upgrades to a write lock for the alloc + insert.
    /// See the safety note on `TtBucket`'s `unsafe Sync` impl above.
    buckets: Vec<RwLock<TtBucket<M>>>,
    /// Origin163 R03: atomic slot-array base pointers published via Release in `ensure()`.
    slot_ptrs: Box<[AtomicPtr<TtSlot<M>>]>,
    /// Per-bucket counters avoid a single global atomic cache-line hotspot
    /// during parallel search. `hit_rate()` and `contention_snapshot()` fold
    /// these counters after the search, where O(NUM_BUCKETS) reads are cheap.
    stats: Box<[TtBucketStats]>,
    pub lock_wait_nanos: AtomicU64,
    pub max_lock_wait_nanos: AtomicU64,
    pub read_lock_wait_nanos: AtomicU64,
    pub max_read_lock_wait_nanos: AtomicU64,
    pub write_lock_wait_nanos: AtomicU64,
    pub max_write_lock_wait_nanos: AtomicU64,
    /// P2 rebuild (meta_cert bit 16): mark newly materialised children whose
    /// value is decided by 1-2 ply terminal semantics (mover wins at once:
    /// +1; every mover move allows an immediate opponent win: -1) as
    /// terminal, so no NN evaluation is spent on them.  Off by default.
    decided_leaf: std::sync::atomic::AtomicBool,
    proof111_mode: std::sync::atomic::AtomicU32,
    proof111_stats: [AtomicU64;15],
    proof112_cache: std::sync::OnceLock<crate::mcts::proof111::ProofCache>,
    identity127:std::sync::OnceLock<parking_lot::Mutex<super::identity127::Audit>>,
}

#[derive(Debug, Clone, Copy)]
pub struct TtContentionSnapshot {
    pub get_or_create_calls: u64,
    pub get_calls: u64,
    pub lock_wait_nanos: u64,
    pub max_lock_wait_nanos: u64,
    pub read_lock_wait_nanos: u64,
    pub max_read_lock_wait_nanos: u64,
    pub write_lock_wait_nanos: u64,
    pub max_write_lock_wait_nanos: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct TtLookup<M: Copy + Send + Sync + 'static> {
    pub hash: u64,
    pub terminal_value: Option<f32>,
    pub node: Option<ArenaRef<MctsNode<M>>>,
}

impl<M: Copy + Send + Sync + 'static> TtLookup<M> {
    #[inline]
    pub fn new(hash: u64, terminal_value: Option<f32>) -> Self {
        Self {
            hash,
            terminal_value,
            node: None,
        }
    }
}

impl<M: Copy + Send + Sync + 'static> TranspositionTable<M> {
    pub fn new() -> Self {
        Self::new_enabled(true)
    }
    pub(crate) fn key127(&self,old:u64,id:Option<(u8,[u64;3])>,tv:Option<f32>)->u64{
        if let Some((mode,k))=id{
            self.identity127.get_or_init(||parking_lot::Mutex::new(super::identity127::Audit::new(mode))).lock().resolve(mode,k,old,tv)
        }else{old}
    }
    pub(crate) fn bind127(&self,node:&ArenaRef<MctsNode<M>>,id:Option<(u8,[u64;3])>,tv:Option<f32>){
        if let Some((_,k))=id{
            self.identity127.get().unwrap().lock().bind(ArenaRef::as_ptr(node) as usize,k,tv,node.terminal_value,node.is_expanded());
        }
    }
    pub(crate) fn visit127(&self,node:&ArenaRef<MctsNode<M>>,id:Option<(u8,[u64;3])>){
        if let Some((_,k))=id{
            self.identity127.get().unwrap().lock().visit(ArenaRef::as_ptr(node) as usize,k,node.terminal_value,node.is_expanded());
        }
    }
    pub(crate) fn visit129_repeat(&self,node:&ArenaRef<MctsNode<M>>,k:[u64;3],n:u32){
        self.identity127.get().unwrap().lock().visit_repeat129(ArenaRef::as_ptr(node) as usize,k,node.terminal_value,node.is_expanded(),n);
    }
    // Canonical slot + graph traversal, pointer IDs assigned by first encounter.
    // Diagnostic noncryptographic fingerprint; no use for state equality.
    pub(crate) fn digest129(&self,root:ArenaRef<MctsNode<M>>)->serde_json::Value where M:std::hash::Hash{
        use std::hash::{Hash,Hasher};
        let mut h=std::collections::hash_map::DefaultHasher::new();
        let mut nodes=Vec::new();let mut ids=std::collections::HashMap::<usize,usize>::new();
        let add=|n:ArenaRef<MctsNode<M>>,nodes:&mut Vec<ArenaRef<MctsNode<M>>>,ids:&mut std::collections::HashMap<usize,usize>|{
            let k=ArenaRef::as_ptr(&n) as usize;
            if let Some(i)=ids.get(&k){*i}else{let i=nodes.len();nodes.push(n);ids.insert(k,i);i}
        };
        add(root,&mut nodes,&mut ids).hash(&mut h);
        for (i,b) in self.buckets.iter().enumerate(){
            let b=b.read();
            for (j,s) in b.slots.iter().enumerate(){
                if let Some(n)=s.node{(i,j,s.hash,add(n,&mut nodes,&mut ids)).hash(&mut h);}
            }
        }
        let mut i=0;let mut edges=0;
        while i<nodes.len(){
            let n=nodes[i];i+=1;
            (n.hash,n.terminal_value.map(f32::to_bits),n.n_total.load(Ordering::Relaxed),n.w_total.load(Ordering::Relaxed),
                n.rtt_n.load(Ordering::Relaxed),n.rtt_w.load(Ordering::Relaxed),n.rtt_m2.load(Ordering::Relaxed),n.is_expanded(),n.candidate_count(),n.materialized_count()).hash(&mut h);
            if let Some(c)=n.candidates.get(){for (m,p) in c.iter(){(m,p.to_bits()).hash(&mut h);}}
            for e in n.read_edges(){
                (e.mv,e.p.to_bits(),e.n.load(Ordering::Relaxed),e.w.load(Ordering::Relaxed),e.m2.load(Ordering::Relaxed),
                 e.virtual_losses.load(Ordering::Relaxed),e.virtual_value.load(Ordering::Relaxed),add(e.child,&mut nodes,&mut ids)).hash(&mut h);
                edges+=1;
            }
        }
        let s=self.snapshot127().unwrap();
        (s.lookups,s.bindings,s.visits,s.unique_inputs,s.unique_games,s.interned,s.bound_nodes).hash(&mut h);
        s.visited_inputs.hash(&mut h);
        for a in &self.proof111_stats{a.load(Ordering::Relaxed).hash(&mut h);}
        serde_json::json!({"hash":format!("{:016x}",h.finish()),"nodes":nodes.len(),"edges":edges,"tt_visits":s.visits})
    }
    // Serial quiescent operation only: include the entire live TT graph,
    // not just the promoted subtree; future expansion can reconnect old nodes.
    pub(crate) fn clear_stats128(&self,root:ArenaRef<MctsNode<M>>)->(usize,usize,u64){
        let mut todo=vec![root];
        for b in &self.buckets{
            let b=b.read();
            todo.extend(b.slots.iter().filter_map(|s|s.node));
        }
        let mut seen=std::collections::HashSet::new();let mut edges=0;let mut visits=0u64;
        while let Some(n)=todo.pop(){
            if !seen.insert(ArenaRef::as_ptr(&n) as usize){continue;}
            visits+=u64::from(n.n_total.swap(0,Ordering::Relaxed));
            n.w_total.store(0,Ordering::Relaxed);
            n.rtt_n.store(0,Ordering::Relaxed);n.rtt_w.store(0,Ordering::Relaxed);n.rtt_m2.store(0,Ordering::Relaxed);
            for e in n.read_edges(){
                assert_eq!(e.virtual_losses.load(Ordering::Relaxed),0);
                assert_eq!(f64::from_bits(e.virtual_value.load(Ordering::Relaxed)),0.);
                e.n.store(0,Ordering::Relaxed);e.w.store(0,Ordering::Relaxed);e.m2.store(0,Ordering::Relaxed);
                todo.push(e.child);edges+=1;
            }
        }
        (seen.len(),edges,visits)
    }
    pub(crate) fn snapshot127(&self)->Option<super::identity127::Stats>{
        self.identity127.get().map(|s|s.lock().snapshot())
    }

    /// P2 rebuild: enable decided-leaf certificates for nodes created from now on.
    pub fn set_decided_leaf(&self, on: bool) {
        self.decided_leaf
            .store(on, std::sync::atomic::Ordering::Relaxed);
    }

    #[inline]
    pub fn decided_leaf(&self) -> bool {
        self.decided_leaf.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn set_proof111_mode(&self, mode: u32) {
        self.proof111_mode.store(mode, Ordering::Relaxed);
    }
    #[inline]
    pub fn proof111_mode(&self) -> u32 {
        self.proof111_mode.load(Ordering::Relaxed)
    }
    pub fn evaluate_proof111<G:crate::game::GameState>(&self,state:&G,mode:u32)->Option<crate::mcts::proof111::Receipt>{
        if mode==7 {
            self.proof112_cache.get_or_init(crate::mcts::proof111::ProofCache::new).evaluate(state)
        }else{crate::mcts::proof111::evaluate(state,mode)}
    }
    pub fn record_proof111(&self, r: crate::mcts::proof111::Receipt) {
        for (a,v) in self.proof111_stats.iter().zip([1,r.profiles,r.candidates,r.screened,r.probes,u64::from(r.value==Some(1.)),u64::from(r.value==Some(-1.)),r.delta_checks,r.pressure_rejects,r.triple_checks,r.cache_hits,r.cache_misses,r.window_visits,r.shared_children,0]) {
            if v!=0 { a.fetch_add(v,Ordering::Relaxed); }
        }
    }
    pub fn record_proof113_parent(&self) {
        self.proof111_stats[12].fetch_add(88,Ordering::Relaxed);
        self.proof111_stats[14].fetch_add(1,Ordering::Relaxed);
    }
    pub fn proof111_snapshot(&self) -> [u64;15] {
        std::array::from_fn(|i|self.proof111_stats[i].load(Ordering::Relaxed))
    }
    pub fn new_enabled(enabled: bool) -> Self {
        Self::with_layout_163(
            enabled,
            crate::mcts::tie162::lazy_tt162(),
            crate::mcts::tie162::lazy_prefetch163(),
            crate::mcts::tie162::tt_reuse163(),
        )
    }

    /// `lazy = true`: Origin162 R03 lazy buckets (value-identical; see `TtBucket::lazy`).
    pub(crate) fn with_layout(enabled: bool, lazy: bool) -> Self {
        Self::with_layout_163(enabled, lazy, false, false)
    }

    /// Origin163 R03 layout constructor supporting lazy prefetch and thread-local bucket reuse.
    pub(crate) fn with_layout_163(enabled: bool, lazy: bool, lazy_prefetch: bool, reuse: bool) -> Self {
        let lazy = lazy || reuse;
        let lazy_prefetch = lazy_prefetch || reuse;
        let buckets = (0..NUM_BUCKETS)
            .map(|_| RwLock::new(if lazy { TtBucket::lazy(reuse) } else { TtBucket::new() }))
            .collect();
        let slot_ptrs = (0..NUM_BUCKETS)
            .map(|_| AtomicPtr::new(std::ptr::null_mut()))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let stats = (0..NUM_BUCKETS)
            .map(|_| TtBucketStats::new())
            .collect::<Vec<_>>()
            .into_boxed_slice();
        TranspositionTable {
            enabled,
            lazy,
            lazy_prefetch,
            reuse,
            buckets,
            slot_ptrs,
            stats,
            decided_leaf: std::sync::atomic::AtomicBool::new(false),
            proof111_mode: std::sync::atomic::AtomicU32::new(0),
            proof111_stats: std::array::from_fn(|_|AtomicU64::new(0)),
            proof112_cache:std::sync::OnceLock::new(),
            identity127:std::sync::OnceLock::new(),
            lock_wait_nanos: AtomicU64::new(0),
            max_lock_wait_nanos: AtomicU64::new(0),
            read_lock_wait_nanos: AtomicU64::new(0),
            max_read_lock_wait_nanos: AtomicU64::new(0),
            write_lock_wait_nanos: AtomicU64::new(0),
            max_write_lock_wait_nanos: AtomicU64::new(0),
        }
    }

    #[inline]
    fn bucket_idx(hash: u64) -> usize {
        (hash as usize) & (NUM_BUCKETS - 1)
    }

    /// Phase 7 F/G: slot start within a bucket. Uses the hash bits
    /// immediately above the bucket index so lock stripe selection and
    /// bucket-local probe starts draw from disjoint regions of the
    /// Zobrist key.
    #[inline]
    fn slot_start(hash: u64) -> usize {
        ((hash >> BUCKET_INDEX_BITS) as usize) & SLOT_MASK
    }

    #[inline(always)]
    fn probe_locked(
        bucket: &TtBucket<M>,
        hash: u64,
        slot_start: usize,
    ) -> Option<ArenaRef<MctsNode<M>>> {
        if bucket.slots.is_empty() {
            return None; // lazy bucket (R03): equivalent to a first vacant slot
        }
        for offset in 0..PROBE_WINDOW {
            let i = (slot_start + offset) & SLOT_MASK;
            // SAFETY: `i & SLOT_MASK` is in [0, MAX_ENTRIES_PER_BUCKET);
            // `bucket.slots.len() == MAX_ENTRIES_PER_BUCKET` by construction.
            let slot = unsafe { bucket.slots.get_unchecked(i) };
            if slot.hash == hash {
                if let Some(node) = slot.node {
                    return Some(node);
                }
            }
            if slot.is_vacant() {
                break;
            }
        }
        None
    }

    fn insert_missing_locked(
        bucket: &mut TtBucket<M>,
        slot_ptr: &AtomicPtr<TtSlot<M>>,
        hash: u64,
        terminal_value: Option<f32>,
        slot_start: usize,
    ) -> ArenaRef<MctsNode<M>> {
        bucket.ensure(slot_ptr); // lazy/reused bucket (R03): eager layout before the first insertion
        let mut insert_idx = slot_start;
        let mut min_n: u32 = u32::MAX;
        let mut min_idx = slot_start;
        let mut found_vacant = false;
        for offset in 0..PROBE_WINDOW {
            let i = (slot_start + offset) & SLOT_MASK;
            let slot = unsafe { bucket.slots.get_unchecked(i) };
            if slot.is_vacant() {
                insert_idx = i;
                found_vacant = true;
                break;
            }
            // Occupied — track lowest n_total candidate for eviction.
            // SAFETY: `slot.is_vacant()` would have returned true for
            // `node = None`; we are in the else branch, so node is Some.
            let n = unsafe { slot.node.unwrap_unchecked() }
                .n_total
                .load(Ordering::Relaxed);
            if n < min_n {
                min_n = n;
                min_idx = i;
            }
        }
        if !found_vacant {
            insert_idx = min_idx;
        }

        // Allocate the body in the bucket's Bump. Bumpalo's `alloc`
        // returns a `&mut T` whose lifetime is bound by `&self`, but the
        // allocation itself is stable until the Bump drops. We capture
        // the address as `NonNull<T>` and wrap in `ArenaRef`, whose
        // safety invariant is documented at its definition.
        let body = MctsNode::new(hash, terminal_value);
        let allocated: &mut MctsNode<M> = bucket.arena.alloc(body);
        let node = unsafe { ArenaRef::from_raw(NonNull::new_unchecked(allocated as *mut _)) };

        // Publish the new entry. SAFETY: insert_idx <= SLOT_MASK <
        // bucket.slots.len(); we hold the write guard so no other
        // thread observes this slot mid-update.
        unsafe {
            *bucket.slots.get_unchecked_mut(insert_idx) = TtSlot {
                hash,
                node: Some(node),
            };
        }
        if found_vacant && bucket.reuse_track {
            bucket.occupied.push(insert_idx as u16);
        }
        node
    }

    /// 해시에 해당하는 노드를 조회.
    /// 없으면 `terminal_value`로 새 노드를 생성하고 삽입.
    /// 있으면 기존 노드 반환 (always-replace 충돌 정책 → 먼저 들어온 것 우선).
    ///
    /// Phase 7 F (2026-04-26): open-addressing replacement for the
    /// pre-Phase-7 `HashMap` lookup. The fast path reads at most
    /// `PROBE_WINDOW` (= 8) 16-byte slots within a single bucket,
    /// terminating on either a hash match (HIT, return the slot's
    /// `ArenaRef`) or a vacant slot (MISS — insertion path).
    ///
    /// Lock ladder unchanged from Phase 6.2: read lock for probe,
    /// upgrade to write lock on miss. A second probe under write lock
    /// double-checks for racing writers before alloc + insert.
    pub fn get_or_create(&self, hash: u64, terminal_value: Option<f32>) -> ArenaRef<MctsNode<M>> {
        if !self.enabled {
            // Disabled TT: caller-owned ad-hoc node, leaked. This path is
            // hit only when `tt_enabled = false` (a few test/ablation
            // configs); leak per get_or_create is acceptable there.
            return leak_node(hash, terminal_value);
        }
        let bucket_idx = Self::bucket_idx(hash);
        let stats = &self.stats[bucket_idx];
        stats.get_or_create_calls.fetch_add(1, Ordering::Relaxed);
        let slot_start = Self::slot_start(hash);

        // v1.2 C5: one write lock. v1.1 probed under a read lock and, on a miss, re-probed under a write
        // lock; in a single-threaded search both give the same answer, and the read lock cost two
        // atomic operations per call. In a multi-threaded search readers of this bucket now wait.
        let t1 = crate::mcts::profiling::maybe_start_timer();
        let mut bucket = self.buckets[bucket_idx].write();
        if let Some(t1) = t1 {
            self.record_write_lock_wait(t1.elapsed().as_nanos() as u64);
        }
        if let Some(node) = Self::probe_locked(&bucket, hash, slot_start) {
            stats.hits.fetch_add(1, Ordering::Relaxed);
            return node;
        }

        stats.misses.fetch_add(1, Ordering::Relaxed);
        Self::insert_missing_locked(&mut bucket, &self.slot_ptrs[bucket_idx], hash, terminal_value, slot_start)
    }

    /// Resolve several child hashes while coalescing work by TT bucket.
    ///
    /// Small batches intentionally fall back to `get_or_create`: progressive
    /// widening often materializes only one edge, where the grouping scan would
    /// cost more than it saves. Larger batches preserve per-lookup hit/miss
    /// accounting while reducing repeated read/write lock acquisitions on the
    /// same bucket.
    pub fn get_or_create_batch(&self, lookups: &mut [TtLookup<M>]) {
        if lookups.is_empty() {
            return;
        }
        if !self.enabled {
            for lookup in lookups.iter_mut() {
                if lookup.node.is_none() {
                    lookup.node = Some(leak_node(lookup.hash, lookup.terminal_value));
                }
            }
            return;
        }
        if lookups.len() < 4 {
            for lookup in lookups.iter_mut() {
                if lookup.node.is_none() {
                    lookup.node = Some(self.get_or_create(lookup.hash, lookup.terminal_value));
                }
            }
            return;
        }

        if lookups.len() <= SCAN_BATCH_MAX {
            // v1.2 C1: small batches find each bucket's lookups by rescanning the tail, which costs less
            // than the grouping pass at this size; buckets and lookups come in the v1.1 order.
            let mut group: SmallVec<[u32; SCAN_BATCH_MAX]> = SmallVec::new();
            for i in 0..lookups.len() {
                if lookups[i].node.is_some() {
                    continue;
                }
                let bucket_idx = Self::bucket_idx(lookups[i].hash);
                group.clear();
                for j in i..lookups.len() {
                    if lookups[j].node.is_none() && Self::bucket_idx(lookups[j].hash) == bucket_idx {
                        group.push(j as u32);
                    }
                }
                self.resolve_group(bucket_idx, &group, lookups);
            }
            return;
        }

        // v1.2 C1: group the pending lookups by bucket in one pass. The v1.1 form rescanned the tail of
        // `lookups` once per distinct bucket, which is quadratic for wide expansions (gomoku15 expands
        // ~200 children into ~200 of the 256 buckets). Buckets are still visited in the order of their
        // first pending lookup and each bucket's lookups in index order, so probes, inserts, Bump
        // allocations and TT-pool pops happen in exactly the v1.1 sequence. The per-bucket list tails
        // live in an epoch-stamped thread-local scratch, so a call costs O(lookups) and clears no
        // 256-entry array (most calls carry fewer than ten lookups).
        const NO_LOOKUP: u32 = u32::MAX;
        let mut next: SmallVec<[u32; 256]> = SmallVec::from_elem(NO_LOOKUP, lookups.len());
        let mut groups: SmallVec<[(u16, u32); 256]> = SmallVec::new();
        let grouped = BATCH_GROUP_SCRATCH
            .try_with(|cell| {
                let mut scratch = cell.borrow_mut();
                let epoch = scratch.next_epoch();
                for (j, lookup) in lookups.iter().enumerate() {
                    if lookup.node.is_some() {
                        continue;
                    }
                    let b = Self::bucket_idx(lookup.hash);
                    if scratch.stamp[b] != epoch {
                        scratch.stamp[b] = epoch;
                        groups.push((b as u16, j as u32));
                    } else {
                        next[scratch.last[b] as usize] = j as u32;
                    }
                    scratch.last[b] = j as u32;
                }
            })
            .is_ok();
        if !grouped {
            // Thread-local storage is being torn down: group with local arrays instead.
            let mut first = [NO_LOOKUP; NUM_BUCKETS];
            let mut last = [NO_LOOKUP; NUM_BUCKETS];
            for (j, lookup) in lookups.iter().enumerate() {
                if lookup.node.is_some() {
                    continue;
                }
                let b = Self::bucket_idx(lookup.hash);
                if first[b] == NO_LOOKUP {
                    first[b] = j as u32;
                    groups.push((b as u16, j as u32));
                } else {
                    next[last[b] as usize] = j as u32;
                }
                last[b] = j as u32;
            }
        }

        let mut group: SmallVec<[u32; 16]> = SmallVec::new();
        for &(b, head) in groups.iter() {
            group.clear();
            let mut cursor = head;
            while cursor != NO_LOOKUP {
                group.push(cursor);
                cursor = next[cursor as usize];
            }
            self.resolve_group(b as usize, &group, lookups);
        }
    }

    /// Resolve one bucket's pending lookups (indices into `lookups`, ascending) under a single write lock.
    ///
    /// v1.2 C5: v1.1 took a read lock to probe every lookup of the group and then, if any missed, a write
    /// lock to re-probe and insert the misses. The two phases are kept, in the same order, under one
    /// write lock, so a single-threaded search makes the same probes and inserts and gets the same
    /// nodes; a missing group costs one lock instead of two. In a multi-threaded search other readers of
    /// the bucket wait during the probes. v1.2 C4: the counters are summed per group and added once.
    fn resolve_group(&self, bucket_idx: usize, group: &[u32], lookups: &mut [TtLookup<M>]) {
        let stats = &self.stats[bucket_idx];
        let (mut hits, mut inserted) = (0u64, 0u64);
        {
            let t0 = crate::mcts::profiling::maybe_start_timer();
            let mut bucket = self.buckets[bucket_idx].write();
            if let Some(t0) = t0 {
                self.record_write_lock_wait(t0.elapsed().as_nanos() as u64);
            }
            let mut misses: SmallVec<[u32; 16]> = SmallVec::new();
            for &j in group {
                let lookup = &mut lookups[j as usize];
                if let Some(node) = Self::probe_locked(&bucket, lookup.hash, Self::slot_start(lookup.hash)) {
                    hits += 1;
                    lookup.node = Some(node);
                } else {
                    misses.push(j);
                }
            }
            for &j in misses.iter() {
                let lookup = &mut lookups[j as usize];
                let slot_start = Self::slot_start(lookup.hash);
                let node = if let Some(node) = Self::probe_locked(&bucket, lookup.hash, slot_start) {
                    hits += 1;
                    node
                } else {
                    inserted += 1;
                    Self::insert_missing_locked(
                        &mut bucket,
                        &self.slot_ptrs[bucket_idx],
                        lookup.hash,
                        lookup.terminal_value,
                        slot_start,
                    )
                };
                lookup.node = Some(node);
            }
        }
        stats.get_or_create_calls.fetch_add(group.len() as u64, Ordering::Relaxed);
        if hits > 0 {
            stats.hits.fetch_add(hits, Ordering::Relaxed);
        }
        if inserted > 0 {
            stats.misses.fetch_add(inserted, Ordering::Relaxed);
        }
    }

    /// The v1.1 `get_or_create_batch`, verbatim: rescans the tail of `lookups` once per distinct bucket.
    /// Kept as the reference for `batch_grouping_matches_v11_sequence`.
    #[cfg(test)]
    pub(crate) fn get_or_create_batch_scan(&self, lookups: &mut [TtLookup<M>]) {
        if lookups.is_empty() {
            return;
        }
        if !self.enabled {
            for lookup in lookups.iter_mut() {
                if lookup.node.is_none() {
                    lookup.node = Some(leak_node(lookup.hash, lookup.terminal_value));
                }
            }
            return;
        }
        if lookups.len() < 4 {
            for lookup in lookups.iter_mut() {
                if lookup.node.is_none() {
                    lookup.node = Some(self.get_or_create(lookup.hash, lookup.terminal_value));
                }
            }
            return;
        }

        for i in 0..lookups.len() {
            if lookups[i].node.is_some() {
                continue;
            }
            let bucket_idx = Self::bucket_idx(lookups[i].hash);
            let stats = &self.stats[bucket_idx];
            let mut misses: SmallVec<[usize; 16]> = SmallVec::new();

            {
                let t0 = crate::mcts::profiling::maybe_start_timer();
                let bucket = self.buckets[bucket_idx].read();
                if let Some(t0) = t0 {
                    self.record_read_lock_wait(t0.elapsed().as_nanos() as u64);
                }

                for j in i..lookups.len() {
                    if lookups[j].node.is_some() || Self::bucket_idx(lookups[j].hash) != bucket_idx
                    {
                        continue;
                    }

                    stats.get_or_create_calls.fetch_add(1, Ordering::Relaxed);
                    let hash = lookups[j].hash;
                    let slot_start = Self::slot_start(hash);
                    if let Some(node) = Self::probe_locked(&bucket, hash, slot_start) {
                        stats.hits.fetch_add(1, Ordering::Relaxed);
                        lookups[j].node = Some(node);
                    } else {
                        misses.push(j);
                    }
                }
            }

            if misses.is_empty() {
                continue;
            }

            let t1 = crate::mcts::profiling::maybe_start_timer();
            let mut bucket = self.buckets[bucket_idx].write();
            if let Some(t1) = t1 {
                self.record_write_lock_wait(t1.elapsed().as_nanos() as u64);
            }

            for j in misses {
                if lookups[j].node.is_some() {
                    continue;
                }
                let hash = lookups[j].hash;
                let slot_start = Self::slot_start(hash);
                let node = if let Some(node) = Self::probe_locked(&bucket, hash, slot_start) {
                    stats.hits.fetch_add(1, Ordering::Relaxed);
                    node
                } else {
                    stats.misses.fetch_add(1, Ordering::Relaxed);
                    Self::insert_missing_locked(
                        &mut bucket,
                        &self.slot_ptrs[bucket_idx],
                        hash,
                        lookups[j].terminal_value,
                        slot_start,
                    )
                };
                lookups[j].node = Some(node);
            }
        }
    }

    /// Phase 7 C (2026-04-26): allocate (or look up) the per-node edge
    /// slab in the bucket's bumpalo Bump.
    ///
    /// Idempotent: if `node.edges_ptr` is already non-null, returns the
    /// existing (ptr, cap) under an Acquire load — no lock taken. On
    /// first call, takes the bucket write lock, allocates a slab of
    /// `n_candidates` `MctsEdge<M>` slots in `bucket.arena`, and
    /// publishes the pointer via Release-store.
    ///
    /// # Memory ordering
    ///   - Writer: bucket-write-locked alloc, then `edges_ptr.store(Release)`,
    ///     then `edges_cap` is implicit (capacity = `n_candidates`,
    ///     known to all callers via `node.candidates`).
    ///   - Reader (in `materialize_edges` fill loop): observes the
    ///     non-null ptr via Acquire load, then writes to slots under
    ///     `materialize_lock`.
    ///   - Lock-free PUCT reader (`MctsNode::read_edges`): sees ptr
    ///     publication transitively via the Release-store of
    ///     `edge_cursor` at the end of the materialize fill loop.
    ///
    /// # Safety
    ///   The returned pointer is valid for `n_candidates` aligned
    ///   `MctsEdge<M>` slots and remains valid until the bucket's Bump
    ///   is dropped (i.e., until the engine's TT drops). All writes to
    ///   the slab MUST be serialized via `node.materialize_lock`.
    pub fn allocate_edge_slab<MM: Copy + Send + Sync + 'static>(
        &self,
        node: &MctsNode<MM>,
        n_candidates: usize,
    ) -> (*mut MctsEdge<MM>, u32) {
        debug_assert!(n_candidates > 0);
        // Fast path: slab already published.
        let existing = node.edges_ptr.load(Ordering::Acquire);
        if !existing.is_null() {
            // The cap was set once and is not stored on the node — it
            // is implicit in `node.candidates.get().unwrap().len()`.
            // Callers that need it should consult that. We return the
            // published pointer plus the *requested* `n_candidates`
            // verbatim; callers always pass `candidates.len()`, so the
            // cap is identical across calls.
            return (existing as *mut MctsEdge<MM>, n_candidates as u32);
        }

        let idx = Self::bucket_idx(node.hash);
        // Slab alloc requires bucket write lock (per the unsafe Sync
        // discipline on TtBucket: only write guards may touch arena).
        let t0 = crate::mcts::profiling::maybe_start_timer();
        let mut bucket = self.buckets[idx].write();
        if let Some(t0) = t0 {
            self.record_write_lock_wait(t0.elapsed().as_nanos() as u64);
        }
        bucket.ensure(&self.slot_ptrs[idx]); // no-op: the node was inserted into this bucket

        // Double-check after acquiring the write lock.
        let existing = node.edges_ptr.load(Ordering::Relaxed);
        if !existing.is_null() {
            return (existing as *mut MctsEdge<MM>, n_candidates as u32);
        }

        let layout =
            std::alloc::Layout::array::<MctsEdge<MM>>(n_candidates).expect("MctsEdge slab layout");
        // SAFETY: `Bump::alloc_layout` returns a `NonNull<u8>` with the
        // requested layout. The pointer is valid until the Bump drops
        // (the TT owns the bucket; the bucket owns the Bump).
        let raw = bucket.arena.alloc_layout(layout);
        let slab_ptr = raw.as_ptr() as *mut MctsEdge<MM>;

        // Release-store publishes the pointer to lock-free readers.
        node.edges_ptr.store(slab_ptr, Ordering::Release);

        (slab_ptr, n_candidates as u32)
    }

    /// Architectural prefetch hint for the cache line that the next
    /// `get_or_create(hash, _)` will read on its read-lock fast path.
    ///
    /// Intended call pattern (callers race the L2/L3 fetch with other
    /// useful work between the hint and the actual access):
    /// ```ignore
    /// let h = state.hash();
    /// tt.prefetch(h);          // <-- issue here
    /// // ~30+ cycles of cheap work …
    /// let n = tt.get_or_create(h, tv);
    /// ```
    ///
    /// No semantic effect on any architecture — `_mm_prefetch` is
    /// non-faulting and does not perturb program-visible state. On
    /// non-x86_64 targets this fn is a no-op.
    #[inline(always)]
    pub fn prefetch(&self, hash: u64) {
        if !self.enabled || (self.lazy && !self.lazy_prefetch) {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            let bucket_idx = Self::bucket_idx(hash);
            let slot_start = Self::slot_start(hash);
            unsafe {
                use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
                if self.lazy {
                    let base = self.slot_ptrs[bucket_idx].load(Ordering::Acquire);
                    if !base.is_null() {
                        _mm_prefetch::<_MM_HINT_T0>(base.add(slot_start) as *const i8);
                    }
                } else {
                    let bucket_ptr = self.buckets[bucket_idx].data_ptr();
                    let slot_ptr = (*bucket_ptr).slots.as_ptr().add(slot_start);
                    _mm_prefetch::<_MM_HINT_T0>(slot_ptr as *const i8);
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = hash;
        }
    }

    /// 조회만 (삽입 없음)
    /// Phase 7 F (2026-04-26): open-addressing probe — same probe
    /// window as `get_or_create` fast path.
    pub fn get(&self, hash: u64) -> Option<ArenaRef<MctsNode<M>>> {
        if !self.enabled {
            return None;
        }
        let bucket_idx = Self::bucket_idx(hash);
        self.stats[bucket_idx]
            .get_calls
            .fetch_add(1, Ordering::Relaxed);
        let slot_start = Self::slot_start(hash);
        let t0 = crate::mcts::profiling::maybe_start_timer();
        let bucket = self.buckets[bucket_idx].read();
        if let Some(t0) = t0 {
            self.record_read_lock_wait(t0.elapsed().as_nanos() as u64);
        }
        if bucket.slots.is_empty() {
            return None; // lazy bucket (R03)
        }
        for offset in 0..PROBE_WINDOW {
            let i = (slot_start + offset) & SLOT_MASK;
            let slot = unsafe { bucket.slots.get_unchecked(i) };
            if slot.hash == hash {
                return slot.node;
            }
            if slot.is_vacant() {
                return None;
            }
        }
        None
    }

    /// Origin162 R03 diagnostic: buckets holding a slot array (every bucket of an eager table).
    pub fn materialized_buckets(&self) -> usize {
        self.buckets.iter().filter(|b| !b.read().slots.is_empty()).count()
    }

    /// Origin163 R03 diagnostic: buckets satisfied from the thread-local bucket pool.
    pub fn reused_buckets(&self) -> usize {
        if !self.reuse {
            return 0;
        }
        self.buckets.iter().filter(|b| b.read().reused_from_pool).count()
    }

    pub fn is_lazy(&self) -> bool {
        self.lazy
    }

    pub fn size(&self) -> usize {
        if !self.enabled {
            return 0;
        }
        if self.reuse {
            return self.buckets.iter().map(|b| b.read().occupied.len()).sum();
        }
        // Phase 7 F/G: linear count of occupied slots per bucket. With
        // TOTAL_TT_SLOTS = 256 K, this is only used for diagnostics,
        // not the hot path.
        self.buckets
            .iter()
            .map(|b| {
                let bucket = b.read();
                bucket.slots.iter().filter(|s| !s.is_vacant()).count()
            })
            .sum()
    }

    pub fn hit_rate(&self) -> f64 {
        let (h, m) = self
            .stats
            .iter()
            .fold((0_u64, 0_u64), |(hits, misses), bucket| {
                (
                    hits + bucket.hits.load(Ordering::Relaxed),
                    misses + bucket.misses.load(Ordering::Relaxed),
                )
            });
        let h = h as f64;
        let m = m as f64;
        if h + m > 0.0 {
            h / (h + m)
        } else {
            0.0
        }
    }

    fn record_read_lock_wait(&self, wait_nanos: u64) {
        self.record_lock_wait(wait_nanos);
        if !crate::mcts::profiling::hot_path_metrics_enabled() {
            return;
        }
        self.read_lock_wait_nanos
            .fetch_add(wait_nanos, Ordering::Relaxed);
        update_max_atomic(&self.max_read_lock_wait_nanos, wait_nanos);
    }

    fn record_write_lock_wait(&self, wait_nanos: u64) {
        self.record_lock_wait(wait_nanos);
        if !crate::mcts::profiling::hot_path_metrics_enabled() {
            return;
        }
        self.write_lock_wait_nanos
            .fetch_add(wait_nanos, Ordering::Relaxed);
        update_max_atomic(&self.max_write_lock_wait_nanos, wait_nanos);
    }

    fn record_lock_wait(&self, wait_nanos: u64) {
        if !crate::mcts::profiling::hot_path_metrics_enabled() {
            return;
        }
        self.lock_wait_nanos
            .fetch_add(wait_nanos, Ordering::Relaxed);
        update_max_atomic(&self.max_lock_wait_nanos, wait_nanos);
    }

    pub fn contention_snapshot(&self) -> TtContentionSnapshot {
        let (get_or_create_calls, get_calls) =
            self.stats
                .iter()
                .fold((0_u64, 0_u64), |(goc, get), bucket| {
                    (
                        goc + bucket.get_or_create_calls.load(Ordering::Relaxed),
                        get + bucket.get_calls.load(Ordering::Relaxed),
                    )
                });
        TtContentionSnapshot {
            get_or_create_calls,
            get_calls,
            lock_wait_nanos: self.lock_wait_nanos.load(Ordering::Relaxed),
            max_lock_wait_nanos: self.max_lock_wait_nanos.load(Ordering::Relaxed),
            read_lock_wait_nanos: self.read_lock_wait_nanos.load(Ordering::Relaxed),
            max_read_lock_wait_nanos: self.max_read_lock_wait_nanos.load(Ordering::Relaxed),
            write_lock_wait_nanos: self.write_lock_wait_nanos.load(Ordering::Relaxed),
            max_write_lock_wait_nanos: self.max_write_lock_wait_nanos.load(Ordering::Relaxed),
        }
    }
}

fn update_max_atomic(max: &AtomicU64, value: u64) {
    let mut prev = max.load(Ordering::Relaxed);
    while value > prev {
        match max.compare_exchange(prev, value, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(cur) => prev = cur,
        }
    }
}

impl<M: Copy + Send + Sync + 'static> Default for TranspositionTable<M> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::{TranspositionTable, TtLookup, BUCKET_INDEX_BITS};
    use crate::mcts::node::ArenaRef;
    use std::sync::{Arc, Barrier};
    use std::thread;

    /// v1.2 C1: the one-pass bucket grouping performs the v1.1 probe/insert sequence exactly. Two
    /// tables fed the same random batches (hits, in-batch duplicates, crowded buckets that force
    /// eviction, pre-resolved lookups) must end with the same slot layout, the same per-bucket
    /// counters and the same lookup-to-node identity pattern, in every layout mode.
    #[test]
    fn batch_grouping_matches_v11_sequence() {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};
        use std::collections::HashMap;
        use std::sync::atomic::Ordering;
        fn identity_ids(batch: &[TtLookup<u16>]) -> Vec<usize> {
            let mut ids: HashMap<usize, usize> = HashMap::new();
            batch
                .iter()
                .map(|l| {
                    let k = ArenaRef::as_ptr(l.node.as_ref().unwrap()) as usize;
                    let next = ids.len();
                    *ids.entry(k).or_insert(next)
                })
                .collect()
        }
        for (mode, &(lazy, prefetch, reuse)) in
            [(false, false, false), (true, false, false), (true, true, false), (true, true, true)].iter().enumerate()
        {
            let a = TranspositionTable::<u16>::with_layout_163(true, lazy, prefetch, reuse);
            let b = TranspositionTable::<u16>::with_layout_163(true, lazy, prefetch, reuse);
            let mut rng = StdRng::seed_from_u64(0x5eed_1204 + mode as u64);
            let mut seen: Vec<u64> = Vec::new();
            for round in 0..2500 {
                let n = rng.gen_range(0..320);
                let hot = rng.gen_range(0..256u64);
                let mut batch_a: Vec<TtLookup<u16>> = Vec::with_capacity(n);
                let mut batch_b: Vec<TtLookup<u16>> = Vec::with_capacity(n);
                for _ in 0..n {
                    let r = rng.gen_range(0..100u32);
                    let h = if r < 25 && !seen.is_empty() {
                        seen[rng.gen_range(0..seen.len())]
                    } else if r < 50 {
                        (rng.gen::<u64>() & !0xff) | hot
                    } else {
                        rng.gen::<u64>()
                    };
                    let tv = if rng.gen_range(0..10u32) == 0 { Some(rng.gen::<f32>()) } else { None };
                    let mut la = TtLookup::new(h, tv);
                    let mut lb = TtLookup::new(h, tv);
                    if rng.gen_range(0..20u32) == 0 {
                        la.node = Some(a.get_or_create(h, tv));
                        lb.node = Some(b.get_or_create(h, tv));
                    }
                    batch_a.push(la);
                    batch_b.push(lb);
                }
                a.get_or_create_batch(&mut batch_a);
                b.get_or_create_batch_scan(&mut batch_b);
                for (la, lb) in batch_a.iter().zip(batch_b.iter()) {
                    let (na, nb) = (la.node.unwrap(), lb.node.unwrap());
                    assert_eq!(na.hash, nb.hash, "mode {mode} round {round}");
                    assert_eq!(na.terminal_value.map(f32::to_bits), nb.terminal_value.map(f32::to_bits));
                }
                assert_eq!(identity_ids(&batch_a), identity_ids(&batch_b), "mode {mode} round {round}");
                seen.extend(batch_a.iter().map(|l| l.hash));
            }
            for i in 0..super::NUM_BUCKETS {
                let (ba, bb) = (a.buckets[i].read(), b.buckets[i].read());
                assert_eq!(ba.slots.len(), bb.slots.len(), "mode {mode} bucket {i}");
                for (sa, sb) in ba.slots.iter().zip(bb.slots.iter()) {
                    assert_eq!(sa.hash, sb.hash, "mode {mode} bucket {i}");
                    assert_eq!(sa.node.map(|n| n.hash), sb.node.map(|n| n.hash), "mode {mode} bucket {i}");
                }
                let (xa, xb) = (&a.stats[i], &b.stats[i]);
                assert_eq!(xa.hits.load(Ordering::Relaxed), xb.hits.load(Ordering::Relaxed));
                assert_eq!(xa.misses.load(Ordering::Relaxed), xb.misses.load(Ordering::Relaxed));
                assert_eq!(
                    xa.get_or_create_calls.load(Ordering::Relaxed),
                    xb.get_or_create_calls.load(Ordering::Relaxed)
                );
            }
        }
    }

    #[test]
    fn disabled_table_does_not_merge_or_store_nodes() {
        let tt = TranspositionTable::<usize>::new_enabled(false);
        let a = tt.get_or_create(123, None);
        let b = tt.get_or_create(123, None);

        assert_eq!(tt.size(), 0);
        assert!(tt.get(123).is_none());
        assert!(!ArenaRef::ptr_eq(&a, &b));
    }

    #[test]
    fn identity_hasher_preserves_distinct_u64_keys() {
        let tt = TranspositionTable::<usize>::new_enabled(true);
        let a = tt.get_or_create(0, None);
        let b = tt.get_or_create(u64::MAX, None);
        let c = tt.get_or_create(0x0102_0304_0506_0708, None);

        assert!(ArenaRef::ptr_eq(&a, &tt.get(0).unwrap()));
        assert!(ArenaRef::ptr_eq(&b, &tt.get(u64::MAX).unwrap()));
        assert!(ArenaRef::ptr_eq(
            &c,
            &tt.get(0x0102_0304_0506_0708).unwrap()
        ));
        assert!(!ArenaRef::ptr_eq(&a, &b));
        assert!(!ArenaRef::ptr_eq(&a, &c));
        assert!(!ArenaRef::ptr_eq(&b, &c));
    }

    #[test]
    fn bucket_and_slot_indices_use_disjoint_hash_bits() {
        let base = 0_u64;
        let bucket_bit = 1_u64;
        let slot_bit = 1_u64 << BUCKET_INDEX_BITS;

        assert_ne!(
            TranspositionTable::<usize>::bucket_idx(base),
            TranspositionTable::<usize>::bucket_idx(base ^ bucket_bit)
        );
        assert_eq!(
            TranspositionTable::<usize>::slot_start(base),
            TranspositionTable::<usize>::slot_start(base ^ bucket_bit)
        );

        assert_eq!(
            TranspositionTable::<usize>::bucket_idx(base),
            TranspositionTable::<usize>::bucket_idx(base ^ slot_bit)
        );
        assert_ne!(
            TranspositionTable::<usize>::slot_start(base),
            TranspositionTable::<usize>::slot_start(base ^ slot_bit)
        );
    }

    #[test]
    fn batch_get_or_create_matches_sequential_duplicate_semantics() {
        let tt = TranspositionTable::<usize>::new_enabled(true);
        let mut lookups = [
            TtLookup::new(0x101, None),
            TtLookup::new(0x202, None),
            TtLookup::new(0x101, Some(0.5)),
            TtLookup::new(0x303, Some(-1.0)),
        ];

        tt.get_or_create_batch(&mut lookups);

        let a = lookups[0].node.unwrap();
        let b = lookups[1].node.unwrap();
        let a_dup = lookups[2].node.unwrap();
        let c = lookups[3].node.unwrap();

        assert!(ArenaRef::ptr_eq(&a, &a_dup));
        assert!(!ArenaRef::ptr_eq(&a, &b));
        assert!(!ArenaRef::ptr_eq(&a, &c));
        assert_eq!(tt.size(), 3);
        assert!(ArenaRef::ptr_eq(&a, &tt.get(0x101).unwrap()));
        assert!(ArenaRef::ptr_eq(&b, &tt.get(0x202).unwrap()));
        assert!(ArenaRef::ptr_eq(&c, &tt.get(0x303).unwrap()));

        let contention = tt.contention_snapshot();
        assert_eq!(contention.get_or_create_calls, 4);
        assert!((tt.hit_rate() - 0.25).abs() < 1e-9);
    }

    #[test]
    fn batch_get_or_create_uses_existing_nodes() {
        let tt = TranspositionTable::<usize>::new_enabled(true);
        let existing = tt.get_or_create(0xfeed, None);
        let mut lookups = [
            TtLookup::new(0xfeed, Some(1.0)),
            TtLookup::new(0xbeef, None),
            TtLookup::new(0xfeed, None),
            TtLookup::new(0xbeef, Some(-1.0)),
        ];

        tt.get_or_create_batch(&mut lookups);

        assert!(ArenaRef::ptr_eq(&existing, &lookups[0].node.unwrap()));
        assert!(ArenaRef::ptr_eq(&existing, &lookups[2].node.unwrap()));
        assert!(ArenaRef::ptr_eq(
            &lookups[1].node.unwrap(),
            &lookups[3].node.unwrap()
        ));
        assert_eq!(tt.size(), 2);
    }

    #[test]
    fn concurrent_get_or_create_same_hash_publishes_one_node() {
        let tt = Arc::new(TranspositionTable::<usize>::new_enabled(true));
        let barrier = Arc::new(Barrier::new(8));
        let mut handles = Vec::new();

        for _ in 0..8 {
            let tt = Arc::clone(&tt);
            let barrier = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                barrier.wait();
                tt.get_or_create(0xfeed_beef_cafe_babe, None)
            }));
        }

        let first = handles.remove(0).join().unwrap();
        for handle in handles {
            let node = handle.join().unwrap();
            assert!(ArenaRef::ptr_eq(&first, &node));
        }
        assert!(ArenaRef::ptr_eq(
            &first,
            &tt.get(0xfeed_beef_cafe_babe).unwrap()
        ));
        assert_eq!(tt.size(), 1);
    }

    // Origin162 R03/R04: lazy buckets answer exactly as eager ones.
    #[test]
    fn lazy_bucket_probe_is_a_miss_and_first_insert_materializes_one_bucket() {
        use super::NUM_BUCKETS;
        let tt = TranspositionTable::<usize>::with_layout(true, true);
        assert!(tt.is_lazy());
        assert_eq!(tt.materialized_buckets(), 0);
        assert!(tt.get(0).is_none(), "hash 0 equals the vacant pattern and must still miss");
        assert!(tt.get(0x1234_5678_9abc_def0).is_none());
        assert_eq!(tt.materialized_buckets(), 0, "lookups do not materialize");
        let node = tt.get_or_create(0x1234_5678_9abc_def0, None);
        assert_eq!(tt.materialized_buckets(), 1);
        assert!(ArenaRef::ptr_eq(&node, &tt.get(0x1234_5678_9abc_def0).unwrap()));
        assert_eq!(tt.size(), 1);
        let eager = TranspositionTable::<usize>::with_layout(true, false);
        assert_eq!(eager.materialized_buckets(), NUM_BUCKETS);
        assert!(eager.get(0).is_none());
    }

    #[test]
    fn lazy_and_eager_tables_agree_on_a_colliding_operation_sequence() {
        use super::NUM_BUCKETS;
        use std::sync::atomic::Ordering;
        let eager = TranspositionTable::<usize>::with_layout(true, false);
        let lazy = TranspositionTable::<usize>::with_layout(true, true);
        let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
        for step in 0..20_000u64 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            // few buckets and few probe windows, so windows overflow and evict
            let bucket = (x >> 33) % 7;
            let slot = (x >> 41) % 24;
            let tag = (x >> 50) % 64;
            let hash = bucket | (slot << BUCKET_INDEX_BITS) | (tag << 40) | 1;
            match step % 3 {
                0 | 1 => {
                    let a = eager.get_or_create(hash, None);
                    let b = lazy.get_or_create(hash, None);
                    assert_eq!(a.hash, b.hash);
                    // give nodes different visit counts so the eviction choice is exercised
                    let n = ((x >> 20) % 5) as u32;
                    a.n_total.store(n, Ordering::Relaxed);
                    b.n_total.store(n, Ordering::Relaxed);
                }
                _ => {
                    let a = eager.get(hash).map(|n| n.hash);
                    let b = lazy.get(hash).map(|n| n.hash);
                    assert_eq!(a, b, "lookup differs at step {step}");
                }
            }
            if step % 997 == 0 {
                assert_eq!(eager.size(), lazy.size());
            }
        }
        assert_eq!(eager.size(), lazy.size());
        assert!(lazy.materialized_buckets() <= 7);
        assert_eq!(eager.materialized_buckets(), NUM_BUCKETS);
    }

    // Origin163 R03/R04: lock-free lazy prefetch and thread-local bucket reuse.
    #[test]
    fn tt_lazy_prefetch_matches_eager() {
        use std::sync::atomic::Ordering;
        let eager = TranspositionTable::<usize>::with_layout_163(true, false, false, false);
        let lp = TranspositionTable::<usize>::with_layout_163(true, true, true, false);
        let h = 0x1122_3344_5566_7705u64;
        let bidx = TranspositionTable::<usize>::bucket_idx(h);
        assert!(lp.slot_ptrs[bidx].load(Ordering::Acquire).is_null());
        lp.prefetch(h); // safe no-op before materialization
        let a = eager.get_or_create(h, None);
        let b = lp.get_or_create(h, None);
        assert_eq!(a.hash, b.hash);
        assert!(!lp.slot_ptrs[bidx].load(Ordering::Acquire).is_null());
        lp.prefetch(h); // prefetches materialized bucket
        assert_eq!(eager.size(), lp.size());
        assert_eq!(lp.reused_buckets(), 0);
    }

    #[test]
    fn tt_reuse_recycles_cleanly_across_searches() {
        use std::sync::atomic::Ordering;
        // Distinct move type isolates this test's thread-local pool from parallel tests.
        #[derive(Clone, Copy)]
        struct TestMove163(u16);
        let mut x: u64 = 0x517c_c1b7_2722_0a95;
        let mut first_hashes = Vec::new();
        for round in 0..3u64 {
            let eager = TranspositionTable::<TestMove163>::with_layout_163(true, false, false, false);
            let reused = TranspositionTable::<TestMove163>::with_layout_163(true, true, true, true);
            for step in 0..6_000u64 {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let bucket = (x >> 33) % 11;
                let slot = (x >> 41) % 24;
                let tag = ((x >> 50) % 64) + round * 128;
                let hash = bucket | (slot << BUCKET_INDEX_BITS) | (tag << 40) | 1;
                if round == 0 && step < 64 {
                    first_hashes.push(hash);
                }
                let a = eager.get_or_create(hash, None);
                let b = reused.get_or_create(hash, None);
                assert_eq!(a.hash, b.hash);
                let n = ((x >> 20) % 5) as u32;
                a.n_total.store(n, Ordering::Relaxed);
                b.n_total.store(n, Ordering::Relaxed);
                reused.prefetch(hash);
            }
            if round > 0 {
                for &old_h in &first_hashes {
                    assert!(reused.get(old_h).is_none(), "stale hash survived bucket recycling");
                }
                assert!(reused.reused_buckets() > 0, "expected pooled buckets on round {round}");
            }
            let scan_count: usize = reused
                .buckets
                .iter()
                .map(|b| b.read().slots.iter().filter(|s| !s.is_vacant()).count())
                .sum();
            assert_eq!(reused.size(), scan_count, "O(256) occupied size diverged from full scan");
            assert_eq!(reused.size(), eager.size());
        }
    }

    #[test]
    fn tt_reuse_concurrent_read_write_and_prefetch() {
        use std::sync::Arc;
        #[derive(Clone, Copy)]
        struct ConcMove163(u8);
        let tt = Arc::new(TranspositionTable::<ConcMove163>::with_layout_163(true, true, true, true));
        let mut handles = Vec::new();
        for tid in 0..4u64 {
            let tt_c = Arc::clone(&tt);
            handles.push(std::thread::spawn(move || {
                let mut batch = Vec::with_capacity(16);
                for k in 0..500u64 {
                    let h = ((tid * 1000 + k).wrapping_mul(0x9e37_79b9_7f4a_7c15)) | 1;
                    tt_c.prefetch(h);
                    let n = tt_c.get_or_create(h, None);
                    assert_eq!(n.hash, h);
                    batch.push(TtLookup::new(h ^ 0x1000, None));
                    if batch.len() == 16 {
                        tt_c.get_or_create_batch(&mut batch);
                        assert!(batch.iter().all(|l| l.node.is_some()));
                        batch.clear();
                    }
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        let scan_count: usize = tt
            .buckets
            .iter()
            .map(|b| b.read().slots.iter().filter(|s| !s.is_vacant()).count())
            .sum();
        assert_eq!(tt.size(), scan_count);
    }

    #[test]
    fn tt_pool164_homeostatic_cross_typeid_cap_and_clear() {
        #[derive(Clone, Copy)]
        struct M164A(u16);
        #[derive(Clone, Copy)]
        struct M164B(u32);
        #[derive(Clone, Copy)]
        struct M164C(u64);
        let _ = super::clear_thread_local_tt_pool164();
        assert_eq!(super::thread_local_tt_pool_bytes164(), 0);
        let cap = super::tt_pool_cap_bytes164();
        // Materialize all 256 buckets across three distinct TypeIds (3 * ~20 MiB > 32 MiB cap).
        for round in 0..2u64 {
            let ta = TranspositionTable::<M164A>::with_layout_163(true, true, true, true);
            let tb = TranspositionTable::<M164B>::with_layout_163(true, true, true, true);
            let tc = TranspositionTable::<M164C>::with_layout_163(true, true, true, true);
            for b in 0..super::NUM_BUCKETS as u64 {
                let h = b | ((round + 1) << 16) | 1;
                let _ = ta.get_or_create(h, None);
                let _ = tb.get_or_create(h, None);
                let _ = tc.get_or_create(h, None);
            }
            drop(ta);
            assert!(super::thread_local_tt_pool_bytes164() <= cap);
            drop(tb);
            assert!(super::thread_local_tt_pool_bytes164() <= cap);
            drop(tc);
            assert!(super::thread_local_tt_pool_bytes164() <= cap);
        }
        assert!(super::thread_local_tt_pool_bytes164() > 0);
        assert!(super::thread_local_tt_pool_bytes164() <= cap);
        let freed = super::clear_thread_local_tt_pool164();
        assert!(freed > 0);
        assert_eq!(super::thread_local_tt_pool_bytes164(), 0);
    }
}
