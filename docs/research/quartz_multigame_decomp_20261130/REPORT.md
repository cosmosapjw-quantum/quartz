# Multigame decomposition, 2026-11-30
Parent: ADV94 economics 6b3936ac34d73430115dd4c6e0b4e171dc976070. Research-only; no production defaults changed.
## Evidence and scope
Native Quartz MctsEngine and vote certificate, external OpenSpiel rules, Stockfish16 shallow UCI NNUE search, GNU Go3.8 GTP estimate_score, Hex5 four fixed-seed rollouts and separate MoHex two-distance evaluator, Gomoku7 K4 trained checkpoint101. First generic Gomoku lane uses board-only model adapter; the separate native7 lane retains original history encoding and frozen93 binary. Budget is visits, not a common inference FLOP limit. Uniform priors for chess/Go/Hex. Stockfish go nodes 24 is a requested limit and actual reported nodes can exceed it. GNU Go and MoHex work units count GTP commands, not internal nodes. CPU sums Python, Rust and engine process CPU; wall includes IPC. Concurrent initial execution and limited repeats make timings pilot-only. Go scoring authority is OpenSpiel, not GNU Go. MoHex value tanh((white minimum two-distance - black minimum two-distance)/3) relative to player; unavailable distance sentinel 12; not full engine search or trained Hex model. No cross-game FLOP comparisons.
Initial 52 roots, 548 queries, 88 continuations, 86 terminal, 34192 calls. Preserve original Go mismatch (P32 vs PL32 root3, both exhausted cap). Repeated resident queries changed move, fresh processes stable on diagnostic. Separate per-leaf clear_cache/set_random_seed rerun: 108 queries, 22 terminal continuations, 10833 calls, 36/36 equality checks. No universal evaluator determinism proof. MoHex separate panel: 108 queries, 22 terminal continuations, 3506 calls, 36/36 equality checks. Native incumbent: 64 reused ADV94 roots, 384 queries, 22 terminal continuations, 3774 calls. Total benchmark execution 1148 queries, 154 continuations (152 completed, 2 right-censored chess), 52305 evaluator calls including superseded Go run, excluding smoke/diagnostic queries. Not 1148 independent roots. All hash locks, legal trajectories, terminal outcome and receipt checks reproduced. Same-cap root identities initial 187/188; replace Go original with reset panel -> 188/188; add MoHex -> 224/224. Vote-lock identity means same finite budget recommendation, not minimax correctness.
## Root estimates
Percent reductions vs each lane's B32, controlled visits.
|lane|lock calls|proof calls|combined calls|combined CPU|
|---|---:|---:|---:|---:|
|chess|15.46|14.95|23.20|17.60|
|go reset|7.01|0|7.01|2.77|
|Hex rollout|6.80|25.21|29.75|28.30|
|Hex MoHex|3.93|20.24|22.66|9.34|
|Gomoku generic|18.93|8.88|27.81|22.91|
General vote-lock saving observed across all four games, 3.93-18.93% including second Hex evaluator. Generic proof efficacy depends on enrichment, 2/12 chess, 0/12 Go, 4/12 Hex, 2/16 Gomoku. K47 generic Gomoku proof 11/16, K47_32 calls165 vs B32 507, K47FULL32 calls125, K47FULL16 85. B64 is a finite reference, not oracle.
Game panels are only two families, four candidate continuations per arm. Initial chess PL32 0W4D0L, reset Go PL32 2W0D2L, Hex rollout PL32 2W0D2L, MoHex PL32 3W0D1L, generic Gomoku K47FULL32 4W0D0L. These are diagnostic outcomes, not strength/NI claims. Each candidate compared to B32, both colors; mirror cost uses same family/color, different path lengths matter.
## Native incumbent isolation (same actual model and history encoder)
|arm|calls|CPU reduction vs B32|agree GEOM|
|---|---:|---:|---:|
|B32|1320|0|32/64|
|MATCH_GATE32|792|40.92%|48/64|
|MATCH_POST32|792|40.84%|50/64|
|SAFE_PRIOR0|24|97.59%|52/64|
|SAFE_INC4|120|89.60%|52/64|
|COMPACT_GEOM|26|97.72%|64/64|
24 baseline certified states, 16 extra K47 certificates, 24 unresolved. Native 40 certified roots agree across all proof-matched arms, 12/24 unresolved safe prior vs GEOM match. COMPACT_GEOM has only 2 total visits across 64 roots. Proof-only wrapper invokes unmodified K47 source then B32 when unresolved; IPC and repeated direct checks are measured overhead. Post replacement adds no calls. Four games per candidate, all 2W2L, including safe-prior and GEOM; not evidence of equivalence beyond the small reused panel. Most economics can be reproduced by proof + no search, but relative decision quality unresolved. Need continuation from disagreements, fresh larger panel, proof-aware PUCT and cost-weighted comparison.
## Build issues
Python process clock API absent; libc clock_getcpuclockid workaround. GNU Go resident-state drift repaired in separate rerun. MoHex original missing db.h; locally extracted Berkeley DB package and CPATH, then unresolved Boost link fixed by explicit installed versioned library paths. The original resistance endpoint returned NaN without synchronized board; selected two-distance endpoint instead. Preserve all failures and commands; no system installation, third-party binaries kept local. 15 Rust warnings were observed on initial build; no repository-wide tests claimed.
