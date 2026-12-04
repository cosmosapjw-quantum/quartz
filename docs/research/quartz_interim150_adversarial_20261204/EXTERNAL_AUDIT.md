# External benchmark evidence audit

The stateful external panel completed all 80 planned attempts. The raw records contain 49 terminal games, 30 games censored at the fixed ply limit, and one external runtime failure. Two apparent project-referee wins disagree with GNU Go scoring. After exposing those disagreements separately, the panel contains **47 terminal losses, 2 scoring disagreements, 30 censored games, and 1 runtime failure; no validated native win**. Raw result files were not changed.

## Identity and transport

The frozen engine/model source is commit `7730cae3b7e15756ede88cab3986d4306997f013`. Both native arms use each lane's frozen Origin150 B1507 weights. The comparison is baseline search versus generic quartz/meta23 partial transfer, and does not establish historical A1/C3LI identity outside Gomoku7. Exact hashes, engine assets, source equality checks, model paths and all 80 receipt hashes are in `EXTERNAL_AUDIT.json`.

The first stateless transport failed all nine archived-root feature checks because board/FEN reconstruction discarded native history planes. The first callback is the root: `MctsEngine::new` expands its root before any search iteration. The existing native state-session API now retains the sequential state and creates a fresh MCTS tree per decision. All nine repeated checks passed with **max_abs=0 and byte identity**, retaining the original1e-6 threshold. V1 failure receipts remain unchanged. Exact Rust/Python prediction-bit equivalence and historical Chess policy-alias equivalence are not claimed.

## Adjudication

| External opponent | Attempts | Terminal losses with available adjudications agreeing | Score disagreements | Censored | Runtime failure |
|---|---:|---:|---:|---:|---:|
| Stockfish, Chess and Chess960 |16|16|0|0|0|
| GNU Go, six size/rule configurations |48|16|2|30|0|
| Rapfi, freestyle and standard15 |16|15|0|0|1|

The disputed cells are `go9_cn_o0_white_baseline` and `go9_jp_o0_white_baseline`. Their final53-ply histories and boards are identical. The project Chinese score is B29/W33.5, hence White+4.5, while GNU reports Black+73.5. The project Japanese score is B4/W9.5, hence White+5.5, while GNU reports Black+72.5. These are correlated rule variants, not two independent wins. All18 terminal Go score margins differ;16 winner signs agree. The project area scorer counts stones and enclosed empties without removing dead stones, and its Japanese scorer uses a limited local removal heuristic. GNU's scoring is independent evidence, not a mathematically exact life-and-death oracle. Official scoring parity remains unresolved.

The field `native_wdl` means the referee's signed outcome for the native-side player. For Go/Gomoku it comes from the Python project adapter, not an independently exposed Rust final score. For Chess it comes from native `chess_apply`. The generic flag `own_black` means first player: in Chess true is White and false is Black; the JSON audit provides actual `native_colour` for every cell.

All16 Chess/Chess960 games reached terminal defeat. All235 selected native next-FEN comparisons passed against `chess_apply`; all510 played or opening action mappings passed the unique-UCI guard. Two Go13 baseline games reach actual terminal exactly at ply120 and remain terminal, since final terminal state is known.

## Costs and actual external budgets

Every one of the80 physical NN accounting identities passes: total = decision search + transport. Baseline used25,595 physical rows (22,805 decision,2,790 transport); candidate transfer used22,159 (19,195 decision,2,964 transport). These totals cannot establish efficiency improvement because game lengths, censoring and one runtime failure differ. Across the panel,47,754 rows comprise42,000 decision rows and5,754 setup/advance rows. The unscored feature validation has separate counts in its receipt.

The candidate's meta.flags=23 is present in all1,432 native decisions; baseline's1,342 decisions contain no meta block. Baseline always realizes16 iterations; candidate realizes9–16 with recorded lock stops. This confirms activation rather than an inactive alias. Stockfish received512-node requests, while243 actual move receipts report512–600 nodes (124,911 total). GNU's level1 and seed16090 are fixed, but no realized node counter is available. Rapfi receives100ms/thread1 requests; actual wall time, engine-reported search time and expected NNUE names are audited separately in JSON.

Both arms report `benchmark_safe=false` because the existing source defines that flag as evaluator_path != serial_stdio. The shared host and three workers further preclude latency/speedup claims. Physical callbacks, declared transport overhead and adjudicated game outcomes are the retained evidence.

## External failure and limits

`gomoku15_free_o0_white_candidate_transfer` aborted in the external Rapfi process at ply4 with returncode-6 (SIGABRT), before it returned a move. The saved stderr reports a glibc `__pthread_tpp_change_priority` assertion; the underlying cause is unresolved. The legal partial history [112,111,95,67], full wire log and failure record are retained. This is neither a game loss nor a forfeit, and no retry was performed.

MoHex/Pons cannot be coupled to the frozen native arbitrary-history APIs without adding engine support. Go5, Korean Go and Renju/Omok/Caro external rule contracts have the explicit blocked reasons preserved in the plan and JSON audit. This panel uses frozen already-trained B1507 weights; separate fresh-training panels must supply training-benefit claims. No further games, model fits, engine changes or tuning were performed for this audit.
