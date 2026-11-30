# Origin100 source audit — independent read-only investigator

Inspected remote device cosmosapjw, repo `/home/cosmosapjw/quantum/research/quartz_multigame_decomp_20261130`. Initial HEAD `119a0347bcfb96dbf6f814d38ab9e4fa91cfe790`, branch `research/quartz-origin99-resident-20261130`, only untracked `default.log`. Parent subsequently created `research/quartz-origin100-divergent-20261201`. No code edits or commits by this investigator. No applicable AGENTS.md found at the explicitly inspected ancestor paths.

## Existing paid-safe retention: partial, with precise scope

`src/mcts_server/options96.rs` loads Origin96 4 models, Origin97 retained R0–R3, Origin98 challenge C0–C3. `State::add` retains GEOM bases at stages [0,1,2,4]; `State::mask` retains the safe prior and previous bases. Origin98 challenge replaces prior pool entry with a single geometry-ranked challenger excluded from the original GEOM shortlist. All mask entries are intersected with current safe Cell entries. `State::accept` rejects callbacks selecting outside this mask. Thus source already implements paid memory of selected bases and a specific challenger, but not arbitrary all-paid-safe readout. No duplicate implementation of these exact pools is justified.

`options96.rs:84–100` challenger excludes incumbent, GEOM base, top3 prior, top2 total-geometry; orders remaining safe actions by directional geometry and prior; requires upper bound greater than incumbent lower bound and above proved loss. `:138–179` Context and features already include normalized entropy, JS(prior,visit), sqrt prior, geometry, Q, count, proof bounds and interactions. FEP/IIT naming cannot be presented as new mechanism merely by renaming these features. Distinct prospective candidates need a changed observable decision or new information relationship.

`src/mcts_server/k47_nn.rs:869–970` constructs all safe Cell(n,w,p,l,u,g) inputs; default compact GEOM path and options96 callbacks share this receipt. A no-purchase all-paid pool can be implemented here without evaluator calls, but callback acceptance must be explicitly extended, with baseline preserved as candidate and existing proof masks respected. Historical missed winners alone cannot license a payoff guarantee or a label-conditioned switch.

Origin99 `arena99.py` N0/N1 call Python policy98 using Origin98 challenger, same early callback. They remain outside the compiled 12-model table; frozen Origin99 results found identical game trajectories to GEOM. Porting those dormant models does not add a selection mechanism.

## Lean resident and discount implementation contract

`src/mcts/four_axis.rs:905–978` resident_pair99 receives pair b,r, mode1–4, fixed proof bounds and rapfi flag. It makes full JSON snapshots before and after. Its validation scans all candidates while repeatedly scanning all JSON edges (quadratic), although selection depends only on pair counts/sums. It forces exactly two serial visits to incumbent and then rival in the same tree, preserving candidate order; the pair uses common evaluator and caller supplies accounting separately. Mode4 broad allocates four ordinary visits.

Add opt-in `resident_pair100(b,r,delta,audit,bounds,rapfi)` with finite delta in [0,1]. Capture typed candidate ranks once, (n,w) for the pair in one edge pass, root count and evaluator counter. Read out `q_delta=(delta*w_old+(w_new-w_old))/(delta*n_old+2)`. Clamp to unchanged fixed exact proof bounds. Interval before purchase is `[(delta*w_old-2)/(delta*n_old+2),(delta*w_old+2)/(delta*n_old+2)]` with same clamp. Guard strict lower(incumbent)−upper(rival)>1e−10 permits skipping pair. On ties retain incumbent. delta0 reproduces inc; delta1 reproduces pool/guard. Floating point margin is local engineering fallback, not globally certified rounding proof.

Preserve exact root selection/forced move ordering. Construct concise JSON only at API boundary. Optional audit capture validates all candidate ranks, nonpair n/w unchanged, pair +2 and |delta w|≤2, root +4, zero virtual losses, extra eval≤4. Hot path can retain aggregate invariants and pair checks. Keep existing resident_pair99 unchanged to make exact behavior parity measurable. Full before/after snapshots can remain optional; report CPU difference separately from evaluator call savings.

Generic integration is `src/bin/quartz_multigame_decomp.rs:133`; Rapfi integration `src/mcts_server/rapfi_k36.rs:148`. Rapfi mode4 broad path additionally needs new votes for k47 proof replacement. Pair discount does not. Generic proof only certifies sole legal move/immediate win; it does not inherit Rapfi K47 proof transfer. Never imply all-legal generic actions are minimax-safe.

## Drift watchdog

Read actual git blobs:
- `15f3a198:docs/QUARTZ_THEORY.md`: controller on AlphaZero PUCT, root score shaping/adaptive stopping/parallel allocation; original fixed constants and zero-tunable aspiration. Learned weights and cost prices depart from literal zero-tunable aspiration, while controller/MCTS separation is preserved.
- `3bcaa435:docs/legacy/mcts_study/tai-omoknuni-prd.md`: thermodynamic active inference, information-directed exploration and 30–50% efficiency at maintained strength.
- `7241ad0c:docs/THESIS.md`: P1 expected decision-loss reduction per computation cost; human GM signatures are emergent predictions, not optimized targets. P2 original A1/NI/Gomoku7 target remains unchanged and is not established by this exploratory cycle. P4 CPU must be measured in addition to physical calls.

A lawful Origin100 mapping is learned conditional continuation utility for readout/purchase, with source-independent proof safety and explicit evaluator costs. Any FEP/IIT interaction feature must predict this utility or calibration; optimizing resemblance to a human signature would change P1/P3.

## Go9 diagnosis underway

Original `MULTI99.log.gz` records GNU Go3.8 EOF while processing `estimate_score`. Bridge suppresses stderr, so original cause remains unresolved. Secondary native panic follows cleanup quit sent while native expects eval result; it is downstream, not demonstrated primary cause. Original Go9 raw records hold4 root panels and4 censored games; fifth game is RES_INC color1 job2 seed1513856691841656859.

Fresh-process exact fifth game replay completed30 moves and962 evaluator queries with empty stderr. This excludes a deterministic crash under that standalone sequence, not an intermittent failure. Isolated replay of all4 root panels and first5 games is running to test process-history dependence. All reproduction is old-state diagnosis, not new statistical credit. Files under `/home/cosmosapjw/quantum/research/quartz_origin100_audit_tmp/`.

## Confidence and next action

Source mapping: high, directly read current code. Proof/cost implications: scoped derived algebra and source facts. Go9 primary cause: unresolved pending sequence replay. Parent owns any implementation and staged publication; recommended next module is implementation of selected opt-in contract after R5–R10, then exact same-input parity checks and independent games.

## Completed diagnostic and callback clarification

The broad callback path is already available: `SequentialResident.early` inherits `bridge89.PrefixResident.early` and sends `research_gomoku7_origin76`, prefix87=true, without options96_id or geom89_seed. Its `prefix87_choice` accepts any current safe move (`k47_nn.rs:942`) and prohibits continuation at k=4. Hence the Python all-safe no-purchase candidate needs no native mask change. The restricted `State.mask` applies only to the compiled options96 route. Also all legal root priors are paid by the root NN call even if n=0; backed-up return evidence is a separate n>0 channel. Preserve that missingness indicator.

**Go9 primary failure reproduced.** Replaying the4 historical root panels then original first5 games through one GNU Go process triggers SIGABRT(returncode−6) on evaluator query5475. Stderr: `move_reasons.c:348 - next_lunch < 2*19*19/3 near PASS`. Exact59-action leaf and GTP commands saved. Fresh process evaluates that exact leaf301 times with identical `B+21.7 (upper bound: 32.1, lower: -75.5)` and no stderr. Thus the failure depends on the evolving multi-position process state, not solely that leaf board.

Official source fetched from https://ftp.gnu.org/gnu/gnugo/gnugo-3.8.tar.gz (3,200,454bytes, SHA256 da68d7a65f44dcf6ce6e4e630b6f6dd9897249d34425920bfdd4e07ff1866a72). `move_reasons.c:96–106` resets global next_lunch in clear_move_reasons; `:343–351` accumulates distinct dragon/worm pairs and asserts the capacity. `engine/interface.c:188` estimate_score calls silent_examine_position; GTP clear_cache and clear_board do not call reset_engine. GTP boardsize at play_gtp.c:443–466 calls clear_board and reset_engine, even if size unchanged. reset_engine clears move reasons. This source is official upstream3.8, corroborated by runtime error line of pinned Debian3.8 binary; no claim of reconstructing Ubuntu packaging source byte-for-byte.

**Minimal adapter repair and causal regression:** replace each leaf's GTP clear_board with boardsize N. Preserve clear_cache→set_random_seed ordering for reset-only comparison. Repaired4root+5game sequence completes5952 evaluator queries with empty stderr. Its first4 games exactly reproduce all120 historical move/root/readout receipts and4026 evaluator calls. Fifth game completes962 queries beyond the former failure. No binary changes are necessary and no evaluator process-spawn overhead is introduced. Extra GTP work replaces a command rather than adding a query. Per-leaf boardsize reset must be shared by both comparator arms.

Seed nuance: GTP clear_board/boardsize update random seed when the old board is nonempty, so existing GnuReset's set_seed-before-clear yields an initial/subsequent seed distinction. The reset-only repair preserves that historical behavior. A future normalize-after-clear protocol would be a separately identified evaluator reset version and should not silently pool with old evidence.

All diagnostic artifacts are now at `/home/cosmosapjw/quantum/research/quartz_origin100_divergent_run_20261201/audit100`, with `GO9_DIAGNOSIS100.json` hash manifest and `GO9_RESET_GAMES.jsonl.gz` raw regression results. Runtime gnugo SHA256 ed73640a51fa6a1fc206eaf91aff8dc7421dfb85c1bb91b343d2f475a92e1e0a matches frozen asset plan. These are historical diagnosis/implementation checks with zero new performance credit.

## Prepared native implementation (not applied at this note)

Three-file optional resident100 protocol patch is isolated at remote audit_tmp/native_patch100/native100.patch. Input: resident100 object `{delta,guard,audit=false,mask=15,cell_deltas=null}`. Generic uses delta only and rejects nondefault mask/cell_deltas. Rapfi uses existing four context cells for optional buy mask and per-cell delta. Old99 endpoints remain untouched. Method typed pair stats+optional full audit implements the contract above, includes explicit delta0/delta1 arithmetic order to preserve endpoint numeric identity. Actual compile/run awaits parent's C05 signal. Test source is audit_tmp/test_native100.py, checking frozen old endpoints, compact/audit parity, interior deltas, Rapfi mask0, per-cell delta, and invalid requests. No canonical source mutation yet.

## C02 resolved addendum
SequentialResident.early uses prefix87_choice through research_gomoku7_origin76, not options96 State.accept; it already accepts any current safe move. Therefore all-safe Python selector needs no native acceptance expansion. Only later compiled options integration would touch State.mask. Go9 is now diagnosed and minimally repaired; GO9_DIAGNOSIS100.json supersedes the underway paragraph above. Existing four_axis99 source remains endpoint authority; new opt-in100 uses typed pair stats and same forced ordering.
