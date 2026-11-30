# R9 theory-to-code contract

## Native pair API
Opt-in resident100={delta:finite[0,1],guard:bool,audit:bool,mask:u8<=15,cell_deltas:optional4finite[0,1]}. Delta fixed per call/cell before pair purchase. Existing target98/99 exclusive, defaults unchanged. Generic denies cell_deltas; Rapfi uses existing cell map. Work exactly2 visits to incumbent then2rival in same native tree. Read typed old/new counts and sums, physical NN counter, candidate ranks. Always check pair increments and bound; full nonpair-edge audit optional. Output compact resident100 receipt, after snapshot only audit true. Guard uses actionwise proof-clamped interval and strict1e-10 margin. δ0/δ1 arithmetic preserves old99endpoint parity.

## NN controller API
Controller(model,seed,ctx,base_fn) callable snapshot->(go,move). When baseline GEOM go=True preserve it. At its terminal stop compare all current safe actions with baseline using pair feature differences phi(a)-phi(b). Root NN priors are available on n0; mark/Q empirical missingness explicit. Auxiliary first-return head trained on actual current NN backups; family-separated training and calibration, then frozen. PC_ADD and PC_JOINT have same variables and pool, differ in declared products; failed-parent mutations draw actual current MathHarness bank. New selectors buy zero extra calls at the same history; resulting later game trajectories can incur different total costs.

## Scientific comparison
Gomoku7 frozen checkpoints41/101/211 vs same B32; Rapfi current same NNUE assets vsB128; generic chess Stockfish fixednodes24, Go GNU3.8, Hex rollout/MoHex fixed evaluator vs same B32. Fixed halfδ and pooledδ plus prior99guard and BROAD4 controls. Fresh opening families, mirrored sides, locks before arena. Per-family score and signed-utility uncertainty; score=(Y+1)/2 only in display. Own call costs and CPU/wall separate; censor ranges never draw imputation. Weight updates new evidence once, per-evaluator/game/size distributions separated.

## Go repair
Preserve GNU binary and seed order; replace clear_board with boardsizeN before every leaf to reset move-reasons table. Same replacement for baseline and Quartz. Capture stderr and engine rc. Historical original4games120moves reproduced identically under repaired protocol; new Go9 terminal/censored results are independent evidence under frozen repaired adapter.

## Verification
Old binary rejects new API (meaningful red); new API returns finite valid receipt. On frozen states compare old99andnew endpoints, guard vs unguarded selected move, compact vs fullaudit, root visits, exact new forced pair counts, no nonpair changes, physical calls. Test invaliddelta/exclusiveflags. Build two Rust binaries offline, run focused invariants and relevant regression. Serial randomized timing compares actual CPU at matched chosen outputs, separate from total-match call savings. C09 independent review covers source and evidence identities; C10 final push and recoverable backup only after scoped acceptance, with defaults retained.
