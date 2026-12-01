# Origin102 resident NN information action

The opt-in Origin76 request accepts `information102={"max_visits":2}` on the fixed 7×7 win-four evaluator. A diagnostic budget of 4 permits two batches. Native code validates the configuration before proof or NN work. The existing proof gate and partial proof may return a move with zero model calls. An unresolved root receives one common evaluation. Its search node and exact cache live until that request returns.

## Protocol

The endpoint emits `information102_mid` at k=0 and after each complete batch. Each snapshot supplies the full legal edges [action,n,w,prior], safe actions, proof bounds, geometry, incumbent, history, paths, cumulative logical and physical counts, steps and last_batch. An action is eligible for purchase when it is legal, safe and has distinct proof endpoints. STOP accepts a safe legal move, including a fixed-bound action. Fixed bounds here are the combined proof bounds for this root.

The reply uses `{"cmd":"information102_choice","move":m}` or `{"cmd":"information102_choice","actions":[a,b]}`. The entire pair, including the remaining budget, is checked before the first edge is selected. Every selected child follows ordinary resident PUCT below the forced root. The root sample is minus the direct return from `child.visit_path`. The visit receipt stores it before floating-point accumulation, alongside old/new n,w, path, terminal flag, logical requests, physical calls and hits. Interior search uses the unchanged board-root plus search-suffix plane encoder. At the budget limit the final snapshot requires STOP.

The Python entry point is `Native102(ev,bin=None).information(h,seed,controller,max_visits=2)`. The controller returns a move or pair mapping without the wire command. The result includes snapshots102, batches102, controllertrace102, request102, actual_nn, cpu_ns, wall_ns, wire_bytes and request_bytes. In a post-purchase snapshot, `s["last_batch"]["visits"][j]["root_return"]` gives the ordered direct observation. The caller owns pair ranking and policy decisions. The three frozen checkpoints and their SHA256 values are recorded in NATIVE_VERIFY102.json.

## Verification

One frozen binary rejection, two Rust unit tests, and one real-NN verification run were executed. The actual commands from the repository root were:

```sh
cargo build --release --locked -j1 --bin mcts_demo --bin quartz_multigame_decomp
cargo test --release --locked -j1 --bin mcts_demo information102 -- --nocapture
env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/cosmosapjw/quantum/research/quartz_kinetic33_env_20261126/bin/python /home/cosmosapjw/quantum/research/quartz_multigame_decomp_20261130/docs/research/quartz_origin102_information_20261201/verify_native102.py
```

All three commands exited 0. Build and Rust logs are bound in RUN/BUILD_EXECUTION102.json. RUN/native/RED_UNSUPPORTED102.json records the historical Origin101 binary SHA, request and unknown-field response before evaluation. With focal fixture [6,24,20,27], checkpoint 41/101/211 each issued 1/3/5 physical calls at k=0/2/4. The initial contribution is 1. At k=4 the previous pair was revisited, producing depth-two paths. Both first visits matched their k=2-only counterparts. Rust-before and Rust-after edge statistics, all unselected edges and all per-visit logical/physical counts agree exactly with the captured snapshots. Independent Python sign reconstruction from the real leaf evaluator replies agreed with all 18 individual root observations within two binary64 ulps; the largest absolute discrepancy from decimal transport was 5.551115123125783e-17. PAID_PRIOR and B32 matched historical-binary move, visit and cache receipts on the same active position at all three checkpoints. Proof [0,7,1,8,2,15] chose 3 with zero evals and callbacks at all three checkpoints.

Twenty invalid request configurations produced zero evals. Eight callback cases covered a duplicate, occupied or unsafe second action, unsafe stop, excess budget, wrong pair length and mixed stop/batch payload. Each returned an error with zero additional evals. The Rust validation fixture also exercises a fixed safe action and rejects it for purchase. The unit cache fixture seeds an exact hit with a sub-ulp backup which disappears from the cumulative edge difference, yet remains in the direct sample; the terminal child fixture backs up +1 with no evaluator call. Raw receipts live in RUN/native/TRACERS102.jsonl.gz and INVALID102.json. Their digests are bound in NATIVE_VERIFY102.json.

The real-NN comparison covers fixed historical roots. Its evidence supports transport, move legality, sign, cache accounting and legacy parity on those fixtures. Playing strength and policy calibration require their own prospective evidence. At k=4 the second sample is conditional on a deeper tree. The production calibration consumes only the first sample on each arm.

C05/C06 scope and verification followed PhysMath Research Loop 1.3.0, CODING_LOOP.md, POLICY_INTEGRATION.md and SUBAGENT_MODE.md. Source and stage publication are coordinated by the parent.
