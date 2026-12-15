# v1.1.0 known limitations and rollback

## Limitations

1. **Request contract is stricter.** Clients that omitted `game`, sent a raw `board` without
   `player`, or sent a `player` that disagrees with the position now get an error
   (API_CONTRACT.md). This is intended; there is no compatibility switch.
2. **`budget_scope="request"` covers the server only.** It anchors the budget when the request
   line has been read. Pipe transfer, client JSON encoding and decoding, and scheduling of the
   client process are outside it. Callers that budget a fixed time per move on their side should
   keep a margin for those or raise `budget_reserve_us`.
3. **The first search block always runs.** Under `hard_budget=true` a search stops at its deadline
   after the first block; that block can overrun a very small budget
   (`block0_overrun` in the response).
4. **Requests without `budget_us` are not time-bounded.** They run on a deterministic virtual
   clock of `ceil(iters/16)` blocks (at most 64). Send `budget_us` for wall-clock control.
5. **Default controller depends on the environment.** Without `controller_mode` the server uses
   `quartz_prod` only when `QUARTZ173_PROD=1` or `QUARTZ174_PROD=1`; otherwise the baseline
   search. Every response names the controller and search path it used.
6. **Wall-clock unit tests are load-sensitive.** Two Rust unit tests check search results under
   a real 8 ms budget on CPU and fail intermittently on a heavily loaded host, for the v1.0.1
   source as well (GATE_REPORT.md).
7. **Strength evidence is carried over.** No new arena games were played for v1.1.0. The v1.0.1
   arena applies because the default search path makes identical decisions (decision parity);
   its statistics are re-analysed with opening clusters (CORRECTIONS.md, C2). Under the
   clustered analysis the anytime-valid Hoeffding certificate holds for suites 1 and 3 and not
   for suite 2.
8. **Reproducible build scope.** Bit-identical rebuilds are verified on one host with
   `rustc 1.100.1` (two clean builds in different directories). The build remaps the source,
   target, `CARGO_HOME` and `RUSTUP_HOME` prefixes, but a rebuild on another distribution or
   CPU has not been checked.
9. **Earlier rounds.** The Origin166 panels and the Origin168–172 arenas have not been re-scored
   for censoring (CORRECTIONS.md, C1).
10. **No standalone GPU evaluator launcher.** `configure_prod` attaches an evaluator served on a
    Unix socket. The package documents the socket protocol but ships no command that starts the
    socket server; the gates start it from the Python harness (`tools/quartz174/worker174.py`,
    `SocketGpuServer174`), which needs a probe position per lane. This is unchanged from v1.0.1.
11. **Substituted gate inputs.** The 2026-12-14 storage cleanup removed the Origin168 chess
    held-out files and two pinned Origin165 legacy traces. The v1.1.0 re-run used substitutes
    (GATE_REPORT.md, Method). Re-running the harness on another host needs the same substitutes or
    the originals.
12. **Tail latency on a shared host.** In three extended latency runs the default scope exceeded
    8 ms at the 95th percentile in one run and had one block-0 overrun; request scope stayed under
    8 ms at the 95th percentile but showed one 21.8 ms stall. At load ≈30–33 on 24 threads neither
    scope held 8 ms (C04 harness: 10.04 ms on chess). Measure on the production host, and keep
    spare cores for the server: the 8 ms budget assumes the search thread is not preempted.

## Rollback

v1.0.1 (`v1.0.1-quartz-origin174`, commit `8f7356b5`) remains published and unchanged. To roll
back, stop the v1.1.0 server and start the v1.0.1 binary with the same assets:

```bash
QUARTZ173_PROD=1 QUARTZ174_REQUIRE_EVALUATOR=1 ./v1.0.1/bin/mcts_demo --server
```

The models and observers are the same files in both releases (same SHA-256). A client written
for API 1.1 works against v1.0.1 as long as it sends `game` and `player` explicitly; v1.0.1
ignores `budget_scope`, `budget_reserve_us` and the `version` command (it answers
`unknown_cmd`).
