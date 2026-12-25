# G01 Drift Audit (attempt-7, k=7, FAILED)

- Sealed RC commit `146911c9a52ac7076469963dea276819c6df573e`, binary `09b2386a8388a69db069e0b10e6330c91f0c245d798044881b6e0794c8640400`, freeze `c550d461827529a169c6ffa7ba0590cc2035d04e18cd4d90e255fca69a698671`.
- Preserved staged raw files at `/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw/G01_k7_attempt7_failed/Combo171_low/` (`1,688` games, `845` schedule rows, `94,503` moves; `47,254` RC moves, `max_rc_rtt=18.168ms`, `>8ms=228 (0.482%)`, `>12ms=19`, `gt100_rc=0`, round-50 `mean_score=0.5029`).
- Failure point: `Combo171_low` round `93`, `go9_cn`, `step=98`, `side=rc`: `gpu QZ173 recv failed: unix read deadline exceeded` (`evaluator_call_failed`, `>85.0ms` mandatory-root deadline).
- Isolated replay of exact round `93` `go9_cn` (`opening_hash=a2d3c20d...`, `step=98`) passed cleanly (`6.646ms`, `max_rc_rtt=7.099ms` over 132 plies), ruling out deterministic engine bugs.
- Root causes (4 coupled findings):
  1. External `rustc` (`1.5 GiB`) + `6x metroflow-qim-r` (`9.0 GiB`, reading from `/mnt/extdrive` on `WORKER_CORES` `1, 12, 14`) faulted in `10.5 GiB` RAM 13s before abort, evicting unlocked `/mnt/extdrive/.../venv` code and worker anonymous pages (`VmLck=0`).
  2. `worker_v13.py` optional skip `min_exec_ns=1.80ms` was over-conservative vs `~0.50ms` RTX 3070 Ti Tier-12 replay, triggering `expired_skipped` Unix socket reconnect churn.
  3. `g01_joint_p8.py` logged `[G01 WARN]` on `low-load idle check` (`arena_cores_0_8=23.81%`, `ok=False`) instead of deferring with exit `75` before exposing `g01_p8`.
  4. `c08_pilot.py:369` hardcoded `opening_bank_filename` to `opening_bank_v13_k6_a8.json` instead of `bank_p.name`.
- Confirmation counter permanently advances `k=7 -> k=8` (`1/alpha_8 = 1440`).
- Verdict: FAILED.
