# Audit of the locally run Quartz rounds Origin163–Origin174

Audit date: 2026-12-15 (KST). Auditor: Claude, reading the published branches from GitHub and the workstation
`cosmosapjw` through the Desktop Commander shell. Every recomputation below ran on the workstation with system
`python3` (numpy 2.4.2) from scripts in `~/claude-science/quartz_audit_163_174_20261215/`. Those scripts share no code
with the audited tools. Nothing in the research branches, run directories, backups or the main repository was changed.

## 1. What ran

| Round | Branch head | Dates (KST) | Protocol | Outcome stated by the round |
|---|---|---|---|---|
| 163 | `1121d870` | 12-08 12:24–14:33 | 20-stage harness, attestation | more focused work needed |
| 164 | `be5b9645` | 12-08 –16:54 | 20-stage harness | more focused work needed |
| 165 | `d78ae4cb` | 12-08 –20:05 | 20-stage harness | more focused work needed |
| 166 | `eae00fb0` | 12-08 –12-09 00:56 | 20-stage harness | more focused work needed |
| 167 | `c9fadfad` | 12-09 | 4 commits, gate remediation | (no report) |
| 168–172 | `abdf8fa0` … `db948944` | 12-12 – 12-13 | DAG/LAB style, receipts | production HOLD in each |
| ELO audit | `aa2e1332` | 12-13 | rules, fair openings, BT-MLE | base of 172 |
| 173 | `b66c0388`, tag `v1.0.0-quartz-origin173` | 12-14 08:13 | release | PRODUCTION_RELEASE_APPROVED |
| 174 | `8f7356b5`, tag `v1.0.1-quartz-origin174` | 12-14 15:57 | 5 attempts, receipts on `evidence/…` | RELEASED |

The chain is linear: each round descends from the previous one, and all of them descend from Origin162 `aa09c005`.
Remote `main` is unchanged; its last commit is from 2026-07-15. The repository is public. GitHub lists one Release,
`v1.0.1-quartz-origin174`, marked Latest. `v1.0.0` exists only as a tag.

## 2. Claims that held under independent checks

1. **Release artifact (v1.0.1).**
   - I downloaded the public Release afresh. `SHA256SUMS` passes, and all 18 lines of the inner `CHECKSUMS.txt` pass.
   - `bin/mcts_demo` has SHA-256 `d9879607…`, which equals the attested binary.
   - The bundled `quartz-source.tar` is identical, file by file, to `git archive 8f7356b5` (6,382 files: 0 missing,
     0 extra, 0 differing).
2. **The Origin173 P0-01 fix is effective.** `probe_server.py` passes 20/20 standard and 20/20 space-before-colon
   requests against the downloaded binary.
3. **Input validation.** 15 malformed-input probes of my own (`probe_inputs174.py`):
   - Correctly rejected: string board, short board, value 2, float values, duplicate key, player 0, unknown game,
     terminal board, trailing garbage, negative iters.
   - The well-formed controls (tab or newline whitespace) return the only winning move.
4. **Origin174 arena statistics** (`recompute_arena174.py`, from the 2,560 raw games, SHA `1f3dac3b…` = C08 receipt).
   - All six suites reproduce exactly: W/D/L/C counts, Manski bounds, and the Hoeffding lower bounds with
     α = 0.05/12 (0.5483, 0.5215, 0.5466, 0.4947, 0.4261, 0.4555).
   - The cluster-bootstrap intervals agree within Monte Carlo error.
   - Labels agree with the raw outcomes: 0 mismatches, 0 broken pairs, 0 evaluator mismatches.
5. **Attempt counting.** Suites 1–3 stay above 0.5 if all five attempts count as looks (α = 0.05/30: 0.537, 0.513,
   0.538).
6. **No evidence lost.** Every raw file in the final manifests of Origin162–166 is either still in its run directory
   with identical bytes or present as a SHA-verified object in the backup store.
   - Changed files: 0. Unrecoverable files: 0.
   - Files removed from run directories but recoverable from backup: 141 (162), 70 (163), 71 (164), 163 (165),
     33 (166).
7. **Process kills.** Kill calls in the Origin163–174 code target only the scripts' own child processes (external
   engines, worker subprocesses).

## 3. Findings

**F1 — Origin163–165 game scores drop censored games (material for 163).**
- The C09 panels score a lane on completed games only; games that hit the 160-ply limit are discarded.
- Origin163's headline "REPAIR8 0.7333 [0.702, 0.764]; go19 60/60 wins" rests on 455 of 768 games. In go19, 228 of
  288 games (79%) were censored.
- Keeping every game gives Manski bounds of [0.447, 0.773] (midpoint 0.610). The claim that games "proved" the repair
  therefore does not hold at the stated strength.
- For 164 and 165, the main panels keep a Manski lower bound above 0.5 (V4_rep16 [0.520, 0.630];
  V5eb [0.517, 0.626]; AbInitio vs V2 [0.608, 0.684] and [0.634, 0.726]). Lane-level go19 claims ("1.0000") rest on
  lanes that are 66–79% censored.
- Origin174 found and fixed the same defect for 173 (its P1-01), but the 163–166 panels were not re-scored. I did
  not check the 168–172 arenas for it.
- Fix: re-score the 163–166 panels with Manski bounds (and check 168–172), and append the corrections to each
  round's report.

**F2 — The Hoeffding certificate of suite 2 depends on replayed pairs.**
- Openings repeat inside tictactoe and othello lanes, and the deterministic engines then replay identical pairs:
  1,280 pairs, 1,038 distinct openings, 83 identical repeats (tictactoe suite 3: 32 pairs, 9 openings, 22 identical
  repeats).
- The published bootstrap and Hoeffding bound count each replay as an independent observation.
- With the opening as the unit (`recompute_arena174_openings.py`), the suite-2 bound falls to 0.4955 < 0.5. Suites 1
  and 3 keep 0.529 and 0.521.
- The bootstrap intervals stay above 0.5. The practical advantage holds; the certificate "Suites 1–3 Hoeffding
  established" holds only for suites 1 and 3.
- Fix: draw distinct openings per pair, or cluster by opening.

**F3 — A missing `player` field silently defaults to 1.**
- `parse_strict_i64_range(obj, "player", 1, …)` and `jint(...).unwrap_or(1)` in `src/mcts_server*.rs`.
- Reproduction: board `[1,1,0,-1,-1,0,0,1,0]` (O to move) without `player` returns 2, X's winning square. With
  `"player":-1` the correct block-or-win square 5 is returned.
- An explicit `player` that contradicts stone parity is also accepted.
- This is the same class of defect as P0-01 (silent substitution). It is reachable only by a malformed client
  request.
- Fix: make `player` required, or infer it from the position, and reject parity conflicts in games where parity
  defines the side to move.

**F4 — The 8 ms latency gate is met on search time, not end to end.**
- G_PROD_04 passes on `max_lane_search_p95_ms = 7.807`; the end-to-end p95 is 8.388 ms.
- The frozen clause name does not say which time is meant.
- Fix: state the measured quantity in the release notes, or gate on end-to-end time if callers budget 8 ms per move.

**F5 — Self-audit is not a sufficient release gate.**
- Origin173 shipped as PRODUCTION_RELEASE_APPROVED after a "3-iteration adversarial audit, P0 = 0, P1 = 0, P2 = 0"
  by a read-only subagent. Origin174's N00 then reproduced 2 P0 and 4 P1 defects in that release.
- Origin174's A01 uses the same kind of audit. Its release can still be used: F3 is the only new input defect I
  found, and items 1–4 of §2 hold. But the APPROVED stamp alone carries little weight.
- Fix: keep an external review step (another model or a person) before tagging.

**F6 — Reproducibility regression in the per-lane bootstrap.**
- `tools/quartz174/arena.py:189` seeds with `abs(hash(lane))`. Python salts this per process, and `PYTHONHASHSEED` is
  not set. Origin159 had found and fixed exactly this defect.
- No lane decision flips in this data: across 300 seeds, 0 failures. But suite 3 tictactoe has upper95 = 0.5000
  exactly and passes only because the criterion is a strict "< 0.50".
- Fix: use a stable lane hash (`sha256(lane)`).

**F7 — The main repository has an uncommitted change.**
- `/home/cosmosapjw/Dropbox/personal_projects/quartz/AGENTS.md` gained 11 lines at 2026-12-14 18:35: a
  "LOCAL RESEARCH STORAGE 20261214" block.
- The same block appears in the other agent-instruction files changed at that time. This points to the storage-policy
  rollout rather than a research round, but the main repository was declared protected.
- Fix: confirm or revert.

**F8 — Housekeeping under the 12-14 storage policy.**
- The per-round worktrees of Origin159–172 are no longer under `~/quantum/research`; only their run directories
  remain, plus delivery copies for 163–167 in `~/claude-science/`. The CPU venv and GPU env that the 162–165 reports
  cite as their execution environment are also gone.
- The branches and backups make the code recoverable (§2.6). Rerunning the published commands needs a rebuilt
  environment.
- Free space on `/` is about 196 GB (182 GiB), below the policy's 250 GB check level.
- P2 is not mentioned after Origin166. It was never promoted.

## 4. Not checked

- A clean rebuild of `mcts_demo` from source for bit identity. The 173/174 release records no `rustc` version and
  ships no `rust-toolchain.toml`, so a rebuild today (stable 1.100.1) could not be tied to the release toolchain.
  G_PROD_03's two identical rebuilds ran on the same machine on the same day.
- The GPU latency gates and the multi-generation training claims of 166–174, which need GPU reruns.
- The external-engine diagnostics.
- Most of the 168–172 DAG claims.
