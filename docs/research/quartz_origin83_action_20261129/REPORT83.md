# Origin83: action-conditioned Bayesian search

## Disposition

R01–R10 and C01–C10 actually executed. SELECT (G09) is a scoped research candidate; no production promotion. E00 is a separate evolved comparator. Rapfi CAL retains Q96. Original historical P2 remains unresolved.

## Theory / implementation

Joint weighted matrix-normal/inverse-Wishart posterior for paired payoff and signed future actor NN cost; covariance projection, fixed-support EVSI and uniform estimation-error regret bound. Finite exact checks and Wolfram outputs in R07. Dedup oriented board/seed/anchor/action; family-normalized weight over action labels and pre/post views. Native chronological protocol preserved, new Python executable action feature/pool, posterior, typed genome compiler, free/paid/acquisition, resident adapter and both evaluator arena paths. No new Rust source change.

## Historical weighted search

Origin80–82: 531 root cases, 148 families, 32169 program labels, 1188 unique nonanchor action labels. 58 typed parents, 6 actual native offspring, 81 native programs. 18 action grammars (12 parents + 6 actual children) using archived MathHarness operators; native credits from history, grammar credits from TRAIN OOF. Archive SHA and original/extracted GA hashes in GA83.json. Old stateless model fit separately; no pooling with history-aware TRAIN.

## Independent history-aware evidence

76 fresh opening families: 24 TRAIN, 12 CAL, 24 TEST, 16 ARENA; three fixed seeds. 120 eligible roots, 9720 native program executions, 785 distinct root-action labels including anchors, 1570 terminal continuations. Frozen G09 selected on CAL at lambda=.01, no TEST retune. TEST 45 roots /228 nonanchor labels: selected 32 changes, zero paid, payoff +.044444, future actor NN -2.777778, net +.072222, 95% family interval [.015476,.173877]; U8 continuation sensitivity +.189333. Free oracle support 21/45 positive, not minimax or proof of optimality. MNIW predictive interval diagnostic in STATS83; not a calibrated safety statement.

| Arm | Score | NN/move | NN/game | CPU ms/game |
|---|---:|---:|---:|---:|
| C0 | 0.885417 | 1.584302 | 5.677083 | 20.475753 |
| U8 | 0.833333 | 3.172500 | 13.218750 | 46.749590 |
| M81_5 | 0.885417 | 2.914365 | 10.989583 | 39.014750 |
| M83_1 | 0.843750 | 2.982500 | 12.427083 | 42.892871 |
| P_Q | 0.833333 | 1.692112 | 6.927083 | 25.094728 |
| SELECT | 0.885417 | 1.466431 | 4.322917 | 17.115116 |
| EVOLVED | 0.885417 | 1.453287 | 4.375000 | 16.961563 |
| PAID_ALL | 0.895833 | 2.607774 | 7.687500 | 28.394357 |

SELECT vs C0: equal 85/96 win count, 2 episode outcome disagreements, 66 different histories, 72 online changes, zero purchase. 23.85% NN/game, 7.44% NN/move, 16.41% own CPU/game savings; paired family bootstrap intervals in STATS83. U8 comparison +5.2083 pp and 53.7768% NN/move savings. Duplicate grammar aliases are same policy results, not independent replications. Scope 7x7 four-in-row, fixed evaluator panel, 16 opening families.

## Rapfi

52 new families (24/12/16), 38 actual target pairs/76 forced continuations. TRAIN accept-all mean net +.63705; CAL -.21424 and payoff -.23529, so SELECT=Q96. Independent 128 games vs same B128.

| Arm | Score | NN/move | NN/game |
|---|---:|---:|---:|
| BAYES | 0.406250 | 57.845411 | 748.375000 |
| Q96 | 0.421875 | 62.803340 | 1057.843750 |
| SELECT | 0.421875 | 62.803340 | 1057.843750 |
| TARGET | 0.437500 | 57.271300 | 798.218750 |

All-purchased BAYES accepts 33/33 target pairs in arena, not a useful discriminator yet. TARGET saves own calls in this sample but no decisive improvement or >=30% move saving vs Q96. Frozen Q96 selection preserved; no post-hoc promotion.

## Original generic A1 compatibility

6 fresh families, three frozen checkpoints, both colors, 72 actual games, source A1 and SELECT separately versus same generic AZ96. Verified equal weight tensors, independent root/leaf feature reconstruction on every generic row, 1180 preflight rows compared to 1180 single-row resident forward outputs. Max logit/value/legal-prior discrepancy 2.46e-7/8.94e-8/7.71e-9. A1 17/36, SELECT 36/36; own NN/move 93.113744 vs 1.559633, paired point reduction 98.325%. Generic A1 188/211 moves >97 NN calls and all 211 >96 realized visits. This is a source-reconstruction diagnostic, not historical P2: tactical proof gate and effective budgets differ, historical manifest unavailable. No attribution of the entire difference to new learned readout.

## Actual execution accounting

| Lane | Physical NN/NNUE calls |
|---|---:|
| NN_ROOT | 200070 |
| NN_ARENA | 67987 |
| NN_SMOKE | 1332 |
| NN_REPLAY | 820 |
| RAPFI_TRAIN | 89775 |
| RAPFI_CAL | 123725 |
| RAPFI_ARENA | 296494 |
| A1_ARENA | 48764 |
| A1_PREFLIGHT | 1180 |
| A1_REFERENCE | 1180 |

Total 831327 completed verified accounting calls; failed first smoke excluded. 1352 arena games, 1646 primary forced terminal trajectories (NN and Rapfi; excludes smoke and replay). Proof queries distinct from NN calls. Six CPU workers on NN, two on Rapfi, three A1 workers; no native subagents/GPU use.

## Audit and reproduction

AUDIT83.json: all programs, continuations, arena scalar decisions, chronological receipts, exact refit and frozen bytes verified. Independent 12 new continuation replays/820 calls. Rapfi proof/target/wave and exact fit audit, A1 source/feature/budget/game audit. Fresh exact and D4-canonical split overlap zero. First smoke failed incorrect B32 adapter no-prefix assertion; changed only Q proof-bypass assertion and reran, retained failed evidence. First remote call blocked before device execution; identical authorized retry succeeded. No new Rust build or full Rust suite in this cycle (exact previously built history binary).

Reproduce focused checks in worktree: `python theory83.py`, `python -m pytest -q test83.py` using the locked torch venv; see GREEN83.log for actual unittest command. Execute locked collect/fit/arena in fresh run directory, never overwrite raw lock artifacts. Audit scripts are executable against current locked artifacts. See stages for exact sequence.

## Handoff

DRIFT83.md, NEXT83.md, DAG83.json. Original A1 gate remains fixed. C10 stage receipt will be appended by publisher; final head and bundle recorded in LATEST.json.
