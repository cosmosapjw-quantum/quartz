# Evidence layout

Produced by `scripts/p2/package_evidence.sh` from `results_p2/` on the run
host; `SHA256SUMS` covers every file in this directory.

| Path | Content |
|---|---|
| `dev1/`, `dev2/` | development split (106 openings x 2 colours x 3 checkpoints): per-game JSONL (gzip), run manifests, logs, `p2analyze` summaries |
| `confirm/` | pre-registered confirmatory runs (209 openings), `HEAD.txt` (checkout and binary hash at queue start), `VERDICT_primary.json`, `VERDICT.json` |
| `m1/` | mutation M1 runs on the `target_m1` build (`BINARY.txt`) |
| `ext/` | comparator arms FIX / KLS / KGS (`BINARY.txt` includes the wrapper hashes) |
| `transfer/` | EXIT1 evaluator study (all 315 openings, one evaluator) |
| `exact/` | serial deterministic runs and their move-by-move comparisons |
| `exit/` | EXIT1 self-play records, training log, checkpoint `exit1.pt`, tactical probes |
| `report_*.md`, `report_*.json` | report tables per stratum (`scripts/p2/p2report.py`) |
| `frontier_*.md` | cost-strength frontiers (`scripts/p2/frontier.py`) |
| `counterfactual_sh_*.json` | same-position cost from shadow records (`scripts/p2/counterfactual_sh.py`) |
| `foundry960_reanalysis.json` | `scripts/p2/reanalyze_foundry960.py` output |
| `integrity.json` | games, moves, illegal moves, censored searches, rows-vs-calls mismatches, manifests per file |
| `logs/` | queue and build logs |
| `ENV_FREEZE.txt`, `TOOLCHAIN.txt`, `BINARIES_SHA256.txt` | environment and binaries |

Per-game record (one JSON line): `model`, `x`, `y` (arm specs), `x_manifest`,
`y_manifest`, `opening_id`, `split`, `x_black`, `x_score` (1 / 0.5 / 0),
`plies`, `agg` (per side: moves, NN evaluator calls `ec`, physical rows,
wall / server CPU / Python CPU ms) and `moves` (per searched move: `best`,
`it`, `ec`, `rows`, `nb` forward calls, `stop`, `v`, timings, optional
`meta` with certificate / lock telemetry, `server_restart` when censored).
