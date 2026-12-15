# Corrections to published claims of Origin163–Origin174 (appended with v1.1.0)

This file appends corrections; the documents it corrects are left as published. Sources are
the 2026-12-15 audit (`audit_20261215/AUDIT_ORIGIN163_174.md` and its scripts) and the v1.1.0
re-analysis (`tools/release/reanalyze_arena174.py`, output in `evidence/`). No game was replayed
for any figure below.

## C1. Origin163–165 panels dropped censored games (audit F1)

The C09 panels scored a lane on completed games only; games that reached the 160-ply limit were
discarded.

| Round | Published | With every game kept (Manski [L, U]) |
|---|---|---|
| 163 | REPAIR8 0.7333 [0.702, 0.764], go19 60/60 wins; 455 of 768 games, go19 228 of 288 censored | [0.447, 0.773], midpoint 0.610 |
| 164 | V4_rep16 panel | [0.520, 0.630] |
| 165 | V5eb panel; AbInitio vs V2 panels | [0.517, 0.626]; [0.608, 0.684] and [0.634, 0.726] |

The 163 statement that the games proved the repair does not hold at the stated strength. The
164 and 165 main panels keep a Manski lower bound above 0.5. Lane-level go19 scores of 1.0000 in
these rounds rest on lanes that are 66–79 % censored. The 166 panels and the 168–172 arenas
have not been re-scored.

## C2. v1.0.1 arena: repeated openings (audit F2)

Openings repeat inside the tictactoe and othello lanes, and deterministic engines replay the same
pair; v1.0.1 counted each replay as an independent unit. v1.1.0 pools the pairs that share an
`opening_hash` into one cluster for the bootstrap and for the Hoeffding weights (weights stay
proportional to the pairs, so the point estimates do not move). Attempt-3 data, α = 0.05/12:

| Suite | Pairs | Opening clusters | Hoeffding lower bound, published → v1.1.0 |
|---|---|---|---|
| 1 wide169 prod vs fixed | 144 | 119 | 0.5483 → 0.5166 |
| 2 combo171 prod vs fixed | 288 | 219 | 0.5215 → **0.4840** |
| 3 combo171 prod vs alloc | 288 | 214 | 0.5466 → 0.5109 |
| 4 gen2 prod vs fixed | 288 | 215 | 0.4947 → 0.4555 |
| 5 Rapfi free | 136 | 135 | 0.4261 → 0.4250 |
| 6 Rapfi fair | 136 | 136 | 0.4555 → 0.4555 |

The anytime-valid superiority certificate holds for suites 1 and 3, not for suite 2. Every
G_PROD_06 clause still passes with the clustered statistics: primary macro minimum 0.5971,
lower-95 minimum 0.5642 (published 0.5647), per-lane failures 0, Rapfi scores 0.5680 and
0.5974. The direct Bradley-Terry Elo of quartz_prod over fixed from suites 2 and 3 is +102.2 with
an opening-cluster bootstrap interval [+73.4, +134.1]; the league Bradley-Terry standard error
of v1.0.1 assumes independent games. The audit weighted every cluster equally instead of by its
pairs and obtained 0.4955, 0.529 and 0.521 for suites 2, 1 and 3, with the same conclusion.

## C3. G_PROD_04 measures search time (audit F4)

The v1.0.1 value `hard_budget_8ms_all_9_lanes_p95_us_max = 7807` is the 95th percentile of the
search loop (`wall_ms`), maximum over lanes. The client end-to-end 95th percentile of the same
run was 8.388 ms (gomoku7), from 14–24 queries per lane. v1.1.0 reports search, server-request
and client end-to-end times and adds `budget_scope="request"` (see GATE_REPORT.md).

## C4. G_PROD_03 of v1.0.1 depends on an unrecorded toolchain (found while preparing v1.1.0)

The published binary (`d9879607…`) records `rustc 1.99.0 (b940084d7 2026-09-28)` in its
`.comment` section. The release recorded no compiler version, and its recipe runs the default
toolchain. With today's stable (`rustc 1.100.1`) the recipe yields `0222d284…`. The binary also
embeds absolute host paths (`~/.cargo/registry/src`, `~/.rustup/toolchains/stable-…`), so a
bit-identical rebuild needs the same compiler, home directory and toolchain directory name.
Behaviour is unaffected: the published binary, the 1.100.1 rebuild and v1.1.0 return identical
results on 1,279 deterministic requests per binary (decision parity in GATE_REPORT.md). v1.1.0
pins the compiler in `rust-toolchain.toml` and remaps every host prefix
(`tools/release/build_release.sh`).

## C5. Per-lane bootstrap seeds were not reproducible (audit F6)

`tools/quartz174/arena.py` seeded each lane with `abs(hash(lane))`, which Python salts per process.
Across 300 seeds no lane decision flips; suite 3 tictactoe has an upper bound of exactly 0.5000 and
passes the strict `< 0.50` rule only at that edge. v1.1.0 derives the offset from SHA-256 of the
lane name.

## C6. Silent request defaults in v1.0.1 (audit F3)

A missing `player` was read as 1, a `player` that contradicted the stones was accepted, a
`player` sent with a move history was ignored, and a missing `game` meant `gomoku15`. Example:
board `[1,1,0,-1,-1,0,0,1,0]` (player -1 to move) without `player` returned square 2, player 1's
winning square, instead of 5. v1.1.0 rejects these requests (API_CONTRACT.md, section 2).

## C7. Test profile differed from the shipped profile

v1.0.1 ran `cargo test --release` with `lto = "fat"` and one codegen unit from `Cargo.toml`, while
the published binary was built with `lto = false` and 8 codegen units through environment
overrides. v1.1.0 records the shipped settings in `Cargo.toml`, so tests and binary share them. Two
unit tests assert search results under a real 8 ms wall-clock budget; they fail intermittently on a
loaded host for both the v1.0.1 source and v1.1.0 (GATE_REPORT.md).
