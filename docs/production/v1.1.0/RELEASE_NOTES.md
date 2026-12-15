# QUARTZ v1.1.0 release notes

v1.1.0 is the first QUARTZ release with a documented, versioned server contract (API 1.1). It
keeps the v1.0.1 search engine, evaluator, observer, game rules, models and observers, and changes
how requests are validated and how the time budget can be anchored. It also corrects several
published v1.0.1-era claims and makes the binary rebuildable bit for bit with a pinned compiler.

## What changes for clients

- `game` is required, and a raw `board` needs `player`. In the stone-placement games the stone
  counts decide the side to move and a contradicting `player` is rejected; with a move history an
  explicit `player` must match it. v1.0.1 filled these in silently, which could make the engine move
  for the wrong side (CORRECTIONS.md, C6). Puzzle-style boards that alternating play cannot reach
  are accepted when the request says `"setup_position": true`.
- `budget_scope="request"` (opt-in) makes `budget_us` run from the moment the server read the
  request, with `budget_reserve_us` (default 600 µs) kept free for the response. In three runs at
  load ≈17–30 it kept the client 95th percentile under 8 ms in every lane; the default `"search"`
  scope keeps the v1.0.1 behaviour and exceeded 8 ms end to end at the 95th percentile. At load
  ≈30–33 neither scope held 8 ms (GATE_REPORT.md, note 2).
- Responses carry `api_version`, `clock`, `budget_scope`, `budget_us`, `search_budget_us` and
  `request_wall_ms`; `{"cmd":"version"}` and `mcts_demo --version` report the release.
- Wrong field types are errors rather than silently ignored fields.

Full contract: API_CONTRACT.md. Migration: send `game` on every move request and `player` with
every raw board; nothing else is required.

## Evidence

- Decisions: identical to v1.0.1 on 1,279 deterministic requests across all nine lanes, for the
  published v1.0.1 binary and a rebuild of its source (0 mismatches); Origin174 VirtualClock matrix
  117/117.
- Gates: G_PROD_01–05, 07 and 08 re-run on the candidate binary, G_PROD_06 and the external-oracle
  part of G_PROD_07 carried over by decision parity. Open: the G_PROD_04 HardBudget 8 ms p95 clause
  passed on the first candidate at load ≈17 (7816 µs) but failed on the release candidate at load
  ≈30–33 (10040 µs, chess) with the same search code; it is re-run in a quiet window and the result
  is recorded in GATE_REPORT.md. Details and caveats: GATE_REPORT.md.
- Strength: no new arena games; the v1.0.1 arena re-analysed with opening clusters still meets
  every G_PROD_06 clause. The anytime-valid Hoeffding certificate holds for suites 1 and 3, not
  suite 2 (CORRECTIONS.md, C2).
- Build: `rust-toolchain.toml` pins rustc 1.100.1; two clean builds in different directories give
  the same binary, `e02c77368e3260c054d512059ca977eff39a137b48fe51d11246dd5a2ee6d819`, with no
  absolute host path inside (INSTALL.md).

## Corrections to earlier claims

CORRECTIONS.md: Origin163–165 panels that dropped censored games, the v1.0.1 arena's repeated
openings, the quantity behind the 8 ms figure, the unrecorded v1.0.1 compiler (its published
binary needs rustc 1.99.0 to rebuild), non-reproducible bootstrap seeds, silent request defaults,
and a test profile that differed from the shipped profile.

## Limitations

KNOWN_LIMITATIONS_AND_ROLLBACK.md. In short: the tail latency on a loaded host is not bounded by
either scope; two wall-clock unit tests are load-sensitive; the GPU evaluator has no standalone
launcher (it runs through the Python harness, as in v1.0.1); some research inputs used by the gate
harness had to be substituted after a storage cleanup.

## Artifacts

`quartz-release.tar.gz` (binary, models, observers, docs, `source/quartz-source.tar` from
`git archive` of the release commit, `CHECKSUMS.txt`), `SHA256SUMS`. v1.0.1 stays published for
rollback.
