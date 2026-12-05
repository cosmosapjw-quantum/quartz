# Origin155 native void triage

**Classification: `rule_terminal_void` / `native_japanese_cycle_void`.** The
existing `search-MF-go9_jp-0--1` record follows the framework's explicit Japanese
Go cycle-termination branch. The recorded evidence supports neither a crash nor
a resource/protocol failure. The raw native scalar `0.0` must not be counted as
a scored draw: the frozen outcome adapter correctly stores null outcomes and
`status="void"`.

This is a read-only investigation. No game, native query, engine decision or
training job was rerun. No source, outcome or remote file was changed. The JSON
companion preserves the exact input prefix, source excerpts, protocol requests,
process receipt and byte identities.

## Recorded sequence and process evidence

The game starts from opening `[4, 23]` on `go9_jp`: 9×9, komi 7.5, Japanese rules,
territory scoring, default initial options and no suicide. It compares M/F with
M playing white (`candidate_player=-1`). Both players use the same frozen model,
SHA-256 `14c56bf3ba5222fcb2f3a736e5c8b4a95bbd7e2a2749e4fcab7446667fb04698`.

There are 128 played moves after the two-action opening, giving a complete
130-action origin history. Existing protocol bytes contain 258 requests and 258
matching responses in order: one open, 128 searches, 128 steps and one close.
Every response has `ok=true`. Reconstructing the history from the opening and all
recorded selected moves exactly reproduces the final history. The search
responses sum to 4,885 physical evaluator calls, matching the game receipt;
there are no unreported answered calls, inflight calls or unknown evaluator costs.

Native PID 685544 closed successfully and exited 0. Its stderr file is empty;
the exit receipt has `unanswered_request=null`. Recorded process CPU is
329,299,000 ns, wall time 477,844,627 ns and peak RSS 391,964 KiB. These records do
not show an OOM kill, native panic, protocol failure or 180-second wall timeout.

At history length 129, the state is nonterminal and white is to move. The final
successful `cpu_memory155` search chooses legal action 10 with seed
9249426008255899921, CPU budget 1,540,924 ns, logical limit 256 and physical cap
4096. It completes 105 iterations and 47 evaluator calls. Its
`cpu_budget_exhausted` search stop is ordinary budget stopping, not a game-level
timeout. The subsequent successful step to history length 130 returns:

- `terminal=true`, `current_player=1`, no legal actions;
- `cycle_terminal=true`, `japanese_cycle_void=true`;
- `terminal_reason="native_cycle"`, `passes=0`;
- raw `outcome_first=0.0`.

The final native position hash `787da143de2363e4` matches the recorded state at
history length 122. The actual board arrays and player to move also match, so the
observed recurrence is not supported solely by a hash comparison. The eight
actions between them are `[81, 2, 81, 9, 1, 0, 81, 10]`, with 81 denoting pass.
Capture counts change from black/white 23/8 to 27/9. Complete histories therefore
remain distinct even though board and player repeat.

## Existing source branch

In unchanged `src/games/go.rs`, `finalize_transition` and
`finalize_transition_from_previous` set `cycle_terminal` for Japanese/Korean
rules when the next position hash has occurred before and fewer than two
consecutive passes have occurred. `is_terminal` accepts this flag; `outcome`
returns the raw scalar zero for a cycle. `state151_metadata` separately marks a
Japanese cycle as void. The current Go source blob exactly equals the frozen
Origin154 base blob, `05ab27469b063b6a2204691231ecbe743e1d4f1f`.

The inherited `learning152.py::outcome_record` checks terminal status before the
ply/wall censoring branch. When `japanese_cycle_void` is true and the raw scalar
is zero, it explicitly returns `status="void"`, `outcome_first=None`,
`candidate_outcome=None`, and `stop_reason="native_japanese_cycle_void"`.
`research155.py::game_one` calls that adapter after the final step. Thus the fact
that this event occurs on played move 128 does not make it a ply-limit censoring
case: its last state is already terminal.

The metadata's heuristic territory margin +10.5 is diagnostic only and does not
turn this void into a black win. Similarly, `strength_credit_eligible=true` is
assigned as `not alias` in the driver; it does not override the null outcome and
void status. Preserve the row and costs while excluding it from scored WDL.

This establishes consistency with the current native rule policy. No external
adjudicator or independent official Japanese-Go rules audit was run here.

## Byte identities

| Existing artifact | SHA-256 |
|---|---|
| Game JSON | `90661184d841b21a9336e5248573a4914fb9c2d5fc0d04e840bbf94041b7f9cb` |
| Native protocol JSONL | `b2b4ab59c8f9a3211bc637841efe9700eba568caaf4fde67343f9942343ee7d1` |
| Empty stderr | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| Actual native binary, also matching RELEASE155 | `68499a1090c4e6c7e4d57f925330363235c0b0527249231a4b44ce64f39b8d51` |
| `src/games/go.rs` | `43fc6ad6a0823702ba9e6085b42a316a67c712b0bc90ca8f7f2cb4beb3ea66aa` |
| Inherited `learning152.py` | `44d01d3ba8fe6c71240c8c6f033cf2bacdc50b1c11a306ab59665fe375e12c47` |
| Current and game-bound PLAN155 | `313c7eff0e29ed0f8632cfbcfa1bb9d0a2e8726364944fb4367a95e6e749825f` |

Read-only inspection HEAD was `69c7e56c29f86eef49c18152b2af9ea5a3ff68a0`.
Complete remote paths and further source hashes are in the JSON companion.

## Future mutation fixture — proposed, not executed

The companion JSON retains all 130 actions and the exact last search/step inputs.
A future regression can open the 129-action prefix with the same lane/options,
assert that it is nonterminal, then step action 10 and assert the cycle metadata
and void outcome mapping. This uses fixed rule actions; no claim is made that a
new CPU-budgeted search will make identical choices on another run.

The useful mutation target is an explicit terminal-result type that carries void
through training and scoring, or a recurrence-aware memory feature that preserves
complete rule/history identity. This case supplies a real eight-action recurrence
fixture. It does not justify merging live statistics for distinct histories or
changing the frozen Origin155 outcomes. No mutation was implemented in this task.
