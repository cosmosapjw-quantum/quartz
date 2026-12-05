# Origin157 native Go snapback correction

## Observed defect and preserved evidence

The external panel completed all 76 actual starts. The recorded
`core_go19_cn_second_F` game stopped with an unscored typed-action mismatch after
258 total moves, including its two-move opening. GNU Go proposed black R19,
native action 358. The completed external result remains **unknown**, and all
76 original receipts, budgets, and fitted model choices remain unchanged.

One targeted replay verified the same full history independently in the retained
native binary and GNU Go. Their complete boards agreed. Native metadata marked
358 as its `ko_point`, although the point was empty. GNU's `is_legal black R19`
returned 1, and applying that move captured the white stones at 320 and 339.
The white group created by the preceding capture contained those two stones and
had the single liberty 358. The proposed black move therefore captures a
two-stone group; it does not restore the board before white's last move.

The proposed board differs from every recorded prefix board, including at point
320 relative to the position before the preceding capture. The exact production
Zobrist keys, read through five rule-only native state probes, give proposed hash
`511b3bd4d42ba4e3`. It has no hit among all 259 recorded prefix hashes. Occupancy,
suicide, and the native Chinese repetition test do not account for the rejection.
The actual first rejecting condition is the erroneous simple-ko marker.

The diagnosis is `NATIVE_FALSE_SIMPLE_KO_SNAPBACK`, not an illegal GNU move.
The source before the correction has SHA-256
`43fc6ad6a0823702ba9e6085b42a316a67c712b0bc90ca8f7f2cb4beb3ea66aa`.
That source is identical to the attached evidence snapshot. The targeted
diagnosis and its old-source copy are preserved under
`RUN/external157/diagnosis157`; it performed zero searches and zero new games.
Its runner CPU was 0.199356342 seconds and waited-child CPU 0.017331 seconds;
these are diagnosis costs and are not training or match performance evidence.

## Correction and finite argument

Both `do_place` and `apply_move_mut_internal` previously set a ko ban whenever
exactly one opponent stone was captured and the new capturing group had one
liberty. This omitted a necessary condition: the capturing group must contain
exactly one stone. If that group has two or more stones, an immediate recapture
can remove the entire group and change the board rather than repeat it.

The correction adds the singleton-group condition in both transition paths.
On the four-neighbor Go graph, the newly placed stone is a singleton component
exactly when none of its adjacent points has the same color. The implementation
therefore uses at most four direct comparisons after the existing capture/liberty
conditions have passed. It adds no additional group traversal and changes no
scoring, suicide, history, or superko procedure.

For a legal placement that captures one stone, leaves the capturing singleton
with one liberty, and forbids suicide, an immediate opposing capture at that
liberty removes precisely the newly placed stone and restores the prior board.
The ordinary ko prohibition remains required in that case. The regression
checks this genuine singleton-ko case for Chinese, Japanese, and Korean native
rules through both transition paths.

## Source-bound validation

`go157_check.py` copies the actual production `src/games/go.rs` into the retained
standalone native fixture, preserving its complete source tree, Cargo manifest,
lockfile, source hashes, and an independently copied executable. Its nine
focused cases are the observed 258-move snapback through pure and mutable/undo
paths, pure/mutable equality at every prefix, and genuine singleton ko for the
three rule variants through both paths. The observed new board and exact hash
must equal the GNU replay witness. Undo checks include board, metadata, legal
set, history-sensitive hash, and feature planes.

The executed pre-change behavioral red (`red_02`) reproduced exactly the two
snapback failures, with the remaining seven cases passing. Its native executable
exited 1; the controller exited 0 only after checking that exact failure set.
The corrected source (`green_02`) passed all nine cases, with native executable
and controller both exiting 0. Both actual Cargo builds succeeded. Compilation
failure is not accepted as a behavioral red. Actual build, run, and patch
identities are initially preserved outside the C07 snapshot in
`/home/cosmosapjw/quantum/research/quartz157_pending_go_20261206/{red,red_02,green_02}` and
its `PATCH157.json`. They may be copied to `RUN/ko157` only after C07 freezes,
with identity verification; `GO_SNAPBACK157.patch` contains the production diff.
The initial `red` prefix also remains intact: it compiled and reproduced both
snapback failures, but the fixture additionally asserted that `idx_to_move`
rejects a ko point. Inspection of the actual adapter shows that it only converts
bounded indices; `is_legal` and `legal_moves` are the legality authorities. All
six true-ko legality checks had passed before that erroneous extra assertion.
Only the fixture assertion was corrected, and the controlled repeat is retained
under `red_02`; no production patch was made before that repeat.
The production campaign's retained `mcts_demo156` binary is not rebuilt or
replaced by this fixture workflow. The correction is a separate rule-kernel
repair and earns no strength or speed improvement credit for the earlier panel.

## Executed identities

| Artifact | SHA-256 or result |
|---|---|
| Original production Go | `43fc6ad6a0823702ba9e6085b42a316a67c712b0bc90ca8f7f2cb4beb3ea66aa` |
| Corrected production Go | `d6e60cce56f6e0c01e7a675a744b2041053d19a851a6e269ad0ad7ad2455e2c9` |
| Production diff | `349b1b5be4b6263c916b589302e99d4de55377abe11183a5cfe0350b8f1faa48` |
| Frozen replay input | `a2ea3b610016e08124fb72d4ee4d6b5532c75ebcce6c4228faafd89f30131b5a` |
| Retained RED executable | `915fb3c3dea6071793602aa3a91cfea3312d2a1b6ea81ff84b2134426bf86170` |
| Retained GREEN executable | `2ca3057c87e77723130bb4b7de3eb17b3771938200584400afb6d8a264490976` |
| RED build | Exit 0; wall 4.733036876 s |
| GREEN build | Exit 0; wall 4.679297311 s |
| GREEN cases | 9/9 passed; zero new games and zero evaluator calls |

The replay input is `D/GO_SNAPBACK_INPUT157.json`. Its board/side
`native_before_hash` remains valid after correcting the ko marker. The
history-sensitive transposition key includes ko metadata and is allowed to
change. The successful post-snapback hash is `511b3bd4d42ba4e3`, the next player
is white (`-1`), and the black capture count is 18. Both transition paths match
the complete GNU Go post-move board. These results establish a scoped rule
kernel correction; integration with the separately rebuilt full executable is
recorded by the independent integration probe.
