# Audit repairs and limits
- R03 initial trailing whitespace was rejected before commit. Whitespace removed only.
- Initial protocol-test generator failed on a substring locator before editing the native source; corrected locator and ran real red/green and full Rust tests.
- The 3x3 oracle initially assumed that cap 1024 was exhaustive. Actual 12 unresolved states were retained; a separate cap 1000000 checks exact exhaustion. Native frontier cap stays 192. Original failure log preserved.
- C08 first local commit omitted four compressed independent-audit receipts from the staging set. Clean-tree assertion blocked publication. Verified the remote still pointed to C07A; amended only that unpublished commit to include all four receipts, verified and pushed.
- Exact coordinate replay of the new frontier covers all development and arena receipts. The older independent late-game natural-root solver has zero eligible natural roots this round; do not claim a nonzero natural-root exact test. Separate constructed reachable 7x7 late-state test compiled the exact frontier module and checked all 480 candidate intervals, 3480 reply intervals, 80290 trace intervals against exhaustive minimax.
- CPU resource is explicitly priced along with physical NN count; this is not an equal-real-time comparison. CPU observations are noisy (identical action histories do not imply identical CPU timing).
- No full independent re-inference of each NN output. Model assets and prior baselines are locked; no post-holdout refit.
- No native subagent access or GPU execution; serial derivation, CPU workers, independent algorithms.
