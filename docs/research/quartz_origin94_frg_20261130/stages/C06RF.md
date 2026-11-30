# C06RF — Rapfi training model freeze

Implementation, build and live handshake were published at C05R. TRAIN and fit executed successfully: 24 episodes, 22 paired roots, 23 actual terminal continuations, 73,889 physical NNUE calls. The fitted mean-net gate uses joint payoff and future-cost labels, including the new root probe cost.

The only changed-action pair supplies the positive development mean; the other 21 pairs have unchanged actions and a net sum of -0.996. This is a sparse development fit, not an accepted performance result. The exact train model and raw locks are published before CAL. CAL and ARENA have not started at this boundary. CAL may select PROBE_LEARN against fixed Q64; full occupancy performance remains reserved for ARENA.

Drift: explicit paid computation, same evaluator, original A1/P2 claim remains unresolved. Backup and remote head verification use publish94; only the superseded same-cycle bundle is removed after success.
