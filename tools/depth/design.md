# Selective search in Quartz, 28 December 2026

Anchor 24e10259a21143dfdbdb8fdcb32a1933172016ee. Opt-in only.

1. R1. Separate support, within-list choice and game strength under a fixed continuation.
2. R2. Net deeper-search gain equals reduction of selection loss minus omitted value and differential timeout loss.
3. R3. For a unique winning action and complete receipts, multiply joint timely coverage by posterior guessing probability. Expected Shannon entropy alone does not determine that product.
4. R4. A simulated result is not an independent payoff. Pair actual opening histories with exchanged colors.
5. R5. Treat moves as opaque. No restriction below the root. Handle a forced pass normally. Native negamax needs alternating two-player zero-sum public states.
6. R6. Fit a direct score and a correction from leave-one-out angular discrepancies in selected-action episodes. Four undirected axes are a square adapter prior.
7. R7. Filter before native Quartz MctsEngine creates any root successors. Record actual visits and path depth.
8. R8. Play reconstructed narrow vs full direct, reconstructed narrow vs direct narrow and direct narrow vs full direct. Hold the direct prior rule and leaf evaluation fixed.
9. R9. Charge identical joint learning once per policy, record thread CPU and elapsed time per decision including construction and teardown, report whole-game cost.
10. R10. Lock clocks after a timing-only pilot, retain all seeds and late games. No default promotion.
