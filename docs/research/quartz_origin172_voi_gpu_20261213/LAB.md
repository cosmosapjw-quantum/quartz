# QUARTZ Origin172 Research Lab Log (Calibrated Live-GPU VOI Frontier & NN-Guided 7-Family Self-Play)

## R01 Audit root mission, audited engine/ELO base aa2e1332, and Origin171 post-DAG bottlenecks

Reconciled Origin169 (4f243229), Origin170 (9ac6bf2d), Origin171 (ad9d5e25, RESTORE171.json 218-input byte-identical replay), and audited base aa2e1332 (RESTORE_AUDIT_20261213.json: 305-board Rapfi Renju 0 mismatch, Chess 500-game 0 mismatch, Go superko/snapback fixes, gomoku15_free_fair D4 fair openings, anchor-free BT-MLE ELO, --fair-ablation). Confirmed 15f3a198 original mission: shared multi-game architecture/algorithm, CPU PlasticCTM strictly observer, explicit mathematical controller, zero distillation, zero per-game tuning, production HOLD preserved. Identified 3 exact structural bottlenecks for Origin172: (1) Stage-0 blind strided prefetch misses top-prior root children on K>11 lanes causing Block-0 ShortRollout to permanently lock uniform priors into MctsNode.candidates (OnceLock); (2) wide-branching FocusTop2 starvation on Rapfi NNUE 15x15 Gomoku (0.4531) without posterior-majority guard; (3) go9_cn CPU-rollout 0/48 non-termination from max_plies=72 < 81 + non-passing random rollouts.

Mutation — Initialize Origin172 post-DAG workspace atop audited commit aa2e1332 targeting calibrated live-GPU VOI allocation and NN-guided 7-family self-play.
