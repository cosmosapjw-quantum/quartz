# QUARTZ Origin171 Research Lab Log (N10 Independent Replication & N12 Decision)

## R01 Audit root mission, Origin170 restore receipt and Go9 non-pass cause

Reconciled Origin170 HEAD 9ac6bf2d8b84ca125c47c24f1c205ab42e2a2417 (tree 499155b87aaca7e7af7918c4971bcfcbf188c84d), remote origin, and RESTORE170.json (21 commits, 96 checkpoints, 216-input byte-identical replay). Re-checked original mission (15f3a198..9ac6bf2d): shared multi-game architecture/algorithm, CPU PlasticCTM strictly observer, explicit mathematical controller, zero distillation, production HOLD preserved. Identified exact structural cause of Go9 0/48 CPU-rollout termination in src/games/go.rs:1602-1631 (random_legal_move never returns pass_action while any empty intersection is legal, and ShortRollout(10) truncates at 0.0 before double-pass); Go9 rules remain untouched.

Mutation — Initialize Origin171 N10/N12 workspace paths and record structural diagnosis of Go9 rollout non-termination without altering game rules.
