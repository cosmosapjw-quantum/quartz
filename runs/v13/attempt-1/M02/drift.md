# M02 Drift Audit

- Reproduced historical v1.2 `36x8` CPU `scale=0.8508006456` failure (`val MAE 84.36 -> 105.03 us`, underpred `42.86% -> 68.25%`).
- Collected `72` fresh v1.3 GPU block trajectories across 9 lanes x 2 models with right-censoring indicators and disjoint splits (`train/val/test/val_gen2/test_gen2`).
- Evaluated 2 parent->child->grandchild lineages (`A_multiplicative`, `B_additive`) + `q99` reference (`7` records in `autosim.jsonl`, KB SHA verified).
- Cost prediction accuracy separated from downstream search impact (`adopted_default=false` pending M03/M04).
- Verdict: PASS.
