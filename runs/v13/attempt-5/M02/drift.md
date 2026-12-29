# M02 Drift Audit (attempt-5)

- Reproduced historical v1.2 `36x8` CPU `scale=0.8508006456` failure (`val MAE 84.36 -> 105.03 us`).
- Collected `72` fresh v1.3 GPU block trajectories (opening-disjoint across 9 lanes x 2 models).
- Executed native AutoSim `0.1.2` CLI (`kb.sqlite` on HDD) for BOTH `native_scripted` (`7` recs, SHA `012599b13f7b7cc6...`) AND `native_adaptive` (`4` recs, SHA `e4eb2a31934ed013...`, dynamically parsing `valRmse` to pick parent).
- Cost prediction accuracy separated from search strength (`adopted_default=false`; simpler deadline path retained).
- Verdict: VERIFIED.
