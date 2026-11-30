# MathHarness lineage into Origin94

## What was actually inherited and consumed

The active 94 readout family inherits an empirical proposal history and selected old paired labels. It does not rerun every historical Quartz candidate. Its actual testable search space is **8 base phenotypes + 3 generated mutation children**, with GEOM, KX5, SX2, NORETAIN and old R05 controls. All new candidates preserve SX2 acquisition and vary final eligible stage-1/2 conditional readout.

The original MathHarness archive recorded by GA90 is SHA `937ddfd13e860162e6bf454d0b3178c64d34a59de5c0d1df98dc513020f678ee`. The unchanged extracted `_lexicase/_cross/_mutate` module is `quartz_origin89_native_20261130/ga_ops89.py`, SHA `671884ede64dfe3bc883deaba9186692e0211e84ac0f781085febad3fa0a26c1`. GA90 records the original archive/operator extraction and EOF normalization; Origin94 imports these same operators. No new archive provenance or independent historical rerun is inferred from that reuse.

| Chain object | Last observed file commit | File SHA-256 |
|---|---|---|
| `docs/research/quartz_origin90_occupancy_20261130/GA90.json` | `7fffdcbdccbafc7c5ec7012f96e807358e811c7a` | `88914d30ec857c1b266d9f0b8b80062549d8dd9abf230c2898f5a1676bbe0918` |
| `docs/research/quartz_origin91_teacher_20261130/GA91.json` | `9b4965bf9a9574f8c1b5e1cf5547e79bb8b28515` | `54e6d8c045632cedc13b20860772f3972ba7016561a341560caf411f7d5f6262` |
| `docs/research/quartz_origin92_sequential_20261130/CANDIDATES92.json` | `d02dd180e73561c29cf09cd8ca7b3a2bfadcfe5e` | `02c6df53e668dc3342deb4b87bc092c5ba531ee649d0054e0e086e09161685a6` |
| `docs/research/quartz_origin93_retain_20261130/CANDIDATES93.json` | `21e7c20ac51f3bd9c3ecf8b2af68a2adceafdb83` | `7ce0e02b281f7e75237da0e901789d61f982a044c5c0aef57669225ac86366b2` |
| `docs/research/quartz_origin94_frg_20261130/CANDIDATES94.json` | `c7bda58638bf63c84d292568f83f8f25655e2a20` | `7da7435c4a0b5953d3f634ca87f901e69ff307c849bece7e178ae55fc04c9816` |

The Git object identities above identify the preserved chain. The following counts are existing chain metadata except for the Origin94 load/fit counts recomputed in this cycle:

- **GA90:** 100 existing candidate programs, 1282 historical roots and 108066 native program labels over 330 families; the source-lock list explicitly covers Origin80–89. Programs include G0/G1/G2 and rescued M78/M79/... lineages. These are historical input coverage, not 94 fresh comparisons.
- **GA91:** inherits the GA90 digest and its 330 families / 1282 roots / 108066 labels, then records 170 actual occupied roots and 1020 within-six-parent program labels. Its three native rescue children were M91_0 (M90_1 × M89_3), M91_1 (M90_5 × M89_4), M91_2 (M90_0 × M89_4).
- **CANDIDATES92:** native credit consumes 208 G-occupied roots / 624 within-three-parent comparisons from the M91 children. Its sequential fit separately has 565 RETAINED + 271 HIST + 78 TRAIN rows, 144 eligible families and 1,104 source episodes. Gene associations remain observational rather than causal effects.
- **CANDIDATES93:** maps the inherited integer proposal masses into CORE/FISH/JOINT and TRANSFER/LOCAL, fits 452 forced-stage prior pairs + 34 occupied HIST + 1 TRAIN pair, and evolves RX0/RX1/RX2. Its original updates were too small to change the rounded bank multiplicities. The completed parent is `b88f087ec5c432013ddb5bfbf316dea31a96ed14`.
- **CANDIDATES94:** loads 517 distinct paired labels: the same 452 older prior, 35 actual93 pairs, 29 newly labeled actual stops reached in old93 ARENA, and 1 fresh94 TRAIN pair. The actual portion has 65 rows / 48 families. Exact-row duplicates are zero. The old counterfactual prior contributes total mass 0.5 per family, pooled over old split names; each actual source contributes total mass 1 per family. These likelihood weights are separate from mutation proposal weights.

## Exactly which new empirical credit entered weights

Origin94 newly assimilates **old Origin93 ARENA, 48 families**, as a proposal-credit panel, digest `d2c71a8282e4174e27ca650b18a011ee60bb4a534e388819b8133cca42f7ee4d`. It computes each effective phenotype's within-panel mean signed utility association, with colors/checkpoints retained in family blocks. Earlier summarized family counts are not added again. The 29 newly labeled continuation pairs come from this old panel; their use as development labels does not turn them into an independent confirmation sample.

Raw genes are compiled before credit grouping. Thus RX2's shadowed FISH token does not count as active FISH when CORE follows it, and its default GAUSS does count; RX1's effective continuation is FULL_G when LABEL_T follows LABEL_G. New INTERACTION maps the old JOINT proposal prior; MEAN maps GAUSS; NET_LCB/DIAG_LCB/ENTROPIC map RISK; WITNESS maps CAT. This is declared operator-prior transfer, not measured performance of the new operators.

For an old association c over n=48 families, the predeclared shrinkage is c*n/(n+8); mass is old_multiplicity*exp(clip(shrunk/0.05,-1,1)). Normalize continuous masses and allocate the actual 16,384-slot bank. Its maximum probability approximation error is 0.0000314779965662. The resulting values are:

| Operator | Inherited mass | Updated mass | Continuous probability | Actual bank count | Actual bank probability |
|---|---:|---:|---:|---:|---:|
| CORE | 8 | 7.9186702002 | 0.0755940605 | 1239 | 0.0756225586 |
| DIAG_LCB | 8 | 9.0436295191 | 0.0863332681 | 1415 | 0.0863647461 |
| ENTROPIC | 8 | 9.0436295191 | 0.0863332681 | 1414 | 0.0863037109 |
| FISH | 13 | 12.6505498447 | 0.1207660386 | 1979 | 0.1207885742 |
| INTERACTION | 10 | 10.2363089657 | 0.0977189528 | 1601 | 0.0977172852 |
| LOCAL | 8 | 7.7584826461 | 0.0740648609 | 1213 | 0.0740356445 |
| MEAN | 8 | 7.6170863106 | 0.0727150480 | 1191 | 0.0726928711 |
| NET_LCB | 8 | 9.0436295191 | 0.0863332681 | 1415 | 0.0863647461 |
| TRANSFER | 23 | 23.7159775170 | 0.2264000135 | 3709 | 0.2263793945 |
| WITNESS | 8 | 7.7245805848 | 0.0737412214 | 1208 | 0.0737304688 |

The shared old RISK credit is +0.0071527778 signed utility per family. It is confounded with the original candidate definitions. The data update changes the actual mutation sampling law; no causal effect or new-operator performance guarantee follows from the association.

## Concrete rescue mutations this cycle

The weak parents are the three lowest development-CV base phenotypes: F00 (CORE mean), F05 (FISH mean), F06 (INTERACTION mean). The unchanged MathHarness operators generated the following children with seed 202611309404. Each child preserves an explicit, still-active feature token from its weak parent and changes the compiled phenotype.

| Child | Parents | Actual genes | Attempts | Conditional development CV net |
|---|---|---|---:|---:|
| FX0 | F00 + F01 | CORE, NET_LCB, LOCAL | 81 | 0.2315625000 |
| FX1 | F05 + F04 | FISH, WITNESS, LOCAL | 3 | 0.2312500000 |
| FX2 | F06 + F01 | INTERACTION, TRANSFER, NET_LCB | 2 | 0.2453125000 |

F00/F05/F06 had development values approximately 0.2099653/0.2104861/0.2104861. FX2's 0.2453125 is therefore a useful developmental rescue signal. It concerns occupied changed-state continuation labels, not a measured whole-game gain. No candidate was selected on final94 ARENA results.

## Retested structure versus inherited heritage

Actively instantiated in 94: CORE/FISH/INTERACTION observation maps; posterior mean, full joint-net LCB, diagonal-covariance ablation, beta=2 moment-matched Gaussian entropic score; and coherent family-weight WITNESS control across stage/context cells. The inherited low-performing feature parents have three executable mutation descendants. FISH includes existing Fisher/JSD/entropy descriptors; INTERACTION adds existing products. The mechanistic FEP/IIT interpretation remains a bounded feature/risk hypothesis.

Heritage only in this finite candidate panel: the entire prior G0/G1/G2/M78–M91 program set, old native FOCUS/FRONT/VOTE/RESID/CLIP/SHRINK/NOVEL combinatorics, alternate acquisition policies, old FULL_G-label fits, and historical non-SX2 retention paths. Some information from these programs survives in summarized proposal weights or fixed controls, but their complete behavior is not rerun or individually vindicated by Origin94. The 94 source does not claim exhaustive resurrection of every failed historical candidate.

## Data exclusion and conclusion boundary

`fit94.py` loads old92 RETAINED/HIST/TRAIN/TEST, old93 HIST/TRAIN, new94 HIST/TRAIN, and old93 ARENA only for proposal credit. It reads **no Origin94 CAL or ARENA outcomes**. PLAN94 reserves 16 TRAIN, 12 CAL, 48 ARENA canonical opening families, generated after excluding 5,457 prior families. Candidate bytes above are frozen before parent-run CAL; the selected policy is frozen before fresh ARENA. Family-blocked development CV removes matching family labels from regression fits, but proposal construction also uses old93 information, so this is development evidence rather than an untouched final holdout.

Same evaluator/checkpoint, B32 opponent, signed utility price0.01 and physical call accounting remain explicit. Original P2/A1 requires its own score noninferiority and at least30% call-saving criterion; positive conditional utility, representation fidelity or lineage preservation does not establish it. Rapfi is a separately parameterized lane and is not pooled into these weights/labels.
