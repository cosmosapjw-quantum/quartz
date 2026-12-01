# Conditional first-return calibration on purchased fresh roots

All 28 misses of the nominal 95% joint observation region occurred at checkpoint 101 on even-ply roots. The historical training file contained **zero even-ply roots at checkpoint 101** and 83 odd-ply roots. At the 28 fresh even-ply roots the mean of the two actual returns was +0.18789, while the model predicted −0.39342. Their marginal RMSE was 0.58141. At the 18 fresh odd-ply checkpoint-101 roots the mean actual and predicted returns were −0.39994 and −0.38968, and all 18 joint regions covered. This localizes the failed calibration to an observable support gap. Checkpoint 211 also lacked historical even-ply roots, yet covered all 19 such fresh roots. An absent stratum alone does not determine its error.

## Counts and calibration

The locked 936 games contained 5,182 moves and 40,579 physical NN calls. FIXED_FULL purchased 122 pairs and FIXED_ADD purchased 124. Keying each pair by checkpoint, full move history and ordered action IDs gives 134 distinct observations. The fixed arms shared 112 keys and supplied 10 FULL-only and 12 ADD-only keys. Each duplicated key agreed in both returns and predicted moments. All observations came from the 12 primary early families. The eight primary middle-opening families and four structural families supplied zero purchased pairs.

| Purchased-root group | Unique roots | Marginal RMSE | Standardized RMSE | 95% marginal covered | 95% joint covered |
|---|---:|---:|---:|---:|---:|
| All checkpoints | 134 | 0.26678 | 2.429 | 212/268 | 106/134 |
| 41 | 58 | 0.01710 | 0.154 | 116/116 | 58/58 |
| 101 | 46 | 0.45378 | 4.131 | 36/92 | 18/46 |
| 211 | 30 | 0.04002 | 0.357 | 60/60 | 30/30 |

These rows weight each distinct root equally. Giving each observed family equal total weight gives RMSE 0.28430 and marginal and joint coverage 76.03%. Family, stratum, checkpoint and checkpoint-by-parity tables appear in INNOVATION_DIAGNOSTIC102.json, including explicit zero counts. The original arm-specific RMSEs of 0.26436 FULL and 0.26150 ADD use different trajectories and count purchases by arm.

For the direct four-output model the observation mean is the first and third column of xM and V is the corresponding 2-by-2 principal block of (1+xᵀPx)S. A marginal covers if the absolute standardized residual is at most 1.959964. A pair covers if its squared Mahalanobis distance is at most −2 log 0.05 = 5.991465. All missed pairs had both marginal observations outside their regions. Across the 134 roots the within-pair mean residual had RMS 0.26678, while half the residual difference had RMS 0.00116. Their squared values add to the marginal MSE. Thus the large error is almost entirely shared by both candidate observations on a root. The frozen raw feature map includes scaled ply and checkpoint indicators. It has no explicit even/odd feature. The available receipts establish a shift in conditional first returns and an unrepresented checkpoint/parity combination. Other simultaneous changes include the root distribution and the forced acquisition protocol, so these comparisons do not identify a unique causal mechanism.

## Historical reference and target

Applying the production top-two selector to the original 192 roots yields 192 pairs with both returns, of which 131 roots in 87 families also have both historical continuation labels. On this labelled subset the already fitted production model has RMSE 0.01710, marginal coverage 262/262 and joint coverage 131/131. At checkpoint 101 its 62 same-selector labelled pairs were all odd-ply, with RMSE 0.01950. The independently held-out-family predictions already recorded in PAIR_FIT102 used all 238 historical training-design pairs. The first-return RMSE there was 0.02468 and nominal 95% marginal coverage was 1.00. The selected-pair historical figures reuse the training source, while all fresh figures condition on a purchase in the executed games.

The fresh game follows one played continuation. It does not supply both counterfactual terminal utilities for each pair, and the historical target specifically prices future own calls under GEOM versus B32. The fresh first-return measurements therefore test the observation model; they cannot establish calibration of the joint observation–utility law or the accuracy of predicted terminal decision gain. Zero purchases under the frozen KG gate are an empirical outcome for the tested policy and data.

The post-outcome diagnostic read the three hash-locked shards and their audit, recomputed observation predictions against stored callback means, checked duplicated keys and verified the historical input and frozen model identities. The following command exited 0 with zero evaluator calls and zero new independent strength observations.

```sh
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
 /home/cosmosapjw/quantum/research/quartz_kinetic33_env_20261126/bin/python \
 /home/cosmosapjw/quantum/research/quartz_origin102_information_run_20261201/calibration/innovation102.py
```

Analysis source SHA-256 is e3dc10d5d7a06a9283600325fdcd37471fab797f69f4ff92377c0ff81e914a57. Machine-readable result SHA-256 is 04686a5c2a28b23c810fdeb1b652b445b49ae250dcf73b493083cda34da4b171.
