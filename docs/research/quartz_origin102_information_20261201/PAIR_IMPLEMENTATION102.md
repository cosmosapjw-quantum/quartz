# Origin102 historical calibration and one-pair callback

The frozen model uses 192 historical roots in 115 canonical opening families and 238 unordered labelled pairs. The total fitting weight is 115 across 476 oriented rows. The three validation folds contain respectively 39/38/38 opening families and 87/73/78 unordered pairs. Historical raw features come from neural100.aux_features at k0. The observation is the first root-backed return. Utility is payoff under the historical GEOM continuation against B32 less 0.01 times its future own calls. Costs at the present root enter separately.

## Fit and finite arithmetic

pair102.fit_arrays implements the fixed alpha=2 normal equations and regularized four-output covariance in COMPUTATIONAL_CONTRACT102 §1. Each fold estimates its own coefficients, leverage and residual covariance using the training families. The final model fits all families once. Symmetrizing the roundoff component under exchange of arms changed P, M and S by at most 1.50e-15, 9.61e-15 and 5.56e-17, respectively. The normal matrix condition number is 502.074. The smallest eigenvalues of the FULL and ADD output covariances are 0.00854932 and 0.01121035. ADD zeroes both cross-arm blocks before projection. Each prediction uses the full new-context multiplier 1+xᵀPx.

The compiled gap uses the difference of the two 24-feature blocks so identical features produce an exact tie. Conditioning uses the compiled antisymmetric coefficient and the difference of the two observed returns. The k0 and k2 sign checks both keep the designated first action at zero. Across 238 real pairs under two covariance modes, the maximum absolute posterior-mean discrepancy against direct four-output Gaussian conditioning was 4.44e-16. The agreement criterion was fixed at rtol=5e-12, atol=5e-13. The 50-digit Gaussian gain comparison had maximum absolute discrepancy 1.39e-17. The finite theory fixture changes the posterior mean from −0.02 under FULL to +0.14 under ADD at the shared observed pair. Independent R06 identified the old readout's missing purchase operation. The native adapter has a separate integration receipt.

## Historical calibration

All entries aggregate held-out rows with unit total weight per canonical family. Observation metrics pool the two arms with equal mass. Interval coverage uses marginal central 95% Gaussian predictive intervals. Negative log densities below zero are possible for continuous observations.

| Held-out metric | FULL | ADD |
|---|---:|---:|
| First-return RMSE | 0.024677 | 0.024677 |
| First-return marginal coverage | 1.0000 | 1.0000 |
| Two-return joint NLL, nats | −2.13993 | −2.10739 |
| Prior utility-gap RMSE | 0.808871 | 0.808871 |
| Prior utility-gap coverage | 0.90968 | 0.92231 |
| Posterior utility-gap RMSE | 0.808870 | 0.808890 |
| Posterior utility-gap coverage | 0.90968 | 0.92231 |
| Posterior utility-gap NLL, nats | 1.20576 | 1.21821 |
| Mean model gain | 0.00003041 | 0.00080028 |
| Bought held-out historical pairs at price 0.02 | 0/238 | 0/238 |

The nominal intervals overcovered the observed first returns and undercovered the continuation utility difference on these families. Conditioning moved gap RMSE by less than 0.00003 in either direction. Retrospective gross labelled utility change of always purchasing relative to the calibrated prior was 0.00000 FULL and +0.00870 ADD, prior-ranked orientation, before charging for the pair. Historical allocation and continuation define these diagnostics. The fitted production model also bought zero of the 192 historical root-selected top-two pairs, where its maximum predicted gains were 0.000381 FULL and 0.003445 ADD. Fresh evidence credit from these exercises is zero.

## Runtime and verification

Import PAIR_ARMS, Model, Controller and choose_pair from pair102. Model(read(PAIR_MODEL102.json)) compiles the frozen artifact once. For each paid root instantiate Controller(model, checkpoint_seed, arm). Its callback receives native snapshots and returns a dict with either move or actions. Its events list is JSON serializable. The initial record includes bought, pair and, for calibrated pairs, prior, m, mO, t, s2, v, post_variance and gain. The k2 record includes observation, posterior and move. A bypass records its reason. choose_pair returns a tuple of at most two safe, unresolved actions ordered by descending fixed NN prior and ascending action ID.

pair_features(initial, seed, pair) supplies the ordered 48-vector. Model.predict(x, mode) returns the scalar gap m, two-observation mean mO, predictive factor t, total variance v, mean-shift variance s2, conditional post_variance and Gaussian gain. Model.condition(x, [O_b,O_r], mode) returns the posterior gap. The modes are FULL and ADD. The native adapter verifies all receipt and call-accounting semantics on real transactions. The callback checks requested order, root identity, visit action, zero-to-one edge, bounded root_return and its exact first stored sum.

Python 3.12.13 and NumPy 2.5.5 on cosmosapjw ran the following commands with exit codes 0, 0 and 0, respectively. Run them from the directory containing pair102.py. CAL_DIR below holds replay logs and per-family scores.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PAIR102_DIR="$PWD"
PYTHON=/home/cosmosapjw/quantum/research/quartz_kinetic33_env_20261126/bin/python
CAL_DIR=/home/cosmosapjw/quantum/research/quartz_origin102_information_run_20261201/calibration
"$PYTHON" pair102.py fit
"$PYTHON" pair102.py verify
"$PYTHON" "$CAL_DIR/verify_gate102.py" > "$CAL_DIR/GATE102.json"
```

PAIR_FIT102 retains fold membership, fold diagnostics, family-weighted calibration, source digests and the final fit condition. FAMILY_OOF102 in the run directory contains the 115 individual historical family reports. PAIR_VERIFY102 retains the real-row/direct and mpmath comparisons, exact ties, reference example, negative receipt tests and a constructed k2 envelope replaying recorded first returns. The separate GATE102 fixture exercises positive-value purchases through both KG callbacks. A controlled gain one float below 0.02 or exactly equal stops, and the next float above purchases. All fit and replay checks made zero evaluator calls.

| Artifact | SHA-256 |
|---|---|
| pair102.py | cf880e2827a80e9fd93cf199c127e13672b81b507adc9edd6693caa3b7f1ee6e |
| PAIR_MODEL102.json | 1e213d3fbee8ae37303c29fbabbc8bdb76b13990a748420e0f520772530dec18 |
| PAIR_FIT102.json | 2dd882e2d9384b1d6f35035d6e80b97cd79c93303fbe8a38af10ed3179d194b5 |
| PAIR_VERIFY102.json | 67c2e141014c548d6ad5377c6efcffb5b025cf81bf46b3ded73fc19dac458413 |
| FAMILY_OOF102.json | 641fad95f72e05520a762bd0fb51632a808bd113d27f200379e1f0a1e9de13e4 |
| GATE102.json | 5a68c908029631672eac375f90d9f6f67ce7144ec1c79ce7cdfd140376043a42 |
| Historical paired roots | 6a709e3d19a4e45d47712e39d9f50aa3215380197778fa60610ca1e73ea8949a |

Skill context used for this worker was PhysMath Research Loop 1.3.0, SKILL.md, CODING_LOOP.md C05/C06, POLICY_INTEGRATION.md and SUBAGENT_MODE.md. Verification concerns the calibration implementation and historical/constructed callbacks. Prospective game utility and native integration have their own evidence.
