# Origin89 final report

Parent 9b61f065f8ffa713c4fd7fcc3e19b7f1108d94f6. R01-R10 and C01-C10 executed with C07R auxiliary publication. Native GEOM early stages implemented on actual resident path; stage4 exact Python KX5 fallback, numerical guard fallback. No main merge.

Actual completed calls NN 591,754, Rapfi NNUE 1,397,306; sum 1,989,060, distinct evaluator regimes. Games 6,784. Excludes synthetic evaluator and offline replay computations.

Cumulative development data 1153 roots, 303 families, 92973 native labels; 622 compatible roots and 3899 unique action labels. 94 native parents +6 descendants, 117 arms. Fresh129 eligible roots,516 actual stage views,15093 native searches,2326 forced terminal continuations. 10 rescue parents+3 grammar mutations, actual historical stage roots287 and fresh TRAIN50/CAL19. CAL selects existing GEOM.

Theory: posterior mean-only projection, conditional argmax and sign margin stability; real arithmetic equality distinct from floating-point. 133 exact margin cases and600 sign cases pass, Wolfram identity checks true. Empirical near-tie guard 1e-10 is not rigorous full-system error bound. Same state/action induction preserves actual deterministic trajectories.

Standalone kernel: 1148 retained and516 fresh actual snapshots,1248 early decisions exact,416 stage4 fallbacks by design. Historical max gain abs error6.94e-18. 100000 calls over400 actual input snapshots, zero counted heap alloc/realloc,1678ns/call. Actual live18 retained and3 fresh pairs,44 total NN. Synthetic uniform and sparse fallback parity. Whole engine allocations not measured. Release121 warnings; full Rust suite not run.

| arm | score | own NN/game | own NN/move | CPU ms/game |
|---|---:|---:|---:|---:|
| ADD | 0.898438 | 0.919271 | 0.307224 | 4.681094 |
| C0 | 0.885417 | 5.859375 | 1.588983 | 19.161639 |
| CAT | 0.898438 | 0.919271 | 0.307224 | 4.817354 |
| CHOSEN | 0.898438 | 0.919271 | 0.307224 | 5.406859 |
| DOWN | 0.898438 | 0.940104 | 0.314186 | 5.091281 |
| EVOLVED89 | 0.898438 | 0.919271 | 0.307224 | 4.652648 |
| FEP | 0.898438 | 0.919271 | 0.307224 | 4.938888 |
| FULL_G | 0.908854 | 1.463542 | 0.497345 | 6.929965 |
| GAUSS | 0.898438 | 1.205729 | 0.400519 | 5.799451 |
| GEOM | 0.898438 | 0.919271 | 0.307224 | 4.537123 |
| JOINT | 0.898438 | 0.919271 | 0.307224 | 4.781187 |
| KX5 | 0.906250 | 4.348958 | 1.473963 | 15.463710 |
| M89_5 | 0.880208 | 10.606771 | 2.795470 | 33.670755 |
| NATIVE_GEOM | 0.898438 | 0.919271 | 0.307224 | 3.427446 |
| U8 | 0.830729 | 12.817708 | 3.055245 | 39.319487 |
| VX2 | 0.908854 | 4.335938 | 1.478686 | 15.488975 |

Actual384 paired episodes; all full native/Python trajectories, payoff, own physical calls and every move cache/edge/prefix receipt exact. 353 native decision stages, no fallback in arena, 327 stop0 and13 stop1 roots. Gain max error3.47e-18. Native vs Python CPU saving 24.4577% and wall 24.5785%, CPU bootstrap [19.0348,30.8225]%. Native vs KX5 own NN/move 79.1566% and CPU 77.8356% saving; score difference -.78125pp, CI[-2.60417,+.78125]pp. Per-move saving interval[78.2181,79.94595]%. Zero-discord native/Python is a scoped equivalence observation, not general population certainty. Conditional independent exchangeable family zero-event bound64 gives 4.5730% (not formal P2).

Root TEST GEOM net .0415 vs KX5 .0075, same payoff all60; U8 sensitivity -.0216667 vs -.0168333. NEXT and FULL have0 payoff gain and2/4 positive priced opportunities out of60, oracle gains .001333/.002833. CAT/JOINT/ADD/FEP and evolved do not trigger rescue in arena. FULL_G 56 actual overrides, score +1.04167pp vs GEOM,4 outcome improvements,562 vs353 own NN, primary root utility .0326667 and worse U8 sensitivity. Not selected by CAL, no promotion. Compare actual policy occupancy next.

| Rapfi arm | score | own NNUE/move | own NNUE/game | CPU ms/game |
|---|---:|---:|---:|---:|
| ADAPT | 0.468750 | 43.834008 | 676.687500 | 200.853471 |
| HEDGE | 0.468750 | 55.011985 | 824.750000 | 240.781857 |
| Q64 | 0.476562 | 40.018283 | 564.320312 | 161.826302 |
| Q80 | 0.460938 | 52.323958 | 784.859375 | 213.363590 |
| Q96 | 0.484375 | 62.650000 | 929.960938 | 256.421055 |

Frozen 64-family Rapfi confirmatory panel128 episodes per arm. Q64 saving 36.1241%, score difference -.78125pp, paired interval[-5.8594,+4.2969]pp and saving[32.3333,38.6434]%; score NI unresolved. ADAPT 30.0335% saving, -1.5625pp score, intervals[-6.25,+3.5156]pp and[25.4877,33.6773]%. ADAPT cap64 1364 and cap96 128 actual evaluated roots. Neither promoted.

Both independent audits exit0, 5864 NN decisions and4154 callbacks, zero fresh/historical compatible canonical overlap. Rapfi 8077 proof receipts,15025 votes/wave receipts,160092 waves,2714547 edges. Original A1 P2 unresolved. No native subagent/GPU/full Rust suite/original archive selftest. Stage4 live fallback not exercised in actual arena, explicit existing Python path; synthetic ambiguity branch exercised. No complete engine heap claim.

See DRIFT89.md and NEXT89.md.
