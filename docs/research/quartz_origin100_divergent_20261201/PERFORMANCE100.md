# C08 measured performance

Observed exit0:114 serial randomized paired queries on19 audited states (12Rapfi,7generic),57pairs,5100physical evaluator calls. Both paths used the same frozen current100 binary and delta1; every pair preserved chosen move, root/pair statistics and physical calls. Three repetitions perstate. No games or strength evidence added.

|Measured total over57queries/path|FULL99|LEAN100|Relative change|
|---|---:|---:|---:|
|total_cpu_ns|13.422955|13.225394|-1.472%|
|native_cpu_ns|0.590714|0.530905|-10.125%|
|python_cpu_ns|1.058978|0.906710|-14.379%|
|external_cpu_ns|11.773264|11.787779|+0.123%|
|response_bytes|3625263.000000|3284615.000000|-9.397%|

CPU rows above are seconds, response row is bytes. Mixed-lane totals are descriptive; expensive GNU evaluator calls dominate totalCPU.

For11active Rapfi states, state-cluster median nativeCPU delta is-0.462245ms with conditional95% interval[-0.685072, -0.112437]. TotalCPU median delta is-0.618642ms with interval[-1.102067, 0.066615], which includes zero. Median response reduction is7839bytes peractivequery.

The primitive eliminates two full snapshots and full-edge validation scans in compact mode; fullaudit remains available. Per-state generic CPU results vary and only one state/lane was timed. Host load was about23–25 and the machine was not reserved. There is direct evidence of lower native bookkeeping/serialization cost in the tested Rapfi states, but no universal end-to-end speed claim.

NN observed concurrent arena CPUms/game: {"B32": 278.9703196111111, "COMPACT_GEOM": 5.692231638888889, "PAID_PRIOR": 8.277221527777778, "PC_ADD": 8.558525444444443, "PC_JOINT": 10.121221944444445, "SAFE_PRIOR0": 8.239170055555556}. Zero additional same-history NN calls does not mean zero controller cost; the new heads are slower than compact GEOM here.

MathHarness cost ledger updated once with this exact timing evidence. Mutation/proposal bank and fitted models are unchanged at this stage; no replayed state receives additional game-strength credit. C07 formula/prices remain fixed.

Raw and source locks: TIMING_PLAN100.json,TIMING_FREEZE100.json,TIMING100.json. Multigame posthoc same-path arena timing is in MULTITIMING100.json and is separate from this randomized serial trial.
