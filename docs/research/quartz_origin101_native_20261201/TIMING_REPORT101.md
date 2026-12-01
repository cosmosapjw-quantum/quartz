# C08 serial cost measurement

Executed2,688queries over112fixed(seed,history)contexts,3heads,4runtimepaths,2repetitions;2,568physicalNNcalls in the measured queries. Warmup/model-start records are separate. All matched move/cap/visits/calls/path/cache signatures agreed. No fresh games were added and no neural coefficients changed.

The historical-active stratum has76contexts grouped into9canonical families. CPU is Pythonprocess plusnativechildprocess time, includingNNcallbacks. Descriptive means are perquery; paired ratios/BB intervals useequal-familymeans. This is a fixed-workload engineering measurement, not a population or whole-game speed theorem.

| Head | Python mean CPU ms | Native lazy mean CPU ms | Native/Python paired ratio | 95% family BB ratio interval | Lazy/full paired ratio |
|---|---:|---:|---:|---|---:|
| PAID_PRIOR | 8.006285 | 5.341303 | 0.667421 | [0.649819, 0.686644] | 0.992661 |
| PC_ADD | 8.226000 | 5.409860 | 0.656598 | [0.641171, 0.670820] | 1.001104 |
| PC_JOINT | 8.241737 | 5.374283 | 0.650869 | [0.635991, 0.665542] | 1.000964 |

Thus the combined native compilation/integration path reduced measured historical-active CPU by about33–35%. The historical-active incremental lazy-versus-full ratio intervals include1for allthreeheads: quadratic operation elimination alone did not yield a separately resolved end-to-end CPU benefit in this workload. The earlier82–87% arithmetic count reduction must not be presented as CPU reduction.

Fresh early/mid/proof strata, forced-Python selector controls, wirebytes, fallback/candidate/quadratic counts andcold/warmrecords remain in TIMING101.json andthehashedrawdata. Proofroots are reportedseparately ratherthanused toinflateactive-readout speedclaims.

Independent review identified full-versus-compact path-field extraction before the measurement. timing_adapter101.py normalizes only the already-returned reference receipt after its measuredCPU/wallvalues arefixed. The frozen timing source/plan andallsearch semantics remainedunchanged. The adapteranditsactualcap1/proofselftest areexplicitlyhashed in the output. The initial adapterselftest's cap0 expectation forproofbypass wascorrected tovisits0; actualcap4andfailedlogarepreserved.

MathHarness measured_cost101 records this result withzero independentstrengthobservations. Payoff/gene updates were not repeated.

Fresh-early screening effects are workload-specific: PAID_PRIOR and PC_ADD lazy/full ratio intervals are below1 (point ratios0.98929and0.95782), whereas PC_JOINT includes1. This does not support a uniform screening speedup across heads/strata. See the exact ratios/intervals in TIMING101.json.
