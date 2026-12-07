# Origin160 contract (handoff from Origin159)

Date: 2026-12-07 (KST). Parent for Origin160: the published Origin159 FINAL_ATTESTATION head of
`research/quartz-origin159-compact-search-20261207` (see `FINAL_ATTESTATION159.json`), MathHarness
`MATHHARNESS159.json` (SHA in the attestation), 1,131 retained historical contexts.

## Fixed starting facts (evidence in `EVIDENCE159.json`)

1. **Kernel.** The transposed zero-skipping forward is value-identical (1,104/1,104 queries) and is the
   default evaluator for every Origin160 search. Its paired per-iteration CPU ratio to the
   Origin157/158 binary is 0.780 [0.768, 0.793] (C08); it is the one Origin159 change that lowers
   search CPU.
2. **Width.** At equal logical iterations N ∈ {32, 128} students of width 2–16 stay within δ = 0.010
   typed regret of the width-32 student (M1), also at equal steady CPU (M2), and do not lose games at
   N = 32 (M3); see `C07_CHECK.json`, `C09_CHECK.json`. Below N = 32 and without search (direct
   policy) narrower students are worse. Per-iteration CPU does not change with width (paired ratios
   0.98–1.02; the R01 cost model 1 − s_f(1 − h/32) was refuted in C07); model bytes and bind CPU
   scale with width (width 2: 8.5% of the width-32 bytes and 40% of its bind CPU).
3. **Students vs the inherited h = 32 model.** Students trained on 2,048 search-labelled rows per lane
   score above the inherited model in 32-iteration games (width 32: 0.599, width 8: 0.564;
   diagnostic) and have lower typed regret at N = 32 for every width; at N = 128 the difference is
   not distinguishable from zero, and at N = 512 the comparison favours the inherited model, whose own
   search defines the reference (bias stated in C07).
4. **Teacher selection.** The paid path-sensitivity pilot (R07) is exact but uninformative for ReLU
   students (C03: non-smooth unrolled loss); it fell back to α = 0 in 44/46 raw-network cases. The
   calibration-grid selector (C06) is the documented replacement; at width 32 it lowers typed regret
   by 0.0039 [0.0007, 0.0072] at N = 128 (C07), at width 8 its interval includes zero.
5. **Head panels and regime budgets.** The credit-gated refresh loses test CE at equal CPU
   (−0.0033 [−0.0054, −0.0016]) and is not adopted; uniform4 stays the head baseline (C05). The union
   layout is value-identical and helps only where the active fraction is small (chess). The
   regime-typed budget rule held prospectively only at N_k = 128 for the inherited model; at
   N_k ≤ 32, 10–25 of 1,472 queries per cell ended initialization-only (C08).
6. **P2** (Gomoku7 ≥ 30% full-NN evaluation reduction with the original preregistered noninferiority)
   remains unresolved and unpromoted.

## Directions for Origin160 (structural, not tuning)

* **E. Feature-cost reduction at value identity.** After the kernel the forward pass is about 8% of
  iteration CPU (C02 probe) and width does not change iteration CPU (C07), so the cost sits in
  feature encoding and tree/state work. Cache or incrementally update input features across sibling
  expansions; acceptance = identical decisions on a fixed query panel plus paired CPU (C08 design).
* **F. Default width by a size–quality frontier.** Choose per lane the smallest width whose M1/M3
  bounds hold, with a data-size sweep (rows × width) and calibration early stopping so the
  width-32 comparator is not handicapped by overfitting; report bytes, bind CPU and regret together.
* **G. Teacher mixture without local derivatives.** Compare the calibration-grid selector with a
  derivative-free secant/grid selector on the unrolled path (paid, same guard); alternatively smooth
  students (softplus) for which derivatives are informative, judged as a separate model class.
* **H. Low-budget regime.** Narrow students lose at N = 8; test whether a small calibrated prior
  temperature or a width-specific c_puct (selection constant only, interior PUCT otherwise unchanged)
  removes the N = 8 gap without changing N ≥ 32.
* **I. Regime budgets on the deployment machine.** Calibrate c0 from a larger calibration set or a
  higher quantile on the machine that runs the search, or adopt an explicit root-minimum rule that
  completes the root expansion and charges the overshoot to the query; validate prospectively with
  zero initialization-only queries as in C08.

## Unchanged rules

Ordinary interior PUCT; typed units (evaluations, CPU, bytes, strength, learning loss) kept apart;
oracle, unmatched compute and external evaluators as diagnostics; one score per (candidate,
namespace, unit, resource contract); per-stage Git commit, push, bundle, raw manifest; backup cost
typed apart from scientific compute; no stage reported complete without its check.
