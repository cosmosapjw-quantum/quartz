# Origin157 Korean report: independent mathematical/scope review

Reviewer: theory_attachment. Local analysis only; no remote mutation or new
scientific execution. Publication/integration/restore placeholders are excluded.

Reviewed draft: `outputs/Quartz_Origin157_Research_Report_20261206.md`, SHA-256
`d83af47d9459131727d0edd58c44e4427886793ef18032774f1e5b9581b7eb4c`.
Checked source: `work157/shadow157.py`, `ALLOCATION157.md`, `STREAM157.md`, and
the J1--J10 theory memo. Actual aggregate source:
`review157/ANALYSIS157.json` SHA-256
`cce31509ac12945e408426028a769d3c994dff40e8298d61d2e4f8d67fe4fb75`;
stream summary SHA-256
`991611e88d08e5ff99ec4457474221c001215e7aff90130893753620bd553e6d`.

## Required mathematical clarifications

1. Section 4.1 introduces lambda in rho without defining its actual objective.
   State that both runs minimize the masked CE plus the same
   lambda ||Theta||_F^2/2, lambda >= 0, using eta_t >= 0. Actual shadow lambda is
   zero. Define D_t=||Theta_t-Phi_t||_F and augment h_i with the bias coordinate.
   Targets are nonnegative and supported on each common, nonempty legal mask.
   H_t changes only through the predetermined batch rows, never through hidden
   training. The primary full-network fit is explicitly outside this theorem,
   as the report already correctly says.

2. The actual float64 shadow normalizes rows but does not assume that floating
   row masses become exactly equal. `shadow157._full_shadow` adds
   eta_t / B_t sum_i |m_i^Q-m_i^P| ||h_i|| to its recurrence and carries this term
   in the cumulative envelope. Include this implementation fact. The reported
   1.0408340855860843e-17 is the maximum excess over the *nominal* bound; the
   implementation checks the mass-corrected bound with an explicit floating
   tolerance. No outward numerical certificate exists. The draft already keeps
   this as a finite floating check, which is correct.

3. Section 4.3 must state the direction and domain assumptions in the report,
   rather than only saying they were stated elsewhere: f is L-smooth,
   g=grad f(theta), alpha >= 0, r >= 0, gamma > 0,
   a=g^T M^{-1}g>0 for M positive definite, and g^T d <= -gamma a.
   These give the displayed descent bound directly from the descent lemma.

4. Section 4.2 needs the support/degeneracy boundary of the allocation formula.
   Require p_i>0 whenever w_i g_i is nonzero. On the nonempty active set the
   scalar solution has kappa >= 0, and zero components may have p_i*=0. If all
   weighted gradients vanish, J=0 for every distribution and the displayed
   square-root formula is not used (the implementation chooses uniform).
   The operational exploration mixture remains strictly positive and is not
   claimed optimal. These changes do not require new code or experiments.

## Required scope/interpretation clarifications

5. Add the actual frozen-head M/F test CE result next to the J3 discussion:
   six-family CE gain is -0.0011517824253319746 nats/root. Thus this consumer
   became slightly worse on that finite panel. The 267/368 direct-argmax margin
   checks establish stability under the stated bound, not prediction improvement.
   Do not attribute the difference from primary full-network results solely to
   hidden adaptation: precision, normalization and the trained parameter set
   also differ.

6. Section 8's policy-value identity is algebraically correct for the same
   finite MDP with bounded rewards and 0<=gamma<1. Q_new must be the exact
   action-value function of the new policy under the same transition/reward
   model. A game application requires a fixed opponent/environment policy (or
   an explicit enlarged model); noisy native neural/MCTS estimates cannot be
   substituted and called an exact identity. Explicitly mark regularized MCTS,
   thermodynamic/KL and need-times-gain entries as theoretical correspondences
   or candidates where no new consumer was implemented. This is mathematical
   decision theory inspired by those sources, not a tested neural mechanism or
   a physical temperature identification.

7. The retained-156 limitation in section 6 is correctly stated for games.
   Extend it to native-generated Go teacher/reference targets: the reported
   learning comparisons remain conditional on that binary's rules. A successful
   source repair and focused replay do not retrospectively certify all original
   Go targets or games under the repaired kernel.

8. Preserve the stream timing boundary from STREAM157.md in the main report:
   this is one later measured phase against the earlier source-bound one-shot
   phase, not a simultaneous randomized repeated benchmark. State that limit
   once near the 54.821236% observation; exact trajectory equality supplies no
   additional independent learning or strength evidence.

## Cross-checks with no required correction

- J3 convexity/spectral recurrence and direct argmax margin are valid under the
  explicit fixed-feature assumptions. The full-network/MCTS exclusion is sound.
- The R01--R10 table distinguishes implemented consumers from J5/J7/J10 reserve
  constructions and does not claim general literature novelty. R6's measured
  horizon selector is correctly described as separate from the robust Bellman
  derivation; it should remain so.
- All displayed main aggregate loss/cost values match ANALYSIS157.json to the
  reported precision: +0.196294% M/F, +0.020886% Q/PC, -7.753832% PC/P CPU,
  -14.977873% Q/PC CPU, +3.491280% selected CPU binding, -5.633843% selected
  fixed-logical binding, -0.003152611 sampled CE, -0.001337048 coreset CE.
- Internal finite completion intervals match the report and are explicitly not
  confidence intervals. Alias exclusions are retained. External counts match:
  76 starts, 75 losses, 1 unknown; cost classes 2/65/8/1.
- STREAM157 reports macro CPU saving 0.5482123553214885, all 23 phase ratios
  below one, 1,104 exact frames, and unchanged head bytes. Multiplying the
  recorded same-lane ratios gives stream/uniform CPU range
  [1.8617936370850823,4.261947006173445], matching the report.
- The report does not promote preserved-156 results to repaired-binary results,
  erase negative outcomes, turn unknowns into draws, or claim formal proof-kernel
  verification. No new broad test campaign is needed to address this review.
