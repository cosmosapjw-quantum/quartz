# Origin94 Rapfi early-probe source mapping — R2

Scope: read-only source mapping and design. No source changes, build, fit, games or publication executed by this subtask. Parent authorizes the subsequent C5 slice only after R10.

## Skill context used

PhysMath Research Loop 1.3.0, `c43/physmath-research-loop/SKILL.md`, R2 of `references/THEORY_LOOP.md`, `references/SUBAGENT_MODE.md`, `references/POLICY_INTEGRATION.md`. Original goal is same-evaluator terminal-play quality per actual own NNUE cost; CPU is separate. Preserve no hidden budget, one bounded production/verification pass, no recursive review, root-only publication.

## Read identity

Base final Origin93 `b88f087ec5c432013ddb5bfbf316dea31a96ed14`; new branch `research/quartz-origin94-frg-20261130`.

| File | SHA256 | Read scope |
|---|---|---|
| src/mcts_server/rapfi_k36.rs | 1198e051d4aa374dee7a15e45880591c8c11955f08207613321505d03af122d2 | Complete172lines via two overlapping source reads |
| docs/research/quartz_origin93_retain_20261130/rapfi93.py | 13e5bff0d4d2d36ac9354fe47a5ea9437de7cd655215de778f2dbe5e3be56cc1 | Complete158lines |
| docs/research/quartz_origin93_retain_20261130/rapfi_live93.py | 94e0298c7d55660fcd9cd97a55ec4309b16cf5d136e3a156da13697aeeb1922a | Complete19lines |
| docs/research/quartz_origin93_retain_20261130/rapfi_protocol93.py | ae975d323a22f27f7da861a3690cceaaa12635a1cbddfb900529fbefcd6f4edc | Complete11lines |
| docs/research/quartz_origin88_rescue_20261129/rapfi88.py | a4acbbf58481baee71c1b05a8a94dd80d1d1449c6cc3cd978fdcf1bce0cfa191 | Complete source |

## Smallest native change

`Request36` line5: add opt-in `probe94:bool` with serde default. Guard beside lines12–19 requires locked K48, budget88, initial cap64, no horizon table, no post93. Existing requests remain byte-for-byte same branch decisions.

At lines64–73 the first actual resident probe exists once `n>=32 || nn>=32`; actual visits can be32–39, so the receipt must say **first probe**, not exact32. Emit a `rapfi94_prefix` with history, seed, current snapshot, prefix anchor, bounds, actual visits/calls, vote distance, bin and wave index. Receive a strictly parsed `rapfi94_choice {buy:bool}`. False leaves cap64; true changes cap to96 before the same stop check at lines74–94 and continues the same tree/evaluator/cache. Keep the serialized decision receipt as `probe94` in final output. Zero-evaluation proof gates return without a probe.

This is a choice of remaining horizon64 versus96 at the first probe, not an immediate STOP32 action. The same engine persists; no prefix reset/replay online. Initial cap64 versus fixed96 may affect internal budget arguments before the probe, so exact fixed96 equivalence requires an explicit test, not assumption.

## Data and inference contract

For each fresh natural development family/colour, use the first non-proof actor root reached under Q64 screening up to fixed ply40. Compute probe-low and probe-high from the same root/seed; require equal pre-choice snapshot and physical prefix count. Fixed Q96 actor/B128 opponent continuation after chosen root actions gives paired D=Yhigh-Ylow and F=Cfuturehigh-Cfuturelow. droot=NNhigh-NNlow is included even when both choose the same action. Pair net target is D-lambda*(F+droot), lambda=.002 payoff/own NNUE call.

If final actions match, one continuation can be reused only because fixed downstream policy, seed mapping and fresh-root/cache convention are identical. The pair stores same-action marker, separate root increment and future signed difference; source label law stays separate from small-NN.

Use family-weighted joint Bayesian fit of D and F+droot from first-probe features; predict posterior mean and covariance of net contrast. Compare stop64, always96 and learned mean/risk options. A conservative initial learned gate can require predicted payoff difference>=0 and predicted net>0, with exact frozen model identity before natural ARENA. No local training gain establishes whole-policy benefit.

Keep original post64 Origin93 data as a domain-shift reference only; do not pool its later information law with first-probe labels. Exclude all prior RAPFI_PLAN families from fresh TRAIN/CAL/ARENA and preserve original asset identities.

## Timing repair

Origin93 `post()` line83 surrounds `verify()`, and verification lines77–78 replay proof replacement; therefore reported old CPU includes asymmetric validation cost. Record execution CPU immediately after `s.request()` returns (parent process delta plus engine/bridge deltas), then separately time all receipt/proof validation as `audit_cpu_ns` and `audit_wall_ns`. Apply this convention to both fixed and probe arms, not only new candidates. Runtime proof scan that changes the move remains execution cost. Offline repeated proof replay is audit cost.

## Focused acceptance

1. Before patch, malformed probe94 request is rejected as unknown field (meaningful RED), after patch invalid cap/table/post93 combinations are rejected by explicit new guard.
2. Actual pretrained NNUE fixture: probe-low and probe-high have identical pre-choice witness, 32<=probe visits<=39, no decrease in physical calls, false branch equals fixed64 move/votes/visits/calls. Compare old/new fixed64 and fixed96 on the same actual fixture. Test proof-gated root returns no callback.
3. Check complete native wave accounting against changing cap at recorded wave; recompute terminal payoff and action legality; preserve B128 opponent and same NNUE hash.
4. Before new families, freeze source/binary/plan. Fit TRAIN, choose using CAL, freeze model, run independent complete-game ARENA. Report score, own calls per move and per game, execution versus audit time, buys/exposures and paired family intervals. No original P2/A1 promotion from this exploratory lane.
