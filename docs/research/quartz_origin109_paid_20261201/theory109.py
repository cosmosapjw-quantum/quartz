from checkpoint109 import *
import random,gzip,math,collections
import paid109 as p
def md(name,text):
    f=D/name;f.write_text(text.strip()+"\n");return f
def run():
    old=read(P108/"MATHHARNESS108.json")
    hist=read(P108/"DEVLOCK108_hex7_mohex.json")
    assert sha(hist["file"])==hist["sha256"]
    source={"base":BASE,"tree":git("rev-parse",BASE+"^{tree}"),"old_weights_sha":sha(P108/"MATHHARNESS108.json"),"old_dev_sha":hist["sha256"],"old_dev_path":hist["file"],"original_blobs":{}}
    for spec,h in read(P108/"SOURCE108.json")["original_blobs"].items():
        b=subprocess.check_output(["git","show",spec],cwd=ROOT);assert hashlib.sha256(b).hexdigest()==h;source["original_blobs"][spec]=h
    write(D/"SOURCE109.json",source)
    bank=old["bank"];fm={"global":"MEAN","qsign":"INFO_PAIR","vote":"GUARD_REUSE","gap":"FISH","joint":"INTERACTION","legal":"CORE","entropy":"ENTROPIC"};rm={"mean":"MEAN","lcb":"DIAG_LCB","ce":"ENTROPIC"}
    prev=old["ctg108_development"]["hex7_mohex"]["masses"]
    cs=[]
    for f in p.FEATURES:
      for risk in rm:
       for sh in (4,8):
        key=f"{f}:{risk}:{sh}"
        factor=sum(v for k,v in prev.items() if k.endswith(":"+str(sh))) or 1.
        cs.append(dict(key=key,feature=f,risk=risk,shrink=sh,prior=bank[fm[f]]*bank[rm[risk]]*factor))
    total=sum(x["prior"] for x in cs)
    masses={c["key"]:len(cs)*c["prior"]/total for c in cs}
    old["paid109_proposal"]=dict(masses=masses,evidence_ids=[],mapping=dict(features=fm,risk=rm),scope="proposal distribution; inherited global bank unchanged; Origin108 already incorporated")
    write(D/"MATHHARNESS109.json",old)
    f=md("R01_CONTRACT.md",'''# R01: original-mission contract
Source: exact Origin108 HEAD and tree recorded in SOURCE109. User's original P1 and P2 are protected. Hex7 MoHex source lane, fixed evaluator/opponent/seed, same effective visit cap and retention. Compare fixed SEQ, SKIP, adaptive PAID; physical calls (own and total), payoff, latency, per-move. P2 is not this external-evaluator lane. Bounded new panel: eight independent dev opening families, two roles per family; four arena families, two roles per arm + mirror. Four representative and four pre-outcome uncertain-enriched dev families. No modification to main/production. All terminal outcomes used only after freeze. Prior worktree and unique historical backups remain. Native subagents unavailable; serial fallback.
''')
    commit("R01","Lock original objective and Origin108; eight dev and four arena families",[D/"checkpoint109.py",D/"theory109.py",D/"SOURCE109.json",f])
    f=md("R02_LITERATURE.md",'''# R02: literature and reuse
Russell & Wefald (1991), Principles of metareasoning, DOI 10.1016/0004-3702(91)90015-C: utility of computation through external action, not simulation reward. Hay et al. (2012) https://arxiv.org/abs/1207.5879, sections 2,6: Bayesian selection problems; MCTS root VOI with interior UCT; stationarity limitation. Russo & Van Roy (2018) https://doi.org/10.1287/opre.2017.1663: information ratio for cumulative regret, not a direct simple-regret guarantee for nonstationary MCTS. Shperberg et al. (2017) https://proceedings.mlr.press/r15/shperberg17a.html: batch VOI computational hardness, approximated node selection. Friston et al. (2015) https://doi.org/10.1080/17588928.2015.1020053: epistemic/extrinsic decomposition; use decision-relevant epistemic value, not literal FEP. No theorem of these papers is transferred without extra hypotheses. Origin108 data: eight Hex7 fixed-tail labels; action changed twice; 0 total payoff change, -23 local and +196 tail calls for SKIP relative to SEQ. Prospective CTG loses to SKIP by 51 calls despite equal paired payoff. Reuse historical readout/guard and fixed continuation; never treat previous whole-policy outcomes as local labels.
''')
    commit("R02","Ground rational metareasoning, information ratio, FEP and locked historical labels",[f])
    f=md("R03_ASSUMPTIONS.md",'''# R03: exact scope and conventions
U=Y-lambda*C_own; Y in [-1,1], lambda=.01 score/call (price sensitivity separate), C_own physical evaluator calls. Opponent and suffix policy fixed; same role, root and seed. This is not a zero-sum utility once compute costs enter, and no minimax guarantee follows against a changed opponent. For both arms, paid root MCTS counts n_i and sums w_i are already acquired, |w_i|<=n_i. Readout forces two backups per root arm with increments in [-1,1], delta in [0,1]. Original SEQ includes a guard at gd=1; a certificate at gd!=delta is not a certificate of the discounted readout. Preserve legacy guard first, then exact discount-specific certificate on remaining roots. For root-only choice, if histories coincide and continuation is deterministic under the frozen seed, payoff/tail identity follows. Otherwise reuse forbidden. Finite empirical atoms model conditional quantities, not posterior truths.
''')
    commit("R03","Separate original guard, discounted completion, fixed continuation and units",[f])
    rng=random.Random(20261201109);remaining=cs.copy();selected=[]
    while remaining and len(selected)<32:
        a=rng.choices(remaining,weights=[masses[x["key"]] for x in remaining],k=1)[0];remaining.remove(a);selected.append(a)
    for k in ("global:mean:8","legal:lcb:8","joint:mean:4"):
        if k not in {x["key"] for x in selected}:selected.append(next(x for x in cs if x["key"]==k))
    write(D/"MUTATIONS109.json",dict(seed=20261201109,universe=cs,selected=selected,weights=masses))
    f=md("R04_CONSTRUCTIONS.md",'''# R04: concrete mutations
Seven paid state features: global, sign of rival-incumbent mean difference, visit concentration n_b>=2n_r, incumbent mean gap>=.25, joint sign/concentration, legal candidate count<=16, binary pair-visit entropy>=.5 nats. Three scores: conditional mean, full atom variance LCB, entropic certainty equivalent. Two shrink strengths. Sample 32 distinct candidates with actual MathHarness proposal weights and add declared anchors. Joint sign/concentration is an IIT-inspired interaction test (NOT Phi or integrated consciousness); assess out-of-family Brier/net vs individual features. FEP-inspired distinction between decision-relevant epistemic benefit and pragmatic terminal utility. A zero-call exact certificate is not a learned heuristic. Sequential completion is reused only when purchased; native root snapshot, not a second search. Old failed information-heavy candidates re-enter as cheap features, not expensive compulsory observations.
''')
    commit("R04","Weighted mutations from inherited operator bank; concrete paid-state features",[f,D/"MUTATIONS109.json"])
    f=md("R05_THEORY.md",'''# R05: constructive propositions
(1) For paid pair stats (n,w), two future increments x,y in [-1,1], full readout q=(delta*w+x+y)/(delta*n+2) lies in [(delta*w-2)/(delta*n+2),(delta*w+2)/(delta*n+2)]. The denominator is positive. For the incumbent b, L_b>=U_r certifies b under ties-to-b; L_r>U_b certifies r. In finite precision, use stored-sum endpoints (w-1)-1, (w+1)+1 and identical retained102 arithmetic. Sequential early decision from enclosing mid-interval equals full choice. Legacy guard precedes this check. If exact cert gives r, return r with no evaluations: same chosen move as SEQ, no worse own local call cost, same tail conditional on deterministic continuation.
(2) Let X=U_SEQ-U_SKIP. Let J=1 if moves differ, c=C_SEQ,local-C_SKIP,local>=0; H=Y_SEQ-Y_SKIP-lambda*(C_SEQ,tail-C_SKIP,tail). Then X=-lambda*c+J*H under identical-action tail identity. E[X|z]=-lambda E[c|z]+P(J=1|z) E[H|J=1,z]. Unlike flip probability alone this separates probability and payoff/tail direction. Buy iff this conditional net is positive under risk neutrality. A same-action sample supplies local cost but zero H. Signed outcomes matter.
(3) For finite information cell z, let m(z)=E[X|z]. A controller that can see z at zero incremental cost achieves gain E[m_+] against fixed SKIP, while fixed SEQ achieves E[m]. The improvement over the better fixed policy is E[m_+]-max(0,E[m])=min(E[m_+],E[(-m)_+])>=0, by m=m_+-(-m)_+. Strict iff both signs occur on positive mass. If a learned estimate mhat is used, excess regret vs oracle is E[|m| 1(sign differs)]<=E|m-mhat|. Feature acquisition and controller overhead must be charged in their own units; no guaranteed improvement for a fitted gate.
(4) For a calibrated belief over latent theta, optional signal S, bounded action utility in [l,u], optimal posterior action, and no state change from observation itself: VOI=E[max_a E(U_a|S)]-max_a E U_a>=0 (Jensen). Each utility expectation changes by <=(u-l) TV(p(theta|S),p(theta)); hence VOI<=(u-l) sqrt(I(theta;S)/2) using Pinsker and Jensen, in nats. This is an upper bound on information value, NOT a claim that higher entropy implies positive net computation or that MCTS samples are calibrated. We do not buy information solely to maximize mutual information.
(5) Thermodynamic analogy with actual finite optimization: maximize sum w_i s_i - T KL(w||w0) on simplex. Differentiation with Lagrange multiplier gives w_i=w0_i exp(s_i/T)/Z; strict concavity on positive prior yields unique maximizer. Use bounded family-level evidence credit for proposal distribution, not probability of true optimal operator. Entropic certainty equivalent -T log E exp(-X/T)<=E X by Jensen; full joint atoms preserve covariance; risk attitude fixed for test, not physical free energy.
(6) For two paid features V,Q and flip J, I(J;V,Q)-I(J;V)=I(J;Q|V)>=0 by KL nonnegativity. The joint feature can retain conditional decision signal absent in V alone; whether out-of-family estimation improves utility must be tested. This is not IIT Phi. P3 human-GM signatures remain an offline hypothesis, not a training target.
''')
    commit("R05","Prove bounded completion, hurdle VOC, oracle gain, information bound and Gibbs update",[f,D/"paid109.py"])
    f=md("R06_REVIEW.md",'''# R06: adversarial checks
Counterexample to flip-only control: if J=1 but H<0 on every root, always buy loses both payoff/tail and local cost. Counterexample to local call savings: Origin108 has action-changing Hex labels with +108 and +88 own tail calls under SKIP, vs 4 local saved. A no-flip certificate is NOT a statement that different actions have equal tail costs; only same chosen move plus same deterministic continuation gives equality. No claim of calibrated posterior, minimax gain, universal pruning, literal IIT or FEP. Existing legacy guard can differ from discounted completion, so do not overwrite its semantics. Certificate tie convention asymmetric; native and Python reference must agree. Pin feature/price/shrink and compare both fixed arms; enriched panels cannot estimate natural occupancy. CAS checked interval inequalities (Wolfram FullSimplify returned True,True); exact rational enumeration independent of floating native arithmetic. No native independent subagent; separate arithmetic oracle, later native/raw replay.
''')
    commit("R06","Adversarial counterexamples, tie and guard audit; no theorem extrapolation",[f])
    # Check actual executed exact enumeration, not a statement of intent.
    subprocess.run([sys.executable,str(D/"theory_check109.py")],cwd=ROOT,check=True,stdout=(D/"THEORY_CHECK109.json").open("w"))
    f=md("R07_COMPUTE.md",'''# R07
The exact Fraction enumeration checks n,k=0..4; all integer stored sums w,v within visit bounds; delta in {0,1/2,1}; two-backup sums a,b=-2..2; certificates and exact completion choice. Separate 7^4 four-cell utility vectors test the oracle-dominance identity. Results in THEORY_CHECK109.json. These are finite checks of stated domains, not proof of calibration or speed. Wolfram independently checked the one-arm enclosure symbolically over reals.
''')
    commit("R07","Actual exact rational enclosure and oracle dominance enumeration",[f,D/"theory_check109.py",D/"THEORY_CHECK109.json"])
    rows=[p.extract(json.loads(l)) for l in gzip.open(hist["file"],"rt")];rows=[r for r in rows if r is not None]
    assert len(rows)==8
    old_metrics=dict(n=len(rows),changed=sum(r["changed"] for r in rows),certified=sum(r["certificate"] is not None for r in rows),benefits=[p.benefit(r) for r in rows],seq=sum(p.benefit(r) for r in rows)/len(rows),oracle=sum(max(0,p.benefit(r)) for r in rows)/len(rows))
    write(D/"HISTORICAL109.json",dict(source=hist["sha256"],rows=rows,metrics=old_metrics))
    f=md("R08_DECISION.md",'''# R08
Historical fixed-tail data re-extracted from locked Origin108 bytes. Two action changes, payoff/tail values examined jointly; finite samples supply a motivation, not calibrated evidence. Retain exact completion and joint hurdle; reject unconditional information purchase as default. Candidate gate must show nested family-out utility gain over BOTH fixed arms, not just SEQ, with at least two family improvements versus each. If no candidate qualifies, evaluate certificate-only/SKIP fallback; no adaptive promotion. Keep both fixed comparators and price sensitivity. Historical labels are training, not new strength observations or duplicated weight credit.
''')
    commit("R08","Actual historical extraction and bounded decision on adaptive discriminator",[f,D/"HISTORICAL109.json"])
    f=md("R09_EXEC.md",'''# R09
Runtime interface: optional paid109 {feature,buy_mask} in the research-only native generic request. After paid MCTS prefix and original rival selection, obtain n,w from resident root snapshot; apply original guard, exact full readout certificate, else lookup one of four cells in precomputed mask. If buy, invoke unchanged resident_pair102 early completion; otherwise return exact action or incumbent. No second root search at runtime. Telemetry records feature/cell/mask, reason, certificate, old stats, selected action, extra evaluator calls and controller nanoseconds. Fit Python atom distribution; no runtime training or oracle access. Baseline normal request unchanged; test old binary negative and new binary cross-check on actual evaluator. We report research binary, not production readiness.
''')
    commit("R09","Map theorem to native one-request paid-root control and reference model",[f])
    f=md("R10_HANDOFF.md",'''# R10
Theory complete within finite fixed-continuation scope. Native experimental implementation was prepared/compiled while algebra was being documented; stage receipts will record only actual later implementation verification. Next C1-C10: freeze source and fresh openings, verify exact historical inputs and old/new binary behavior, acquire paired labels from pre-decision exposure, train nested family-held-out candidates, freeze candidate before games, run paired full games, audit calls/legal histories/timing and publish. P2 legacy anchor, NN strength and P3 remain open. No artificial weight updates without new independent evidence; each stage stores current actual proposal and evidence IDs.
''')
    commit("R10","Close theory, retain scoped proof and concrete coding handoff",[f])
if __name__=="__main__":run()
