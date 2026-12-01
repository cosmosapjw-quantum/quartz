from checkpoint109 import *
import experiment109 as ex,paid109 as p
import collections as C,statistics as st,math,gzip,random
from coding109 import md,runlog
import ARENA_REPAIR109  # apply precisely the BASE-model dispatch repair

def load_arena():
    lock=read(D/"ARENALOCK109.json")
    ex.lockcheck("ARENAFREEZE109.json")
    assert lock["freeze"]==sha(D/"ARENAFREEZE109.json") and sha(lock["file"])==lock["sha256"]
    games=[json.loads(l) for l in gzip.open(lock["file"],"rt")]
    assert len(games)==28 and all(g["terminal"] and not g["censor"] for g in games)
    assert len({(g["job"]["family"],g["arm"],g["actor"]) for g in games})==28
    assert {g["job"]["family"] for g in games}=={j["family"] for j in ex.jobs()[8:]}
    return games

def summarize(gs):
    n=len(gs);own=sum(g["own"] for g in gs);opp=sum(g["opponent"] for g in gs)
    moves=sum(sum(z["side"]==g["actor"] for z in g["rows"]) for g in gs)
    pm=[z for g in gs for z in g["rows"] if z["side"]==g["actor"]]
    modes=C.Counter(z["chosen"] for z in pm)
    paid=C.Counter(z["receipt"]["paid109"]["reason"] for z in pm if z["receipt"].get("paid109"))
    return dict(n=n,payoff=sum(g["Y"] for g in gs),wins=sum(g["Y"]==1 for g in gs),draws=sum(g["Y"]==0 for g in gs),own_calls=own,opponent_calls=opp,own_moves=moves,own_calls_per_move=own/moves,own_calls_per_game=own/n,score=sum((1+g["Y"])/2 for g in gs)/n,chosen=dict(modes),paid_reasons=dict(paid))
def contrasts(gs,a,b):
    aa={(g["job"]["family"],g["actor"]):g for g in gs if g["arm"]==a}
    bb={(g["job"]["family"],g["actor"]):g for g in gs if g["arm"]==b}
    assert aa.keys()==bb.keys()
    rows=[]
    for k,x in aa.items():
        y=bb[k];dc=x["own"]-y["own"];dy=x["Y"]-y["Y"]
        rows.append(dict(family=k[0],actor=k[1],calls=dc,payoff=dy,opponent_calls=x["opponent"]-y["opponent"],same_history=x["history"]==y["history"],same_receipt_costs=[z["calls"] for z in x["rows"]]==[z["calls"] for z in y["rows"]]))
    f={j:[r for r in rows if r["family"]==j] for j in sorted({r["family"] for r in rows})}
    return dict(calls=sum(r["calls"] for r in rows),payoff=sum(r["payoff"] for r in rows),opponent_calls=sum(r["opponent_calls"] for r in rows),same_history=sum(r["same_history"] for r in rows),same_receipt_costs=sum(r["same_receipt_costs"] for r in rows),utility_per_game={str(l):sum(r["payoff"]-l*r["calls"] for r in rows)/len(rows) for l in (.005,.01,.02)},families={j:sum(r["payoff"]-.01*r["calls"] for r in rr)/len(rr) for j,rr in f.items()},rows=rows)
def c07():
    gs=load_arena();s={a:summarize([g for g in gs if g["arm"]==a]) for a in ("BASE","SEQ","SKIP","ADAPT")}
    cs={a+"-"+b:contrasts(gs,a,b) for a,b in (("ADAPT","SEQ"),("ADAPT","SKIP"),("SEQ","SKIP"))}
    v=dict(arms=s,contrasts=cs,arena_counts=read(D/"ARENALOCK109.json")["counts"],scope="4 independent opening families, 2 roles per arm, BASE mirror 1 per family; descriptive, no noninferiority inference")
    write(D/"ARENA_AUDIT109.json",v)
    w=read(D/"MATHHARNESS109.json");pr=w["paid109_proposal"]
    eid="109:arena:"+read(D/"ARENALOCK109.json")["sha256"]
    assert eid not in pr["evidence_ids"];pr["evidence_ids"].append(eid)
    alias=cs["ADAPT-SKIP"]["same_history"]==8 and cs["ADAPT-SKIP"]["same_receipt_costs"]==8
    masses={"SKIP":1.,"SEQ":math.exp(max(-1.,min(1.,cs["SEQ-SKIP"]["utility_per_game"]["0.01"]/.1*4/12)))}
    if not alias:masses["CERT_ONLY"]=math.exp(max(-1.,min(1.,cs["ADAPT-SKIP"]["utility_per_game"]["0.01"]/.1*4/12)))
    pr["arena_policy_credit"]=dict(evidence=eid,masses=masses,alias="CERT_ONLY=SKIP on observed trajectories" if alias else None,scope="Hex7 arena-only policy proposal; no learning-candidate credit because no candidate admitted; no independent credit for an alias")
    write(D/"MATHHARNESS109.json",w)
    f=md("C07_ARENA.md",f"""# C07
Complete 28 prospective games: 8 per SEQ/SKIP/ADAPT plus 4 BASE mirrors. First attempt aborted on inherited opponent BASE wrapper misrouting a feature/mask dict to a lane-map lookup. Preserve original freeze and completed partial gzip; repair exclusively suppresses model passing for non-ADAPT arms, retains frozen models, starts, seeds, evaluator and native binary. Retry independently replays entire panel; aborted records excluded, not used to select policy. Descriptive results: {json.dumps(s,sort_keys=True)}. Paired contrasts and per-family rows in ARENA_AUDIT109.json. Fixed-policy evidence credited separately from learned candidates and alias counted once. No NI inference.
""")
    commit("C07","Complete frozen full games after BASE dispatch repair; credit policy evidence once",[f,D/"ARENA_AUDIT109.json",D/"ARENAFREEZE109.json",D/"ARENAFREEZE109_attempt1.json",D/"ARENA_REPAIR109.py",D/"ARENALOCK109.json",D/"coding109.py",D/"finish109.py"])
    print("ARENA_RESULT",json.dumps(v),flush=True)
def c08():
    ex.lockcheck("ARENAFREEZE109.json");m=read(D/"MODEL109.json")["runtime"]
    rows=[]
    with ex.Session("timing") as s:
        for j in [ex.jobs()[i] for i in (0,2,4)]:
            h=j["h"]
            for a in ("SEQ","SKIP","ADAPT"):s.move(h,j,a,m if a=="ADAPT" else None)
            rng=random.Random(j["seed"]+1089)
            for rep in range(3):
                arms=["SEQ","SKIP","ADAPT"];rng.shuffle(arms)
                for a in arms:
                    z=s.move(h,j,a,m if a=="ADAPT" else None)
                    rows.append(dict(job=j["id"],rep=rep,arm=a,move=z["move"],calls=z["calls"],wall_ns=z["wall_ns"],cpu_ns=z["cpu_ns"],controller_ns=z["controller_cpu_ns"],native_wall_ns=z["receipt"].get("rust_wall_ns")))
    ss={}
    for a in ("SEQ","SKIP","ADAPT"):
        rr=[r for r in rows if r["arm"]==a]
        ss[a]={k:dict(median=st.median(r[k] for r in rr),max=max(r[k] for r in rr)) for k in ("wall_ns","cpu_ns","controller_ns","calls")}
    write(RUN/"TIMING109.json",dict(rows=rows,summary=ss,scope="serial same binary, 3 development roots x 3 repetitions, randomized within blocks, shared host, descriptive; warmups excluded"))
    write(D/"TIMING_SUMMARY109.json",ss)
    f=md("C08_COST.md",f"""# C08
Measured 27 timed native requests plus 9 warmups, 3 fixed development roots, same binary and evaluator, serial randomized order. Raw and summary timing preserved. Wall time and CPU are distinct from evaluator counts. No new weight evidence: these are repeated timing samples of existing roots, not independent playing strength. {json.dumps(ss,sort_keys=True)}
""")
    commit("C08","Measure serial same-binary wall CPU and controller cost on matched roots",[f,D/"TIMING_SUMMARY109.json"])
    print("TIMING_RESULT",json.dumps(ss),flush=True)
def c09():
    gs=load_arena();ex.lockcheck("DEVFREEZE109.json")
    m=ex.setup();game=m.br.pyspiel.load_game(read(D/"PLAN109.json")["games"]["hex7"])
    nrows=0;paid=0;certs=C.Counter()
    def replay(g,j,actor,h0):
        nonlocal nrows,paid
        h=h0.copy();state=m.br.replay(game,h,j["fen"]);own=opp=0
        for z in g["rows"]:
            assert not state.is_terminal() and state.current_player()==z["side"]
            assert h==z["history"] and z["move"] in state.legal_actions()
            v=z["receipt"];assert z["calls"]==v["calls"] and z["move"]==v["move"]
            if z["side"]==actor:own+=z["calls"]
            else:opp+=z["calls"]
            if v.get("paid109"):
                b,r,old=ex.get_pair(v);cert,reason=p.cert(old,j["delta"],1.)
                q=z["request"]["paid109"];feat=p.features(old,len(v["root"]["candidates"]));cell=feat["global_" if q["feature"]=="global" else q["feature"]]
                buy=cert is None and bool(q["buy_mask"]&(1<<cell))
                t=v["paid109"];assert (t["certificate"],t["reason"],t["cell"],t["buy"])==(cert,reason,cell,buy)
                assert buy or (z["calls"]==v["root"]["evaluator_calls"] and z["move"]==([b,r][cert] if cert is not None else b))
                paid+=1;certs[reason]+=1
            state.apply_action(z["move"]);h.append(z["move"]);nrows+=1
        assert (own,opp,h)==(g["own"],g["opponent"],g["history"])
        assert g["terminal"]==state.is_terminal()
        if state.is_terminal():assert g["Y"]==state.returns()[actor]
    for g in gs:replay(g,g["job"],g["actor"],g["job"]["h"])
    arena_rows=nrows
    dev=ex.get_dev()
    for q in dev:
        if not q.get("selected"):continue
        a,b=q["seq"],q["skip"];ex.rt.paircheck(ex.LANE,a,b)
        for v,t in q["tails"].items():replay(t,q["job"],q["actor"],q["root"]+[int(v)])
        l=q["label"];x=q["tails"][str(a["move"])];y=q["tails"][str(b["move"])]
        assert (l["Y"],l["local"],l["tail"])==(y["Y"]-x["Y"],b["calls"]-a["calls"],y["own"]-x["own"])
    assert len(dev)==16
    runlog([sys.executable,str(D/"test109.py")],"UNIT_FINAL109.log")
    runlog([sys.executable,"-m","py_compile",*[str(x) for x in D.glob("*.py")]],"PYCOMPILE109.log")
    diff=git("diff",BASE,"--stat")
    (RUN/"DIFF109.log").write_text(diff+"\n")
    pre=read(RUN/"PREFLIGHT109.json")
    pre_calls=sum(r["calls"] for r in pre)+sum(sum(pre[next(i for i,r in enumerate(pre) if r["job"]==j)][k][1] for k in ("seq","skip")) for j in {r["job"] for r in pre})
    audit=dict(arena_games=len(gs),arena_rows=arena_rows,development_roles=len(dev),development_suffix_rows=nrows-arena_rows,paid_receipts=paid,certificate_reasons=dict(certs),preflight_calls=pre_calls,dev_calls=sum(read(D/"DEVLOCK109.json")["counts"][k] for k in ("setup_calls","scan_calls","paired_calls","tail_own_calls","tail_opp_calls")),scope="independent legal-state replay and arithmetic audit, not independent agent; final Python tests and compilation; no full Rust CI")
    write(D/"FINAL_AUDIT109.json",audit)
    f=md("C09_AUDIT.md",f"""# C09
Replayed actual arena and all distinct development suffixes using game rules independent of native selection logic, verified side, legal moves, terminal payoff, call sums, exact prefix identity and intervention labels. Paid receipts independently recomputed from stored sums, masks and tie convention. {json.dumps(audit,sort_keys=True)}. All Python tests rerun and modules compile. Baseline request metadata is wrapper reconstruction, not verbatim wire capture. Research-only scope; no production change or full Rust regression claim. Shared evaluator determinism checked only for observed matched roots and alias paths.
""")
    commit("C09","Replay actual game legality, paid receipts and intervention accounting; rerun tests",[f,D/"FINAL_AUDIT109.json"])
    print("FINAL_AUDIT",json.dumps(audit),flush=True)
def c10():
    a=read(D/"ARENA_AUDIT109.json");fit=read(D/"FIT109.json");t=read(D/"TIMING_SUMMARY109.json");au=read(D/"FINAL_AUDIT109.json")
    f=md("REPORT109.md",f"""# Origin109 result
Base {BASE}. R1-R10 and C1-C10 scoped to same-evaluator Hex7. Mathematical propositions in R05_THEORY.md; exact and finite precision checks. Development 16 paired interventions, 8 distinct families, all nonpositive SEQ-SKIP at lambda=.01. No learned gate admitted. Frozen runtime certificate-only/SKIP. Nested result: {json.dumps(fit["nested"],sort_keys=True)}.
Prospective results: {json.dumps(a["arms"],sort_keys=True)}.
ADAPT vs SKIP: {json.dumps({k:v for k,v in a["contrasts"]["ADAPT-SKIP"].items() if k!="rows"},sort_keys=True)}.
ADAPT vs SEQ: {json.dumps({k:v for k,v in a["contrasts"]["ADAPT-SEQ"].items() if k!="rows"},sort_keys=True)}.
Costs: {json.dumps(t,sort_keys=True)}.
Audit: {json.dumps(au,sort_keys=True)}.
No evidence of adaptive improvement over both fixed arms; native certificate implementation verified within observed receipts. Not a claim of playing strength equivalence, NN7 P2, or real FEP/IIT model. Arena first attempt dispatch bug preserved, fixed and full rerun under same frozen policy. No default promotion. Literature anchors Russell-Wefald, Hay et al., Russo-Van Roy, active inference; no calibrated belief assumption imposed on real engine.
""")
    d=md("DRIFT109.md","""# Drift watchdog
Read original init 15f3a198, TAI PRD 3bcaa435, thesis 7241ad0c; exact historical object hashes in SOURCE109. Keep separate metacognition controller interacting with the native MCTS root, no game evaluator rewrite. P1 decision-aware selective compute remains primary; P2 NN7 same-evaluator 30%+ savings with noninferiority still open; P3 GM imitation is not asserted. Existing COMPACT_GEOM, PAID_PRIOR and Q64 preserved, not merged/retrained. Paid information features reuse entropy/visit/Q interactions without mandatory new calls; action-flip probability alone is insufficient. Statistical-physics Gibbs proposal and entropic risk implemented as finite math, not physical free energy; IIT-inspired joint feature not a measure of consciousness. This lane tests actual game decisions with existing MoHex only. No learned gate promoted; global operator bank unchanged because no operator-level causal identification. Native subagents unavailable, serial fallback; SciSpace temporarily unavailable, other literature sources used. Differential red/green was not strict TDD chronology, Rust build warnings inherited. No full CI, production rollout, independent agent review or Dropbox cloud-sync claim.
""")
    nx=md("NEXT109.md","""# Origin110 executable next hypothesis
1. Recover exact historical NN7 P2 anchor and its evaluator weights, confirm same evaluator identity and fixed paired family bank. Do not use Hex7 result as substitute.
2. Recover stored mid-readout states; separate one-sided marginal improvement, one-step paired lookahead, and conditional continuation completion. Build opt-in native 1+1 target with measured extra calls and existing exact certificate, and allow asymmetric second-step allocation only on ambiguous states. Compare against both fixed SKIP and current SEQ, with no artificial mandatory purchase; do not reuse two-per-arm intervention labels as causal effects of the new procedure.
3. Pre-freeze fresh representative and exposure strata by family, measure both roles, payoff plus own and opponent calls, and distinguish same-action savings from signed action change. Candidate selection must beat BOTH fixed policies on family-held-out data with prospective confirmation. Preserve all failed candidates and reuse inexpensive signal components; do not increase global masses based on unidentifiable effects.
4. Test joint-vs-marginal feature utility using out-of-family ablation; if calibrated action-conditional signal is absent, stop expanding controller complexity. Establish timing and accuracy before native production integration.
""")
    commit("C10","Close scoped research loop without promotion; preserve drift and executable next target",[f,d,nx,D/"finalize109.py"])
if __name__=="__main__":
    for step in sys.argv[1:]:globals()[step]()
