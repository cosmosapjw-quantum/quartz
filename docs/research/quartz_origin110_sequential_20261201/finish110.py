from checkpoint110 import *
import experiment110 as ex,fit110 as fit
import collections as C,statistics as st,math,random
def load_arena():
    ex.lockcheck("ARENAFREEZE110.json")
    lk=read(D/"ARENALOCK110.json");assert lk["freeze"]==sha(D/"ARENAFREEZE110.json")
    g=ex.load("ARENA");assert len(g)==36 and all(x["terminal"] and not x["censor"] for x in g)
    assert len({(x["job"]["family"],x["arm"],x["actor"]) for x in g})==len(g)
    assert {x["job"]["family"] for x in g}=={j["family"] for j in ex.jobs()[8:]}
    return g
def stats(g):
    n=len(g);rows=[z for x in g for z in x["rows"] if z["side"]==x["actor"]];own=sum(x["own"] for x in g);opp=sum(x["opponent"] for x in g)
    return dict(games=n,wins=sum(x["Y"]==1 for x in g),payoff=sum(x["Y"] for x in g),score=sum((1+x["Y"])/2 for x in g)/n,own_calls=own,opponent_calls=opp,own_moves=len(rows),calls_per_move=own/len(rows),calls_per_game=own/n,total_calls=own+opp,steps=sum(len(z["receipt"].get("seq110",{}).get("steps",[])) for z in rows),reasons=dict(C.Counter(z["receipt"].get("seq110",{}).get("reason","other") for z in rows)))
def pair(g,a,b):
    x={(r["job"]["family"],r["actor"]):r for r in g if r["arm"]==a};y={(r["job"]["family"],r["actor"]):r for r in g if r["arm"]==b};assert x.keys()==y.keys()
    rows=[]
    for k,r in x.items():
        s=y[k];rows.append(dict(family=k[0],actor=k[1],payoff=r["Y"]-s["Y"],calls=r["own"]-s["own"],opp=r["opponent"]-s["opponent"],same_history=r["history"]==s["history"],same_call_path=[z["calls"] for z in r["rows"]]==[z["calls"] for z in s["rows"]]))
    fam=C.defaultdict(list)
    for r in rows:fam[r["family"]].append(r["payoff"]-.01*r["calls"])
    return dict(payoff=sum(r["payoff"] for r in rows),calls=sum(r["calls"] for r in rows),opp=sum(r["opp"] for r in rows),same_history=sum(r["same_history"] for r in rows),same_call_path=sum(r["same_call_path"] for r in rows),mean_utility={str(p):fit.avg([r["payoff"]-p*r["calls"] for r in rows]) for p in (.005,.01,.02)},family_means={k:fit.avg(v) for k,v in fam.items()},rows=rows)
def c07():
    g=load_arena();arms=read(D/"ARENALOCK110.json")["arms"];summ={a:stats([r for r in g if r["arm"]==a]) for a in ["BASE",*arms]}
    pairs={a+"-"+b:pair(g,a,b) for i,a in enumerate(arms) for b in arms[i+1:]}
    safe=pair(g,"SAFE","SEQ")
    assert safe["same_history"]==8 and all(r["calls"]<=0 and r["payoff"]==0 and r["opp"]==0 for r in safe["rows"])
    v=dict(arms=summ,contrasts=pairs,safe_vs_seq=safe,counts=read(D/"ARENALOCK110.json")["counts"],scope="four independent opening families, two roles per arm; descriptive, not NI")
    write(D/"ARENA_AUDIT110.json",v)
    w=read(D/"MATHHARNESS110.json");pr=w["seq110_proposal"];eid="110:arena:"+read(D/"ARENALOCK110.json")["sha256"];assert eid not in pr["evidence_ids"]
    # Actual prospective data apply only to tested whole-game policies, separate from local interventions.
    pr["evidence_ids"].append(eid);signals={a:min(pair(g,a,b)["mean_utility"]["0.01"] for b in arms if b!=a) for a in arms}
    prior={a:pr["masses"][a] for a in arms}
    alias=[]
    for i,a in enumerate(arms):
        for b in arms[i+1:]:
            z=pair(g,a,b)
            if z["same_history"]==8 and z["same_call_path"]==8:alias.append([a,b])
    pr["arena_credit"]=dict(evidence=eid,signals=signals,prior=prior,masses={a:prior[a]*math.exp(max(-1.,min(1.,signals[a]/.1*4/12))) for a in arms},aliases=alias,scope="whole-game prospective proposal, separate from root local credit; aliases not additional independent strength")
    # Update only actually prospective-tested operators on the lane proposal, once.
    for a,m in pr["arena_credit"]["masses"].items():pr["masses"][a]=m
    write(D/"MATHHARNESS110.json",w)
    f=md("C07_ARENA.md","""# C07
36 completed terminal games, no censor; 4 BASE mirrors and 8 each SEQ/SKIP/Q0/SAFE, 4 distinct opening families. Actual prospective outcomes frozen after development. SAFE identical complete histories in all 8 pairs and nonincreased physical calls in every pair. All own and opponent calls, score and price sensitivity separately measured. Arena evidence applied once to tested policy proposal; no promotion of KG. No population-level noninferiority claim.
""")
    commit("C07","Complete 36 prospective games, matched SAFE comparison and policy evidence credit",[f,D/"ARENAFREEZE110.json",D/"ARENALOCK110.json",D/"ARENA_AUDIT110.json",D/"finish110.py"])
    print("ARENA",json.dumps({"arms":summ,"safe_vs_seq":{k:v for k,v in safe.items() if k!="rows"}},sort_keys=True),flush=True)
def c08():
    rows=[]
    arms=["SEQ","SKIP","Q0","SAFE","KG1","KG2","KG3"]
    with ex.Session("timing",ex.NEW) as s:
        for j in [ex.jobs()[i] for i in (0,2,4)]:
            h=j["h"]
            for a in arms:s.move(h,j,a)
            rng=random.Random(j["seed"]+1108)
            for rep in range(3):
                order=arms.copy();rng.shuffle(order)
                for a in order:
                    z=s.move(h,j,a)
                    rows.append(dict(root=j["id"],rep=rep,arm=a,move=z["move"],calls=z["calls"],wall_ns=z["wall_ns"],cpu_ns=z["cpu_ns"],decision_ns=z["controller_cpu_ns"],native_wall_ns=z["receipt"].get("rust_wall_ns")))
    summ={a:{k:dict(median=st.median([r[k] for r in rows if r["arm"]==a]),maximum=max(r[k] for r in rows if r["arm"]==a)) for k in ("wall_ns","cpu_ns","decision_ns","calls")} for a in arms}
    write(RUN/"TIMING110.json",dict(rows=rows,summary=summ,scope="three dev roots, three paired repetitions, serial same binary, no warmups included; shared host"))
    write(D/"TIMING_SUMMARY110.json",summ)
    # Independent cognitive diagnostic: predict actual SEQ-vs-SKIP action flip using paid root features
    # from historical109 only; fresh110 labels never used for fit.
    sys.path.insert(0,str(P109))
    import paid109 as oldp
    old=read(P109/"FIT109.json");train=old["history"]+old["fresh"]
    pred_rows=[];inc=[]
    for q in ex.load("DEV"):
        qs=q["queries"]
        if not qs:continue
        a,b=qs["SEQ"],qs["SKIP"];z=a["receipt"].get("resident100",{})
        if not z or not z.get("old"):continue
        root=a["receipt"]["root"];x=oldp.features(z["old"],len(root["candidates"]));J=int(a["move"]!=b["move"])
        pred={}
        for k in ("global_","qsign","vote","joint","entropy"):
            rr=[r for r in train if r["features"][k]==x[k]]
            fam=C.defaultdict(list)
            for r in rr:fam[r["family"]].append(int(r["changed"]))
            # Beta(1,1) over equally weighted family means.
            prob=(1+sum(fit.avg(v) for v in fam.values()))/(2+len(fam))
            pred[k]=prob
        pred_rows.append(dict(family=q["job"]["family"],role=q["role"],flip=J,features=x,pred=pred))
        if z.get("mid_stats"):
            for i,((n,w),(_,nw)) in enumerate(zip(z["old"],z["mid_stats"])):
                m=w/n if n else 0.;inc.append(dict(family=q["job"]["family"],role=q["role"],arm=i,pred_mean=m,observed=nw-w))
    def family_mean(rows,fn):
        f=C.defaultdict(list)
        for r in rows:f[r["family"]].append(fn(r))
        return fit.avg([fit.avg(x) for x in f.values()])
    brier={k:family_mean(pred_rows,lambda r:(r["pred"][k]-r["flip"])**2) for k in ("global_","qsign","vote","joint","entropy")}
    diag=dict(rows=pred_rows,first_backup_rows=inc,brier=brier,increment_mse=family_mean(inc,lambda r:(r["pred_mean"]-r["observed"])**2),zero_increment_predictor_mse=family_mean(inc,lambda r:r["observed"]**2),scope="historical 108+109 fit, fresh110 family weighting, predictive diagnostic not causal; no data reuse as new strength. Endpoint predictive law not assumed calibrated.")
    write(D/"COGNITIVE_DIAG110.json",diag)
    f=md("C08_COST.md","""# C08
Measured 63 timed serial requests (7 arms x3 roots x3 repetitions), 21 warmups excluded, same binary/evaluator. Timing separates CPU/wall and scheduler decision cost; shared host, descriptive only. Cognitive diagnostic predicts actual SEQ action flip from prior 108/109 locked labels, tests fresh110 Q, visit, joint and entropy features (family weighting). Endpoint model first-backup mean compared against actual increments and zero baseline. No literal FEP/IIT or new independent game-strength credit. Preserve diagnostics for future feature/transition model work.
""")
    commit("C08","Measure native scheduling cost and actual held-out cognitive prediction diagnostics",[f,D/"TIMING_SUMMARY110.json",D/"COGNITIVE_DIAG110.json"])
    print("TIMING",json.dumps(summ,sort_keys=True),flush=True);print("COGNITIVE",json.dumps({k:v for k,v in diag.items() if k not in ("rows","first_backup_rows")}),flush=True)
def c09():
    ex.lockcheck("DEVFREEZE110.json");g=load_arena();dev=ex.load("DEV")
    m=ex.setup();game=m.br.pyspiel.load_game(read(D/"PLAN110.json")["games"]["hex7"])
    count=C.Counter()
    def row(state,h,z,j):
        assert not state.is_terminal() and state.current_player()==z["side"] and h==z["history"] and z["move"] in state.legal_actions()
        v=z["receipt"];assert z["move"]==v["move"] and z["calls"]==v["calls"] and z["visits"]==v["visits"]
        if z["arm"] in ex.MODES:ex.audit(v,j,z["arm"]);count["new_receipts"]+=int(v.get("seq110") is not None)
        count["rows"]+=1
    def replay(t,j,actor,h):
        h=h.copy();s=m.br.replay(game,h,j["fen"]);own=opp=0
        for z in t["rows"]:
            row(s,h,z,j);own+=z["calls"] if z["side"]==actor else 0;opp+=z["calls"] if z["side"]!=actor else 0
            s.apply_action(z["move"]);h.append(z["move"])
        assert (h,own,opp)==(t["history"],t["own"],t["opponent"]) and s.is_terminal()==t["terminal"]
        if s.is_terminal():assert t["Y"]==s.returns()[actor]
    for t in g:replay(t,t["job"],t["actor"],t["job"]["h"])
    ar=count["rows"]
    for q in dev:
        j=q["job"];h=j["h"].copy();s=m.br.replay(game,h,j["fen"])
        for z in q["setup"]:
            row(s,h,z,j);s.apply_action(z["move"]);h.append(z["move"])
        for i,z in enumerate(q["scan"]):
            row(s,h,z,j)
            if q["queries"] and i==len(q["scan"])-1:assert z==q["queries"]["SKIP"];break
            s.apply_action(z["move"]);h.append(z["move"])
        # If a scan exhausted or terminal, q.root is its advanced state; selected state exact below.
        if not q["queries"]:continue
        assert h==q["root"]
        a=q["queries"]["SEQ"];b=q["queries"]["SAFE"]
        assert a["move"]==b["move"] and a["calls"]>=b["calls"]
        for k,z in q["queries"].items():
            row(s,h,z,j);assert z["receipt"].get("root")==a["receipt"].get("root")
        for a,t in q["tails"].items():replay(t,j,q["actor"],q["root"]+[int(a)])
    devct=read(D/"DEVLOCK110.json")["counts"];assert len(dev)==16
    assert "1 passed; 0 failed" in (RUN/"RUSTTEST110.log").read_text()
    subprocess.run([sys.executable,"-m","py_compile",*[str(f) for f in D.glob("*.py")]],check=True)
    subprocess.run([sys.executable,str(D/"seq_math110.py")],check=True,stdout=(RUN/"THEORY_RECHECK110.log").open("w"))
    assert read(RUN/"THEORY_RECHECK110.log")==read(D/"THEORY_CHECK110.json")
    audit=dict(arena_rows=ar,arena_games=len(g),dev_roles=len(dev),dev_selected=devct["selected"],dev_calls=sum(devct[k] for k in ("root_calls","scan_calls","setup_calls","tail_own","tail_opp")),arena_calls=sum(t["own"]+t["opponent"] for t in g),rows_checked=count["rows"],new_receipts=count["new_receipts"],native_test="1 passed, 571 filtered out",python_compile=True,scope="same-context independent arithmetic/rule replay, no fresh-agent audit, no full Rust regression")
    write(D/"FINAL_AUDIT110.json",audit)
    f=md("C09_AUDIT.md","""# C09
Independently replay actual rules from all 36 arena games and dev setup, scan, distinct root requests and suffixes. Verify every recorded legal action, side, terminal outcome, physical call accounting, shared paid-root equality, each sequence receipt and exact SAFE equivalence. Targeted Rust test actually passed, Python modules compile, exact theory check reproduced. Baseline request metadata reconstructed by inherited wrapper, not verbatim wire capture. Native generic research-only; actual CPU measurement no production performance guarantee.
""")
    commit("C09","Replay actual legality, sequence receipts and call accounting; rerun theory checks",[f,D/"FINAL_AUDIT110.json"])
    print("AUDIT",json.dumps(audit),flush=True)
def c10():
    a=read(D/"ARENA_AUDIT110.json");f=read(D/"FIT110.json");t=read(D/"TIMING_SUMMARY110.json");d=read(D/"COGNITIVE_DIAG110.json");u=read(D/"FINAL_AUDIT110.json")
    r=md("REPORT110.md",f"""# Origin110 report
Base {BASE}. R1-R10/C1-C10 scoped to Hex7 with same MoHex evaluator. Exact every-prefix SAFE certificate and finite endpoint-Bellman micro-scheduler implemented natively. 1,225 exact Bellman cases (104 nonmyopic), 98,415 prefix checks (35,535 certified), native targeted test and actual smoke. 15/16 dev roles selected, all 10 policy requests; no learned KG admitted. Model {read(D/"MODEL110.json")}.
Dev aggregates {json.dumps(f["aggregates"],sort_keys=True)}.
Nested {json.dumps(f["nested"],sort_keys=True)}.
Arena {json.dumps(a["arms"],sort_keys=True)}.
SAFE vs SEQ {json.dumps({k:v for k,v in a["safe_vs_seq"].items() if k!="rows"},sort_keys=True)}.
Timing {json.dumps(t,sort_keys=True)}.
Cognitive diagnostic {json.dumps({k:v for k,v in d.items() if k not in ("rows","first_backup_rows")},sort_keys=True)}.
Audit {json.dumps(u,sort_keys=True)}.
No promotion to production, no NN7 P2 result, no literal FEP/IIT implementation. Exact SAFE preserves designated readout, not minimax optimality. Model horizon gains are conditional theoretical results; real evidence not sufficient to justify KG adoption. Preserve raw data and weights, both fixed arms and Q0.
""")
    drift=md("DRIFT110.md","""# Origin mission watchdog
Read and hash checked exact Git objects for initial QUARTZ theory (15f3a198), TAI prehistory (3bcaa435), frozen thesis (7241ad0c). The objective P1 decision-loss reduction/compute is preserved through separate native root micro-scheduler with STOP and actual arm choice; independent game evaluator unchanged. P2 A1 definition recovered in NN_ANCHOR110, three existing NN7 evaluator SHA identities verified. Effective historical runtime and paired NI not executed; current Hex7 evidence cannot substitute. P3 human GM signatures remain emergent/offline, not trained. FEP-inspired utility/information distinction and IIT-inspired joint interaction measured as ordinary information/decision diagnostics, not literal FEP/IIT. Statistical physics Gibbs proposals remain. Global operator bank unchanged absent component identification. Native subagents unavailable, serial fallback; no full CI, cloud-sync or global novelty claim. No legacy branch modifications. Existing worktree reused, previous unique data retained.
""")
    nx=md("NEXT110.md","""# Origin111 executable next study
1. Reconstruct actual A1_legacy_base runtime from controller_sweep and checkpoint metadata under locked 3-model NN7 bank. Run the original search path for a small receipt smoke, not a relabeled B32. Freeze effective budget, seeds, openings, NI margin and physical NN accounting before comparisons. Add actual native NN7 consumers of SAFE/Q0 or lower-cost decision readout; do not use generic bridge as P2.
2. Reuse actual Origin110 per-arm first/second backup and physical cost receipts. Build predictive transition model over signed continuous increment and whether selected arm changes, with family-held-out validation and calibration vs endpoint model. Use per-arm cost of evaluator and cache/terminal, not visit price alone. For nonstationary MCTS, condition on opponent/reply and paid state; no iid assumption. Preserve cheap Q0 as negative control; compare adaptive action selection to free action-only ranking.
3. Develop computation-action options where STOP output and game payoff are calibrated jointly using same-evaluator paired interventions. Do not overfit on small exposed panels; sample fresh representative and targeted uncertain strata. Keep fixed SKIP, SEQ, Q0, SAFE, and one-sided prior candidates. Test asymmetry and joint-vs-marginal credit using prospective causal schedule labels; do not count aliases as independent strength.
4. If current fixed controls beat adaptive gate, prioritize native equivalent-action savings and paid-action calibration rather than another threshold sweep. Perform same per-stage evidence-weight updates and backup/publish.
""")
    commit("C10","Close scoped Origin110, preserve negative results and next executable P2/transition work",[r,drift,nx,D/"finalize110.py"])
if __name__=="__main__":
    for x in sys.argv[1:]:globals()[x]()
