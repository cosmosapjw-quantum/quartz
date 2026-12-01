"""Origin101 raw replay and family-clustered, censor-aware paired analysis."""
from multi101 import *
import audit_multi100 as prior_audit

own_cost=prior_audit.own_cost
payoff_bounds=prior_audit.payoff_bounds
game_difference=prior_audit.game_difference
family_aggregate=prior_audit.family_aggregate
quantile=prior_audit.quantile

def records(path):
    with gzip.open(path,"rt") as stream:
        for line in stream:
            if line.strip():yield json.loads(line)

def bootstrap(families,field="utility_delta_bounds"):
    plan=read(PLAN);draws=plan["bootstrap_draws"]
    rng=random.Random(plan["bootstrap_seed"])
    lower=[];upper=[]
    for _ in range(draws):
        weights=[rng.expovariate(1.) for row in families]
        total=sum(weights)
        lower.append(sum(w*x[field][0] for w,x in zip(weights,families))/total)
        upper.append(sum(w*x[field][1] for w,x in zip(weights,families))/total)
    return dict(method="Bayesian bootstrap Dirichlet(1) on opening families; commonweights across paired contrasts.",
                independent_units=len(families),draws=draws,
                lower_quantiles={str(q):quantile(lower,q) for q in (.025,.5,.975)},
                upper_quantiles={str(q):quantile(upper,q) for q in (.025,.5,.975)},
                probability_positive_bounds=[sum(x>0 for x in lower)/draws,sum(x>0 for x in upper)/draws],
                scope="Empirical-family support only; censor payoff uncertainty propagated, unseen-family risk not identified.")

def audit_game(lane,row,lp,game):
    j=row["job"]
    assert j==lp["jobs"][j["id"]] and j["id"] in lp["game_ids"]
    h=j["h"].copy();state=br.replay(game,h,j["fen"]);color=row["color"]
    assert color in (0,1) and row["arm"] in ("B32",*ARMS)
    for item in row["rows"]:
        assert item["h"]==h and item["player"]==state.current_player()
        arm=row["arm"] if state.current_player()==color else "B32"
        assert item["arm"]==arm
        receipt=item["receipt"];inspect(game,h,j,receipt,arm)
        action=receipt["move"];assert action in state.legal_actions()
        for key in ("calls","wall_ns","python_cpu_ns","rust_cpu_ns","external_cpu_ns","inner_work","rule_requests"):
            assert receipt[key]>=0
        h.append(action);state.apply_action(action)
    assert h==row["history"]
    terminal,censor=terminal_status(lane,state,h,len(row["rows"]),lp["horizon"])
    assert terminal==row["terminal"] and censor==row["censor"]
    if terminal:
        assert row["returns"]==state.returns() and abs(sum(row["returns"]))<1e-12
    else:assert row["returns"] is None

def paired_contrast(left,right):
    families=[]
    assert len(left)==len(right)
    for a,b in zip(left,right):
        assert a["id"]==b["id"] and a["family"]==b["family"]
        families.append(dict(id=a["id"],family=a["family"],stratum=a["stratum"],
           utility_delta_bounds=[a["utility_low"]-b["utility_high"],a["utility_high"]-b["utility_low"]],
           payoff_delta_bounds=[a["payoff_delta_bounds"][0]-b["payoff_delta_bounds"][1],
                                a["payoff_delta_bounds"][1]-b["payoff_delta_bounds"][0]],
           own_call_delta=a["candidate_paired_cost"]-b["candidate_paired_cost"]))
    return dict(families=families,mean_utility_delta_bounds=[
         sum(x["utility_delta_bounds"][i] for x in families)/len(families) for i in (0,1)],
         mean_own_call_delta=sum(x["own_call_delta"] for x in families)/len(families),
         bayesian_bootstrap=bootstrap(families))

def audit_lane(lane):
    plan=read(PLAN);lp=plan["lanes"][lane]
    game=br.pyspiel.load_game(plan["games"][gamekey(lane)])
    counts=C.Counter();routes=C.Counter();controllers=C.Counter();games={};roots={};locks=[]
    for shard in (0,1):
        lock=read(lane_lock(lane,shard));path=lane_path(lane,shard);locks.append(lock)
        assert lock["status"]=="completed" and lock["freeze"]==sha(FREEZE)
        assert lock["sha256"]==sha(path) and lock["game_ids"]==lp["shards"][shard]
        shard_counts=C.Counter()
        for row in records(path):
            j=row["job"];assert j==lp["jobs"][j["id"]]
            assert j["id"] in lp["shards"][shard]
            if row["kind"]=="root":
                assert j["id"] not in roots
                assert set(row["arms"])==set(ROOT_ARMS)
                root_verify(game,j,row["arms"]);roots[j["id"]]=row
                assert canonical(gamekey(lane),br.replay(game,j["h"],j["fen"]))==j["family"]
                shard_counts.update(roots=1,root_queries=len(row["arms"]),
                                    diagnostic_calls=sum(r["calls"] for r in row["arms"].values()))
                continue
            assert row["kind"]=="game"
            audit_game(lane,row,lp,game)
            key=(j["id"],row["arm"],row["color"]);assert key not in games;games[key]=row
            shard_counts.update(games=1,terminal=int(row["terminal"]),censored=int(not row["terminal"]),
                                moves=len(row["rows"]),game_calls=sum(x["receipt"]["calls"] for x in row["rows"]))
            for item in row["rows"]:
                r=item["receipt"];routes[r["route"]]+=1
                z=r.get("resident100",r.get("resident99"))
                if z:
                    prefix=item["arm"]
                    controllers[prefix+":active"]+=1
                    controllers[prefix+":skip"]+=int(z["skipped"])
                    controllers[prefix+":switch"]+=int(z["chosen"]!=z["incumbent"])
                    controllers[prefix+":extra_calls"]+=z["extra"]
        for key in ("roots","root_queries","diagnostic_calls","games","terminal","censored","moves","game_calls"):
            assert shard_counts[key]==lock["counts"].get(key,0),(lane,shard,key)
        counts.update(shard_counts)
    assert sorted(roots)==list(range(8)) and counts["games"]==72
    arms={};strata={}
    for arm in ARMS:
        families=[];outcomes=C.Counter()
        for i in lp["game_ids"]:
            j=lp["jobs"][i];first=br.replay(game,j["h"],j["fen"]).current_player()
            mirror=games[i,"B32",first]
            pairs=[]
            for color in (first,1-first):
                row=games[i,arm,color]
                pairs.append(game_difference(row,mirror,plan["prices"][lane]))
                if not row["terminal"]:outcomes["censored"]+=1
                else:outcomes[{-1.:"loss",0.:"draw",1.:"win"}[row["returns"][color]]]+=1
            family=family_aggregate(i,pairs,lane,plan["prices"][lane])
            family.update(family=j["family"],stratum=j["stratum"])
            families.append(family)
        arms[arm]=dict(outcomes=dict(outcomes),families=families,
                       mean_utility_delta_bounds=[sum(x["utility_delta_bounds"][i] for x in families)/8 for i in (0,1)],
                       mean_payoff_delta_bounds=[sum(x["payoff_delta_bounds"][i] for x in families)/8 for i in (0,1)],
                       mean_realized_own_call_delta=sum(x["mean_call_delta"] for x in families)/8,
                       bayesian_bootstrap=bootstrap(families))
        strata[arm]={}
        for stratum in sorted({x["stratum"] for x in families}):
            fs=[x for x in families if x["stratum"]==stratum]
            strata[arm][stratum]=dict(families=len(fs),
                 mean_utility_delta_bounds=[sum(x["utility_delta_bounds"][i] for x in fs)/len(fs) for i in (0,1)])
    contrasts={}
    for left,right in [("H50","D100"),("H50","D50"),("D50","D100"),("BROAD4","D100")]:
        contrasts[left+"-"+right]=paired_contrast(arms[left]["families"],arms[right]["families"])
    root_changes=C.Counter()
    for row in roots.values():
        r=row["arms"]
        root_changes["H50_vs_D100"]+=r["H50"]["move"]!=r["D100"]["move"]
        root_changes["H50_vs_D50"]+=r["H50"]["move"]!=r["D50"]["move"]
        root_changes["H50_D50_calls_saved"]+=r["D50"]["calls"]-r["H50"]["calls"]
    return dict(lane=lane,counts=dict(counts),routes=dict(routes),controller_events=dict(controllers),
                arms=arms,contrasts=contrasts,strata=strata,root_changes=dict(root_changes),
                locks=locks,independent_family_group=gamekey(lane),same_evaluator_per_pair=True,
                price=plan["prices"][lane],price_unit="signedpayoff perown evaluatorcall",
                censor_counts=dict(C.Counter(g["censor"] for g in games.values() if not g["terminal"])),
                cost_scope="Realized costs to terminal or frozenhorizon; futurecensor costs unobserved.",
                caveat="Fresh eightfamily pilot perlane; Hex evaluators sharefamilies and remainseparate.")

def selftest():
    root=dict(root_n=12,evaluator_calls=13,best=0,candidates=[[0,.5],[1,.5],[2,0.]],
              edges=[dict(move=0,n=8,w=8.),dict(move=1,n=4,w=0.)])
    z=dict(delta=.5,guard_delta=1.,guard=True,audit=False,incumbent=0,rival=1,ranks=[0,1],
           old=[[8,8.],[4,0.]],new=[[8,8.],[4,0.]],bounds=[[-1.,1.],[-1.,1.]],
           intervals=[[1/3,1.],[-.5,.5]],guard_intervals=[[.6,1.],[-1/3,1/3]],
           skipped=True,values=[],extra=0,block_calls=[0,0],chosen=0,
           root_n_before=12,root_n_after=12,nn_before=13,nn_after=13)
    r=dict(original=0,move=0,calls=13,root=root,resident100=z)
    q=dict(resident100=dict(delta=.5,guard_delta=1.,guard=True,audit=False))
    verification.verify_generic(r,q)
    try:previous.compact_verify(z,root,r,.5)
    except AssertionError:legacy_rejects=True
    else:raise AssertionError("Legacy verifier unexpectedly accepts splitguard.")
    rejected=[]
    mutations=[("guard_delta",.5),("guard_intervals",[[0.,1.],[-1/3,1/3]]),
               ("intervals",[[.6,1.],[-1/3,1/3]]),("new",[[10,8.],[6,0.]]),
               ("extra",1),("block_calls",[0]),("values",[0.,0.]),("chosen",1),
               ("skipped",False),("nn_after",14),("ranks",[1,0]),("root_n_after",16)]
    for key,value in mutations:
        bad=copy.deepcopy(r);bad["resident100"][key]=value
        try:verification.verify_generic(bad,q)
        except AssertionError:rejected.append(key)
        else:raise AssertionError(("Tamper accepted",key))
    assert len(rejected)==len(mutations)
    def synth(color,terminal,payoff,calls):
        keys=("calls","wall_ns","python_cpu_ns","rust_cpu_ns","external_cpu_ns","inner_work","rule_requests")
        rows=[dict(player=c,receipt={key:(calls[c] if key=="calls" else 0) for key in keys}) for c in (0,1)]
        return dict(color=color,terminal=terminal,censor=None if terminal else "new_ply_horizon",
                    returns=payoff,rows=rows)
    baseline=synth(0,False,None,[10,20])
    pairs=[game_difference(synth(0,True,[1.,-1.],[4,0]),baseline,.01),
           game_difference(synth(1,False,None,[0,6]),baseline,.01)]
    family=family_aggregate(0,pairs,"hex_rollout",.01)
    assert abs(family["baseline_utility_low"]+.15)<1e-12
    assert all(abs(x-y)<1e-12 for x,y in zip(family["utility_delta_bounds"],[.1,1.1]))
    out=dict(status="PASS",legacy_verifier_rejects_splitguard=legacy_rejects,
             splitguard_accepted=1,tamper_rejected=rejected,
             censor_zero_sum_bounds=family["utility_delta_bounds"],
             source_sha256=sha(Path(__file__)),verifier_sha256=sha(D/"verify_guard101.py"))
    save(D/"MULTISELFTEST101.json",out);print("MULTISELFTEST101",json.dumps(out),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument("command",choices=["selftest","audit"])
    args=parser.parse_args()
    if args.command=="selftest":selftest();return
    check_freeze();reports={}
    for lane in LANES:
        report=audit_lane(lane);save(D/f"MULTIAUDIT101_{lane}.json",report);reports[lane]=report
        print("MULTIAUDIT101",lane,report["counts"],flush=True)
    out=dict(schema="multiaudit101_v1",status="PASS",freeze=sha(FREEZE),lanes=reports,
             total_games=sum(x["counts"]["games"] for x in reports.values()),
             total_moves=sum(x["counts"]["moves"] for x in reports.values()),
             total_game_calls=sum(x["counts"]["game_calls"] for x in reports.values()),
             total_terminal=sum(x["counts"].get("terminal",0) for x in reports.values()),
             total_censored=sum(x["counts"].get("censored",0) for x in reports.values()),
             independent_unit="Canonicalopeningfamily withingame; Hexevaluatortwins neverpooled.",
             evidence_status="Implementationverified prospective pilot; empiricalfamily Bayesiananalysis.")
    assert out["total_games"]==504
    save(D/"MULTIAUDIT101.json",out)
if __name__=="__main__":main()
