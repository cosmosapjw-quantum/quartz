from paths103 import *
import collections,statistics as st,subprocess,math
def c07():
    nn,rp,mu=(read(D/n) for n in ("NN_ANALYSIS103.json","RAPFIAUDIT103.json","MULTIAUDIT103.json"))
    assert nn["physical_totals"]["games"]==936 and rp["counts"]["games"]==144 and mu["total_games"]==504
    lanes={};saved_rp=rp["events"]["IFULL50:extra_calls"]-rp["events"]["SEQ50:extra_calls"]
    for lane,z in mu["lanes"].items():
        c=z["controller_events"];tr=z["trajectory_checks"]
        lanes[lane]=dict(games=z["counts"]["games"],terminal=z["counts"].get("terminal",0),censored=z["counts"].get("censored",0),
                         moves=z["counts"]["moves"],calls=z["counts"]["game_calls"],pairs=tr["role_pairs"],same_history=tr["equal_histories"],same_status=tr["equal_status"],
                         forced_visits_saved=c.get("IFULL50:forced_visits",0)-c.get("SEQ50:forced_visits",0),
                         extra_calls_saved=c.get("IFULL50:extra_calls",0)-c.get("SEQ50:extra_calls",0),
                         utility_delta_bounds=z["contrasts"]["SEQ50-IFULL50"]["mean_utility_delta_bounds"])
    cal=read(D/"CAL_LOCK103.json");n=sum(x["counts"]["games"] for x in cal["files"]);assert n==520
    out=dict(total_games=1584,terminal_games=1080+mu["total_terminal"],censored_games=mu["total_censored"],total_moves=nn["physical_totals"]["moves"]+rp["counts"]["moves"]+mu["total_moves"],total_game_calls=nn["physical_totals"]["calls"]+rp["counts"]["calls"]+mu["total_game_calls"],
        calibration_games=n,nn=nn["physical_totals"],rapfi=rp["counts"],rapfi_pairs=rp["trajectories"],rapfi_extra_calls_saved=saved_rp,rapfi_forced_visits_saved=rp["events"]["IFULL50:forced_visits"]-rp["events"]["SEQ50:forced_visits"],
        multi_lanes=lanes,external_pairs=rp["trajectories"]["role_pairs"]+sum(x["pairs"] for x in lanes.values()),external_same_history=rp["trajectories"]["equal_history"]+sum(x["same_history"] for x in lanes.values()),
        external_same_outcome_or_censor=rp["trajectories"]["equal_payoff"]+sum(x["same_status"] for x in lanes.values()),
        external_extra_calls_saved=saved_rp+sum(x["extra_calls_saved"] for x in lanes.values()),
        external_forced_visits_saved=rp["events"]["IFULL50:forced_visits"]-rp["events"]["SEQ50:forced_visits"]+sum(x["forced_visits_saved"] for x in lanes.values()),
        locks={n:sha(D/n) for n in ("CAL_LOCK103.json","NN_LOCK103.json","RAPFILOCK103.json","MULTILOCK103.json")},
        weights=sha(D/"WEIGHT_UPDATE103.json"),posthoc_mutations={"threeway":sha(D/"THREEWAY103.json"),"moment_bound":sha(D/"EVSI_BOUND103.json")},
        evidence_scope="Fresh 1584 scheduled games, plus historical counterfactual labels separately. Censor not draws. No new strength credit for shadow/smoke.")
    write(D/"C07_RESULTS103.json",out)
    print("C07_RESULTS103",out,flush=True)
def c08():
    n=read(D/"TIMING103.json");assert n["queries"]==672 and n["measured"]==504
    lanes={}
    for lane in ("rapfi","chess","go5","go9","hex_rollout","hex7_rollout","hex_mohex","hex7_mohex"):
        p=D/f"EXTERNAL_TIMING_{lane}103.json";r=read(p);rows=r["rows"];idx={(x["root"],x["rep"],x["arm"]):x for x in rows};assert len(idx)==len(rows)
        ds=[]
        for (root,rep,arm),f in idx.items():
            if arm!="IFULL50":continue
            e=idx[root,rep,"SEQ50"];assert e["move"]==f["move"] and 0<=f["calls"]-e["calls"]<=2
            ds.append(dict(calls_saved=f["calls"]-e["calls"],cpu_delta_ns=sum(e[k]-f[k] for k in ("python_cpu_ns","rust_cpu_ns","external_cpu_ns")),wall_delta_ns=e["wall_ns"]-f["wall_ns"]))
        roots=len(set(x["root"] for x in rows));assert len(ds)==roots*4
        lanes[lane]=dict(roots=roots,measured_queries=len(rows),total_queries=roots*2*5,pairs=len(ds),calls_saved=sum(x["calls_saved"] for x in ds),mean_cpu_delta_ns=st.mean(x["cpu_delta_ns"] for x in ds),mean_wall_delta_ns=st.mean(x["wall_delta_ns"] for x in ds),sha256=sha(p),exit_code=0)
    ex=dict(lanes=lanes,measured_queries=sum(x["measured_queries"] for x in lanes.values()),total_queries_including_warmups=sum(x["total_queries"] for x in lanes.values()),sequential_execution=True,zero_strength_credit=True,scope="Historical fixed roots; own timing runs serialized, unrelated workloads remain. No general latency guarantee.")
    assert ex["measured_queries"]==144 and ex["total_queries_including_warmups"]==180
    write(D/"EXTERNAL_TIMING103.json",ex)
    import re
    log=RUN/"RUST_TEST103.log"
    match=re.findall(r"test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored",log.read_text());assert match
    p,f,i=map(int,match[-1]);assert (p,f,i)==(690,0,89)
    integ=dict(rust_new=dict(command="cargo test --release --locked -j1 --bin mcts_demo -- --test-threads=1",passed=p,failed=f,ignored=i,sha256=sha(log),exit_code=0),
               external_reused=dict(binary=read(D/"MULTISMOKE103.json")["native_sha256"],prior_regression=sha(P102/"INTEGRATION102.json"),new_smoke=sha(D/"MULTISMOKE103.json"),note="External binary unchanged; prior Rust regression not rerun this cycle."),
               native_smoke=read(D/"SMOKE103.json"),threeway_smoke=read(D/"THREEWAY103.json")["smoke"],scope="Scoped actual regression and protocol smoke; no whole-repository CI claim.")
    write(D/"INTEGRATION103.json",integ)
    eid="103:cost:"+sha(D/"TIMING103.json")+":"+sha(D/"EXTERNAL_TIMING103.json")
    w=read(D/"MATHHARNESS103.json");assert w["history"][-1]["stage"]=="103:C07"
    assert not any(x["id"]==eid for x in w["evidence"])
    masses=w["masses"].copy();w["evidence"].append(dict(id=eid,credits={},before=masses,after=masses,scope="Cost only, zero independent strength observations."))
    w["origin103_updates"].append(eid)
    w["measured_cost103"]=dict(nn=sha(D/"TIMING103.json"),external=sha(D/"EXTERNAL_TIMING103.json"),independent_strength_observations=0)
    write(D/"MATHHARNESS103.json",w)
    write(D/"COST_LEDGER103.json",dict(id=eid,nn_timing=n,external_timing=ex,unchanged_masses=masses,independent_strength_observations=0))
    print("C08_RESULTS103",integ["rust_new"],ex,flush=True)
if __name__=="__main__":{"C07":c07,"C08":c08}[sys.argv[1]]()
