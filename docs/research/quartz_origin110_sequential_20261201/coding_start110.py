from checkpoint110 import *
import experiment110 as ex
def main():
    p=read(D/"PLAN110.json");jobs=ex.jobs();assert len(jobs)==12 and len({x["family"] for x in jobs})==12
    for f,h in p["assets"].items():assert sha(f)==h
    f=md("C01_BASELINE.md","""# C01
Freeze exact Hex7 MoHex assets, same effective prefix caps 16/24 and B32 opponent. Eight fresh development and four independent arena family starts, two roles. Keep SEQ, SKIP, Q0, SAFE; use additional selected schedule only if family-held-out supports. Same seeds and fixed suffix. Physical evaluator calls, score, wall/CPU, opponent costs distinguished. 30% P2 NN7 original anchor separate.""")
    commit("C01","Freeze fresh opening panel and exact evaluator identities",[f,D/"PLAN110.json"])
    nn=read(ROOT/"docs/research/quartz_origin107_search_20261201/NNPLAN107.json")
    a={"anchor":"A1_legacy_base","overrides":{"penalty_mode":"GatedRefreshLegacy","root_only_shaping":False,"prior_refresh_rate":0.0},"source":"scripts/controller_sweep.py:build_anchor_candidates; build_base_cfg search_profile quartz, vl_mode adaptive","source_sha":sha(ROOT/"scripts/controller_sweep.py"),"models":nn["models"],"nn_plan_sha":sha(ROOT/"docs/research/quartz_origin107_search_20261201/NNPLAN107.json"),"status":"definition and 3 evaluator byte identities verified; no claim of exact historic instantiated run or P2"}
    for m in a["models"].values():assert sha(m["path"])==m["sha256"]
    write(D/"NN_ANCHOR110.json",a)
    f=md("C02_CODEMAP.md","""# C02
Existing resident_pair102 in src/mcts/four_axis.rs supplies actual forced visits and retained102 arithmetic. Generic research binary accepts optional seq110, exclusive with paid109; native root pair chosen by existing votes/prior/tie. Python independently checks each step, root counts, cost, exact cert or surrogate branch. Historical A1_legacy_base recovered from controller_sweep.py build_anchor_candidates (GatedRefreshLegacy, root_only_shaping false, refresh rate zero); build_base_cfg sets quartz profile, adaptive virtual loss. All three prior NN7 model files present and SHA match NNPLAN107. Historical effective short-budget and paired NI protocol not yet replayed; do not identify generic bridge as A1.""")
    commit("C02","Map exact native source and recover three locked NN7 model identities",[f,D/"NN_ANCHOR110.json"])
    f=md("C03_DESIGN.md","""# C03
Native step budget max4 SAFE, max1/2/3 others; cap two per arm. Unvisited pseudo-count 1; old guard prior to all. SAFE exact full score; others partial model score. Bellman endpoint law, fixed .01 model visit price; strict tie STOP then b; machine epsilon 1e-12 on branch improvements. Actual calls tracked independently. Family-level utility Y-.01*Cown, fixed suffix reuse only for same action. Nested outer family-out candidate selection from paired real observations; compare both fixed arms and Q0, no future-outcome selection. Prospective policy freeze after dev. No training from held-out games.""")
    commit("C03","Specify bounded asymmetric algorithm, actual counterfactual and test contracts",[f])
    log=RUN/"RED110.log"
    with log.open("w") as out:r=subprocess.run([sys.executable,str(D/"experiment110.py"),"smoke","old"],cwd=ROOT,stdout=out,stderr=subprocess.STDOUT)
    assert r.returncode!=0 and "missing seq110 receipt" in log.read_text(),log.read_text()[-3000:]
    f=md("C04_EXEC.md","""# C04
Old binary109 actually fails new behavioral test at absent seq110 receipt (RED110.log), before editing Rust. Same smoke to rerun on new binary. Serial bounded dev, two roles x 8 families, all 10 arms; distinct terminal suffixes only. Arena four families, both roles, 4 or 5 policies and mirror; no unrelated lane expansion. Record every actual call, outcome and seed.""")
    commit("C04","Observe old native binary RED on new behavior before implementation",[f,D/"experiment110.py",D/"coding_start110.py"])
if __name__=="__main__":main()
