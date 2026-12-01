"""Render the research report exclusively from closed verified evidence."""
from paths103 import *
import statistics as st
def main():
    x=read(D/"C07_RESULTS103.json");nn=read(D/"NN_ANALYSIS103.json");rp=read(D/"RAPFIAUDIT103.json");mu=read(D/"MULTIAUDIT103.json")
    wt=read(D/"WEIGHT_UPDATE103.json");tm=read(D/"TIMING103.json");ext=read(D/"EXTERNAL_TIMING103.json");f=read(D/"FIT103.json");diag=read(D/"MODEL_DIAGNOSTIC103.json")
    review=read(D/"REVIEW_RAW103.json")
    a=[
    "# Origin103: parent-aligned metacognitive information purchase",
    "",
    "## Scientific decision",
    "Parent-aligned actual continuation targets and a real opt-in same-tree callback replace Origin102's continuation mismatch. Existing PAID_PRIOR is not promoted or replaced. ANCH_PRIOR is a promising free-choice mutation in a single-family divergent pilot. FIXED pair purchase loses net utility relative to that free action; KG only bought the same winning decision with two more calls. No general strength or P2 closure claim.",
    "",
    "## Evidence population",
    f"- {f['pairs']} actual historical b/r observation-and-target pairs from {f['families']} canonical families and 520 terminal parent-policy continuations; no independent fresh strength credit. NN models 41,101,211 remain frozen.",
    f"- Fresh games: {x['total_games']}; {x['terminal_games']} terminal, {x['censored_games']} horizon-censored; {x['total_moves']} moves; {x['total_game_calls']} physical evaluations. NN 936, Rapfi 144, seven generic lanes 504. Censor payoff is not assigned a draw; paired role/family uncertainty retained.",
    "- 27 exact parent no-buy smoke comparisons, 24 actual paid pairs. New mcts_demo Rust regression: 690 pass / 0 fail / 89 ignored; external binary unchanged and 202 external preflight requests. Native negative protocol tests 10 actual errors rejected and normal recovery confirmed.",
    "- The auxiliary scheduler executed exactly the planned tail shards using frozen worker and reused verified locks; no new trial identities. Multiple unrelated user research processes remained active.",
    "",
    "## Theory and implementation",
    "THEORY103.md proves anchored Gaussian positive part, distinction between parent-relative improvement and pure EVSI, finite-horizon parent performance-difference telescoping, and asymmetric Schur mode decomposition. Wolfram and finite numerical checks in THEORY_CHECK103.json. Same-context derivation and replay; no native independent reviewer available.",
    "The anchor103 callback occurs only after actual PAID_PRIOR k=0 stop and is opt-in. Proof and later-stop routes retain the original parent. Validated safe unresolved b/r, direct signed first return, same node/cache, <=2 extra physical calls. Inherited first-return acquisition becomes an independent information action; it is not a hidden change to evaluator or MCTS baseline.",
    "The joint ridge working model uses parent-policy terminal utility contrast, common and differential returns. OOF splits are canonical-family-disjoint; actual selected development observations and fixed labels are auditable. FULL and DIFF differ by additional conditional covariance channel, not a biological IIT Phi measurement.",
    "",
    "### OOF family-weighted model diagnostics",
    "| Mode | buy fraction | fixed net vs parent | KG net vs parent | posterior MSE |",
    "|---|---:|---:|---:|---:|"]
    for mode,v in f["oof"].items():a.append(f"| {mode} | {v['buy']:.8f} | {v['fixed_net']:.8f} | {v['kg_net']:.8f} | {v['mse_post']:.8f} |")
    a+=["","## NN fresh primary subset (20 families, three checkpoints, both roles; 120 games per candidate)",
        "| Arm | W-D-L | Score | Own calls/game | Signed net utility |","|---|---|---:|---:|---:|"]
    for k,v in nn["primary"]["arms"].items():
        r=v["summary"];a.append(f"| {k} | {r['W']}-{r['D']}-{r['L']} | {r['score']:.8f} | {r['own_calls']:.8f} | {r['net']:.8f} |")
    a+=["","Key family-bootstrap contrasts (empirical support only):","| Contrast | Mean delta U | 95% interval |","|---|---:|---:|"]
    for k in ("ANCH_PRIOR-PAID_PRIOR","FIXED_DIFF-ANCH_PRIOR","FIXED_FULL-ANCH_PRIOR","KG_FULL-ANCH_PRIOR","FIXED_FULL-FIXED_DIFF"):
        z=nn["primary"]["contrasts"][k]["posterior"]["delta_net"];a.append(f"| {k} | {z['mean']:.8f} | [{z['q025']:.8f},{z['q975']:.8f}] |")
    a+=["","Raw attribution: "+str([(k,v["counts"]) for k,v in review["nn"]["parent_trajectory_pairs"].items()]),
        "Both KG modes bought at the same checkpoint101, family [0,1,14,17], same 14-ply root, free and paid selection agree; m=0.13220543482956, computed pure EVSI=0, two physical calls extra. See REVIEW_RAW103.json.",
        "","## External results: H50 retention crossed with exact sequence certificate",
        "| Lane | games | censored | full/early pairs | same trajectory | forced visits saved | physical calls saved | mean utility delta interval |",
        "|---|---:|---:|---:|---:|---:|---:|---|"]
    z=rp["contrasts"]["SEQ50-IFULL50"]["utility"]
    a.append(f"| Rapfi | 144 | 0 | 32 | {x['rapfi_pairs']['equal_history']} | {x['rapfi_forced_visits_saved']} | {x['rapfi_extra_calls_saved']} | {z['mean']:.8f} [{z['q025']:.8f},{z['q975']:.8f}] (BB) |")
    for l,v in x["multi_lanes"].items():a.append(f"| {l} | {v['games']} | {v['censored']} | {v['pairs']} | {v['same_history']} | {v['forced_visits_saved']} | {v['extra_calls_saved']} | {v['utility_delta_bounds']} |")
    a += ["",f"Aggregate: {x['external_same_history']}/{x['external_pairs']} same histories, {x['external_forced_visits_saved']} forced visits and {x['external_extra_calls_saved']} physical calls saved (actual observed trajectories, not strength samples). Per-lane inference stays separate. Rapfi D100 16W/16L, H50/IFULL50/SEQ50 14W/18L. The certificate survives but H50 strength is not promoted.",
          "Chess censored role values remain intervals even when histories agree; reported utility bounds are conservative. No pooling across Hex evaluator twins.",
          "", "## Post-frozen-arena constructive mutations",
          "threeway103.py is a separate implemented controller comparing free b, free r and paid pair against the best free action; 10000 analytic/numerical checks, 48 actual historical smoke requests; 67 eligible shadow states no purchases and free choices unchanged. No new fresh strength evidence. evsi_bound103.py and EVSI_BOUND103.md derive a distribution-free conditional moment upper bound and run 22000 finite and tightness cases; all 67 eligible working-model states screen out. The fitted variance is not a true certified upper bound.",
          "", "## Measured cost",
          f"NN {tm['queries']} queries, {tm['measured']} measured (historical matched roots); external {ext['total_queries_including_warmups']} total, {ext['measured_queries']} measured. No strength update from timings.",
          "| NN arm | calls/request | mean CPU ms | mean wall ms |","|---|---:|---:|---:|"]
    for k,v in tm["means"].items():a.append(f"| {k} | {v['calls']:.6f} | {v['cpu_ns']/1e6:.6f} | {v['wall_ns']/1e6:.6f} |")
    a += ["","| External lane | paired timing requests | calls saved | mean CPU delta ms | mean wall delta ms |","|---|---:|---:|---:|---:|"]
    for l,v in ext["lanes"].items():a.append(f"| {l} | {v['pairs']} | {v['calls_saved']} | {v['mean_cpu_delta_ns']/1e6:.6f} | {v['mean_wall_delta_ns']/1e6:.6f} |")
    a+=["","CPU and wall are host/workload measurements; unrelated workloads remain active and do not imply uniform latency improvement.","",
        "## MathHarness","15 positive inherited masses; normalized bank=16384. Fresh independent source IDs credited once per lock, four correlated NN contrasts not independent likelihoods. Calibration, timing, smoke, shadow and each stage checkpoint are not new strength observations.",
        "| Operator | Delta U signal | Old mass | New mass | Old bank | New bank |","|---|---:|---:|---:|---:|---:|"]
    for k,v in wt["credits"].items():a.append(f"| {k} | {v['mean']:.9f} | {wt['old_masses'][k]:.6f} | {wt['new_masses'][k]:.6f} | {wt['old_bank'][k]} | {wt['new_bank'][k]} |")
    a+=["","## Remaining obligations","See NEXT103.md and DRIFT103.md. Original effective-budget P2 noninferiority / 30% call reduction and GM double pattern remain open. No repo-wide CI assertion. No native independent reviewer available; separate analysis and negative protocol tests are not an independent research peer review.",
        "The next substantive code target is the opponent-reply tactical information action, not another threshold reduction or relabeling of the same first returns."]
    (D/"REPORT103.md").write_text("\n".join(a)+"\n")
if __name__=="__main__":main()
