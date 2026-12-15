#!/usr/bin/env python3
"""R02: build lineage.jsonl, one line per historical candidate, rule, component or change, from the
committed sources (plan commit for Origin165-174 and v1.1.0; the local research branch for the v1.2 opt
rounds) and the read-only v1.2 history; then compare the IDs with independent counts and list the gaps."""
import collections
import json
import re
import subprocess as sp
import sys
from pathlib import Path

HOME = str(Path.home())
Q = Path(HOME) / "quantum/research"
S = Q / "quartz_v12_convergence_20261215"
R = Q / "quartz_v110_release_20261215_run"
PLAN = "bfefd9b18ab38f29e7b63efd72fa74670fe7dd95"
RESEARCH = "a1fdf4e1ae14b0d5ca2b98494e234b5e427907a4"
D = "docs/research"
OUT = Path(sys.argv[1])


def show(ref, path):
    return sp.run(["git", "show", f"{ref}:{path}"], cwd=S, capture_output=True, text=True, check=True).stdout


def ls(ref, path):
    return sp.run(["git", "ls-tree", "-r", "--name-only", ref, path], cwd=S, capture_output=True, text=True).stdout.split()


rows, gaps, findings = [], [], []


def add(**kw):
    rows.append(kw)


# Origin165 / Origin166 candidate files
for rnd, f in (("origin165", "quartz_origin165_abinitio_komi_v5eb_20261208/CANDIDATES165.json"),
               ("origin166", "quartz_origin166_coevol_arch_20261208/CANDIDATES166.json")):
    cands = json.loads(show(PLAN, f"{D}/{f}"))
    ids = sorted(cands)
    nums = sorted(int(re.sub(r"\D", "", i)) for i in ids)
    missing = sorted(set(range(1, max(nums) + 1)) - set(nums))
    if missing:
        gaps.append({"scope": rnd, "missing_ids": [f"C{m:02}" for m in missing]})
    for cid in ids:
        c = cands[cid]
        add(id=f"{rnd}:{cid}", scope=rnd, kind="candidate", name=c.get("name"),
            parents=c.get("lineage", []), assumptions=c.get("definition"), equation=c.get("equation"),
            consumer=c.get("consumer"), numbers={k: c[k] for k in ("empirical_credit",) if k in c},
            components=c.get("historical_components", []), status=c.get("implementation_status"),
            judgment=c.get("judgment"), theory_status=c.get("theory_status"), source=f"{D}/{f}@{PLAN[:12]}")

# Origin167-170 rounds without candidate files: one entry per round from its README / result.json
for rnd, d in (("origin167", "quartz_origin167_gate_remediation_20261209"), ("origin168", "quartz_origin168_switch_20261212"),
               ("origin169", "quartz_origin169_option_20261212"), ("origin170", "quartz_origin170_latency_20261213")):
    files = ls(PLAN, f"{D}/{d}")
    readme = next((f for f in files if f.endswith("README.md")), None)
    head = show(PLAN, readme).splitlines()[:6] if readme else []
    res = next((f for f in files if f.endswith("/result.json")), None)
    rj = {}
    if res:
        try:
            rj = json.loads(show(PLAN, res))
        except Exception:
            rj = {}
    add(id=f"{rnd}:round", scope=rnd, kind="round", name=(head[0].lstrip("# ").strip() if head else d),
        parents=[], assumptions=" ".join(h.strip() for h in head[1:] if h.strip())[:600] or None,
        consumer=None, numbers={k: rj[k] for k in list(rj)[:8] if isinstance(rj.get(k), (int, float, str, bool))},
        status="round_record", source=f"{D}/{d}@{PLAN[:12]}", files=len(files))

# Origin168-172 rule corpus consumed by the MathHarness weights (descendants173.jsonl)
desc = [json.loads(l) for l in show(PLAN, f"{D}/quartz_origin173_prod_release_20261214/descendants173.jsonl").splitlines() if l.strip()]
for i, r in enumerate(desc):
    add(id=f"rule:{i:04d}:{r['parent']}", scope=r["origin_round"], kind="rule", name=r["operator"],
        parents=[r["parent"]], consumer="tools/quartz174/mutate.py:compute_clone_normalized_mathharness_weights",
        numbers={"gain": r["gain"], "us": r["us"], "stops": r["stops"], "delayed_unchanged": r["delayed_unchanged"],
                 "equivalence_class_size": r["equivalence_class_size"]},
        signature=r["signature"], status="historical_rule", source=f"{D}/quartz_origin173_prod_release_20261214/descendants173.jsonl@{PLAN[:12]}")
by_round = collections.Counter(r["origin_round"] for r in desc)
ops = collections.Counter(r["operator"] for r in desc)
lin174 = json.loads(show(PLAN, f"{D}/quartz_origin174/lineage.json"))
expect = lin174["historical_corpus"]["by_origin_round"]
if dict(by_round) != expect:
    gaps.append({"scope": "rule_corpus", "expected_by_round": expect, "found_by_round": dict(by_round)})
if "cost" not in desc[0] and "sel_cost" not in desc[0]:
    findings.append({"id": "F-R02-1", "severity": "P1", "what": "mutate.py weights read r.get('sel_cost', r.get('cost', 1.0)) but the 1,392 rows carry latency as 'us'; the latency term 0.15*max(0, cost-1) is therefore always 0 and the documented latency cost never enters the MathHarness weights", "consumer": "tools/quartz174/mutate.py:compute_clone_normalized_mathharness_weights", "fix_node": "C05"})
if ops.get("teacher_transfer"):
    findings.append({"id": "F-R02-2", "severity": "P1", "what": f"{ops['teacher_transfer']} of the 1,392 rules use the operator 'teacher_transfer'; the weights give it mass although teacher-student transfer is excluded by spec invariant I9_teacher_free and by this plan", "fix_node": "C05 (exclude the operator from candidate generation, keep the rows as history)"})

# Origin171-173 component ledgers
for rnd, f, key in (("origin171", "quartz_origin171_combo_20261213/lineage171.json", "recovered_components_for_budget_alloc"),
                    ("origin172", "quartz_origin172_voi_gpu_20261213/lineage172.json", "recovered_components_for_budget_alloc_gpu"),
                    ("origin173", "quartz_origin173_prod_release_20261214/lineage173.json", "recovered_components_for_quartz_prod")):
    lj = json.loads(show(PLAN, f"{D}/{f}"))
    for k, v in lj[key].items():
        st = "removed" if k.startswith("removed") else "adopted"
        add(id=f"{rnd}:{k}", scope=rnd, kind="component", name=k, parents=[], assumptions=v,
            consumer="src/mcts/controller166.rs:choose_action_with_context" if st == "adopted" else None,
            numbers={"challenge_mixture_minus_fixed_q0q2": lj.get("challenge_mixture_minus_fixed_q0q2"),
                     "parents": lj.get("parents"), "unique_behavioral_signatures": lj.get("unique_behavioral_signatures")},
            status=st, source=f"{D}/{f}@{PLAN[:12]}")

# Origin174 candidate and salvaged components
cand174 = json.loads(show(PLAN, f"{D}/quartz_origin174/candidate.json"))
for k, v in lin174["salvaged_components"].items():
    add(id=f"origin174:salvaged:{k}", scope="origin174", kind="component", name=k, parents=[], assumptions=v,
        consumer="src/mcts/controller166.rs / src/mcts/coevol166.rs", status="adopted_in_quartz_prod",
        source=f"{D}/quartz_origin174/lineage.json@{PLAN[:12]}")
fz = cand174.get("frozen_deployment_candidate", {})
add(id="origin174:quartz_voi_lc174", scope="origin174", kind="candidate", name="QuartzVoiLc174",
    parents=["origin173:quartz_prod"], assumptions=cand174["mathharness_weights"].get("novel_construction"),
    consumer="src/mcts/controller166.rs:choose_action_with_context (QuartzVoiLc174 arm)",
    numbers={"exploratory_controller_comparison": cand174.get("exploratory_controller_comparison")},
    status="not_shipped (production controller stays quartz_prod: " + str(fz.get("controller_mode")) + ")",
    source=f"{D}/quartz_origin174/candidate.json@{PLAN[:12]}")
add(id="origin174:mathharness_weights", scope="origin174", kind="weights", name="clone-normalized operator weights",
    parents=["rule corpus 1,392"], consumer="tools/quartz174/mutate.py", numbers=cand174["mathharness_weights"]["clone_normalized_weights"],
    status="frozen_at_R05", source=f"{D}/quartz_origin174/candidate.json@{PLAN[:12]}")

# v1.1.0 changes and corrections
chg = show(PLAN, "CHANGELOG.md")
sec = chg.split("## v1.1.0", 1)[1].split("\n## ", 1)[0]
for ln in sec.splitlines():
    if ln.startswith("- "):
        add(id=f"v110:change:{len([r for r in rows if r['scope'] == 'v110'])+1:02d}", scope="v110", kind="change",
            name=ln[2:90], parents=["v1.0.1"], assumptions=ln[2:], consumer="src/mcts_server.rs (request layer)",
            status="released", source=f"CHANGELOG.md@{PLAN[:12]}")
corr = show(PLAN, "docs/production/v1.1.0/CORRECTIONS.md")
for m in re.finditer(r"^#+\s*(C\d+)[^\n]*", corr, re.M):
    add(id=f"v110:correction:{m.group(1)}", scope="v110", kind="correction", name=m.group(0).lstrip("# ")[:120],
        parents=["published v1.0.1 claims"], status="published_correction", source=f"docs/production/v1.1.0/CORRECTIONS.md@{PLAN[:12]}")
add(id="v110:G_PROD_04", scope="v110", kind="gate_status", name="HardBudget 8 ms p95",
    numbers={"first_candidate_load17_us": 7816, "release_candidate_load30_33_us": 10040},
    status="open_at_release", source=f"docs/production/v1.1.0/GATE_REPORT.md@{PLAN[:12]}")

# v1.2 opt rounds (research path F): commits, history records, GPU A/B outcomes
hist = [json.loads(l) for l in (R / "v12/history.jsonl").read_text().splitlines() if l.strip()]
commits = sp.run(["git", "log", "--format=%H %s", f"d62739947d4f..{RESEARCH}"], cwd=S, capture_output=True, text=True).stdout.splitlines()
seen = set()
for ln in commits:
    h, subj = ln.split(" ", 1)
    head = subj.split(":")[0]
    for a, b in re.findall(r"C(\d+)-C(\d+)", head):
        seen.update(range(int(a), int(b) + 1))
    for c in re.findall(r"C(\d+)", head):
        seen.add(int(c))
    add(id=f"opt:commit:{h[:8]}", scope="opt_v12", kind="change", name=subj, parents=[], consumer=None,
        status="research_only", source=f"research/quartz-v1.2-opt-20261215@{h[:12]}")
for c in sorted(set(range(1, 15)) - seen):
    gaps.append({"scope": "opt_v12", "missing_ids": [f"C{c}"], "note": "no commit, history record or report entry carries this ID"})
for h in hist:
    st = "accepted_equivalence_recorded" if h.get("accepted_equivalence") else "rejected"
    if h["tag"] in ("c14", "c14_vs_v110"):
        st = "WITHDRAWN (record kept: accepted_equivalence=true from CPU-only checks; GPU A/B 26/64 go9_cn mismatches)"
    add(id=f"opt:history:{h['tag']}", scope="opt_v12", kind="evaluation", name=h["tag"], parents=[],
        numbers={k: h.get(k) for k in ("sha256", "autosim_valRmse", "parity_mismatches_default_plus_prod",
                                       "default_instructions_ratio", "prod_instructions_ratio", "load1_median")},
        status=st, source="read-only run directory v12/history.jsonl")
for tag, n, mm in (("c5", 572, 0), ("c789", 572, 0), ("c10", 572, 0), ("c11", 572, 0), ("c14_first_form", 572, 26), ("c14r", 572, 0)):
    add(id=f"opt:gpu_ab:{tag}", scope="opt_v12", kind="evaluation", name=f"GPU-path A/B {tag} vs v1.1.0",
        numbers={"requests": n, "mismatches": mm, "visit_probs_requested": False}, status="recorded",
        source="docs/production/v1.2.0/OPTIMIZATION_REPORT.md@a1fdf4e1")
findings.append({"id": "F-R02-3", "severity": "P1", "what": "the GPU-path A/B never requested visit_probs (include_visit_probs absent), so the field compared as missing==missing on both sides; the 0-mismatch results above do not cover visit distributions", "fix_node": "C03/C05"})
findings.append({"id": "F-R02-4", "severity": "P2", "what": "the opt history has no C6 (commits jump from C5 to C7); recorded as a gap, not reconstructed", "fix_node": "R02 (recorded)"})

OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
summary = {"rows": len(rows), "by_scope": dict(collections.Counter(r["scope"] for r in rows)),
           "by_kind": dict(collections.Counter(r["kind"] for r in rows)), "rule_operators": dict(ops),
           "rule_rounds": dict(by_round), "rule_rounds_expected": expect, "gaps": gaps, "findings": findings}
print(json.dumps(summary, indent=1, ensure_ascii=False))
