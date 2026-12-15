#!/usr/bin/env python3
"""R01 structural check of contract.json against the inventory and the spec: lanes and families, models,
profiles, outcomes with denominators, and disjoint seed ranges (new ranges against each other and against
the excluded prior ranges)."""
import json
import re
import sys
from pathlib import Path

RUN = Path.home() / "quantum/research/quartz_v12_convergence_20261215_run"
c = json.loads((RUN / "attempt-1/R01/contract.json").read_text())
inv = json.loads((RUN / "attempt-1/N00/inventory.json").read_text())
res = {"schema": "quartz_v12conv_r01_check/1", "checks": {}}
ck = res["checks"]
lanes = c["lanes"]
ck["nine_lanes"] = len(lanes) == 9 and len(set(lanes)) == 9
fam_lanes = [l for v in c["families"].values() for l in v]
ck["seven_families_partition_lanes"] = len(c["families"]) == 7 and sorted(fam_lanes) == sorted(lanes)
ck["models_match_inventory"] = all(inv["models"][m["file"]]["sha256"] == m["sha256"]
                                   for k, m in c["models"].items() if isinstance(m, dict))
ck["two_profiles_fixed"] = set(c["deployment_profiles"]) >= {"P_compat", "P8"}
ck["outcomes_have_decisions"] = all("decision" in v for v in c["outcomes"].values())
ck["direct_arena_denominator"] = c["outcomes"]["O5_direct_strength"]["denominator"].startswith("9 lanes x 96 openings x 2 colours = 1,728")


def rng(s):
    m = re.match(r"(\d+)-(\d+)", s)
    return (int(m.group(1)), int(m.group(2))) if m else (int(s), int(s))


new = {k: rng(v) for k, v in c["data_ids"]["new_seed_ranges"].items()}
prior = []
for s in c["data_ids"]["excluded_prior_seed_ranges"]:
    for part in re.findall(r"\d+(?:-\d+)?", s.split("(")[0]):
        prior.append(rng(part))
overlap = []
names = list(new)
for i, a in enumerate(names):
    for b in names[i + 1:]:
        (a0, a1), (b0, b1) = new[a], new[b]
        if a0 <= b1 and b0 <= a1:
            overlap.append([a, b])
    for p0, p1 in prior:
        if new[a][0] <= p1 and p0 <= new[a][1]:
            overlap.append([a, f"prior {p0}-{p1}"])
ck["seed_ranges_disjoint"] = not overlap
res["overlaps"] = overlap
res["new_seed_ranges"] = new
res["prior_ranges"] = prior
ck["excluded_methods_listed"] = len(c["excluded_methods"]) == 3
ck["new_candidate_present"] = c["new_candidate"]["id"] == "K-R01"
res["pass"] = all(ck.values())
print(json.dumps(res, indent=1))
sys.exit(0 if res["pass"] else 1)
