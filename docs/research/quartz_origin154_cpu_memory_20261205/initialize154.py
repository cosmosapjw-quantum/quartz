"""Initialize154 from exact published153 evidence without rewriting history."""

from common154 import *
import harness154 as H

assert git("rev-parse", "HEAD") == BASE
assert git("branch", "--show-current") == BR
assert not (D / "MATHHARNESS154.json").exists()
old = read(PD / "RESURRECTION153.json")
parent_h = read(PD / "MATHHARNESS153.json")
assert len(old["candidates"]) == 1011 and len(parent_h["candidates"]) == 20
records = [
    {
        "context_id": "resurrection153:" + str(i),
        "record": c,
        "source_sha256": sha(PD / "RESURRECTION153.json"),
    }
    for i, c in enumerate(old["candidates"])
]
for name, c in parent_h["candidates"].items():
    records.append(
        {
            "context_id": "origin153:" + name,
            "record": c,
            "source_sha256": sha(PD / "MATHHARNESS153.json"),
            "reuse_route": "preserve_component_and_remap_to_CPU_or_decision_contract",
            "negative_and_zero_evidence_retained": True,
        }
    )
write(
    D / "RESURRECTION154.json",
    {
        "schema": "origin154_contextual_resurrection/v1",
        "parent_head": BASE,
        "records": records,
        "record_count": len(records),
        "parent_registry_sha256": sha(PD / "RESURRECTION153.json"),
        "parent_harness_sha256": sha(PD / "MATHHARNESS153.json"),
        "reused_route_catalog": old["route_catalog"],
        "new_routes": [
            "CPU threshold and debt accounting",
            "data-trained query admission",
            "alias-aware action-gap distillation",
            "fresh component evaluation",
        ],
        "all_whole_candidates_rerun": False,
        "identity_policy": "Preserve source context and source bytes; literal candidate IDs alone do not imply semantic identity.",
    },
)
write(
    D / "PARENT153.json",
    {
        "head": BASE,
        "tree": git("rev-parse", BASE + "^{tree}"),
        "final_status_sha256": sha(PD / "FINAL_STATUS153.json"),
        "harness_sha256": sha(PD / "MATHHARNESS153.json"),
        "native_binary_sha256": sha(PRUN / "mcts_demo153"),
        "scientific_plan_sha256": sha(PD / "PLAN153.json"),
        "original_failures_retained": True,
    },
)
prior_readback = Path(
    "/home/cosmosapjw/Dropbox/personal_projects/quartz_origin153_demand_memory_backups/READBACK-C10.json"
)
assert read(prior_readback)["head"] == BASE
(D / "PARENT_RESTORE153.json").write_bytes(prior_readback.read_bytes())
H.update(
    "R01",
    {
        "id": "N154-R01",
        "name": "CPU-debt-aware resource-price frontier",
        "lineage": ["N153-R08"],
        "route": "CPU_comparator",
        "novelty_scope": "new application to native threshold crossing and client gate tax",
    },
    "derived",
    D / "R01.md",
)
write(
    RUN / "STATE154.json",
    {
        "objective": "Complete ten theory then ten coding stages with real code/training/games and stage publication/backup.",
        "base": BASE,
        "criteria": [
            {
                "id": "tracer",
                "status": "pending",
                "check": "native154 protocol executes CPU-governed legal search and gate-off preserves resident state",
            },
            {
                "id": "theory",
                "status": "in_progress",
                "check": "R01–R10 derived/scoped artifacts, numerical checks, independent review, freeze",
            },
            {
                "id": "science",
                "status": "pending",
                "check": "fresh disjoint panel, actual fits and games, raw costs and outcomes reconciled",
            },
            {
                "id": "publication",
                "status": "in_progress",
                "check": "20 stages/drift/publication identities with exact remote HEAD",
            },
            {
                "id": "restore",
                "status": "pending",
                "check": "backup-only exact HEAD/tree/data restore and copied executable/model query",
            },
        ],
        "evidence_log": [
            {"event": "parent_verified", "head": BASE, "worktree_clean": True}
        ],
        "next": "R02 evidence reuse and candidate genealogy",
    },
)
print(
    "INITIALIZED154",
    json.dumps(
        {
            "prior_context_records": len(records),
            "parent": BASE,
            "prior_candidates": len(parent_h["candidates"]),
        }
    ),
    flush=True,
)
