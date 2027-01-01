"""Initialize155 from immutable154 context and actual final empirical priorities."""

from common155 import *
import harness155 as H

assert git("rev-parse", "HEAD") == BASE
assert git("branch", "--show-current") == BR
assert not (D / "MATHHARNESS155.json").exists()
old = read(PD / "RESURRECTION154.json")
parent_h = read(PD / "MATHHARNESS154.json")
assert old["record_count"] == 1031 and len(parent_h["candidates"]) == 20
records = list(old["records"])
for name, candidate in parent_h["candidates"].items():
    records.append(
        {
            "context_id": "origin154:" + name,
            "record": candidate,
            "source_sha256": sha(PD / "MATHHARNESS154.json"),
            "reuse_route": "causal_observation_or_guarded_learning_component",
            "negative_and_zero_evidence_retained": True,
        }
    )
write(
    D / "RESURRECTION155.json",
    {
        "schema": "origin155_contextual_resurrection/v1",
        "parent_head": BASE,
        "records": records,
        "record_count": len(records),
        "parent_registry_sha256": sha(PD / "RESURRECTION154.json"),
        "parent_harness_sha256": sha(PD / "MATHHARNESS154.json"),
        "parent_empirical_components": len(parent_h["components"]),
        "parent_empirical_events": sum(
            v["kind"] == "empirical" for v in parent_h["evidence"].values()
        ),
        "all_whole_candidates_rerun": False,
        "scope": "Retain every inherited contextual record and add20 actual final154 candidates; not independent trials.",
        "new_routes": [
            "causal resident metadata and paid native gate",
            "deterministic revival of cold memory",
            "affine-head CE curvature with hinge first-kink guard",
        ],
    },
)
write(
    D / "PARENT154.json",
    {
        "head": BASE,
        "tree": git("rev-parse", BASE + "^{tree}"),
        "harness_sha256": sha(PD / "MATHHARNESS154.json"),
        "results_sha256": sha(PD / "RESULTS154.json"),
        "review_sha256": sha(PD / "EVIDENCE_REVIEW154.json"),
        "native_binary_sha256": sha(PRUN / "mcts_demo154"),
        "plan_sha256": sha(PD / "PLAN154.json"),
        "original_failures_retained": True,
    },
)
parent_receipt = Path(
    "/home/cosmosapjw/Dropbox/personal_projects/quartz_origin154_cpu_memory_backups/FINAL_COMPLETION154.json"
)
assert read(parent_receipt)["head"] == BASE
(D / "PARENT_RESTORE154.json").write_bytes(parent_receipt.read_bytes())
H.update(
    "R01",
    {
        "id": "N155-R01",
        "name": "signed-opportunity bottleneck under feature coarsening",
        "lineage": ["N154-C10"],
        "route": "causal_observation",
        "novelty_scope": "155 attainable lower bound for every old-feature-measurable routing policy; general VOI principles are reused",
    },
    "derived",
    D / "R01.md",
)
write(
    RUN / "STATE155.json",
    {
        "objective": "Complete R01–R10 then C01–C10 with actual causal-memory code, fits, games, verified stage publication and final restoration.",
        "base": BASE,
        "criteria": [
            {
                "id": "tracer",
                "status": "pending",
                "check": "fused causal header/gate/search with immutable resident on bypass",
            },
            {
                "id": "theory",
                "status": "in_progress",
                "check": "ten theory stages with scoped novelty, derivations and independent checks",
            },
            {
                "id": "science",
                "status": "pending",
                "check": "fresh panel, real fits and compatible engines, paid costs and honest outcome reconciliation",
            },
            {
                "id": "publication",
                "status": "in_progress",
                "check": "20 stage commits, backups, remote HEAD checks and drift records",
            },
            {
                "id": "restore",
                "status": "pending",
                "check": "final backup-only Git/data/native/external restoration",
            },
        ],
        "evidence_log": [{"event": "parent_verified", "head": BASE, "clean": True}],
        "next": "R02 reuse and sharp robust feature-value bound",
    },
)
print(
    "INITIALIZED155",
    json.dumps(
        {
            "parent": BASE,
            "inherited_records": len(records),
            "parent_empirical_events": 12,
            "parent_components": 3588,
        }
    ),
    flush=True,
)
