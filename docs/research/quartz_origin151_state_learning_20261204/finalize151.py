"""Finalize the authorized Origin151 cycle, then publish one cumulative checkpoint."""

import re
from common151 import *
from harness151 import update, PATH


def finalize():
    verify_static()
    required = [
        "REPORT151.md",
        "NEXT151.md",
        "SCORECARD151.json",
        "NORMALIZED_OUTCOMES151.json",
        "CANDIDATE_STATUS151.json",
        "DRIFT_FINAL151.json",
        "CODE_REVIEW151.md",
        "CODE_REVIEW151.json",
        "ENGINE_IDENTITY151.json",
        "WEIGHT_UPDATE151.json",
        "BACKUP_READBACK_C09.json",
        "OUTCOME_BOUNDS151.svg",
        "OUTCOME_BOUNDS151.png",
        "FIGURE_PROVENANCE151.json",
        "C10.md",
    ]
    assert all((D / p).is_file() for p in required)
    expected = (
        ["P00"]
        + [f"R{i:02d}" for i in range(1, 11)]
        + [f"C{i:02d}" for i in range(1, 10)]
    )
    journal = [json.loads(x) for x in (D / "STAGES151.jsonl").read_text().splitlines()]
    assert [x["stage"] for x in journal] == expected
    checked = []
    for line in (D / "CODE_REVIEW151.md").read_text().splitlines():
        m = re.match(r"^\| ((?:src/|scripts/|D/)[^|]+) \| ([0-9a-f]{64}) \|$", line)
        if not m:
            continue
        rel = m[1].replace(" (untracked)", "")
        path = D / rel[2:] if rel.startswith("D/") else ROOT / rel
        assert sha(path) == m[2], str(path)
        checked.append({"path": str(path.relative_to(ROOT)), "sha256": m[2]})
    assert len(checked) == 18
    c = next(
        x for x in read(D / "CANDIDATES151.json")["candidates"] if x["id"] == "N151-20"
    )
    event = "C10:" + sha(D / "C10.md")
    prior = read(PATH)
    if event not in prior["evidence_ledger"]:
        update("C10", c, event, "implementation_verified", D / "C10.md", 0.1)
    else:
        e = prior["evidence_ledger"][event]
        assert e["candidate"] == "N151-20" and e["sha256"] == sha(D / "C10.md")
    h = read(PATH)
    assert len(h["candidates"]) == 20 and len(h["stage_history"]) == 20
    assert (
        abs(sum(x["proposal_weight"] for x in h["candidates"].values()) - 1.0) < 1e-12
    )
    assert all(
        (D / "harness_snapshots" / (x + ".json")).is_file()
        for x in expected[1:] + ["C10"]
    )
    sc = read(D / "SCORECARD151.json")
    results = {
        "schema": "origin151_final_results_v1",
        "client_date": "2026-12-04",
        "timezone": "Asia/Seoul",
        "scope": "One R01-R10 theory cycle followed by C01-C10 coding cycle; no automatic next research cycle",
        "branch": BR,
        "base": BASE,
        "binary_sha": sha(RUN / "mcts_demo151"),
        "counts": sc["counts"],
        "native_full": sc["native_full"],
        "native_fresh_sensitivity": sc["native_fresh_sensitivity"],
        "native_family_cards": sc["native_family_cards"],
        "nn7": sc["nn7"],
        "external_by_arm": sc["external_by_arm"],
        "decisions": {
            "native": "B retained as default comparison; LC151 repair retained but not promoted above B",
            "NN7_search": "C3LI scoped positive exploratory search result",
            "NN7_learning": "teacher benefit unresolved",
            "native_cost": "23/23 routes baseline; no new route strength evidence",
            "external": "four no-opponent-search opening conversions; 17 censors and 3 MoHex failures kept",
            "next_cycle": "proposed NEXT151, not executed",
        },
        "evidence_scope": sc["limitations"],
        "independent_review": {
            "verdict": "Caution",
            "blocking_findings": 0,
            "head": "e1dec735c4a7985c1680126a7fa0780798706bc6",
            "source_hashes_rechecked": checked,
            "aggregation": "Parent receipt reconciliation, not part of the independent source review",
        },
        "mathharness": {
            "sha256": sha(PATH),
            "candidates": 20,
            "stage_snapshots": 20,
            "purpose": h["purpose"],
            "weights": {k: v["proposal_weight"] for k, v in h["candidates"].items()},
            "primary_empirical_delta": read(D / "WEIGHT_UPDATE151.json")["updates"][
                "LC151_native_primary"
            ]["priority_score"],
        },
        "artifacts": {p: sha(D / p) for p in required},
        "sources": sc["sources"],
        "backup": {
            "pre_final_restore": read(D / "BACKUP_READBACK_C09.json"),
            "final_required_receipt": str(BACKUP / "READBACK-C10.json"),
            "final_receipt_scope": "Exact final C10 head/tree and complete data readback performed after this commit; external receipt avoids self-referential commit",
            "retention": "Same-cycle superseded cumulative bundles only; unique payloads/manifests/old branches retained",
            "standalone": False,
            "requires_base": BASE,
            "cloud_sync_claim": False,
        },
    }
    write(D / "RESULTS151.json", results)
    lines = [
        "# Origin151 단계 색인",
        "",
        "한 회차의 이론10단계와 코딩10단계. 각 단계마다 새 project application, evidence-typed MathHarness snapshot, commit/push 및 검증된 누적 backup을 남겼다.",
        "",
        "| 단계 | 수행 내용 | 새 후보 |",
        "|---|---|---|",
    ]
    cats = {c["stage"]: c for c in read(D / "CANDIDATES151.json")["candidates"]}
    for stage in expected[1:] + ["C10"]:
        p = D / (stage + ".md")
        title = p.read_text().splitlines()[0].lstrip("# ")
        lines.append(
            f"| [{stage}]({stage}.md) | {title} | {cats[stage]['id']} — {cats[stage]['title']} |"
        )
    lines += [
        "",
        "각 후보의 실제 구현 상태는 CANDIDATE_STATUS151.json을 따른다. 단계의 도입이 곧 성능 개선을 뜻하지 않는다.",
        "",
        "사전 P00 scope와21회 publication receipt의 원본은 STAGES151.jsonl 및 backup PUBLICATION151.jsonl에 연결된다.",
    ]
    (D / "STAGE_INDEX151.md").write_text("\n".join(lines) + "\n")
    # Check formatting before checkpoint appends the committed stage journal.
    git("add", "--", str(D.relative_to(ROOT)))
    git("diff", "--cached", "--check")
    print(
        "FINAL_CONTRACT",
        json.dumps(
            {
                "reviewed_sources": len(checked),
                "candidate_count": len(h["candidates"]),
                "counts": sc["counts"],
                "harness_sha": sha(PATH),
                "result_sha": sha(D / "RESULTS151.json"),
                "top_proposal_weights": sorted(
                    results["mathharness"]["weights"].items(), key=lambda x: -x[1]
                )[:5],
            }
        ),
        flush=True,
    )
    return checkpoint(
        "C10", "Publish completed theory coding cycle and final reproducible handoff"
    )


if __name__ == "__main__":
    finalize()
