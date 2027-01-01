"""Close research allocation and reporting without re-crediting any experiment."""

import hashlib
import json
import math
from common154 import BACKUP, BASE, BR, D, ROOT, RUN, git, read, sha, write
import harness154 as H


def canonical(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def prepare():
    expected_stages = [f"R{i:02}" for i in range(1, 11)] + [
        f"C{i:02}" for i in range(1, 10)
    ]
    assert git("rev-parse", "HEAD") == "db588b85d6a89c797010f82a524ca353d7278438"
    stages = [json.loads(s) for s in (D / "STAGES154.jsonl").read_text().splitlines()]
    publications = [
        json.loads(s)
        for s in (BACKUP / "PUBLICATION154.jsonl").read_text().splitlines()
    ]
    assert [s["stage"] for s in stages] == expected_stages
    assert [s["stage"] for s in publications] == expected_stages
    assert publications[-1]["remote"] == git("rev-parse", "HEAD")
    review = read(D / "EVIDENCE_REVIEW154.json")
    assert (
        sha(D / "EVIDENCE_REVIEW154.json")
        == "df6cde479cf74fef3850c3f3f093164e36a3b7978694f21eef87bd34ac0f51ce"
    )
    assert (
        sha(D / "MUTATION_CLOSE154.json")
        == "a6ff64bd3c261044830155a1366dd7ce532e75d043f7f054fa5b8e43405d68f9"
    )
    restoration = read(D / "RESTORE_REHEARSAL154.json")
    assert (
        sha(D / "RESTORE_REHEARSAL154.json")
        == "6c4579458f62c20e490777a2fe16a21189687b1909657d758a16f72774eb1593"
    )
    assert restoration["status"] == "implementation_verified"
    assert restoration["head"] == git("rev-parse", "HEAD")
    assert read(BACKUP / "RESTORE_EXECUTION-C09.json")["exit_code"] == 0
    gradient = read(RUN / "gradient_replay154/SUMMARY154.json")
    assert gradient["status"] == "completed" and gradient["fits_reconstructed"] == 184
    for name in ("C10.md", "NEXT154.md", "SHIPPING154.md"):
        assert (D / name).is_file() and "{{" not in (D / name).read_text()
    template_path = RUN / "closure154/REPORT_INPUT154.md"
    template = template_path.read_text()
    assert template.count("{{HARNESS_TABLE}}") == 1
    assert template.count("{{RESTORE}}") == 1
    before_sha = sha(H.PATH)
    before = read(H.PATH)
    assert len(before["candidates"]) == 19
    assert [s["stage"] for s in before["stage_history"]] == expected_stages
    empirical = {
        k: v for k, v in before["evidence"].items() if v["kind"] == "empirical"
    }
    assert len(empirical) == review["empirical_events"] == 12
    assert len(before["components"]) == review["context_components"] == 3588
    assert canonical(empirical) == review["canonical_empirical_evidence_sha256"]
    assert canonical(before["components"]) == review["canonical_components_sha256"]
    candidate = next(
        c
        for c in read(D / "MUTATION_CLOSE154.json")["candidates"]
        if c["id"] == "N154-C10"
    )

    H.update("C10", candidate, "numerically_checked", D / "C10.md")

    h = read(H.PATH)
    assert len(h["candidates"]) == 20 and len(h["stage_history"]) == 20
    assert [s["stage"] for s in h["stage_history"]] == expected_stages + ["C10"]
    final_empirical = {
        k: v for k, v in h["evidence"].items() if v["kind"] == "empirical"
    }
    assert canonical(final_empirical) == canonical(empirical)
    assert canonical(h["components"]) == canonical(before["components"])
    weights = {k: v["proposal_weight"] for k, v in h["candidates"].items()}
    max_priority = max(v["log_priority"] for v in h["candidates"].values())
    z = math.fsum(
        math.exp(v["log_priority"] - max_priority) for v in h["candidates"].values()
    )
    expected = {
        k: 0.8 * math.exp(v["log_priority"] - max_priority) / z + 0.2 / 20
        for k, v in h["candidates"].items()
    }
    assert all(abs(weights[k] - expected[k]) < 1e-15 for k in weights)
    assert abs(math.fsum(weights.values()) - 1.0) < 1e-15
    assert h["candidates"]["N154-C10"]["log_priority"] == 0
    check = {
        "schema": "origin154_final_harness_check/v1",
        "status": "implementation_verified",
        "source_harness_sha256": before_sha,
        "final_harness_sha256": sha(H.PATH),
        "independent_review_sha256": sha(D / "EVIDENCE_REVIEW154.json"),
        "candidates": 20,
        "stage_history": 20,
        "empirical_events": 12,
        "context_components": 3588,
        "canonical_empirical_evidence_sha256": canonical(final_empirical),
        "canonical_components_sha256": canonical(h["components"]),
        "new_empirical_events_in_C09_C10": 0,
        "sum_weights": math.fsum(weights.values()),
        "normalization": "0.8 softmax(log_priority) + 0.2/20",
        "candidates_final": {
            k: {
                "log_priority": v["log_priority"],
                "initial_log_priority": v["initial_log_priority"],
                "proposal_weight": v["proposal_weight"],
            }
            for k, v in h["candidates"].items()
        },
        "scope": "C09/C10 candidate extension and normalization only; no repeat scientific audit or experiments",
    }
    write(D / "FINAL_HARNESS_CHECK154.json", check)
    rows = [
        "| 복합 경로에 배정한 후보 | 최종 log-priority | 최종 proposal weight |",
        "|---|---:|---:|",
    ]
    labels = {"N154-R03": "M 경로", "N154-R05": "G 경로", "N154-R04": "D 학습 경로"}
    for key, label in labels.items():
        c = h["candidates"][key]
        rows.append(
            f"| {key} ({label}) | {c['log_priority']:+.9f} | {c['proposal_weight']:.9f} |"
        )
    remaining = math.fsum(w for key, w in weights.items() if key not in labels)
    rows.append(f"| 나머지 17개 후보 합 | 각 후보 기록 유지 | {remaining:.9f} |")
    rows.append(
        "\n전체20개 개별 값과 검증은 FINAL_HARNESS_CHECK154.json 및 MATHHARNESS154.json에 있다. "
        "C09/C10에서 empirical ledger12건·component3,588건의 canonical SHA는 독립 검토 당시와 같고, "
        "새 후보로 인한 normalization만 바뀌었다. 가중치 합은1이다."
    )
    a = restoration["asset_restore"]
    restore_text = (
        "C09 실제 backup-only rehearsal은 exit0으로 완료했다. HEAD `"
        + restoration["head"]
        + "`와 tree `"
        + restoration["tree"]
        + f"`를 빈 Git 저장소에 복원했다. {restoration['data_paths_restored']:,}개 RUN 경로를 materialize하고 "
        + f"과거 버전을 포함한 {restoration['cas_objects_checked']:,}개 고유 CAS 객체를 모두 byte-hash 검증했다. "
        + f"고유 보존 데이터는 {restoration['historical_union_unique_bytes']:,} bytes다. "
        + "241개 asset source 경로와35개 runtime 경로의 바이트·크기·mode를 확인했고, 실제154 D 모델을 쓴 "
        + "native6개 기계적 query와 외부8개 route의9개 합법 decision을 복사본에서 실행했다. "
        + "이 검사는 새 학습이나 새 과학 대국을 추가하지 않는다. "
        + "실제 receipt는 RESTORE_REHEARSAL154.json에 보존했다. 최종 C10 snapshot의 같은 복원은 "
        + "게시 후 별도로 실행하며 외부 READBACK-C10.json과 FINAL_COMPLETION154.json이 그 실제 결과를 기록한다."
    )
    assert a["source_paths_materialized"] == 241 and a["runtime_paths_verified"] == 35
    report = template.replace("{{HARNESS_TABLE}}", "\n".join(rows)).replace(
        "{{RESTORE}}", restore_text
    )
    assert "{{" not in report and "}}" not in report
    (D / "REPORT154.md").write_text(report)
    write(
        D / "FINAL_REPORT_REVIEW154.json",
        {
            "schema": "origin154_final_report_review/v1",
            "scientific_review_sha256": sha(D / "EVIDENCE_REVIEW154.json"),
            "review_scope": "Independent narrow editorial comparison against already-reconciled evidence; no new experiment",
            "implemented_corrections": [
                "P2 unestablished and P3 untested distinguished",
                "cell-native wait4 plus in-cell client CPU boundary explicit",
                "post-outcome composite candidate mapping distinct from frozen score rule",
                "8832 steps and 17664 objective/norm scalars distinguished",
                "raw game counts distinct from eligible family-macro completion interval",
            ],
            "remaining_placeholders": 0,
            "report_sha256": sha(D / "REPORT154.md"),
        },
    )
    status = {
        "schema": "origin154_prepublication_final_status/v1",
        "status": "science_complete_final_C10_publication_and_readback_next",
        "branch": BR,
        "base": BASE,
        "prepared_from_head": git("rev-parse", "HEAD"),
        "theory_stages_completed": 10,
        "coding_stage_artifacts_completed": 10,
        "published_stages_at_construction": 19,
        "counts": {
            "families": 6,
            "native_lanes": 23,
            "panel_roots": 1150,
            "cost_cells": 2944,
            "cost_queries": 10304,
            "fixed_logical_equal_contrasts": 1472,
            "teacher_reference_records": 3312,
            "primary_fits": 184,
            "primary_optimizer_updates": 8832,
            "native_games": 368,
            "external_games": 76,
            "separate_gradient_reconstructions": 184,
            "reconstructed_named_tensors": 52992,
        },
        "evidence": {
            name: sha(D / name)
            for name in (
                "PLAN154.json",
                "RESULTS154.json",
                "EVIDENCE_REVIEW154.json",
                "FINAL_HARNESS_CHECK154.json",
                "RESTORE_REHEARSAL154.json",
                "REPORT154.md",
                "NEXT154.md",
                "SHIPPING154.md",
                "FINAL_REPORT_REVIEW154.json",
            )
        },
        "scientific_accounting_blockers": [],
        "repository_CI": "observed C06/parent Ruff failure; Rust and real-loop passed; full pytest skipped",
        "production_readiness": "not_established_not_a_production_release",
        "pending_actions": [
            "C10 commit, cumulative backup, push, exact remote check, safe old-bundle cleanup",
            "C10 backup-only exact HEAD/tree/data and copied native/external execution",
        ],
        "final_authority": "External PUBLICATION154.jsonl, READBACK-C10.json and FINAL_COMPLETION154.json; no self-referential extra commit",
    }
    write(D / "FINAL_STATUS154.json", status)
    s = read(RUN / "STATE154.json")
    for c in s["criteria"]:
        if c["id"] in ("tracer", "theory", "science"):
            c["status"] = "completed"
        elif c["id"] == "publication":
            c["status"] = "C10_final_artifacts_ready_publication_pending"
        elif c["id"] == "restore":
            c["status"] = "C09_backup_only_completed_final_C10_readback_pending"
    s["evidence_log"].append(
        {
            "event": "final_report_and_twenty_candidate_normalization",
            "report_sha256": sha(D / "REPORT154.md"),
            "harness_check_sha256": sha(D / "FINAL_HARNESS_CHECK154.json"),
        }
    )
    s["next"] = (
        "C10 checkpoint and external final backup-only readback; RUN stays immutable after snapshot"
    )
    write(RUN / "STATE154.json", s)
    print(
        json.dumps(
            {
                "status": "prepared",
                "candidates": 20,
                "final_harness_sha256": sha(H.PATH),
                "report_sha256": sha(D / "REPORT154.md"),
                "empirical_digest": check["canonical_empirical_evidence_sha256"],
                "components_digest": check["canonical_components_sha256"],
                "weights": {k: weights[k] for k in labels},
                "other_weights_sum": remaining,
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    prepare()
