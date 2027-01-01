#!/usr/bin/env python3
"""Optional all-seed M-student export with a bound-fresh implementation probe.

The export is fixed to D/deployment156; probe outputs go only to new attempt
directories under RUN/deployment156. No fit, game, default or credit is changed.
"""

from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import shlex
import sys
import time
import traceback

EXPECTED_RESULTS_SHA256 = (
    "e3dddb971e1b8453d10481d0a0e8e46a5b41965e7bbbdc79ea82b7f825b04e86"
)
MODEL_BYTES_LIMIT = 5_000_000
DEPLOYMENT_ARM = "cpu_fresh156"
SEEDS = (1565101, 1565103)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": sha(path), "bytes": path.stat().st_size}


def read(path):
    return json.loads(Path(path).read_bytes())


def encoded(value):
    return (
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()


def write_owned(path, payload):
    """An existing delivery is immutable; identical retries are harmless."""
    path = Path(path)
    assert not path.is_symlink(), "delivery files must own their bytes"
    if path.exists():
        assert path.read_bytes() == payload, (
            "existing delivery differs; preserve it before making a new revision",
            str(path),
        )
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("xb") as stream:
        stream.write(payload)
    temporary.replace(path)
    assert path.read_bytes() == payload


def copy_owned(source, destination, expected_sha256):
    payload = Path(source).read_bytes()
    assert hashlib.sha256(payload).hexdigest() == expected_sha256, (
        "source changed before export"
    )
    write_owned(destination, payload)
    assert sha(destination) == expected_sha256


def context():
    # The same source is callable from D or from its declared D/deployment156 copy.
    here = Path(__file__).resolve().parent
    if (
        not (here / "research156.py").is_file()
        and (here.parent / "research156.py").is_file()
    ):
        sys.path.insert(0, str(here.parent))
    import research156 as R
    import analyze156 as A
    import credit_results156 as C

    plan = R.guard()
    result_path = R.D / "RESULTS156.json"
    payload = result_path.read_bytes()
    assert hashlib.sha256(payload).hexdigest() == EXPECTED_RESULTS_SHA256, (
        "different results require an explicit export revision"
    )
    results = json.loads(payload)
    assert (
        results["status"] == "reconciled_descriptive_pilot"
        and results["campaign_coverage_complete"]
    )
    assert (
        results["windows"] == 2
        and results["training"]["fits"] == 368
        and results["native_game_total"] == 736
    )
    assert results["plan_sha256"] == sha(R.PLAN) and plan["seeds"] == list(
        SEEDS
    ) == list(R.SEEDS)
    assert len(R.lanes()) == len(set(R.lanes())) == 23 and plan["lanes"] == R.lanes()
    for key in (
        "binary_sha256",
        "panel_sha256",
        "scoring_sha256",
        "contract_sha256",
        "allocation_rules_sha256",
        "allocation_driver_sha256",
    ):
        assert results[key] == plan[key]
    assert results["analyzer_sha256"] == sha(A.__file__) and results[
        "reconciler_sha256"
    ] == sha(A.RF.__file__)
    return R, A, C, plan, results


def validate_inference(value):
    assert (
        value["absolute_tolerance"] == 2e-5
        and value["root_source"] == "physical_root_forward"
    )
    for key in ("policy_max_abs_error", "value_abs_error"):
        assert (
            math.isfinite(value[key]) and 0 <= value[key] <= value["absolute_tolerance"]
        )
    assert all(
        math.isfinite(value[key]) for key in ("raw_value_python", "raw_value_native")
    )


def runtime_identities(R, A, C):
    sources = {
        "research_driver": R.__file__,
        "model_helper": R.L.__file__,
        "fit_producer": R.D / "fit156.py",
        "provenance_validator": C.__file__,
        "analyzer": A.__file__,
        "fit_reconciler": A.RF.__file__,
        "common": R.D / "common156.py",
        "execution_contract": R.CONTRACT,
        "scoring": R.D / "NUMERICS156.md",
        "allocation_rules": R.D / "HARNESS_RULES156.json",
    }
    rules = sorted((R.ROOT / "src/games").rglob("*.rs"))
    assert rules
    return {
        "python_command": str(R.PY),
        "binary": identity(R.BINARY),
        "sources": {k: identity(v) for k, v in sources.items()},
        "game_rule_source_snapshot": {
            str(p.relative_to(R.ROOT)): identity(p) for p in rules
        },
        "rule_runtime_authority": "The exact native binary determines executed rules; source hashes describe the frozen checkout.",
    }


def readme(manifest):
    e = manifest["pilot_evidence"]
    weight = e["M_student_F_search_vs_F_student_F_search"]
    online = e["online_M_vs_F"]
    w = weight["all"]
    o = online["all"]
    external = e["external_campaign"]["all"]
    return f"""# Origin156: M teacher 학생 모델의 선택적 fresh-search 배포

이 묶음은 사전 지정된 23개 lane × 두 seed의 **M 학생 모델 46개 전부**를 보존한다. 학습 checkpoint는 모두 고정된 48번째 update이며, 승자 모델·유리한 seed를 고르지 않았다. 온라인 실행 arm은 항상 `cpu_fresh156`이고 immutable model binding을 사용한다. 탐색 memory reuse는 offline M teacher가 표적을 만드는 단계에서 사용됐으며, 이 launcher는 gate를 읽거나 온라인 M arm을 실행하지 않는다. 기존 기본값과 연구 하네스의 credit은 변경하지 않는다.

## 관측 근거와 범위

고정된 pilot의 M-teacher student/F-search 대 F-teacher student/F-search 비교에서, 선언된 equal-lane/equal-family unknown-outcome 구간은 `{weight["macro_completion_interval"]}`였다. Pooled 기록은 {w["W"]}승/{w["D"]}무/{w["L"]}패/{w["unknown"]}미확정({w["N"]}경기)이며 pooled 구간은 `{w["completion_interval"]}`다. Equal-family 결론과 pooled 결론을 서로 바꿔 해석하지 않는다.

동일 pilot에서 온라인 M/F 탐색 비교의 equal-family 구간은 `{online["macro_completion_interval"]}`였고, pooled 기록은 {o["W"]}승/{o["D"]}무/{o["L"]}패/{o["unknown"]}미확정({o["N"]}경기)였다. 이 배포 후보는 관측 후 M의 offline teacher 역할을 보존하기 위해 선택했다. 별도 독립 검증, 일반적 strength 향상이나 기본값 승격을 뜻하지 않는다. 위 구간은 미확정 결과의 결정론적 completion bounds이며 표본 confidence interval이 아니다.

별도 외부 엔진 campaign은 {external["W"]}승/{external["D"]}무/{external["L"]}패/{external["unknown"]}미확정({external["N"]}건)이었다. 이 진단은 frozen evaluator를 사용한 기존 campaign으로, **이 M-student bundle의 외부 엔진 시험 결과가 아니다**. 새 배포 묶음이 그 격차를 해결했다는 근거는 없다.

## 실행

이 launcher는 동일하게 검증된 Origin156 checkout, venv, `research156.Native`, native binary와 **완전한 verified RUN**을 사용한다. 실행 전 provenance 확인은 원본 teacher/fit, 초기 모델, gradient archive, acceptance ledger, inference log 및 frozen panel/gate/model 자료에 의존한다. Export 뒤 원본 RUN을 제거하면 이 검증된 launcher의 실행 조건이 충족되지 않는다. 모델 파일만으로 실행되는 범용 standalone 엔진이 아니다. Manifest는 binary, 소스, 규칙 snapshot, 전체 RESULTS, 원래 fit 및 inference 기록과 모델 byte SHA를 묶는다.

```bash
QUARTZ156_PY={shlex.quote(manifest["runtime"]["python_command"])}
QUARTZ156_DOCS={shlex.quote(str(Path(manifest["plan"]["path"]).parent))}
"$QUARTZ156_PY" -B "$QUARTZ156_DOCS/deployment156/launch.py"
"$QUARTZ156_PY" -B "$QUARTZ156_DOCS/deployment156/launch.py" --probe-one tictactoe 1565101
"$QUARTZ156_PY" -B "$QUARTZ156_DOCS/deployment156/launch.py" --probe
```

위 변수에는 이 export를 생성한 실제 checkout 경로가 들어 있다. 첫 실행은 동일한 export를 확인한다. `--probe-one`은 지정된 lane/seed 하나, `--probe`는 46개 모두에 대해 calibration root의 fixed-logical 4-iteration 동작을 확인한다. Probe는 `cpu_fresh156`, model-only binding, no gate, 실제 Python/native inference 일치를 검사한다. 새 fit·승부·strength evidence를 만들지 않는다. 실행 로그와 영수증은 `RUN/deployment156/probes/<attempt>/`에 따로 보존하며 실패 기록을 덮어쓰지 않는다.

Python에서 `probe_one(lane, seed)`를 호출할 수도 있다. 각 모델은 `models/<lane>/<seed>/M.bin`, 원래 fit byte copy는 `provenance/<lane>/<seed>/M.fit.json`에 있다. `MANIFEST156.json`이 모든 경로와 SHA, 원래 inference 증거를 열거한다.

전체 모델 payload: **{manifest["model_payload_bytes"]:,} bytes**, 5,000,000-byte 상한 이내. 두 seed는 `{list(SEEDS)}`로 고정됐다. RESULTS SHA256: `{EXPECTED_RESULTS_SHA256}`. 생성 또는 implementation probe 성공은 새로운 성능 개선 증거가 아니다.
"""


def export_deployment():
    R, A, C, plan, results = context()
    out = R.D / "deployment156"
    assert out.resolve().is_relative_to(R.D.resolve()), (
        "deployment directory leaves the declared D root"
    )
    reports = C.Reports()
    fits = C.FitReports(R, plan, results, reports)
    entries = []
    copies = []
    log_ids = {}
    for lane in R.lanes():
        log = R.OUT / "logs/inference" / (lane + ".jsonl")
        log_ids[lane] = identity(log)
        for seed in SEEDS:
            key = (lane, seed, "M")
            fit = fits[key]
            ids = fits.ids[key]
            validate_inference(fit["inference"])
            model_identity = R.L.model_identity(R.model(lane, seed, "M"))
            assert (
                model_identity["sha256"] == fit["final_sha256"]
                and model_identity["bytes"] > 0
            )
            relative = f"models/{lane}/{seed}/M.bin"
            fit_relative = f"provenance/{lane}/{seed}/M.fit.json"
            entries.append(
                {
                    "lane": lane,
                    "seed": seed,
                    "student_label": "M",
                    "deployment_arm": DEPLOYMENT_ARM,
                    "model_file": relative,
                    "fit_file": fit_relative,
                    "model_identity": model_identity,
                    "source_identities": ids,
                    "original_inference": fit["inference"],
                    "original_inference_log": log_ids[lane],
                    "original_reconciliation": {
                        "results_sha256": EXPECTED_RESULTS_SHA256,
                        "lane": lane,
                        "seed": seed,
                        "arm": "M",
                        "context_status": fits.checks[key]["context_reconciliation"][
                            "status"
                        ],
                        "raw_array_status": fits.checks[key][
                            "raw_array_reconciliation"
                        ]["status"],
                    },
                }
            )
            copies += [
                (ids["model"]["path"], out / relative, ids["model"]["sha256"]),
                (ids["fit"]["path"], out / fit_relative, ids["fit"]["sha256"]),
            ]
    assert len(entries) == 46 and {(e["lane"], e["seed"]) for e in entries} == {
        (l, s) for l in R.lanes() for s in SEEDS
    }
    total = sum(e["model_identity"]["bytes"] for e in entries)
    assert 0 < total <= MODEL_BYTES_LIMIT
    external = results["external"]
    assert external["all"]["N"] == 76 and external["all"]["L"] == 76
    manifest = {
        "schema": "origin156_optional_M_student_deployment/v1",
        "status": "source_bound_optional_export",
        "exporter_sha256": sha(__file__),
        "launcher": "launch.py",
        "plan": identity(R.PLAN),
        "results": identity(R.D / "RESULTS156.json"),
        "runtime": runtime_identities(R, A, C),
        "selection": {
            "student_label": "M",
            "lanes": R.lanes(),
            "seeds": list(SEEDS),
            "models": 46,
            "checkpoint": "fixed_final_update48",
            "winner_or_seed_selection": False,
            "arm_choice": "optional post-pilot component rescue; no independent validation or default promotion",
        },
        "execution": {
            "arm": DEPLOYMENT_ARM,
            "binding_scope": "model",
            "gate": None,
            "offline_teacher_arm": "cpu_memory156",
        },
        "model_payload_bytes": total,
        "model_payload_limit_bytes": MODEL_BYTES_LIMIT,
        "entries": entries,
        "pilot_evidence": {
            "M_student_F_search_vs_F_student_F_search": results["native_games"][
                "weight"
            ]["M/F"],
            "online_M_vs_F": results["native_games"]["search"]["M/F"],
            "external_campaign": {
                "all": external["all"],
                "scope": external["scope"],
                "plan_identity": external["plan_identity"],
                "audit_identity": external["audit_identity"],
                "M_student_bundle_was_tested": False,
            },
        },
        "new_native_queries": 0,
        "new_fits": 0,
        "new_games": 0,
        "new_strength_evidence": False,
        "default_promotion": False,
        "allocation_credit": False,
    }
    # Only after all 46 entries and the total size are checked do delivery writes begin.
    for source, destination, digest in copies:
        assert destination.resolve().is_relative_to(out.resolve()), (
            "delivery path leaves the declared export directory"
        )
        copy_owned(source, destination, digest)
    copy_owned(__file__, out / "launch.py", manifest["exporter_sha256"])
    write_owned(out / "README.md", readme(manifest).encode())
    write_owned(out / "MANIFEST156.json", encoded(manifest))
    return manifest


def load_bundle():
    R, A, C, plan, results = context()
    out = R.D / "deployment156"
    manifest = read(out / "MANIFEST156.json")
    assert manifest["exporter_sha256"] == sha(__file__) and manifest[
        "results"
    ] == identity(R.D / "RESULTS156.json")
    assert manifest["plan"] == identity(R.PLAN) and manifest[
        "runtime"
    ] == runtime_identities(R, A, C)
    assert manifest["execution"] == {
        "arm": DEPLOYMENT_ARM,
        "binding_scope": "model",
        "gate": None,
        "offline_teacher_arm": "cpu_memory156",
    }
    entries = {(e["lane"], e["seed"]): e for e in manifest["entries"]}
    assert len(manifest["entries"]) == len(entries) == 46 and set(entries) == {
        (l, s) for l in R.lanes() for s in SEEDS
    }
    assert (
        manifest["model_payload_bytes"]
        == sum(e["model_identity"]["bytes"] for e in entries.values())
        <= MODEL_BYTES_LIMIT
    )
    originals = {
        (c["lane"], c["seed"], c["arm"]): c["raw"]
        for c in results["training"]["original_gradient_verification"]["checks"]
    }
    for entry in entries.values():
        lane, seed = entry["lane"], entry["seed"]
        assert (
            entry["student_label"] == "M" and entry["deployment_arm"] == DEPLOYMENT_ARM
        )
        assert (
            entry["model_file"] == f"models/{lane}/{seed}/M.bin"
            and entry["fit_file"] == f"provenance/{lane}/{seed}/M.fit.json"
        )
        assert entry["source_identities"] == originals[lane, seed, "M"]
        assert all(
            (out / entry[key]).resolve().is_relative_to(out.resolve())
            and not (out / entry[key]).is_symlink()
            for key in ("model_file", "fit_file")
        )
        assert (
            sha(out / entry["model_file"])
            == entry["source_identities"]["model"]["sha256"]
            == entry["model_identity"]["sha256"]
        )
        assert (
            sha(out / entry["fit_file"]) == entry["source_identities"]["fit"]["sha256"]
        )
        assert (out / entry["model_file"]).stat().st_size == entry["model_identity"][
            "bytes"
        ]
        fit = read(out / entry["fit_file"])
        assert fit["inference"] == entry["original_inference"]
        validate_inference(entry["original_inference"])
    return R, manifest, entries


def _probe_one(R, manifest, entries, lane, seed, attempt):
    entry = entries[lane, seed]
    model = R.D / "deployment156" / entry["model_file"]
    root = R.roots(lane, "calibration")[0]
    log = attempt / f"{lane}-{seed}.jsonl"
    receipt = attempt / f"{lane}-{seed}.json"
    record = {
        "schema": "origin156_deployment_probe/v1",
        "lane": lane,
        "seed": seed,
        "arm": DEPLOYMENT_ARM,
        "deployment_manifest": identity(R.D / "deployment156/MANIFEST156.json"),
        "binary": manifest["runtime"]["binary"],
        "exported_model": identity(model),
        "calibration_root_id": root["id"],
        "new_fit": False,
        "strength_evidence": False,
        "purpose": "one implementation query, no game or performance comparison",
        "status": "started",
        "cpu_scope": "model load, native lifetime and inference check; export/source validation is separate",
        "answered_native_searches": 0,
        "pending_native_search": False,
    }
    native = None
    life = None
    start = time.perf_counter_ns()
    cpu = time.process_time_ns()
    try:
        net = R.L.load_net(model)
        native = R.Native(log)
        state = native.open(
            lane, root["history"], root["initial_options"], features=True
        )
        R.L.same_state(state, root["state"])
        result = native.search(
            DEPLOYMENT_ARM,
            model,
            4,
            R.seed("deployment-M-fresh", lane, seed, root["id"]),
            resource="fixed_logical",
            logical_limit=4,
            physical_cap=128,
            binding_scope="model",
        )
        ctl = result["controller156"]
        assert (
            result["iterations"] == 4
            and result["root_evaluator_calls"] == 1
            and result["gate_decision"] is None
        )
        assert (
            result["client_model_identity"]["sha256"]
            == entry["model_identity"]["sha256"]
        )
        assert (
            result["arm"] == DEPLOYMENT_ARM
            and result["arm_semantics"] == "cpu156_bound_fresh_exact_history"
        )
        assert (
            ctl["binding_scope"] == "model"
            and ctl["model_bound"]
            and not ctl["gate_bound"]
        )
        assert (
            ctl["memory_admit"] is False
            and not ctl["controller_applicable"]
            and not ctl["trace_updated"]
        )
        assert result["model_load_policy"] == "bound_immutable_snapshot156"
        assert (
            len([x for x in native.operations if x["request"]["cmd"] == "bind156"]) == 1
        )
        inference = R.L.check_inference(net, state, result)
        validate_inference(inference)
        record.update(
            status="implementation_verified", search=result, inference=inference
        )
    except Exception as error:
        record.update(
            status="failed", error=repr(error), traceback=traceback.format_exc()
        )
    finally:
        if native is not None:
            try:
                life = native.close()
                record["native_process"] = life
                if life["exit_code"] != 0:
                    record.update(status="failed", exit_failure=life["exit_code"])
            except Exception as error:
                record.update(
                    status="failed",
                    close_error=repr(error),
                    close_traceback=traceback.format_exc(),
                )
            record["answered_native_searches"] = sum(
                x["request"]["cmd"] == "search" and x["response"].get("ok") is True
                for x in native.operations
            )
            record["pending_native_search"] = (
                isinstance(native.pending, dict)
                and native.pending.get("cmd") == "search"
            )
        if record["status"] == "implementation_verified" and (
            record["answered_native_searches"] != 1 or record["pending_native_search"]
        ):
            record.update(
                status="failed",
                accounting_error="expected exactly one answered native search and no pending request",
            )
        record.update(
            client_cpu_ns=time.process_time_ns() - cpu,
            wall_ns=time.perf_counter_ns() - start,
        )
        record["allin_cpu_ns"] = record["client_cpu_ns"] + (
            life["cpu_ns"] if life else 0
        )
        if log.exists():
            record["log"] = identity(log)
        stderr = log.with_suffix(log.suffix + ".stderr")
        if stderr.exists():
            record["stderr"] = identity(stderr)
        write_owned(receipt, encoded(record))
    assert record["status"] == "implementation_verified", (
        "deployment probe failed; receipt preserved",
        str(receipt),
    )
    return record


def probe_one(lane, seed):
    R, manifest, entries = load_bundle()
    if isinstance(seed, str):
        assert seed in {str(s) for s in SEEDS}
        seed = int(seed)
    assert type(seed) is int and (lane, seed) in entries
    attempt = R.RUN / "deployment156/probes" / f"{time.time_ns()}-{os.getpid()}"
    attempt.mkdir(parents=True, exist_ok=False)
    return _probe_one(R, manifest, entries, lane, seed, attempt)


def probe_all():
    R, manifest, entries = load_bundle()
    attempt = R.RUN / "deployment156/probes" / f"{time.time_ns()}-{os.getpid()}"
    attempt.mkdir(parents=True, exist_ok=False)
    completed = []
    summary = {
        "schema": "origin156_deployment_probes/v1",
        "manifest": identity(R.D / "deployment156/MANIFEST156.json"),
        "status": "started",
        "new_fits": 0,
        "new_games": 0,
        "strength_evidence": False,
    }
    try:
        for lane in R.lanes():
            for seed in SEEDS:
                _probe_one(R, manifest, entries, lane, seed, attempt)
                completed.append(identity(attempt / f"{lane}-{seed}.json"))
        assert len(completed) == 46
        summary["status"] = "implementation_verified"
    except Exception as error:
        summary.update(status="failed", error=repr(error))
        raise
    finally:
        summary.update(completed_probes=len(completed), receipts=completed)
        write_owned(attempt / "SUMMARY156.json", encoded(summary))
    return summary


def main():
    if not __debug__:
        raise RuntimeError("deployment validation must not run with Python -O")
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--probe",
        action="store_true",
        help="implementation query for all 46 exported models",
    )
    group.add_argument(
        "--probe-one",
        nargs=2,
        metavar=("LANE", "SEED"),
        help="one declared calibration-root implementation query",
    )
    args = parser.parse_args()
    manifest = export_deployment()
    print(
        json.dumps(
            {
                "status": manifest["status"],
                "models": len(manifest["entries"]),
                "model_payload_bytes": manifest["model_payload_bytes"],
                "default_promotion": False,
                "new_strength_evidence": False,
            }
        ),
        flush=True,
    )
    if args.probe:
        print(json.dumps(probe_all(), sort_keys=True), flush=True)
    elif args.probe_one:
        result = probe_one(*args.probe_one)
        print(
            json.dumps(
                {
                    "status": result["status"],
                    "lane": result["lane"],
                    "seed": result["seed"],
                },
                sort_keys=True,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
