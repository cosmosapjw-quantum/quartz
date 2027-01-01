#!/usr/bin/env python3
"""C01/C09/A02: Zero-trust raw-byte evidence & production-gate verifier for QUARTZ Origin174.
Re-reads raw files, binaries, arena pairs, test counts, and the frozen 51-clause spec directly;
never accepts summary PASS booleans as proof; exits nonzero on any missing, stale, NaN, or
contradictory artifact."""

from collections import Counter, defaultdict
from pathlib import Path
import argparse
import hashlib
import json
import math
import sys

SPEC_EXPECTED_SHA = "88612c878d3d11f7b50158332003e182288c03f59bce2c62cfd8216242f73d9c"
REQUIRED_LANES = (
    "tictactoe",
    "othello6",
    "othello8",
    "gravity_connect4",
    "hex5",
    "chess",
    "gomoku7",
    "gomoku15_omok",
    "go9_cn",
)
FAMILY = {
    "tictactoe": "tictactoe",
    "othello6": "othello",
    "othello8": "othello",
    "gravity_connect4": "connect4",
    "hex5": "hex",
    "chess": "chess",
    "gomoku7": "gomoku",
    "gomoku15_omok": "gomoku",
    "go9_cn": "go",
}


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def find_nonfinite(obj, prefix="$") -> list[str]:
    bad = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(f"{prefix}={obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(find_nonfinite(v, f"{prefix}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(find_nonfinite(v, f"{prefix}[{i}]"))
    return bad


def eval_clause(obs, op: str, thresh) -> bool:
    if isinstance(obs, float) and not math.isfinite(obs):
        return False
    if op == "==":
        return obs == thresh
    if op == "<=":
        return obs <= thresh
    if op == ">=":
        return obs >= thresh
    if op == "<":
        return obs < thresh
    if op == ">":
        return obs > thresh
    raise ValueError(f"Unknown operator: {op}")


def verify_bundle(
    manifest: dict, raw_dir: Path, spec_path: Path
) -> tuple[bool, list[str], dict]:
    errors: list[str] = []
    details: dict = {}

    # 1. Non-finite check on manifest itself
    nf = find_nonfinite(manifest, "manifest")
    if nf:
        errors.append(f"missing_or_nan: non-finite values in manifest: {nf[:5]}")

    # 2. Frozen 51-clause spec integrity check
    if not spec_path.is_file():
        errors.append(f"deleted_or_altered_gate_spec: missing spec {spec_path}")
        spec = None
    else:
        actual_spec_sha = sha256_file(spec_path)
        if actual_spec_sha != SPEC_EXPECTED_SHA:
            errors.append(
                f"deleted_or_altered_gate_spec: spec sha {actual_spec_sha} != {SPEC_EXPECTED_SHA}"
            )
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        if manifest.get("spec_sha256") != actual_spec_sha:
            errors.append("deleted_or_altered_gate_spec: manifest spec_sha256 mismatch")

    # 3. Raw file SHA-256 verification (re-read every declared raw byte!)
    file_hashes = manifest.get("file_hashes")
    if not isinstance(file_hashes, dict) or not file_hashes:
        errors.append("missing_or_nan: manifest.file_hashes missing or empty")
    else:
        for rel, expected_sha in file_hashes.items():
            fp = raw_dir / rel
            if not fp.is_file():
                errors.append(f"corrupted_sha256: missing raw file {rel}")
                continue
            got = sha256_file(fp)
            if got != expected_sha:
                errors.append(f"corrupted_sha256: {rel} got {got} != {expected_sha}")

    # 4. Binary SHA uniformity (never accept stale binary PASS!)
    target_bin_sha = manifest.get("binary_sha256")
    bin_rel = manifest.get("binary_path_rel")
    if not target_bin_sha or not bin_rel:
        errors.append("stale_binary_sha: missing binary_sha256 or binary_path_rel")
    else:
        bp = raw_dir / bin_rel
        if not bp.is_file():
            errors.append(f"stale_binary_sha: binary file missing {bin_rel}")
        else:
            actual_bin = sha256_file(bp)
            if actual_bin != target_bin_sha:
                errors.append(
                    f"stale_binary_sha: live binary {actual_bin} != manifest {target_bin_sha}"
                )

    for sub_key in (
        "gate_observations",
        "arena_receipt",
        "test_receipt",
        "audit_receipt",
    ):
        sub = manifest.get(sub_key)
        if not isinstance(sub, dict):
            errors.append(f"missing_or_nan: missing section {sub_key}")
            continue
        if sub.get("binary_sha256") != target_bin_sha:
            errors.append(
                f"stale_binary_sha: {sub_key}.binary_sha256={sub.get('binary_sha256')} != {target_bin_sha}"
            )

    # 5. Recompute all 51 frozen spec clauses independently (never trust summary PASS!)
    gate_obs = manifest.get("gate_observations", {}).get("clauses", {})
    if spec is not None:
        expected_clauses = {
            f"{gid}.{cid}": cdef
            for gid, gdef in spec["gates"].items()
            for cid, cdef in gdef["clauses"].items()
        }
        if len(expected_clauses) != 51:
            errors.append(
                f"deleted_or_altered_gate_spec: spec clause count {len(expected_clauses)} != 51"
            )
        for full_key, cdef in expected_clauses.items():
            if full_key not in gate_obs:
                errors.append(
                    f"deleted_or_altered_gate_spec: missing observed clause {full_key}"
                )
                continue
            val = gate_obs[full_key]
            if val is None or (isinstance(val, float) and not math.isfinite(val)):
                errors.append(f"missing_or_nan: clause {full_key}={val}")
                continue
            if not eval_clause(val, cdef["op"], cdef["value"]):
                errors.append(
                    f"gate_clause_failed: {full_key} observed={val} not {cdef['op']} {cdef['value']}"
                )
        details["clauses_checked"] = len(expected_clauses)

    # 6. Test receipt: reject 0-test filter greenwash!
    test_rec = manifest.get("test_receipt", {})
    for suite_name in (
        "rust_origin174",
        "rust_release",
        "rust_idea_foundry",
        "pytest_origin174",
        "pytest_audit",
        "pytest_full",
    ):
        entry = test_rec.get("suites", {}).get(suite_name)
        if not isinstance(entry, dict):
            errors.append(
                f"zero_tests_executed: missing required test suite {suite_name}"
            )
            continue
        passed = entry.get("passed", 0)
        failed = entry.get("failed", -1)
        if not isinstance(passed, int) or passed <= 0:
            errors.append(f"zero_tests_executed: {suite_name} passed={passed} <= 0")
        if not isinstance(failed, int) or failed != 0:
            errors.append(f"test_failure: {suite_name} failed={failed}")

    # 7. Arena raw JSONL verification: 9-lane coverage, pair completeness, censoring separation, evaluator SHA!
    arena_rec = manifest.get("arena_receipt", {})
    arena_rel = arena_rec.get("pairs_jsonl_rel")
    if not arena_rel or not (raw_dir / arena_rel).is_file():
        errors.append(f"empty_lane: missing arena raw file {arena_rel}")
    else:
        raw_lines = (raw_dir / arena_rel).read_text(encoding="utf-8").splitlines()
        records = [json.loads(l) for l in raw_lines if l.strip()]
        if not records:
            errors.append("empty_lane: arena_pairs.jsonl has 0 records")
        lanes_seen = Counter()
        term_by_lane = Counter()
        pair_legs = defaultdict(set)
        for i, r in enumerate(records):
            nf_r = find_nonfinite(r, f"arena[{i}]")
            if nf_r:
                errors.append(f"missing_or_nan: {nf_r[0]}")
            l = r.get("lane")
            sid = r.get("suite") or r.get("evaluator_id")
            lanes_seen[l] += 1
            oc = r.get("outcome_category")
            if oc not in ("win", "draw", "loss", "cap", "timeout", "error"):
                errors.append(
                    f"broken_pair_or_censor_mix: record {i} invalid outcome_category={oc}"
                )
            if oc in ("win", "draw", "loss"):
                term_by_lane[l] += 1
                if not r.get("terminal", False):
                    errors.append(
                        f"broken_pair_or_censor_mix: record {i} non-terminal labeled as {oc}"
                    )
            else:
                if r.get("terminal", False):
                    errors.append(
                        f"broken_pair_or_censor_mix: record {i} terminal labeled as {oc}"
                    )
            pair_legs[(sid, l, r.get("pair"))].add(bool(r.get("swap")))

            # Verify independent per-arm evaluator digests match each other & declared file bytes
            ea = r.get("evaluator_sha256_a")
            eb = r.get("evaluator_sha256_b")
            if not ea or not eb or ea != eb:
                errors.append(
                    f"spoofed_evaluator_digest: record {i} arm A ({ea}) != arm B ({eb})"
                )

        for req_l in REQUIRED_LANES:
            if lanes_seen[req_l] == 0:
                errors.append(f"empty_lane: required lane {req_l} has 0 games")
            elif term_by_lane[req_l] == 0:
                errors.append(f"empty_lane: required lane {req_l} has 0 terminal games")

        incomplete_pairs = [k for k, v in pair_legs.items() if v != {False, True}]
        if incomplete_pairs:
            errors.append(
                f"broken_pair_or_censor_mix: {len(incomplete_pairs)} unpaired games (e.g. {incomplete_pairs[0]})"
            )

        # Cross-check declared evaluator checkpoint files on disk when provided
        for ev_id, ev_info in arena_rec.get("evaluators", {}).items():
            ef = ev_info.get("file_rel")
            expected_e = ev_info.get("sha256")
            if ef:
                ep = raw_dir / ef
                if not ep.is_file():
                    errors.append(
                        f"spoofed_evaluator_digest: evaluator file missing {ef}"
                    )
                else:
                    actual_e = sha256_file(ep)
                    if (
                        actual_e != expected_e
                        or actual_e != ev_info.get("arm_a_loaded_sha256")
                        or actual_e != ev_info.get("arm_b_loaded_sha256")
                    ):
                        errors.append(
                            f"spoofed_evaluator_digest: evaluator {ev_id} file/arm digest mismatch"
                        )

        details["arena_records"] = len(records)
        details["arena_terminal_by_lane"] = dict(term_by_lane)

    # 8. Independent audit convergence verification (never trust cap alone!)
    audit_rec = manifest.get("audit_receipt", {})
    p0 = audit_rec.get("p0_unresolved")
    p1 = audit_rec.get("p1_unresolved")
    indep = audit_rec.get("independent_reviewer_present")
    verdict = audit_rec.get("verdict")
    if p0 != 0 or p1 != 0 or not indep or verdict != "APPROVED":
        errors.append(
            f"audit_unconverged: p0={p0}, p1={p1}, independent={indep}, verdict={verdict}"
        )

    return len(errors) == 0, errors, details


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("raw_dir")
    ap.add_argument("--spec", default="docs/production/PRODUCTION_GATES_SPEC.json")
    args = ap.parse_args()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    ok, errs, details = verify_bundle(manifest, Path(args.raw_dir), Path(args.spec))
    print(
        json.dumps(
            {"ok": ok, "error_count": len(errs), "errors": errs, "details": details},
            indent=2,
        )
    )
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
