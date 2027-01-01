#!/usr/bin/env python3
"""Recheck only the corrected harness resolver; preserve the full predecessor.

The predecessor's eight reconciled sections are reused only when its exact
report/source hashes match and every input retains its stat identity or is
rehashed to the same SHA. Critical source/plan/harness files are always freshly
hashed. No science, score, experiment source or predecessor report is changed.
"""

import argparse
import ast
import copy
import datetime
import hashlib
import json
from pathlib import Path
import audit153 as A


def stat_id(path):
    s = path.stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def unaffected_ast(source):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == "harness_section"
        ):
            node.body = [ast.Pass()]
    return ast.dump(tree, include_attributes=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predecessor", type=Path, required=True)
    parser.add_argument("--predecessor-sha256", required=True)
    parser.add_argument("--predecessor-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    A.require(
        not args.output.exists(),
        "new report path required; predecessor/failure reports are immutable",
    )
    data = args.predecessor.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    A.require(
        digest == args.predecessor_sha256, "immutable predecessor report SHA mismatch"
    )
    prior = json.loads(data)
    A.require(
        prior["status"] == "FAIL"
        and prior["requested_scope"] == "full"
        and not prior["missing"],
        "unexpected predecessor status/scope",
    )
    A.require(
        len(prior["failures"]) == 1
        and prior["failures"][0]["scope"] == "cumulative_harness"
        and "stage source SHA cannot be resolved" in prior["failures"][0]["error"]
        and "ALLOCATION_RULES153.json" in prior["failures"][0]["error"],
        "resume permitted only for the identified resolver failure",
    )
    source = args.predecessor_source.read_bytes()
    A.require(
        hashlib.sha256(source).hexdigest() == prior["script_sha256"],
        "predecessor auditor source SHA",
    )
    current_source = Path(A.__file__).read_bytes()
    A.require(
        unaffected_ast(source) == unaffected_ast(current_source),
        "auditor changed outside the failed harness section",
    )
    names = (
        "plan_sources_corpus",
        "teachers",
        "actual_fits",
        "costs",
        "native_games",
        "published_science",
        "timing_replications",
        "external_games",
    )
    A.require(
        all(prior["sections"][n]["status"] == "RECONCILED" for n in names),
        "prerequisite science section was not reconciled",
    )
    audit = A.Audit(Path(prior["docs"]), Path(prior["run"]))
    metadata_rehashed = []
    for filename, identity in prior["input_manifest"].items():
        path = Path(filename)
        if tuple(identity["stat"]) == stat_id(path):
            audit.files[filename] = identity
        else:
            A.require(
                audit.sha(path) == identity["sha256"],
                "predecessor input changed: " + filename,
            )
            metadata_rehashed.append(filename)
    # Rehash all audited project source/plan/summary/harness documents and the
    # binary independently of stat reuse. Large immutable raw JSONL files retain
    # their predecessor content digest when all stat identity fields agree.
    critical = [
        p
        for p in prior["input_manifest"]
        if Path(p).is_relative_to(audit.d) or Path(p) == audit.run / "mcts_demo153"
    ]
    for filename in critical:
        expected = prior["input_manifest"][filename]["sha256"]
        audit.files.pop(filename, None)
        A.require(
            audit.sha(filename) == expected,
            "critical source/plan/harness changed: " + filename,
        )
    audit.sha(args.predecessor)
    audit.sha(args.predecessor_source)
    audit.plan = audit.read(audit.d / "PLAN153.json")
    audit.plan_sha = audit.sha(audit.d / "PLAN153.json")
    audit.lanes = audit.plan["lanes"]
    audit.repro_sha = audit.sha(audit.d / "REPRO_PLAN153.json")
    audit.repro_pooled = prior["sections"]["timing_replications"]["result"]["pooled"]
    audit.repro_raw = audit.read(audit.d / "REPRO_RESULTS153.json")["raw_id_sha_map"]
    audit.native_game_summary = prior["sections"]["native_games"]["result"]["by_kind"]
    for ident in audit.repro_raw:
        audit.raw_catalog[ident] = audit.run / "cost153" / (ident + ".json")
    for lane in audit.lanes:
        for seed in A.SEEDS:
            for arm in A.ARMS:
                model = audit.model_path(lane, seed, arm)
                audit.raw_catalog[f"fit:{lane}:{seed}:{arm}"] = model.with_suffix(
                    ".fit.json"
                )
                audit.raw_catalog[f"fit/{lane}/{seed}/{arm}"] = model.with_suffix(
                    ".fit.json"
                )
                audit.raw_catalog[f"model:{lane}:{seed}:{arm}"] = model
        for oi in range(2):
            for kind in ("weight", "search"):
                for seed in A.SEEDS if kind == "weight" else (0,):
                    for side in (1, -1):
                        ident = f"{kind}-{lane}-{oi}-{seed}-{side}"
                        path = audit.learn / "games" / (ident + ".json")
                        audit.games.append(audit.read(path))
                        audit.raw_catalog[ident] = path
    for cell in audit.read(audit.ext / "PLAN.json")["cells"]:
        path = audit.ext / (cell["id"] + ".json")
        audit.external.append(audit.read(path))
        audit.raw_catalog[cell["id"]] = path
    audit.section("cumulative_harness", audit.harness_section)
    for filename in list(audit.files):
        audit.attempt(
            "final_input_stability/" + filename,
            lambda filename=filename: audit.sha(filename),
        )
    status = "FAIL" if audit.failures else "BLOCKED" if audit.missing else "PASS_SCOPED"
    sections = copy.deepcopy(prior["sections"])
    sections["cumulative_harness"] = audit.sections["cumulative_harness"]
    report = dict(
        schema="origin153_independent_composite_audit/v1",
        status=status,
        requested_scope="full",
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        docs=str(audit.d),
        run=str(audit.run),
        sections=sections,
        predecessor=dict(
            path=str(args.predecessor.resolve()),
            sha256=digest,
            status=prior["status"],
            source_path=str(args.predecessor_source.resolve()),
            source_sha256=prior["script_sha256"],
            retained_reconciled_sections=list(names),
        ),
        preserved_predecessor_failures=prior["failures"],
        correction=dict(
            classification="auditor_archive_resolver_coverage",
            scope="harness-only targeted recheck",
            scientific_raw_source_or_score_changes=False,
            changed_function="harness_section",
            prior_failure_report_overwritten=False,
        ),
        source_binding=dict(
            auditor_path=str(Path(A.__file__).resolve()),
            auditor_sha256=hashlib.sha256(current_source).hexdigest(),
            resume_path=str(Path(__file__).resolve()),
            resume_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        ),
        input_reuse=dict(
            rule="Exact predecessor report/source SHA; unchanged stat identity, or same freshly rehashed SHA; critical project sources/docs and binary freshly hashed",
            predecessor_inputs=len(prior["input_manifest"]),
            critical_files_freshly_hashed=len(critical),
            changed_metadata_files_rehashed=metadata_rehashed,
            no_full_raw_rescan_claim=True,
        ),
        failures=audit.failures,
        missing=audit.missing,
        input_manifest=audit.files,
        validated_native_search_responses_in_predecessor=prior[
            "validated_native_search_responses"
        ],
        scope="Eight immutable reconciled predecessor sections plus completed six-credit harness/source/dedup/normalization recheck",
        limitations=prior["limitations"],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(
            report,
            stream,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        stream.write("\n")
    print(
        json.dumps(
            dict(
                status=status,
                output=str(args.output.resolve()),
                missing=len(audit.missing),
                failures=len(audit.failures),
                predecessor_sha256=digest,
                harness=audit.sections["cumulative_harness"]["status"],
            )
        ),
        flush=True,
    )
    return 0 if status == "PASS_SCOPED" else 2


if __name__ == "__main__":
    raise SystemExit(main())
