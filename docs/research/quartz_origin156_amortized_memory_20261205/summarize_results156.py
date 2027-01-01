#!/usr/bin/env python3
"""Lossless selection of report fields; the complete source stays authoritative."""

from pathlib import Path
from common156 import D, read, write, sha


def main():
    source = D / "RESULTS156.json"
    r = read(source)
    assert r["campaign_coverage_complete"]
    keys = (
        "schema",
        "status",
        "analyzer_sha256",
        "reconciler_sha256",
        "plan_sha256",
        "binary_sha256",
        "panel_sha256",
        "scoring_sha256",
        "contract_sha256",
        "allocation_rules_sha256",
        "allocation_driver_sha256",
        "windows",
        "cost_cells",
        "main_cost_cells",
        "binding_cost_cells",
        "paired_contrasts",
        "fixed_logical_equal_contrasts",
        "fixed_logical_parity_violations",
        "native_game_total",
        "campaign_coverage_complete",
        "interpretation",
        "cost",
        "binding_cost",
        "diagnostics",
    )
    result = {key: r[key] for key in keys}
    result["field_selection"] = {
        "source": str(source),
        "source_sha256": sha(source),
        "source_bytes": source.stat().st_size,
        "script_sha256": sha(__file__),
        "scope": "Exact copied scalar and summary values; bulky raw identity tables remain in complete RESULTS156. No new calculation or statistical inference.",
    }
    result["training"] = {
        key: value
        for key, value in r["training"].items()
        if key != "original_gradient_verification"
    }
    result["training"]["original_gradient_verification"] = {
        key: value
        for key, value in r["training"]["original_gradient_verification"].items()
        if key != "checks"
    }
    result["gates"] = {
        key: value for key, value in r["gates"].items() if key != "acquisition_pairs"
    }
    result["native_games"] = {
        kind: {
            contrast: {
                key: value
                for key, value in group.items()
                if key not in ("raw_ids", "eligible_raw_ids")
            }
            for contrast, group in groups.items()
        }
        for kind, groups in r["native_games"].items()
    }
    result["external"] = {
        key: value
        for key, value in r["external"].items()
        if key not in ("raw", "summary")
    }
    write(D / "RESULTS_BRIEF156.json", result)
    print("RESULTS_BRIEF156", sha(D / "RESULTS_BRIEF156.json"), flush=True)


if __name__ == "__main__":
    main()
