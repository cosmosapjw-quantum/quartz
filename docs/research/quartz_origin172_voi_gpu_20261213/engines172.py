"""C05: Cross-validate all 8 external game engines (19 cells x 8 roots = 152 probes) on the Origin172 binary,
re-verify 500+500 OpenSpiel Othello6/8, 500 Chess SB4 parity, and adversarial audit suite
(Rapfi 305-board YXSHOWFORBID Renju parity, D4-unique fair openings, self-contained BT-MLE ELO)."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from common172 import BIN, D, DOC167, DOC168, ROOT, RUN, RUN167, digest
from engines170 import hash_engine_assets


def verify_openspiel_othello_and_chess_sb4():
    othello_parity = {}
    with tempfile.TemporaryDirectory() as td:
        for size in (6, 8):
            oracle = RUN167 / f"oracle-build/oracle{size}"
            trace = Path(td) / f"othello{size}.jsonl"
            with trace.open("wb") as f:
                subprocess.run(
                    [str(BIN), "--coevol166", "othello_verify", "500", str(size)],
                    stdout=f,
                    check=True,
                )
            with trace.open("rb") as f:
                out = json.loads(
                    subprocess.check_output(
                        [str(oracle), str(size)], stdin=f, text=True
                    )
                )
            assert (
                out["size"] == size and out["games"] == 500 and out["mismatches"] == 0
            ), out
            othello_parity[f"othello{size}"] = dict(out, oracle_sha256=digest(oracle))

    sb4 = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-B",
                str(DOC167 / "check_chess_codec167.py"),
                "--binary",
                str(BIN),
            ],
            text=True,
        )
    )
    assert sb4["mismatches"] == 0 and sb4["underpromotions"] > 0, sb4
    return {"g_prod_07_openspiel_othello": othello_parity, "sb4_chess_codec": sb4}


def verify_adversarial_audit_suite():
    pytest_bin = ROOT / "venv/bin/pytest"
    test_file = ROOT / "tests/test_adversarial_audit_20261213.py"
    assert test_file.exists(), f"Missing {test_file}"
    out = subprocess.check_output(
        [str(pytest_bin), str(test_file), "-q"],
        cwd=ROOT,
        text=True,
        timeout=240,
    )
    summary_line = [line.strip() for line in out.splitlines() if line.strip()][-1]
    assert "passed" in summary_line and "failed" not in summary_line, out
    return {
        "test_file": str(test_file.relative_to(ROOT)),
        "test_file_sha256": digest(test_file),
        "summary": summary_line,
        "passed": True,
    }


def main():
    assets, host_engines = hash_engine_assets()
    with tempfile.TemporaryDirectory(prefix="qz172_ext_") as td:
        ext_out = Path(td) / "ext172.json"
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(DOC168 / "external168.py"),
                "--repo",
                str(ROOT),
                "--out",
                str(ext_out),
                "--roots",
                "8",
                "--binary",
                str(BIN),
            ],
            check=True,
            timeout=480,
        )
        ext_data = json.loads(ext_out.read_text())

    summary_cells = []
    tot_valid = tot_illegal = tot_resign = 0
    exact_wdl_regret = {}
    for cell in ext_data["cells"]:
        rows = cell["rows"]
        valid = sum(r.get("legal") is True for r in rows)
        resign = sum(
            r.get("move") == "resign" or r.get("reason") == "resign" for r in rows
        )
        illegal = sum(
            r.get("legal") is False
            and r.get("move") != "resign"
            and r.get("reason") != "resign"
            for r in rows
        )
        tot_valid += valid
        tot_resign += resign
        tot_illegal += illegal
        summary_cells.append(
            {
                "engine": cell["engine"],
                "rule": cell.get("rule", cell.get("lane")),
                "roots": len(rows),
                "valid": valid,
                "resign": resign,
                "illegal": illegal,
                "error": cell.get("error"),
            }
        )
        reg_vals = [
            float(r["regret"])
            for r in rows
            if isinstance(r.get("regret"), (int, float))
        ]
        if reg_vals:
            exact_wdl_regret[
                f"{cell['engine']}:{cell.get('rule', cell.get('lane'))}"
            ] = {
                "n": len(reg_vals),
                "mean_regret": sum(reg_vals) / len(reg_vals),
                "nonzero": sum(v > 0 for v in reg_vals),
            }

    assert tot_illegal == 0 and all(c["error"] is None for c in summary_cells)
    rule_parity = verify_openspiel_othello_and_chess_sb4()
    adv_audit = verify_adversarial_audit_suite()
    ttt_reg = json.loads((RUN / "regret172_ttt.json").read_text())
    oth_reg = json.loads((RUN / "regret172_oth6.json").read_text())

    out = {
        "schema": "origin172_engine_coverage_c05/v1",
        "binary_sha256": digest(BIN),
        "diagnostic_only": True,
        "teacher_targets": False,
        "assets": assets,
        "host_engines": host_engines,
        "total_cells": len(summary_cells),
        "total_probes": sum(c["roots"] for c in summary_cells),
        "total_valid": tot_valid,
        "total_resign": tot_resign,
        "total_illegal": tot_illegal,
        "total_errors": sum(c["error"] is not None for c in summary_cells),
        "cells": summary_cells,
        "exact_wdl_regret": exact_wdl_regret,
        "rule_parity_origin172_binary": rule_parity,
        "adversarial_audit_pytest": adv_audit,
        "native_hard_4000us_exact_simple_regret": {
            "tictactoe": ttt_reg,
            "othello6": oth_reg,
        },
    }
    (D / "engine_coverage.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        f"C05 DONE: {out['total_probes']} probes (valid={tot_valid}, resign={tot_resign}, illegal={tot_illegal}, errors=0) | "
        f"OpenSpiel Othello6/8=0/0, Chess SB4=0 mismatches | audit={adv_audit['summary']}"
    )


if __name__ == "__main__":
    main()
