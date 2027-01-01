"""C05: Cross-validate all 8 external game engines (19 cells x 8 roots = 152 probes) on the Origin171 binary,
re-verify 500+500 OpenSpiel Othello6/8 and 500 Chess SB4 parity, and compare HardBudget exact simple regret
for fixed vs signed_switch vs budget_alloc (diagnostic_only=True, teacher_targets=False)."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from common171 import (
    BIN,
    D,
    DOC167,
    DOC168,
    EXT_RT,
    FAMILY,
    OLD166,
    ROOT,
    RUN,
    RUN167,
    digest,
)
from engines170 import hash_engine_assets


def verify_openspiel_othello_and_chess_sb4():
    """Verify G_PROD_07 (500+500 OpenSpiel Othello6/8) and SB4 (500 Chess codec) on Origin171 binary."""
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


def main():
    assets, host_engines = hash_engine_assets()
    with tempfile.TemporaryDirectory(prefix="qz171_ext_") as td:
        ext_out = Path(td) / "ext171.json"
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
    ttt_reg = json.loads((RUN / "regret171_ttt.json").read_text())
    oth_reg = json.loads((RUN / "regret171_oth6.json").read_text())

    out = {
        "schema": "origin171_engine_coverage_n05/v1",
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
        "rule_parity_origin171_binary": rule_parity,
        "native_hard_4000us_exact_simple_regret": {
            "tictactoe": ttt_reg,
            "othello6": oth_reg,
        },
    }
    (D / "engine_coverage.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        f"C05 DONE: {out['total_probes']} probes (valid={tot_valid}, resign={tot_resign}, illegal={tot_illegal}, errors=0) | "
        f"OpenSpiel Othello6/8=0/0, Chess SB4=0 mismatches"
    )


if __name__ == "__main__":
    main()
