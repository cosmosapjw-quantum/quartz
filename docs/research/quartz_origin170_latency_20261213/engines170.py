"""C05 (N05): Cross-validate rules, legal moves, passes/resignations, and exact WDL/simple regret
across all 8 available external game engines (diagnostic_only=True, teacher_targets=False)."""

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from common170 import BIN, D, DOC168, EXT_RT, FAMILY, OLD166, ROOT, RUN167, digest


def hash_engine_assets():
    assets = {}
    targets = {
        "stockfish": ["stockfish/stockfish"],
        "pons": ["pons/c4solver"],
        "gnugo": ["gnugo/gnugo"],
        "mohex": ["mohex/mohex"],
        "rapfi_search": ["rapfi_search/pbrain-rapfi-linux-clang-avx2"],
        "rapfi_nnue": [
            "rapfi_nnue/pbrain-rapfi",
            "rapfi_nnue/mix9svqfreestyle_bsmix.bin.lz4",
        ],
        "nn7": ["nn7/NN7_X1.pt"],
    }
    for eng, rels in targets.items():
        found = {}
        for r in rels:
            p = EXT_RT / r
            if p.exists() and p.is_file():
                found[r] = {"size_bytes": p.stat().st_size, "sha256": digest(p)}
        assets[eng] = found
    # Also scan host PATH for any newly installed system game engines
    host_engines = {}
    for cmd in (
        "stockfish",
        "fairy-stockfish",
        "gnugo",
        "katago",
        "leela",
        "lc0",
        "pachi",
        "fuego",
        "edax",
    ):
        loc = shutil.which(cmd)
        if loc:
            host_engines[cmd] = loc
    return assets, host_engines


def run_exact_regret_checks():
    results = {}
    for lane, fam in (("tictactoe", "tictactoe"), ("othello6", "othello")):
        obs = OLD166 / "exp_b_observers166" / f"obs_lofgo_no_{fam}_plastic_ctm.bin"
        row = {}
        for tag, ctrl, okind, opath in (
            ("fixed", "fixed", "stat", "none"),
            ("signed_switch", "signed_switch", "plastic_ctm", str(obs)),
        ):
            out = subprocess.check_output(
                [
                    BIN,
                    "--coevol166",
                    "exact_regret",
                    lane,
                    "32",
                    "17005",
                    "4000",
                    ctrl,
                    okind,
                    opath,
                    "none",
                ],
                text=True,
                timeout=120,
            )
            row[tag] = json.loads(out)
        results[lane] = row
    return results


def main():
    assets, host_engines = hash_engine_assets()
    with tempfile.TemporaryDirectory(prefix="qz170_ext_") as td:
        ext_out = Path(td) / "ext170.json"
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

    # Summarize passes, resignations, draws, illegal responses, and exact WDL regret
    summary_cells = []
    tot_valid = 0
    tot_illegal = 0
    tot_resign = 0
    exact_wdl_regret = {}
    for cell in ext_data["cells"]:
        rows = cell["rows"]
        valid = sum(r.get("legal") is True for r in rows)
        illegal = sum(r.get("legal") is False for r in rows)
        resign = sum(r.get("resignation") is True for r in rows)
        passes = sum(str(r.get("gtp", "")).lower() == "pass" for r in rows)
        agreements = [r["agreement"] for r in rows if r.get("agreement") is not None]
        wdls = [r["wdl_regret"] for r in rows if "wdl_regret" in r]
        tot_valid += valid
        tot_illegal += illegal
        tot_resign += resign
        if wdls:
            exact_wdl_regret[f"{cell['engine']}:{cell['lane']}"] = {
                "n": len(wdls),
                "mean_wdl_regret": float(sum(wdls) / len(wdls)),
                "nonzero_regret": int(sum(w != 0 for w in wdls)),
            }
        summary_cells.append(
            {
                "engine": cell["engine"],
                "lane": cell["lane"],
                "metric": cell.get("metric"),
                "n_rows": len(rows),
                "valid": valid,
                "illegal": illegal,
                "resignations": resign,
                "passes": passes,
                "agreement_rate": float(sum(agreements) / len(agreements))
                if agreements
                else None,
                "model_sha256": cell.get("model_sha256"),
                "source_sha256": cell.get("source_sha256"),
                "wall_s": cell.get("wall_s"),
                "error": cell.get("error"),
            }
        )

    # Re-verify Othello 6x6 & 8x8 500+500 full games on the NEW Origin170 binary against pinned OpenSpiel 2615cf5b
    othello_500 = []
    with tempfile.TemporaryDirectory() as td:
        for size in (6, 8):
            oracle = RUN167 / f"oracle-build/oracle{size}"
            tr = Path(td) / f"oth{size}.jsonl"
            with tr.open("wb") as f:
                subprocess.run(
                    [BIN, "--coevol166", "othello_verify", "500", str(size)],
                    stdout=f,
                    check=True,
                )
            with tr.open("rb") as f:
                res = json.loads(
                    subprocess.check_output([oracle, str(size)], stdin=f, text=True)
                )
            assert res["games"] == 500 and res["mismatches"] == 0, res
            othello_500.append(dict(res, oracle_sha256=digest(oracle)))

    # Native exact simple-regret evaluation on tictactoe and othello6 endgames
    native_exact = run_exact_regret_checks()

    coverage = {
        "schema": "origin170_engine_coverage_n05/v1",
        "diagnostic_only": True,
        "teacher_targets": False,
        "claim_scope_warning": "External engine agreement/probe rates do NOT substitute for matched same-evaluator win rate or downstream learning gain.",
        "binary_sha256": digest(BIN),
        "installed_ext_runtime_engines": sorted(assets.keys()) + ["open_spiel"],
        "newly_installed_system_engines": host_engines,
        "engine_asset_hashes": assets,
        "requested_roots_per_cell": 8,
        "total_cells": len(summary_cells),
        "total_valid_checks": tot_valid,
        "total_illegal_responses": tot_illegal,
        "total_resignations": tot_resign,
        "total_errors": ext_data["errors"],
        "exact_wdl_regret_probes": exact_wdl_regret,
        "cells": summary_cells,
        "othello_500x2_openspiel_parity_on_origin170_bin": othello_500,
        "native_exact_simple_regret_32pos": native_exact,
    }
    assert coverage["total_errors"] == 0 and coverage["total_illegal_responses"] == 0
    (D / "engine_coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")
    print(
        f"N05 engine_coverage.json written: {coverage['total_cells']} cells, "
        f"valid={tot_valid}, resign={tot_resign}, illegal={tot_illegal}, errors={coverage['total_errors']}"
    )


if __name__ == "__main__":
    main()
