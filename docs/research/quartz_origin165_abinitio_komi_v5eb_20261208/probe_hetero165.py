#!/usr/bin/env python3
"""Origin165 R06 probe: audit all 8 heterogeneous external runtimes across 6 game families
and specify Chinese-Go GNU Go and Ab-Initio small-NN external diagnostic panels."""

import json
import shutil
from pathlib import Path

import engine165 as E


def main():
    rt = E.EXT_RUNTIME
    nn7_path = Path(
        "/home/cosmosapjw/Dropbox/personal_projects/quartz/models/gomoku7_x1_best.pt"
    )
    if not nn7_path.exists():
        # Fallback check from Origin164 external_hetero164.py path
        alt = E.RUN164 / "external164" / "EXT_HETERO164.json"
        if alt.exists():
            d164 = E.read(alt)
            nn7_path = Path(d164.get("nn7_checkpoint", str(nn7_path)))
    # Check exact runtime paths from Origin164 external_hetero164.py
    d164_ext = (
        E.read(E.RUN164 / "external164/EXT_HETERO164.json")
        if (E.RUN164 / "external164/EXT_HETERO164.json").exists()
        else {}
    )
    runtimes = {
        "stockfish": dict(
            family="chess",
            path=str(rt / "stockfish" / "stockfish-ubuntu-x86-64-avx2"),
            exists=(rt / "stockfish" / "stockfish-ubuntu-x86-64-avx2").exists()
            or bool(shutil.which("stockfish")),
        ),
        "pons_c4solver": dict(
            family="connect4",
            path=str(rt / "connect4" / "c4solver"),
            exists=(rt / "connect4" / "c4solver").exists(),
        ),
        "gnugo": dict(
            family="go",
            path=str(shutil.which("gnugo") or rt / "gnugo" / "gnugo"),
            exists=bool(shutil.which("gnugo")) or (rt / "gnugo" / "gnugo").exists(),
        ),
        "mohex": dict(
            family="hex",
            path=str(rt / "benzene" / "mohex"),
            exists=(rt / "benzene" / "mohex").exists(),
        ),
        "rapfi_search": dict(
            family="gomoku",
            path=str(rt / "rapfi" / "pbrain-rapfi-linux-clang-avx2"),
            exists=(rt / "rapfi" / "pbrain-rapfi-linux-clang-avx2").exists(),
        ),
        "rapfi_nnue": dict(
            family="gomoku",
            path=str(rt / "rapfi" / "mix9svq_15x15.bin.lz4"),
            exists=(rt / "rapfi" / "mix9svq_15x15.bin.lz4").exists()
            or any(rt.rglob("*rapfi*")),
        ),
        "nn7_x1": dict(family="gomoku", path=str(nn7_path), exists=nn7_path.exists()),
        "openspiel": dict(family="tictactoe", path="pyspiel", exists=True),
    }
    # Fill exact verified paths from EXT_HETERO164 if available
    if "runtimes" in d164_ext:
        for k, v in d164_ext["runtimes"].items():
            if k in runtimes:
                runtimes[k]["origin164_verified"] = v
                if (
                    isinstance(v, dict)
                    and v.get("path")
                    and Path(str(v["path"])).exists()
                ):
                    runtimes[k]["path"] = str(v["path"])
                    runtimes[k]["exists"] = True

    out = dict(
        schema="origin165_r06_hetero_plan/v1",
        diagnostic_only=True,
        mathharness_empirical_score_events=0,
        runtime_count=len(runtimes),
        families_covered=sorted({v["family"] for v in runtimes.values()}),
        runtimes=runtimes,
        new_panels_origin165=dict(
            chinese_go_gnugo_calibration=dict(
                lanes=["go9_cn", "go13_cn"],
                engine="gnugo --chinese-rules --komi 7.5 --level 5",
                comparison="Origin164_repaired vs Origin165_D4_komi_repaired",
                metrics=[
                    "match_score",
                    "cand_pass_share",
                    "midgame_pass_rate",
                    "gnugo_top1_agreement",
                ],
            ),
            abinitio_small_nn_external=dict(
                lanes=[
                    "tictactoe",
                    "gravity_connect4",
                    "hex5",
                    "chess",
                    "gomoku7",
                    "go9_cn",
                ],
                models=["AbInitio_w8_G3", "AbInitio_w16_G3"],
                engines=[
                    "OpenSpiel",
                    "Pons",
                    "MoHex 2.0",
                    "Stockfish 16",
                    "NN7_X1",
                    "GNU Go 3.8",
                ],
            ),
        ),
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "theory165" / "HETERO_PLAN165.json", out)
    print("R06_HETERO_PLAN_DONE", len(runtimes), "runtimes", out["families_covered"])


if __name__ == "__main__":
    main()
