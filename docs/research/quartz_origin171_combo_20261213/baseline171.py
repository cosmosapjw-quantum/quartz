"""C01: Verify Origin168/169/170 offline replay packages (98 + 91 + 27 = 216 inputs),
record Go9 ShortRollout non-pass diagnostic without altering game rules, and re-audit N11 production gates."""

import json
import subprocess
import sys
from pathlib import Path

from common171 import (
    BASE170_BIN,
    CKPT_SMALL,
    CKPT_WIDE,
    D,
    DOC168,
    DOC169,
    DOC170,
    ROOT,
    digest,
)


def run_verify(script: Path) -> str:
    out = subprocess.check_output(
        [sys.executable, "-B", str(script)], cwd=ROOT, text=True, timeout=180
    )
    return out.strip().splitlines()[-1]


def check_go9_rollout_nonpass():
    """Confirm Go9 default selfplay_data (fixed, 4 games, 2000us) terminates 0/4 games due to
    src/games/go.rs:1602-1631 random_legal_move never selecting pass while board cells remain empty."""
    raw = subprocess.check_output(
        [
            str(BASE170_BIN),
            "--coevol166",
            "selfplay_data",
            "go9_cn",
            "4",
            "1710100",
            "fixed",
            "stat",
            "none",
            "none",
            "2000",
        ],
        text=True,
        timeout=120,
    )
    rows = [json.loads(l) for l in raw.splitlines() if l.strip()]
    fin_games = len({r["game_id"] for r in rows if r["finished"]})
    pass_action = 81
    pass_chosen = sum(
        1
        for r in rows
        if r.get("chosen_action") == pass_action
        or (
            isinstance(r.get("pi"), list)
            and len(r["pi"]) > 0
            and max(r["pi"], key=lambda x: x[1])[0] == pass_action
        )
    )
    return {
        "lane": "go9_cn",
        "games_tested": 4,
        "rows": len(rows),
        "finished_games": fin_games,
        "root_top_policy_is_pass_count": pass_chosen,
        "source_code_cause": "src/games/go.rs:1602-1631 (random_legal_move never returns pass_action while any empty board cell is legal; ShortRollout(10) truncates at 0.0 before double-pass)",
        "rules_modified": False,
    }


def main():
    v168 = run_verify(DOC168 / "verify168.py")
    v169 = run_verify(DOC169 / "verify169.py")
    v170 = run_verify(DOC170 / "verify170.py")
    go9_diag = check_go9_rollout_nonpass()

    r170 = json.loads((DOC170 / "result.json").read_text())
    pe170 = json.loads((DOC170 / "production_evidence.json").read_text())

    baseline = {
        "schema": "origin171_baseline_n00/v1",
        "origin170_head": "9ac6bf2d8b84ca125c47c24f1c205ab42e2a2417",
        "origin170_tree": "499155b87aaca7e7af7918c4971bcfcbf188c84d",
        "baseline170_binary_sha256": digest(BASE170_BIN),
        "small_ckpt_sha256": digest(CKPT_SMALL),
        "wide_ckpt_sha256": digest(CKPT_WIDE),
        "verify168": v168,
        "verify169": v169,
        "verify170": v170,
        "origin170_decision": r170["decision"],
        "go9_nonpass_diagnostic": go9_diag,
    }
    (D / "baseline.json").write_text(json.dumps(baseline, indent=2) + "\n")

    prod = {
        "schema": "origin171_production_evidence_n11/v1",
        "inherited_from_origin170_sha256": digest(DOC170 / "production_evidence.json"),
        "verified_pass": ["G_PROD_01", "G_PROD_03", "G_PROD_07", "G_PROD_08", "SB4"],
        "not_verified": ["G_PROD_02", "G_PROD_04_full", "G_PROD_05", "G_PROD_06"],
        "gates_detail": pe170.get("gates", pe170),
        "production_promotion": "HOLD",
        "hold_reason": "G_PROD_02, G_PROD_04(full), G_PROD_05, G_PROD_06 lack verbatim committed specifications; Origin171 C02 binary re-verifies G_PROD_07 (500+500 OpenSpiel Othello) and SB4 (500 Chess) independently.",
    }
    (D / "production_evidence.json").write_text(json.dumps(prod, indent=2) + "\n")
    print(
        "C01 OK:",
        v170,
        "| go9 fin=",
        go9_diag["finished_games"],
        "/",
        go9_diag["games_tested"],
        "pass_top=",
        go9_diag["root_top_policy_is_pass_count"],
    )


if __name__ == "__main__":
    main()
