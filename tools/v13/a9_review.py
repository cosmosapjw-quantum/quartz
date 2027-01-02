"""Read-only offline A9 verification chaining A8 -> A7 -> A6 and checking A9 evidence."""

from __future__ import annotations

import json
from pathlib import Path

from quartz import chess_stockfish as csf, panel_elo as pe
from . import a8_review, a9_sources
from .dev_replay import digest, require

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs/research/quartz-alpha9-20270102"
A8_DAG = ROOT / "docs/research/quartz-alpha8-20270102/DAG.json"


def _read(name: str):
    return json.loads((DOC / name).read_bytes())


def verify() -> dict:
    r8 = a8_review.verify()
    manifest = _read("DAG.json")
    require(manifest["base_a8_dag"] == digest(A8_DAG), "A8 DAG mismatch")
    require(manifest["release"] == "HOLD" and manifest["promotion"] is False, "authority")
    for rel, pin in manifest["binding"].items():
        path = ROOT / rel
        require(
            not path.is_symlink()
            and path.resolve() == path
            and path.is_relative_to(ROOT)
            and digest(path) == pin,
            "A9 drift: " + rel,
        )
    lineage = a9_sources._load_lineage()
    for rel, entry in lineage.items():
        a9_sources._check_real(ROOT / rel, entry["current"], "live")
    campaign = _read("SF1000_CAMPAIGN.json")
    witness = _read("SF1000_WITNESS.json")
    audit_doc = _read("SF1000_AUDIT.json")
    cal_doc = _read("SF19_CALIBRATION.json")
    seals = csf.stamps(campaign)
    require(seals == witness, "A9 SF1000 witness mismatch")
    require(
        cal_doc["stockfish_19_sha256"] == csf.STOCKFISH_19_SHA256
        and campaign["spec"]["stockfish_sha256"] == csf.STOCKFISH_19_SHA256
        and campaign["spec"]["stockfish_version"] == csf.STOCKFISH_19_VERSION
        and campaign["spec"]["effective_anchor_elo"] == float(cal_doc["calibrated_anchors"]["1320"]),
        "A9 Stockfish 19 calibration mismatch",
    )
    require(
        audit_doc["spec_sha"] == pe._digest(campaign["spec"])
        and audit_doc["final_receipt"] == seals[-1]["receipt"],
        "A9 SF1000 receipt mismatch",
    )
    rep_latest = audit_doc["audit"]
    require(
        rep_latest["pairs"] >= csf.MIN_CUTOFF_PAIRS
        and rep_latest["sufficient_cutoff_power"] is True,
        "A9 SF1000 cutoff power missing",
    )
    valsep = _read("VALUE_SEPARATION.json")
    claim_doc = _read("CLAIM_DRAW_INTEGRATION.json")
    ladder = _read("SF_LADDER.json")
    clock_doc = _read("UCI_CLOCK_A9.json")
    return dict(
        a8_verified=True,
        a8_e2_sha=r8["e2_sha"],
        release="HOLD",
        human_elo=None,
        lineage_files=len(lineage),
        candidate_sha=rep_latest["candidate"],
        stockfish_version=campaign["spec"]["stockfish_version"],
        stockfish_sha256=campaign["spec"]["stockfish_sha256"],
        effective_anchor_elo=campaign["spec"]["effective_anchor_elo"],
        sf1000_pairs=rep_latest["pairs"],
        sf1000_score=rep_latest["score"],
        sf1000_elo=rep_latest["sf_elo"],
        sf1000_ci=rep_latest["sf_elo_interval"],
        sf1000_crossed=rep_latest["sf_1000"],
        claim_draw_fires=audit_doc.get("claim_draw_fires", 0),
        value_sep_certified=valsep["search_certified_facts"],
        claim_draw_cases=len(claim_doc["cases"]),
        ladder_players=sorted(ladder["fit"]["players"].keys()),
        clock_launcher=clock_doc["launcher"],
    )


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, allow_nan=False))
