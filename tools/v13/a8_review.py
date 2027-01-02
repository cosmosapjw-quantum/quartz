"""Read-only, offline A8 verification chaining A7 and binding all A8 artifacts."""

import json
from pathlib import Path

from quartz import chess_stockfish as csf, panel_elo as pe
from . import a7_review
from .dev_replay import digest, require

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs/research/quartz-alpha8-20270102"
A7_DAG = ROOT / "docs/research/quartz-alpha7-20270101/DAG.json"


def _read(name: str):
    return json.loads((DOC / name).read_bytes())


def verify() -> dict:
    r7 = a7_review.verify()
    manifest = _read("DAG.json")
    require(manifest["base_a7_dag"] == digest(A7_DAG), "A7 DAG mismatch")
    require(manifest["release"] == "HOLD" and manifest["promotion"] is False, "authority")
    from .a9_sources import historical_a8

    for rel, pin in manifest["binding"].items():
        path = ROOT / rel
        require(
            not path.is_symlink()
            and path.resolve() == path
            and path.is_relative_to(ROOT)
            and historical_a8(path) == pin,
            "A8 drift: " + rel,
        )
    campaign = _read("SF1000_CAMPAIGN.json")
    witness = _read("SF1000_WITNESS.json")
    audit_doc = _read("SF1000_AUDIT.json")
    seals = csf.stamps(campaign)
    require(seals == witness, "SF1000 witness mismatch")
    require(
        audit_doc["spec_sha"] == pe._digest(campaign["spec"])
        and audit_doc["final_receipt"] == seals[-1]["receipt"],
        "SF1000 receipt mismatch",
    )
    valsep = _read("VALUE_SEPARATION.json")
    duel = _read("EQUAL_COST_DUEL.json")
    ladder = _read("SF_LADDER.json")
    cycle_doc = _read("A8_CYCLE.json")
    last_gen = cycle_doc["results"][-1]["summary"]
    require(
        last_gen["fit"]["proof"] == 0
        and last_gen["fit"]["candidate"] == audit_doc["attempts"][-1]["audit"]["candidate"]
        and duel["e2_sha"] == last_gen["fit"]["candidate"],
        "A8 E2 lineage mismatch",
    )
    return dict(
        a7_verified=True,
        a7_prior=r7["prior"],
        release="HOLD",
        human_elo=None,
        e2_sha=last_gen["fit"]["candidate"],
        e2_panel_elo=last_gen["panel"]["panel"]["elo"],
        sf1000_attempts=len(campaign["attempts"]),
        sf1000_final_receipt=seals[-1]["receipt"],
        sf1000_last=audit_doc["attempts"][-1].get("audit", {}).get("sf_elo"),
        sf1000_crossed=audit_doc["attempts"][-1].get("audit", {}).get("sf_1000"),
        value_sep_certified=valsep["search_certified_facts"],
        duel_virtual_score=duel["clocks"]["virtual"]["score"],
        duel_wall_score=duel["clocks"]["wall"]["score"],
        ladder_slope_a=ladder["fit"]["slope_a"],
    )


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, allow_nan=False))
