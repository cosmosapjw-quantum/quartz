"""Read-only, offline A7 recheck. Verify immutable checksums, results and authority."""

import json
import math
from . import a6_plan as prior, a7_verify_witness as witness
from .dev_replay import digest, require
from .a7_study import sign
from quartz.stability import assess
from .a7_cycle import ENGINE

ROOT = prior.ROOT
DOC = ROOT / "docs/research/quartz-alpha7-20270101"
PIN = "59456d41c1fb2ae57f7fd557f6faaf8c5bed88a0469d08a5cb823dfbe811b36b"
NODES = {
    "A7VALUE": "raw_value_not_accepted",
    "A7MIX": "matched_updates_cost_not_equal",
    "A7TIME": "clock_and_rules_scoped",
    "A7OPS": "bounded_restart_only",
    "A7HUMAN": "no_human_games",
    "A7REVIEW": "supervised_only",
}


def data(k):
    return json.loads((DOC / (k + ".json")).read_bytes())


def verify():
    require(digest(prior.PLAN / "DAG.json") == PIN, "prior DAG")
    parent = prior.load()
    require(set(NODES) == {r["id"] for r in parent["followup"]}, "graph fork")
    manifest = data("DAG")
    require(
        manifest["base"] == PIN
        and manifest["release"] == "HOLD"
        and manifest["promotion"] is False
        and manifest["nodes"]
        == [dict(n, status=NODES[n["id"]]) for n in parent["followup"]],
        "authority",
    )
    from .a8_sources import historical_a7

    for name, pin in manifest["binding"].items():
        path = ROOT / name
        require(
            path.resolve() == path
            and path.is_relative_to(ROOT)
            and historical_a7(path) == pin,
            "drift " + name,
        )
    totals = []
    for k in ("G3", "FIXED"):
        trial = data(k)
        report = assess(campaign=True, **trial["ledger"])
        count = 0
        for attempt, item in zip(report["attempts"], trial["results"], strict=True):
            diag = attempt.pop("stability")
            row = item["summary"]
            count += len(row["fit"]["losses"])
            require(
                row["panel"] == attempt
                and row["fit"]["candidate"] == attempt["candidate"]
                and not row["automatic_promotion"]
                and count == item["optimizer_steps"],
                "campaign mismatch",
            )
            if k == "FIXED":
                require(row["engine"] == ENGINE, "obsolete binary")
                gui = data("UCI_F" + str(row["generation"]))
                require(
                    len(gui["rows"]) == 8
                    and any(
                        ENGINE in line and attempt["candidate"] in line
                        for line in gui["transcript"]
                    ),
                    "clock model",
                )
        totals.append(
            dict(
                campaign=k,
                steps=count,
                receipt=trial["receipt"],
                last=attempt["candidate"],
                elo=attempt["panel"]["elo"],
                without_random=diag["without"]["random"],
            )
        )
    checked = witness.verify(
        [DOC / (k + ".json") for k in ("ONE", "TWO", "THREE")], True
    )
    require(checked == data("PROOF"), "witness")
    for probe in (*data("CONFIRM").values(), data("BALANCE")["results"]):
        for entry in probe.values():
            proof = entry["proof"]
            require(
                all(
                    math.isclose(proof[key], v, rel_tol=1e-13)
                    for key, v in sign(proof["values"]).items()
                ),
                "value error",
            )
    mix = data("MIX_RAW")
    require(
        data("ORIGINS")["original"] == digest(DOC / "MIX_RAW.json"), "correction scope"
    )
    for i, r in enumerate(mix["rounds"], 3):
        arms = r["fit"]
        require(
            arms["M"]["order"] == arms["S"]["order"]
            and data("ORIGINS")["arms"]["S" + str(i)]["source_sf"] == 0,
            "mixed intervention",
        )
    for clock in ("wall", "virtual"):
        row = mix["duel"][clock]
        require(
            row["games"] == 32
            and row["overlap"] == 0
            and (row["W"] + row["D"] / 2) / 32 == row["rating"]["score"],
            "direct comparison",
        )
    registration = data("REGISTRATION")
    require(
        [r["visible"] for r in registration] == [0, 1, 1, 2]
        and len({r["stamp"] for r in registration}) == 1
        and all(r["signal"] == -9 for r in registration),
        "registration fault",
    )
    rules = data("RULES")
    require(rules["a7-wall"]["binary"] == ENGINE, "rules drift")
    require(
        len(data("FAULTS")["runs"]) == 12
        and len({x["receipt"] for x in data("FAULTS")["runs"]}) == 1,
        "journal",
    )
    require(
        all(
            x["returncode"] == -9
            and x["replay"] == mix["rounds"][0]["fit"]["M"]["candidate"]
            for x in data("GPU")["fault"].values()
        ),
        "CUDA replay",
    )
    return dict(
        prior=len(parent["nodes"]),
        current=NODES,
        release="HOLD",
        human_games=0,
        human_elo=None,
        proof_epd=checked["distinct_epd"],
        campaigns=totals,
    )


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, allow_nan=False))
