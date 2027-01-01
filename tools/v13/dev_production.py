"""Read-only v1.3 production successor. No old receipts are migrated."""

import argparse
from collections import Counter
import json
import math
from statistics import mean

from . import recovery as r

PLAN = r.PLAN.with_name("quartz-v1.3-production-20261230")
DATA = r.SRC / "docs/research/quartz-v13-dev-20261230"
PIN = "0bacf0b4f82cadd5416a7e48d27412a5100701d1572bf359f8e2270c6d976e72"
JOINS = {"C08": "X12", "F01": "X13", "C09": "X14", "P01": "X15"}
DONE = tuple(f"X{i:02d}" for i in range(1, 10))


def validate(obj):
    original = r.load_plan()
    prev = json.loads((r.PLAN / "DAG.json").read_text())
    r.require(
        obj["parent_dag"] == r.PIN
        and obj["receipts_inherited"] is False
        and obj["can_publish"] is False,
        "invalid authority",
    )
    r.require(
        obj["thesis"] == r.digest(r.SRC / "docs/THESIS.md")
        and all(
            obj[k] == prev[k]
            for k in (
                "joint",
                "base",
                "base_tree",
                "spec",
                "families",
                "games_tree",
                "target",
            )
        ),
        "changed thesis or gates",
    )
    graph = {}
    for entry in obj["nodes"]:
        k, parents = entry["id"], entry["parents"]
        r.require(
            k not in graph
            and len(set(parents)) == len(parents)
            and set(parents) <= graph.keys(),
            "cycle/duplicate/forward parent",
        )
        if k in original:
            expected = dict(
                original[k],
                parents=original[k]["parents"] + ([JOINS[k]] if k in JOINS else []),
            )
            r.require(entry == expected, f"altered base {k}")
        r.require(
            all(
                entry[field]
                for field in (
                    "title",
                    "work",
                    "experiment",
                    "negative_test",
                    "check",
                    "repair",
                    "output",
                )
            ),
            f"missing contract {k}",
        )
        graph[k] = entry
    r.require(
        set(graph) == set(original) | {f"X{i:02d}" for i in range(1, 16)},
        "node coverage",
    )
    r.require(
        r.affected(graph, ["B00"]) == set(graph)
        and all(
            "P02" in r.affected(graph, [k]) and n["repair"] in graph
            for k, n in graph.items()
        ),
        "detached or invalid repair",
    )
    for k in (*DONE, "X10", "X11", "X12"):
        r.require("C08" in r.affected(graph, [k]), "lost integration dependency")
    return graph


def check_reports(reports):
    r.require(
        all(
            a.get("eligible_for_confirmation") is False
            and a.get("eligible_for_release") is False
            and a.get("scope") == "development_only"
            for a in reports.values()
        ),
        "scope",
    )
    a = reports["latency"]["all"]
    r.require(
        a["paired_on_minus_off_ns"]["n"] == 288
        and all(a["total_ns"][k]["n"] == 576 for k in ("on", "off")),
        "latency coverage",
    )
    s = reports["equal"]["serial"]["exact12"]
    r.require(
        s["count"] == 40
        and all(
            s["work_per_one_replicate"][arm][k] == 480
            for arm in ("cap_A", "cap_B")
            for k in ("rows", "slots", "calls")
        ),
        "unmatched GPU work",
    )
    v = reports["veto"]
    r.require(
        reports["panel"]["files"]["gomoku15_omok.jsonl.gz"] == v["input"]
        and reports["panel"]["binary"] == v["binary"]
        and reports["learning"]["panel_sha256"] == r.digest(DATA / "panel.json"),
        "veto and learning panels differ",
    )
    r.require(
        len(v["cases"]) == v["flagged"] == 15
        and sum(len(c["visited_results"]) for c in v["cases"]) == 58
        and all(
            c["visited_results"]
            and all(x["replies"] for x in c["visited_results"].values())
            and not c["selected_result"]["replies"]
            for c in v["cases"]
        ),
        "veto replay",
    )
    b, ret = reports["boundary"], reports["retimed"]
    r.require(
        ret["q_ns"] == b["boundary_ns"] <= b["parent_ns"]
        and ret["status"] == "SHADOW_ONLY"
        and ret["precommitted"] == r.digest(DATA / "boundary.json"),
        "cost provenance",
    )
    obs = reports["observer"]
    r.require(
        len(obs["checkpoints"]) == 21
        and len(obs["folds"]) == 7
        and obs["series"] == 144,
        "observer coverage",
    )
    primary, sensitivity = reports["learning"], reports["sensitivity"]
    cross, matched = reports["cross"], reports["matched"]
    r.require(
        primary["panel_sha256"]
        == sensitivity["panel_sha256"]
        == cross["panel"]
        == matched["panel"]
        and primary["terminal_games"] == 216
        and cross["rows"] == matched["eval_rows"] == 3211
        and reports["common-audit"]["common_subset"] is True,
        "panel drift",
    )
    seeds = primary["seeds"]
    for result, steps in ((primary, 230), (sensitivity, 255), (matched, 230)):
        fits = result["fits"]
        r.require(
            len(fits) == 6
            and all(t["verified_reload"] and t["steps"] == steps for t in fits)
            and {(t["seed"], t["arm"]) for t in fits}
            == {(seed, arm) for seed in seeds for arm in ("quartz_prod", "fixed")},
            "fit coverage",
        )
    for role, rec in (("primary", primary), ("sensitivity", sensitivity)):
        xs = cross["checkpoint_results"][role]
        r.require(
            {t["sha256"] for t in xs} == {t["ckpt_sha256"] for t in rec["fits"]},
            "weight mismatch",
        )
        for metric in ("macro_mse", "macro_ce"):
            v = {(x["seed"], x["arm"]): x["metrics"][metric] for x in xs}
            diff = mean(v[s, "quartz_prod"] - v[s, "fixed"] for s in seeds)
            r.require(
                math.isclose(
                    diff, cross["comparison"][role][metric]["delta"], abs_tol=1e-12
                ),
                "metric drift",
            )
    h = reports["return"]
    keys = {(g["lane"], g["seed"], g["q_seat"]) for g in h["games"]}
    r.require(
        len(keys) == len(h["games"]) == 54
        and keys
        == {
            (lane, seed, seat)
            for lane in primary["audit"]
            for seed in seeds
            for seat in (1, -1)
        },
        "missing seat",
    )
    counts = Counter(g["result"] for g in h["games"])
    r.require(
        set(counts) <= set("WDLC")
        and all(counts[k] == h["summary"][k] for k in "WDLC"),
        "result mismatch",
    )
    ckpt = {(f["seed"], f["arm"]): f["ckpt_sha256"] for f in primary["fits"]}
    r.require(
        {(t["seed"], t["lane"], t["source"]) for t in h["bindings"]}
        == {(s, l, a) for s, a in ckpt for l in primary["audit"]},
        "missing model/lane probe",
    )
    r.require(
        len(h["bindings"]) == 54
        and all(
            t["sha"] == ckpt[t["seed"], t["source"]]
            and t["states"] > 0
            and t["graph_max_abs"] < 1e-4
            for t in h["bindings"]
        ),
        "deployment drift",
    )

    t, patch, decisions = (
        reports[k] for k in ("tactical", "post_patch", "candidate_decisions")
    )
    r.require(
        t["rule"] == {"safe": [114], "legal": 217, "reply_pairs": 46872}
        and t["returned"]["input"] == h["moves_sha256"]
        and len(t["returned"]["cases"]) == 2
        and all(
            not c["executed"]["replies"]
            and c["visited"]
            and all(v["replies"] for v in c["visited"].values())
            for c in t["returned"]["cases"]
        ),
        "tactical provenance",
    )
    r.require(
        t["repeats"]["debug.after"]["counts"].get("wrong_action", 0) > 0
        and t["repeats"]["release.after"]["counts"] == {"success": 10}
        and all(len(b["rows"]) == 20 for b in t["server"].values()),
        "deadline failures lost",
    )
    r.require(
        t["server"]["after_release"]["sha256"] == patch["binary_sha256"]
        and patch["virtual"]["requests"] == patch["wall"]["requests"] == 288
        and patch["virtual"]["repeat_mismatches"] == 0,
        "patch replay",
    )
    paired = reports["crossover"]
    cells = paired["cells"]
    r.require(
        paired["binaries"] == [reports["latency"]["binary"], patch["binary_sha256"]]
        and paired["requests"] == 2304
        and paired["reference"] == patch["pairs_sha256"]
        and set(cells) == {"before_on", "before_off", "after_on", "after_off"}
        and all(x["n"] == 576 for x in cells.values())
        and paired["historical_late_requests"]
        == sum(patch["wall"][k]["above_8ms"] for k in ("fixed", "quartz_prod"))
        == 35,
        "crossover drift",
    )
    events = paired["events"]
    r.require(
        all(
            e["clock_ns"] > 8000000
            and (
                sum(e["parts"].values()) == e["clock_ns"]
                if e["traced"]
                else e["parts"] is None
            )
            for e in events
        )
        and Counter(e["version"] + ("_on" if e["traced"] else "_off") for e in events)
        == Counter({k: x["late"] for k, x in cells.items()}),
        "event coverage",
    )
    r.require(
        decisions["promotion"] is False
        and decisions["formal_receipt"] is False
        and decisions["scan_trials"] == 0
        and decisions["controller"] == "unchanged_mathematical"
        and {k: v["status"] for k, v in decisions["decisions"].items()}
        == {
            "first_overrun": "shadow_only",
            "cpu_feedback": "withdraw_advantage_claim",
            "reader_learning": "withdraw_advantage_claim",
            "synthetic_cap": "diagnostic_only",
        }
        and all(
            v["reopen"]
            and v["reason"]
            and v["evidence"]
            and all(fn.removesuffix(".json") in reports for fn in v["evidence"])
            for v in decisions["decisions"].values()
        ),
        "candidate promotion or missing data",
    )


def load():
    r.require(r.digest(PLAN / "DAG.json") == PIN, "plan pin")
    obj = json.loads((PLAN / "DAG.json").read_text())
    graph = validate(obj)
    r.require(set(obj["diagnostics"]) == set(DONE), "diagnostic set")
    reports = {}
    for k in DONE:
        refs = obj["diagnostics"][k]
        r.require(
            set(refs) == set(graph[k]["files"]) and graph[k]["output"] in refs,
            "missing diagnostic",
        )
        for fn, sha in refs.items():
            p = DATA / fn
            r.require(
                p.parent == DATA and not p.is_symlink() and r.digest(p) == sha, fn
            )
            reports[p.stem] = json.loads(p.read_text())
    r.require(
        {k: set(v) for k, v in obj["supplement"].items()}
        == {
            "X10": {"tactical.json", "post_patch.json", "crossover.json"},
            "X11": {"candidate_decisions.json"},
        },
        "supplement",
    )
    for group in obj["supplement"].values():
        for fn, sha in group.items():
            p = DATA / fn
            r.require(not p.is_symlink() and r.digest(p) == sha, fn)
            reports[p.stem] = json.loads(p.read_text())
    check_reports(reports)
    return graph, reports


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--changed", nargs="+")
    p.add_argument("--require", choices=["C08", "F01", "P01"])
    args = p.parse_args()
    graph, _ = load()
    _, active, tip, ready = r.state()
    # No X receipt can be written by this reader. Diagnostic results are not formal parents.
    result = dict(
        plan_sha256=PIN,
        nodes=len(graph),
        diagnostic_records=list(DONE),
        formal_X_receipts=0,
        dev_worktree_legacy_replay_count=len(active),
        dev_worktree_legacy_ready=ready,
        ledger_tip=tip,
        open_p0=["X10"],
        p1_decision="no_promotion",
        next_review=["X10", "X11"],
        release="HOLD",
        can_launch=False,
    )
    if args.changed:
        result["recheck"] = sorted(r.affected(graph, args.changed))
    print(json.dumps(result, indent=2))
    if args.require:
        raise SystemExit("HOLD: this plan has no signed migration or release authority")


if __name__ == "__main__":
    main()
