"""Read-only QUARTZ/CLIPR experimental subgraph. No migration, production or publishing."""

import json
from pathlib import Path
from . import dev_production as parent
from . import dev_replay as d
from .fusion_reader import DOC

PIN = "2b103e0a2a2f4a196f28c58d7e56e8948d12269d30f7f7febf686cbd961b0738"
PARENTS = {
    "QF1": [],
    "QF2": ["QF1"],
    "QF3": ["QF1"],
    "QF4": ["QF2"],
    "QF5": ["QF3"],
    "QF6": ["QF5"],
    "QF7": ["QF6"],
    "QF7a": ["QF7"],
    "QF8": ["QF2", "QF3", "QF4", "QF7a"],
}


def check(plan, r):
    require = d.require
    require(
        plan["parent"] == parent.PIN
        and plan["can_launch"] is False
        and plan["join"]
        == {"X10": ["QF2", "QF3"], "X11": ["QF4", "QF6", "QF7", "QF7a"], "X12": ["QF8"]}
        and all(
            all(n[k] for k in ("goal", "check", "failure", "outcome"))
            for n in plan["nodes"]
        )
        and plan["release"] == "HOLD"
        and len(plan["nodes"]) == len(PARENTS)
        and {n["id"]: n["parents"] for n in plan["nodes"]} == PARENTS,
        "scope or missing predecessor",
    )
    require(
        plan["clipr"] == "b9462d3ac57d0f0f0a5a61caf5db6283c8c800f9"
        and plan["quartz"] == "d70194bf4fb751fba56786d78da050932f2ae6a5",
        "source anchors",
    )
    require(
        all(all(a[k] == v for k, v in d.DEV.items()) for a in r.values()),
        "non-development report",
    )
    link, cert, reader, cap, o, v = [
        r[k] for k in ("link", "cert", "reader", "capture", "observer", "value")
    ]
    old = parent.DATA
    require(
        link["joined"] == json.loads((old / "crossover.json").read_text())["joined"]
        and link["historical"]["irreducible_for_suffix"] == 127
        and link["exact_ttt"]["states"] == 5478,
        "history",
    )
    require(
        len(cert["cases"]) == 15
        and all(
            z["safe"] == [z["chosen"]]
            and z["chosen"] not in z["visited"]
            and z["target"] == [[z["chosen"], 1.0]]
            for z in cert["cases"]
        )
        and sum(z["role"] == "train" for z in cert["cases"]) == 9
        and cert["panel"] == reader["panel"] == d.digest(old / "panel.json")
        and reader["cert"] == d.digest(DOC / "cert.json"),
        "labels",
    )
    require(
        len(reader["fits"]) == 9
        and all(
            f["verified_reload"] and f["steps"] == 255 and len(f["prob"]) == 6
            for f in reader["fits"]
        )
        and {(f["seed"], f["treatment"]) for f in reader["fits"]}
        == {
            (s, m)
            for s in (301230001, 301230002, 301230003)
            for m in ("visit", "proof", "mask")
        },
        "fit coverage",
    )
    require(
        cap["rc"] == v["binary"] == cert["binary"] == d.BINARY
        and cap["raw"] == o["raw"] == v["input"]
        and cap["ckpt"] == v["ckpt"]
        and v["obs"] == cap["lanes"]["tictactoe"]["obs"]
        and sum(t["n"] for t in cap["lanes"].values()) == 2250
        and sum(t["n"] for t in o["lanes"].values()) == 1665
        and set(o["lanes"]) == set(cap["lanes"]) == set(d.GAMES),
        "capture",
    )
    require(
        o["delay"] == 2
        and set(o["folds"]) == set(d.GAMES.values())
        and all(
            x["reloaded"]
            and set(x["train_lanes"]) == {k for k, f in d.GAMES.items() if f != fam}
            for fam, x in o["folds"].items()
        ),
        "family leakage",
    )
    require(
        v["model"] == o["folds"]["tictactoe"]["sha"]
        and len(v["calibration"]) == len(v["evaluation"]) == 84
        and len(set(v["calibration"] + v["evaluation"])) == 168,
        "training/test overlap",
    )
    require(
        v["requests"] == 1344
        and [t["k"] for t in v["results"]] == list(range(8))
        and all(
            set(t["regret"]) == set(v["totals"])
            and len(t["delta_over_flip"]) == 42
            and sum(t["delta_over_flip"])
            == t["regret"]["neural_flip"] - t["regret"]["neural_value"]
            for t in v["results"]
        )
        and all(
            sum(t["regret"][k] for t in v["results"]) == count
            for k, count in v["totals"].items()
        ),
        "incomplete values",
    )
    diag = r["ablation"]
    expected = {
        p + "_" + g + "_" + a
        for p in ("pair", "neural")
        for g in ("flip", "value")
        for a in ("uniform", "likelihood", "reopen")
    }
    require(
        diag["tickets"] == v["tickets"]
        and diag["model"] == v["model"]
        and diag["post_hoc"] is True
        and set(diag["results"]) == set(diag["totals"]) == expected,
        "ablation scope",
    )
    for key, series in diag["results"].items():
        require(
            len(series) == 8
            and all(
                len(t["chosen"]) == 42
                and all(j in (0, 1) for j in t["chosen"])
                and 0 <= t["regret"] <= 168
                for t in series
            )
            and sum(t["regret"] for t in series) == diag["totals"][key],
            "ablation mismatch",
        )
        base = key.removesuffix("_reopen")
        if base in v["totals"]:
            require(
                [t["regret"] for t in series]
                == [t["regret"][base] for t in v["results"]],
                "decision ledger",
            )
    styles = plan["style_hashes"]
    require(
        plan["code_before_style"] == "44248ff70f0cc24f02e0b742860cad303243245c"
        and set(styles) == {"dev_link", "fusion_queries", "fusion_reader"},
        "source mapping",
    )
    for name, z in (
        ("fusion_ablation", diag),
        ("fusion_value", v),
        ("fusion_observer", o),
        ("fusion_reader", reader),
        ("fusion_queries", cap),
        ("dev_link", link),
        ("dev_link_exact", link["exact_ttt"]),
    ):
        require(
            [z["source"], d.digest(Path(__file__).with_name(name + ".py"))]
            == styles.get(name, [z["source"], z["source"]]),
            "code mismatch " + name,
        )


def load():
    parent.load()
    p = DOC / "FUSION_DAG.json"
    d.require(d.digest(p) == PIN, "plan pin")
    plan = json.loads(p.read_text())
    r = {}
    for name, h in plan["artifacts"].items():
        path = DOC / name
        d.require(
            path.parent == DOC and not path.is_symlink() and d.digest(path) == h, name
        )
        if name.endswith(".json"):
            r[path.stem] = json.loads(path.read_text())
    check(plan, r)
    return plan, r


if __name__ == "__main__":
    plan, r = load()
    print(
        d.encode(
            dict(
                nodes=len(plan["nodes"]),
                diagnostics=len(r),
                join=plan["join"],
                release="HOLD",
                can_launch=False,
            )
        )
    )
