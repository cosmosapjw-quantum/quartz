"""Replay alpha.4 policy contrasts and family sensitivity from public files, CPU only."""

from collections import defaultdict
from fractions import Fraction
from statistics import mean
from pathlib import Path
import json
import math

from .a4_confirm import DOC
from .dev_replay import DEV, GAMES, digest, require

PREV = DOC.with_name("quartz-alpha3-20270101")
SEEDS = (4109201, 4109202, 4109203)
MODES = ("CC", "PR", "TR")
FIELDS = ("regret", "soft", "mse")


def read(path):
    return json.loads(path.read_text())


def contrast(row):
    """Logit CE gradients at the same prediction. No fitted weights enter the identity."""
    bounds = row["bounds"]
    require(all(lo == u for _, lo, u in bounds), "exact only")
    best = [a for a, lo, _ in bounds if lo == max(v for _, v, _ in bounds)]
    raw = {a: Fraction(v) for a, v in row["visits"]}
    p = {a: raw.get(a, Fraction()) / sum(raw.values()) for a, _, _ in bounds}
    z = sum(p[i] for i in best)
    uniform = Fraction(1, len(best))
    pr = {i: p[i] / z if z else uniform for i in best}
    tr = {i: p[i] + (1 - z) * uniform for i in best}
    l1 = sum(abs(pr[i] - tr[i]) for i in best)
    require(
        l1 == (1 - z) * sum(abs(w - uniform) for w in pr.values())
        and sum(pr.values()) == sum(tr.values()) == 1
        and (l1 > 0) is row["distinct"],
        "logit contrast",
    )
    return l1, 2 * (1 - z)


def gradients(rows, reported):
    output = {}
    for k in sorted(reported):
        values = [contrast(r) for r in rows if r["lane"] == k and r["role"] == "train"]
        cc = sum(v for _, v in values)
        total = sum(v for v, _ in values)
        changed = sum(v > 0 for v, _ in values)
        prev = reported[k]
        require(
            prev["rows"] == len(values)
            and prev["changed"] == changed
            and math.isclose(prev["l1_sum"], float(total), abs_tol=1e-12),
            "gradient",
        )
        output[k] = dict(
            n=len(values), changed=changed, pr_tr=float(total), cc_tr=float(cc)
        )
    return output


def means(rows, fields):
    return {key: mean(r[key] for r in rows) for key in fields}


def groupby(rows, fn):
    out = defaultdict(list)
    for r in rows:
        out[fn(r)].append(r)
    return out


def summarize(points):
    by_group = groupby(points, lambda t: (t["lane"], t["gid"]))
    nll = [p["nll"] for p in points if p["strict"]]
    return dict(
        n=len(points),
        groups=len(by_group),
        optimal=sum(p["best"] for p in points),
        hits_strict=sum(p["strict"] and p["hit"] for p in points),
        nll_strict=mean(nll) if nll else None,
        regret=mean(p["regret"] for p in points),
        mse=mean(p["sqerr"] for p in points),
        group_regret=mean(
            mean(p["regret"] for p in group) for group in by_group.values()
        ),
    )


def probe(data, refs):
    points = data["points"]
    keys = {(p["lane"], p["orbit"]) for p in points}
    require(
        len(points) == len(keys) == 136 and keys == refs.keys(), "evaluation partition"
    )
    for p in points:
        r = refs[p["lane"], p["orbit"]]
        y = {i: lo for i, lo, _ in r["bounds"]}
        top = max(y.values())
        a = p["action"]
        require(
            type(a) is int
            and a in y
            and p["gid"] == r["gid"]
            and p["strict"] is r["strict"]
            and p["best"] is (y[a] == top)
            and p["hit"] is (a == r["corrected"])
            and p["unique"] is (r["survivors"] == 1)
            and math.isfinite(p["value"])
            and p["sqerr"] == (p["value"] - top) ** 2
            and p["regret"] == top - y[a],
            "evaluation labels",
        )
        if p["strict"]:
            require(math.isfinite(p["nll"]) and p["nll"] >= 0, "nll")
        else:
            require(p["nll"] is None, "nll")
    strict = [p for p in points if p["strict"]]
    (single,) = [p for p in strict if p["lane"] == "hex5"]
    require(len(strict) == 37 and single["gid"] == 93, "strict cohort")
    s = summarize(strict)
    require(
        s["hits_strict"] == data["hits"]
        and s["optimal"] == data["best"]
        and s["nll_strict"] == data["nll"]
        and s["mse"] == data["mse"]
        and sum(p["hit"] and p["unique"] for p in strict) == data["unique"],
        "summary mismatch",
    )
    out = {"hex": single, "all": summarize(points), "strict": s}
    for key, subset in (("all", points), ("strict", strict)):
        out[key + "_families"] = {
            f: summarize(pts)
            for f, pts in groupby(subset, lambda p: GAMES[p["lane"]]).items()
        }
    return out


def exact(score):
    lanes = score["lanes"]
    require(
        set(lanes) == {"othello6", "othello8", "hex5", "gravity_connect4", "gomoku7"}
        and all(r["n"] == 256 for r in lanes.values()),
        "exact coverage",
    )
    families = defaultdict(list)
    for k, r in lanes.items():
        require(
            0 <= r["miss"] <= r["vary"] <= 256
            and r["miss"] <= r["regret"] <= 2 * r["miss"]
            and 0 <= r["soft"] <= 2
            and math.isfinite(r["mse"])
            and r["mse"] >= 0,
            "lane",
        )
        families[GAMES[k]].append(dict(r, regret=r["regret"] / r["n"]))
    fs = {f: means(v, FIELDS) for f, v in families.items()}
    require(
        fs == score["families"]
        and means(fs.values(), FIELDS) == score["macro"]
        and sum(r["regret"] for r in lanes.values()) == score["total"],
        "macro",
    )
    return {
        "macro": score["macro"],
        "families": fs,
        "omit": {
            skip: means([r for f, r in fs.items() if f != skip], FIELDS) for skip in fs
        },
    }


def paired(model):
    fits = model["fits"]
    require(
        all(type(model[k]) is type(v) and model[k] == v for k, v in DEV.items()),
        "scope",
    )
    require(
        model["rows"] == 3521
        and len(fits) == 9
        and len(set(model["loss_hashes"].values())) == 3
        and len({r["checkpoint"] for r in fits}) == 9,
        "fits",
    )
    for seed in SEEDS:
        block = [r for r in fits if r["seed"] == seed]
        require(
            {r["treatment"] for r in block} == set(MODES)
            and len({(r["initial"], r["order"]) for r in block}) == 1
            and all(
                r["verified_reload"] is True
                and r["steps"] == 295
                and r["loss_hash"] == model["loss_hashes"][r["treatment"]]
                for r in block
            ),
            "pairing",
        )


def build():
    src = DOC / "MODEL.json"
    model = read(src)
    paired(model)
    archive = read(PREV / "RESCORE.json")
    require(
        model["source"] == digest(Path(__file__).with_name("a4_model.py"))
        and model["panel"]
        == digest(DOC / "rows.json")
        == read(DOC / "CONFIRM.json")["panel"]
        and model["inputs"] == archive["inputs"]
        and model["heldout"] == read(PREV / "MODEL.json")["heldout"],
        "binding",
    )
    rows = read(DOC / "rows.json")
    train = gradients(rows, model["grad"])
    refs = {(r["lane"], r["orbit"]): r for r in rows if r["role"] == "eval"}
    by_mode = {}
    for m in MODES:
        group = []
        for fit in sorted(
            (r for r in model["fits"] if r["treatment"] == m), key=lambda r: r["seed"]
        ):
            general = fit["general"]
            require(
                set(general["lanes"]) == set(GAMES)
                and sum(r["n"] for r in general["lanes"].values()) == 3542,
                "general",
            )
            losses = {}
            for field in ("ce", "mse"):
                fs = groupby(list(general["lanes"]), lambda k: GAMES[k])
                losses[field] = mean(
                    mean(general["lanes"][k][field] for k in keys)
                    for keys in fs.values()
                )
                require(losses[field] == general["macro_" + field], "general macro")
            group.append(
                dict(
                    seed=fit["seed"],
                    checkpoint=fit["checkpoint"],
                    general=losses,
                    defense=fit["oldhits"],
                    exact=exact(fit["exact"]),
                    **probe(fit["challenge"], refs),
                )
            )
        fam = group[0]["exact"]["families"]
        agg = dict(
            exact=means([e["exact"]["macro"] for e in group], FIELDS),
            general=means([e["general"] for e in group], ("ce", "mse")),
            families={
                k: means([e["exact"]["families"][k] for e in group], FIELDS)
                for k in fam
            },
            omit={
                k: means([e["exact"]["omit"][k] for e in group], FIELDS) for k in fam
            },
        )
        for subset in ("all", "strict"):
            agg[subset] = means(
                [e[subset] for e in group],
                ("regret", "mse", "group_regret", "nll_strict"),
            )
            agg[subset]["optimal_total"] = sum(e[subset]["optimal"] for e in group)
            agg[subset]["hits_strict_total"] = sum(
                e[subset]["hits_strict"] for e in group
            )
        by_mode[m] = dict(fits=group, mean=agg)
    return dict(
        **DEV,
        source=digest(Path(__file__)),
        model=digest(src),
        panel=model["panel"],
        inputs=model["inputs"],
        gradient=train,
        arms=by_mode,
    )


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True, allow_nan=False, indent=2))
