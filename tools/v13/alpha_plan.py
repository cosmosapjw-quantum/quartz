"""Verify the delivered alpha.2 against the previous graph and typed evidence."""

import argparse
import json
from pathlib import Path
from . import alpha_package as pkg, proto_plan as prior
from .dev_replay import require, digest, DEV
from .alpha_runtime import SUPPORTED

ROOT = prior.ROOT
DOC = pkg.REPORT
PLAN = prior.PLAN.with_name("quartz-v1.3-production-alpha2-20270101")
SHIP = "2233ac465b8a2bb92f05357ea2d720c9bca74162"
BASE = "bfa86215fce01ac91246e6e5c958fed611710d97"
PIN = "7c86ac9c34fa67fa8b2e8988a5f4842fee28c5467514b7257b1cbabed674d1c5"
REVIEWS = {
    "K01": ("PLAY_PLAN", "27 new development starts"),
    "K02": ("PLAY", "Count logical blocks and physical batches separately"),
    "K03": ("WIRE", "Fixed-work comparison on remote ZIP"),
    "K04": ("CAUSE", "Direct action effects separated from trajectory variation"),
    "K05": ("NATIVE", "Rust in-process proof and refutation"),
    "K06": ("BENCH", "Trace parity and matched CPU costs"),
    "K07": ("DELIVERY", "Seven advisory observers, no controller replacement"),
    "K08": ("LEARN", "Paired OO, CC and PR training, no PR promotion"),
    "K09": ("GPU", "Bit-matched inference and scoped build tests"),
    "K10": ("DELIVERY", "Opt-in native package delivered"),
}
FUTURE = [
    (
        "A3DATA",
        ["K01", "K08"],
        "Split by symmetry before generating new certified training histories",
    ),
    (
        "A3LEDGER",
        ["K02", "K03"],
        "Resume an interrupted tree without duplicate payment",
    ),
    (
        "A3EXACT",
        ["K04", "K05"],
        "Treat horizon uncertainty separately from exact endgame values",
    ),
    (
        "A3MODEL",
        ["A3DATA", "A3EXACT"],
        "Contrast certified mass transport with CC and PR on fixed updates",
    ),
    (
        "A3CLOCK",
        ["A3LEDGER", "A3MODEL", "K06", "K07"],
        "Compare both fixed work and fresh real-time games",
    ),
    ("A3BUILD", ["K09"], "Reproduce both historical and integrated execution trees"),
    (
        "A3REVIEW",
        ["A3BUILD", "A3CLOCK", "K10"],
        "Decide whether a frozen full-engine candidate can be proposed",
    ),
]


def bindings():
    from .a6_migration import binding

    paths = [
        PLAN / "PLAN_KO.md",
        *DOC.iterdir(),
        *(ROOT / "tools/v13").glob("alpha_*.py"),
        *(ROOT / "tests").glob("test_v13_alpha_*.py"),
        ROOT / ".github/workflows/quartz-alpha2.yml",
        pkg.ZIP,
        Path(str(pkg.ZIP) + ".sha256"),
        *pkg.code().values(),
    ]
    out = {}
    for p in sorted(paths):
        if p == Path(__file__).resolve():
            continue
        require(
            p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(ROOT),
            "binding",
        )
        name, pin = binding(p)
        out[name] = pin
    return out


def build():
    x = json.loads((prior.PLAN / "DAG.json").read_text())
    for n in x["nodes"]:
        if n["id"] in REVIEWS:
            k, note = REVIEWS[n["id"]]
            n["alpha2_review"] = dict(
                report=str((DOC / (k + ".json")).relative_to(ROOT)), note=note
            )
    x["previous_prototype"] = x["prototype"]
    x.update(
        schema="quartz.v13.production-plan.11",
        parent_dag=prior.PIN,
        alpha2_base=BASE,
        alpha2_bindings=bindings(),
        prototype=dict(
            version=pkg.VERSION,
            state="DELIVERED",
            scope="opt-in Linux native engine with optional CUDA",
            commit=SHIP,
            default=False,
            path=str(pkg.ZIP.relative_to(ROOT)),
            sha256=digest(pkg.ZIP),
        ),
        followup=[
            dict(id=k, parents=dep, task=work, status="planned")
            for k, dep, work in FUTURE
        ],
    )
    return x


def validate(plan):
    require(
        json.dumps(plan, sort_keys=True) == json.dumps(build(), sort_keys=True),
        "graph drift",
    )
    require(
        len(plan["nodes"]) == 130
        and plan["release"] == "HOLD"
        and not plan["can_launch"]
        and not plan["can_publish"],
        "authority",
    )
    known = {n["id"] for n in plan["nodes"]}
    for row in plan["followup"]:
        require(row["id"] not in known and set(row["parents"]) <= known, "edge")
        known.add(row["id"])
    return plan


def impact(plan, ids):
    nodes = plan["nodes"] + plan["followup"]
    require(set(ids) <= {n["id"] for n in nodes}, "node")
    out = set(ids)
    while True:
        nxt = out | {n["id"] for n in nodes if out.intersection(n["parents"])}
        if nxt == out:
            return sorted(out)
        out = nxt


def data():
    return {p.stem: json.loads(p.read_text()) for p in DOC.glob("*.json")}


def check(r):
    require(len(r) == 11, "reports")
    tx = r["TRANSPORT"]
    require(
        tx["source"] == digest(ROOT / "tools/v13/alpha_transport.py")
        and tx["training"] == r["LEARN"]["train"]
        and tx["fitted"] is False
        and tx["prospective"] == "alpha.3"
        and tx["n"] == 856,
        "retrospective",
    )
    require(
        all(
            all(z[k] == v and type(z[k]) is type(v) for k, v in DEV.items())
            for z in r.values()
        ),
        "scope",
    )
    for key, name, src in [
        ("LEARN", "source", "learn"),
        ("LEARN", "audit", "learn_audit"),
        ("NATIVE", "benchmark", "edge"),
        ("PLAY", "audit", "play_audit"),
        ("PLAY_PLAN", "generator", "play_plan"),
        ("PLAY_COMPARE", "source", "play_compare"),
        ("BENCH", "source", "bench"),
        ("WIRE", "source", "wire"),
        ("GPU", "source", "gpu"),
        ("GPU", "code", "reader"),
        ("CAUSE", "source", "cause"),
    ]:
        require(r[key][name] == digest(ROOT / f"tools/v13/alpha_{src}.py"), key)
    p, learn, b, v, wire, g = [
        r[k] for k in ("PLAY", "LEARN", "BENCH", "DELIVERY", "WIRE", "GPU")
    ]
    require(
        p["design"]["binary"]
        == v["engine"]
        == v["rebuilt"]
        == r["NATIVE"]["engine"]
        == g["engine"]
        == wire["engine"]
        == b["engine"]
        == pkg.NATIVE,
        "engine",
    )
    require(
        v["zip"] == wire["archive"] == digest(pkg.ZIP)
        and v["models"]["OO"] == wire["OO"],
        "published files",
    )
    require(
        {(a["game"], a["model"]) for a in v["tested"]}
        == {(k, m) for k in pkg.FAMILY for m in ("OO", "CC", "PR")}
        and len(v["tested"]) == 27
        and all(a["blocks"] > 0 and a["sims"] > 0 for a in v["tested"]),
        "package",
    )
    require(
        len(learn["fits"]) == 9
        and all(
            a["steps"] == 255 and a["verified_reload"] is True for a in learn["fits"]
        )
        and learn["prior_identical_tensors"] == 402
        and sum(learn["changed"].values()) == 4
        and learn["gate_comparisons"] == 856,
        "training",
    )
    weights = {
        str(a["seed"]) + "-" + a["treatment"] + ".pt": a["checkpoint"]
        for a in learn["fits"]
    }
    require(
        weights == p["design"]["models"]
        and all(weights[f"4109201-{m}.pt"] == h for m, h in v["models"].items()),
        "weights",
    )
    require(
        p["design"]["plan"] == r["CAUSE"]["plan"] == digest(DOC / "PLAY_PLAN.json")
        and r["PLAY_PLAN"]["training"] == learn["train"]
        and p["design"]["runner"] == digest(ROOT / "tools/v13/alpha_play.py"),
        "inputs",
    )
    require(
        p["games"] == 756
        and p["groups"] == 81
        and p["active_weights"] == 9
        and p["clock"]["n"] == 31163
        and p["clock"]["late"] == 25
        and p["opening_overlap"] == 0
        and p["cost"]["native"] == 14566,
        "wall",
    )
    require(
        r["CAUSE"]["play"] == r["PLAY_COMPARE"]["play"] == digest(DOC / "PLAY.json")
        and r["CAUSE"]["observed"] == p["cost"]["changed"] == 38
        and len(r["CAUSE"]["records"]) == 270,
        "diagnosis",
    )
    require(
        sum(m["positions"] for m in r["NATIVE"]["games"].values()) == 2277
        and len(r["NATIVE"]["invalid"]) == 20,
        "rules",
    )
    require(
        (b["replay"]["post"], b["replay"]["roots"], b["replay"]["n"])
        == (127932, 47535, 1188),
        "bounds",
    )
    require(
        len(g["cells"]) == 81
        and all(
            a["exact"] is True
            and a["max_abs"] == 0
            and a["full"]["n"] == a["fast"]["n"] == 24
            for a in g["cells"]
        ),
        "outputs",
    )
    for k in ("full", "fast"):
        require(g[k] == sum(x[k]["sum"] for x in g["cells"]), "GPU totals")
    require(0 < g["fast"] < g["full"] and set(wire["lanes"]) == SUPPORTED, "inference")
    for v0, n in ((wire["lanes"], 48), (b["search"], 64)):
        require(
            set(v0) == SUPPORTED
            and all(
                len(c["passes"]) == 2
                and all(t["ipc"]["n"] == t["native"]["n"] == n for t in c["passes"])
                for c in v0.values()
            ),
            "paired workload",
        )
    for k in ("ipc", "native"):
        require(
            wire["ns"][k]
            == sum(t[k]["sum"] for m in wire["lanes"].values() for t in m["passes"]),
            "total",
        )
    require(0 < wire["ns"]["native"] < wire["ns"]["ipc"], "reference comparison")


def load():
    prior.load()
    path = PLAN / "DAG.json"
    require(digest(path) == PIN, "digest")
    plan = validate(json.loads(path.read_text()))
    r = data()
    check(r)
    require(pkg.verify(pkg.ZIP)["models"] == r["DELIVERY"]["models"], "weights")
    return plan


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--changed", nargs="+")
    p.add_argument("--require", choices=["integrated", "C08", "F01", "P01"])
    a = p.parse_args()
    x = load()
    print(
        json.dumps(
            dict(
                nodes=len(x["nodes"]),
                followup=len(x["followup"]),
                reports=len(data()),
                prototype=x["prototype"],
                affected=impact(x, a.changed or []),
                full=x["release"],
            )
        )
    )
    if a.require not in (None, "integrated"):
        raise SystemExit("HOLD — full engine")
