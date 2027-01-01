from checkpoint135 import *
from experiment135 import e, sem, check, P, TECH
from calibrate135 import read_history, model, evaluate
import collections as C, statistics

sys.path.insert(0, str(ROOT / "scripts/research"))
from quartz_mutation_harness_v5 import credit, propose


def counts(ct):
    return C.Counter(
        receipts=1,
        nn=ct["physical"],
        logical=ct["logical133"],
        fresh=ct["extra_queries"],
        bound_checks=ct["bound_checks"],
        path_checks=ct["path_checks"],
    )


def audit():
    out = {}
    d = read(D / "SUMMARY_DEV135.json")
    t = read(D / "TIMING135.json")
    a = read(D / "SUMMARY_ARENA135.json")
    # Independent exact reference replay and stage output counts, no candidate self-consistency only.
    for split, summary in (("dev", d), ("timing", t)):
        raw = RUN / f"{split}135.jsonl"
        assert sha(raw) == summary["raw_sha"]
        tot = C.Counter()
        mem = {}
        fam = {}
        for line in raw.open():
            x = json.loads(line)
            f = x["family"]
            h = x["h"]
            rr = x["results"]
            budget = x.get("budget", 32)
            for arm, (z, c) in rr.items():
                m = mem.setdefault((f, arm, len(h) % 2), {}) if split == "dev" else {}
                ct = e.verify(h, z, "W", budget, m)
                ct.update(check(z, arm))
                assert dict(ct) == c, (split, f, arm, h)
                tot.update(counts(ct))
                fam.setdefault(f, {}).setdefault(arm, C.Counter()).update(ct)
                if arm in (*TECH, "OLD"):
                    assert sem(z) == sem(rr["B"][0])
                if arm in ("AV", "E"):
                    assert sem(z) == sem(rr["V"][0])
            tot["prefixes"] += 1
        if split == "timing":
            assert fam == summary["families"]
        out[split] = dict(tot)
    for contrast, v in a.items():
        ca, cb = contrast.split("__")
        raw = RUN / f"arena135_{ca}_{cb}.jsonl"
        assert sha(raw) == v["raw_sha"]
        tot = C.Counter()
        fam = {}
        games = []
        for line in raw.open():
            g = json.loads(line)
            h = g["start"].copy()
            m = {ca: {}, cb: {}}
            ts = {ca: C.Counter(), cb: C.Counter()}
            for z in g["moves"]:
                who = (
                    g["black"] if len(h) % 2 == 0 else (cb if g["black"] == ca else ca)
                )
                assert z["arm"] == who
                ct = e.verify(h, z, "W", P["budget"], m[who])
                ct.update(check(z, who))
                ts[who].update(ct)
                tot.update(counts(ct))
                h.append(z["best"])
            assert e.terminal(h) is not None
            winner = (
                (g["black"] if len(h) % 2 == 1 else (cb if g["black"] == ca else ca))
                if e.terminal(h) == -1
                else None
            )
            assert winner == g["winner"] and g["score"] == (
                0.5 if winner is None else float(winner == ca)
            )
            assert ts == g["totals"], (contrast, g["family"])
            entry = fam.setdefault(
                g["family"],
                dict(
                    scores=[], totals={ca: C.Counter(), cb: C.Counter()}, histories=[]
                ),
            )
            entry["scores"].append(g["score"])
            entry["histories"].append(h)
            for k, vv in ts.items():
                entry["totals"][k].update(vv)
            games.append(g)
        assert len(games) == v["games"] and len(fam) == len(v["families"])
        for f, row in fam.items():
            assert len(row["scores"]) == 2
            assert (
                v["families"][f]["score"] == sum(row["scores"]) / 2
                and v["families"][f]["totals"] == row["totals"]
            )
            assert v["families"][f]["trajectories_identical"] == (
                row["histories"][0] == row["histories"][1]
            )
        tot["games"] = len(games)
        out[contrast] = dict(tot)

    # Check AV/V semantic identity in corresponding independent arena histories; no double strength credit.
    def load(ca):
        return {
            (g["family"], g["black"] == ca): g
            for g in map(json.loads, (RUN / f"arena135_{ca}_B.jsonl").open())
        }

    v, av = load("V"), load("AV")
    matches = 0
    for k, g in v.items():
        q = av[k]
        assert g["start"] == q["start"]
        assert len(g["moves"]) == len(q["moves"]) and g["score"] == q["score"]
        for x, y in zip(g["moves"], q["moves"]):
            assert (x["arm"] == "V") == (y["arm"] == "AV") and sem(x) == sem(y), (
                k,
                x["best"],
                y["best"],
            )
            matches += 1
    return out, matches


def run():
    out, matches = audit()
    cal = read(D / "CALIBRATION135.json")
    rows, hashes = read_history()
    assert len(rows) == cal["rows"] and hashes == cal["source_hashes"]
    g, c = model(rows)
    _, metrics = evaluate(rows)
    assert (
        g == cal["global_mean"]
        and c == cal["cells"]
        and metrics == cal["leave_family_out"]
    )
    w = read(D / "MATHHARNESS135.json")
    old = read(
        ROOT
        / "docs/research/quartz_origin134_incremental_metacontrol_20261203/MATHHARNESS134.json"
    )
    assert w["bank"] == old["bank"] and w["seq134_proposal"] == old["seq134_proposal"]
    t = read(D / "TIMING135.json")
    a = read(D / "SUMMARY_ARENA135.json")
    reg = dict(
        model_sha=P["model_sha"], rule="free7-connect4", cap=32, proof_cap=16, epoch=135
    )
    tech = [
        dict(family=f, candidate=x, control="B", a=z[x], b=z["B"])
        for f, z in t["families"].items()
        for x in ("A", "D", "AD")
    ]
    assert credit(w, "technical", dict(reg, budgets=[16, 32, 64]), tech, t["raw_sha"])
    pol = [
        dict(
            family=f,
            candidate=x,
            control="B",
            a=z["totals"][x],
            b=z["totals"]["B"],
            score=z["score"],
        )
        for x in ("V", "N")
        for f, z in a[x + "__B"]["families"].items()
    ]
    source = hashlib.sha256(
        (a["V__B"]["raw_sha"] + a["N__B"]["raw_sha"]).encode()
    ).hexdigest()
    assert credit(w, "policy", reg, pol, source)
    alias = [
        dict(
            family=f,
            candidate="AV",
            control="V",
            a=z["totals"]["AV"],
            b=a["V__B"]["families"][f]["totals"]["V"],
        )
        for f, z in a["AV__B"]["families"].items()
    ]
    assert credit(w, "alias_cost", reg, alias, a["AV__B"]["raw_sha"])
    assert not credit(w, "policy", reg, pol, source)
    write(D / "MATHHARNESS135.json", w)

    def ratios(tot):
        b = tot["B"]
        return {
            x: {
                k: v.get(k, 0) / b[k]
                for k in (
                    "cpu_ms",
                    "wall_ms",
                    "loop_cpu135",
                    "planner_all_cpu135",
                    "seed_cpu135",
                    "probe_cpu135",
                    "seed_entries135",
                )
                if b.get(k, 0) > 0
            }
            for x, v in tot.items()
        }

    arena = {}
    for contrast, z in a.items():
        x, y = contrast.split("__")
        p, q = z["totals"][x], z["totals"][y]
        fs = [v["score"] for v in z["families"].values()]
        arena[contrast] = dict(
            score=z["score"],
            family_scores=fs,
            identical_color_histories=sum(
                v["trajectories_identical"] for v in z["families"].values()
            ),
            games=z["games"],
            ratios={
                k: (p.get(k, 0) / p["moves"]) / (q[k] / q["moves"])
                for k in (
                    "physical",
                    "cpu_ms",
                    "wall_ms",
                    "extra_queries",
                    "logical133",
                    "loop_cpu135",
                )
                if q.get(k, 0) > 0
            },
            a=dict(p),
            b=dict(q),
        )
    result = dict(
        audited=out,
        av_v_semantic_matches=matches,
        technical_ratios=ratios(t["totals"]),
        arena=arena,
        weight_before=w["seq135_proposal"]["events"][0]["prior"],
        weight_after=w["seq135_proposal"]["masses"],
        credited=len(w["seq135_proposal"]["credited"]),
        limitations=[
            "Historical crossfit net not above no-buy; actual arena is separate prospective evidence, not original A1 P2.",
            "Robust bound gain is a surrogate; E/V fitted decisions equal, no duplicate strength credit. AV/V exact semantic alias, cost-only update.",
            "Clock measures current Rust thread CPU (not total process CPU), instrumentation costs included in measured intervals, whole request CPU includes Python and Rust processes.",
            "Timing noise and family dependence preclude universal speed or noninferiority conclusion.",
        ],
    )
    write(D / "AUDIT135.json", result)
    write(
        D / "NEXT_MUTATIONS135.json",
        dict(
            candidates=propose(w, result),
            scope="design priorities, not measured gains",
            source=sha(D / "AUDIT135.json"),
        ),
    )
    print(
        json.dumps({k: v for k, v in result.items() if k != "arena"}, indent=2),
        flush=True,
    )
    print(
        "ARENA",
        json.dumps(
            {
                k: {x: v[x] for x in ("score", "identical_color_histories", "ratios")}
                for k, v in arena.items()
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    run()
