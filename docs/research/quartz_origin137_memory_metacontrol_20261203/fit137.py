from checkpoint137 import *
import collections as C, statistics

P = read(D / "PLAN137.json")


def rows(split):
    return [json.loads(l) for l in (RUN / f"{split}137.jsonl").open()]


def fresh_out(r, a):
    return [r["out1"][a]] + ([r["outreset"][a]] if r["h2"] is not None else [])


def lifetime_out(r, a):
    return [r["out1"][a]] + ([r["outret"][a]] if r["h2"] is not None else [])


def family_value(r, a, mode="fresh"):
    f = fresh_out if mode == "fresh" else lifetime_out
    return statistics.mean(x["y"] - y["y"] for x, y in zip(f(r, a), f(r, "N")))


def pick(rs):
    score = {
        a: statistics.mean(family_value(r, a) for r in rs)
        * len(rs)
        / (len(rs) + P["shrink"])
        for a in P["arms"]
    }
    best = max(P["arms"], key=lambda a: score[a])
    return best if score[best] > 1e-12 else "N", score


def fit(rs):
    choice, score = pick(rs)
    cross = []
    for r in rs:
        a, _ = pick([x for x in rs if x["family"] != r["family"]])
        cross.append(dict(family=r["family"], choice=a, net=family_value(r, a)))
    cv = statistics.mean(x["net"] for x in cross)
    return dict(
        choice=choice if cv > 0 else "N",
        raw_choice=choice,
        scores=score,
        crossfit_mean=cv,
        crossfit=cross,
        scope="calibration-only, positive crossfit required; frozen policy choice from existing native candidates",
    )


def summarize(rs):
    out = {}
    for a in P["arms"]:
        vals = [(x, y) for r in rs for x, y in zip(fresh_out(r, a), fresh_out(r, "N"))]
        life = [
            (x, y) for r in rs for x, y in zip(lifetime_out(r, a), lifetime_out(r, "N"))
        ]
        mem = [(r["outret"][a], r["outreset"][a]) for r in rs if r["h2"] is not None]

        def stats(v):
            return dict(
                states=len(v),
                nn_saved=sum(y["nn"] - x["nn"] for x, y in v),
                wdl_gain=sum(x["wdl"] - y["wdl"] for x, y in v),
                chosen_regret_gain=sum(y["regret"] - x["regret"] for x, y in v),
                fresh=sum(x["paid"] for x, y in v),
                logical=sum(x["logical"] for x, y in v),
                control_fresh=sum(y["paid"] for x, y in v),
                control_logical=sum(y["logical"] for x, y in v),
                move_changes=sum(x["move"] != y["move"] for x, y in v),
                cert_changes=sum(int(x["cert"]) - int(y["cert"]) for x, y in v),
                positive=sum(x["y"] > y["y"] + 1e-12 for x, y in v),
                negative=sum(x["y"] < y["y"] - 1e-12 for x, y in v),
            )

        out[a] = dict(
            fresh=stats(vals),
            lifetime=stats(life),
            memory=stats(mem),
            fresh_net=statistics.mean(family_value(r, a) for r in rs),
            lifetime_net=statistics.mean(family_value(r, a, "lifetime") for r in rs),
            memory_net=statistics.mean(x["y"] - y["y"] for x, y in mem) if mem else 0,
        )
    return dict(
        families=len(rs),
        second_roots=sum(r["h2"] is not None for r in rs),
        continuations=sum(len(r["roll1"]) + len(r["roll2"]) for r in rs),
        arms=out,
    )


if __name__ == "__main__":
    split = sys.argv[1]
    rs = rows(split)
    s = summarize(rs)
    s["raw_sha"] = sha(RUN / f"{split}137.jsonl")
    write(D / f"SUMMARY_{split.upper()}137.json", s)
    if split == "calibration":
        m = fit(rs)
        m["calibration_sha"] = s["raw_sha"]
        write(D / "MODEL137.json", m)
        print("MODEL", json.dumps(m), flush=True)
    print("SUMMARY", json.dumps(s), flush=True)
