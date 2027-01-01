from checkpoint136 import *
import collections as C, statistics

P = read(D / "PLAN136.json")


def rows(split):
    return [json.loads(l) for l in (RUN / f"{split}136.jsonl").open()]


def fammean(rows, fn):
    f = C.defaultdict(list)
    for r in rows:
        f[r["family"]].append(fn(r))
    return statistics.mean(statistics.mean(v) for v in f.values()) if f else 0


def diff(r, a, k="y"):
    return r["outcomes"][a][k] - r["outcomes"]["F00"][k]


def cell(r, t):
    q = next(
        (
            q
            for q in r["results"]["F00"][0]["meta"]["resident128"]
            .get("proof133", {})
            .get("acquisitions", [])
            if q["at"] == t
        ),
        None,
    )
    return (
        None
        if q is None or q.get("need") is None
        else 2 * int(t == 12) + int(q["need"] == 1)
    )


def fit(rs):
    table = {}
    codes = {}
    for t in (4, 12):
        tail = "10" if t == 4 else "01"
        arms = ["F" + tail, "R" + tail, "L" + tail]
        digits = ["0"] * 4
        for j in (2 * int(t == 12), 2 * int(t == 12) + 1):
            rr = [r for r in rs if cell(r, t) == j]
            n = len({r["family"] for r in rr})
            estimates = {
                a: fammean(rr, lambda r: diff(r, a)) * n / (n + P["shrink"])
                for a in arms
            }
            best = max(arms, key=lambda a: estimates[a])
            chosen = (
                arms.index(best) + 1
                if n >= P["family_min"] and estimates[best] > 0
                else 0
            )
            digits[j] = str(chosen)
            table[str(j)] = dict(
                families=n, rows=len(rr), estimates=estimates, action=chosen
            )

        def val(r):
            j = cell(r, t)
            return (
                diff(r, arms[int(digits[j]) - 1])
                if j is not None and digits[j] != "0"
                else 0
            )

        codes["M" + "".join(digits)] = fammean(rs, val)
    code = (
        max(sorted(codes), key=lambda v: codes[v])
        if max(codes.values()) > 0
        else "M0000"
    )
    return dict(code=code, table=table, slot_scores=codes)


def summarize(rs):
    out = {}
    for a in rs[0]["outcomes"]:
        if a == "F00":
            continue
        out[a] = dict(
            families=len({r["family"] for r in rs}),
            states=len(rs),
            net=fammean(rs, lambda r: diff(r, a)),
            nn_saved=sum(-diff(r, a, "nn") for r in rs),
            chosen_regret_gain=sum(-diff(r, a, "regret") for r in rs),
            wdl_gain=sum(diff(r, a, "wdl") for r in rs),
            move_changes=sum(
                r["outcomes"][a]["move"] != r["outcomes"]["F00"]["move"] for r in rs
            ),
            cert_changes=sum(
                int(r["outcomes"][a]["cert"]) - int(r["outcomes"]["F00"]["cert"])
                for r in rs
            ),
            fresh=sum(r["outcomes"][a]["paid"] for r in rs),
            logical=sum(r["outcomes"][a]["logical"] for r in rs),
            immediate=sum(r["outcomes"][a]["immediate"] for r in rs),
            epistemic=sum(r["outcomes"][a]["epistemic"] for r in rs),
            positive=sum(diff(r, a) > 1e-12 for r in rs),
            negative=sum(diff(r, a) < -1e-12 for r in rs),
        )
    v = [
        r["outcomes"]["F11"]["y"]
        - r["outcomes"]["F10"]["y"]
        - r["outcomes"]["F01"]["y"]
        + r["outcomes"]["F00"]["y"]
        for r in rs
    ]
    ctx = C.Counter()
    for r in rs:
        for k, q in r["contexts"].items():
            ctx[k + "_reached"] += q["reached"]
            ctx[k + "_planned"] += q["planned"]
    return dict(
        arms=out,
        interaction=dict(
            mean=fammean(
                rs,
                lambda r: (
                    r["outcomes"]["F11"]["y"]
                    - r["outcomes"]["F10"]["y"]
                    - r["outcomes"]["F01"]["y"]
                    + r["outcomes"]["F00"]["y"]
                ),
            ),
            positive=sum(x > 1e-12 for x in v),
            negative=sum(x < -1e-12 for x in v),
            zero=sum(abs(x) <= 1e-12 for x in v),
        ),
        contexts=ctx,
        states=len(rs),
        families=len({r["family"] for r in rs}),
        continuations=sum(len(r["continuations"]) for r in rs),
    )


if __name__ == "__main__":
    split = sys.argv[1]
    rs = rows(split)
    s = summarize(rs)
    s["raw_sha"] = sha(RUN / f"{split}136.jsonl")
    write(D / f"SUMMARY_{split.upper()}136.json", s)
    if split == "calibration":
        m = fit(rs)
        # Leave one family out estimates; freeze once on all calibration.
        fs = sorted({r["family"] for r in rs})
        o = []
        for f in fs:
            train = [r for r in rs if r["family"] != f]
            test = [r for r in rs if r["family"] == f]
            code = fit(train)["code"]

            def val(r):
                for t in (4, 12):
                    j = cell(r, t)
                    if j is not None and code[1 + j] != "0":
                        a = ("F", "R", "L")[int(code[1 + j]) - 1] + (
                            "10" if t == 4 else "01"
                        )
                        return diff(r, a)
                return 0

            o.append(dict(family=f, code=code, net=fammean(test, val)))
        m.update(
            calibration_sha=s["raw_sha"],
            crossfit_mean=statistics.mean(z["net"] for z in o),
            crossfit=o,
            scope="frozen one-slot policy; no posterior or strength claim",
        )
        write(D / "MODEL136.json", m)
        print("MODEL", json.dumps(m), flush=True)
    print("SUMMARY", json.dumps(s), flush=True)
