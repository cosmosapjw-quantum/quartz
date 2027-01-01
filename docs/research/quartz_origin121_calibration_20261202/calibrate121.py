"""Bounded empirical certificate distribution; train only actual historical A
full-eight paid slices. State grouping prevents counting repeated positions."""

from checkpoint121 import *
import collections as C, math

sys.path.insert(0, str(ROOT / "scripts/p2"))
sys.path.insert(0, str(ROOT / "docs/research/quartz_origin120_obligation_20261202"))
import p2bench as bench
from math120 import recommendation, INF


def decision(z):
    return ((z.get("meta") or {}).get("reinvest114") or {}).get("decision117")


def key(board, pl):
    return bench.canonical(
        [i for i, x in enumerate(board) if x == pl],
        [i for i, x in enumerate(board) if x == -pl],
    )


def bucket(g, occ, before, work, q):
    return (
        (
            (int(g == -1) * 2 + int(occ > 8)) * 3
            + (0 if before == 0 else 1 if before < 32 else 2)
        )
        * 3
        + (0 if work == 1 else 1 if work <= 8 else 2)
    ) * 2 + int(-g * q >= 0)


def rows(z, board, pl):
    d = decision(z)
    if not d:
        return []
    occ = sum(x != 0 for x in board)
    out = []
    for p in d["proofs"]:
        a = d["base"]["arms"][p["index"]]
        q = a["w"] / (a["n"] + 2)
        for s in p["slices119"]:
            if s["budget"] != 8 or s["goal"] not in (-1, 1):
                continue
            g = s["goal"]
            w = s["work_before120"][int(g == -1)]
            assert 0 < w < INF and s["paid"] > 0
            l, u = s["interval"]
            y = l + 1 if l == u else 3
            out.append(
                dict(
                    bucket=bucket(g, occ, s["before"], w, q),
                    goal=g,
                    occ=occ,
                    before=s["before"],
                    work=w,
                    q=q,
                    y=y,
                    paid=s["paid"],
                    latent=(1 - g * q) / 2,
                )
            )
    return out


def load_history():
    train = []
    test = []
    seen = set()
    sources = {}
    counts = C.Counter()

    def add(z, b, pl, split, origin):
        k = key(b, pl)
        rr = rows(z, b, pl)
        if not rr:
            return
        if k in seen:
            counts[split + "_duplicates"] += 1
            return
        seen.add(k)
        counts[split + "_roots"] += 1
        for x in rr:
            x["root"] = repr(k)
            x["origin"] = origin
        (train if split == "train" else test).extend(rr)

    def causal(split, role):
        f = RUN120 / (split + "120.jsonl")
        sources[str(f)] = sha(f)
        for l in f.open():
            r = json.loads(l)
            b = [0] * 49
            for j, m in enumerate(r["opening"]["moves"]):
                b[m] = 1 if j % 2 == 0 else -1
            add(r["arms"]["A"], b, 1, role, split)

    causal("CAUSALDEV", "train")
    for f in sorted((RUN120 / "arena").glob("A__*.jsonl")):
        sources[str(f)] = sha(f)
        for l in f.open():
            r = json.loads(l)
            b = [0] * 49
            for j, m in enumerate(map(int, r["opening_id"].split("_")[1:])):
                b[m] = 1 if j % 2 == 0 else -1
            for j, z in enumerate(r["moves"]):
                pl = 1 if j % 2 == 0 else -1
                assert b[z["best"]] == 0
                if z["side"] == "X":
                    add(z, b, pl, "train", f.name)
                b[z["best"]] = pl
    causal("CAUSALTEST", "test")
    return train, test, dict(counts), sources


def fit(rows):
    # Outcome -1,0,+1,UNKNOWN. Group-specific Dirichlet smoothing with a
    # goal-level base; cost bounded by the purchased quantum.
    bins = [[0] * 6 for _ in range(72)]
    groups = [[0] * 6 for _ in range(2)]
    for r in rows:
        for x in (bins[r["bucket"]], groups[int(r["goal"] == -1)]):
            x[r["y"]] += 1
            x[4] += r["paid"]
            x[5] += 1
    model = []
    base = []
    for x in groups:
        n = x[5]
        base.append(
            [(x[j] + 0.5) / (n + 2) for j in range(4)] + [(x[4] + 4 * 8) / (n + 4)]
        )
    for i, x in enumerate(bins):
        g = base[i // 36]
        n = x[5]
        model.append(
            [(x[j] + 8 * g[j]) / (n + 8) for j in range(4)]
            + [(x[4] + 8 * g[4]) / (n + 8)]
        )
    return dict(table=model, goal_base=base, counts=bins, groups=groups)


def diagnostics(data, model):
    out = {}
    for label in ("latent", "global", "goal", "joint"):
        b = []
        l = []
        cost = []
        total = len(data)
        pos = 0
        for r in data:
            j = 1 - r["goal"]
            y = int(r["y"] == j)
            pos += y
            g = int(r["goal"] == -1)
            if label == "latent":
                p = r["latent"]
                c = 8
            elif label == "global":
                n = sum(x[5] for x in model["groups"])
                p = (sum(x[j] for x in model["groups"]) + 1) / (n + 4)
                c = 8
            else:
                row = (
                    model["goal_base"][g]
                    if label == "goal"
                    else model["table"][r["bucket"]]
                )
                p = row[j]
                c = row[4]
            p = max(1e-12, min(1 - 1e-12, p))
            b.append((p - y) ** 2)
            l.append(-math.log(p if y else 1 - p))
            cost.append(abs(c - r["paid"]))
        out[label] = dict(
            n=total,
            target_success=pos,
            brier=sum(b) / total,
            logloss=sum(l) / total,
            paid_mae=sum(cost) / total,
        )
    return out


def run():
    tr, te, ct, src = load_history()
    assert tr and te
    m = fit(tr)
    assert all(abs(sum(x[:4]) - 1) < 1e-12 and 1 <= x[4] <= 8 for x in m["table"])
    model = dict(
        m,
        training_counts=ct,
        sources=src,
        train_n=len(tr),
        test_n=len(te),
        retrospective_test=diagnostics(te, m),
        scope="on-policy A120 paid eight-query slices, one D4 root representative; historical test is diagnostic, no fit to it",
    )
    write(D / "MODEL121.json", model)
    write(RUN / "TRAIN121.json", tr)
    write(RUN / "HISTTEST121.json", te)
    return model


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))
