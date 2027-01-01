from checkpoint135 import *
import collections as C, statistics, itertools


# Historical warm-root data only, no timings used as independent families.
# Canonicalize openings D4; retain exact prefix/slot/before/plan identity within a family.
def family(h):
    def f(m, g):
        x, y = divmod(m, 7)
        if g >= 4:
            y = 6 - y
        for _ in range(g % 4):
            x, y = y, 6 - x
        return 7 * x + y

    return str(
        min(
            (
                tuple(sorted(f(m, g) for m in h[::2])),
                tuple(sorted(f(m, g) for m in h[1::2])),
            )
            for g in range(8)
        )
    )


def entropy(bs):
    return sum(math.log(u - l + 1) / math.log(3) for l, u in bs)


def cell(q):
    return 2 * int(q["at"] == 12) + int(q["need"] == 1)


def gain(q):
    return q["regret_gain"]


def read_history():
    rr = ROOT.parent
    p133 = rr / "quartz_origin133_graph_obligation_run_20261203"
    p134 = rr / "quartz_origin134_incremental_metacontrol_run_20261203"
    paths = [
        p133 / "shadow_shadow.jsonl",
        p133 / "arena_W_C.jsonl",
        p133 / "dev_W_C.jsonl",
        p133 / "arena_L_W.jsonl",
        p133 / "dev_L_W.jsonl",
        p134 / "arena134.jsonl",
        p134 / "dev134.jsonl",
    ]
    rows = {}
    hashes = {}

    def add(f, h, q, source):
        if q["skipped"]:
            return
        assert (
            q["mode"] == 18
            and q["at"] in (4, 12)
            and 0 <= q["paid"] <= q["logical"] <= 8
        )
        k = json.dumps(
            [
                f,
                h,
                q["at"],
                q["before"],
                q["root_index"],
                q["root_goal"],
                q["need"],
                q["path"],
            ],
            sort_keys=True,
        )
        z = dict(
            family=f,
            h=h,
            at=q["at"],
            need=q["need"],
            cell=cell(q),
            gain=gain(q),
            epistemic=entropy(q["before"]) - entropy(q["after"]),
            paid=q["paid"],
            logical=q["logical"],
            source=source,
        )
        assert z["epistemic"] >= -1e-10
        if k in rows:
            assert all(
                rows[k][x] == z[x] for x in ("gain", "epistemic", "paid", "logical")
            )
        else:
            rows[k] = z

    for path in paths:
        hashes[str(path)] = sha(path)
        for line in path.open():
            x = json.loads(line)
            if "results" in x:
                h = x["h"]
                f = family(h[:4])
                for q in (
                    x["results"]["B"][0]["meta"]["resident128"]
                    .get("proof133", {})
                    .get("acquisitions", [])
                ):
                    add(f, h, q, path.name)
            else:
                h = x["start"].copy()
                f = family(h)
                for z in x["moves"]:
                    for q in (
                        z["meta"]["resident128"]
                        .get("proof133", {})
                        .get("acquisitions", [])
                    ):
                        if "shadow" in q:
                            q = q["shadow"][1]
                        if q.get("mode") == 18:
                            add(f, h.copy(), q, path.name)
                    h.append(z["best"])
    return list(rows.values()), hashes


# A family is a statistical block, not each search prefix.
KEYS = ("gain", "epistemic", "paid", "logical")
PRICE = (
    0.015,
    0.005,
    0.005,
)  # fresh,logical,fixed; dimensionless robust regret units, design choice


def model(rows):
    def means(rs):
        f = C.defaultdict(list)
        for r in rs:
            f[r["family"]].append(r)
        return len(f), {
            k: statistics.mean(statistics.mean(z[k] for z in v) for v in f.values())
            for k in KEYS
        }

    n, global_ = means(rows)
    table = []
    for i in range(4):
        rs = [r for r in rows if r["cell"] == i]
        if rs:
            n, x = means(rs)
        else:
            n, x = 0, global_
        y = {k: (n * x[k] + 2 * global_[k]) / (n + 2) for k in KEYS}
        table.append(dict(cell=i, families=n, rows=len(rs), observed=x, predicted=y))
    return global_, table


def net(m, kind="gain"):
    return m[kind] - PRICE[0] * m["paid"] - PRICE[1] * m["logical"] - PRICE[2]


def evaluate(rows):
    fs = sorted(set(r["family"] for r in rows))
    res = []
    for f in fs:
        test = [r for r in rows if r["family"] == f]
        train = [r for r in rows if r["family"] != f]
        glob, table = model(train)
        for r in test:
            p = table[r["cell"]]["predicted"]
            res.append(
                dict(
                    **r,
                    pred=p,
                    constant=glob,
                    decision=net(p) > 0,
                    constant_decision=net(glob) > 0,
                    epistemic_decision=net(p, "epistemic") > 0,
                )
            )

    def evaluate_policy(name, action):
        groups = C.defaultdict(list)
        for r in res:
            groups[r["family"]].append(r)
        return {
            k: statistics.mean(
                statistics.mean(vv(r) for r in v) for v in groups.values()
            )
            for k, vv in {
                "buy_rate": lambda r: float(action(r)),
                "gain": lambda r: r["gain"] * action(r),
                "paid": lambda r: r["paid"] * action(r),
                "logical": lambda r: r["logical"] * action(r),
                "net": lambda r: net(r) * action(r),
                "epistemic": lambda r: r["epistemic"] * action(r),
            }.items()
        }

    out = {
        n: evaluate_policy(n, fn)
        for n, fn in (
            ("always", lambda r: True),
            ("never", lambda r: False),
            ("constant", lambda r: r["constant_decision"]),
            ("V", lambda r: r["decision"]),
            ("E", lambda r: r["epistemic_decision"]),
        )
    }
    return res, out


if __name__ == "__main__":
    rows, hashes = read_history()
    glob, table = model(rows)
    cross, metrics = evaluate(rows)
    # finite joint outcome dependence: binary width/decision contraction; diagnostic only.
    counts = C.Counter((int(r["epistemic"] > 1e-10), int(r["gain"] > 0)) for r in rows)
    mi = sum(
        n
        / len(rows)
        * math.log(
            n
            * len(rows)
            / (
                sum(x for (i, j), x in counts.items() if i == a)
                * sum(x for (i, j), x in counts.items() if j == b)
            )
        )
        for (a, b), n in counts.items()
        if n
    )
    info = dict(
        joint={str(k): v for k, v in counts.items()},
        mutual_information_nats=mi,
        scope="pooled historical association, not posterior information about game value",
    )
    out = dict(
        rows=len(rows),
        families=len(set(r["family"] for r in rows)),
        source_hashes=hashes,
        price=PRICE,
        global_mean=glob,
        cells=table,
        leave_family_out=metrics,
        information=info,
        positive=sum(r["gain"] > 0 for r in rows),
        scope="pre-query feature at,need==1; family-level shrinkage k=2; immediate robust bound contraction not true Bayesian simple regret; historical observational replay not policy trajectory",
    )
    write(D / "CALIBRATION135.json", out)
    write(RUN / "historical135.json", rows)
    write(RUN / "crossfit135.json", cross)
    print(json.dumps(out, indent=2), flush=True)
