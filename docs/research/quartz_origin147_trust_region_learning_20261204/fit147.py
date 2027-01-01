from checkpoint147 import *
from metrics147 import load
from external147 import pyspiel, replay, minimax
from collections import defaultdict
from statistics import mean

P = read(D / "PLAN147.json")


def fit(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["lane"], "small" if len(r["legal"]) <= 32 else "large"].append(r)
    result = {}
    for l in P["lanes"]:
        z = {}
        for s in ("small", "large"):
            rs = by[l, s]
            source = "finite_reference"
            ex = []
            if l in ("tictactoe", "hex5"):
                g = pyspiel.load_game(
                    "tic_tac_toe"
                    if l == "tictactoe"
                    else "hex(board_size=5,swap=False)"
                )
                for r in rs:
                    q = replay(g, r["history"])
                    if l == "tictactoe" or len(q.legal_actions()) <= 6:
                        vv = minimax(q)
                        assert list(q.legal_actions()) == r["legal"]
                        ex.append((r, {i: [v, v] for i, v in enumerate(vv)}))
            if len(ex) >= 8:
                ds = ex
                source = "independent_exact"
            else:
                ds = [
                    (r, {v["index"]: v["values"] for v in r["decision143"]}) for r in rs
                ]
            opts = []
            for a, c in (("A", "C"), ("AH", "CH")):
                gains = []
                worst = 0.0
                inf = 0
                changed = 0
                ca = cb = 0
                matched = 0
                for r, d in ds:
                    x = r["extra"][a]
                    y = r["extra"][c]
                    matched += x["evals"] == y["evals"]
                    dd = [u - v for u, v in zip(d[x["best_index"]], d[y["best_index"]])]
                    gains.append(mean(dd))
                    worst = max(worst, -min(dd))
                    changed += x["best_debug"] != y["best_debug"]
                    inf += (
                        max(
                            max(v[i] for v in d.values())
                            - min(v[i] for v in d.values())
                            for i in (0, 1)
                        )
                        > 0.1
                    )
                    cost = lambda q: (
                        q["thread_cpu_ns"] + q["child_cpu_ns"] + q["audit_cpu_ns"]
                    )
                    ca += cost(x)
                    cb += cost(y)
                ratio = ca / max(1, cb)
                gain = mean(gains) if gains else 0.0
                opts.append(
                    dict(
                        arm=a,
                        n=len(ds),
                        informative=inf,
                        matched=matched,
                        changed=changed,
                        gain=gain,
                        worst_loss=worst,
                        cpu_ratio=ratio,
                        eligible=len(ds) >= 8
                        and inf >= 4
                        and changed >= 1
                        and matched == len(ds)
                        and gain > 0
                        and worst <= 0.1 + 1e-9
                        and ratio <= 1.05,
                    )
                )
            ok = [q for q in opts if q["eligible"]]
            choice = (
                max(ok, key=lambda q: (q["gain"], -q["cpu_ratio"], q["arm"]))["arm"]
                if ok
                else "B"
            )
            z[s] = dict(choice=choice, source=source, total=len(rs), candidates=opts)
        z["config"] = z["small"]["choice"] + ":" + z["large"]["choice"]
        result[l] = z
    return result


if __name__ == "__main__":
    rows, m = load("calibration")
    assert len(rows) == 552
    v = fit(rows)
    write(
        D / "ALLOC147.json",
        dict(lanes=v, source=sha(D / "RUN_CALIBRATION147.json"), scope=P["allocation"]),
    )
    print(
        "ALLOC_FIT",
        {l: z["config"] for l, z in v.items() if z["config"] != "B:B"},
        flush=True,
    )
