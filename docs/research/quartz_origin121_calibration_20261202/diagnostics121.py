from checkpoint121 import *
import calibrate121 as cal, tail121 as tail, experiment121 as ex
import collections as C


def run():
    m = read(D / "MODEL121.json")
    out = {}
    for split in ("causaldev", "causaltest"):
        rr = tail.load(split)
        by = {}
        pred = {}
        for a in ("A", "C"):
            rows = []
            seen = set()
            ct = C.Counter()
            for r in rr:
                board = [0] * 49
                for j, k in enumerate(r["opening"]["moves"]):
                    board[k] = 1 if j % 2 == 0 else -1
                z = r["arms"][a]
                d = ex.decision(z)
                if d:
                    ct["roots"] += 1
                    ct["no_purchase"] += not d["proofs"]
                    ct["queries"] += tail.queries(z)
                    ct["move_changed_vs_T"] += z["best"] != r["arms"]["T"]["best"]
                    for p in d["proofs"]:
                        for s in p["slices119"]:
                            ct["slices"] += 1
                            ct["goal_" + str(s["goal"])] += 1
                            ct["exact"] += s["interval"][0] == s["interval"][1]
                            ct["target"] += s["interval"] == [-s["goal"]] * 2
                rows += cal.rows(z, board, 1)
            pred[a] = cal.diagnostics(rows, m) if rows else {}
            by[a] = dict(ct)
        cache = {}
        for a, b in (("K", "T"), ("H", "C")):
            q = sum(tail.queries(r["arms"][a]) for r in rr)
            h = sum(tail.hits(r["arms"][a]) for r in rr)
            for r in rr:
                ex.parity(r["arms"][a], r["arms"][b])
            cache[a] = dict(
                logical=q,
                physical=q - h,
                hits=h,
                hit_rate=h / q if q else None,
                root_parity=len(rr),
                mean_physical_utility_gain=h / (4096 * len(rr)),
            )
        out[split] = dict(policy=by, predictions=pred, cache=cache)
    out["scope"] = (
        "actual prospective on-policy paid full8 slice labels; different policy distributions not a randomized per-slice comparison; K/T H/C parity with fixed logical cap, physical cost sensitivity"
    )
    write(D / "DIAGNOSTICS121.json", out)
    return out


if __name__ == "__main__":
    print(json.dumps(run()), flush=True)
