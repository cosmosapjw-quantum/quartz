from checkpoint124 import *
import panel124 as p, experiment124 as ex
from fractions import Fraction as F
import collections as C


def run():
    out = {}
    for split in ("causaldev", "causaltest"):
        rows = p.load(split)
        ct = C.Counter()
        by = {}
        for r in rows:
            t = r["arms"]["T"]
            for a in "WKI":
                z = r["arms"][a]
                x = by.setdefault(a, C.Counter())
                x["root_requests"] += 1
                x["same_move"] += z["best"] == t["best"]
                x["same_nn"] += z["rows"] == t["rows"]
                x["queries_saved"] += p.queries(t) - p.queries(z)
                x["table_nodes_saved"] += p.full_table_nodes(t) - p.table_nodes(z)
                for q in (ex.decision(z) or {}).get("checks124", []):
                    x["checks"] += 1
                    x["bound_cut"] += q["reason"] == 1
                    x["readout_cut"] += q["reason"] == 2
                    x["suffix_cut"] += q["stop_suffix"]
            ct["same_X_T"] += r["arms"]["X"]["best"] == t["best"]
        out[split] = dict(policies={a: dict(v) for a, v in by.items()}, counts=dict(ct))
    # Full paired games are deterministic mirrors under the same readout.
    # Compare each opening's black/white assignments without identifying the
    # two policy aliases as independent strength observations.
    mirrors = {}
    for pair in ("W__T", "K__W", "I__K", "I__T"):
        f = RUN / "arena" / (pair + ".jsonl")
        rows = [json.loads(l) for l in f.open()]
        groups = C.defaultdict(dict)
        a, b = pair.split("__")
        n = 0
        qs = C.Counter()
        for g in rows:
            groups[g["opening_id"]][g["x_black"]] = g
            for z in g["moves"]:
                qs[a if z["side"] == "X" else b] += p.queries(z)
        for x in groups.values():
            g, h = x[True], x[False]
            assert (
                len(g["moves"]) == len(h["moves"]) and g["x_score"] == 1 - h["x_score"]
            )
            for z, t in zip(g["moves"], h["moves"]):
                assert (
                    z["best"] == t["best"]
                    and z["rows"] == t["rows"]
                    and z["side"] != t["side"]
                )
                ex.prefix(z, t)
                zz, tt = (z, t) if z["side"] == "X" else (t, z)
                assert p.queries(zz) <= p.queries(tt)
                if (
                    a == "W" or a == "K" and b == "W"
                ):  # K may omit only UNKNOWN, so exact overlays agree.
                    d, e = ex.decision(zz), ex.decision(tt)
                    if d and e:
                        assert [(v["index"], v["value"]) for v in d["proofs"]] == [
                            (v["index"], v["value"]) for v in e["proofs"]
                        ]
                n += 1
        mirrors[pair] = dict(
            families=len(groups),
            paired_move_checks=n,
            queries=dict(qs),
            saved=qs[b] - qs[a],
            sha=sha(f),
        )
    # Transfer I/T matches exactly for each frozen evaluator.
    for model in ("A1_11331", "C3L_11331"):
        f = RUN / "transfer" / (model + "_I__T.jsonl")
        groups = C.defaultdict(dict)
        for g in map(json.loads, f.open()):
            groups[g["opening_id"]][g["x_black"]] = g
        n = 0
        for v in groups.values():
            g, h = v[True], v[False]
            assert g["x_score"] == 1 - h["x_score"] and len(g["moves"]) == len(
                h["moves"]
            )
            for z, t in zip(g["moves"], h["moves"]):
                assert (z["best"], z["rows"]) == (t["best"], t["rows"])
                ex.prefix(z, t)
                n += 1
        mirrors[model + "_I__T"] = dict(
            families=len(groups), paired_move_checks=n, sha=sha(f)
        )
    out["mirrors"] = mirrors
    out["scope"] = (
        "finite actual deterministic same-model move/prefix/physical-NN parity, not population NI; work_table_nodes counts recurrence node updates, not operations or CPU; X nonalias"
    )
    write(D / "DIAGNOSTICS124.json", out)
    return out


if __name__ == "__main__":
    print(json.dumps(run()), flush=True)
