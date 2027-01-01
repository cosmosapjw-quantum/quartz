"""CPU-only reload and stratified checks of all CUDA training records."""

from collections import defaultdict
from contextlib import closing
from statistics import mean
import json
from pathlib import Path
from . import a5_train as t, a5_value as a, dev_replay as d
from .dev_replay import require, digest, fingerprint


def groups(rows, key):
    out = defaultdict(list)
    for r in rows:
        out[key(r)].append(r)
    return out


def audit_order(path, fit):
    order = t.read(path)
    require(len(order) == fit["steps"] and fingerprint(order) == fit["order"], "order")
    batches = defaultdict(list)
    for e, k, ids in order:
        require(0 < len(ids) <= 64, "batch")
        batches[e, k] += ids
    require(
        set(batches) == {(e, k) for e in range(5) for k in d.GAMES}
        and sum(len(batches[0, k]) for k in d.GAMES) == 4629,
        "epochs",
    )
    for (e, k), ids in batches.items():
        require(
            sorted(ids) == list(range(len(batches[0, k]))),
            "missing or repeated example",
        )


def audit():
    import torch
    from . import dev_learning as learn

    torch.set_num_threads(1)
    require(not torch.cuda.is_available(), "CPU audit")

    class Cpu(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kw = kwargs or {}
            if func is torch.as_tensor:
                kw = dict(kw, device="cpu")
            return func(*args, **kw)

    base = t.DST
    log = t.read(base / "MODEL.json")
    require(
        len(log["fits"]) == 18 and log["source"] == digest(Path(t.__file__)),
        "fit binding",
    )
    old = list(map(json.loads, t.m.h.verify.PANEL.read_text().splitlines()))
    kept = t.read(base / "kept.json")
    require(fingerprint(kept) == t.m.real.KEPT, "old inputs")
    panel = [r for r in a.panel() if r["role"] == "eval"]
    batches = {}
    with closing(learn.PlanesEncoder(d.BIN)) as enc, Cpu():
        for k, ids in kept.items():
            for which, rows in [
                ("old", [old[i] for i in ids]),
                ("eval", [r for r in panel if r["lane"] == k]),
            ]:
                states = [
                    dict(enc.read(k, r["moves"]), ply=len(r["moves"])) for r in rows
                ]
                require(
                    all(
                        s["player"] == r["player"]
                        for s, r in zip(states, rows, strict=True)
                    ),
                    "sign",
                )
                batches[which, k] = learn.build_batch(states), rows, states
    summaries = []
    for fit in log["fits"]:
        path = base / f"{fit['seed']}-{fit['arm']}.pt"
        require(
            digest(path) == fit["checkpoint"]
            and digest(path.with_suffix(".pred")) == fit["prediction"],
            "checkpoint",
        )
        audit_order(path.with_suffix(".order"), fit)
        archive = t.read(path.with_suffix(".pred"))
        pts = {r["id"]: r for r in archive["current"]}
        require(len(pts) == len(panel) == 771, "eval")
        net = learn.ReaderV13()
        net.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True)["model_state_dict"],
            strict=True,
        )
        net.eval()
        err = wrong = mis = 0
        with torch.inference_mode():
            for (name, k), (b, rows, states) in batches.items():
                z, v, *_ = net(b)
                for j, (r, s, x, i) in enumerate(
                    zip(rows, states, v.tolist(), z.argmax(1).tolist(), strict=True)
                ):
                    if name == "old":
                        saved = archive["old"][k]
                        y = dict(zip(r["legal"], r["values"], strict=True))
                        require(
                            saved["y"][j] == [y[a] for a in s["legal"]], "value order"
                        )
                        p = saved["p"][j]
                        mis += int(i != p.index(max(p)))
                        est = saved["v"][j]
                    else:
                        pt = pts[r["orbit"]]
                        y = [u for _, u, _ in r["bounds"]]
                        require(
                            pt["y"] == max(y)
                            and pt["spread"] == max(y) - min(y)
                            and pt["side"] == s["player"],
                            "truth",
                        )
                        wrong += int(pt["r"] != max(y) - y[i])
                        est = pt["v"]
                    err = max(err, abs(est - x))
        require(err < 0.001, "value reload")
        strata = groups(
            pts.values(),
            lambda r: (r["lane"], r["spread"], r["ply"], r["side"], r["passed"]),
        )
        summary = dict(
            seed=fit["seed"],
            arm=fit["arm"],
            old_mse=fit["old"]["mse"],
            old_regret=fit["old"]["regret"],
            flat_mse=fit["flat"]["mse"],
            vary_mse=fit["vary"]["mse"],
            regret=fit["vary"]["regret"],
            chess_ce=archive["general"]["lanes"]["chess"]["ce"],
            chess_mse=archive["general"]["lanes"]["chess"]["mse"],
            gomoku_false=fit["gomoku_sign"],
            hits=fit["hits"],
            max_cpu_value_diff=err,
            old_argmax_mismatch=mis,
            eval_regret_mismatch=wrong,
        )
        summaries.append(summary)
        (path.with_suffix(".strata")).write_text(
            d.encode([[*k, t.summarize(g)] for k, g in sorted(strata.items())])
        )
        print(fit["seed"], fit["arm"], err, mis, wrong, flush=True)
    agg = {
        name: {
            key: mean(r[key] for r in rr) for key in rr[0] if key not in ("seed", "arm")
        }
        for name, rr in groups(summaries, lambda r: r["arm"]).items()
    }
    result = dict(
        **d.DEV,
        model=digest(base / "MODEL.json"),
        source=digest(Path(__file__)),
        fits=summaries,
        average=agg,
    )
    (base / "CHECK.json").write_text(
        json.dumps(result, indent=1, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    audit()
