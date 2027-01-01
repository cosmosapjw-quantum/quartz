"""V1 minus V0, paired within policy and seed, sensitivities by rule family."""

import json
from statistics import mean
from . import a5_train as t, dev_replay as d, a5_value as a


def metrics(points):
    families = sorted({d.GAMES[p["lane"]] for p in points})

    def row(rr):
        flat = [x for x in rr if not x["spread"]]
        other = [x for x in rr if x["spread"]]
        return dict(
            flat=t.summarize(flat)["mse"],
            vary=t.summarize(other)["mse"],
            regret=t.summarize(other)["regret"],
        )

    return {
        f: row([p for p in points if d.GAMES[p["lane"]] != f])
        for f in ["none", *families]
    }


def main():
    store = {}
    for x in t.read(t.DST / "MODEL.json")["fits"]:
        path = t.DST / f"{x['seed']}-{x['arm']}.pred"
        d.require(d.digest(path) == x["prediction"], "trace")
        rr = t.read(path)["current"]
        store[x["arm"], x["seed"]] = metrics(rr)
    out = {}
    for mode in t.m.MODES:
        result = {}
        for name in store[mode + "-V0", t.m.SEEDS[0]]:
            result[name] = {
                key: mean(
                    store[mode + "-V1", seed][name][key]
                    - store[mode + "-V0", seed][name][key]
                    for seed in t.m.SEEDS
                )
                for key in ("flat", "vary", "regret")
            }
        out[mode] = result
    result = dict(**d.DEV, exclude=out, model=d.digest(t.DST / "MODEL.json"))
    (a.ROOT / "train/EFFECT.json").write_text(json.dumps(result, indent=2) + "\n")
    print(out["TR"])


if __name__ == "__main__":
    main()
