"""C09. Eight shared descendants, not 1291 independent reruns."""

from generate168 import *
from collections import defaultdict, Counter
from statistics import fmean
import math


def gen(lane):
    p = RUN / f"check_{lane}.jsonl.gz"
    if not p.exists():
        seed = 1686000 + list(FAMILY).index(lane)
        raw = subprocess.check_output(
            [BIN, "--coevol166", "counterfactual", lane, "64", str(seed)], timeout=240
        )
        assert len(raw.splitlines()) == 64
        p.write_bytes(gzip.compress(raw, mtime=0))
    return p


def read(paths):
    for lane, path in zip(FAMILY, paths):
        with gzip.open(path) as f:
            for line in f:
                for s in json.loads(line)["steps"]:
                    s["lane"] = lane
                    yield s


def features(s):
    x = s["x"]
    # Visit lead versus the number of samples nominally available; a feature, not a certificate.
    n = math.expm1(8 * x[0])
    lead = round(n * (x[1] - x[2]))
    return (lead == 0, lead <= (16, 8, 12)[s["q_id"]], x[3] == 0, x[9] > 0, s["t"] == 0)


def score(s):
    n = len(s)
    f = sum(x["flipped"] for x in s)
    return (f + 0.5) / (n + 1) * sum(x["realized_gain"] for x in s) / (1 + f)


def main():
    old = list(
        read([OLD / "exp_a_counterfactual166" / f"{l}_cf.jsonl.gz" for l in FAMILY])
    )
    new = list(read([RUN / f"{l}_cf.jsonl.gz" for l in FAMILY]))
    index = [json.loads(r) for r in (D / "mutations.jsonl").read_text().splitlines()]
    spec = dict(
        retain_named_component=(),
        proof_to_shadow=(2,),
        coreset=(0, 1),
        lifetime_gate=(4,),
        pc_cache=(3,),
        teacher_transfer=(0,),
        typed_guard=(1,),
        variance_allocation=(1, 3),
    )
    assert set(spec) == {a["operator"] for a in index}
    models = {}
    for kind, cols in spec.items():
        cells = defaultdict(list)
        bank = (
            [r for r in new if r["terminal_gain"] is not None]
            if kind == "typed_guard"
            else old + new
        )
        for r in bank:
            key = (r["q_id"], *(features(r)[k] for k in cols))
            cells[key].append(r)
        models[kind] = {k: score(s) for k, s in cells.items()}
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        paths = list(pool.map(gen, FAMILY))
    held = list(read(paths))
    assert len(held) == 64 * 4 * len(FAMILY)

    def metric(kind, q=None):
        def pred(r):
            key = (r["q_id"], *(features(r)[k] for k in spec[kind]))
            return models[kind].get(key, 0.0)

        pairs = [(pred(r), r) for r in held if q is None or r["q_id"] == q]
        cap = fmean((g - r["realized_gain"]) ** 2 for g, r in pairs)
        zero = fmean(r["realized_gain"] ** 2 for _, r in pairs)
        bounds = [
            fmean(
                g * g - 2 * g * r["terminal_gain"]
                if r["terminal_gain"] is not None
                else g * g + sign * 4 * abs(g)
                for g, r in pairs
            )
            for sign in (-1, 1)
        ]
        return dict(n=len(pairs), mse=cap, delta=cap - zero, bounds=bounds)

    table = {
        k: dict(overall=metric(k), q={q: metric(k, q) for q in range(3)}) for k in spec
    }
    initial = json.loads((D / "weights.json").read_text())["final"]["weights"]
    # Separate offline MSE namespace. Normalize within query; no new deployment credit.
    w = {
        q: {k: math.exp(-table[k]["q"][q]["delta"] / 16) for k in spec}
        for q in range(3)
    }
    for q, bank in w.items():
        total = sum(bank.values())
        for k in bank:
            bank[k] = initial[str(q)] * bank[k] / total
    cnt = Counter((r["operator"], r["proposed_query"]) for r in index)
    assert len(cnt) == 24 and abs(sum(sum(b.values()) for b in w.values()) - 1) < 1e-10
    with (D / "descendants.jsonl").open("w") as f:
        for r in index:
            k, q = r["operator"], r["proposed_query"]
            f.write(
                json.dumps(
                    dict(
                        id=r["id"],
                        cell=[k, q],
                        proposal_mass=w[q][k] / cnt[k, q],
                        direct_empirical_credit=0,
                    )
                )
                + "\n"
            )
    result = dict(
        scope="Shared derivative probes only, no parent implementation credit or promotion",
        n=len(held),
        censored=sum(r["terminal_gain"] is None for r in held),
        switches=sum(r["flipped"] for r in held),
        sources={p.name: digest(p) for p in paths},
        features=[
            "visit tie",
            "lead within nominal block",
            "clamped Q tie",
            "prior switch",
            "first block",
        ],
        selectors=spec,
        metrics=table,
        cell_mass=w,
        contexts=len(index),
        cells=len(cnt),
    )
    print(
        len(held),
        result["censored"],
        {k: r["overall"]["delta"] for k, r in table.items()},
        flush=True,
    )
    (D / "replay.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
