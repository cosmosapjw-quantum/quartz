"""Exploratory empirical descendants. No historical claim inherits a new result."""

from common169 import *
from option169 import read, context, SPECS, FEATURES
import json, math, numpy as np
from collections import Counter
import re

NAMES = FEATURES + [
    "top share >1/2",
    "prior KL >1 nat",
    "depth >6",
    "tv positive",
    "gap13 exceeds gap12",
    "edge spread order",
    "lead exceeds one quarter",
]


def tag(a, b):
    x = b.x
    bits = context(a.flip, x) + (
        x[1] > 0.5,
        x[10] > 0.25,
        x[13] > 0.5,
        x[8] > 0,
        x[4] > x[3],
        x[5] > x[6],
        x[1] - x[2] > 0.25,
    )
    return sum((int(v) << i) for i, v in enumerate(bits))


def bank():
    rows = [
        json.loads(l) for l in (DOC168 / "mutations.jsonl").read_text().splitlines()
    ]
    masses = {
        r["id"]: r["proposal_mass"]
        for r in map(
            json.loads, (DOC168 / "descendants.jsonl").read_text().splitlines()
        )
    }
    assert len(rows) == len(masses) == 1291 and abs(sum(masses.values()) - 1) < 1e-8
    for r in rows:
        yield r["id"], r["operator"], r["proposed_query"], masses[r["id"]] * 1291 / 1311
    stages = re.findall(r"^## ([RC]\d\d) ", (DOC168 / "LAB.md").read_text(), flags=re.M)
    assert len(stages) == 20
    for i, k in enumerate(stages):
        yield "168-" + k, "primary", i % 3, 1 / 1311


def panel(paths, fresh):
    counts = Counter(FAMILY.values())
    data = []
    for lane, files in paths.items():
        pairs = [p for f in files for p in read(lane, f, fresh)]
        for a, b in pairs:
            if a.q != 0:
                continue
            data.append(
                [
                    tag(a, b),
                    b.q,
                    b.y,
                    b.us,
                    1 / (len(pairs) * counts[FAMILY[lane]] * len(counts)),
                    a.flip,
                ]
            )
    t, q, y, c, w, s = map(np.array, zip(*data))
    return t.astype(int), q.astype(int), y, c, w, s


def main():
    tr = panel(
        {
            l: [
                OLD / "exp_a_counterfactual166" / f"{l}_cf.jsonl.gz",
                PREV / f"{l}_cf.jsonl.gz",
                PREV / f"check_{l}.jsonl.gz",
            ]
            for l in FAMILY
        },
        False,
    )
    test = panel({l: [RUN / f"options_{l}.jsonl.gz"] for l in FAMILY}, True)
    tx, tq, ty, _, _, _ = tr
    x, q, y, c, w, first_switch = test
    names = list(bank())
    weights = np.array([r[-1] for r in names])
    assert np.isclose(weights.sum(), 1)
    n0 = np.bincount(tq)
    mu = np.bincount(tq, ty) / n0
    # One inherited query and one contrasting query per descendant, with stop available.
    # A stable mask keeps the ancestor's feature kernel, samples additional cues
    # and varies shrinkage. Distinct specifications may behave identically.
    out = []
    profiles = []
    used = set()
    for cid, op, prefer, prior in names:
        v = int(hashlib.sha256(cid.encode()).hexdigest()[:12], 16)
        base = sum(1 << k for k in SPECS[op])
        mask = base | (v % 8192)
        other = (prefer + 1 + (v // 8192) % 2) % 3
        strength = (0.25, 0.5, 1.0, 2.0, 4.0)[(v // 16384) % 5]
        while (mask, prefer, other, strength) in used:
            mask = ((mask + 1) | base) % 8192
            if mask == 0:
                mask = base
        used.add((mask, prefer, other, strength))

        def idx(a, b):
            return (a & mask) * 3 + b

        code = idx(tx, tq)
        n = np.bincount(code, minlength=3 * 8192)
        sums = np.bincount(code, ty, minlength=3 * 8192)

        def pred(j):
            a = strength * np.sqrt(n0[j])
            i = idx(x, j)
            return (sums[i] + a * mu[j]) / (n[i] + a)

        dp, do = pred(prefer), pred(other)
        d = np.where(np.maximum(dp, do) <= 0, -1, np.where(dp >= do, prefer, other))
        signature = hashlib.sha256(d.astype("i1").tobytes()).hexdigest()[:20]
        profiles.append(signature)
        match = q == d
        z = 9 * w * match
        gain = float(z @ y)
        latency = float(z @ c)
        out.append(
            dict(
                parent=cid,
                operator=op,
                mask=int(mask),
                queries=[prefer, other],
                strength=strength,
                matches=int(match.sum()),
                stops=int((d < 0).sum()),
                gain=gain,
                us=latency,
                delayed=float((z * (1 - first_switch)) @ y),
                signature=signature,
                old_mass=prior,
                parent_requalified=False,
            )
        )
    # Apply one empirical update per policy equivalence class using observed decision signatures.
    # Class mass based on mean prior, then share within class proportional to old mass.
    members = Counter(profiles)
    gain = np.array([r["gain"] for r in out])
    cost = np.array([r["us"] for r in out])
    cbar = cost.mean()
    logstep = 0.1 * (
        np.clip(gain / 2, -1, 1) - (cost - cbar) / np.maximum(cost + cbar, 1e-12)
    )
    new = weights * np.exp(logstep) / np.array([members[s] for s in profiles])
    new /= new.sum()
    assert np.isclose(new.sum(), 1) and len(used) == len(out)
    for r, n in zip(out, new):
        r["proposal_mass"] = float(n)
    # Independent additional panel. Sample actual descendants from the new proposal law.
    rng = np.random.default_rng(169)
    picked = rng.choice(len(new), size=64, replace=False, p=new)
    challenge = panel({l: [RUN / f"challenge_{l}.jsonl.gz"] for l in FAMILY}, True)
    xx, qq, yy, cc, ww, ff = challenge
    votes = np.zeros((3, len(xx)))
    for j in picked:
        r = out[j]
        mask, strength = r["mask"], r["strength"]
        prefer, other = r["queries"]
        code = idx(tx, tq)
        n = np.bincount(code, minlength=3 * 8192)
        sums = np.bincount(code, ty, minlength=3 * 8192)

        def rule(query):
            i = idx(xx, query)
            a = strength * np.sqrt(n0[query])
            return (sums[i] + a * mu[query]) / (n[i] + a)

        dp, do = rule(prefer), rule(other)
        d = np.where(np.maximum(dp, do) <= 0, -1, np.where(dp >= do, prefer, other))
        for choice in range(3):
            votes[choice] += (d == choice) / len(picked)
        z = 9 * ww * (qq == d)
        r["challenge"] = dict(
            gain=float(z @ yy),
            us=float(z @ cc),
            matches=int((qq == d).sum()),
            signature=hashlib.sha256(d.astype("i1").tobytes()).hexdigest()[:20],
        )
    check = [r["challenge"] for r in out if "challenge" in r]
    # All 64 descendants share the same challenge roots, hence one paired contrast per root.
    shared = 9 * ww * (votes[qq, np.arange(len(xx))] - (qq == 2).astype(float))
    labels = [
        (l, b.z)
        for l in FAMILY
        for a, b in read(l, RUN / f"challenge_{l}.jsonl.gz", True)
        if a.q == 0
    ]
    center = sum(v * (z or 0.0) for v, (_, z) in zip(shared, labels))
    radius = sum(2 * abs(v) for v, (_, z) in zip(shared, labels) if z is None)
    f = Counter(FAMILY.values())
    boot = np.zeros(4000)
    for l in FAMILY:
        part = [float(v) for v, (lane, _) in zip(shared * yy, labels) if l == lane]
        part = np.pad(part, (0, 128 - len(part)))
        boot += rng.choice(part, (4000, 128)).sum(1)
    sensitivity = dict(
        paired_delta=float(shared @ yy),
        bounds=[center - radius, center + radius],
        contributing_roots=int(np.sum((shared * yy) != 0)),
        bootstrap95=np.quantile(boot, [0.025, 0.975]).tolist(),
    )
    path = D / "descendants169.jsonl"
    path.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in out))
    report = dict(
        namespace="offline/option_gain_block2_relative_us",
        features=NAMES,
        parents=len(names),
        unique_specs=len(used),
        unique_actions_on_panel=len(members),
        history_q0=len(tx),
        fresh_q0=len(x),
        gain_range=[float(gain.min()), float(gain.max())],
        challenge_n=len(check),
        sensitivity=sensitivity,
        challenge_signatures=len({r["signature"] for r in check}),
        challenge_gain_mean=float(np.mean([r["gain"] for r in check])),
        challenge_blind_q2=float(9 * (ww * (qq == 2)) @ yy),
        cost_center_us=cbar,
        attribution="Exploratory rule descendants. Selection uses old and initial fresh panels. No independent original-parent credit.",
        sha256=digest(path),
        challenge_files={l: digest(RUN / f"challenge_{l}.jsonl.gz") for l in FAMILY},
    )
    (D / "mutation.json").write_text(json.dumps(report, indent=2) + "\n")
    print({k: v for k, v in report.items() if k not in ("features", "challenge_files")})


if __name__ == "__main__":
    main()
