from checkpoint132 import *
from collections import Counter, defaultdict
import panel132 as pm


def rows(split):
    out = []
    seen = set()
    families = set()
    for line in (RUN / f"shadow_{split}.jsonl").open():
        g = json.loads(line)
        family = g["family"]
        assert family not in families
        families.add(family)
        h = g["start"].copy()
        for z in g["moves"]:
            r = z["meta"]["resident128"]
            a = r.get("proof132", {}).get("acquisition")
            if a and "jobs" in a:
                assert len(a["jobs"]) == 4 and [j["action"] for j in a["jobs"]] == list(
                    range(4)
                )
                k = (family, tuple(h))
                assert k not in seen
                seen.add(k)
                obs = [j["obs"] for j in a["jobs"]]
                out.append(
                    dict(
                        family=family,
                        h=h.copy(),
                        feature=a["feature"],
                        obs=obs,
                        pool=a["pool"],
                        pool_n=a["pool_n"],
                        pool_w=a["pool_w"],
                        before=a["before"],
                        regret=a["regret_before"],
                    )
                )
            h.append(z["best"])
    assert len(families) == len(read(D / "PLAN132.json")["panels"][split])
    return out, families


def fit():
    x, fs = rows("train")
    counts = Counter((r["family"], tuple(r["feature"])) for r in x)
    ids = {f: i for i, f in enumerate(sorted(fs))}
    out = []
    for r in x:
        out.append(
            dict(
                feature=r["feature"],
                family=ids[r["family"]],
                weight=1 / counts[(r["family"], tuple(r["feature"]))],
                obs=r["obs"],
            )
        )
    stats = defaultdict(set)
    for r in out:
        stats[tuple(r["feature"])].add(r["family"])
    write(
        D / "PANEL132.json",
        dict(
            rows=out,
            train_source_sha=sha(RUN / "shadow_train.jsonl"),
            shadow_binary_sha=sha(RUN / "mcts_shadow132"),
            model_sha=read(D / "PLAN132.json")["model_sha"],
            family_ids=ids,
            feature_support=[
                dict(
                    feature=list(f),
                    families=len(s),
                    rows=sum(tuple(r["feature"]) == f for r in out),
                )
                for f, s in sorted(stats.items())
            ],
            note="per-feature equal family mass, joint observations kept within each row; fit not independent test",
        ),
    )
    table = ROOT / "src/mcts/proof132_table.rs"
    lines = [
        "// Generated from the frozen native shadow training panel; no held-out labels.",
        "pub(crate) const PANEL: &[Row] = &[",
    ]
    for r in out:
        os1 = ",".join("Obs(" + ",".join(map(str, o)) + ")" for o in r["obs"])
        lines.append(
            f"Row{{feature:{r['feature']},family:{r['family']},weight:{r['weight']!r},obs:[{os1}]}},"
        )
    lines.append("];")
    table.write_text("\n".join(lines) + "\n")
    write(
        D / "MODEL_LOCK132.json",
        dict(
            table_sha=sha(table),
            panel_sha=sha(D / "PANEL132.json"),
            train_raw_sha=sha(RUN / "shadow_train.jsonl"),
            plan_sha=sha(D / "PLAN132.json"),
            training_families=sorted(fs),
            thresholds=dict(min_families=4, min_branch_families=2, price=1 / 64),
            feature_support=read(D / "PANEL132.json")["feature_support"],
        ),
    )
    print(
        "FIT132",
        len(x),
        "families",
        len(fs),
        "support",
        read(D / "PANEL132.json")["feature_support"],
        flush=True,
    )


def check():
    m = read(D / "MODEL_LOCK132.json")
    assert (
        sha(ROOT / "src/mcts/proof132_table.rs") == m["table_sha"]
        and sha(D / "PANEL132.json") == m["panel_sha"]
    )
    rs = read(D / "PANEL132.json")["rows"]
    x, fs = rows("calibration")
    assert not set(fs) & set(m["training_families"])
    totals = Counter()
    byfam = defaultdict(Counter)
    policy = defaultdict(Counter)
    for r in x:
        f, bs, pool, obs = r["feature"], r["before"], r["pool"], r["obs"]
        t = [z for z in rs if z["feature"] == f]
        ns = pm.support(t)
        totals["contexts"] += 1
        totals["supported"] += ns >= 4
        for i, o in enumerate(obs):
            goal = -1 if i % 2 == 0 else 1
            target = o[:2] == [goal, goal]
            ex = o[0] == o[1]
            totals["jobs"] += 1
            totals["target_exact"] += target
            totals["any_exact"] += ex
            totals["queries"] += o[2]
            totals["partial"] += not ex and o[:2] != [-1, 1]
            if ns < 4:
                continue
            p = sum(
                z["weight"] * (z["obs"][i][:2] == [goal, goal]) for z in t
            ) / pm.mass(t)
            q = r["pool_w"][i // 2] / (r["pool_n"][i // 2] + 2)
            l, u = bs[pool[i // 2]]
            proxy = (
                (1 - goal * q) / sum(1 + j * q for j in range(l, u + 1))
                if l <= -goal <= u
                else 0.0
            )
            c = byfam[r["family"]]
            c["n"] += 1
            c["model_brier"] += (p - target) ** 2
            c["proxy_brier"] += (proxy - target) ** 2
            c["model_probability"] += p
            c["proxy_probability"] += proxy
            c["target"] += target
        base = pm.regret(bs)

        def realize(i, j=None):
            a = pm.refine(bs, pool[i // 2], obs[i])
            d = obs[i][2]
            if j is not None and pm.eligible(a, pool[j // 2]):
                a = pm.refine(a, pool[j // 2], obs[j])
                d += obs[j][2]
            return base - pm.regret(a), d

        best = max(
            [0.0]
            + [
                g - pm.PRICE * d
                for i in range(4)
                for j in [None, *range((1 - i // 2) * 2, (1 - i // 2) * 2 + 2)]
                for g, d in [realize(i, j)]
            ]
        )
        totals["oracle_positive_contexts"] += best > 0
        totals["oracle_sum"] += best
        for mode in ("G", "T", "F"):
            i, _, _ = (
                pm.first(rs, f, bs, pool, mode == "T") if mode != "F" else (0, [], 0)
            )
            c = policy[mode]
            c["contexts"] += 1
            if i is None:
                continue
            a = pm.refine(bs, pool[i // 2], obs[i])
            j = None
            if mode == "T":
                j, _ = pm.second(rs, f, a, pool, i, obs[i])
            elif mode == "F" and pm.eligible(a, pool[1 - i // 2]):
                j = (1 - i // 2) * 2
            gain, d = realize(i, j)
            c["buys"] += 1
            c["second"] += j is not None
            c["gain"] += gain
            c["queries"] += d
            c["net"] += gain - pm.PRICE * d
    means = (
        {
            k: sum(c[k] / c["n"] for c in byfam.values()) / len(byfam)
            for k in (
                "model_brier",
                "proxy_brier",
                "model_probability",
                "proxy_probability",
                "target",
            )
        }
        if byfam
        else {}
    )
    out = dict(
        families=len(fs),
        contexts=totals,
        supported_family_count=len(byfam),
        family_balanced=means,
        policies=policy,
        scope="heldout native common-prefix proof-only outcome, not whole-game utility; oracle not deployable",
        calibration_raw_sha=sha(RUN / "shadow_calibration.jsonl"),
        model_lock_sha=sha(D / "MODEL_LOCK132.json"),
    )
    write(D / "CALIBRATION132.json", out)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit()
    else:
        check()
