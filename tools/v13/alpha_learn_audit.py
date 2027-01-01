"""Independent CPU reconstruction of the PR targets, saved tensors and regret."""

from collections import Counter
from math import isclose, fsum
from pathlib import Path
from statistics import mean
import json
import subprocess
from . import alpha_learn as a
from .paid_train_audit import verify_order, ordered_values
from .dev_replay import BIN, GAMES, DEV, BINARY, digest, fingerprint, require
from .deep_train_audit import panel_training


def reconstruct(raw, mode, cert):
    import numpy as np

    packets = {}
    defenses = {x["i"]: x["defense"] for x in cert["defenses"]}
    changes = {}
    for lane, rows in raw.items():
        width = max(len(r["legal"]) for r in rows)
        pi = np.zeros((len(rows), width), np.float32)
        values = []
        for i, row in enumerate(rows):
            z = row["terminal_z"]
            p = dict(row["visit_probs"])
            old = p.copy()
            if mode != "OO":
                if (
                    lane == a.h.f.LANE
                    and i in defenses
                    and (i >= len(rows) - 9 or mode == "PR")
                ):
                    p = {defenses[i]: 1.0}
                if lane in cert["values"]:
                    rr = cert["values"][lane][i]
                    bounds = rr["bounds"]
                    require(
                        rr["player"] == row["player"]
                        and rr["z"] == z
                        and rr["i"] == i
                        and row["legal"] == [r[0] for r in bounds],
                        "order",
                    )
                    # A median may exchange -0.0 for the integer bound 0.
                    # Keep the signed training sample whenever it was admissible.
                    lo = max(q[1] for q in bounds)
                    hi = max(q[2] for q in bounds)
                    z = lo if z < lo else hi if z > hi else z
                    require(z == rr["target"], "value")
                    if mode == "PR":
                        remaining = {
                            j: p.get(j, 0.0)
                            for j, _, hi in bounds
                            if not any(lo > hi for _, lo, _ in bounds)
                        }
                        if any(v > 0 and j not in remaining for j, v in p.items()):
                            total = fsum(remaining.values())
                            p = {
                                j: v / total if total else 1 / len(remaining)
                                for j, v in remaining.items()
                                if v > 0 or not total
                            }
            if p != old and (lane != a.h.f.LANE or i < len(rows) - 9):
                changes[lane, i] = p
            values.append(float(z))
            vec = np.asarray([p.get(j, 0.0) for j in row["legal"]], dtype=np.float32)
            pi[i, : len(vec)] = vec / vec.sum()
        packets[lane] = [values, pi.tolist()]
    if mode == "PR":
        require(
            changes
            == {(x["lane"], x["i"]): dict(x["target"]) for x in cert["records"]},
            "independent policy",
        )
    return fingerprint(packets)


def audit(path):
    import torch
    from prototype.gq4.adapter import Gate

    r = json.loads((path / "TRAIN.json").read_text())
    ref = json.loads((a.OLD / "TRAIN.json").read_text())
    require(
        digest(a.OLD / "TRAIN.json") == r["prior"] == a.PIN
        and r["plan"] == a.PROTOCOL == digest(a.ROOT / "protocol.md")
        and all(r[k] == v and type(r[k]) is type(v) for k, v in DEV.items())
        and r["source"] == digest(Path(a.__file__))
        and r["labels"] == digest(path / "labels.json")
        and r["trainer"] == digest(Path(a.h.t.__file__))
        and r["defense"] == digest(Path(a.defense.__file__))
        and digest(BIN) == r["binary"] == BINARY,
        "identity",
    )
    require(
        len(r["fits"]) == 9
        and {(x["seed"], x["treatment"]) for x in r["fits"]}
        == {(s, m) for s in a.SEEDS for m in a.MODES},
        "coverage",
    )
    raw = panel_training()
    require(
        r["training"] == ref["training"] == fingerprint(raw)
        and r["test"] == ref["test"],
        "samples",
    )
    cert = json.loads((path / "labels.json").read_text())
    gate = (
        a.OUT / "proto01/install/quartz-gq4-1.3.0-alpha.1-linux-x86_64/bin/proto_gate"
    )
    require(
        digest(gate)
        == "66df71a4e94faf23cda9b9a78151a27586fa3b96a668277cbbd8ade8c20e0c83",
        "gate",
    )
    with Gate(gate) as g:
        for k, rows in cert["values"].items():
            for row in rows:
                require(
                    g.query(k, row["moves"])["bounds"] == row["bounds"], "alpha1 gate"
                )
    require(list(a.defenses(raw[a.h.f.LANE])) == cert["defenses"], "defense replay")
    targets = {m: reconstruct(raw, m, cert) for m in a.MODES}
    require(len(set(targets.values())) == 3, "targets")
    previous = {(x["seed"], x["treatment"]): x for x in ref["fits"]}
    same = 0
    for fit in r["fits"]:
        ident = fit["seed"], fit["treatment"]
        require(
            fit["loss_hash"] == targets[ident[1]] and fit["verified_reload"] is True,
            "target",
        )
        if ident in previous:
            prev = previous[ident]
            name = f"{ident[0]}-{ident[1]}.pt"
            require(
                digest(a.OLD / name) == prev["checkpoint"]
                and prev["prediction"] == fit["prediction"],
                "prior scores",
            )
            old, new = [
                torch.load(d / name, map_location="cpu", weights_only=True)
                for d in (a.OLD, path)
            ]
            require(old["cfg"] == new["cfg"], "config")
            old, new = old["model_state_dict"], new["model_state_dict"]
            require(
                old.keys() == new.keys()
                and all(torch.equal(t, new[j]) for j, t in old.items()),
                "tensor",
            )
            same += len(old)
        require(
            fit["steps"] == 255
            and all(
                fit[k] == previous[ident[0], "OO"][k] for k in ("initial", "order")
            ),
            "matched budget",
        )
    require(
        r["heldout"] == ref["heldout"]
        and r["panel"] == a.h.verify.PIN
        and r["rows"] == 3025
        and r["ordinary"] == 3542
        and r["seeds"] == list(a.SEEDS),
        "scope",
    )
    require(
        len(cert["defenses"]) == r["certified15"]
        and r["changed"] == dict(Counter(x["lane"] for x in cert["records"]))
        and len({(x["i"], x["lane"]) for x in cert["records"]}) == len(cert["records"])
        and r["queries"] == sum(x["queries"] for x in cert["defenses"]),
        "witness count",
    )
    held = json.loads((path / "kept.json").read_text())
    require(fingerprint(held) == r["heldout"]["key"], "kept")
    cases = a.h.verify.PANEL
    require(digest(cases) == r["panel"], "oracle")
    labels = [json.loads(x) for x in cases.read_text().splitlines()]
    require(digest(BIN) == r["binary"] == BINARY, "encoding")
    payload = "".join(json.dumps([a["lane"], a["moves"]]) + chr(10) for a in labels)
    response = subprocess.check_output(
        [str(BIN), "--coevol166", "planes"], input=payload, text=True
    )
    exact = [
        ordered_values(a, json.loads(st))
        for a, st in zip(labels, response.splitlines(), strict=True)
    ]
    out = {}
    require(
        len(exact) == 1280
        and sorted(i for xx in held.values() for i in xx) == list(range(len(exact))),
        "coverage",
    )
    for w in r["fits"]:
        checkpoint = path / f"{w['seed']}-{w['treatment']}.pt"
        require(digest(checkpoint) == w["checkpoint"], "checkpoint")
        jobs = json.loads(checkpoint.with_suffix(".order").read_text())
        verify_order(jobs)
        require(fingerprint(jobs) == w["order"], "jobs")
        raw = checkpoint.with_suffix(".scores")
        require(digest(raw) == w["prediction"], "predictions")
        data = json.loads(raw.read_text())
        require(set(data) == set(held) == set(w["exact"]["lanes"]), "lane coverage")
        penalties = {}
        for k, ix in held.items():
            q = data[k]
            row = w["exact"]["lanes"][k]
            loss = []
            expected = []
            vals = []
            for i, probs, y, pred in zip(ix, q["p"], q["y"], q["v"], strict=True):
                item = labels[i]
                require(item["lane"] == k and exact[i] == y, "WDL")
                require(
                    all(0 <= p <= 1 for p in probs)
                    and isclose(fsum(probs), 1, abs_tol=1e-5)
                    and -1 <= pred <= 1,
                    "output",
                )
                loss.append(max(y) - y[max(range(len(y)), key=probs.__getitem__)])
                expected.append(
                    max(y) * fsum(probs)
                    - fsum(v * p for v, p in zip(y, probs, strict=True))
                )
                vals.append((pred - max(y)) ** 2)
            require(
                row["n"] == len(ix)
                and row["regret"] == sum(loss)
                and row["miss"] == sum(x > 0 for x in loss)
                and isclose(mean(expected), row["soft"], abs_tol=1e-12)
                and isclose(mean(vals), row["mse"], abs_tol=1e-12),
                "metric",
            )
            penalties[k] = loss
        require(sum(sum(v) for v in penalties.values()) == w["exact"]["total"], "total")
        for metric in ("regret", "soft", "mse"):
            family = {}
            for lane, row in w["exact"]["lanes"].items():
                family.setdefault(GAMES[lane], []).append(
                    row[metric] / row["n"] if metric == "regret" else row[metric]
                )
            unpacked = {k: mean(vals) for k, vals in family.items()}
            require(
                unpacked == {k: d[metric] for k, d in w["exact"]["families"].items()}
                and mean(unpacked.values()) == w["exact"]["macro"][metric],
                "family macro",
            )
        out[w["seed"], w["treatment"]] = penalties
    summary = {}
    for mode in a.MODES:
        fits = sorted(
            (x for x in r["fits"] if x["treatment"] == mode), key=lambda x: x["seed"]
        )
        pairs = [
            x - y
            for seed in a.SEEDS
            for k in held
            for x, y in zip(out[seed, mode][k], out[seed, "OO"][k], strict=True)
        ]
        summary[mode] = dict(
            ce=mean(w["general"]["macro_ce"] for w in fits),
            mse=mean(w["general"]["macro_mse"] for w in fits),
            proof_ce=mean(w["proof_ce"] for w in fits),
            hit=sum(w["hits"] for w in fits),
            primary=[w["exact"]["macro"]["regret"] for w in fits],
            avg={
                k: mean(w["exact"]["macro"][k] for w in fits)
                for k in ("regret", "soft", "mse")
            },
            by_family={
                k: mean(w["exact"]["families"][k]["regret"] for w in fits)
                for k in fits[0]["exact"]["families"]
            },
            pooled=[w["exact"]["total"] for w in fits],
            delta_histogram=dict(Counter(pairs)),
        )
    require(all(summary[m]["avg"] == r["macro"][m] for m in a.MODES), "mean")
    return dict(
        **DEV,
        source=r["source"],
        audit=digest(Path(__file__)),
        plan=r["plan"],
        raw=digest(path / "TRAIN.json"),
        train=r["training"],
        test=r["test"],
        panel=r["panel"],
        heldout=r["heldout"],
        labels=r["labels"],
        certified15=r["certified15"],
        queries=r["queries"],
        changed=r["changed"],
        target_hashes=targets,
        prior_identical_tensors=same,
        gate_comparisons=sum(map(len, cert["values"].values())),
        gpu=r["gpu"],
        torch=r["torch"],
        summary=summary,
        fits=[
            {
                k: z[k]
                for k in (
                    "seed",
                    "treatment",
                    "checkpoint",
                    "steps",
                    "order",
                    "initial",
                    "verified_reload",
                    "train_s",
                    "peak_mib",
                )
            }
            for z in r["fits"]
        ],
    )


if __name__ == "__main__":
    print(json.dumps(audit(a.ROOT / "fit"), allow_nan=False, indent=2))
