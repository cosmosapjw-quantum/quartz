"""Re-price both live paths and play only genuinely new continuations."""

from contextlib import closing
from collections import Counter
from pathlib import Path
import os
import json
import gzip
import gc
from . import (
    joint_live as run,
    joint_extension as ext,
    joint_panel as p,
    joint_follow as f,
    future_search as s,
)
from .dev_replay import digest, require, DEV


def read(file):
    return json.loads(file.read_text())


def resolve(r, legal):
    best = next(
        (
            a
            for a, lo, _ in r["proof"]["bounds"]
            if all(a == b or lo >= u for b, _, u in r["proof"]["bounds"])
        ),
        None,
    )
    require([a for a, _, _ in r["proof"]["bounds"]] == legal, "legal")
    if best is not None:
        require(
            r["call"] is None
            and not r["dispatch"]
            and not r["probes"]
            and r["first"] == best,
            "skip",
        )
        return best
    raw = r["call"]["response"]
    first = r["first"]
    require(first == raw["chosen_idx"] and first in legal, "chosen")
    if r["mode"] == "proof4":
        require(not r["probes"], "control")
        return first
    require(r["mode"] == "veto4" and r["probes"], "arm")
    v = dict(raw["visit_probs"])
    ranking = [first] + sorted(
        (x for x in legal if x != first), key=lambda a: (-v.get(a, 0), a)
    )
    for j, (a, n, bounds) in enumerate(r["probes"]):
        require(a == ranking[j] and n >= 1 and bounds, "priority")
        if max(z[1] for z in bounds) != 1:
            require(j + 1 == len(r["probes"]), "paid after stop")
            return a
    require(len(r["probes"]) == len(legal), "missing alternative")
    return first


def audit(sess, enc, lane, cases, rows, existing, path, identity, proofs):
    summary = {}
    with gzip.open(path, "xt") as log:
        for phase in range(2):
            for mode in ("proof4", "veto4"):
                last = 0
                t = Counter()
                records = [r for r in rows if r["phase"] == phase and r["mode"] == mode]
                for j, (x, r) in enumerate(
                    zip(cases[::-1] if phase else cases, records, strict=True)
                ):
                    a = resolve(r, x["legal"])
                    require(
                        a == r["action"]
                        and r["i"] == x["i"]
                        and r["j"] == j
                        and proofs[x["i"]] == r["proof"]["bounds"],
                        "action",
                    )
                    ok, done = run.bill(j, r["b"], r["h"], r["c"], last)
                    last = r["c"]
                    if r["call"] is not None:
                        q = r["call"]["response"]
                        work = r["call"]["work"]
                        require(
                            q["clock"] == "wall"
                            and q["budget_us"] == 4000
                            and q["budget_scope"] == "request"
                            and q["evaluator_sha256"] == identity["model"]
                            and q["observer_sha256"] == identity["observer"]
                            and q["controller_mode"] == "quartz_prod",
                            "model",
                        )
                        require(
                            r["dispatch"] == len(work["requests"])
                            and sum(work["requests"])
                            == work["real_rows"]
                            == sum(z[0] for z in work["graphs"])
                            and work["slots"] == sum(z[1] for z in work["graphs"])
                            and not work["uniform_rows"],
                            "charge",
                        )
                        t.update(
                            rows=work["real_rows"],
                            slots=work["slots"],
                            calls=r["dispatch"],
                            sims=q["sims_total"],
                        )
                    if r["first"] != a:
                        require(
                            not lane.startswith("othello")
                            and ext.independent(
                                lane, x["moves"] + [r["first"]], -x["player"]
                            )
                            and not ext.independent(
                                lane, x["moves"] + [a], -x["player"]
                            ),
                            "proof",
                        )
                    for move in set((r["first"], a)):
                        key = x["i"], move
                        if key not in existing:
                            play = f.prev.rollout(sess, enc, lane, x, move)
                            moves = x["moves"] + [move]
                            for z in play["turns"]:
                                pos = enc.read(lane, moves)
                                require(
                                    z[2] in pos["legal"] and pos["player"] == z[1],
                                    "turn",
                                )
                                moves.append(z[2])
                            pos = enc.read(lane, moves)
                            require(
                                pos["finished"] and pos["outcome_p1"] == play["winner"],
                                "winner",
                            )
                            log.write(json.dumps(play) + "\n")
                            existing[key] = play["winner"]
                            t.update(extra=1, turns=len(play["turns"]))
                    y = (1 + x["player"] * existing[r["i"], a]) / 2
                    before = (1 + x["player"] * existing[r["i"], r["first"]]) / 2
                    t.update(
                        n=1,
                        changed=int(r["first"] != a),
                        net_only=y - before,
                        plus=int(y > before),
                        minus=int(y < before),
                        on_time=int(ok),
                        by_end=int(done),
                        score=y,
                        timely_score=y * ok,
                        service_ns=r["c"] - r["b"],
                        wait_ns=r["b"] - j * 4000000,
                        post_ns=r["c"] - r["h"],
                        nodes=r["proof"]["nodes"],
                        extra_nodes=sum(z[1] for z in r["probes"]),
                        probes=len(r["probes"]),
                        skipped=int(r["call"] is None),
                    )
                summary[f"{phase}-{mode}"] = t
    return summary


def main():
    from .worker_v13 import load_checkpoint_file
    from .dev_learning import PlanesEncoder
    import torch

    torch.set_num_threads(1)
    dest = p.ROOT / "live"
    follow = read(p.REPORT / "FOLLOW.json")
    meta = read(dest / "measure.json")
    require(
        meta["protocol"] == digest(dest / "protocol.txt")
        and meta["source"] == digest(Path(run.__file__))
        and meta["extension"] == digest(Path(ext.__file__))
        and meta["device"] == s.device() == follow["device"]
        and not s.HOST,
        "scope",
    )
    base = Path(os.environ["BIN"])
    require(digest(base) == s.BASE and len(meta["logs"]) == 20, "binary")
    inv = s.d.load_assets()
    panels = p.old.load(), p.load()
    report = dict(
        **DEV,
        audit=digest(Path(__file__)),
        measure=digest(dest / "measure.json"),
        inputs=digest(p.REPORT / "FOLLOW.json"),
        metadata=meta,
        lanes={},
        additional={},
    )
    with closing(PlanesEncoder(p.BIN)) as enc:
        for model, other in zip(p.MODELS, p.MODELS[::-1], strict=True):
            shared = load_checkpoint_file(s.d.ASSETS / "models" / s.d.MODELS[other])
            for lane in p.LANES:
                with closing(s.session(lane, other, shared, inv, base, base)) as sess:
                    sess.ref_gs.worker = s.Meter(sess.ref_gs.worker)
                    for tag, table in zip(("previous", "fresh"), panels, strict=True):
                        name = f"{tag}-{model}-{lane}.jsonl.gz"
                        ident = meta["logs"][name]
                        history = p.ROOT / "follow/run" / name
                        prev = follow["files"][name]
                        require(
                            ident["model"] == inv["models"][s.d.MODELS[model]]
                            and prev["checkpoint"] == sess.ckpt_sha
                            and prev["observer"] == sess.obs_sha == ident["observer"]
                            and digest(history) == prev["raw"]
                            and digest(dest / name) == ident["raw"],
                            "hash",
                        )
                        with gzip.open(history, "rt") as inp:
                            values = {
                                (z["i"], z["first"]): z["winner"]
                                for z in map(json.loads, inp)
                            }
                        with gzip.open(dest / name, "rt") as inp:
                            rows = list(map(json.loads, inp))
                        require(len(rows) == 384, "size")
                        proofs = {
                            r["i"]: r["proof"]["bounds"]
                            for r in f.trace(tag, model, lane)
                            if r["arm"] == "joint" and r["phase"] == 0
                        }
                        target = dest / ("new-" + name)
                        report["lanes"][name] = audit(
                            sess,
                            enc,
                            lane,
                            table[lane],
                            rows,
                            values,
                            target,
                            ident,
                            proofs,
                        )
                        report["additional"][name] = digest(target)
                        print(name, flush=True)
                del sess
                gc.collect()
            del shared
    (dest / "LIVE.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
