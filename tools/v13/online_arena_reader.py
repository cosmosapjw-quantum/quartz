"""Supplemental new-panel Reader scoring, never fed back into the paired games."""

from pathlib import Path
import json
from statistics import mean
from math import fsum
import subprocess
import sys

from . import (
    online_arena as a,
    paid_train as t,
    deep_train_audit as i,
    paid_train_audit as check,
)
from .dev_replay import DEV, GAMES, require, digest, fingerprint, OUT

PANEL = OUT / "paid01/fresh/new/panel.jsonl"
ORIGIN = a.PREV.with_name("FRESH.json")
PIN = "11e1814e744050c2ed18dacd7beaea691485e1d03959817340f635e002a0da6a"
PROTOCOL = "2ccc010abcc3259fde149e488978607b91db3d936177dd905b44dec49a462e66"


def metrics(rows):
    return dict(
        all=t.aggregate(rows)["macro"],
        no_hex=t.aggregate({k: v for k, v in rows.items() if GAMES[k] != "hex"})[
            "macro"
        ],
    )


def measure(dst, design):
    import torch
    from . import dev_learning as l, dev_return as r

    require(torch.cuda.is_available(), "CUDA")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    train = i.panel_training()
    require(fingerprint(train) == design["training"], "data")
    dst.mkdir()
    batches, ys, held = t.exact(l, train, PANEL, dst)
    ids = {}
    with torch.inference_mode():
        for name, sha in sorted(design["checkpoints"].items()):
            net = r.load_network(a.TRAIN / name, int(name.split("-")[0]), sha)
            data = {}
            for k, b in batches.items():
                logits, values, *_ = net.reader(b)
                p = logits.masked_fill(~b["M"], -torch.inf).softmax(1).cpu().tolist()
                probs = [row[: len(y)] for row, y in zip(p, ys[k], strict=True)]
                data[k] = dict(p=probs, v=values.cpu().tolist())
            path = dst / (name + ".scores")
            path.write_text(json.dumps(data, allow_nan=False))
            ids[name] = digest(path)
            del net
    meta = dict(
        **DEV,
        panel=digest(PANEL),
        protocol=PROTOCOL,
        source=digest(Path(__file__)),
        device=torch.cuda.get_device_name(),
        peak_mib=torch.cuda.max_memory_reserved() / 2**20,
        held=held,
        files=ids,
    )
    (dst / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def audit(dst, design):
    meta = json.loads((dst / "meta.json").read_text())
    keep = json.loads((dst / "kept.json").read_text())
    require(
        meta["source"] == digest(Path(__file__))
        and meta["protocol"] == PROTOCOL
        and meta["panel"] == digest(PANEL)
        and meta["held"]["key"] == fingerprint(keep)
        and set(meta["files"]) == set(design["checkpoints"]),
        "source",
    )
    rows = list(map(json.loads, PANEL.read_text().splitlines()))
    payload = "".join(json.dumps([x["lane"], x["moves"]]) + "\n" for x in rows)
    text = subprocess.check_output(
        [str(a.BIN), "--coevol166", "planes"], input=payload, text=True
    )
    ordered = [
        check.ordered_values(x, s)
        for x, s in zip(rows, map(json.loads, text.splitlines()), strict=True)
    ]
    scores = {}
    for name, h in meta["files"].items():
        path = dst / (name + ".scores")
        require(
            digest(path) == h and digest(a.TRAIN / name) == design["checkpoints"][name],
            "binding",
        )
        data = json.loads(path.read_text())
        stats = {}
        for k, ix in keep.items():
            require(all(rows[q]["lane"] == k for q in ix), "lane")
            ys = [ordered[q] for q in ix]
            pp, vv = data[k]["p"], data[k]["v"]
            w = t.score(ys, pp, vv)
            penalty = 0
            err = []
            soft = []
            for y, p, v in zip(ys, pp, vv, strict=True):
                penalty += max(y) - y[max(range(len(y)), key=p.__getitem__)]
                err.append((v - max(y)) ** 2)
                soft.append(
                    max(y) * fsum(p) - fsum(q * u for q, u in zip(y, p, strict=True))
                )
            require(
                penalty == w["regret"]
                and abs(mean(err) - w["mse"]) < 1e-12
                and abs(mean(soft) - w["soft"]) < 1e-12,
                "metric",
            )
            stats[k] = w
        scores[name] = dict(lanes=stats, **metrics(stats))
    summary = {}
    for mode in ("visit", "mask", "proof"):
        group = [scores[f"{seed}-{mode}.pt"] for seed in a.SEEDS]
        summary[mode] = {
            view: {
                key: mean(s[view][key] for s in group)
                for key in ("regret", "mse", "soft")
            }
            for view in ("all", "no_hex")
        }
    return dict(meta=meta, scores=scores, summary=summary)


if __name__ == "__main__":
    require(sys.argv[1:] in (["run"], ["audit"]), "run | audit")
    require(
        digest(a.ROOT / "supplement.txt") == PROTOCOL
        and digest(ORIGIN) == PIN
        and digest(PANEL) == json.loads(ORIGIN.read_text())["origin"]["panel"]
        and digest(a.BIN) == a.BINARY,
        "inputs",
    )
    arena = json.loads((a.ROOT / "checked.json").read_text())
    require(
        arena["prior"] == a.PIN
        and digest(a.PREV) == a.PIN
        and len(arena["games"]) == 324,
        "primary",
    )
    d = a.ROOT / "reader"
    if sys.argv[1] == "run":
        measure(d, arena["design"])
    arena["supplement"] = audit(d, arena["design"])
    out = a.ROOT / "ARENA.json"
    s = json.dumps(arena, sort_keys=True, allow_nan=False, indent=2) + "\n"
    if out.exists():
        require(out.read_text() == s, "audit changed")
    else:
        with out.open("x") as f:
            f.write(s)
    print(digest(out), arena["supplement"]["summary"])
