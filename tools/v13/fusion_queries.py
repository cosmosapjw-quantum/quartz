"""Actual paired computations, state-deduplicated and scored only after capture."""

from pathlib import Path
from contextlib import closing
import json
import gzip
import tempfile
from . import dev_replay as d
from .dev_link import over, ttt_regret as ttt_regret
from .fusion_reader import PANEL, OLD


def canonical(moves):
    codes = []
    for i in range(8):
        b = [0] * 9
        for j, m in enumerate(moves):
            x, y = divmod(m, 3)
            if i & 4:
                x, y = y, x
            if i & 1:
                x = 2 - x
            if i & 2:
                y = 2 - y
            b[x * 3 + y] = 1 if j % 2 == 0 else -1
        codes.append(tuple(b))
    return min(codes)


def ttt():
    seen = set()

    def visit(path):
        b = canonical(path)
        if b in seen or over(b) or len(path) == 9:
            return
        seen.add(b)
        legal = [a for a in range(9) if a not in path]
        yield dict(moves=path, legal=legal)
        for a in legal:
            yield from visit(path + [a])

    yield from visit([])


def cases(lane):
    if lane == "tictactoe":
        rows = list(ttt())
        d.require(len(rows) == 627, "orbit coverage")
    else:
        rows = []
        seen = set()
        path = PANEL / (lane + ".jsonl.gz")
        d.require(
            d.digest(path)
            == json.loads((OLD / "panel.json").read_text())["files"][path.name],
            "panel",
        )
        with gzip.open(path, "rt") as f:
            for p in map(json.loads, f):
                for g in p["games"]:
                    if g["arm"] != d.A:
                        continue
                    for r in g["rows"][::4]:
                        key = d.fingerprint([r["planes"], r["player"], r["legal"]])
                        if key not in seen:
                            seen.add(key)
                            rows.append(
                                dict(moves=g["moves"][: r["ply"]], legal=r["legal"])
                            )
    return sorted(
        rows, key=lambda r: d.fingerprint(["quartz-clipr-01", lane, r["moves"]])
    )


def signals(z, k, ply):
    """Permutation-invariant, no action ID or game ID. Public short-search feedback only."""
    p = dict(z["visit_probs"])
    a = z["chosen_idx"]
    top, second = sorted([*p.values(), 0.0], reverse=True)[:2]
    return list(
        map(
            int,
            [
                z["root_value"] >= 0,
                top >= 0.5,
                2 * sum(v > 0 for v in p.values()) >= k,
                top == second,
                p.get(a, 0.0) == top,
                ply % 2,
                k <= z["sims_total"],
                (top - second) * k > 1,
            ],
        )
    )


def ask(session, lane, r, seed, b):
    req = d.request(lane, r["moves"], d.A, seed, True, "virtual")
    req["virtual_clock_blocks"] = b
    srv = session.rc_srv
    session._reset_game(srv)
    x = srv.send(req, timeout_ms=8000)
    z = x["response"]
    d.require(
        "error" not in z
        and z["chosen_idx"] in r["legal"]
        and z["clock"] == "virtual"
        and z["controller_mode"] == d.A
        and 0 <= z["blocks"] <= b
        and set(dict(z["visit_probs"])) <= set(r["legal"]),
        str(z)[:280],
    )
    if z["blocks"]:
        d.require(
            z["evaluator_loaded"]
            and z["evaluator_sha256"] == session.ckpt_sha
            and z["observer_sha256"] == session.obs_sha
            and z["sims_total"] > 0,
            "wrong evaluator",
        )
    else:
        d.require(
            len(r["legal"]) == 1
            or (z["next_is_terminal"] and z["next_outcome_p1"] != 0),
            "unverified shortcut",
        )
    return dict(
        rtt_ns=x["rtt_ns"],
        **{
            k: z[k]
            for k in (
                "blocks",
                "gpu_blocks",
                "sims_total",
                "root_value",
                "chosen_idx",
                "visit_probs",
            )
        },
    )


def run():
    from .worker_v13 import load_checkpoint_file
    from .arena_adapter import PairedArenaSession
    import torch

    d.require(d.digest(d.BIN) == d.BINARY, "binary")
    inv = d.load_assets()
    out = Path(tempfile.mkdtemp(dir=d.OUT / "fusion/bridge"))
    print(out, flush=True)
    model = d.MODELS["Gen2-174"]
    shared = load_checkpoint_file(d.ASSETS / "models" / model)
    report = dict(
        **d.DEV,
        gpu=torch.cuda.get_device_name(),
        rc=d.BINARY,
        ckpt=inv["models"][model],
        worker=d.WORKER,
        source=d.digest(Path(__file__)),
        lanes={},
        step=4,
    )
    with (out / "raw.jsonl").open("x") as f:
        for li, lane in enumerate(d.GAMES):
            obs = f"obs_lofgo_no_{d.GAMES[lane]}_plastic_ctm.bin"
            data = cases(lane)
            count = 0
            with closing(
                PairedArenaSession(
                    lane=lane,
                    rc_bin=d.BIN,
                    ref_bin=d.BIN,
                    ref_protocol="v13",
                    ckpt_path=d.ASSETS / "models" / model,
                    obs_path=d.ASSETS / "observers" / obs,
                    shared_model=shared,
                    warmup_requests=0,
                )
            ) as sess:
                d.require(
                    sess.ckpt_sha == report["ckpt"]
                    and sess.obs_sha == inv["observers"][obs],
                    "assets",
                )
                for i, r in enumerate(data):
                    seed = 301231000 + li * 10000 + i
                    answers = {
                        j: ask(sess, lane, r, seed, j)
                        for j in ((2, 10) if i % 2 == 0 else (10, 2))
                    }
                    row = dict(
                        i=i,
                        lane=lane,
                        seed=seed,
                        short=answers[2],
                        long=answers[10],
                        **r,
                    )
                    f.write(d.encode(row) + "\n")
                    count += sum(a["gpu_blocks"] > 0 for a in answers.values())
            f.flush()
            report["lanes"][lane] = dict(
                n=len(data), gpu_calls_with_blocks=count, obs=inv["observers"][obs]
            )
            print(lane, len(data), count, flush=True)
    report["raw"] = d.digest(out / "raw.jsonl")
    (out / "capture.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run()
