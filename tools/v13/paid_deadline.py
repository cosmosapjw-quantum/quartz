"""Exact stage-0 timing seams plus independent QZ173 traces. No production routing."""

import json
import os
from pathlib import Path
import runpy
import subprocess
import tempfile

from .dev_replay import DEV, require, digest

ROOT = Path(__file__).resolve().parents[2]
TEST = ROOT / "tests/test_v13_deadline.py"
TEMPLATE = Path(__file__).with_suffix(".rs.in")


def extract(code, marker):
    """Take a unique whole Rust definition, preserving the executable body."""
    require(code.count(marker) == 1, marker)
    start = code.index(marker)
    depth = 0
    for i in range(code.index("{", start), len(code)):
        depth += (code[i] == "{") - (code[i] == "}")
        if depth == 0:
            return code[start : i + 1]
    raise ValueError(marker)


def compile_and_run(path, src=ROOT):
    co = (src / "src/mcts/coevol166.rs").read_text()
    server = (src / "src/mcts_server.rs").read_text()
    defs = {
        "FLOOR": next(
            x
            for x in server.splitlines()
            if "const REQUEST_SCOPE_MIN_SEARCH_US110:" in x
        ),
        "TIMING": extract(server, "struct RequestTiming110 {"),
        "DEADLINE": extract(server, "fn work_deadline_mono_ns(&self,"),
        "ESTIMATE": extract(co, "fn est_tier12_ns(&self)"),
        "ADMIT": extract(co, "pub(crate) fn should_allow_stage0_tier12_174("),
        "STAGE": extract(co, "fn prefetch_stage0_prod<G: GameState>("),
        "GRACE": next(
            x for x in co.splitlines() if "const MANDATORY_ROOT_POLL_GRACE_NS173:" in x
        ),
    }
    text = TEMPLATE.read_text()
    for k, v in defs.items():
        text = text.replace("// @" + k + "@", v)
    fixture = path / "timing.rs"
    fixture.write_text(text)
    with tempfile.TemporaryDirectory(dir=path) as tmp:
        binary = Path(tmp) / "timing"
        subprocess.run(
            ["rustc", "--edition=2021", "--test", fixture, "-o", binary], check=True
        )
        result = subprocess.check_output([binary], text=True)
    require("4 passed" in result, "clock coverage")
    (path / "rust.log").write_text(result)
    return digest(fixture)


def fixture():
    return dict(
        us=8000,
        trace={"read_ns": 1000000000, "ok": True},
        response=dict(
            budget_us=8000,
            budget_reserve_us=1250,
            budget_scope="request",
            search_budget_us=6600,
            request_deadline_miss=False,
            request_wall_ms=7,
            gpu_blocks=2,
            optional_skipped=0,
            late_dropped=0,
            evaluator_loaded=True,
            clock="wall",
        ),
        wire=[
            dict(dl_ns=0, n_items=1, seq=1, ep=4, wdig=778),
            dict(dl_ns=1005650000, n_items=12, seq=2, ep=4, wdig=778),
        ],
    )


def audit(row, require_stage):
    z = row["response"]
    frames = row["wire"]
    t = row["trace"]
    us = row["us"]
    require(
        t["ok"] and z.get("evaluator_loaded") is True and not z.get("error"),
        "failed evaluation",
    )
    require(
        z["budget_us"] == us
        and z["budget_scope"] == "request"
        and z["clock"] == "wall"
        and z["budget_reserve_us"] == 1250
        and 50 <= z["search_budget_us"] <= us - 1250,
        "budget",
    )
    require(
        z["request_deadline_miss"] is (z["request_wall_ms"] > us / 1000), "miss flag"
    )
    require(
        frames
        and frames[0]["dl_ns"] == 0
        and frames[0]["n_items"] == 1
        and z["gpu_blocks"] >= 1,
        "mandatory",
    )
    stop = t["read_ns"] + (us - 1250) * 1000
    for i, f in enumerate(frames):
        require(
            f["seq"] == i + 1 and f["wdig"] == 778 and f["ep"] == 4, "wire identity"
        )
        if i:
            require(t["read_ns"] < f["dl_ns"] < stop, "optional deadline")
    require(
        z["gpu_blocks"] <= len(frames) <= z["gpu_blocks"] + z["late_dropped"],
        "accounting",
    )
    if len(frames) == 1:
        require(z["optional_skipped"] > 0, "silent omission")
    if require_stage:
        require(
            len(frames) >= 2
            and frames[1]["dl_ns"] == stop - 1100000
            and frames[1]["n_items"] == 12
            and z["gpu_blocks"] >= 2,
            "exact stage",
        )


def wire(binary, worker, observer, us, sleep_ms, where):
    with tempfile.TemporaryDirectory() as td:
        sock = str(Path(td) / "worker.sock")
        hello = dict(
            weights_digest=778, weights_sha256="a" * 64, protocol="QZ173", conn_epoch=4
        )
        stop, t, seen = worker(sock, hello, sleep_ms=sleep_ms)
        try:
            lane = "gomoku15_omok"
            requests = [
                dict(
                    cmd="configure_prod",
                    lane=lane,
                    gpu_spec="bin_io_fast_unix:" + sock,
                    observer_path=str(observer),
                    require_evaluator=True,
                    clear_cache=True,
                ),
                dict(
                    cmd="move",
                    game=lane,
                    moves=[],
                    controller_mode="quartz_prod",
                    budget_scope="request",
                    budget_us=us,
                    budget_reserve_us=1250,
                    hard_budget=True,
                    require_evaluator=True,
                    include_visit_probs=True,
                    seed=2,
                ),
                dict(cmd="quit"),
            ]
            env = dict(
                os.environ,
                Q170_CACHE_FAST="1",
                QUARTZ173_PROD="1",
                OMP_NUM_THREADS="1",
                RAYON_NUM_THREADS="1",
                QUARTZ_DEV_LATENCY_LOG=str(where),
            )
            p = subprocess.run(
                [binary, "--server"],
                input="".join(json.dumps(z) + "\n" for z in requests),
                text=True,
                capture_output=True,
                timeout=15,
                env=env,
                check=True,
            )
            rows = list(map(json.loads, p.stdout.splitlines()))
            require(rows[0].get("configured"), "configure")
            (trace,) = map(json.loads, where.read_text().splitlines())
        finally:
            stop.set()
            t.join(timeout=2)
        require(not t.is_alive(), "worker leak")
        return dict(
            us=us, worker_delay_ms=sleep_ms, wire=seen, response=rows[1], trace=trace
        )


def main():
    from argparse import ArgumentParser

    p = ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("binaries", nargs=3, type=Path)
    args = p.parse_args()
    out = args.out
    out.mkdir()
    source = compile_and_run(out)
    config = runpy.run_path(str(TEST))
    observer = config["OBS_TTT"].with_name("obs_lofgo_no_gomoku_plastic_ctm.bin")
    raw = out / "requests.jsonl"
    labels = ["base", "tree", "charge"]
    result = dict(
        **DEV,
        fixture=source,
        source=digest(Path(__file__)),
        test=digest(TEST),
        template=digest(TEMPLATE),
        observer=digest(observer),
        builds=dict(zip(labels, map(digest, args.binaries))),
        groups={},
    )
    plans = (
        [("eight", 8000, 0)] * 12
        + [("delayed", 8000, 2)] * 2
        + [("ample", 200000, 0)] * 2
    )
    with raw.open("x") as f:
        for i, (group, us, delay) in enumerate(plans):
            for j in range(3):
                k = (i + j) % 3
                name = labels[k]
                r = wire(
                    args.binaries[k],
                    config["_make_worker"],
                    observer,
                    us,
                    delay,
                    out / f"{i}-{name}.jsonl",
                )
                f.write(json.dumps(dict(name=name, group=group, **r)) + "\n")
                f.flush()
                audit(r, group == "ample")
                row = (
                    result["groups"]
                    .setdefault(group, {})
                    .setdefault(
                        name,
                        dict(
                            n=0,
                            root_only=0,
                            stage_deadline=0,
                            server_miss=0,
                            search_miss=0,
                            late=0,
                        ),
                    )
                )
                z = r["response"]
                w = r["wire"]
                row["n"] += 1
                row["root_only"] += int(len(w) == 1)
                row["stage_deadline"] += int(
                    len(w) > 1
                    and w[1]["dl_ns"] - r["trace"]["read_ns"]
                    == (us - 1250) * 1000 - 1100000
                )
                row["server_miss"] += int(z["request_deadline_miss"])
                row["search_miss"] += int(z["deadline_miss"])
                row["late"] += z["late_dropped"]
    result["raw"] = digest(raw)
    (out / "DEADLINE.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["groups"])


if __name__ == "__main__":
    main()
