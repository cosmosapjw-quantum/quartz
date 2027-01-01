"""Non-promotable M02 replay on a busy workstation. Never opens a trial."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile

from .client_v13 import PersistentServerV13
from .dev_cost import BUDGET_NS, RESERVE_NS, compare, digest, historical

BASE = Path.home() / "quantum/research"
RUN = BASE / "quartz_v13_20261220_run"
OUT = BASE / "quartz_v13_dev_run_20261230"
BUILT = OUT / "build/release/mcts_demo"
BIN = RUN / "bins/rc-v13"
ASSETS = BASE / "quartz_v110_release_20261215_run/assets"
ARCHIVE = (
    Path("/media")
    / Path.home().name
    / "backup/quartz_v13_recovery_20261229/raw/M02_a6/raw/v13_gpu_cost.npz"
)
BINARY = "44517e397a3cd27f93f0c614133718f95b9cdcc614ba0e9cf6189695d6b1068b"
INVENTORY = "597152e221b1c26fc83e88894f3683dda7da42bcb16bcf255ec6d49cd9d9c418"
WORKER = "113e2562b226eef97c0893c084846279bb3e5c22cefa4cb31d1577c9f1b4bb0d"
GAMES = dict(
    tictactoe="tictactoe",
    othello6="othello",
    othello8="othello",
    gravity_connect4="connect4",
    hex5="hex",
    chess="chess",
    gomoku7="gomoku",
    gomoku15_omok="gomoku",
    go9_cn="go",
)
MODELS = {
    "Combo171": "fit171_p0_s1711_alloc_spread.pt",
    "Gen2-174": "fit174_gen2_s1941_mean.pt",
}
A, B = "quartz_prod", "fixed"
DEV = dict(
    scope="development_only",
    eligible_for_confirmation=False,
    eligible_for_release=False,
)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def encode(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False)


def fingerprint(obj):
    return hashlib.sha256(encode(obj).encode()).hexdigest()


def schedule(j):
    return (A, B, B, A) if j % 2 == 0 else (B, A, A, B)


def request(lane, moves, arm, seed, gpu, clock):
    require(clock in ("virtual", "wall") and (gpu or clock == "virtual"), "clock")
    req = dict(
        cmd="move",
        game=lane,
        moves=moves,
        controller_mode=arm,
        seed=seed,
        require_evaluator=gpu,
        include_visit_probs=True,
        budget_us=BUDGET_NS // 1000,
    )
    if clock == "virtual":
        req.update(
            budget_scope="search",
            virtual_clock_blocks=10,
            virtual_clock_step_ns=500_000,
        )
    else:
        req.update(
            budget_scope="request",
            budget_reserve_us=RESERVE_NS // 1000,
            hard_budget=True,
        )
    return req


def verify(req, resp, model_sha, obs_sha):
    require("error" not in resp, str(resp.get("error")))
    require(
        resp["controller_mode"] == ("fixed_v5eb" if req["controller_mode"] == B else A),
        "controller",
    )
    require(
        resp["clock"] == ("virtual" if "virtual_clock_blocks" in req else "wall")
        and resp["budget_scope"] == req["budget_scope"]
        and resp["budget_us"] == req["budget_us"],
        "clock or budget",
    )
    gpu = req["require_evaluator"]
    require(
        resp["evaluator_loaded"] is gpu
        and resp["evaluator_sha256"] == model_sha
        and resp["observer_sha256"] == obs_sha,
        "asset mismatch",
    )
    require(
        resp["blocks"] > 0
        and resp["sims_total"] > 0
        and (resp["gpu_blocks"] > 0 if gpu else resp["gpu_blocks"] == 0),
        "empty work",
    )
    probs = resp["visit_probs"]
    require(
        probs
        and all(0 <= p <= 1 for _, p in probs)
        and abs(sum(p for _, p in probs) - 1) < 1e-5
        and resp["chosen_idx"] in {i for i, _ in probs}
        and math.isfinite(resp["root_value"]),
        "invalid search output",
    )


@contextmanager
def lease():
    # Use the workstation FIFO. No unloading, process termination or service changes.
    sys.path.insert(0, str(Path.home() / "ctxc/src"))
    from ctxc.gpu_queue import GpuLock, GpuQueue

    lock = GpuLock()
    if not GpuQueue(lock).acquire(timeout=90):
        raise RuntimeError("GPU busy, use cpu or offline")
    try:
        if subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]
        ).strip():
            raise RuntimeError("another GPU task, use cpu or offline")
        yield
    finally:
        lock.release()


def load_assets():
    inv = RUN / "attempt-2/N00/inventory.json"
    require(
        digest(inv) == INVENTORY
        and digest(Path(__file__).with_name("worker_v13.py")) == WORKER,
        "unexpected inventory or worker",
    )
    inventory = json.loads(inv.read_text())
    for kind, names in (
        ("models", MODELS.values()),
        ("observers", {f"obs_lofgo_no_{f}_plastic_ctm.bin" for f in GAMES.values()}),
    ):
        for name in names:
            require(digest(ASSETS / kind / name) == inventory[kind][name], name)
    return inventory


def play(out, stream, model, idx, lane, li, binary, shared=None, inv=None):
    gpu = shared is not None
    paths = [out / f"{model}-{lane}-{i}.blocks" for i in range(2)]
    envs = [
        {"QUARTZ173_PROD": "1", "Q170_CACHE_FAST": "1", "QUARTZ_V12_BLOCK_LOG": str(p)}
        for p in paths
    ]
    rows = []
    with ExitStack() as stack:
        if gpu:
            from .arena_adapter import PairedArenaSession

            obs = f"obs_lofgo_no_{GAMES[lane]}_plastic_ctm.bin"
            model_sha = inv["models"][MODELS[model]]
            obs_sha = inv["observers"][obs]
            session = PairedArenaSession(
                lane=lane,
                rc_bin=binary,
                ref_bin=binary,
                ref_protocol="v13",
                rc_env=envs[0],
                ref_env=envs[1],
                warmup_requests=0,
                ckpt_path=ASSETS / "models" / MODELS[model],
                obs_path=ASSETS / "observers" / obs,
                shared_model=shared,
            )
            stack.callback(session.close)
            servers = (session.rc_srv, session.ref_srv)
        else:
            model_sha = obs_sha = None
            servers = []
            for env in envs:
                s = PersistentServerV13(binary, env=env)
                stack.callback(s.close)
                servers.append(s)

        opening_seed = 2026122000 + 100 * idx + li
        # The baseline generates the same M02 inputs even if the tested sampler changes.
        sampler = servers[0]
        if binary != BIN:
            sampler = PersistentServerV13(
                BIN, env={"QUARTZ173_PROD": "1", "Q170_CACHE_FAST": "1"}
            )
            stack.callback(sampler.close)
        ops = sampler.send(
            dict(cmd="sample_openings", lane=lane, n_pairs=4, seed=opening_seed)
        )["response"]["openings"]
        require(len(ops) == 4, "incomplete M02 input")
        for s in servers:
            for w in range(4):
                warm = request(lane, [], A, 9900 + w, gpu, "virtual")
                warm["virtual_clock_blocks"] = 8
                require(
                    s.send(dict(cmd="configure_prod", clear_cache=True))["response"][
                        "configured"
                    ],
                    "warm reset",
                )
                verify(
                    warm, s.send(warm, timeout_ms=5000)["response"], model_sha, obs_sha
                )
        counters = [4, 4]
        for clock in ("virtual", "wall") if gpu else ("virtual",):
            for j, op in enumerate(ops):
                for slot, arm in enumerate(schedule(j)):
                    server = slot % 2
                    s = servers[server]
                    require(
                        s.send(dict(cmd="configure_prod", clear_cache=True))[
                            "response"
                        ]["configured"],
                        "cache reset",
                    )
                    req = request(lane, op["moves"], arm, 2026122050 + j, gpu, clock)
                    mv = s.send(req, timeout_ms=5000)
                    resp = mv["response"]
                    row = dict(
                        **DEV,
                        model=model,
                        lane=lane,
                        clock=clock,
                        j=j,
                        slot=slot,
                        opening_seed=opening_seed,
                        arm=arm,
                        server=server,
                        line=counters[server],
                        request=req,
                        response=resp,
                        rtt_ns=mv["rtt_ns"],
                    )
                    stream.write(encode(row) + "\n")
                    stream.flush()
                    verify(req, resp, model_sha, obs_sha)
                    counters[server] += 1
                    rows.append(row)
    if gpu and model == "Gen2-174":
        lines = [
            [json.loads(line) for line in p.read_text().splitlines()] for p in paths
        ]
        require(list(map(len, lines)) == counters, "block trace alignment")
        for row in rows:
            if row["arm"] == A and row["clock"] == "virtual" and row["slot"] < 2:
                blocks = lines[row["server"]][row["line"]]
                require(len(blocks) == row["response"]["blocks"], "wrong block count")
                row["costs"] = [b["cost_ns"] for b in blocks[:8]]
    return rows


def verify_semantics(req, resp, legal):
    ids = [i for i, _ in resp["visit_probs"]]
    chosen = resp["chosen_idx"]
    require(
        all(type(i) is int and i in legal for i in ids)
        and len(ids) == len(set(ids))
        and type(chosen) is int
        and chosen in ids
        and legal[chosen][0] == resp["move"],
        "duplicate, illegal or incorrectly encoded action",
    )
    if req["budget_scope"] == "request":
        require(
            req.get("hard_budget") is True
            and resp.get("budget_reserve_us")
            == req["budget_reserve_us"]
            == RESERVE_NS // 1000
            and 0
            <= resp["search_budget_us"]
            <= req["budget_us"] - req["budget_reserve_us"],
            "request reserve or budget mismatch",
        )


def audit_positions(rows):
    # Independently query the frozen rule implementation, outside timed requests.
    rules = PersistentServerV13(BIN, env={"QUARTZ_V12_RULES_PROBE": "1"})
    cache = {}
    try:
        for r in rows:
            req = r["request"]
            key = (req["game"], encode(req["moves"]))
            if key not in cache:
                probe = dict(
                    cmd="move",
                    game=req["game"],
                    moves=req["moves"],
                    diagnostic_legal_only=True,
                )
                legal = rules.send(probe)["response"]
                require(legal["lane"] == r["lane"], "rule lane mismatch")
                cache[key] = dict(legal["actions"])
            verify_semantics(req, r["response"], cache[key])
    finally:
        rules.close()
    return len(cache)


def decision(r):
    return fingerprint(
        [
            r["response"][k]
            for k in ("chosen_idx", "visit_probs", "root_value", "blocks", "sims_total")
        ]
    )


def contrast(group):
    require(
        len(group) == 4 and [r["slot"] for r in group] == list(range(4)),
        "incomplete quartet",
    )
    require(
        tuple(r["arm"] for r in group) == schedule(group[0]["j"]), "unbalanced quartet"
    )
    require(
        len(
            {
                (
                    r["model"],
                    r["lane"],
                    r["clock"],
                    r["j"],
                    r["request"]["seed"],
                    fingerprint(r["request"]["moves"]),
                )
                for r in group
            }
        )
        == 1,
        "unpaired inputs",
    )
    return sum(r["rtt_ns"] * (1 if r["arm"] == A else -1) for r in group) / 2


def summarize(rows):
    require(rows and len(rows) % 4 == 0, "partial replay")
    deltas, mismatches, changed, same_sims = [], 0, 0, 0
    for i in range(0, len(rows), 4):
        group = rows[i : i + 4]
        deltas.append(contrast(group))
        if group[0]["clock"] == "virtual":
            mismatches += sum(
                decision(group[k]) != decision(group[3 - k]) for k in (0, 1)
            )
            changed += (
                group[0]["response"]["chosen_idx"] != group[1]["response"]["chosen_idx"]
            )
            same_sims += (
                group[0]["response"]["sims_total"] == group[1]["response"]["sims_total"]
            )
    result = dict(requests=len(rows), quartets=len(deltas))
    if rows[0]["clock"] == "virtual":
        return dict(
            **result,
            repeat_pairs=2 * len(deltas),
            repeat_mismatches=mismatches,
            changed_choices=changed,
            equal_sims_quartets=same_sims,
            off_quota=sum(r["response"]["blocks"] != 10 for r in rows),
        )
    result["median_delta_ns"] = median(deltas)
    for arm in (A, B):
        rtts = sorted(r["rtt_ns"] for r in rows if r["arm"] == arm)
        result[arm] = dict(
            n=len(rtts),
            p95_ns=rtts[(19 * len(rtts) - 1) // 20],
            above_8ms=sum(x > BUDGET_NS for x in rtts),
            above_100ms=sum(x > 100_000_000 for x in rtts),
        )
    return result


def execute(mode, out, result, binary):
    if mode == "ambient":
        from .g01_joint_p8 import check_low_load_idle

        result["ambient"] = check_low_load_idle(60.0)
        print(
            encode(
                {
                    k: v
                    for k, v in result["ambient"].items()
                    if not k.endswith("samples")
                }
            )
        )
        return
    if mode == "offline" or (mode == "gpu" and ARCHIVE.exists()):
        result["cost"] = historical(ARCHIVE)
        if mode == "offline":
            return
    require(digest(BIN) == BINARY, "unexpected rc-v13")
    require(
        binary in (BIN, BUILT) and binary.resolve() == binary, "unexpected executable"
    )
    result.update(
        binary_sha256=digest(binary),
        input_sampler_sha256=BINARY,
        build="rc" if binary == BIN else "local",
        lanes={},
    )
    rows = []
    raw = out / "pairs.jsonl"
    with ExitStack() as stack:
        stream = stack.enter_context(raw.open("x"))
        inv = None
        if mode == "gpu":
            stack.enter_context(lease())
            inv = load_assets()
            from .worker_v13 import load_checkpoint_file
            import torch

            require(torch.cuda.is_available(), "CUDA required")
            result.update(
                gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__),
                inventory_sha256=INVENTORY,
                worker_sha256=WORKER,
            )
        for idx, model in enumerate(MODELS if inv else ("cpu",)):
            shared = (
                load_checkpoint_file(ASSETS / "models" / MODELS[model]) if inv else None
            )
            for li, lane in enumerate(GAMES):
                current = play(out, stream, model, idx, lane, li, binary, shared, inv)
                rows.extend(current)
                result["lanes"][model + "/" + lane] = {
                    clock: summarize([r for r in current if r["clock"] == clock])
                    for clock in (("virtual", "wall") if inv else ("virtual",))
                }
                print(model, lane, len(current), flush=True)
            del shared
    result["distinct_lane_histories"] = audit_positions(rows)
    require(
        digest(binary) == result["binary_sha256"] and digest(BIN) == BINARY,
        "binary changed during replay",
    )
    result["pairs_sha256"] = digest(raw)
    result["virtual_inputs_sha256"] = fingerprint(
        [(r["model"], r["lane"], r["request"]) for r in rows if r["clock"] == "virtual"]
    )
    result["virtual_decisions_sha256"] = fingerprint(
        [decision(r) for r in rows if r["clock"] == "virtual"]
    )
    result["blocks_sha256"] = fingerprint(
        {p.name: digest(p) for p in sorted(out.glob("*.blocks"))}
    )
    result["virtual"] = summarize([r for r in rows if r["clock"] == "virtual"])
    if inv:
        result["wall"] = summarize([r for r in rows if r["clock"] == "wall"])
        costs = [r["costs"] for r in rows if "costs" in r]
        require(len(costs) == 36, "partial shadow")
        if "cost" in result:
            result["cost"]["replayed_gen2"] = compare(
                costs, result["cost"]["margin_ns"]
            )
        else:
            result["cost"] = {"status": "ARCHIVE_UNAVAILABLE"}
    require(
        result["virtual"]["repeat_mismatches"] == result["virtual"]["off_quota"] == 0,
        "virtual replay diverged",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["ambient", "cpu", "offline", "gpu"])
    parser.add_argument(
        "--built", action="store_true", help="test isolated build instead of frozen RC"
    )
    args = parser.parse_args()
    if args.built and args.mode not in ("cpu", "gpu"):
        parser.error("--built needs cpu or gpu")
    require(
        OUT.resolve() == OUT and not OUT.is_relative_to(RUN),
        "dev output must be isolated",
    )
    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=OUT, prefix=f"dev-{args.mode}-"))
    print(out, flush=True)
    result = dict(
        **DEV,
        mode=args.mode,
        status="INCOMPLETE",
        source_sha256={
            p.name: digest(p)
            for p in [Path(__file__), Path(__file__).with_name("dev_cost.py")]
        },
    )
    try:
        execute(args.mode, out, result, BUILT if args.built else BIN)
        result["status"] = "DIAGNOSTIC_ONLY"
    except BaseException as exc:
        result["failure"] = type(exc).__name__
        raise
    finally:
        (out / "dev_summary.json").write_text(encode(result) + "\n")
        print(
            encode({k: v for k, v in result.items() if k not in ("lanes", "ambient")}),
            flush=True,
        )
    if args.mode == "ambient" and not result["ambient"]["ok"]:
        return 75
    return 0


if __name__ == "__main__":
    sys.exit(main())
