"""Small diagnostic pairs only. Run with python -m tools.release.gpu_ab_v12."""

import argparse
import json
import os
import signal
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

from tools.release.v12_evidence import compare, configured, require, validate


def exchange(server, query):
    def expired(*_):
        raise TimeoutError("server response timeout")

    old = signal.signal(signal.SIGALRM, expired)
    signal.alarm(30)
    try:
        return server.send(query)
    except TimeoutError:
        server.proc.kill()
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def run(args):
    os.environ["QUARTZ174_BIN"] = str(args.ref)
    import torch
    from tools.quartz174 import parity as p

    net, sha, key = p.load_checkpoint_file(args.checkpoint)
    require(sha == p.digest(args.checkpoint), "model identity")
    env = dict(Q170_CACHE_FAST="1", QUARTZ174_REQUIRE_EVALUATOR="1", QUARTZ173_PROD="1")
    bins = {"ref": args.ref, "cand": args.cand}
    hashes = {name: p.digest(path) for name, path in bins.items()}
    require(not os.environ.get("QUARTZ_V12_BLOCK_LOG"), "use --blocks instead")
    probe_sha = p.digest(args.probe)
    with (
        args.out.open("x", buffering=1) as trace,
        torch.inference_mode(),
        ExitStack() as outer,
    ):
        probe = p.PersistentServer174(args.probe, env={"QUARTZ_V12_RULES_PROBE": "1"})
        outer.callback(probe.close)
        for idx, lane in enumerate(p.ALL_LANES):
            obs = args.observers / f"obs_lofgo_no_{p.FAMILY[lane]}_plastic_ctm.bin"
            obs_sha = p.digest(obs)
            worker = p.make_worker173(
                net, lane, p.held(lane)[0], batch_tiers=p.DEFAULT_BATCH_TIERS_173
            )
            with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
                sock = str(Path(temp) / "ab.sock")
                gpu = p.SocketGpuServer174(
                    worker, sock, key, sha, bin_in=True, bin_out=True, vectorized=True
                )
                stack.callback(gpu.close)
                servers = {}
                for side, binary in bins.items():
                    settings = env.copy()
                    if args.blocks and side == "cand":
                        settings["QUARTZ_V12_BLOCK_LOG"] = str(
                            args.out.with_suffix(f".{lane}.blocks")
                        )
                    server = p.PersistentServer174(binary, env=settings)
                    stack.callback(server.close)
                    servers[side] = server
                    cfg, _ = exchange(
                        server,
                        dict(
                            cmd="configure_prod",
                            lane=lane,
                            gpu_spec="bin_io_fast_unix:" + sock,
                            evaluator_path=str(args.checkpoint),
                            observer_path=str(obs),
                            require_evaluator=True,
                            clear_cache=True,
                        ),
                    )
                    configured(cfg, sha)
                    require(
                        cfg["observer_sha256"] == obs_sha
                        and cfg["weights_digest"] == key,
                        "weights",
                    )
                ops, _ = exchange(
                    servers["ref"],
                    dict(
                        cmd="sample_openings",
                        lane=lane,
                        n_pairs=1,
                        seed=2026121850 + idx,
                    ),
                )
                (op,) = ops["openings"]
                base = dict(
                    cmd="move",
                    game=p.GAME_NAME_FOR_SERVER[lane],
                    moves=op["moves"],
                    controller_mode="quartz_prod",
                    seed=2026121870 + idx,
                )
                mask, _ = exchange(probe, dict(base, diagnostic_legal_only=True))
                legal = dict(mask["actions"])
                require(legal and len(legal) == len(mask["actions"]), "ambiguous mask")
                for rep, mode in enumerate(
                    ("warmup", "virtual", "search", "request", "control", "virtual")
                ):
                    virtual = mode in ("virtual", "control")
                    scope = "request" if mode == "request" else "search"
                    query = (
                        dict(
                            base,
                            virtual_clock_blocks=16,
                            virtual_clock_step_ns=500000,
                            include_visit_probs=mode == "virtual",
                        )
                        if virtual
                        else dict(
                            base, hard_budget=True, budget_us=8000, budget_scope=scope
                        )
                    )
                    pair = f"{lane}-{rep}"
                    order = ("ref", "cand") if (idx + rep) % 2 == 0 else ("cand", "ref")
                    replies = {}
                    for side in order:
                        server = servers[side]
                        row = dict(
                            pair=pair,
                            lane=lane,
                            side=side,
                            order=order,
                            mode=mode,
                            block_log=(
                                f"{args.out.stem}.{lane}.blocks"
                                if args.blocks and side == "cand"
                                else None
                            ),
                            block_index=rep,
                            opening=op,
                            ply=len(op["moves"]),
                            color=op["next_player"],
                            checkpoint=sha,
                            observer=obs_sha,
                            binary=hashes[side],
                            rules=probe_sha,
                            legal=list(legal.items()),
                            request=query,
                            load=os.getloadavg(),
                            utc_ns=time.time_ns(),
                            block_trace=None,
                            unavailable="v1.1 API lacks per-block queue, transfer and prediction data",
                        )
                        try:
                            clear, _ = exchange(
                                server, dict(cmd="configure_prod", clear_cache=True)
                            )
                            require(
                                clear.get("configured") is True
                                and clear.get("observer_sha256") == obs_sha
                                and "error" not in clear,
                                "cache reset",
                            )
                            response, dt = exchange(server, query)
                            replies[side] = response
                            row.update(
                                response=response,
                                client_rtt_ns=round(dt * 1e6),
                                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                            )
                            if mode != "control":
                                validate(
                                    response,
                                    sha,
                                    legal,
                                    "virtual" if virtual else "wall",
                                    scope,
                                )
                            require(
                                response["observer_sha256"] == obs_sha
                                and response["weights_digest"] == key,
                                "evaluator changed",
                            )
                            require(
                                legal[response["chosen_idx"]]
                                == [response["move"], response["move_str"]],
                                "move encoding",
                            )
                        except Exception as exc:
                            row.update(
                                failure=type(exc).__name__,
                                reason=str(exc),
                                exceeded=True,
                            )
                            raise
                        finally:
                            print(json.dumps(row, allow_nan=False), file=trace)
                    if mode == "virtual":
                        compare(
                            [pair],
                            [(pair, replies["ref"])],
                            [(pair, replies["cand"])],
                            sha,
                            {pair: legal},
                        )
            print(lane, "complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("out", "ref", "cand", "probe", "checkpoint", "observers"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--blocks",
        action="store_true",
        help="candidate must support QUARTZ_V12_BLOCK_LOG",
    )
    args = parser.parse_args()
    run(args)
    if args.blocks:
        rows = [json.loads(line) for line in args.out.read_text().splitlines()]
        for r in rows:
            if r["side"] != "cand":
                continue
            blocks = (args.out.parent / r["block_log"]).read_text().splitlines()
            require(len(blocks) == 6, "block stream length")
            sample = json.loads(blocks[r["block_index"]])
            require(len(sample) == r["response"]["blocks"], "block count")
            require(all(b["cost_ns"] > 0 for b in sample), "unmeasured block")
