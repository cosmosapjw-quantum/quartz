#!/usr/bin/env python3
"""Origin160 experiment driver: extra trajectory rows and calibration references.

Phases (each a separately costed command):
  prepare  freeze ENGINE_PLAN160.json (producers, Origin160 executable, switches, protocol)
  gen2     per lane: 2,048 additional trajectory rows (target F), new game seeds, labelled by
           the 512-iteration fresh teacher of the frozen hidden-32 model; every Origin159 row
           (test, calibration, train, train_off) is excluded by exact x256 float32 bytes
  refcal   per lane: 2,048-iteration named references for calibration roots 0-127
All searches use mcts_demo160 with the transposed kernel and package V (value-identical,
checked in C02). Origin159 files are read, never written.
"""

import argparse
import concurrent.futures
import gzip
import json
import multiprocessing
import random
import struct
import sys
import time
import traceback

import numpy as np

import engine160 as E

D, RUN, L, R0 = E.D, E.RUN, E.L, E.R0
OUT = RUN / "learning160"
PLAN = D / "ENGINE_PLAN160.json"
PROTOCOL = dict(
    teacher_iterations=512,
    move_iterations=32,
    reference_iterations=2048,
    rows=dict(train2=2048),
    max_games=dict(train2=12000),
    record_target_per_game=dict(train2=8),
    game_ply_limit=160,
    opening_random_modulus=5,
    temperature_plies=12,
    epsilon=0.1,
    refcal_roots=128,
    kernel="transposed",
    switches={"QUARTZ160_V": "1"},
    teacher_model="frozen hidden-32 per lane",
    alias_rule="exact x256 float32 bytes against every Origin159 row and earlier train2 rows",
)


def plan():
    return E.read(PLAN)


def bind():
    E.protocol_log("lifetime")
    return E.bind_binary(
        E.BINARY160,
        plan()["binary"]["sha256"],
        kernel=PROTOCOL["kernel"],
        extra_env=PROTOCOL["switches"],
    )


def ply_limit(lane):
    if E.family(lane) == "go":
        n = int(lane[2:].split("_")[0])
        cap = 3 * n * n + 64
    else:
        cap = {
            "tictactoe": 9,
            "gravity_connect4": 42,
            "hex5": 25,
            "chess": 240,
            "chess960": 240,
        }.get(lane, 225)
    return min(cap, PROTOCOL["game_ply_limit"])


def feature_key(state):
    return struct.pack("<256f", *state["x256"])


def producer_identities():
    return {name: E.sha(D / name) for name in ("research160.py", "engine160.py")}


def prepare():
    if PLAN.exists():
        raise FileExistsError("ENGINE_PLAN160.json is already frozen")
    value = dict(
        schema="origin160_engine_plan/v1",
        protocol=PROTOCOL,
        producers=producer_identities(),
        binary=dict(path=str(E.BINARY160), sha256=E.sha(E.BINARY160)),
        binary159=dict(path=str(E.BINARY159), sha256=E.BINARY159_SHA),
        identity_receipt_sha256=E.sha(RUN / "identity160/IDENTITY160.json"),
        lanes=E.lanes(),
        families=list(E.FAMILIES),
        frozen_models={
            lane: E.model_identity(E.frozen_model(lane)) for lane in E.lanes()
        },
    )
    E.write(PLAN, value)
    print("ENGINE_PLAN160_FROZEN", E.sha(PLAN), flush=True)
    return value


def guard():
    value = plan()
    if (
        value["producers"] != producer_identities()
        or E.sha(E.BINARY160) != value["binary"]["sha256"]
    ):
        raise ValueError("engine160 producer/binary changed after freeze")
    return value


def make_row(lane, split, game, ply, state, search, kind):
    target = L.teacher_target(state, search)
    scores = search["root_action_scores"]
    evaluation = search["root_evaluation"]
    raw = {entry["move_id"]: entry["prob"] for entry in evaluation["policy"]}
    legal = state["legal"]
    if [(s["move_id"], s["policy_idx"]) for s in scores] != [
        (m["move_id"], m["policy_idx"]) for m in legal
    ]:
        raise ValueError("root action score order differs from legal order")
    return dict(
        id=f"origin160:{lane}:{split}:{game}:{ply}:{kind}",
        lane=lane,
        split=split,
        game=game,
        ply=ply,
        kind=kind,
        parent=None,
        history=list(state["history"]),
        current_player=state["current_player"],
        x=target["x"],
        legal=target["legal"],
        move_ids=[m["move_id"] for m in legal],
        policy=target["policy"],
        value=target["value"],
        visits=[s["visits"] for s in scores],
        q=[s["q"] for s in scores],
        raw_policy=[raw[m["move_id"]] for m in legal],
        raw_value=evaluation["value"],
        iterations=search["iterations"],
        evaluator_calls=search["evaluator_calls"],
        cpu_ns=search["cpu_used_at_stop_ns"],
    )


def save_rows(directory, name, rows):
    """Aligned arrays (npz) plus an identity sidecar; ragged legal lists are padded with -1/NaN."""
    directory.mkdir(parents=True, exist_ok=True)
    n = len(rows)
    width = max((len(r["legal"]) for r in rows), default=1)
    x = np.zeros((n, 256), dtype="<f4")
    legal = np.full((n, width), -1, dtype="<i4")
    move = np.full((n, width), -1, dtype="<i8")
    policy = np.zeros((n, width), dtype="<f4")
    raw_policy = np.zeros((n, width), dtype="<f4")
    q = np.full((n, width), np.nan, dtype="<f4")
    visits = np.zeros((n, width), dtype="<i4")
    value = np.zeros(n, dtype="<f4")
    raw_value = np.zeros(n, dtype="<f4")
    for i, r in enumerate(rows):
        k = len(r["legal"])
        x[i] = np.asarray(r["x"], dtype="<f8").astype("<f4")
        legal[i, :k] = r["legal"]
        move[i, :k] = r["move_ids"]
        policy[i, :k] = r["policy"]
        raw_policy[i, :k] = r["raw_policy"]
        q[i, :k] = [np.nan if v is None else v for v in r["q"]]
        visits[i, :k] = r["visits"]
        value[i] = r["value"]
        raw_value[i] = r["raw_value"]
    np.savez_compressed(
        directory / (name + ".npz"),
        x=x,
        legal=legal,
        move=move,
        policy=policy,
        raw_policy=raw_policy,
        q=q,
        visits=visits,
        value=value,
        raw_value=raw_value,
    )
    sidecar = [
        dict(
            id=r["id"],
            game=r["game"],
            ply=r["ply"],
            kind=r["kind"],
            parent=r["parent"],
            history=r["history"],
            current_player=r["current_player"],
            iterations=r["iterations"],
            evaluator_calls=r["evaluator_calls"],
            cpu_ns=r["cpu_ns"],
        )
        for r in rows
    ]
    with gzip.open(directory / (name + ".rows.json.gz"), "wt") as stream:
        json.dump(sidecar, stream)
    return dict(
        rows=n,
        legal_width=width,
        npz_sha256=E.sha(directory / (name + ".npz")),
        sidecar_sha256=E.sha(directory / (name + ".rows.json.gz")),
    )


def load_rows159(lane, name):
    directory = E.OUT159 / "data" / lane
    with gzip.open(directory / (name + ".rows.json.gz"), "rt") as stream:
        sidecar = json.load(stream)
    return np.load(directory / (name + ".npz")), sidecar


def excluded_keys(lane):
    keys = set()
    for name in ("test", "calibration", "train", "train_off"):
        x = np.load(E.OUT159 / "data" / lane / (name + ".npz"))["x"].astype("<f4")
        keys.update(row.tobytes() for row in x)
    return keys


def sample_move(rng, search, legal):
    weights = [entry["visits"] for entry in search["policy"]]
    total = sum(weights)
    if total <= 0:
        return search["chosen"]["move_id"]
    pick = rng.random() * total
    for entry, weight in zip(search["policy"], weights):
        pick -= weight
        if pick < 0:
            return entry["move_id"]
    return search["policy"][-1]["move_id"]


def record_train2(lane, native, seen):
    P = PROTOCOL
    split, want = "train2", P["rows"]["train2"]
    model = E.frozen_model(lane)
    cap = ply_limit(lane)
    p_record = min(1.0, P["record_target_per_game"][split] / cap)
    rows = []
    stats = dict(games=0, alias=0, terminal_games=0, capped_games=0)
    while len(rows) < want and stats["games"] < P["max_games"][split]:
        game = stats["games"]
        rng = random.Random(E.seed("gen", lane, split, game))
        state = native.open(lane, features=False)
        opening = game % P["opening_random_modulus"]
        ended = False
        for ply in range(cap):
            if state["terminal"]:
                ended = True
                break
            legal = state["legal"]
            if ply < opening:
                move = legal[rng.randrange(len(legal))]["move_id"]
            else:
                wants_record = rng.random() < p_record
                explore = rng.random()
                move_search = native.fixed(
                    model, P["move_iterations"], E.seed("move", lane, split, game, ply)
                )
                if wants_record and len(rows) < want:
                    full = native.inspect(features=True)
                    key = feature_key(full)
                    if key in seen:
                        stats["alias"] += 1
                    else:
                        teacher = native.fixed(
                            model,
                            P["teacher_iterations"],
                            E.seed("teacher", lane, split, game, ply),
                            scores=True,
                        )
                        rows.append(
                            make_row(lane, split, game, ply, full, teacher, "on")
                        )
                        seen.add(key)
                if explore < P["epsilon"]:
                    move = legal[rng.randrange(len(legal))]["move_id"]
                elif ply < P["temperature_plies"]:
                    move = sample_move(rng, move_search, legal)
                else:
                    move = move_search["chosen"]["move_id"]
            state = native.step(move, features=False)
            native.forget()
        stats["games"] += 1
        stats["terminal_games" if (ended or state["terminal"]) else "capped_games"] += 1
    return rows, stats


def gen2_lane(lane):
    guard()
    bind()
    final = OUT / "data" / lane
    if (final / "GEN160.json").exists():
        return dict(lane=lane, reused=True)
    work = OUT / "data" / ("pending_" + lane)
    if work.exists():
        raise FileExistsError("unfinished generation prefix retained: " + str(work))
    cpu0, wall0 = time.process_time_ns(), time.perf_counter_ns()
    native = E.Native(work / "logs" / "main.jsonl")
    receipt = dict(
        schema="origin160_generated_lane/v1",
        lane=lane,
        family=E.family(lane),
        plan_sha256=E.sha(PLAN),
    )
    try:
        seen = excluded_keys(lane)
        receipt["excluded_origin159_keys"] = len(seen)
        rows, stats = record_train2(lane, native, seen)
        receipt["train2"] = dict(save_rows(work, "train2", rows), stats=stats)
    except BaseException as error:
        receipt.update(
            status="failed", error=repr(error), traceback=traceback.format_exc()
        )
        E.write(work / "GEN160_FAILED.json", receipt)
        raise
    finally:
        life = native.close()
    receipt.update(
        status="completed",
        native_process=life,
        allin_cpu_ns=time.process_time_ns() - cpu0 + life["cpu_ns"],
        wall_ns=time.perf_counter_ns() - wall0,
    )
    E.write(work / "GEN160.json", receipt)
    work.rename(final)
    print("GEN160", lane, receipt["train2"]["rows"], flush=True)
    return dict(lane=lane, rows=receipt["train2"]["rows"])


def refcal_lane(lane):
    guard()
    bind()
    final = OUT / "reference_cal" / (lane + ".json.gz")
    if final.exists():
        return dict(lane=lane, reused=True)
    arrays, sidecar = load_rows159(lane, "calibration")
    count = PROTOCOL["refcal_roots"]
    model = E.frozen_model(lane)
    native = E.Native(OUT / "logs" / "refcal" / (lane + ".jsonl"))
    cpu0, wall0 = time.process_time_ns(), time.perf_counter_ns()
    records = []
    try:
        for index, row in enumerate(sidecar[:count]):
            state = native.open(lane, row["history"], features=True)
            if not np.array_equal(
                np.asarray(state["x256"], dtype="<f8").astype("<f4"), arrays["x"][index]
            ):
                raise ValueError("calibration root features changed")
            result = native.fixed(
                model,
                PROTOCOL["reference_iterations"],
                E.seed("reference", lane, row["id"]),
                scores=True,
            )
            proxy = R0.reference_proxy(native.state, result)
            records.append(
                dict(
                    id=row["id"],
                    proxy=proxy,
                    root_value=result["root_value"],
                    chosen=result["chosen"],
                    iterations=result["iterations"],
                    evaluator_calls=result["evaluator_calls"],
                    cpu_ns=result["cpu_used_at_stop_ns"],
                )
            )
            native.forget()
    finally:
        life = native.close()
    value = dict(
        schema="origin160_calibration_reference/v1",
        lane=lane,
        plan_sha256=E.sha(PLAN),
        records=records,
        reference_iterations=PROTOCOL["reference_iterations"],
        native_process=life,
        allin_cpu_ns=time.process_time_ns() - cpu0 + life["cpu_ns"],
        wall_ns=time.perf_counter_ns() - wall0,
    )
    final.parent.mkdir(parents=True, exist_ok=True)
    temporary = final.with_name("pending_" + final.name)
    with gzip.open(temporary, "wt") as stream:
        json.dump(value, stream)
    temporary.rename(final)
    print("REFCAL160", lane, len(records), flush=True)
    return dict(lane=lane, records=len(records))


def run_jobs(function, items, workers):
    if workers == 1:
        return [function(item) for item in items]
    context = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, mp_context=context
    ) as pool:
        return list(pool.map(function, items))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "gen2", "refcal"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--lane", action="append")
    args = parser.parse_args()
    selected = args.lane or E.lanes()
    order = sorted(
        selected, key=lambda lane: -{"go": 3, "gomoku": 2}.get(E.family(lane), 1)
    )
    jobs = dict(gen2=gen2_lane, refcal=refcal_lane)
    if args.command == "prepare":
        value, cost = E.invocation_cost(prepare)
    else:
        value, cost = E.invocation_cost(
            lambda: run_jobs(jobs[args.command], order, args.workers)
        )
    stamp = time.strftime("%Y%m%dT%H%M%S")
    E.write(
        RUN / "cost160" / f"{args.command}-{stamp}.json",
        dict(
            schema="origin160_command_cost/v1",
            command=args.command,
            argv=sys.argv[1:],
            workers=args.workers,
            lanes=order,
            cost=cost,
            result=value if args.command != "prepare" else "plan frozen",
        ),
    )
    print("COMMAND160", args.command, json.dumps(cost), flush=True)


if __name__ == "__main__":
    main()
