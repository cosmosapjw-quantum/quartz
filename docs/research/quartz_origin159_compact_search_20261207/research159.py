#!/usr/bin/env python3
"""Origin159 experiment driver: search-labelled datasets and references.

Phases (each a separately costed command):
  prepare   freeze ENGINE_PLAN159.json (producer, binary, model identities, protocol)
  gen       per lane: play openings, then test / calibration / train rows labelled by a
            fresh fixed-iteration teacher search of the frozen hidden-32 evaluator;
            every train row also gets one off-trajectory sibling row
  ref       per lane: high-budget named reference (root action scores) for test rows
  mteach    per lane: low-budget fresh/memory teacher pair (64 paid evaluations; memory
            arm after two paid warm-ups) for train-on rows
All searches use the Origin159 executable with the value-identical transposed kernel.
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
from pathlib import Path

import numpy as np

import engine159 as E

D, RUN, L, R0 = E.D, E.RUN, E.L, E.R0
OUT = RUN / "learning159"
PLAN = D / "ENGINE_PLAN159.json"
PROTOCOL = dict(
    teacher_iterations=512,
    move_iterations=32,
    reference_iterations=2048,
    rows=dict(play=32, test=256, calibration=256, train=2048),
    max_games=dict(test=3000, calibration=3000, train=12000),
    record_target_per_game=dict(test=4, calibration=4, train=8),
    game_ply_limit=160,
    opening_random_modulus=5,
    temperature_plies=12,
    epsilon=0.1,
    off_depths=[1, 2],
    memory_warmups=2,
    pair_evaluations=64,
    kernel="transposed",
    teacher_model="frozen hidden-32 per lane",
    alias_rule="exact x256 float32 bytes; test also excludes every Origin158 panel root",
)


def plan():
    return E.read(PLAN)


def bind():
    E.protocol_log("lifetime")
    return E.bind_binary(
        E.BINARY159, plan()["binary"]["sha256"], kernel=PROTOCOL["kernel"]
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
    names = ("research159.py", "engine159.py")
    return {name: E.sha(D / name) for name in names}


def prepare():
    if PLAN.exists():
        raise FileExistsError("ENGINE_PLAN159.json is already frozen")
    value = dict(
        schema="origin159_engine_plan/v1",
        protocol=PROTOCOL,
        producers=producer_identities(),
        binary=dict(path=str(E.BINARY159), sha256=E.sha(E.BINARY159)),
        binary157=dict(path=str(E.BINARY157), sha256=E.BINARY157_SHA),
        kernel_identity_receipt=E.sha(RUN / "kernel_check159/KERNEL_IDENTITY159.json"),
        lanes=E.lanes(),
        families=list(E.FAMILIES),
        frozen_models={
            lane: E.model_identity(E.frozen_model(lane)) for lane in E.lanes()
        },
        panel158_sha256=E.sha(E.RUN158 / "learning158/PANEL158.json"),
    )
    E.write(PLAN, value)
    print("ENGINE_PLAN159_FROZEN", E.sha(PLAN), flush=True)
    return value


def guard():
    value = plan()
    if (
        value["producers"] != producer_identities()
        or E.sha(E.BINARY159) != value["binary"]["sha256"]
    ):
        raise ValueError("engine159 producer/binary changed after freeze")
    return value


def make_row(lane, split, game, ply, state, search, kind, parent=None):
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
        id=f"origin159:{lane}:{split}:{game}:{ply}:{kind}",
        lane=lane,
        split=split,
        game=game,
        ply=ply,
        kind=kind,
        parent=parent,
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


def save_rows(directory, name, rows, extra=None):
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
    arrays = dict(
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
    if extra:
        arrays.update(extra)
    np.savez_compressed(directory / (name + ".npz"), **arrays)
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


def load_rows(lane, name):
    directory = OUT / "data" / lane
    with gzip.open(directory / (name + ".rows.json.gz"), "rt") as stream:
        sidecar = json.load(stream)
    return np.load(directory / (name + ".npz")), sidecar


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


def record_split(lane, split, want, excluded, natives, off):
    P = PROTOCOL
    model = E.frozen_model(lane)
    native, side = natives
    cap = ply_limit(lane)
    p_record = min(1.0, P["record_target_per_game"][split] / cap)
    rows, off_rows = [], []
    seen = set(excluded)
    stats = dict(
        games=0, alias=0, off_alias=0, off_terminal=0, terminal_games=0, capped_games=0
    )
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
                    full = native.inspect(
                        features=True
                    )  # features only where a row may be recorded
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
                        row = make_row(lane, split, game, ply, full, teacher, "on")
                        rows.append(row)
                        seen.add(key)
                        if off:
                            depth = P["off_depths"][rng.randrange(len(P["off_depths"]))]
                            other = side.open(lane, full["history"], features=False)
                            for _ in range(depth):
                                if other["terminal"]:
                                    break
                                options = other["legal"]
                                other = side.step(
                                    options[rng.randrange(len(options))]["move_id"],
                                    features=False,
                                )
                            if other["terminal"]:
                                stats["off_terminal"] += 1
                            else:
                                other = side.inspect(features=True)
                                if feature_key(other) in seen:
                                    stats["off_alias"] += 1
                                else:
                                    labelled = side.fixed(
                                        model,
                                        P["teacher_iterations"],
                                        E.seed("teacher-off", lane, split, game, ply),
                                        scores=True,
                                    )
                                    off_rows.append(
                                        make_row(
                                            lane,
                                            split,
                                            game,
                                            ply,
                                            other,
                                            labelled,
                                            "off",
                                            parent=row["id"],
                                        )
                                    )
                                    seen.add(feature_key(other))
                            side.forget()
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
    return rows, off_rows, seen, stats


def gen_lane(lane):
    guard()
    bind()
    final = OUT / "data" / lane
    if (final / "GEN159.json").exists():
        return dict(lane=lane, reused=True)
    work = OUT / "data" / ("pending_" + lane)
    if work.exists():
        raise FileExistsError("unfinished generation prefix retained: " + str(work))
    cpu0, wall0 = time.process_time_ns(), time.perf_counter_ns()
    native = E.Native(work / "logs" / "main.jsonl")
    side = E.Native(work / "logs" / "side.jsonl")
    receipt = dict(
        schema="origin159_generated_lane/v1",
        lane=lane,
        family=E.family(lane),
        plan_sha256=E.sha(PLAN),
    )
    try:
        panel158 = E.read(E.RUN158 / "learning158/PANEL158.json")["lanes"][lane][
            "splits"
        ]
        excluded = {
            feature_key(root["state"]) for split in panel158.values() for root in split
        }
        openings, seen_open = [], set()
        for ordinal in range(4096):
            if len(openings) == PROTOCOL["rows"]["play"]:
                break
            rng = random.Random(E.seed("opening", lane, ordinal))
            state = native.open(lane, features=False)
            for _ in range(2 + ordinal % 4):
                if state["terminal"]:
                    break
                options = state["legal"]
                state = native.step(
                    options[rng.randrange(len(options))]["move_id"], features=False
                )
            native.forget()
            if state["terminal"]:
                continue
            state = native.inspect(features=True)
            key = feature_key(state)
            if key in seen_open:
                continue
            seen_open.add(key)
            openings.append(
                dict(
                    id=f"origin159:{lane}:play:{ordinal}",
                    history=list(state["history"]),
                    current_player=state["current_player"],
                )
            )
        E.write(work / "play.json", openings)
        receipt["play"] = dict(rows=len(openings))
        test, _, seen, stats = record_split(
            lane, "test", PROTOCOL["rows"]["test"], excluded, (native, side), False
        )
        receipt["test"] = dict(save_rows(work, "test", test), stats=stats)
        calibration, _, seen, stats = record_split(
            lane,
            "calibration",
            PROTOCOL["rows"]["calibration"],
            seen,
            (native, side),
            False,
        )
        receipt["calibration"] = dict(
            save_rows(work, "calibration", calibration), stats=stats
        )
        train, off, seen, stats = record_split(
            lane, "train", PROTOCOL["rows"]["train"], seen, (native, side), True
        )
        receipt["train"] = dict(save_rows(work, "train", train), stats=stats)
        receipt["train_off"] = dict(save_rows(work, "train_off", off))
    except BaseException as error:
        receipt.update(
            status="failed", error=repr(error), traceback=traceback.format_exc()
        )
        E.write(work / "GEN159_FAILED.json", receipt)
        raise
    finally:
        lives = dict(main=native.close(), side=side.close())
    receipt.update(
        status="completed",
        native_processes=lives,
        allin_cpu_ns=time.process_time_ns()
        - cpu0
        + sum(v["cpu_ns"] for v in lives.values()),
        wall_ns=time.perf_counter_ns() - wall0,
    )
    E.write(work / "GEN159.json", receipt)
    work.rename(final)
    print(
        "GEN159",
        lane,
        {
            k: receipt[k]["rows"]
            for k in ("play", "test", "calibration", "train", "train_off")
        },
        flush=True,
    )
    return dict(
        lane=lane,
        rows={
            k: receipt[k]["rows"] for k in ("test", "calibration", "train", "train_off")
        },
    )


def ref_lane(lane):
    guard()
    bind()
    final = OUT / "reference" / (lane + ".json.gz")
    if final.exists():
        return dict(lane=lane, reused=True)
    arrays, sidecar = load_rows(lane, "test")
    model = E.frozen_model(lane)
    native = E.Native(OUT / "logs" / "ref" / (lane + ".jsonl"))
    cpu0, wall0 = time.process_time_ns(), time.perf_counter_ns()
    records = []
    try:
        for index, row in enumerate(sidecar):
            state = native.open(lane, row["history"], features=True)
            if not np.array_equal(
                np.asarray(state["x256"], dtype="<f8").astype("<f4"), arrays["x"][index]
            ):
                raise ValueError("test root features changed")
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
        schema="origin159_reference/v1",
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
    print("REF159", lane, len(records), flush=True)
    return dict(lane=lane, records=len(records))


def mteach_lane(lane):
    """Low-budget teacher pair on the train-on rows: fresh F and memory-reuse M.

    Both are limited by PAIR newly paid evaluator calls. M is preceded by two warm-up
    queries on the same session (their evaluations are paid and recorded), so later
    queries may reuse cached evaluations and complete more iterations.
    """
    guard()
    bind()
    if (OUT / "data" / lane / "MTEACH159.json").exists():
        return dict(lane=lane, reused=True)
    model = E.frozen_model(lane)
    pair = PROTOCOL["pair_evaluations"]
    native = E.Native(OUT / "logs" / "mteach" / (lane + ".jsonl"))
    cpu0 = time.process_time_ns()
    summary = {}
    try:
        for split in ("train", "calibration"):
            summary[split] = pair_split(lane, split, native, model, pair)
    finally:
        life = native.close()
    E.write(
        OUT / "data" / lane / "MTEACH159.json",
        dict(
            schema="origin159_teacher_pair/v1",
            lane=lane,
            pair_evaluations=pair,
            warmups=PROTOCOL["memory_warmups"],
            native_process=life,
            splits=summary,
            allin_cpu_ns=time.process_time_ns() - cpu0 + life["cpu_ns"],
            warmup_cost_included=True,
        ),
    )
    print("MTEACH159", lane, json.dumps(summary), flush=True)
    return dict(lane=lane, splits=summary)


def pair_split(lane, split, native, model, pair):
    final = OUT / "data" / lane / (split + "_pair.npz")
    arrays, sidecar = load_rows(lane, split)
    out = {name: np.zeros_like(arrays["policy"]) for name in ("policy_F", "policy_M")}
    out.update(
        {name: np.zeros_like(arrays["value"]) for name in ("value_F", "value_M")}
    )
    out.update(
        {
            name: np.zeros(len(sidecar), dtype="<i4")
            for name in (
                "iterations_F",
                "iterations_M",
                "evaluations_F",
                "evaluations_M",
                "warmup_evaluations_M",
            )
        }
    )
    for index, row in enumerate(sidecar):
        sd = E.seed("teacher-pair", lane, row["id"])
        state = native.open(lane, row["history"], features=True)
        fresh = native.physical(model, pair, sd)
        target = L.teacher_target(state, fresh)
        width = len(target["legal"])
        if target["legal"] != [int(v) for v in arrays["legal"][index][:width]]:
            raise ValueError("pair teacher legal order changed")
        out["policy_F"][index, :width] = target["policy"]
        out["value_F"][index] = target["value"]
        out["iterations_F"][index] = fresh["iterations"]
        out["evaluations_F"][index] = fresh["evaluator_calls"]
        state = native.open(
            lane, row["history"], features=True
        )  # new session: empty memory
        warm = 0
        for _ in range(PROTOCOL["memory_warmups"]):
            warm += native.physical(model, pair, sd, arm=E.ARM_MEMORY)[
                "evaluator_calls"
            ]
        memory = native.physical(model, pair, sd, arm=E.ARM_MEMORY)
        target = L.teacher_target(state, memory)
        out["policy_M"][index, :width] = target["policy"]
        out["value_M"][index] = target["value"]
        out["iterations_M"][index] = memory["iterations"]
        out["evaluations_M"][index] = memory["evaluator_calls"]
        out["warmup_evaluations_M"][index] = warm
        native.forget()
    temporary = final.with_name("pending_" + final.name)
    np.savez_compressed(temporary, **out)
    temporary.rename(final)
    return dict(
        rows=len(sidecar),
        npz_sha256=E.sha(final),
        mean_iterations_F=float(out["iterations_F"].mean()),
        mean_iterations_M=float(out["iterations_M"].mean()),
        mean_warmup_evaluations_M=float(out["warmup_evaluations_M"].mean()),
    )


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
    parser.add_argument("command", choices=("prepare", "gen", "ref", "mteach"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--lane", action="append")
    args = parser.parse_args()
    selected = args.lane or E.lanes()
    # heavy lanes first so the pool does not end on a long tail
    order = sorted(
        selected, key=lambda lane: -{"go": 3, "gomoku": 2}.get(E.family(lane), 1)
    )
    jobs = dict(gen=gen_lane, ref=ref_lane, mteach=mteach_lane)
    if args.command == "prepare":
        value, cost = E.invocation_cost(prepare)
    else:
        value, cost = E.invocation_cost(
            lambda: run_jobs(jobs[args.command], order, args.workers)
        )
    stamp = time.strftime("%Y%m%dT%H%M%S")
    E.write(
        RUN / "cost159" / f"{args.command}-{stamp}.json",
        dict(
            schema="origin159_command_cost/v1",
            command=args.command,
            argv=sys.argv[1:],
            workers=args.workers,
            lanes=order,
            cost=cost,
            result=value if args.command != "prepare" else "plan frozen",
        ),
    )
    print("COMMAND159", args.command, json.dumps(cost), flush=True)


if __name__ == "__main__":
    main()
