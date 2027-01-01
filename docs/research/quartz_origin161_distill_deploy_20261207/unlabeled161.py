#!/usr/bin/env python3
"""Origin161 unlabelled distillation set U (direction N): native features of prefix positions.

U(lane) = distinct proper prefixes of the move histories of the 4,096 labelled training rows
(Origin159 train rows, then Origin160 train2 rows), minus every history equal to a labelled,
calibration or test history, and minus every position whose x256 float32 bytes equal those of a
labelled, calibration or test row (the Origin160 alias rule; it also removes transpositions that map
to the same features). The candidates are shuffled with a lane seed; up to CAP non-terminal,
non-aliased positions are opened natively (mcts_demo160, package V; features do not depend on the
search switches). Stored per lane: x (m, 256) float32, legal policy indices (m, Lmax) padded with -1,
and the histories. Labelled, calibration and test files are read, never written.
"""

import argparse
import concurrent.futures
import gzip
import json
import multiprocessing
import random
import struct
import time
import traceback

import numpy as np

import engine161 as E

CAP = 32768
OUT = E.RUN / "learning161" / "unlabeled"
ROWS = 4096


def sidecar(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def candidates(lane):
    train = (
        sidecar(E.OUT159 / "data" / lane / "train.rows.json.gz")
        + sidecar(E.OUT160 / "data" / lane / "train2.rows.json.gz")
    )[:ROWS]
    held = [
        tuple(r["history"])
        for name in ("calibration", "test")
        for r in sidecar(E.OUT159 / "data" / lane / f"{name}.rows.json.gz")
    ]
    labelled = {tuple(r["history"]) for r in train}
    prefixes = set()
    for r in train:
        h = tuple(r["history"])
        for k in range(len(h)):
            prefixes.add(h[:k])
    before = len(prefixes)
    prefixes -= labelled
    prefixes -= set(held)
    ordered = sorted(prefixes, key=lambda h: (len(h), h))
    random.Random(E.seed("unlabelled", lane)).shuffle(ordered)
    return ordered, dict(
        train_rows=len(train), prefixes=before, after_history_exclusion=len(ordered)
    )


def excluded_keys(lane):
    keys = set()
    arrays = [
        np.load(E.OUT159 / "data" / lane / "train.npz")["x"],
        np.load(E.OUT160 / "data" / lane / "train2.npz")["x"],
    ]
    labelled = np.concatenate(arrays)[:ROWS]
    for x in (
        labelled,
        np.load(E.OUT159 / "data" / lane / "calibration.npz")["x"],
        np.load(E.OUT159 / "data" / lane / "test.npz")["x"],
    ):
        keys.update(row.tobytes() for row in x.astype("<f4"))
    return keys


def lane_u(lane):
    final = OUT / lane
    if (final / "U161.json").exists():
        return dict(lane=lane, reused=True)
    work = OUT / ("pending_" + lane)
    if work.exists():
        raise FileExistsError("unfinished U prefix retained: " + str(work))
    work.mkdir(parents=True)
    E.protocol_log("lifetime")
    E.bind_binary(
        E.BINARY160,
        E.BINARY160_SHA,
        kernel="transposed",
        extra_env={"QUARTZ160_V": "1"},
    )
    cpu0, wall0 = time.process_time_ns(), time.perf_counter_ns()
    order, stats = candidates(lane)
    seen = excluded_keys(lane)
    xs, legals, histories = [], [], []
    stats.update(opened=0, terminal=0, alias=0)
    native = E.Native(work / "logs.jsonl")
    try:
        for history in order:
            if len(xs) >= CAP:
                break
            state = native.open(lane, list(history), features=True)
            stats["opened"] += 1
            if state["terminal"]:
                stats["terminal"] += 1
            else:
                key = struct.pack("<256f", *state["x256"])
                if key in seen:
                    stats["alias"] += 1
                else:
                    seen.add(key)
                    xs.append(np.frombuffer(key, dtype="<f4"))
                    legals.append([m["policy_idx"] for m in state["legal"]])
                    histories.append(list(history))
            if stats["opened"] % 512 == 0:
                native.forget()
    except BaseException as error:
        E.write(
            work / "U161_FAILED.json",
            dict(lane=lane, error=repr(error), traceback=traceback.format_exc()),
        )
        raise
    finally:
        life = native.close()
    width = max(len(v) for v in legals)
    legal = np.full((len(legals), width), -1, dtype="<i4")
    for i, v in enumerate(legals):
        legal[i, : len(v)] = v
    np.savez_compressed(work / "U161.npz", x=np.stack(xs).astype("<f4"), legal=legal)
    with gzip.open(work / "U161.rows.json.gz", "wt") as stream:
        json.dump(histories, stream)
    receipt = dict(
        schema="origin161_unlabelled_set/v1",
        lane=lane,
        cap=CAP,
        rows=len(xs),
        legal_width=width,
        stats=stats,
        binary=dict(path=str(E.BINARY160), sha256=E.BINARY160_SHA),
        npz_sha256=E.sha(work / "U161.npz"),
        rows_sha256=E.sha(work / "U161.rows.json.gz"),
        producer_sha256=E.sha(__file__),
        native_process=life,
        allin_cpu_ns=time.process_time_ns() - cpu0 + life["cpu_ns"],
        wall_ns=time.perf_counter_ns() - wall0,
    )
    E.write(work / "U161.json", receipt)
    work.rename(final)
    print("U161", lane, len(xs), json.dumps(stats), flush=True)
    return dict(lane=lane, rows=len(xs), allin_cpu_s=receipt["allin_cpu_ns"] / 1e9)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--lane", action="append")
    args = parser.parse_args()
    selected = args.lane or E.lanes()
    order = sorted(
        selected,
        key=lambda lane: -{"go": 3, "gomoku": 2, "chess": 2}.get(E.family(lane), 1),
    )

    def run():
        if args.workers == 1:
            return [lane_u(lane) for lane in order]
        context = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers, mp_context=context
        ) as pool:
            return list(pool.map(lane_u, order))

    value, cost = E.invocation_cost(run)
    E.write(
        E.RUN / "cost161" / f"unlabelled-{time.strftime('%Y%m%dT%H%M%S')}.json",
        dict(
            schema="origin161_command_cost/v1",
            command="unlabelled",
            workers=args.workers,
            lanes=order,
            cost=cost,
            result=value,
        ),
    )
    print("COMMAND161 unlabelled", json.dumps(cost), flush=True)


if __name__ == "__main__":
    main()
