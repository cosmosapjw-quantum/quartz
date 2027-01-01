#!/usr/bin/env python3
"""Fresh Origin157 campaign; inherited arithmetic is bound before reuse."""

from pathlib import Path
import argparse, base64, collections, concurrent.futures, copy, functools
import hashlib, json, math, multiprocessing, os, random, statistics, sys, time, traceback
from common157 import D, ROOT, RUN, DATA, P156, BASE, read, write, sha

sys.path.insert(0, str(ROOT / "docs/research/quartz_consolidation_20261205"))
import consolidation_runtime156 as relocation

R0 = relocation.load_context(ROOT, DATA, RUN / "inherited_context")
L = R0.L
OUT = RUN / "learning157"
BINARY = DATA / "mcts_demo156"
PLAN = D / "PLAN157.json"
CONTRACT = D / "EXECUTION_CONTRACT157.json"
BUDGET = RUN / "budget157/CALIBRATION157.json"
EXCLUSION = DATA.parent / "EXCLUSION157.json"
SEEDS = (1575101, 1575103, 1575107)
LABELS = ("F", "M", "G", "P", "PC", "Q")
ARMS = {"F": "cpu_fresh156", "M": "cpu_memory156", "G": "cpu_gate156"}
COUNTS = {"train": 16, "calibration": 8, "test": 8, "play": 4}
family = R0.family
gap_tensors = R0.gap_tensors
loss_parts = R0.loss_parts
loss_parts_from_outputs = R0.loss_parts_from_outputs
measure = R0.measure
reference_proxy = R0.reference_proxy


def lanes():
    return R0.lanes()


def seed(*items):
    return L.stable_seed("origin157", *items)


def frozen_model(lane):
    return DATA / "frozen_models" / f"{lane}.bin"


def model(lane, sd, label):
    return OUT / "models" / lane / str(sd) / (label + ".bin")


@functools.lru_cache(maxsize=1)
def panel():
    return read(OUT / "PANEL157.json")


def roots(lane, split):
    return panel()["lanes"][lane]["splits"][split]


@functools.lru_cache(maxsize=1)
def budgets():
    return read(BUDGET)


def cpu_budget(lane, nominal):
    return max(1000, round(budgets()["lanes"][lane]["nominal32_cpu_ns"] * nominal / 32))


class Native(R0.Native):
    def search(
        self, arm, model, iters=32, seed=157, deadline=None, resource="cpu", **kwargs
    ):
        if resource == "cpu" and kwargs.get("cpu_budget_ns") is None:
            kwargs["cpu_budget_ns"] = cpu_budget(self.state["lane"], iters)
        return super().search(
            arm, model, iters, seed, deadline, resource=resource, **kwargs
        )


def exclusion_sets():
    value = read(EXCLUSION)
    assert value["helper_sha256"] == sha(L.__file__)
    seen = {
        lane: {k: set() for k in ("full", "feature", "semantic")} for lane in lanes()
    }
    for ref in value["references"]:
        for kind, encoded in value["keysets"][ref["keyset"]].items():
            if encoded is not None:
                seen[ref["lane"]][kind].add(base64.b64decode(encoded, validate=True))
    return seen


def validate_panel(value):
    assert set(value["lanes"]) == set(lanes())
    seen = exclusion_sets()
    for lane, entry in value["lanes"].items():
        assert set(entry["splits"]) == set(COUNTS)
        for split, count in COUNTS.items():
            assert len(entry["splits"][split]) == count
            for root in entry["splits"][split]:
                assert root["split"] == split and not root["state"]["terminal"]
                assert root["keys"] == L.root_keys(root["state"])
                for kind, key in L.key_bytes(root["state"]).items():
                    if key is not None:
                        assert key not in seen[lane][kind], (
                            "panel alias",
                            lane,
                            split,
                            kind,
                            root["id"],
                        )
                        seen[lane][kind].add(key)
    return True


def generate_panel():
    if (OUT / "PANEL157.json").exists():
        value = read(OUT / "PANEL157.json")
        validate_panel(value)
        return value
    old = exclusion_sets()
    entries = {}
    for lane in lanes():
        path = OUT / "panel_lanes" / f"{lane}.json"
        if path.exists():
            entries[lane] = read(path)
            continue
        seen = old[lane]
        n = Native(OUT / "logs/panel" / f"{lane}.jsonl")
        entry = {"lane": lane, "splits": {}, "rejections": []}
        c0 = time.process_time_ns()
        w0 = time.perf_counter_ns()
        try:
            for split in ("play", "calibration", "test", "train"):
                count = COUNTS[split]
                chosen = []
                for ordinal in range(8192):
                    if len(chosen) == count:
                        break
                    sd = seed("panel-v1", lane, split, ordinal)
                    rng = random.Random(sd)
                    state = n.open(lane, features=True)
                    depth = 2 + ordinal % 4
                    for _ in range(depth):
                        if state["terminal"]:
                            break
                        legal = sorted(
                            state["legal"],
                            key=lambda q: (q["move_id"], q["policy_idx"]),
                        )
                        state = n.step(
                            legal[rng.randrange(len(legal))]["move_id"], features=True
                        )
                    keys = L.key_bytes(state)
                    conflicts = [
                        k for k, v in keys.items() if v is not None and v in seen[k]
                    ]
                    if state["terminal"] or conflicts:
                        entry["rejections"].append(
                            {
                                "split": split,
                                "ordinal": ordinal,
                                "terminal": state["terminal"],
                                "conflicts": conflicts,
                            }
                        )
                        continue
                    fid = f"{lane}:{split}:{ordinal}"
                    chosen.append(
                        {
                            "id": fid + ":" + str(depth),
                            "family_id": fid,
                            "split": split,
                            "episode_ordinal": ordinal,
                            "panel_seed": sd,
                            "initial_options": {},
                            "history": state["history"],
                            "keys": L.root_keys(state),
                            "state": copy.deepcopy(state),
                        }
                    )
                    for k, v in keys.items():
                        if v is not None:
                            seen[k].add(v)
                assert len(chosen) == count, (
                    "fresh panel shortfall",
                    lane,
                    split,
                    len(chosen),
                )
                entry["splits"][split] = chosen
            assert not any(x["request"]["cmd"] == "search" for x in n.operations)
        finally:
            life = n.close()
        assert life["exit_code"] == 0
        entry.update(
            status="completed",
            evaluator_calls=0,
            native_process=life,
            allin_cpu_ns=life["cpu_ns"] + time.process_time_ns() - c0,
            wall_ns=time.perf_counter_ns() - w0,
            binary_sha256=sha(BINARY),
            exclusion_sha256=sha(EXCLUSION),
        )
        write(path, entry)
        entries[lane] = entry
        print("PANEL157", lane, flush=True)
    result = {
        "schema": "origin157_fresh_panel/v1",
        "lanes": entries,
        "binary_sha256": sha(BINARY),
        "exclusion_sha256": sha(EXCLUSION),
        "contract_sha256": sha(CONTRACT),
        "roots": sum(COUNTS.values()) * len(entries),
        "sampling": "one nonterminal root per seeded native-rule trajectory; exact-key exclusions, no independence claim",
    }
    validate_panel(result)
    write(OUT / "PANEL157.json", result)
    panel.cache_clear()
    print("PANEL157_FROZEN", result["roots"], sha(OUT / "PANEL157.json"), flush=True)
    return result


def calibrate():
    if BUDGET.exists():
        value = read(BUDGET)
        assert value["binary_sha256"] == sha(BINARY) and value["panel_sha256"] == sha(
            OUT / "PANEL157.json"
        )
        return value
    rows = {}
    for lane in lanes():
        n = Native(RUN / "budget157/logs" / f"{lane}.jsonl")
        queries = []
        c0 = time.process_time_ns()
        w0 = time.perf_counter_ns()
        try:
            for root in roots(lane, "calibration")[:4]:
                n.open(lane, root["history"], root["initial_options"], features=True)
                L.same_state(n.state, root["state"])
                r = n.search(
                    ARMS["F"],
                    frozen_model(lane),
                    32,
                    seed("calibration", lane, root["id"]),
                    resource="fixed_logical",
                )
                assert r["iterations"] == 32
                queries.append({"root_id": root["id"], "search": r})
        finally:
            life = n.close()
        assert life["exit_code"] == 0
        rows[lane] = {
            "nominal32_cpu_ns": max(
                1000,
                round(
                    statistics.median(
                        q["search"]["cpu_used_at_stop_ns"] for q in queries
                    )
                ),
            ),
            "queries": queries,
            "native_process": life,
            "allin_cpu_ns": life["cpu_ns"] + time.process_time_ns() - c0,
            "wall_ns": time.perf_counter_ns() - w0,
        }
        print("BUDGET157", lane, rows[lane]["nominal32_cpu_ns"], flush=True)
    result = {
        "schema": "origin157_cpu_calibration/v1",
        "binary_sha256": sha(BINARY),
        "panel_sha256": sha(OUT / "PANEL157.json"),
        "rule": "median four calibration-root fresh32 stop CPU; scales nominal/32; full process cost reported separately",
        "lanes": rows,
    }
    write(BUDGET, result)
    budgets.cache_clear()
    return result


def producer_identities():
    return {
        str(p.relative_to(ROOT)): sha(p)
        for p in (
            Path(__file__),
            D / "fit157.py",
            D / "common157.py",
            Path(R0.__file__),
            Path(L.__file__),
            Path(relocation.__file__),
            CONTRACT,
        )
    }


def prepare():
    validate_panel(panel())
    c = read(CONTRACT)
    value = {
        "schema": "origin157_plan/v1",
        "parent": BASE,
        "contract_sha256": sha(CONTRACT),
        "producer_identities": producer_identities(),
        "lanes": lanes(),
        "families": list(R0.FAMILIES),
        "seeds": list(SEEDS),
        "labels": list(LABELS),
        "binary_sha256": sha(BINARY),
        "panel_sha256": sha(OUT / "PANEL157.json"),
        "calibration_sha256": sha(BUDGET),
        "exclusion_sha256": sha(EXCLUSION),
        "frozen_models": {lane: sha(frozen_model(lane)) for lane in lanes()},
        "gate_sha256": sha(DATA / "gate156/GATE156.json"),
        "training": c["training"],
        "games": c["games"],
        "cost": c["cost"],
    }
    if PLAN.exists():
        assert value == read(PLAN), "producer/input changed after freeze"
    else:
        write(PLAN, value)
    print("PLAN157_FROZEN", sha(PLAN), flush=True)
    return value


def guard():
    p = read(PLAN)
    assert p["producer_identities"] == producer_identities(), (
        "157 producer identity changed"
    )
    assert p["contract_sha256"] == sha(CONTRACT) and p["panel_sha256"] == sha(
        OUT / "PANEL157.json"
    )
    assert p["binary_sha256"] == sha(BINARY) and p["calibration_sha256"] == sha(BUDGET)
    assert p["exclusion_sha256"] == sha(EXCLUSION) and p["gate_sha256"] == sha(
        DATA / "gate156/GATE156.json"
    )
    assert p["frozen_models"] == {lane: sha(frozen_model(lane)) for lane in lanes()}
    return p


def teacher_lane(lane):
    guard()
    dest = OUT / "teachers" / f"{lane}.json"
    if dest.exists():
        assert read(dest)["plan_sha256"] == sha(PLAN)
        return {"lane": lane, "reused": True}
    c0 = time.process_time_ns()
    w0 = time.perf_counter_ns()
    queries = []
    lifetimes = {}
    m = frozen_model(lane)
    for label in ("F", "M", "G"):
        n = Native(OUT / "logs/teachers" / f"{lane}-{label}.jsonl")
        try:
            for root in roots(lane, "train"):
                n.open(lane, root["history"], root["initial_options"], features=True)
                L.same_state(n.state, root["state"])
                warm = [
                    n.search(ARMS[label], m, 32, seed("teacher", lane, root["id"]))
                    for _ in range(2)
                ]
                r = n.search(ARMS[label], m, 32, seed("teacher", lane, root["id"]))
                queries.append(
                    {
                        "root_id": root["id"],
                        "split": "train",
                        "arm": label,
                        "state_keys": root["keys"],
                        "warmups": warm,
                        "search": r,
                        "target": L.teacher_target(n.state, r),
                    }
                )
        finally:
            life = n.close()
        assert life["exit_code"] == 0
        lifetimes[label] = life
    ref = Native(OUT / "logs/teachers" / f"{lane}-reference.jsonl")
    try:
        for split in ("train", "calibration", "test"):
            for root in roots(lane, split):
                ref.open(lane, root["history"], root["initial_options"], features=True)
                L.same_state(ref.state, root["state"])
                r = ref.search(
                    ARMS["F"],
                    m,
                    128,
                    seed("reference", lane, root["id"]),
                    resource="fixed_logical",
                    include_scores=True,
                )
                queries.append(
                    {
                        "root_id": root["id"],
                        "split": split,
                        "arm": "reference",
                        "search": r,
                        "target": L.teacher_target(ref.state, r),
                        "proxy": reference_proxy(ref.state, r),
                    }
                )
    finally:
        life = ref.close()
    assert life["exit_code"] == 0
    lifetimes["reference"] = life
    result = {
        "schema": "origin157_teachers/v1",
        "lane": lane,
        "plan_sha256": sha(PLAN),
        "teacher_model": L.model_identity(m),
        "queries": queries,
        "lifetimes": lifetimes,
        "warmups_per_root": 2,
        "warmup_cost_included": True,
        "client_cpu_ns": time.process_time_ns() - c0,
        "allin_wall_ns": time.perf_counter_ns() - w0,
    }
    result["allin_cpu_ns"] = result["client_cpu_ns"] + sum(
        x["cpu_ns"] for x in lifetimes.values()
    )
    write(dest, result)
    print("TEACHER157", lane, len(queries), flush=True)
    return {"lane": lane, "queries": len(queries)}


def fit_lane(lane):
    from fit157 import actual_fit, verify_archive

    guard()
    torch = L.torch_runtime()
    tp = OUT / "teachers" / f"{lane}.json"
    teachers = read(tp)
    summary = OUT / "fits" / f"{lane}.json"
    calls = OUT / "fit_calls" / f"{lane}.jsonl"

    def valid_fit(fit):
        assert fit["plan_sha256"] == sha(PLAN) and fit["teacher_sha256"] == sha(tp)
        assert (
            fit["final_sha256"] == sha(fit["model_path"])
            and fit["status"] == "completed"
            and fit["updates"] == 48
        )
        for name in ("gradient_archive", "acceptance_ledger"):
            assert fit[name]["sha256"] == sha(fit[name]["path"])
        verify_archive(fit["gradient_archive"]["path"])

    if summary.exists():
        old = read(summary)
        assert old["plan_sha256"] == sha(PLAN) and len(old["fits"]) == 18
        for fit in old["fits"]:
            valid_fit(fit)
        return {
            "lane": lane,
            "fits": 18,
            "reused": True,
            "preserved_summary_sha256": sha(summary),
        }
    assert teachers["plan_sha256"] == sha(PLAN)
    c0 = time.process_time_ns()
    w0 = time.perf_counter_ns()
    actions = teachers["teacher_model"]["n_actions"]
    rows = teachers["queries"]
    refs = {q["root_id"]: q for q in rows if q["arm"] == "reference"}
    ordered = roots(lane, "train")
    gaps = gap_tensors([refs[r["id"]]["proxy"] for r in ordered], actions)
    index = {(q["root_id"], q["arm"]): q for q in rows}
    datasets = {
        label: L.tensors(
            [
                index[r["id"], "G" if label in ("P", "PC", "Q") else label]["target"]
                for r in ordered
            ],
            actions,
        )
        for label in LABELS
    }
    held = {
        s: (
            L.tensors([refs[r["id"]]["target"] for r in roots(lane, s)], actions),
            gap_tensors([refs[r["id"]]["proxy"] for r in roots(lane, s)], actions),
        )
        for s in ("calibration", "test")
    }
    n = Native(OUT / "logs/inference" / f"{lane}.jsonl")
    receipts = []
    try:
        for sd in SEEDS:
            torch.manual_seed(sd)
            initial = L.Net(actions)
            init = L.write_model(model(lane, sd, "init"), initial, actions)
            order = list(LABELS)
            offset = (lanes().index(lane) + SEEDS.index(sd)) % len(order)
            order = order[offset:] + order[:offset]
            for label in order:
                dest = model(lane, sd, label)
                rp = dest.with_suffix(".fit.json")
                if rp.exists():
                    fit = read(rp)
                    valid_fit(fit)
                    assert (
                        fit["plan_sha256"] == sha(PLAN)
                        and fit["teacher_sha256"] == sha(tp)
                        and fit["final_sha256"] == sha(dest)
                    )
                    assert (
                        fit["initial_sha256"] == init["sha256"]
                        and fit["updates"] == 48
                        and fit["status"] == "completed"
                    )
                else:
                    net = copy.deepcopy(initial)
                    training = actual_fit(
                        net,
                        datasets[label],
                        gaps,
                        label,
                        OUT / "gradients" / lane / str(sd) / label,
                        api=sys.modules[__name__],
                    )
                    identity = L.write_model(dest, net, actions)
                    assert (
                        training["changed_parameters"] > 0
                        and identity["sha256"] != init["sha256"]
                    )
                    root = roots(lane, "calibration")[0]
                    n.open(
                        lane, root["history"], root["initial_options"], features=True
                    )
                    r = n.search(
                        ARMS["F"],
                        dest,
                        1,
                        seed("inference", lane, sd, label),
                        resource="fixed_logical",
                    )
                    inference = L.check_inference(net, n.state, r)
                    fit = {
                        "schema": "origin157_fit/v1",
                        "status": "completed",
                        "lane": lane,
                        "seed": sd,
                        "arm": label,
                        "plan_sha256": sha(PLAN),
                        "teacher_sha256": sha(tp),
                        "initial_sha256": init["sha256"],
                        "final_sha256": identity["sha256"],
                        "model_path": str(dest),
                        "inference": inference,
                        "fit_order": order,
                        "selection": "fixed_final48",
                        "teacher": "G" if label in ("P", "PC", "Q") else label,
                        "heldout_reference": {
                            s: measure(net, *data) for s, data in held.items()
                        },
                        "initial_heldout_reference": {
                            s: measure(initial, *data) for s, data in held.items()
                        },
                        **training,
                    }
                    write(rp, fit)
                receipts.append(fit)
    finally:
        life = n.close()
        calls.parent.mkdir(parents=True, exist_ok=True)
        with calls.open("a") as stream:
            stream.write(
                json.dumps(
                    {
                        "client_cpu_ns": time.process_time_ns() - c0,
                        "native_process": life,
                        "wall_ns": time.perf_counter_ns() - w0,
                        "plan_sha256": sha(PLAN),
                        "finished_fit_receipts": len(receipts),
                    }
                )
                + "\n"
            )
    assert life["exit_code"] == 0
    invocation_costs = [json.loads(x) for x in calls.read_text().splitlines()]
    assert all(x["plan_sha256"] == sha(PLAN) for x in invocation_costs)
    aliases = [
        {
            "seed": sd,
            "comparison": a + "/" + b,
            "equal": sha(model(lane, sd, a)) == sha(model(lane, sd, b)),
        }
        for sd in SEEDS
        for a, b in (("M", "F"), ("G", "F"), ("PC", "P"), ("Q", "PC"), ("Q", "P"))
    ]
    result = {
        "lane": lane,
        "plan_sha256": sha(PLAN),
        "fits": receipts,
        "aliases": aliases,
        "native_process": life,
        "invocations": invocation_costs,
        "cost_scope": "sum of actual fit-lane invocations including partial attempts; primary fit timers separately retained",
        "allin_cpu_ns": sum(
            x["client_cpu_ns"] + x["native_process"]["cpu_ns"] for x in invocation_costs
        ),
        "allin_wall_ns": sum(x["wall_ns"] for x in invocation_costs),
    }
    write(OUT / "fits" / f"{lane}.json", result)
    print("FIT157", lane, len(receipts), flush=True)
    return {"lane": lane, "fits": len(receipts)}


def binding_specs(window):
    result = []
    for i, lane in enumerate(lanes()):
        for j, horizon in enumerate((1, 2, 8, 32)):
            for ri, resource in enumerate(("fixed_logical", "cpu")):
                scopes = ["legacy155", "gate", "model", "model_gate"]
                offset = (i + j + ri + window) % 4
                scopes = scopes[offset:] + scopes[:offset]
                for scope in scopes:
                    result.append(
                        {
                            "id": f"b{window}-{lane}-n{horizon}-{resource}-{scope}",
                            "lane": lane,
                            "queries": horizon,
                            "resource": resource,
                            "scope": scope,
                            "window": window,
                        }
                    )
    assert len(result) == 736
    return result


def binding_one(cell):
    dest = RUN / "binding157" / f"{cell['id']}.json"
    if dest.exists():
        assert read(dest)["plan_sha256"] == sha(PLAN)
        return {"id": cell["id"], "reused": True}
    c0 = time.process_time_ns()
    w0 = time.perf_counter_ns()
    lane = cell["lane"]
    root = roots(lane, "calibration")[cell["window"]]
    n = Native(RUN / "binding157/logs" / f"{cell['id']}.jsonl")
    queries = []
    failure = None
    try:
        n.open(lane, root["history"], root["initial_options"], features=True)
        legacy = cell["scope"] == "legacy155"
        arm = "cpu_gate155" if legacy else ARMS["G"]
        kw = {} if legacy else {"binding_scope": cell["scope"]}
        for _ in range(cell["queries"]):
            queries.append(
                n.search(
                    arm,
                    frozen_model(lane),
                    16,
                    seed("binding", lane, cell["queries"]),
                    resource=cell["resource"],
                    **kw,
                )
            )
    except Exception as e:
        failure = {
            "type": type(e).__name__,
            "error": str(e),
            "traceback": traceback.format_exc(),
        }
    finally:
        life = n.close()
    value = {
        "schema": "origin157_binding/v1",
        "cell": cell,
        "root": root["id"],
        "plan_sha256": sha(PLAN),
        "queries": queries,
        "native_process": life,
        "failure": failure,
        "allin_cpu_ns": life["cpu_ns"] + time.process_time_ns() - c0,
        "allin_wall_ns": time.perf_counter_ns() - w0,
        "status": "completed"
        if failure is None and life["exit_code"] == 0
        else "error",
    }
    write(dest, value)
    assert value["status"] == "completed", (cell, failure)
    return {"id": cell["id"], "status": "completed"}


def game_specs(extra_pc=False):
    result = []
    pairs = (("PC", "P"),) if extra_pc else (("M", "F"), ("Q", "P"))
    for lane in lanes():
        for a, b in pairs:
            for sd in SEEDS:
                if extra_pc and sha(model(lane, sd, a)) == sha(model(lane, sd, b)):
                    continue
                for oi, root in enumerate(roots(lane, "play")):
                    for side in (1, -1):
                        result.append(
                            {
                                "id": f"weight-{a}{b}-{lane}-{sd}-{side}-o{oi}",
                                "lane": lane,
                                "kind": "weight",
                                "comparison": a + "/" + b,
                                "candidate": a,
                                "baseline": b,
                                "seed": sd,
                                "candidate_player": side,
                                "opening_index": oi,
                                "opening": root,
                            }
                        )
    if not extra_pc:
        assert len(result) == 1104
    return result


def game_one(spec):
    dest = OUT / "games" / f"{spec['id']}.json"
    if dest.exists():
        assert read(dest)["plan_sha256"] == sha(PLAN)
        return {"id": spec["id"], "reused": True}
    lane = spec["lane"]
    side = spec["candidate_player"]
    sd = spec["seed"]
    players = {}
    state = None
    lifetimes = {}
    models = {
        side: model(lane, sd, spec["candidate"]),
        -side: model(lane, sd, spec["baseline"]),
    }
    identities = {str(k): L.model_identity(v) for k, v in models.items()}
    alias = identities["1"]["sha256"] == identities["-1"]["sha256"]
    for m in models.values():
        f = read(m.with_suffix(".fit.json"))
        assert (
            f["status"] == "completed"
            and f["updates"] == 48
            and f["final_sha256"] == sha(m)
        )
    c0 = time.process_time_ns()
    w0 = time.perf_counter_ns()
    deadline = time.monotonic() + 180
    value = {
        "schema": "origin157_game/v1",
        "id": spec["id"],
        "spec": spec,
        "plan_sha256": sha(PLAN),
        "model_identities": identities,
        "alias_null_control": alias,
        "strength_credit_eligible": not alias,
        "moves": [],
        "overlap_encounters": [],
        "status": "running",
        "candidate_outcome": None,
        "deployment": "same cpu_fresh156; dedicated immutable player model handles; no online memory factor",
    }
    keys_by_split = {
        s: {
            k: {r["keys"][k] for r in roots(lane, s) if r["keys"][k] is not None}
            for k in ("full", "feature", "semantic")
        }
        for s in ("train", "calibration", "test")
    }
    try:
        root = spec["opening"]
        for player in (1, -1):
            n = Native(OUT / "logs/games" / f"{spec['id']}-p{player}.jsonl")
            players[player] = n
            state = n.open(
                lane,
                root["history"],
                root["initial_options"],
                features=True,
                deadline=deadline,
            )
            L.same_state(state, root["state"])
        for ply in range(128 if family(lane) == "go" else 120):
            if state["terminal"] or time.monotonic() >= deadline:
                break
            keys = L.root_keys(state)
            matches = {
                s: [k for k, v in keys.items() if v is not None and v in tab[k]]
                for s, tab in keys_by_split.items()
            }
            if any(matches.values()):
                value["overlap_encounters"].append(
                    {"ply": ply, "keys": keys, "matches": matches}
                )
            player = state["current_player"]
            n = players[player]
            r = n.search(
                ARMS["F"],
                models[player],
                16,
                seed("game", lane, sd, spec["opening_index"], ply, player),
                deadline,
            )
            chosen = r["chosen"]
            assert any(
                q["move_id"] == chosen["move_id"]
                and q["policy_idx"] == chosen["policy_idx"]
                for q in state["legal"]
            )
            value["moves"].append(
                {
                    "ply": ply,
                    "player": player,
                    "arm": ARMS["F"],
                    "history": state["history"],
                    "state_keys": keys,
                    "search": r,
                }
            )
            advanced = [
                p.step(chosen["move_id"], features=True, deadline=deadline)
                for p in players.values()
            ]
            L.same_state(advanced[0], advanced[1])
            state = advanced[0]
        value.update(
            L.outcome_record(
                state,
                side,
                "wall_limit" if time.monotonic() >= deadline else "ply_limit",
            )
        )
    except TimeoutError as e:
        value.update(
            status="censored",
            candidate_outcome=None,
            stop_reason="wall_limit",
            error=str(e),
        )
    except Exception as e:
        value.update(
            status="error",
            candidate_outcome=None,
            stop_reason="execution_error",
            error=repr(e),
            traceback=traceback.format_exc(),
        )
    finally:
        for p, n in players.items():
            lifetimes[str(p)] = n.close()
    bad = next((x["exit_code"] for x in lifetimes.values() if x["exit_code"] != 0), 0)
    life = {
        "processes": lifetimes,
        "exit_code": bad,
        "cpu_ns": sum(x["cpu_ns"] for x in lifetimes.values()),
    }
    value.update(
        native_process=life,
        allin_cpu_ns=life["cpu_ns"] + time.process_time_ns() - c0,
        allin_wall_ns=time.perf_counter_ns() - w0,
        last_state=state,
    )
    L.invalidate_failed_exit(value, bad)
    value["per_player_answered_evaluations"] = [
        L.count_answered_evaluations(n.operations, n.pending) for n in players.values()
    ]
    write(dest, value)
    print(
        "GAME157", spec["id"], value["status"], value["candidate_outcome"], flush=True
    )
    return {"id": spec["id"], "status": value["status"]}


def run_jobs(function, items, workers):
    if workers == 1:
        return [function(x) for x in items]
    assert 1 <= workers <= 2
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        return list(pool.map(function, items))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices=[
            "panel",
            "calibrate",
            "prepare",
            "teachers",
            "fit",
            "binding",
            "games",
            "pcgames",
        ],
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--window", type=int, default=0)
    parser.add_argument("--lanes")
    args = parser.parse_args()
    selected = args.lanes.split(",") if args.lanes else lanes()
    assert set(selected) <= set(lanes())
    c0 = time.process_time_ns()
    w0 = time.perf_counter_ns()
    if args.stage == "panel":
        result = generate_panel()
    elif args.stage == "calibrate":
        result = calibrate()
    elif args.stage == "prepare":
        result = prepare()
    else:
        guard()
        if args.stage == "teachers":
            result = run_jobs(teacher_lane, selected, args.workers)
        elif args.stage == "fit":
            result = run_jobs(fit_lane, selected, args.workers)
        elif args.stage == "binding":
            assert args.workers == 1
            result = run_jobs(
                binding_one,
                [x for x in binding_specs(args.window) if x["lane"] in selected],
                1,
            )
        else:
            result = run_jobs(
                game_one,
                [
                    x
                    for x in game_specs(args.stage == "pcgames")
                    if x["lane"] in selected
                ],
                args.workers,
            )
    receipt = {
        "stage": args.stage,
        "window": args.window,
        "workers": args.workers,
        "status": "completed",
        "client_cpu_ns": time.process_time_ns() - c0,
        "wall_ns": time.perf_counter_ns() - w0,
        "driver_sha256": sha(__file__),
        "result_count": len(result) if isinstance(result, list) else None,
    }
    write(
        RUN / "phase_runs" / f"{args.stage}-{args.window}-{time.time_ns()}.json",
        receipt,
    )
    print("PHASE157", json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
