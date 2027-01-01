"""Origin152 matched work-token cost panel; no strength or cold-trace equivalence claim."""

from common152 import *
import argparse, time, resource, statistics, collections
from learning152 import Native, frozen_model, trained_model, panel_roots, model_identity

OUT = RUN / "cost152"
BIN = RUN / "mcts_demo152"
ARMS = ("baseline", "store_only", "stm", "adaptive")
CONTEXTS = ("repeat_root", "forward_descendant", "trained_epoch")
CAPS = (16, 32, 64)


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    write(tmp, obj)
    os.replace(tmp, path)


def fnv(data):
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & ((1 << 64) - 1)
    return f"{h:016x}"


def prepare():
    OUT.mkdir(exist_ok=True)
    inventory = read(D / "INVENTORY152.json")
    lanes = [x["lane"] for x in inventory["settings23"]]
    roots = {lane: panel_roots(lane, "calibration")[0] for lane in lanes}
    locks = {
        str(BIN): sha(BIN),
        str(Path(__file__)): sha(__file__),
        str(D / "learning152.py"): sha(D / "learning152.py"),
        str(RUN / "learning152/PANEL152.json"): sha(RUN / "learning152/PANEL152.json"),
    }
    models = {}
    fingerprints = {}
    for lane in lanes:
        pair = {"old": str(frozen_model(lane)), "current": str(trained_model(lane))}
        for p in pair.values():
            locks[p] = sha(p)
            fingerprints[p] = {
                "bytes": Path(p).stat().st_size,
                "fnv": fnv(Path(p).read_bytes()),
            }
        models[lane] = pair
    cells = []
    for i, lane in enumerate(lanes):
        for j, context in enumerate(CONTEXTS):
            for k, cap in enumerate(CAPS):
                # Rotate paired execution order; all arms share state, model and seeds.
                arms = ARMS[(i + j + k) % 4 :] + ARMS[: (i + j + k) % 4]
                for arm in arms:
                    cells.append(
                        dict(
                            id=f"{lane}-{context}-{cap}-{arm}",
                            lane=lane,
                            context=context,
                            cap=cap,
                            arm=arm,
                            seed=1528001 + i * 101 + j * 17 + k,
                        )
                    )
    plan = dict(
        schema="origin152_cost_plan/v1",
        cells=cells,
        roots=roots,
        models=models,
        locks=locks,
        model_fingerprints=fingerprints,
        acquisition_tokens=32,
        expected_cells=828,
        stage="C08",
        native_workers=1,
        scope="fixed current-work-token costs; eager search may differ in policy/accuracy",
        accounting="acquisition+probe native operations and whole process plus driver separately; no overlapping subtotal sum",
        cost_units="CPU/wall nanoseconds, calls, charged retained bytes; Linux peakRSS KiB",
        source_commit=git("rev-parse", "HEAD"),
    )
    p = OUT / "PLAN152.json"
    if p.exists():
        assert read(p) == plan, "cost plan already frozen with other identity"
    else:
        save(p, plan)
    return plan


def verify(plan):
    for p, h in plan["locks"].items():
        assert sha(p) == h, ("cost input changed", p)


def warm_model_cache(plan, pending_count):
    w = time.perf_counter_ns()
    c = time.process_time_ns()
    identities = {p: model_identity(p) for p in plan["model_fingerprints"]}
    for p, ident in identities.items():
        assert ident["sha256"] == plan["locks"][p]
    receipt = dict(
        schema="origin152_cost_client_setup/v1",
        cpu_ns=time.process_time_ns() - c,
        wall_ns=time.perf_counter_ns() - w,
        model_identities=identities,
        pending_cells=pending_count,
        semantics="uniform Python model validation cache warmup before every arm; native model reads remain per-search",
    )
    path = OUT / (
        "SETUP-"
        + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        + ".json"
    )
    save(path, receipt)
    receipt["path"] = str(path)
    receipt["sha256"] = sha(path)
    return receipt


def run_one(cell, plan, setup):
    path = OUT / "cells" / (cell["id"] + ".json")
    if path.exists():
        old = read(path)
        assert old["plan_sha"] == sha(OUT / "PLAN152.json")
        return old
    folder = OUT / "logs" / cell["id"]
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "native.jsonl").exists():
        raise RuntimeError("unreceipted old cost attempt preserved: " + cell["id"])
    lane = cell["lane"]
    root = plan["roots"][lane]
    history = root["history"][:]
    assert history, "calibration root must have nonempty history"
    oldmodel = plan["models"][lane]["old"]
    newmodel = plan["models"][lane]["current"]
    acquisition_model = oldmodel if cell["context"] == "trained_epoch" else newmodel
    initial = history[:-1] if cell["context"] == "forward_descendant" else history
    w = time.perf_counter_ns()
    c = time.process_time_ns()
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    result = {
        "cell": cell,
        "plan_sha": sha(OUT / "PLAN152.json"),
        "status": "RUNNING",
        "opening_id": root["id"],
    }
    n = None
    try:
        n = Native(BIN, folder / "native.jsonl", timeout=60)
        first = n.open(
            lane, initial, initial_options=root.get("initial_options"), features=False
        )
        assert not first["terminal"]
        a = n.search(cell["arm"], acquisition_model, iters=32, seed=cell["seed"])
        acquisition_response = n.last_response
        if cell["context"] == "forward_descendant":
            n.step(history[-1], features=False)
        current = n.inspect(features=False)
        assert current["history"] == history and not current["terminal"]
        probe = n.search(cell["arm"], newmodel, iters=cell["cap"], seed=cell["seed"])
        probe_response = n.last_response
        for s, cap, model in [
            (a, 32, acquisition_model),
            (probe, cell["cap"], newmodel),
        ]:
            assert s["work_tokens_used"] == s["iterations"] + s["revalidation_forwards"]
            assert s["work_tokens_used"] <= cap and s["evaluator_calls"] <= cap + 1
            assert s["root_evaluator_calls"] <= 1
            assert s["model_bytes"] == plan["model_fingerprints"][model]["bytes"]
            assert s["model_digest"] == plan["model_fingerprints"][model]["fnv"]
            assert s["memory"]["stale_evaluator_hits"] == 0
        result.update(
            status="COMPLETED",
            acquisition=a,
            probe=probe,
            acquisition_response=acquisition_response,
            probe_response=probe_response,
            current_state=current,
            model_changed=sha(acquisition_model) != sha(newmodel),
            physical_evaluator_calls=a["evaluator_calls"] + probe["evaluator_calls"],
            lifetime_operation_cpu_ns=acquisition_response["operation_process_cpu_ns"]
            + probe_response["operation_process_cpu_ns"],
            lifetime_operation_wall_ns=acquisition_response["operation_wall_ns"]
            + probe_response["operation_wall_ns"],
        )
    except Exception as e:
        import traceback

        result.update(status="FAILED", error=repr(e), traceback=traceback.format_exc())
    finally:
        if n is not None:
            try:
                result["process_close"] = n.close()
                if (
                    result["process_close"].get("exit_code") != 0
                    or result["process_close"].get("unanswered_request") is not None
                ):
                    result["status"] = "FAILED"
                    result["close_error"] = "nonzero native exit or unanswered request"
            except Exception as e:
                result["status"] = "FAILED"
                result["close_error"] = repr(e)
        rr = resource.getrusage(resource.RUSAGE_CHILDREN)
        result["native_process_cpu_ns"] = round(
            ((rr.ru_utime + rr.ru_stime) - (ru.ru_utime + ru.ru_stime)) * 1e9
        )
        result["driver_cpu_ns"] = time.process_time_ns() - c
        result["measured_cell_cpu_ns"] = (
            result["native_process_cpu_ns"] + result["driver_cpu_ns"]
        )
        result["shared_setup_cpu_share_ns"] = setup["cpu_ns"] / setup["pending_cells"]
        result["setup_receipt_sha256"] = setup["sha256"]
        result["all_in_cpu_ns"] = (
            result["measured_cell_cpu_ns"] + result["shared_setup_cpu_share_ns"]
        )
        result["all_in_wall_ns"] = time.perf_counter_ns() - w
        result["child_peak_rss_kib_cumulative_max"] = rr.ru_maxrss
        save(path, result)
    return result


def summary(plan):
    rows = [
        read(OUT / "cells" / (c["id"] + ".json"))
        for c in plan["cells"]
        if (OUT / "cells" / (c["id"] + ".json")).exists()
    ]
    grouped = collections.defaultdict(dict)
    for r in rows:
        c = r["cell"]
        grouped[(c["lane"], c["context"], c["cap"])][c["arm"]] = r
    pairs = []
    for key, arms in grouped.items():
        b = arms.get("baseline")
        if not b or b["status"] != "COMPLETED":
            continue
        for arm, r in arms.items():
            if arm == "baseline" or r["status"] != "COMPLETED":
                continue

            def ratio(x, y):
                return x / y if y else None

            bp = b["probe"]
            rp = r["probe"]
            bpi = {x["move_id"]: x["prob"] for x in bp["policy"]}
            rpi = {x["move_id"]: x["prob"] for x in rp["policy"]}
            pairs.append(
                dict(
                    lane=key[0],
                    context=key[1],
                    cap=key[2],
                    arm=arm,
                    all_in_cpu_ratio=ratio(r["all_in_cpu_ns"], b["all_in_cpu_ns"]),
                    native_lifetime_cpu_ratio=ratio(
                        r["lifetime_operation_cpu_ns"], b["lifetime_operation_cpu_ns"]
                    ),
                    probe_cpu_ratio=ratio(
                        r["probe_response"]["operation_process_cpu_ns"],
                        b["probe_response"]["operation_process_cpu_ns"],
                    ),
                    physical_evaluator_ratio=ratio(
                        r["physical_evaluator_calls"], b["physical_evaluator_calls"]
                    ),
                    baseline_physical_evaluator_calls=b["physical_evaluator_calls"],
                    arm_physical_evaluator_calls=r["physical_evaluator_calls"],
                    policy_TV=0.5
                    * sum(
                        abs(bpi.get(a, 0) - rpi.get(a, 0))
                        for a in bpi.keys() | rpi.keys()
                    ),
                    action_equal=bp["chosen"]["move_id"] == rp["chosen"]["move_id"],
                    memory=rp["memory"],
                    baseline_cell=b["cell"]["id"],
                    arm_cell=r["cell"]["id"],
                )
            )
    stats = {}
    for context in CONTEXTS:
        for arm in ARMS[1:]:
            p = [x for x in pairs if x["context"] == context and x["arm"] == arm]
            stats[context + ":" + arm] = {
                k: statistics.median(x[k] for x in p if x[k] is not None)
                if any(x[k] is not None for x in p)
                else None
                for k in [
                    "all_in_cpu_ratio",
                    "native_lifetime_cpu_ratio",
                    "probe_cpu_ratio",
                    "physical_evaluator_ratio",
                    "policy_TV",
                ]
            }
            stats[context + ":" + arm]["pairs"] = len(p)
    out = dict(
        schema="origin152_cost_summary/v1",
        planned=len(plan["cells"]),
        executed=len(rows),
        statuses=dict(collections.Counter(x["status"] for x in rows)),
        pairs=pairs,
        summary=stats,
        source_locks=plan["locks"],
        limitations=[
            "One fixed calibration state per lane; repeated caps/arms are not independent roots.",
            "Timing under declared CPU concurrency; wall/CPU separate. Uniform Python model-validation cache is prewarmed; its one-time CPU is equally allocated over newly executed cells and retained separately.",
            "Matched work tokens, not matched accuracy or wall budget.",
            "Eager-restoration policy changes are measured, not asserted absent.",
            "Charged memory bytes and process peakRSS are different quantities.",
        ],
    )
    save(OUT / "SUMMARY152.json", out)
    save(D / "COST152.json", out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "run", "summarize"])
    args = ap.parse_args()
    if args.stage == "prepare":
        p = prepare()
        print(json.dumps({"planned": len(p["cells"])}))
        return
    p = read(OUT / "PLAN152.json")
    verify(p)
    if args.stage == "run":
        pending = [
            c for c in p["cells"] if not (OUT / "cells" / (c["id"] + ".json")).exists()
        ]
        setup = warm_model_cache(p, len(pending)) if pending else None
        for c in p["cells"]:
            r = run_one(c, p, setup)
            print(json.dumps({"cell": c["id"], "status": r["status"]}), flush=True)
            if r["status"] != "COMPLETED":
                raise RuntimeError("cost cell failed; preserve receipt and diagnose")
        verify(p)
    s = summary(p)
    print(
        json.dumps({k: v for k, v in s.items() if k not in ("pairs", "source_locks")}),
        flush=True,
    )


if __name__ == "__main__":
    main()
