#!/usr/bin/env python3
"""Prospective fixed-feature optimizer -> real native MCTS consumer bridge."""

from pathlib import Path
import argparse
import copy
import functools
import hashlib
import os
import statistics
import time

for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_name] = "1"
import numpy as np

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
RUN = ROOT.parent / "quartz_origin158_variance_reuse_run_20261206"
OUT = RUN / "head_deploy158"
PLAN = D / "HEAD_DEPLOY_PLAN158.json"
CONTRACT = D / "HEAD_DEPLOY_CONTRACT158.json"
ARMS = ("uniform4", "cv_adaptive1")
MODES = ("fixed", "cpu")


@functools.lru_cache(maxsize=1)
def api():
    import research158 as e
    import head158 as h

    return e, h


def project_policy(w, shape):
    """The only float64 -> float32 cast used to create the deployed policy."""
    value = np.asarray(w)
    if value.dtype != np.dtype("<f8") or value.shape != tuple(shape) or len(shape) != 2:
        raise ValueError("native final-weight shape or float64 representation changed")
    if not np.isfinite(value).all():
        raise ValueError("nonfinite native final weight")
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.ascontiguousarray(value, dtype="<f4")
    if not np.isfinite(result).all():
        raise ValueError("final weight cannot be represented as finite float32")
    return result


def parameter_hashes(net):
    result = {}
    for name, tensor in net.state_dict().items():
        value = np.ascontiguousarray(tensor.detach().cpu().numpy())
        result[name] = dict(
            shape=list(value.shape),
            dtype=value.dtype.str,
            sha256=hashlib.sha256(value.tobytes()).hexdigest(),
        )
    return result


def verify_component(record):
    e, _ = api()
    path = Path(record["path"])
    if e.sha(path) != record["sha256"] or path.stat().st_size != record["bytes"]:
        raise ValueError("changed deployment component: " + str(path))


def freeze():
    e, h = api()
    e.guard()
    h.verify_plan()
    value = dict(
        schema="origin158_head_deployment_plan/v1",
        contract=e.identity(CONTRACT),
        engine_plan=e.identity(e.PLAN),
        head_plan=e.identity(h.PLAN),
        complete_command_launcher=e.identity(RUN / "launch158.py"),
        command_argv={
            name: e.identity(RUN / (name + ".argv.json"))
            for name in (
                "head_deploy_prepare",
                "head_deploy_roots",
                "head_deploy_summary",
            )
        },
        cost_contract="Every scientific command is executed by the bound launch158 wrapper: whole process imports/setup/serialization plus waited descendants and launcher CPU once; nested preparation/lane clocks are descriptive, never added again",
        sources={
            name: e.sha(D / name)
            for name in ("head_deploy158.py", "test_head_deploy158.py")
        },
        contract_value=e.read(CONTRACT),
        freeze_scope="secondary construction fixed before head outputs or root outcomes; no primary producer edits",
    )
    e.write(PLAN, value, immutable=True)
    print("HEAD_DEPLOY_PLAN158", e.sha(PLAN), flush=True)


def guard():
    e, h = api()
    e.guard()
    h.verify_plan()
    plan = e.read(PLAN)
    for name, digest in plan["sources"].items():
        if e.sha(D / name) != digest:
            raise ValueError("changed deployment producer: " + name)
    for key in ("contract", "engine_plan", "head_plan", "complete_command_launcher"):
        verify_component(plan[key])
    for record in plan["command_argv"].values():
        verify_component(record)
    if plan["contract_value"] != e.read(CONTRACT):
        raise ValueError("changed deployment contract")
    return plan


def verify_model(record):
    e, h = api()
    for key in (
        "model",
        "initial_model",
        "head_receipt",
        "head_weights",
        "head_input_meta",
    ):
        verify_component(record[key])
    receipt = e.read(record["head_receipt"]["path"])
    if (
        receipt["status"] != "completed"
        or receipt["plan_sha256"] != e.sha(h.PLAN)
        or receipt["cell"]["arm"] != record["arm"]
        or receipt["cell"]["mode"] != record["mode"]
        or receipt["cell"]["window"] != 0
        or receipt["cell"]["input_key"] != record["lane"] + "/" + str(record["seed"])
        or receipt["weights"] != record["head_weights"]
    ):
        raise ValueError("deployed model no longer bound to prospective head cell")
    if not record["unchanged_hidden_and_value"]:
        raise ValueError("hidden or value parameters changed")
    meta = e.read(record["head_input_meta"]["path"])
    if (
        meta["lane"] != record["lane"]
        or meta["seed"] != record["seed"]
        or meta["initial_model"] != record["initial_model"]
        or receipt["native"]["input_id"] != meta["npz"]["sha256"]
    ):
        raise ValueError("head receipt/export/initial network binding differs")


def bind_deployment(row, source):
    """A valid but unrelated receipt cannot establish this observed model."""
    if any(
        row[key] != source[key]
        for key in ("lane", "family", "seed", "mode", "arm", "model")
    ):
        raise ValueError("observed root consumer differs from deployment source")
    if source["window"] != 0:
        raise ValueError("deployment source uses a nonprospective window")


def prepare():
    e, h = api()
    guard()
    e.require_mixture_freeze()
    destination = OUT / "INPUTS158.json"
    if destination.exists():
        old = e.read(destination)
        if old["plan_sha256"] != e.sha(PLAN):
            raise ValueError("changed deployment preparation plan")
        for row in old["models"]:
            verify_model(row)
        return old
    manifest = e.read(h.OUT / "INPUTS158.json")
    if manifest["plan_sha256"] != e.sha(h.PLAN) or len(manifest["inputs"]) != 69:
        raise ValueError("head input manifest not complete")
    for mode in MODES:
        timing = e.read(h.OUT / (mode.upper() + "_TIMING158.json"))
        if timing["status"] != "completed" or len(timing["invocations"]) != 1656:
            raise ValueError("head timing panel not complete")
    torch = e.L.torch_runtime()
    records, lifetimes = [], []
    start = time.process_time_ns()
    for lane in e.lanes():
        native = e.Native(OUT / "logs/prepare" / f"{lane}.jsonl")
        try:
            for item in [x for x in manifest["inputs"] if x["lane"] == lane]:
                for key in ("npz", "meta", "initial_model", "binary_input"):
                    verify_component(item[key])
                meta = e.read(item["meta"]["path"])
                with np.load(item["npz"]["path"], allow_pickle=False) as archive:
                    shape = archive["W0"].shape
                actions = shape[0]
                initial = e.L.load_net(item["initial_model"]["path"], actions)
                initial_hashes = parameter_hashes(initial)
                if tuple(initial.policy.weight.shape) != (actions, shape[1] - 1):
                    raise ValueError(
                        "initial network and exported head geometry differ"
                    )
                if meta["initial_model"] != item["initial_model"]:
                    raise ValueError("input metadata initial model changed")
                for mode in MODES:
                    for arm in ARMS:
                        path = (
                            h.OUT
                            / "runs"
                            / mode
                            / "0"
                            / item["key"]
                            / (arm + ".receipt.json")
                        )
                        receipt = e.read(path)
                        if (
                            receipt["status"] != "completed"
                            or receipt["plan_sha256"] != e.sha(h.PLAN)
                            or receipt["input_sha256"] != item["binary_input"]["sha256"]
                            or receipt["cell"]["input_key"] != item["key"]
                            or receipt["cell"]["mode"] != mode
                            or receipt["cell"]["arm"] != arm
                            or receipt["cell"]["window"] != 0
                        ):
                            raise ValueError(
                                "head cell identity mismatch before deployment"
                            )
                        for key in ("weights", "summary", "trace"):
                            verify_component(receipt[key])
                        weights = np.fromfile(
                            receipt["weights"]["path"], dtype="<f8"
                        ).reshape(shape)
                        projected = project_policy(weights, shape)
                        net = copy.deepcopy(initial)
                        with torch.no_grad():
                            net.policy.weight.copy_(
                                torch.from_numpy(projected[:, :-1].copy())
                            )
                            net.policy.bias.copy_(
                                torch.from_numpy(projected[:, -1].copy())
                            )
                        after = parameter_hashes(net)
                        preserved = {
                            k: v
                            for k, v in initial_hashes.items()
                            if not k.startswith("policy.")
                        }
                        if preserved != {
                            k: v
                            for k, v in after.items()
                            if not k.startswith("policy.")
                        }:
                            raise ValueError(
                                "deployment changed hidden/value parameters"
                            )
                        reconstructed = np.concatenate(
                            (
                                net.policy.weight.detach().numpy(),
                                net.policy.bias.detach().numpy()[:, None],
                            ),
                            axis=1,
                        )
                        if reconstructed.tobytes() != projected.tobytes():
                            raise ValueError(
                                "projected float32 policy was not installed exactly"
                            )
                        model = (
                            OUT
                            / "models"
                            / mode
                            / lane
                            / str(item["seed"])
                            / (arm + ".bin")
                        )
                        e.write_model(model, net, actions)
                        root = e.roots(lane, "calibration")[0]
                        native.open(
                            lane,
                            root["history"],
                            root["initial_options"],
                            features=True,
                        )
                        e.L.same_state(native.state, root["state"])
                        response = native.search(
                            e.ARMS["F"],
                            model,
                            1,
                            e.seed("head-inference", lane, item["seed"], mode, arm),
                            resource="fixed_logical",
                        )
                        inference = e.L.check_inference(net, native.state, response)
                        record = dict(
                            lane=lane,
                            family=e.family(lane),
                            seed=item["seed"],
                            mode=mode,
                            arm=arm,
                            model=e.identity(model),
                            initial_model=item["initial_model"],
                            head_receipt=e.identity(path),
                            head_weights=receipt["weights"],
                            head_input_meta=item["meta"],
                            window=0,
                            inference=inference,
                            original_parameters=initial_hashes,
                            deployed_parameters=after,
                            unchanged_hidden_and_value=True,
                            cast="single finitefloat64 tofloat32",
                            policy_max_abs_rounding=float(
                                np.max(np.abs(weights - projected.astype("<f8")))
                            ),
                        )
                        e.write(
                            model.with_suffix(".deploy.json"), record, immutable=True
                        )
                        records.append(record)
        finally:
            life = native.close()
            lifetimes.append(dict(lane=lane, **life))
        if life["exit_code"] != 0:
            raise ValueError("deployment inference process did not exit cleanly")
        print("HEAD_DEPLOY_PREPARE158", lane, 12, flush=True)
    if len(records) != 276:
        raise ValueError("deployment model count changed")
    value = dict(
        schema="origin158_head_deployment_inputs/v1",
        plan_sha256=e.sha(PLAN),
        engine_inputs=e.identity(e.INPUTS),
        head_inputs=e.identity(h.OUT / "INPUTS158.json"),
        fixed_timing=e.identity(h.OUT / "FIXED_TIMING158.json"),
        cpu_timing=e.identity(h.OUT / "CPU_TIMING158.json"),
        models=records,
        native_lifetimes=lifetimes,
        inference_queries=276,
        allin_cpu_ns_before_save=time.process_time_ns()
        - start
        + sum(x["cpu_ns"] for x in lifetimes),
        inference_is_validation_not_reference_query=True,
    )
    e.write(destination, value, immutable=True)
    return value


def typed_choice(proxy, action):
    rows = {(x["move_id"], x["policy_idx"]): x for x in proxy["typed"]}
    if len(rows) != len(proxy["typed"]):
        raise ValueError("duplicate typed reference action")
    key = (action["move_id"], action["policy_idx"])
    if key not in rows:
        raise ValueError("native chosen action not in the exact typed reference")
    row = rows[key]
    regret = proxy["qstar"] - row["qhat"]
    if not np.isfinite(regret) or regret < -1e-12:
        raise ValueError("invalid named reference regret")
    return float(regret), bool(row["imputed"])


def run_lane(lane):
    e, _ = api()
    guard()
    inputs_path = OUT / "INPUTS158.json"
    inputs = e.read(inputs_path)
    if inputs["plan_sha256"] != e.sha(PLAN):
        raise ValueError("deployment input plan differs")
    destination = OUT / "roots" / (lane + ".json.gz")
    if destination.exists():
        old = e.read(destination)
        if old["plan_sha256"] != e.sha(PLAN) or old["inputs_sha256"] != e.sha(
            inputs_path
        ):
            raise ValueError("completed deployment root diagnostic changed")
        verify_component(old["reference_artifact"])
        if len(old["records"]) != 96:
            raise ValueError("completed deployment record count changed")
        return dict(lane=lane, records=96, reused=True)
    reference_path = e.OUT / "root_diagnostics" / (lane + ".json.gz")
    reference = e.read(reference_path)
    if (
        reference["plan_sha256"] != e.sha(e.PLAN)
        or reference["inputs_sha256"] != e.sha(e.INPUTS)
        or reference["reference_queries"] != 8
    ):
        raise ValueError("shared reference provenance differs")
    roots = e.roots(lane, "test")
    references = {row["root_id"]: row for row in reference["references"]}
    if set(references) != {root["id"] for root in roots} or len(references) != 8:
        raise ValueError("shared reference root IDs differ")
    for reference_row in references.values():
        if reference_row["model"]["sha256"] != e.sha(e.frozen_model(lane)):
            raise ValueError("named frozen teacher model changed")
    lookup = {
        (x["mode"], x["seed"], x["arm"]): x
        for x in inputs["models"]
        if x["lane"] == lane
    }
    if len(lookup) != 12:
        raise ValueError("deployment model coverage incomplete")
    start, wall = time.process_time_ns(), time.perf_counter_ns()
    records, lives = [], []
    for mode in MODES:
        for sd in e.SEEDS:
            # Pair order is fixed from lane/seed/resource, never from an outcome.
            order = (
                ARMS
                if (e.lanes().index(lane) + e.SEEDS.index(sd) + MODES.index(mode)) % 2
                == 0
                else ARMS[::-1]
            )
            for arm in order:
                model_record = lookup[mode, sd, arm]
                verify_model(model_record)
                model = Path(model_record["model"]["path"])
                native = e.Native(
                    OUT / "logs/roots" / f"{lane}-{sd}-{mode}-{arm}.jsonl"
                )
                try:
                    for root in roots:
                        native.open(
                            lane,
                            root["history"],
                            root["initial_options"],
                            features=True,
                        )
                        e.L.same_state(native.state, root["state"])
                        proxy = references[root["id"]]["proxy"]
                        answers = []
                        for horizon in range(1, 4):
                            response = native.search(
                                e.ARMS["F"],
                                model,
                                16,
                                e.seed("head-deploy", lane, sd, mode, root["id"]),
                            )
                            regret, imputed = typed_choice(proxy, response["chosen"])
                            answers.append(
                                dict(
                                    horizon=horizon,
                                    search=response,
                                    proxy_regret=regret,
                                    chosen_reference_imputed=imputed,
                                )
                            )
                        records.append(
                            dict(
                                lane=lane,
                                family=e.family(lane),
                                seed=sd,
                                mode=mode,
                                arm=arm,
                                root_id=root["id"],
                                model=model_record["model"],
                                deployment_receipt=e.identity(
                                    model.with_suffix(".deploy.json")
                                ),
                                answers=answers,
                                primary_horizon=3,
                                paid_horizons=3,
                                primary_proxy_regret=answers[2]["proxy_regret"],
                                reference_visited_fraction=proxy["visited_fraction"],
                                alias_floor=proxy["alias_floor"],
                            )
                        )
                finally:
                    life = native.close()
                    lives.append(dict(mode=mode, seed=sd, arm=arm, **life))
    if len(records) != 96 or any(x["exit_code"] != 0 for x in lives):
        raise ValueError("head deployment root experiment did not complete cleanly")
    value = dict(
        schema="origin158_head_deployed_root_lane/v1",
        plan_sha256=e.sha(PLAN),
        inputs_sha256=e.sha(inputs_path),
        lane=lane,
        family=e.family(lane),
        reference_artifact=e.identity(reference_path),
        reference_roots=8,
        new_reference_queries=0,
        records=records,
        consumer_queries=288,
        lifetimes=lives,
        all_setup_warmups_paid=True,
        allin_cpu_ns_before_save=time.process_time_ns()
        - start
        + sum(x["cpu_ns"] for x in lives),
        wall_ns_before_save=time.perf_counter_ns() - wall,
    )
    e.write(destination, value, immutable=True)
    print("HEAD_DEPLOY_ROOT158", lane, 96, flush=True)
    return dict(lane=lane, records=96)


def aggregate(rows):
    """Keep the prospective roots -> seed -> lane -> family hierarchy."""
    if not rows:
        return dict(
            value=None, families={}, family_coverage=0, eligible_six_family=False
        )
    seed_values = {}
    for row in rows:
        seed_values.setdefault((row["family"], row["lane"], row["seed"]), []).append(
            row["gain"]
        )
    lane_values = {}
    for (family, lane, _), values in seed_values.items():
        lane_values.setdefault((family, lane), []).append(statistics.mean(values))
    family_values = {}
    for (family, _), values in lane_values.items():
        family_values.setdefault(family, []).append(statistics.mean(values))
    means = {
        family: statistics.mean(values)
        for family, values in sorted(family_values.items())
    }
    return dict(
        value=statistics.mean(means.values()),
        families=means,
        family_coverage=len(means),
        eligible_six_family=len(means) == 6,
    )


def summarize():
    e, _ = api()
    guard()
    rows, artifacts, references, records = [], [], [], []
    for lane in e.lanes():
        path = OUT / "roots" / (lane + ".json.gz")
        value = e.read(path)
        if value["plan_sha256"] != e.sha(PLAN) or value["inputs_sha256"] != e.sha(
            OUT / "INPUTS158.json"
        ):
            raise ValueError("deployment summary source changed")
        verify_component(value["reference_artifact"])
        artifact = e.identity(path)
        artifacts.append(artifact)
        references.append(value["reference_artifact"])
        index = {
            (x["mode"], x["seed"], x["root_id"], x["arm"]): x for x in value["records"]
        }
        if len(index) != 96:
            raise ValueError("deployed root records missing or duplicate")
        for row in value["records"]:
            compact = {k: v for k, v in row.items() if k != "answers"}
            compact["artifact"] = artifact
            compact["answers"] = [
                dict(
                    horizon=a["horizon"],
                    chosen=a["search"]["chosen"],
                    proxy_regret=a["proxy_regret"],
                    chosen_reference_imputed=a["chosen_reference_imputed"],
                    evaluator_calls=a["search"]["evaluator_calls"],
                    operation_process_cpu_ns=a["search"]["operation_process_cpu_ns"],
                )
                for a in row["answers"]
            ]
            records.append(compact)
        for mode in MODES:
            for sd in e.SEEDS:
                for root in e.roots(lane, "test"):
                    a = index[mode, sd, root["id"], "cv_adaptive1"]
                    b = index[mode, sd, root["id"], "uniform4"]
                    null = a["model"]["sha256"] == b["model"]["sha256"]
                    verify_component(a["deployment_receipt"])
                    verify_component(b["deployment_receipt"])
                    source_a = e.read(a["deployment_receipt"]["path"])
                    source_b = e.read(b["deployment_receipt"]["path"])
                    verify_model(source_a)
                    verify_model(source_b)
                    bind_deployment(a, source_a)
                    bind_deployment(b, source_b)
                    if source_a["initial_model"] != source_b["initial_model"]:
                        raise ValueError(
                            "paired deployed models do not share the same initial network"
                        )
                    rows.append(
                        dict(
                            mode=mode,
                            lane=lane,
                            family=e.family(lane),
                            seed=sd,
                            root_id=root["id"],
                            consumer="head158:cv_adaptive1_deployed_root",
                            candidate="cv_adaptive1",
                            baseline="uniform4",
                            baseline_proxy_regret=b["primary_proxy_regret"],
                            candidate_proxy_regret=a["primary_proxy_regret"],
                            gain=b["primary_proxy_regret"] - a["primary_proxy_regret"],
                            nullalias=null,
                            candidate_model=a["model"],
                            baseline_model=b["model"],
                            candidate_deployment=a["deployment_receipt"],
                            baseline_deployment=b["deployment_receipt"],
                            candidate_head_receipt=source_a["head_receipt"],
                            baseline_head_receipt=source_b["head_receipt"],
                            candidate_head_weights=source_a["head_weights"],
                            baseline_head_weights=source_b["head_weights"],
                            candidate_initial_model=source_a["initial_model"],
                            baseline_initial_model=source_b["initial_model"],
                            artifact=artifact,
                            shared_reference_artifact=value["reference_artifact"],
                            reference_visited_fraction=a["reference_visited_fraction"],
                            alias_floor=a["alias_floor"],
                            candidate_reference_imputed=a["answers"][2][
                                "chosen_reference_imputed"
                            ],
                            baseline_reference_imputed=b["answers"][2][
                                "chosen_reference_imputed"
                            ],
                        )
                    )
    if len(records) != 2208 or len(rows) != 1104:
        raise ValueError("deployment summary incomplete")
    summaries = []
    for mode in MODES:
        selected = [x for x in rows if x["mode"] == mode]
        nonnull = [x for x in selected if not x["nullalias"]]
        null = [x for x in selected if x["nullalias"]]
        summaries.append(
            dict(
                mode=mode,
                pairs=len(selected),
                nonnull_pairs=len(nonnull),
                null_pairs=len(null),
                all_pairs=aggregate(selected),
                nonnull=aggregate(nonnull),
                null_control=aggregate(null),
            )
        )
    value = dict(
        schema="origin158_head_deployed_root_summary/v1",
        plan=e.identity(PLAN),
        contract=e.identity(CONTRACT),
        inputs=e.identity(OUT / "INPUTS158.json"),
        engine_inputs=e.identity(e.INPUTS),
        head_analysis=e.identity(D / "HEAD_ANALYSIS158.json"),
        artifacts=artifacts,
        shared_reference_artifacts=references,
        expected_consumer_records=2208,
        completed_consumer_records=len(records),
        consumer_queries=6624,
        shared_reference_roots=184,
        new_reference_queries=0,
        reference_correlation="same184 engine-root references",
        derived_models=276,
        fixed_window=0,
        records=records,
        paired_rows=rows,
        summaries=summaries,
        primary_horizon=3,
        all3_horizons_paid=True,
        true_score_error_bound=None,
        unit="dimensionless_named512_reference_proxy_regret",
        aggregation="eightroots -> threeseeds -> equallanes -> equalsixfamilies; modes separate",
        claim="secondary prospective actual-policy deployment and named root proxy; no terminal strength or P2 claim",
    )
    e.write(OUT / "SUMMARY158.json", value, immutable=True)
    print("HEAD_DEPLOY_SUMMARY158", summaries, flush=True)
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["freeze", "prepare", "roots", "summary"])
    parser.add_argument("--workers", type=int, choices=[1, 2], default=1)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze()
    elif args.command == "prepare":
        prepare()
    elif args.command == "summary":
        summarize()
    else:
        e, _ = api()
        e.run_jobs(run_lane, e.lanes(), args.workers)


if __name__ == "__main__":
    main()
