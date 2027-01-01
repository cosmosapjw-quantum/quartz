#!/usr/bin/env python3
"""Origin165 C06 one-pass evaluation across all 23 lanes:
  frozen, repaired (REPAIR16_165 = REPAIR14_INHERITED164 + REPAIR_CN2_165),
  and on REPAIR_CN2_165 (go9_cn, go13_cn): repaired164 + 4 Stage-2 R2_swa seeds
on cal 0-127 and test 0-255 at N in {32, 128} across all 5 root tie rules
(last, prior, q, hybrid, eb) under QUARTZ165_V5_EB=1 (with QUARTZ162_TIE=last
override and QUARTZ164_EB_REPORT=1).

Also computes a clearly segregated own-evaluator diagnostic (64 test roots x 2,048
visits using the Origin165 repaired evaluator on REPAIR_CN2_165), stored separately
in own_ref_diag165/ and NEVER substituted for native gate criteria.
"""

import argparse
import concurrent.futures
import gzip
import json
import multiprocessing
import sys
import time

import numpy as np

import engine165 as E

L = E.L
OUT = E.RUN / "learning165" / "eval165"
DIAG_OUT = E.RUN / "learning165" / "own_ref_diag165"
BUDGETS = (32, 128)
CAL_ROOTS = 128
RULES = ("last", "prior", "q", "hybrid", "eb")
CN_SEEDS = (165101, 165103, 165107, 165109)
ENV = {"QUARTZ165_V5_EB": "1", "QUARTZ162_TIE": "last", "QUARTZ164_EB_REPORT": "1"}


def seed159(*items):
    return L.stable_seed("origin159", *items)


def seed161(*items):
    return L.stable_seed("origin161", *items)


def calibration_set(lane):
    with gzip.open(E.OUT159 / "data" / lane / "calibration.rows.json.gz", "rt") as f:
        rows = json.load(f)[:CAL_ROOTS]
    with gzip.open(E.OUT160 / "reference_cal" / f"{lane}.json.gz", "rt") as f:
        ref = json.load(f)["records"]
    assert [r["id"] for r in ref] == [r["id"] for r in rows]
    return rows, ref


def test_set(lane):
    with gzip.open(E.OUT159 / "data" / lane / "test.rows.json.gz", "rt") as f:
        rows = json.load(f)
    with gzip.open(E.OUT159 / "reference" / f"{lane}.json.gz", "rt") as f:
        ref = json.load(f)["records"]
    assert [r["id"] for r in ref] == [r["id"] for r in rows]
    return rows, ref


def models_of(lane):
    out = [("frozen", str(E.frozen_model(lane)))]
    if lane in E.REPAIR16:
        rep = E.RUN / "models165" / "repaired" / f"{lane}.bin"
        assert rep.is_file(), f"missing repaired model for {lane}"
        out.append(("repaired", str(rep)))
    if lane in E.REPAIR_CN2_165:
        out.append(("repaired164", str(E.repaired164_model(lane))))
        for sd in CN_SEEDS:
            p = E.RUN / "models165" / "stage2" / lane / f"R2_swa_w32_s{sd}.bin"
            assert p.is_file(), f"missing stage2 seed for {lane}: {p}"
            out.append((f"R2_swa_w32_s{sd}", str(p)))
    return out


def run_panel(lane, tag, models, rows, ref, seeder):
    b165 = E.read(E.RUN / "native165" / "BUILD165.json")["sha256"]
    E.bind_binary(E.BINARY165, b165, kernel="transposed", extra_env=ENV)
    shape = (len(models), len(BUDGETS), len(rows))
    out = {f"regret_{r}": np.full(shape, np.nan) for r in RULES}
    out.update({f"chosen_{r}": np.full(shape, -1, dtype=np.int64) for r in RULES})
    out.update(
        regret_visitlast=np.full(shape, np.nan),
        chosen_visitlast=np.full(shape, -1, dtype=np.int64),
        top=np.full(shape, -1, dtype=np.int32),
        tied=np.full(shape, -1, dtype=np.int32),
        overridden=np.zeros(shape, dtype=bool),
        cpu_ns=np.full(shape, -1, dtype=np.int64),
        iterations=np.full(shape, -1, dtype=np.int32),
        raw_value=np.full(shape, np.nan, dtype=np.float32),
        pass_top1=np.zeros(shape, dtype=bool),
    )
    is_go = E.family(lane) == "go"
    pass_id = E.model_identity(E.frozen_model(lane))["n_actions"] - 1 if is_go else -1
    native = E.Native(OUT.parent / "logs" / f"{lane}-{tag}.jsonl")
    try:
        for index, row in enumerate(rows):
            proxy = ref[index]["proxy"]
            qhat = {e["move_id"]: e["qhat"] for e in proxy["typed"]}
            native.open(lane, row["history"], features=False)
            for offset in range(len(models)):
                k = (index + offset) % len(models)
                for j, budget in enumerate(BUDGETS):
                    result = native.fixed(
                        models[k][1], budget, seeder(lane, row["id"], budget)
                    )
                    assert result["memory"]["origin165"]["v5_eb_bundle"] is True
                    rep = result["memory"]["origin162"]["decision"]
                    assert (
                        rep["native"] == result["chosen"]["move_id"]
                        and rep["rule"] == "last"
                    )
                    ov = bool(rep["overridden"])
                    out["chosen_visitlast"][k, j, index] = rep["last"]
                    out["regret_visitlast"][k, j, index] = (
                        proxy["qstar"] - qhat[rep["last"]]
                    )
                    for r in RULES:
                        move = rep["native"] if (r == "last" and ov) else rep[r]
                        out[f"chosen_{r}"][k, j, index] = move
                        out[f"regret_{r}"][k, j, index] = proxy["qstar"] - qhat[move]
                    out["top"][k, j, index] = rep["top"]
                    out["tied"][k, j, index] = rep["tied"]
                    out["overridden"][k, j, index] = ov
                    out["cpu_ns"][k, j, index] = result["cpu_used_at_stop_ns"]
                    out["iterations"][k, j, index] = result["iterations"]
                    out["raw_value"][k, j, index] = float(
                        result["root_evaluation"]["value"]
                    )
                    if is_go:
                        pol = result["root_evaluation"]["policy"]
                        top_m = max(pol, key=lambda e: (e["prob"], -e["move_id"]))[
                            "move_id"
                        ]
                        out["pass_top1"][k, j, index] = top_m == pass_id
            native.forget()
    finally:
        life = native.close()
    return out, life


def eval_lane(lane):
    final = OUT / f"{lane}.npz"
    if final.exists():
        return dict(lane=lane, reused=True)
    E.protocol_log("lifetime")
    models = models_of(lane)
    cal_rows, cal_ref = calibration_set(lane)
    test_rows, test_ref = test_set(lane)
    cpu0 = time.process_time_ns()
    cal, life_cal = run_panel(
        lane,
        "ecal",
        models,
        cal_rows,
        cal_ref,
        lambda l, i, n: seed161("frontier161-cal", l, i, n),
    )
    test, life_test = run_panel(
        lane,
        "etest",
        models,
        test_rows,
        test_ref,
        lambda l, i, n: seed159("eval", l, i, n),
    )
    arrays = {f"cal__{k}": v for k, v in cal.items()}
    arrays.update({f"test__{k}": v for k, v in test.items()})
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.with_name("pending_" + final.name)
    np.savez_compressed(tmp, **arrays)
    tmp.rename(final)
    lives = dict(calibration=life_cal, test=life_test)
    E.write(
        final.with_suffix(".json"),
        dict(
            schema="origin165_evaluation/v1",
            lane=lane,
            family=E.family(lane),
            models=[m[0] for m in models],
            model_shas={m[0]: E.sha(m[1]) for m in models},
            budgets=list(BUDGETS),
            rules=list(RULES),
            switches=ENV,
            override_correction_applied_natively=True,
            calibration_roots=[r["id"] for r in cal_rows],
            calibration_games=[r["game"] for r in cal_rows],
            calibration_plys=[len(r["history"]) for r in cal_rows],
            test_roots=len(test_rows),
            test_games=[r["game"] for r in test_rows],
            test_plys=[len(r["history"]) for r in test_rows],
            lives=lives,
            npz_sha256=E.sha(final),
            producer_sha256=E.sha(__file__),
            allin_cpu_ns=time.process_time_ns()
            - cpu0
            + sum(v["cpu_ns"] for v in lives.values()),
        ),
    )
    print("EVAL165", lane, len(models), flush=True)
    return dict(lane=lane, models=len(models))


def own_ref_diag_lane(lane):
    """Segregated diagnostic: 2,048-visit Origin165 repaired-evaluator reference on test 0-63 of REPAIR_CN2_165."""
    final = DIAG_OUT / f"{lane}.json"
    if final.exists():
        return E.read(final)
    E.protocol_log("lifetime")
    b165 = E.read(E.RUN / "native165" / "BUILD165.json")["sha256"]
    E.bind_binary(
        E.BINARY165, b165, kernel="transposed", extra_env={"QUARTZ165_V5_EB": "1"}
    )
    rows = json.load(gzip.open(E.OUT159 / "data" / lane / "test.rows.json.gz", "rt"))[
        :64
    ]
    rep_bin = str(E.RUN / "models165" / "repaired" / f"{lane}.bin")
    a = np.load(OUT / f"{lane}.npz")
    meta = E.read(OUT / f"{lane}.json")
    k_fz = meta["models"].index("frozen")
    k_r164 = meta["models"].index("repaired164")
    k_rp = meta["models"].index("repaired")
    DIAG_OUT.mkdir(parents=True, exist_ok=True)
    native = E.Native(DIAG_OUT / f"{lane}.jsonl")
    reg_fz, reg_r164, reg_rp = {32: [], 128: []}, {32: [], 128: []}, {32: [], 128: []}
    cpu0 = time.process_time_ns()
    try:
        for i, row in enumerate(rows):
            native.open(lane, row["history"], features=False)
            r = native.fixed(
                rep_bin, 2048, E.seed("ownref165", lane, row["id"]), scores=True
            )
            rv = float(r["root_value"])
            qhat = {
                s["move_id"]: (
                    float(s["q"]) if (s["visits"] > 0 and s["q"] is not None) else rv
                )
                for s in r["root_action_scores"]
            }
            qstar = max(qhat.values())
            for j, n in enumerate(BUDGETS):
                mf = int(a["test__chosen_eb"][k_fz, j, i])
                m164 = int(a["test__chosen_eb"][k_r164, j, i])
                mr = int(a["test__chosen_eb"][k_rp, j, i])
                reg_fz[n].append(qstar - qhat[mf])
                reg_r164[n].append(qstar - qhat[m164])
                reg_rp[n].append(qstar - qhat[mr])
            native.forget()
    finally:
        life = native.close()
    rec = dict(
        schema="origin165_own_evaluator_diagnostic/v1",
        diagnostic_only=True,
        warning="Uses Origin165 repaired evaluator as 2048-visit reference; NEVER substituted for native gates",
        lane=lane,
        roots=64,
        frozen_V5eb_N32=float(np.mean(reg_fz[32])),
        repaired164_V5eb_N32=float(np.mean(reg_r164[32])),
        repaired165_V5eb_N32=float(np.mean(reg_rp[32])),
        diff_vs_frozen_N32=float(np.mean(reg_rp[32]) - np.mean(reg_fz[32])),
        diff_vs_rep164_N32=float(np.mean(reg_rp[32]) - np.mean(reg_r164[32])),
        frozen_V5eb_N128=float(np.mean(reg_fz[128])),
        repaired164_V5eb_N128=float(np.mean(reg_r164[128])),
        repaired165_V5eb_N128=float(np.mean(reg_rp[128])),
        diff_vs_frozen_N128=float(np.mean(reg_rp[128]) - np.mean(reg_fz[128])),
        diff_vs_rep164_N128=float(np.mean(reg_rp[128]) - np.mean(reg_r164[128])),
        allin_cpu_ns=(time.process_time_ns() - cpu0) + life["cpu_ns"],
        life=life,
    )
    E.write(final, rec)
    print(
        f"OWNREF_DIAG165 {lane}: fz32={rec['frozen_V5eb_N32']:.4f} r164_32={rec['repaired164_V5eb_N32']:.4f} "
        f"r165_32={rec['repaired165_V5eb_N32']:.4f} diff_r164={rec['diff_vs_rep164_N32']:+.4f}",
        flush=True,
    )
    return rec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--own-ref", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT.parent / "logs").mkdir(parents=True, exist_ok=True)
    order = sorted(
        E.lanes(),
        key=lambda l: (
            -(
                {"go": 3, "gomoku": 2, "chess": 2}.get(E.family(l), 1)
                * (4 if l in E.REPAIR_CN2_165 else 1)
            )
        ),
    )

    def run():
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers, mp_context=ctx
        ) as pool:
            res = list(pool.map(eval_lane, order))
            diag = (
                list(pool.map(own_ref_diag_lane, list(E.REPAIR_CN2_165)))
                if args.own_ref
                else []
            )
            return dict(eval=res, own_ref_diag=diag)

    value, cost = E.invocation_cost(run)
    if args.own_ref:
        E.write(
            DIAG_OUT / "OWN_REF_DIAG165.json",
            dict(
                schema="origin165_own_evaluator_diagnostic_summary/v1",
                diagnostic_only=True,
                lanes={r["lane"]: r for r in value["own_ref_diag"]},
            ),
        )
    E.write(
        E.RUN / "cost165" / f"evaluate-{time.strftime('%Y%m%dT%H%M%S')}.json",
        dict(
            schema="origin165_command_cost/v1",
            command="evaluate",
            argv=sys.argv[1:],
            workers=args.workers,
            cost=cost,
            result=value["eval"],
        ),
    )
    print("COMMAND165 evaluate", json.dumps(cost), flush=True)


if __name__ == "__main__":
    main()
