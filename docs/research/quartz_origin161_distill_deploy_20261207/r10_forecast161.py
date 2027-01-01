#!/usr/bin/env python3
"""R10 compute forecast for the Origin161 coding loop, from recorded receipts only.

Native CPU (science): Origin160 command receipts (cost160/*.json) scaled by the Origin161 design; U
extraction from the R06 receipts (CPU per opened position, by lane, scaled by the candidate counts);
GPU from the R05/R06 pilot receipts scaled by models, steps and actions. Publication and backup are
not science compute and are forecast separately from the R01-R09 checkpoint receipts.
"""

import glob
import json
import math

import engine161 as E

ARMS = dict(
    L=(2, 4, 8, 16, 32, 64, 128),
    LW=(2, 4, 8, 16, 32),
    KS=(2, 4, 8, 16, 32),
    KSW=(2, 4, 8, 16, 32),
)
SEEDS = 3
CAP = 32768


def receipts160():
    out = {}
    for p in glob.glob(str(E.RUN160 / "cost160" / "*.json")):
        d = json.load(open(p))
        if d.get("command") in (None, "train sweep", "train selector"):
            continue
        out.setdefault(d["command"], []).append(d["cost"]["whole_command_cpu_s"])
    return out


def main():
    r160 = receipts160()
    frontier_r4096 = min(r160["frontier"])  # the 4,096-row run (15 models per lane)
    per_model_lane = frontier_r4096 / (15 * 23)
    upward = E.read(E.RUN / "theory161" / "UPWARD161.json")
    kappa = {
        h: upward["family_macro"][h]["iteration_cost_ratio"] for h in ("64", "128")
    }
    models = sum(len(w) for w in ARMS.values()) * SEEDS
    wide = SEEDS * (kappa["64"] - 1 + kappa["128"] - 1)
    c07 = per_model_lane * 23 * (models + wide)
    # U extraction: CPU per opened position on the six pilot lanes, applied to the 17 remaining lanes
    cand = E.read(E.RUN / "theory161" / "UNLABELED161.json")["lanes"]
    pilot = ("chess", "gravity_connect4", "go9_cn", "gomoku9", "hex5", "tictactoe")
    rates = {}
    for lane in pilot:
        d = E.read(E.RUN / "learning161" / "unlabeled" / lane / "U161.json")
        rates[lane] = d["allin_cpu_ns"] / 1e9 / max(1, d["stats"]["opened"])
    rate_hi = max(rates.values())
    remaining = [l for l in cand if l not in pilot]
    c03 = sum(
        min(CAP, cand[l]["u"])
        * rate_hi
        * (2.0 if E.family(l) == "go" and "19" in l else 1.0)
        for l in remaining
    )
    native = dict(
        C02_identity=2
        * max(
            r160["identity"]
        ),  # V, V2, robust-only, resident-only cells (Origin160: 7 binaries)
        C03_unlabelled=c03,
        C05_timing=2 * max(r160["timing"]),
        C06_regime=2 * max(r160["regime"]),
        C07_frontier=c07,
        C08_gate=max(r160["identity"]),
        C09_games=1.5 * max(r160["games"]),
    )
    # GPU: pilot receipts -> per (models x steps x action factor) cost
    gpu_lane = {}
    for tag in ("pilot_r05", "pilot_r06"):
        for p in glob.glob(str(E.RUN / "learning161" / tag / "*" / "TRAIN161.json")):
            d = json.load(open(p))
            gpu_lane[(tag, d["lane"])] = dict(
                gpu=d["cost"]["gpu_wall_s"],
                u=d["unlabelled_rows"],
                A=d["actions"],
                updates=d["optimizer_updates"],
            )
    per_update = {
        k: v["gpu"] / v["updates"] for k, v in gpu_lane.items() if k[0] == "pilot_r06"
    }
    chess_rate = max(
        (v for (t, l), v in per_update.items() if l in ("chess",)), default=None
    )
    other_rate = max(v for (t, l), v in per_update.items() if l != "chess")
    gpu = 0.0
    for lane, c in cand.items():
        u = min(CAP, c["u"])
        steps_l = 200 * math.ceil(4096 / 256)
        steps_k = 200 * math.ceil((4096 + u) / 256)
        updates = steps_l * SEEDS * (
            len(ARMS["L"]) + len(ARMS["LW"])
        ) + steps_k * SEEDS * (len(ARMS["KS"]) + len(ARMS["KSW"]))
        rate = chess_rate if E.family(lane) == "chess" and chess_rate else other_rate
        gpu += updates * rate
    value = dict(
        schema="origin161_forecast/v1",
        native_cpu_s=native,
        native_total_cpu_s=sum(native.values()),
        cpu_cap_s=40000,
        gpu_s=gpu,
        gpu_rates_per_update=dict(chess=chess_rate, other_max=other_rate),
        c07_models_per_lane=models,
        c07_per_model_lane_cpu_s=per_model_lane,
        kappa=kappa,
        u_rate_cpu_s_per_position=rates,
        receipts160=r160,
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "theory161" / "FORECAST161.json", value)
    print(
        "FORECAST161",
        json.dumps(
            dict(
                native={k: round(v) for k, v in native.items()},
                total=round(value["native_total_cpu_s"]),
                gpu=round(gpu),
            )
        ),
    )


if __name__ == "__main__":
    main()
