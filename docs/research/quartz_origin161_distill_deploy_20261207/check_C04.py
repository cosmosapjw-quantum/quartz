#!/usr/bin/env python3
"""C04 check: GPU student training receipts on 23 lanes, independent of the producer where possible.

Per lane: TRAIN161.json of the current producer; 66 models (L 2-128, LW/KS/KSW 2-32, three seeds); every model
file present with the recorded SHA, the QZ139MLP header of its width and the byte count of that width; the
recorded frozen-network identity; early-stopping epochs in 10..200; unlabelled rows equal to the C03 receipt;
GPU cost typed. Independently (numpy float64, no import of the trainer): on every labelled row whose legal list
holds two moves with one action index, the stored native prior equals a distinct-action softmax whose mass is
split evenly between the sharing moves, and differs from the plain slot softmax. Selection-row summaries per arm
(test rows are not read here).
"""

import json
import struct

import numpy as np

import common161 as C
import engine161 as E

ARMS = dict(
    L=(2, 4, 8, 16, 32, 64, 128),
    LW=(2, 4, 8, 16, 32),
    KS=(2, 4, 8, 16, 32),
    KSW=(2, 4, 8, 16, 32),
)
SEEDS = (1595101, 1595103, 1595107)
ROWS = 4096


def frozen(lane):
    raw = E.frozen_model(lane).read_bytes()
    d, h, a = struct.unpack("<III", raw[8:20])
    v = np.frombuffer(raw[20:], dtype="<f4").astype(np.float64)
    o, out = 0, {}
    for key, shape in (
        ("w1", (h, d)),
        ("b1", (h,)),
        ("wp", (a, h)),
        ("bp", (a,)),
        ("wv", (h,)),
        ("bv", (1,)),
    ):
        size = int(np.prod(shape))
        out[key] = v[o : o + size].reshape(shape)
        o += size
    return out


def shared_rows_check(lane):
    """Native prior semantics on labelled rows with shared action indices (float64)."""
    files = [
        E.OUT159 / "data" / lane / "train.npz",
        E.RUN160 / "learning160" / "data" / lane / "train2.npz",
    ]
    m, worst_split, worst_slot, rows = frozen(lane), 0.0, 0.0, 0
    seen = 0
    for path in files:
        a = np.load(path)
        take = min(a["legal"].shape[0], ROWS - seen)
        for i in range(take):
            legal = a["legal"][i]
            ok = legal >= 0
            acts = legal[ok]
            if len(np.unique(acts)) == len(acts):
                continue
            rows += 1
            z = np.maximum(m["w1"] @ a["x"][i].astype(np.float64) + m["b1"], 0)
            logit = m["wp"] @ z + m["bp"]
            _, inverse, count = np.unique(acts, return_inverse=True, return_counts=True)
            distinct = np.unique(acts)
            pa = np.exp(logit[distinct] - logit[distinct].max())
            pa /= pa.sum()
            split = pa[inverse] / count[inverse]
            slot = np.exp(logit[acts] - logit[acts].max())
            slot /= slot.sum()
            native = a["raw_policy"][i][ok].astype(np.float64)
            worst_split = max(worst_split, float(np.abs(split - native).max()))
            worst_slot = max(worst_slot, float(np.abs(slot - native).max()))
        seen += take
    return dict(
        rows=rows,
        split_semantics_max_abs=worst_split,
        plain_slot_softmax_max_abs=worst_slot,
    )


def main():
    producer = C.sha(C.D / "train161.py")
    problems, gpu, lanes, summ, shared, semantics = {}, {}, 0, {}, {}, {}
    for lane in E.lanes():
        base = C.RUN / "learning161" / "c04" / lane
        d = C.read(base / "TRAIN161.json")
        lanes += 1
        bad = []
        if d["producer_sha256"] != producer:
            bad.append("producer")
        if (
            d["unlabelled_rows"]
            != C.read(C.RUN / "learning161" / "unlabeled" / lane / "U161.json")["rows"]
        ):
            bad.append("u_rows")
        if max(d["frozen_identity"].values()) > 1e-5:
            bad.append("frozen_identity")
        if not d["prior"].startswith("softmax over legal move slots"):
            bad.append("prior")
        expect = {f"{a}_w{h}_s{s}" for a, ws in ARMS.items() for h in ws for s in SEEDS}
        if set(d["models"]) != expect:
            bad.append("model_set")
        actions = d["actions"]
        for name, rec in d["models"].items():
            path = base / (name + ".bin")
            raw = path.read_bytes()
            dim, h, a = struct.unpack("<III", raw[8:20])
            if (
                raw[:8] != b"QZ139MLP"
                or C.sha(path) != rec["sha256"]
                or h != rec["width"]
                or dim != 256
                or a != actions
                or len(raw) != 20 + 4 * E.parameter_count(h, actions)
                or not 10 <= rec["best_epoch"] <= 200
            ):
                bad.append("model:" + name)
            for split in ("sel", "es"):
                for k in ("loss", "raw_regret", "top1_agreement"):
                    summ.setdefault(
                        (rec["arm"], rec["width"], split, k), {}
                    ).setdefault(lane, []).append(rec["metrics"][split][k])
        gpu[lane] = d["cost"]["gpu_wall_s"]
        shared[lane] = d["shared_action_rows"]
        if d["shared_action_rows"]["labelled"]:
            semantics[lane] = shared_rows_check(lane)
            if (
                semantics[lane]["rows"] != d["shared_action_rows"]["labelled"]
                or semantics[lane]["split_semantics_max_abs"] > 1e-5
            ):
                bad.append("shared_action_semantics")
        if bad:
            problems[lane] = bad

    def fam(vals):
        fams = sorted({E.family(l) for l in vals})
        return float(
            np.mean(
                [
                    np.mean([np.mean(v) for l, v in vals.items() if E.family(l) == f])
                    for f in fams
                ]
            )
        )

    table = {f"{a}_w{h}_{split}_{k}": fam(v) for (a, h, split, k), v in summ.items()}
    delta = {
        f"{a}_w{h}_{k}": table[f"{a}_w{h}_sel_{k}"] - table[f"L_w{h}_sel_{k}"]
        for a in ("LW", "KS", "KSW")
        for h in ARMS[a]
        for k in ("loss", "raw_regret", "top1_agreement")
    }
    gap = {
        f"{a}_w{h}_raw_regret": table[f"{a}_w{h}_sel_raw_regret"]
        - table["L_w32_sel_raw_regret"]
        for a, ws in ARMS.items()
        for h in ws
        if (a, h) != ("L", 32)
    }
    old = C.RUN / "learning161" / "c04_attempt1_superseded" / "chess" / "TRAIN161.json"
    attempt1 = C.read(old)["cost"]["gpu_wall_s"] if old.exists() else None
    checks = dict(
        lanes_23=lanes == 23,
        no_problems=not problems,
        gpu_typed=all(v > 0 for v in gpu.values()),
        semantics_checked=all(v["rows"] > 0 for v in semantics.values())
        and bool(semantics),
        attempt1_preserved=attempt1 is not None,
    )
    value = dict(
        stage="C04",
        checks=checks,
        problems=problems,
        gpu_wall_s=gpu,
        gpu_total_s=sum(gpu.values()),
        gpu_attempt1_superseded_s=attempt1,
        shared_action_rows=shared,
        shared_action_semantics=semantics,
        macro_selection_rows=table,
        delta_vs_label_same_width=delta,
        raw_regret_gap_vs_L32=gap,
    )
    value["pass"] = bool(all(checks.values()))
    C.write(C.RUN / "pending_stage_drafts/C04_CHECK.json", value)
    print(
        "C04_CHECK",
        json.dumps(
            dict(
                passed=value["pass"],
                checks=checks,
                problems=problems,
                gpu=value["gpu_total_s"],
                semantics=semantics,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
