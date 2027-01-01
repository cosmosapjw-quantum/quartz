#!/usr/bin/env python3
"""Origin165 R02 probe: verify exact D4 spatial dihedral gauge invariance on go9_cn and go13_cn
(preserving Black/White identity and komi = 7.5) and calibrate Free-Energy pass-stopping barrier."""

import gzip
import json

import numpy as np

import engine165 as E


def d4_move(m, size, g):
    if m == size * size:
        return m
    r, c = divmod(int(m), size)
    if g & 4:
        r, c = c, r
    if g & 2:
        r = size - 1 - r
    if g & 1:
        c = size - 1 - c
    return r * size + c


def main():
    E.protocol_log("lifetime")
    E.bind_binary(
        E.BINARY164,
        E.BINARY164_SHA,
        kernel="transposed",
        extra_env={"QUARTZ161_V2": "1"},
    )
    nat = E.Native(E.RUN / "theory165" / "probe_d4_r02.jsonl")
    out = dict(
        schema="origin165_r02_pass_barrier_d4/v1",
        lanes={},
        producer_sha256=E.sha(__file__),
    )
    try:
        for lane, size, ply_end in (("go9_cn", 9, 55), ("go13_cn", 13, 110)):
            rows = json.load(
                gzip.open(E.OUT159 / "data" / lane / "calibration.rows.json.gz", "rt")
            )[:32]
            cal = np.load(E.OUT159 / "data" / lane / "calibration.npz")
            leg_violations = 0
            term_violations = 0
            orbit_distinct = []
            for idx, row in enumerate(rows):
                st0 = nat.open(lane, row["history"], features=True)
                leg0 = {e["move_id"] for e in st0["legal"]}
                # Test double-pass terminal area score invariance under D4
                st0_p1 = nat.step(size * size, features=False)
                st0_p2 = (
                    nat.step(size * size, features=False)
                    if not st0_p1["terminal"]
                    else st0_p1
                )
                out0_b = st0_p2["outcome_black"]
                nat.forget()
                xs = []
                for g in range(8):
                    hg = [d4_move(m, size, g) for m in row["history"]]
                    stg = nat.open(lane, hg, features=True)
                    legg = {e["move_id"] for e in stg["legal"]}
                    if legg != {d4_move(m, size, g) for m in leg0}:
                        leg_violations += 1
                    xs.append(tuple(round(float(v), 5) for v in stg["x256"][:32]))
                    sg1 = nat.step(size * size, features=False)
                    sg2 = (
                        nat.step(size * size, features=False)
                        if not sg1["terminal"]
                        else sg1
                    )
                    if sg2["outcome_black"] != out0_b:
                        term_violations += 1
                    nat.forget()
                orbit_distinct.append(len(set(xs)))

            # Check pass mass distribution in cal 0..127 (strictly calibration split)
            c_rows = json.load(
                gzip.open(E.OUT159 / "data" / lane / "calibration.rows.json.gz", "rt")
            )[:128]
            plys = np.array([len(r["history"]) for r in c_rows])
            pass_id = size * size
            leg = cal["legal"][:128]
            pol = cal["policy"][:128]
            pass_p = (pol * (leg == pass_id)).sum(1)
            mid = plys < ply_end
            end = plys >= ply_end
            out["lanes"][lane] = dict(
                board_size=size,
                ply_end=ply_end,
                states_checked=len(rows),
                d4_transforms_checked=len(rows) * 8,
                d4_legality_violations=leg_violations,
                d4_terminal_area_score_violations=term_violations,
                mean_distinct_x_per_orbit=float(np.mean(orbit_distinct)),
                cal128_midgame_count=int(mid.sum()),
                cal128_endgame_count=int(end.sum()),
                cal128_midgame_pass_gt_020=int((pass_p[mid] >= 0.20).sum())
                if mid.any()
                else 0,
                cal128_midgame_pass_mean=float(pass_p[mid].mean())
                if mid.any()
                else 0.0,
                cal128_endgame_pass_mean=float(pass_p[end].mean())
                if end.any()
                else 0.0,
                barrier_params=dict(
                    tau_pass=0.20, margin_delta=1.5, lambda_pass=0.5, lambda_side=2.0
                ),
            )
    finally:
        nat.close()
    out["all_d4_exact"] = all(
        v["d4_legality_violations"] == 0 and v["d4_terminal_area_score_violations"] == 0
        for v in out["lanes"].values()
    )
    E.write(E.RUN / "theory165" / "PASS_BARRIER_MODEL165.json", out)
    print(
        "R02_D4_DONE",
        json.dumps(
            {
                k: {
                    kk: vv for kk, vv in v.items() if "violations" in kk or "mean" in kk
                }
                for k, v in out["lanes"].items()
            },
            indent=2,
        ),
    )


if __name__ == "__main__":
    main()
