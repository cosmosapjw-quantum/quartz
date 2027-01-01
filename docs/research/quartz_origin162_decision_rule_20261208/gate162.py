#!/usr/bin/env python3
"""Origin162 production gate (R08 contract), applied at C08 (G6 pending) and at C09 (G6 measured).

Subjects: lazy buckets (QUARTZ162_LAZY_TT=1), the tie rules hybrid and prior (QUARTZ162_TIE), the V3 bundle
(QUARTZ162_V3=1 = V2 + lazy + hybrid) and the per-lane certified students under V3 (hybrid rule).
Criteria (R08 table, thresholds frozen before data):
  G1 build     clean build from the published head, bit-identical to the C02 executable; full native suite, no failure
  G2 identity  C02 panels (R04 I1-I6 on 1,472 queries; replay on 368 budgeted queries) and R05 E4 (choices under
               `last` equal to the Origin161 C07 decisions)
  G3 quality   test roots, frozen networks: macro candidate - V2 typed regret < 0 at N=32 with upper 95% bound < 0;
               upper bound <= +0.002 at N=128; no family point estimate above +0.002 at either budget
  G4 budget    share of queries above 1.5 x budget <= V2's on the same panel; none above 3 x
  G5 timing    complete query CPU, V2 / candidate, lower 95% bound >= 1.00 at N=32 and N=128
  G6 games     equal CPU per move, every lane, candidate vs V2: score >= 0.50 with lower 95% bound >= 0.45
  G7 rollback  unsetting the switch restores V2 (I2)
Bounds are the ends of the two-sided 95% interval (the frozen estimator states 95% intervals).
Levels (R08): D3 every applicable criterion passes; D2 G1, G2, G7 and G3 or G5 pass with the rest inconclusive;
D1 a criterion failed (blockers named); D0 not applicable.
Reading of R08 section 3 ("C09 can only lower a level, never raise one"): at C08 a planned G6 is pending and counts as
not failed; at C09 a failed G6 lowers the level to D1 and a passed G6 leaves it; a game score cannot lift a level that
another criterion limits. A G6 with no planned games (the prior rule) is inconclusive.
Students (R08): D2 validated on test roots under V3h, CPU saving (kappa = student / L-w32 complete CPU at N=128 below
1 - 0.05) and the pooled student game score against L-w32 under V3 with lower bound >= 0.45; D1 validated without a
CPU saving or with a failed game criterion; D0 no width below 32 validated.
usage: gate162.py c08 | c09
"""

import hashlib
import json
import struct
import sys

import numpy as np

import common162 as C
import engine162 as E

TH = dict(
    g3_N32_upper_max=0.0,
    g3_N128_upper_max=0.002,
    g3_family_max=0.002,
    g5_lower_min=1.0,
    g6_score_min=0.50,
    g6_lower_min=0.45,
    kappa_saving_max=0.95,
)
APPLIES = dict(
    lazy=("G1", "G2", "G4", "G5", "G7"),
    hybrid=("G1", "G2", "G3", "G6", "G7"),
    prior=("G1", "G2", "G3", "G6", "G7"),
    V3=("G1", "G2", "G3", "G4", "G5", "G6", "G7"),
)
GAMES = dict(hybrid="V2hybrid_vs_V2_frozen32", V3="V3_vs_V2_frozen32")
SUBJECT = dict(
    lazy="QUARTZ162_LAZY_TT=1 with QUARTZ161_V2=1",
    hybrid="QUARTZ162_TIE=hybrid with QUARTZ161_V2=1",
    prior="QUARTZ162_TIE=prior with QUARTZ161_V2=1",
    V3="QUARTZ162_V3=1 (V2 + lazy buckets + hybrid rule)",
)
SEEDS = (1595101, 1595103, 1595107)


def level(crit, applies, pending):
    vals = {g: crit.get(g) for g in applies}
    failed = sorted(g for g, v in vals.items() if v is False)
    if failed:
        return "D1", failed
    if all(v is True or (g == "G6" and pending) for g, v in vals.items()):
        return "D3", []
    if all(vals.get(g) is True for g in ("G1", "G2", "G7")) and (
        vals.get("G3") is True or vals.get("G5") is True
    ):
        return "D2", sorted(g for g, v in vals.items() if v is None)
    return "D1", sorted(g for g, v in vals.items() if v is None)


def boot_ratio(num, den, games, tag, replicates=2000):
    """Paired per-root CPU ratio sum(num)/sum(den), game-cluster bootstrap (SHA-256 seeded)."""
    ids, cluster = np.unique(np.asarray(games), return_inverse=True)
    rng = np.random.default_rng(
        int.from_bytes(
            hashlib.sha256(("origin162:gate:" + tag).encode()).digest()[:8], "little"
        )
    )
    draws = rng.integers(0, len(ids), size=(replicates, len(ids)))
    n = np.bincount(cluster, weights=num, minlength=len(ids))
    d = np.bincount(cluster, weights=den, minlength=len(ids))
    boot = n[draws].sum(1) / d[draws].sum(1)
    return dict(
        ratio=float(num.sum() / den.sum()),
        ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
    )


def evaluate(stage):
    build_path = E.RUN / "native162" / "BUILD162_C08.json"
    build = C.read(build_path) if build_path.exists() else None
    c02 = C.read(C.D / "C02_CHECK.json")["panel"]["totals"]
    st = C.read(E.RUN / "learning162" / "STUDENTS162.json")
    e4 = st["identity_E4"]
    fz = C.read(E.RUN / "learning162" / "FROZEN162.json")["effects"]
    tm = C.read(E.RUN / "timing162" / "TIMING162.json")["ratios"]
    rg = C.read(E.RUN / "regime162" / "REGIME162.json")
    games_path = E.RUN / "games162" / "GAMES162.json"
    games = C.read(games_path) if stage == "C09" and games_path.exists() else {}
    q = c02["queries"]
    g1 = (
        None
        if build is None
        else bool(
            build["build_exit"] == 0
            and build["test_exit"] == 0
            and build["tests"]["failed"] == 0
            and build["head_published"]
            and build["sha256"] == build["c02_sha256"]
        )
    )
    e4_ok = e4["mismatches"] == 0 and e4["decisions"] > 0
    replay_ok = (
        c02["replay_control"] == c02["replay_n"]
        and c02["replay_lazy"] == c02["replay_n"]
    )
    g2 = dict(
        lazy=c02["I1"] == q and replay_ok and e4_ok,
        hybrid=all(c02[k] == q for k in ("I2", "I3", "I4", "I6")) and e4_ok,
        prior=all(c02[k] == q for k in ("I2", "I3", "I4", "I6")) and e4_ok,
        V3=all(c02[k] == q for k in ("I1", "I4", "I5")) and replay_ok and e4_ok,
    )
    g3, g3_detail = {}, {}
    for rule in ("hybrid", "prior"):
        a, b = fz[f"{rule}_N32"], fz[f"{rule}_N128"]
        worst = max(max(a["families"].values()), max(b["families"].values()))
        g3[rule] = bool(
            a["value"] < 0
            and a["ci95"][1] < TH["g3_N32_upper_max"]
            and b["ci95"][1] <= TH["g3_N128_upper_max"]
            and worst <= TH["g3_family_max"]
        )
        g3_detail[rule] = dict(
            N32=dict(value=a["value"], ci95=a["ci95"]),
            N128=dict(value=b["value"], ci95=b["ci95"]),
            worst_family_point=worst,
            worst_family=max(
                list(a["families"].items()) + list(b["families"].items()),
                key=lambda kv: kv[1],
            )[0],
        )
    g3["V3"], g3_detail["V3"] = (
        g3["hybrid"],
        dict(
            g3_detail["hybrid"],
            note="V3 - V2 = hybrid - last on the same searches "
            "(lazy buckets are value-identical: I1, I5)",
        ),
    )
    v2, v3 = rg["arms"]["V2"], rg["arms"]["V3"]
    g4 = bool(rg["g4_pass"])
    g5 = dict(
        lazy=bool(
            tm["lazy_process_N32"]["ci95"][0] >= TH["g5_lower_min"]
            and tm["lazy_process_N128"]["ci95"][0] >= TH["g5_lower_min"]
        ),
        V3=bool(
            tm["v3_process_N32"]["ci95"][0] >= TH["g5_lower_min"]
            and tm["v3_process_N128"]["ci95"][0] >= TH["g5_lower_min"]
        ),
    )
    g6 = {}
    for subject, key in GAMES.items():
        g = games.get(key)
        g6[subject] = (
            None
            if g is None
            else bool(
                g["score"] >= TH["g6_score_min"] and g["ci95"][0] >= TH["g6_lower_min"]
            )
        )
    g7 = c02["I2"] == q
    subjects = {}
    for s, applies in APPLIES.items():
        crit = dict(G1=g1, G2=bool(g2[s]), G7=bool(g7))
        if "G3" in applies:
            crit["G3"] = g3[s]
        if "G4" in applies:
            crit["G4"] = g4
        if "G5" in applies:
            crit["G5"] = g5[s]
        if "G6" in applies:
            crit["G6"] = g6.get(s)
        pending = stage == "C08" and s in GAMES
        lvl, blockers = level(crit, applies, pending)
        if stage == "C09" and s in GAMES:
            c08 = C.read(E.RUN / "deploy162" / "DEPLOY162_C08.json")["subjects"][s][
                "level"
            ]
            order = ("D0", "D1", "D2", "D3")
            if order.index(lvl) > order.index(c08):  # R08 section 3: C09 never raises
                lvl = c08
        subjects[s] = dict(
            subject=SUBJECT[s],
            applies=list(applies),
            criteria=crit,
            level=lvl,
            blockers=blockers,
            g6_pending=pending,
            g3=g3_detail.get(s),
            games=games.get(GAMES.get(s, ""), None),
        )
    subjects["lazy"]["timing"] = dict(
        N32=tm["lazy_process_N32"], N128=tm["lazy_process_N128"]
    )
    subjects["V3"]["timing"] = dict(
        N32=tm["v3_process_N32"], N128=tm["v3_process_N128"]
    )
    subjects["lazy"]["budget"] = subjects["V3"]["budget"] = dict(
        V2=dict(
            queries=v2["queries"],
            over_1_5=v2["over_1_5"],
            over_3=v2["over_3"],
            reach_share=v2["reach_share"],
        ),
        V3=dict(
            queries=v3["queries"],
            over_1_5=v3["over_1_5"],
            over_3=v3["over_3"],
            reach_share=v3["reach_share"],
        ),
        note="regime panel ran V2 and V3; the hybrid rule acts after the stop and reads no clock, so the V3 record "
        "stands for lazy buckets in G4",
    )
    # students under V3 (hybrid certification)
    sg = games.get("student_V3_vs_L_w32_V3")
    sg_ok = None if sg is None else bool(sg["ci95"][0] >= TH["g6_lower_min"])
    hy = st["rules"]["hybrid"]
    students = {}
    for lane in E.lanes():
        choice = hy["deploy"][lane]
        if choice["width"] == 32:
            students[lane] = dict(
                choice=choice,
                level="D0",
                reason="no width below 32 certified and validated under V3h",
            )
            continue
        train = C.read(E.OUT161 / "c04" / lane / "TRAIN161.json")
        meta = C.read(E.RUN / "learning162" / "frontier162" / f"{lane}.json")
        a = np.load(E.RUN / "learning162" / "frontier162" / f"{lane}.npz")
        names = meta["models"]
        model_ok = True
        for s in SEEDS:
            name = f"{choice['arm']}_w{choice['width']}_s{s}"
            path = E.OUT161 / "c04" / lane / (name + ".bin")
            raw = path.read_bytes()
            d, h, act = struct.unpack("<III", raw[8:20])
            model_ok &= (
                raw[:8] == b"QZ139MLP"
                and h == choice["width"]
                and h in E.WIDTHS
                and d == 256
                and act == train["actions"]
                and len(raw) == 20 + 4 * E.parameter_count(h, act)
                and E.sha(path) == train["models"][name]["sha256"]
            )
        idx_s = [names.index(f"{choice['arm']}_w{choice['width']}_s{s}") for s in SEEDS]
        idx_r = [names.index(f"L_w32_s{s}") for s in SEEDS]
        cpu = a["test__cpu_ns"].astype(float)
        kap = {}
        for j, n in enumerate((32, 128)):
            r = boot_ratio(
                cpu[idx_s, j, :].mean(0),
                cpu[idx_r, j, :].mean(0),
                meta["test_games"],
                f"kappa:{lane}:{n}",
            )
            kap[f"N{n}"] = r
        saving = bool(kap["N128"]["ratio"] < TH["kappa_saving_max"])
        crit = dict(
            G1=g1, validated=True, model=bool(model_ok), cpu_saving=saving, games=sg_ok
        )
        if not (g1 and model_ok):
            lvl = "D1"
        elif not saving:
            lvl = "D1"
        elif sg_ok is False:
            lvl = "D1"
        else:
            lvl = "D2"
        students[lane] = dict(
            choice=choice,
            criteria=crit,
            kappa_student_over_L32=kap,
            level=lvl,
            games_pending=stage == "C08",
        )
    value = dict(
        schema="origin162_deploy/v1",
        stage=stage,
        thresholds=TH,
        subjects=subjects,
        bundle=subjects["V3"],
        build=build,
        identity=dict(panel=c02, E4=e4),
        students=students,
        student_levels={
            k: sum(v["level"] == k for v in students.values())
            for k in ("D0", "D1", "D2", "D3")
        },
        student_games=sg,
        reading_R08_section3=__doc__.split("Reading of R08 section 3")[1]
        .split("Students (R08)")[0]
        .strip(),
        producer_sha256=C.sha(__file__),
    )
    C.write(E.RUN / "deploy162" / "DEPLOY162.json", value)
    if stage == "C08":
        C.write(E.RUN / "deploy162" / "DEPLOY162_C08.json", value)
    print(
        "DEPLOY162",
        stage,
        json.dumps({s: (v["level"], v["blockers"]) for s, v in subjects.items()}),
        json.dumps(value["student_levels"]),
    )
    return value


if __name__ == "__main__":
    if sys.argv[1:] == ["c08"]:
        evaluate("C08")
    elif sys.argv[1:] == ["c09"]:
        evaluate("C09")
    else:
        raise SystemExit(__doc__)
