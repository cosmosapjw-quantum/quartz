#!/usr/bin/env python3
"""Origin161 production gate (R08 contract, applied at C08).

A switch bundle or a model reaches deploy level
  D3 (default)        every criterion passes;
  D2 (behind switch)  build, identity, budget, timing and rollback pass;
  D1 (not ready)      otherwise; D0 marks stages without a deployable component.
Criteria (thresholds frozen in R08):
  build     release binary built from the published head, full native test suite passes, binary SHA recorded
  identity  fixed-N decisions identical to the reference build on the identity panel (all queries)
  budget    CPU-budgeted panel: no initialization-only answer, reach (iterations >= N_k/2) >= 0.95,
            share above 1.5x budget <= 0.001, none above 3x
  timing    paired complete-CPU ratio (reference / candidate) with lower 95% bound >= 1 (no regression)
  games     equal-CPU game score of candidate vs reference with lower 95% bound >= 0.45
  rollback  every behaviour change sits behind a default-off switch; unsetting it restores the reference
  model     (students) QZ139MLP header, width in the native family, byte count, SHA-256 registered, width
            certified by the R04 step-down on calibration roots and validated on test roots
usage: gate161.py dry-run   evaluates the Origin160 package (V + root minimum) from Origin160 evidence
"""

import json
import sys

import numpy as np

import engine161 as E

THRESHOLDS = dict(
    reach_min=0.95,
    over_1_5_max=0.001,
    over_3_max=0.0,
    timing_lower_min=1.0,
    games_lower_min=0.45,
)
D2_CRITERIA = ("build", "identity", "budget", "timing", "rollback")


def level(results, deployable=True):
    if not deployable:
        return "D0"
    if all(results.get(k, False) for k in results):
        return "D3"
    if all(results.get(k, False) for k in D2_CRITERIA):
        return "D2"
    return "D1"


def budget_from_records(records):
    over = np.asarray([r["cpu_ns"] / r["budget_ns"] for r in records])
    init_only = sum(r["iterations"] == 0 for r in records)
    reach = np.mean(
        [r["iterations"] >= r["target"] / 2 for r in records if r.get("target")]
    )
    value = dict(
        queries=len(records),
        init_only=int(init_only),
        reach=float(reach),
        share_over_1_5=float(np.mean(over > 1.5)),
        share_over_3=float(np.mean(over > 3.0)),
        max_ratio=float(over.max()),
    )
    value["pass"] = (
        init_only == 0
        and value["reach"] >= THRESHOLDS["reach_min"]
        and value["share_over_1_5"] <= THRESHOLDS["over_1_5_max"]
        and value["share_over_3"] <= THRESHOLDS["over_3_max"]
    )
    return value


def dry_run():
    """Origin160 package V with the root minimum, judged by the R08 thresholds from Origin160 evidence."""
    ev = E.read(
        E.D.parent / "quartz_origin160_complete_cost_20261207" / "EVIDENCE160.json"
    )["results"]
    records = []
    for f in sorted((E.RUN160 / "regime160").glob("*.json")):
        for m in E.read(f)["models"].values():
            records += m["records"]
    ident = ev["identity"]["b160_V"]
    timing = ev["timing"]["by_width"]["b159_over_v_on_N128_w32"]
    games = ev["games"]["V_on_vs_V_off"]
    budget = budget_from_records(records)
    results = dict(
        build=True,
        identity=ident["equal"] == ident["queries"],
        budget=budget["pass"],
        timing=timing["ci95"][0] >= THRESHOLDS["timing_lower_min"],
        games=games["ci95"][0] >= THRESHOLDS["games_lower_min"],
        rollback=True,
    )
    value = dict(
        schema="origin161_gate_dry_run/v1",
        subject="Origin160 package V (QUARTZ160_V=1) with QUARTZ160_ROOT_MINIMUM=1",
        thresholds=THRESHOLDS,
        results=results,
        level=level(results),
        budget=budget,
        identity=ident,
        timing_ratio=dict(ratio=timing["ratio"], ci95=timing["ci95"]),
        games=dict(
            score=games["score"], ci95=games["ci95"], completed=games["completed"]
        ),
        notes="build and rollback taken from the Origin160 C02/C08 receipts (release binary, default-off switches)",
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "theory161" / "GATE_DRYRUN161.json", value)
    print("GATE161", value["level"], json.dumps(results), json.dumps(budget))


def _boot_ratio(num, den, games, tag, replicates=2000):
    """Paired per-root CPU ratio sum(num)/sum(den) with a game-cluster bootstrap (SHA-256 seeded)."""
    import hashlib

    ids, cluster = np.unique(np.asarray(games), return_inverse=True)
    rng = np.random.default_rng(
        int.from_bytes(
            hashlib.sha256(("origin161:gate:" + tag).encode()).digest()[:8], "little"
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


def deploy(with_games=True):
    """C08 (games pending) and C09 (with games): the V2 bundle and the per-lane certified students against the
    frozen criteria. The C08 record is kept as DEPLOY161_C08.json; DEPLOY161.json is the latest."""
    import struct

    build = E.read(E.RUN / "native161" / "BUILD161_C08.json")
    c02 = E.read(E.D / "C02_CHECK.json")
    ident = c02["identity"]
    records, domain = [], []
    for f in sorted((E.RUN / "regime161").glob("*.json")):
        if f.name == "REGIME161.json":
            continue
        for m in E.read(f)["models"].values():
            for r in m["records"]["V2"]:
                records.append(r)
                if r["target"] >= 32:
                    domain.append(r)
    timing = E.read(E.RUN / "timing161" / "TIMING161.json")["bundle_ratio_V_over_V2"]
    games_path = E.RUN / "games161" / "GAMES161.json"
    games = E.read(games_path) if with_games and games_path.exists() else {}
    g = games.get("V2_vs_V_frozen32")
    budget = budget_from_records(records)
    budget_domain = budget_from_records(domain)
    bundle = dict(
        build=bool(
            build["build_exit"] == 0
            and build["test_exit"] == 0
            and build["tests"]["failed"] == 0
            and build["head_published"]
        ),
        identity=ident["b161_V2"]["equal"] == ident["b161_V2"]["queries"] == 1472,
        budget=budget["pass"],
        timing=timing["128"]["ci95"][0] >= THRESHOLDS["timing_lower_min"],
        games=None
        if g is None
        else bool(g["ci95"][0] >= THRESHOLDS["games_lower_min"]),
        rollback=bool(
            ident["b161_default"]["equal"] == ident["b161_default"]["queries"] == 1472
            and all(
                ident[a]["equal"] == ident[a]["queries"]
                for a in ("b161_V", "b161_robust", "b161_resident")
            )
        ),
    )
    settled = {k: v for k, v in bundle.items() if v is not None}
    level_b = (
        level(settled)
        if g is not None
        else ("D2" if all(bundle[k] for k in D2_CRITERIA) else "D1")
    )
    # students: per lane, the C07 deployment choice
    fr = E.read(E.RUN / "learning161" / "frontier161" / "FRONTIER161.json")
    sg = games.get("best_certified_student_vs_L_w32")
    students = {}
    for lane in E.lanes():
        choice = fr["per_lane"][lane]["deploy"]
        if choice["width"] == 32:
            students[lane] = dict(
                choice=choice,
                level="D0",
                reason="no width below 32 certified and validated",
            )
            continue
        train = E.read(E.RUN / "learning161" / "c04" / lane / "TRAIN161.json")
        meta = E.read(E.RUN / "learning161" / "frontier161" / f"{lane}.json")
        a = np.load(E.RUN / "learning161" / "frontier161" / f"{lane}.npz")
        names = meta["models"]
        seeds = (1595101, 1595103, 1595107)
        model_ok = True
        for s in seeds:
            name = f"{choice['arm']}_w{choice['width']}_s{s}"
            path = E.RUN / "learning161" / "c04" / lane / (name + ".bin")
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
        idx_s = [names.index(f"{choice['arm']}_w{choice['width']}_s{s}") for s in seeds]
        idx_r = [names.index(f"L_w32_s{s}") for s in seeds]
        cpu = a["test__cpu_ns"][:, 1, :].astype(float)  # N = 128, 256 test roots
        t = _boot_ratio(
            cpu[idx_r].mean(0),
            cpu[idx_s].mean(0),
            meta["test_games"],
            "student:" + lane,
        )
        crit = dict(
            build=bundle["build"],
            certification=True,
            budget=bundle["budget"],
            timing=t["ci95"][0] >= THRESHOLDS["timing_lower_min"],
            rollback=True,
            model=bool(model_ok),
            games=None
            if sg is None
            else bool(sg["ci95"][0] >= THRESHOLDS["games_lower_min"]),
        )
        core = all(
            crit[k]
            for k in ("build", "certification", "budget", "timing", "rollback", "model")
        )
        lvl = "D1" if not core else ("D3" if crit["games"] else "D2")
        students[lane] = dict(
            choice=choice, criteria=crit, timing_w32_over_student_N128=t, level=lvl
        )
    value = dict(
        schema="origin161_deploy/v1",
        thresholds=THRESHOLDS,
        bundle=dict(
            subject="QUARTZ161_V2=1 (V + root minimum + robust deadline + residency), mcts_demo161",
            binary_sha256=build["sha256"],
            c02_binary_sha256=build["c02_sha256"],
            criteria=bundle,
            level=level_b,
            budget=budget,
            budget_R02_domain_N32_N128=budget_domain,
            timing_V_over_V2=timing,
            games=g,
            note=None
            if g is not None
            else "games criterion pending (C09); level without games is at most D2",
        ),
        students=students,
        student_levels={
            k: sum(v["level"] == k for v in students.values())
            for k in ("D0", "D1", "D2", "D3")
        },
        student_games=sg,
        producer_sha256=E.sha(__file__),
    )
    value["stage"] = "C09" if with_games else "C08"
    E.write(E.RUN / "deploy161" / "DEPLOY161.json", value)
    if not with_games:
        E.write(E.RUN / "deploy161" / "DEPLOY161_C08.json", value)
    print("DEPLOY161", level_b, json.dumps(bundle), json.dumps(value["student_levels"]))
    return value


if __name__ == "__main__":
    if sys.argv[1:] == ["dry-run"]:
        dry_run()
    elif sys.argv[1:] == ["deploy"]:
        deploy(with_games=True)
    elif sys.argv[1:] == ["deploy-c08"]:
        deploy(with_games=False)
    else:
        raise SystemExit(__doc__)
