"""Audit locked Origin101 main games and compute preregistered family summaries.

No evaluator calls, fitting, weights, arena launch or game selection occur here.
The retained Origin100 oracle is independent of the native engine implementation.
"""
from paths101 import *
import argparse
import collections as C
import copy
import gzip
import math
import numpy as np
import audit_main100 as legacy
import live95 as old
import neural100
import resident99
import verify_guard101

require = legacy.require
FIELDS = legacy.FIELDS
BASELINE = legacy.BASE
PRICES = legacy.PRICES
ARMS = ("PAID_PRIOR", "PC_ADD", "PC_JOINT")
REPS = 8192
STAGES = (0, 1, 2, 4)


class Auditor(legacy.Auditor):
    def __init__(self):
        super().__init__(read(P100 / "NN_MODELS100.json"), old.nn_setup(), old,
                         neural100, resident99, verify_guard101)

    def nn(self, row, seed):
        arm = row["arm"]
        if arm not in ARMS:
            return super().nn(row, seed)
        r, q = row["receipt"], row["request"]
        require(q == r["request101"] and q["history"] == row["history"], "native request/history")
        expected = dict(cmd="research_gomoku7_origin76", history=row["history"],
                        cap=16, quartz=True, cache=True, allocation=3,
                        history_encoding=True, prefix87=True, geom89_seed=seed,
                        compact90=True, readout101_id=ARMS.index(arm),
                        readout101_audit=True, readout101_full_variance=False,
                        readout101_reference=False)
        require(q == expected, "fresh native audited request")
        require(row["move"] == r["move"] and row["history"] == r["history"], "NN result identity")
        require(row["calls"] == r["actual_nn"] == r["physical_nn"], "NN physical accounting")
        require(row["visits"] == r["visits"] <= row["cap"] == r["cap"], "NN visit/cap accounting")
        require(row["calls"] <= row["visits"] + 1, "NN call bound")
        legacy.cache_audit(r, row["history"], self.ct)
        diag = self.nn_diag[arm]
        diag.update(moves=1, calls=row["calls"])
        z = r.get("readout101")
        if z is None:
            require(row["calls"] == 0 and not row["trace"] and not r["fallback101"]
                    and r["kind"] in ("CERTIFICATE", "PARTIAL47"), "native proof bypass")
            diag["proof_bypass"] += 1
            self.ct["nn_receipts"] += 1
            return
        require(r["compact90"] is True and z["id"] == ARMS.index(arm), "native format/id")
        require(z["audit"] is True and z["full_variance"] is False
                and z["reference"] is False, "native production flags")
        trace = z["trace"]
        require(trace and trace == row["trace"], "native trace identity")
        require([d["k"] for d in trace] == list(STAGES[:len(trace)]), "native stage schedule")
        require(all(d["go"] for d in trace[:-1]) and not trace[-1]["go"], "native stop schedule")
        require(r["cap"] == r["visits"] == trace[-1]["k"], "native final visit stage")
        require(row["move"] == trace[-1]["move"] == r["prefix87"]["chosen"], "native final move")
        require(len(r["prefix87"]["paths"]) == row["visits"], "native path count")
        require(all(d["move"] == d["base"] for d in trace if d["go"]), "continuation leaves readout unused")
        require([d["physical"] for d in trace] == sorted(d["physical"] for d in trace)
                and trace[0]["physical"] == 1 and trace[-1]["physical"] == row["calls"], "stage physical counts")
        require(r["geom89"]["seed"] == seed, "same frozen checkpoint")
        geom = r["geom89"]["decisions"]
        require(len(geom) == len(trace), "GEOM stage count")
        for gd, nd in zip(geom, trace):
            require((gd["k"], gd["move"], gd["go"]) == (nd["k"], nd["base"], nd["go"]), "GEOM/readout separation")
        snapshots = r["prefix87"]["trace"]
        require(len(snapshots) == len(trace), "full audited prefix required")
        # The old full-prefix verifier independently reconstructs every backup,
        # path and safe mask. Only its compact-format dispatch flag is removed;
        # the actual original receipt is left untouched.
        full = copy.deepcopy(r)
        full.pop("compact90")
        checked = legacy.prefix_audit(full, row["history"], self.ct)
        require(checked == snapshots, "full prefix input identity")
        require(r["prefix87"]["paths"] == snapshots[-1]["paths"], "compact/full path identity")
        ctrl = neural100.Controller(self.models[arm], seed, self.ctx, old.base_decision)
        for snapshot, nd in zip(snapshots, trace):
            go, move = ctrl(snapshot)
            ref = ctrl.trace[-1]
            require((bool(go), int(move)) == (nd["go"], nd["move"]), "Python/native decision identity")
            require((ref["k"], ref["base"]) == (nd["k"], nd["base"]), "Python/native baseline identity")
            require(nd["move"] in snapshot["safe"] and nd["base"] in snapshot["safe"], "safe base and output")
            require(nd["physical"] == snapshot["physical"], "snapshot physical count")
            detail = nd["detail"]
            if isinstance(detail, dict):
                require(detail.get("extra_calls", 0) == 0, "no readout evaluator call")
                if "score" in detail and "score" in ref:
                    require(legacy.close(detail["score"], ref["score"], 1e-10), "native score workload agreement")
                    diag["score_values_checked"] += 1
                for key in ("quadratics", "screened", "auxiliary_quadratics"):
                    if key in detail:
                        require(type(detail[key]) is int and detail[key] >= 0, ("operation counter", key))
                        diag[key] += detail[key]
            self.ct["nn_replayed_native_stages"] += 1
        fallback = r["fallback101"]
        key = lambda d: tuple(d[k] for k in ("k", "base", "go", "move"))
        require([key(d) for d in trace if not d["native"]] == [key(d) for d in fallback], "fallback decision ledger")
        for fb in fallback:
            nd = next(d for d in trace if d["k"] == fb["k"])
            require(fb["reason"] == nd["detail"]["reason"]
                    and fb["reason"] in ("GEOM_REFERENCE", "READOUT_BOUNDARY"), "declared production fallback")
        diag["active_readouts"] += 1
        diag["changed_from_same_state_GEOM"] += trace[-1]["move"] != trace[-1]["base"]
        diag["stage_" + str(trace[-1]["k"])] += 1
        diag["native_stages"] += sum(d["native"] for d in trace)
        diag["fallback_stages"] += len(fallback)
        diag["paid_alternative_root"] += sum(e[1] > 0 for e in snapshots[-1]["edges"]) > 1
        self.ct["nn_replayed_controller_roots"] += 1
        self.ct["nn_receipts"] += 1

    def rap(self, row, job):
        if row["arm"] != "H50":
            return super().rap(row, job)
        r, q = row["receipt"], row["request"]
        require(q["history"] == row["history"] and q["seed"] == old.rf.e.seed(job, len(row["history"])), "H50 context/seed")
        require(q["cmd"] == "research_rapfi_k48" and q["cap"] == 64
                and q["horizons"] is None and q["trace"] is False
                and q["lock"] is True and q["budget88"] is True, "H50 root request")
        require(q["resident100"] == dict(delta=.5, guard=True, guard_delta=1., audit=False, mask=15)
                and "target99" not in q, "H50 split guard request")
        require(row["move"] == r["best"] and row["visits"] == r["visits"]
                and row["side"] == r["player"], "H50 output identity")
        require(row["calls"] == r.get("physical_nn", r["NN_calls"])
                and row["visits"] <= r["cap"] and r["NN_calls"] <= r["cap"], "H50 physical budget")
        verify_guard101.verify_rap(r, q)
        d = self.rap_diag["H50"]
        d.update(moves=1, base_calls=r["NN_calls"], physical_calls=row["calls"])
        self.native_diag(d, r.get("resident100"), r)
        self.ct["rapfi_receipts"] += 1


def lane_analysis(lane, index, plan, jobs, seed_offset=0, only_seed=None):
    seeds = ([only_seed] if only_seed is not None else
             sorted(map(int, plan["models"])) if lane == "NN" else [0])
    base = BASELINE[lane]
    arms = [base] + plan["nn_arms" if lane == "NN" else "rapfi_arms"]
    seed = plan["bootstrap_seed"] + seed_offset
    draws = np.random.default_rng(seed).dirichlet(np.ones(len(jobs)), REPS)
    families, seats = {}, {}
    for arm in arms:
        ff, rr = [], []
        for job in jobs:
            checkpoint = []
            for checkpoint_seed in seeds:
                cc = [legacy.measure(index[(job["id"], checkpoint_seed, arm,
                                            1 if arm == base else color)], color, PRICES[lane])
                      for color in (-1, 1)]
                avg = legacy.means(cc)
                if arm == base:
                    game = index[(job["id"], checkpoint_seed, base, 1)]
                    require(avg["Y"] == 0. and avg["score"] == .5, "exact selfmirror cancellation")
                    require(avg["own_calls"] == sum(r["calls"] for r in game["rows"]) / 2,
                            "selfmirror half physical calls")
                checkpoint.append(dict(seed=checkpoint_seed, **avg))
                rr.extend(cc)
            ff.append(dict(job_id=job["id"], family=job["family"],
                           stratum=job.get("stratum", "rapfi"), checkpoints=len(seeds),
                           logical_seats=2 * len(seeds), per_checkpoint=checkpoint,
                           **legacy.means(checkpoint)))
        families[arm], seats[arm] = ff, rr
    for arm in arms:
        for i, row in enumerate(families[arm]):
            refs = [("baseline", base)] + ([("GEOM", "COMPACT_GEOM")] if lane == "NN" else [])
            for suffix, ref in refs:
                for field in FIELDS:
                    row["delta_" + field + "_vs_" + suffix] = row[field] - families[ref][i][field]
    out = dict(cluster_unit="opening family; checkpoints and roles averaged within family",
               families=len(jobs), checkpoints=seeds, price=PRICES[lane], baseline=base,
               posterior_method=dict(name="Bayesian bootstrap", draws=REPS, seed=seed,
                                     weights="Dirichlet(1,...,1), shared within sample",
                                     independent_clusters=len(jobs), certification=False),
               arms={}, contrasts={})
    for arm in arms:
        physical = len(jobs) * len(seeds) * (1 if arm == base else 2)
        out["arms"][arm] = legacy.arm_summary(families[arm], seats[arm], draws, physical)
    for i, arm in enumerate(arms):
        for ref in arms[:i]:
            out["contrasts"][arm + "__minus__" + ref] = legacy.contrast(families[arm], families[ref], draws, arm, ref)
    if lane == "RAPFI":
        out["contrasts"]["H50__minus__D50"] = legacy.contrast(
            families["H50"], families["D50"], draws, "H50", "D50")
    return out


def markdown(out):
    lines = ["# Origin101 main analysis", "", "Status: independently replayed and source/evidence identities verified.", "",
             "The NN main sample contains 16 opening families. Eight deliberately immediate-win families are reported separately as structural evidence. Rapfi uses 16 families. Checkpoints and player roles are averaged within each family.", ""]
    for lane, data in {**out["lanes"], "NN structural": out["structural_NN"]}.items():
        lines += ["## " + lane, "", "| Arm | Physical games | Score | W-D-L logical seats | Own calls/game | Own CPU ms/game | Signed net |", "|---|---:|---:|---|---:|---:|---:|"]
        for arm, z in data["arms"].items():
            s = z["summary"]
            lines.append(f"| {arm} | {s['physical_games']} | {s['score']:.6g} | {s['W']}-{s['D']}-{s['L']} | {s['own_calls']:.6g} | {s['cpu_ms']:.6g} | {s['net']:.6g} |")
        lines += ["", "| A minus B | Delta score | 95% posterior interval | Delta net | 95% posterior interval | P(delta net > 0) |", "|---|---:|---|---:|---|---:|"]
        for z in data["contrasts"].values():
            score, net = z["posterior"]["delta_score"], z["posterior"]["delta_net"]
            lines.append(f"| {z['arm_A']} - {z['arm_B']} | {score['mean']:.6g} | [{score['q025']:.6g}, {score['q975']:.6g}] | {net['mean']:.6g} | [{net['q025']:.6g}, {net['q975']:.6g}] | {net['probability_positive']:.4f} |")
        lines += [""]
    lines += ["## Physical verification", "", "`" + json.dumps(out["physical_totals"], sort_keys=True) + "`", "", "## Limits", ""]
    lines += ["- " + x for x in out["limits"]]
    return "\n".join(lines) + "\n"


def run():
    lockpath = D / "ARENA_LOCK101.json"
    require(lockpath.exists(), "ARENA_LOCK101 absent: no prospective outcome access")
    lock, freeze, plan = read(lockpath), read(D / "ARENA_FREEZE101.json"), read(D / "PLAN101.json")
    require(lock["freeze"] == sha(D / "ARENA_FREEZE101.json"), "lock/freeze identity")
    mandatory = [D / name for name in ("MAIN_ANALYSIS_PLAN101.md", "audit_main101.py", "BINARY101.json",
                                      "NATIVE_VERIFY101.json", "PLAN101.json")]
    mandatory += [P100 / "audit_main100.py", P100 / "NN_MODELS100.json", RUN / "mcts_native101"]
    require(all(str(p) in freeze["files"] for p in mandatory), "analysis/model/binary/verification frozen")
    for path, digest in freeze["files"].items():
        require(sha(path) == digest, ("frozen file changed", path))
    require(plan["nn_arms"] == ["COMPACT_GEOM", "PAID_PRIOR", "PC_ADD", "PC_JOINT"]
            and plan["rapfi_arms"] == ["D100", "H50", "D50", "BROAD4"], "arm identity")
    require(freeze["nn_arms"] == plan["nn_arms"] and freeze["rapfi_arms"] == plan["rapfi_arms"], "freeze arm identity")
    require(plan["price_nn"] == .01 and plan["price_rapfi"] == .002
            and plan["bootstrap_draws"] == REPS, "utility and bootstrap contract")
    require(sorted(map(int, plan["models"])) == [41, 101, 211], "checkpoint identity")
    for asset in list(plan["models"].values()) + plan["rapfi_assets"]:
        require(sha(asset["path"]) == asset["sha256"], ("evaluator asset", asset["path"]))
    binary = read(D / "BINARY101.json")
    for path, digest in binary["files"].items():
        require(sha(ROOT / path) == digest, ("native build source", path))
    for path, digest in binary["binaries"].items():
        require(sha(path) == digest, ("native built binary", path))
    fit = read(P100 / "NN_FIT100.json")
    require(sha(P100 / "NN_MODELS100.json") == fit["models_sha"]
            and sha(P100 / "neural100.py") == fit["module_sha"], "frozen readout model identity")
    require({(x["lane"], x["shard"]) for x in lock["files"]}
            == {("NN", 41), ("NN", 101), ("NN", 211), ("RAPFI", 0), ("RAPFI", 1)}
            and len(lock["files"]) == 5, "complete five-shard lock")
    for item in lock["files"]:
        path = RUN / item["file"]
        require(path.suffix == ".gz" and path.resolve().parent == (RUN / "evidence").resolve(), "evidence path")
        require(read(RUN / f"{item['lane']}101_{item['shard']}_DONE.json") == item, "DONE receipt identity")
        require(sha(path) == item["sha256"], ("raw evidence digest", path.name))
    audit, indexes = Auditor(), {"NN": {}, "RAPFI": {}}
    totals, lane_totals = C.Counter(), C.defaultdict(C.Counter)
    for item in lock["files"]:
        lane = item["lane"]
        jobs = {j["id"]: j for j in plan["nn" if lane == "NN" else "rapfi"]}
        local, families = C.Counter(), set()
        with gzip.open(RUN / item["file"], "rt") as source:
            for line in source:
                game = json.loads(line)
                require(game["job"] == jobs[game["job"]["id"]], "registered exact job")
                require((game.get("seed") == item["shard"]) if lane == "NN"
                        else game["job"]["id"] % 2 == item["shard"], "shard membership")
                key = (game["job"]["id"], game.get("seed", 0), game["arm"], game["color"])
                require(key not in indexes[lane], ("duplicate game", lane, key))
                audit.game(game, lane)
                indexes[lane][key] = game
                local.update(games=1, moves=len(game["rows"]), calls=sum(r["calls"] for r in game["rows"]))
                families.add(game["job"]["id"])
        local["families"] = len(families)
        require(dict(local) == item["counts"], ("shard accounting", item["file"], dict(local), item["counts"]))
        totals.update(local)
        lane_totals[lane].update(local)
        print("MAIN101_AUDIT_SHARD", lane, item["shard"], dict(local), flush=True)
    require(dict(totals) == lock["counts"], "locked totals")
    require(totals["games"] == 792 and lane_totals["NN"]["games"] == 648
            and lane_totals["RAPFI"]["games"] == 144, "planned physical games")
    for lane, index in indexes.items():
        jobs = plan["nn" if lane == "NN" else "rapfi"]
        count = 24 if lane == "NN" else 16
        require(len(jobs) == count and len({json.dumps(j["family"], sort_keys=True) for j in jobs}) == count, "unique planned families")
        seeds = sorted(map(int, plan["models"])) if lane == "NN" else [0]
        arms = plan["nn_arms" if lane == "NN" else "rapfi_arms"]
        expected = {(j["id"], s, BASELINE[lane], 1) for j in jobs for s in seeds}
        expected.update((j["id"], s, a, c) for j in jobs for s in seeds for a in arms for c in (-1, 1))
        require(set(index) == expected, ("exact planned game set", lane))
    primary = [j for j in plan["nn"] if j["primary"]]
    structural = [j for j in plan["nn"] if not j["primary"]]
    require(len(primary) == 16 and len(structural) == 8
            and C.Counter(j["stratum"] for j in primary) == {"early": 8, "mid": 8}
            and all(j["stratum"] == "proof" for j in structural), "registered strata")
    lanes = dict(NN=lane_analysis("NN", indexes["NN"], plan, primary),
                 RAPFI=lane_analysis("RAPFI", indexes["RAPFI"], plan, plan["rapfi"], 1))
    proof = lane_analysis("NN", indexes["NN"], plan, structural, 2)
    proof["scope"] = "structural proof-bypass stratum; excluded from primary weight and strength inference"
    subgroups = {name: lane_analysis("NN", indexes["NN"], plan,
                                   [j for j in primary if j["stratum"] == name], i + 3)
                 for i, name in enumerate(("early", "mid"))}
    checkpoints = {str(seed): lane_analysis("NN", indexes["NN"], plan, primary, only_seed=seed)
                   for seed in (41, 101, 211)}
    sources = {}
    for module in list(sys.modules.values()):
        path = getattr(module, "__file__", None)
        if path and Path(path).suffix == ".py" and Path(path).resolve().is_relative_to(ROOT):
            sources[str(Path(path).resolve())] = sha(path)
    out = dict(schema="quartz_main_analysis101_v1", status="implementation-verified",
               provenance=dict(contract_sha=sha(D / "MAIN_ANALYSIS_PLAN101.md"), analysis_source_sha=sha(__file__),
                               plan_sha=sha(D / "PLAN101.json"), freeze_sha=sha(D / "ARENA_FREEZE101.json"),
                               lock_sha=sha(lockpath), evidence=lock["files"], source_files=sources,
                               frozen_files=freeze["files"], numpy_version=np.__version__),
               physical_totals=dict(totals), physical_lanes={k: dict(v) for k, v in lane_totals.items()},
               audit=dict(audit.ct), lanes=lanes, structural_NN=proof,
               subgroup_diagnostics=subgroups, checkpoint_diagnostics=checkpoints,
               diagnostics=dict(NN={k: dict(v) for k, v in audit.nn_diag.items()},
                                RAPFI={k: dict(v) for k, v in audit.rap_diag.items()}),
               limits=["Sixteen primary NN and sixteen Rapfi families; three NN checkpoints and both roles are within-family repeats.",
                       "Eight deliberately immediate-win NN families are structural evidence only; naturally occurring easy roots remain in their registered primary strata.",
                       "Bayesian bootstrap conditions on empirical family support; its intervals do not certify population guarantees, P2/A1, best-arm promotion or global equivalence.",
                       "All contrasts, strata and checkpoint views are descriptive; no multiplicity-adjusted selection is performed.",
                       "Fresh candidate NN CPU includes full audit snapshot serialization and concurrent host contention; compact production speed is assessed separately by serial paired timing.",
                       "Compact COMPACT_GEOM omits native-only feature snapshots; source hashes, C06 parity and available fallback snapshots supplement its structural/cache audit.",
                       "Native candidate scores are numerically compared on observed full snapshots; this is workload verification, not a universal floating-point proof.",
                       "H50 and D100 may diverge in whole-game trajectories and cost; fixed-state guard equivalence is not whole-game equivalence.",
                       "This audit makes no model, price, policy or MathHarness update."])
    write(D / "MAIN_ANALYSIS101.json", out)
    (D / "MAIN_ANALYSIS101.md").write_text(markdown(out))
    print("MAIN_ANALYSIS101_OK", dict(totals), sha(D / "MAIN_ANALYSIS101.json"), flush=True)
    for lane, data in lanes.items():
        for arm, data_arm in data["arms"].items():
            s = data_arm["summary"]
            print(lane, arm, "score", s["score"], "net", s["net"], "calls", s["own_calls"], flush=True)


def self_test():
    legacy.self_test()
    plan = dict(models={str(s): {} for s in (41, 101, 211)}, bootstrap_seed=2026120110171,
                nn_arms=["COMPACT_GEOM", "PAID_PRIOR", "PC_ADD", "PC_JOINT"])
    jobs = [dict(id=i, family=str(i), stratum="early" if i < 8 else "mid") for i in range(16)]
    index = {}
    for j in jobs:
        for seed in (41, 101, 211):
            for arm in ["B32"] + plan["nn_arms"]:
                for color in ([1] if arm == "B32" else [-1, 1]):
                    index[(j["id"], seed, arm, color)] = dict(winner=1 if j["id"] % 2 else -1,
                        rows=[dict(side=1, calls=3, cpu_ns=2000000, wall_ns=3000000),
                              dict(side=-1, calls=7, cpu_ns=5000000, wall_ns=6000000)])
    data = lane_analysis("NN", index, plan, jobs)
    require(data["families"] == 16 and data["posterior_method"]["draws"] == 8192, "new family dimensions")
    for row in data["arms"]["B32"]["per_family"]:
        require(row["Y"] == 0 and row["own_calls"] == 5 and row["cpu_ms"] == 3.5, "mirror units/checkpoint average")
    for c in data["contrasts"].values():
        require(all(p["q025"] == 0 and p["q975"] == 0 for p in c["posterior"].values()), "shared paired bootstrap zero")
    require(data["arms"]["B32"]["summary"]["physical_games"] == 48
            and data["arms"]["PC_JOINT"]["summary"]["physical_games"] == 96, "physical/logical separation")
    result = dict(status="implementation-verified", synthetic=True, evaluator_calls=0,
                  exact_family_count=16, checkpoints_per_family=3, draws=REPS,
                  mirror_cancellation=True, same_draw_paired_zero=True,
                  source_sha=sha(__file__), contract_sha=sha(D / "MAIN_ANALYSIS_PLAN101.md"))
    target = RUN / "analysis101"
    target.mkdir(exist_ok=True)
    write(target / "SELF_TEST101.json", result)
    print("MAIN101_SELF_TEST", result, flush=True)


def fixture_test():
    path = RUN / "native101" / "PARITY101.jsonl.gz"
    require(path.exists(), "finished native parity fixtures required")
    audit = Auditor()
    count = 0
    with gzip.open(path, "rt") as source:
        for line in source:
            fixture = json.loads(line)
            r = fixture["audit"]
            row = dict(arm=fixture["arm"], history=fixture["history"], move=r["move"],
                       calls=r["actual_nn"], visits=r["visits"], cap=r["cap"], receipt=r,
                       request=r["request101"], trace=r.get("readout101", {}).get("trace", []))
            audit.nn(row, fixture["seed"])
            count += 1
    require(count > 0, "nonempty native fixtures")
    result = dict(status="implementation-verified", count=count, source_sha=sha(__file__),
                  fixture_sha=sha(path), counts=dict(audit.ct), evaluator_calls=0,
                  diagnostics={k: dict(v) for k, v in audit.nn_diag.items()})
    write(RUN / "analysis101" / "FIXTURE_TEST101.json", result)
    print("MAIN101_FIXTURE_TEST", count, dict(audit.ct), flush=True)


def preflight_test():
    path = RUN / "MAIN_PREFLIGHT101.json"
    data = read(path)
    audit = Auditor()
    for item in data["rows"]:
        if item["lane"] == "NN":
            audit.nn(item["row"], item["seed"])
        else:
            audit.rap(item["row"], item["job"])
    require(len(data["rows"]) == 10, "ten main preflight rows")
    result = dict(status="implementation-verified", preflight_sha=sha(path),
                  source_sha=sha(__file__), counts=dict(audit.ct), evaluator_calls=0)
    write(RUN / "analysis101" / "PREFLIGHT_TEST101.json", result)
    print("MAIN101_PREFLIGHT_TEST", dict(audit.ct), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--fixture-test", action="store_true")
    parser.add_argument("--preflight-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif args.fixture_test:
        fixture_test()
    elif args.preflight_test:
        preflight_test()
    else:
        run()
