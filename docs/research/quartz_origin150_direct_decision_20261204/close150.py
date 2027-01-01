from checkpoint150 import *
import tempfile, collections as C


def verify_stages(n):
    pub = [
        json.loads(l)
        for l in (BACKUP / "PUBLICATION150.jsonl").read_text().splitlines()
    ]
    ledger = [json.loads(l) for l in (D / "STAGES150.jsonl").read_text().splitlines()]
    assert len(pub) == len(ledger) == n
    count = 0
    objects = set()
    for r, s in zip(pub, ledger):
        assert r["stage"] == s["stage"] and r["head"] == r["remote"]
        assert git("rev-parse", r["head"] + "^{tree}") == r["tree"]
        man = BACKUP / r["manifest"]
        assert sha(man) == r["manifest_sha"]
        m = read(man)
        assert m["head"] == r["head"] and m["tree"] == r["tree"]
        for h in set(m["data"].values()):
            if h not in objects:
                assert sha(BACKUP / "objects" / h) == h
                objects.add(h)
        for path, h in s["evidence"].items():
            b = subprocess.check_output(
                ["git", "show", r["head"] + ":" + path], cwd=ROOT
            )
            assert hashlib.sha256(b).hexdigest() == h, (r["stage"], path)
            count += 1
        b = subprocess.check_output(
            [
                "git",
                "show",
                r["head"] + ":" + str((D / "MATHHARNESS150.json").relative_to(ROOT)),
            ],
            cwd=ROOT,
        )
        assert hashlib.sha256(b).hexdigest() == s["weights"]
    latest = pub[-1]
    bundle = BACKUP / latest["bundle"]
    assert sha(bundle) == latest["bundle_sha"]
    subprocess.run(
        ["git", "bundle", "verify", str(bundle)],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    assert git("bundle", "list-heads", str(bundle)).split()[0] == latest["head"]
    assert (
        git("rev-parse", "HEAD")
        == git("ls-remote", "origin", "refs/heads/" + BR).split()[0]
        == latest["head"]
    )
    assert len(list(BACKUP.glob("*.bundle"))) == 1
    return dict(
        stages=n,
        source_snapshots=count,
        unique_objects=len(objects),
        head=latest["head"],
        tree=latest["tree"],
        bundle=bundle.name,
        bundle_sha=latest["bundle_sha"],
        manifest=latest["manifest"],
        deduplicated_bundles=sum(len(r["removed"]) for r in pub),
        remote=latest["remote"],
        base=BASE,
    )


def report():
    from statistics import mean

    a = read(D / "AUDIT150.json")
    t = read(D / "TRAIN150.json")
    v = read(D / "VALIDATE150.json")
    f = read(D / "FREEZE150.json")
    b = read(D / "BALANCED150.json")
    P = read(D / "PLAN150.json")
    before = verify_stages(19)
    write(D / "READBACK150.json", before)
    model_hashes = {**f["model_hashes"], **b["models"]}
    data = read(BACKUP / before["manifest"])["data"]
    assert len(f["model_hashes"]) == 23 * 2 * (len(P["arms"]) + 1)
    for p, h in model_hashes.items():
        assert data[p] == h and sha(BACKUP / "objects" / h) == h
    replay0 = read(D / "TRAIN_REPLAY150.json")
    assert replay0["identical_paths"] == len(f["model_hashes"])
    for p, h in f["model_hashes"].items():
        assert data["initial_training/" + p] == h
    mutable = {D / "MATHHARNESS150.json", D / "STAGES150.jsonl"}
    src = [
        ROOT / x
        for x in git("diff", "--name-only", BASE, "HEAD").splitlines()
        if (ROOT / x).is_file() and ROOT / x not in mutable
    ] + [D / "close150.py"]
    panels = {}
    for sp, z in a["panels"].items():
        keys = {k for x in z.values() for k, val in x.items() if isinstance(val, int)}
        panels[sp] = dict(
            counts={k: sum(x.get(k, 0) for x in z.values()) for k in sorted(keys)}
        )
    assert sum(z["counts"]["roots"] for z in panels.values()) == 23 * (48 + 3 * 16)
    for z in panels.values():
        c = z["counts"]
        assert c["B_evals"] == c["DV_evals"] == c["LE_evals"]
    e = read(D / "EXTERNAL150.json")
    r = read(D / "RAPFI_EXTERNAL150.json")
    ext = C.Counter(x["status"] for x in e["references"] + r["rows"])

    def pooled(k, field=None):
        rs = []
        for z in v["lanes"].values():
            for x in z["seeds"].values():
                y = x[k]["interior_exact"]
                if y is None:
                    continue
                if field:
                    y = y["classes"][field]
                if y:
                    rs.append(y)
        n = sum(z["n"] for z in rs)
        return dict(
            n_seeded=n, mse=sum(z["n"] * z["mse"] for z in rs) / n if n else None
        )

    auxmetrics = {
        k: {
            field: pooled(k, None if field == "all" else field)
            for field in ("all", "-1", "0", "1")
        }
        for k in P["arms"]
    }
    training = dict(
        configs=len(t["lanes"]),
        fit_roots=sum(z["rows"] for z in t["lanes"].values()),
        inner_roots=sum(z["inner"] for z in t["lanes"].values()),
        excluded=sum(z["excluded_roots"] for z in t["lanes"].values()),
        fit_decision_rows=sum(z["fit_decision_rows"] for z in t["lanes"].values()),
        inner_decision_rows=sum(z["inner_decision_rows"] for z in t["lanes"].values()),
        decision_exact=sum(z["decision_exact"] for z in t["lanes"].values()),
        decision_wall_ns=sum(z["decision_wall_ns"] for z in t["lanes"].values()),
        pairs=sum(z["aux"]["retained"] for z in t["lanes"].values()),
        label_changes=sum(z["aux_label_changes"] for z in t["lanes"].values()),
        policy_changes=sum(z["aux_policy_changes"] for z in t["lanes"].values()),
        actual_main_models=23 * 2 * len(P["arms"]),
        actual_replay_models=23 * 2 * len(P["arms"]),
        actual_balanced_models=len(b["models"]),
        model_paths=len(model_hashes),
        unique_model_objects=len(set(model_hashes.values())),
        test_roots=sum(z["test"] for z in v["lanes"].values()),
        test_aux=sum(z["aux"]["retained"] for z in v["lanes"].values()),
        inference_parity=v["inference_parity"],
        optimizer_cpu_ns={
            k: sum(
                z["seeds"][ss][k]["train_cpu_ns"]
                for z in t["lanes"].values()
                for ss in z["seeds"]
            )
            for k in P["arms"]
        },
    )
    selected = {}
    for l, k in a["quality"]["selected"].items():
        if k != "B":
            selected[l] = dict(
                choice=k,
                loss={
                    arm: mean(x[arm]["loss"] for x in v["lanes"][l]["seeds"].values())
                    for arm in P["arms"] + ["Q"]
                },
                arena=a["games"]["arena"]["lanes"][l],
            )
    h = a["profile"]
    hp = {
        arm: sum(
            int(z["metrics"]["calls to allocation functions"].split()[0])
            for z in h["results"]
            if z["arm"] == arm and z["status"] == "PASS"
        )
        for arm in ("DV", "LE")
    }
    limits = [
        "Bounded new 48/16/16/16 panels instead of prior 64/24/24/24, all23 maintained. New --hetero150 opt-in in existing hetero149 module avoids copying another module; old CLI and production default retained. Native subagent unavailable, bounded parallel experiment lanes and independent calculations, not peer review. Actual RED/GREEN, focused previous module26 and proof18, release build; entire suite not run. Production parallel scratch and generalized Chess960 adapter not implemented. Historical P2 preserved and all four NN7 actual same-model cap16 pilots, no new A1 P2 trial.",
        "LE deliberately removes old interior144 payload but preserves exact selected expansion and count/summary; explicit lean_expansion_v1 ABI. Actual migrated learner reads LE and validates DV parity. Count-only still replays typed paths and checks legal map/visits; no zero-allocation or physical memory claim. Whole output serialization timing not included; compact reserialization byte-size diagnostic only. Heaptrack main process only, rounded peak requested heap. No main merge.",
        "Direct DG and DT use actual informative fit-only action vectors/intervals (root exact acquired independently where feasible and verified first-expansion facts), DX adds exact value-only auxiliary. Aggregate aliases according to native uniform split; exact gradient fixed-state regret, partial CE safe target then actual robust paired guard. Finite root budget, actual fit and informative inner mean paired upper checks; not per-row, not global parameter, future state or final MCTS guarantee. DG/DT fallback D without informative rows, DX fallback K. First full actual training completed model files but summary write failed on stale plan decision key; original raw/log/model files retained, fixed key and per-lane summary; full replay all920 model paths byte-identical. Report one distinct scientific run plus repeated reproducibility executions. Independent NumPy/typed proof and box receipt checks, full optimizer replay is same implementation, not independent solver.",
        "H2 historical tried K proposals 148/149, chronological fit and trajectory-group empirical residual range, not confidence interval or causal scale model. Score uses total prior step CPU priced as conservative proxy, not marginal trial cost or actual regret. Negative upper gate exploratory with OOD fallback, 149 calibration was used for interval construction, not independent predictive test. Current actual trial-only CPU separately measured. H2 skips may change subsequent trajectory, no counterfactual skipped-trial benefit claim.",
        "Actual P0/PO/PT/PP/PH same prefix, <=4 additional real evaluator calls and <=96 proof nodes, separate physical/CPU ledgers. PT uses highest heuristic uncertainty challenger; PP proof of incumbent/challenger, chooses sound witness or strict dominance correction; PH continuation. Frozen empirical two-bin routing cal/accept before new test; price .02 per call and .02 per positive incremental CPU ms chosen for bounded experiment, not universally calibrated dual price. All exact rows and informative/baseline-error subsets reported; no conditional equal-call claim. Reference acquisition used only offline. Actual prior regret and final MCTS regret separate. No production controller promotion without independent strength and cost proof.",
        "Main exact internal class bias remains; separate actual balanced probe fit/test TTT/Hex/C4 conditional on available exact classes, excludes primary states and earlier balanced boards, not D4 or distribution-level independence. Balanced learned prior not actual custom-state native MCTS, no primary selection. All23 actual small NN; actual Rapfi NNUE shared evaluator, Stockfish/GNU Go/MoHex/Pons finite/exact external references not all shared leaf evaluator. Any external failure retained. No compatible KataGo in prior inventory.",
        "MathHarness v20 separate evidence axes actual prospective root proxy, exact prior decision, lean costs, actual resource-purchase net, training cost; old diagnostics/alias/historical/censored no strength credit, original bank16384 and20 stage snapshots. Same-cycle redundant cumulative bundles only after remote/ancestry/hash verification, preserve unique old evidence. Cloud sync unverified.",
    ]
    out = dict(
        base=BASE,
        branch=BR,
        status="DIRECT_DECISION_GRADIENT_LEAN_ABI_RESOURCE_BOUNDED_PROBE_SCOPED_NO_PRODUCTION_PROMOTION",
        theory=read(D / "THEORY150.json"),
        drift=read(D / "DRIFT150.json"),
        panels=panels,
        timing=dict(
            family_macro=math.exp(-mean(a["cost_blocks"].values())),
            summed=panels["test"]["counts"],
        ),
        profile_alloc_calls=hp,
        training=training,
        aux_pooled=auxmetrics,
        selected=selected,
        teacher_macro={k: mean(z.values()) for k, z in a["teacher_blocks"].items()},
        external_status=dict(ext),
        audit=a,
        model_hashes=model_hashes,
        source_hashes={str(x.relative_to(ROOT)): sha(x) for x in src},
        binary_sha=f["binary_sha"],
        limitations=limits,
    )
    write(D / "REPORT150.json", out)
    txt = f"""# Origin150: direct decision-gradient, entropy tilt and genuine computation purchases

R1-R10/C1-C10. Historical thesis and scoped P2 preserved. Theory {out["theory"]}.

Native lean ABI panels {panels}. Matched timing {out["timing"]}; actual heaptrack allocation counts {hp}, profile pairs {h["parity"]}. Actual learner migrated to LE while DV validates complete retained records.

Training {training}; deterministic full replay {replay0}; exact interior metrics {auxmetrics}; independent finite root proxy family means {out["teacher_macro"]}. Actual controls {a["control"]}; exact heldout prior regret and B/Q actual MCTS {a["quality"]["exact"]}; selected {selected}; actual diagnostic games {a["diagnostic"]}; actual direct-model native exact MCTS diagnostics {a["diagnostic_mcts_exact"]}. Balanced {b["lanes"]}.

Actual priced resource purchase outcomes {a["probe"]}; frozen route {a["route"]}. Actual all-root, informative and baseline-error results, no matching subset conditioning. External {dict(ext)}, NN7 {a["nn7"]}, X1 {a["x1"]}. Main arena {a["games"]}.

Independent actual receipts {a["native_execution_receipts"]}, counts {a["counts"]}, independent predecessor rule/fact checks {a["independent_counts"]}. v20 {a["credits"]}/{a["blocks"]}; before {a["weight_before"]}, after {a["weight_after"]}.

Review: CAUTION bounded follow-up; distinguish certified prior improvement on training states, measured decision quality on independent test, actual final MCTS and cost. BLOCK production defaults or general strength claim without independent evidence.
"""
    txt += "\n## Limitations\n" + "\n".join("- " + x for x in limits) + "\n"
    nxt = """# Origin151: prospective decision utility and adaptive resource prices

L151: use actual DG/DT/DX outcome distinctions, especially shared representation interference. Recover entropy tilt and exact expected gradient where useful; add exact decision-only outer calibration criterion alongside finite teacher loss, with predeclared tie-break/abstention and independent root/MCTS/game validation. Separate fit state coverage from target identity; test class-balanced exact additional acquisition and direct gradient in small domains, then transfer only empirically supported candidates. Learn computation/gradient selection from actual measured marginal trial CPU (Origin150 new receipts) and true decision gain where available; hierarchical model must keep family-specific calibration, fallback, no reuse of test labels as new credit. Preserve same-state raw/exact and SGD/Adam controls.

A151: exploit real priced P0/PO/PT/PP/PH all-root outcomes, actual prefix and proof costs. Fit low-dimensional cost/gain on informative *prestate* features, freeze by family and prospective acceptance; use multi-action control with proof-node and evaluator-call budgets, improve exact evidence acquisition on states where baseline has regret, no oracle at runtime. Include actual deployment on new roots, not only retrospective choice. Keep historical P2 separate; no force activation.

O151: LE now has explicit consumer and count-only legacy ABI; benchmark removal of repeated legal-map allocation and typed state replay, integrate parallel-compatible scratch in separate actual A1/C3LI branch and compare true physical NN rows, same evaluator, independent seeds and noninferiority gate. Generalized typed Chess960 castling UCI remains engineering obligation. Continue actual all23 small NN and external engines, R1-R10/C1-C10 and verified publication/backups.
"""
    commit(
        "C10",
        "Close direct decision study and recoverable evidence",
        [
            D / "close150.py",
            D / "REPORT150.json",
            md("REPORT150.md", txt),
            D / "READBACK150.json",
            md("NEXT150.md", nxt),
        ],
    )
    print(
        "REPORT_SUMMARY",
        json.dumps(
            dict(
                training=training,
                timing=out["timing"],
                teacher_macro=out["teacher_macro"],
                selected=selected,
                profile_alloc_calls=hp,
                external=dict(ext),
                credits=a["credits"],
                blocks=a["blocks"],
                control=a["control"],
                probe=a["probe"],
                route={l: z["config"] for l, z in a["route"].items()},
            ),
            sort_keys=True,
        ),
        flush=True,
    )


def final():
    r = verify_stages(20)
    bundle = BACKUP / r["bundle"]
    pub = [
        json.loads(l)
        for l in (BACKUP / "PUBLICATION150.jsonl").read_text().splitlines()
    ]
    ledger = [json.loads(l) for l in (D / "STAGES150.jsonl").read_text().splitlines()]
    with tempfile.TemporaryDirectory(prefix="quartz150-readback-") as td:
        subprocess.run(["git", "init", "--bare", td], check=True, capture_output=True)
        subprocess.run(
            [
                "git",
                "-C",
                td,
                "fetch",
                "--depth=1",
                "--no-tags",
                str(ROOT),
                BASE + ":refs/heads/base",
            ],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            ["git", "-C", td, "bundle", "verify", str(bundle)],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            ["git", "-C", td, "bundle", "unbundle", str(bundle)],
            check=True,
            capture_output=True,
        )

        def show(commit, path):
            return subprocess.check_output(
                ["git", "-C", td, "show", commit + ":" + path]
            )

        assert (
            subprocess.check_output(
                ["git", "-C", td, "rev-parse", r["head"] + "^{tree}"], text=True
            ).strip()
            == r["tree"]
        )
        for path, h in read(D / "REPORT150.json")["source_hashes"].items():
            assert hashlib.sha256(show(r["head"], path)).hexdigest() == h, path
        count = 0
        for p, s in zip(pub, ledger):
            for path, h in s["evidence"].items():
                assert hashlib.sha256(show(p["head"], path)).hexdigest() == h, (
                    s["stage"],
                    path,
                )
                count += 1
            assert (
                hashlib.sha256(
                    show(p["head"], str((D / "MATHHARNESS150.json").relative_to(ROOT)))
                ).hexdigest()
                == s["weights"]
            )
        assert count == r["source_snapshots"]
        assert (
            show(r["head"], str((D / "STAGES150.jsonl").relative_to(ROOT)))
            == (D / "STAGES150.jsonl").read_bytes()
        )
    model_hashes = read(D / "REPORT150.json")["model_hashes"]
    data = read(BACKUP / r["manifest"])["data"]
    for p, h in model_hashes.items():
        assert data[p] == h and sha(BACKUP / "objects" / h) == h
    r.update(
        model_checkpoint_paths_verified=len(model_hashes),
        unique_model_objects_verified=len(set(model_hashes.values())),
        isolated_delta_restore="VERIFIED_FROM_SHALLOW_BASE",
        isolated_stage_snapshots=count,
        isolated_weight_snapshots=20,
        source_hash_policy="IMMUTABLE_FINAL_PLUS_STAGE_SCOPED_MUTABLE",
    )
    assert not git("status", "--porcelain")
    write(BACKUP / "FINAL_READBACK150.json", r)
    print(json.dumps(r, indent=2), flush=True)


if __name__ == "__main__":
    report()
    final()
