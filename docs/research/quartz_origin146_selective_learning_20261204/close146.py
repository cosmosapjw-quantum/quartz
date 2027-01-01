from checkpoint146 import *
import tempfile, collections as C


def verify_stages(n):
    pub = [
        json.loads(l)
        for l in (BACKUP / "PUBLICATION146.jsonl").read_text().splitlines()
    ]
    ledger = [json.loads(l) for l in (D / "STAGES146.jsonl").read_text().splitlines()]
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
                r["head"] + ":" + str((D / "MATHHARNESS146.json").relative_to(ROOT)),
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

    a = read(D / "AUDIT146.json")
    t = read(D / "TRAIN146.json")
    v = read(D / "VALIDATE146.json")
    f = read(D / "FREEZE146.json")
    b = read(D / "BALANCED146.json")
    before = verify_stages(19)
    write(D / "READBACK146.json", before)
    model_hashes = {**f["model_hashes"], **b["models"]}
    assert len(model_hashes) == 424
    data = read(BACKUP / before["manifest"])["data"]
    for p, h in model_hashes.items():
        assert data[p] == h and sha(BACKUP / "objects" / h) == h
    mutable = {D / "MATHHARNESS146.json", D / "STAGES146.jsonl"}
    src = [
        ROOT / x
        for x in git("diff", "--name-only", BASE, "HEAD").splitlines()
        if (ROOT / x).is_file() and ROOT / x not in mutable
    ] + [D / "close146.py"]
    panels = {}
    keys = (
        "roots",
        "OS_parity",
        "OX_parity",
        "LX_parity",
        "M0_parity",
        "stream_fact_parity",
        "captures",
        "capture_invalid",
        "capture_exact_available",
        "capture_zero_visits",
        "capture_pairs",
        "same_depth_pairs",
        "capture_selected_zero_visits",
        "capture_value_changed",
        "capture_policy_changed",
        "capture_class_-1",
        "capture_class_0",
        "capture_class_1",
        "aux_rows",
        "reference_flat",
        "reference_informative",
        "A_matched",
        "AH_matched",
        "A_changed_C",
        "AH_changed_C",
        "A_changed_B",
        "AH_changed_B",
        "A_forced",
        "AH_forced",
        "A_switches",
        "AH_switches",
        "A_informative",
        "AH_informative",
        "A_violations",
        "AH_violations",
        "F12_violations",
        "F32_violations",
        "OX_export_cpu",
        "LX_export_cpu",
        "timing_pairs",
    )
    for sp, z in a["search"].items():
        panels[sp] = dict(
            counts={k: sum(x.get(k, 0) for x in z.values()) for k in keys},
            cost={
                arm: {
                    j: sum(x["totals"].get(arm, {}).get(j, 0) for x in z.values())
                    for j in (
                        "evals",
                        "visits",
                        "facts",
                        "observed",
                        "paid",
                        "cpu",
                        "wall",
                        "edge_reads",
                        "audit_cpu",
                        "audit_wall",
                        "export_cpu",
                        "export_wall",
                        "encoding_cpu",
                        "encoding_wall",
                        "capture_payload",
                        "encoded_bytes",
                    )
                }
                for arm in (
                    "B",
                    "OS",
                    "OX",
                    "LX",
                    "M0",
                    "V",
                    "A",
                    "C",
                    "AH",
                    "CH",
                    "F12",
                    "F32",
                )
            },
        )
    assert sum(z["counts"]["roots"] for z in panels.values()) == 3128
    for z in panels.values():
        c = z["counts"]
        assert (
            c["OS_parity"]
            == c["OX_parity"]
            == c["LX_parity"]
            == c["M0_parity"]
            == c["stream_fact_parity"]
            == c["roots"]
        )
        assert len({z["cost"][k]["evals"] for k in ("B", "M0", "OS", "OX", "LX")}) == 1
        assert z["cost"]["OX"]["paid"] == z["cost"]["LX"]["paid"] == 0
        assert (
            z["cost"]["OX"]["capture_payload"] == z["cost"]["LX"]["capture_payload"]
            and z["cost"]["OX"]["encoded_bytes"] == z["cost"]["LX"]["encoded_bytes"]
        )
    q = a["quality"]
    assert q["selected"] == []
    stop = read(D / "STOP146.json")
    assert all(x["choice"] is None for x in stop["native"].values())
    e = read(D / "EXTERNAL146.json")
    r = read(D / "RAPFI_EXTERNAL146.json")
    assert len(r["rows"]) == 9
    ext = C.Counter(x["status"] for x in e["references"] + r["rows"])

    def pooled(k, field=None):
        rows = []
        for z in v["lanes"].values():
            for x in z["seeds"].values():
                y = x[k]["interior_exact"]
                if y is None:
                    continue
                if field:
                    y = (
                        y["disagreement"]
                        if field == "disagreement"
                        else y["classes"][field]
                    )
                if y:
                    rows.append(y)
        n = sum(y["n"] for y in rows)
        return dict(
            n_seeded=n,
            mse=sum(y["n"] * y["mse"] for y in rows) / n if n else None,
            known_optimal_mass=sum(y["n"] * y["known_optimal_mass"] for y in rows) / n
            if n
            else None,
        )

    auxmetrics = {
        k: {
            field: pooled(k, None if field == "all" else field)
            for field in ("all", "-1", "0", "1", "disagreement")
        }
        for k in read(D / "PLAN146.json")["arms"]
    }
    training = dict(
        configs=len(t["lanes"]),
        roots=sum(x["rows"] for x in t["lanes"].values()),
        pairs={
            k: sum(z["aux"].get(k, 0) for z in t["lanes"].values())
            for k in (
                "raw",
                "retained",
                "parents",
                "duplicates_or_excluded",
                "same_depth",
            )
        },
        label_changes=sum(z["aux_label_changes"] for z in t["lanes"].values()),
        policy_changes=sum(z["aux_policy_changes"] for z in t["lanes"].values()),
        actual_main_models=368,
        actual_balanced_models=10,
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
            for k in read(D / "PLAN146.json")["arms"]
        },
    )
    assert (
        training["roots"] == 1470
        and training["pairs"]["retained"] == 579
        and training["label_changes"] == 507
    )
    timings = {
        k: {
            j: sum(z.get(k + "_timing_" + j, 0) for z in a["search"]["test"].values())
            for j in (
                "cpu",
                "wall",
                "export_cpu",
                "export_wall",
                "encode_cpu",
                "encode_wall",
            )
        }
        for k in ("M0", "OS", "OX", "LX")
    }
    bal = {
        arm: {
            str(field): mean(
                z[arm]["classes"][str(field)]["mse"] for z in b["results"].values()
            )
            for field in (-1, 0, 1)
        }
        | {"macro": mean(z[arm]["macro_mse"] for z in b["results"].values())}
        for arm in ("B", "E", "X", "U", "G")
    }
    alloc = {
        sp: {
            arm: {
                l: dict(
                    gain=-z["allocation_degrade"][arm],
                    cpu_ratio=z["totals"][arm]["cpu"]
                    / max(1, z["totals"][ctrl]["cpu"]),
                    matched=z.get(arm + "_matched", 0),
                    changes=z.get(arm + "_changed_C", 0),
                    informative=z.get(arm + "_informative", 0),
                )
                for l, z in a["search"][sp].items()
                if arm in z["allocation_degrade"]
            }
            for arm, ctrl in (("A", "C"), ("AH", "CH"))
        }
        for sp in ("calibration", "test")
    }
    lim = [
        "Historical C3LI X1 P2 preserved at af2f4c19 and 75 actual X1 fixture receipts; no new parallel A1 arena. Historical .48427984 ratio, .55333333 score, 600 games/300 pairs; historical bounds imported, not recomputed. Four NN7 hashes verified, only X1 new replay.",
        "3128 same empirical native roots across B/M0/OS/OX/LX; exact OX/LX entire selected records, legacy interior and fact sequence equal. LX validates raw policy against replayed legal states before selecting, materializes only chosen full rows. Same capture payload, not actual peak allocator/RSS; output JSON encoding of expansion subrecord separately measured, not all process serialization. 1104 reversed timing pairs, 4416 native searches, full search/audit/export/encoding composite. Captured raw prior allocations remain; not production parallel timing.",
        "Main common SGD48 lr.08, 368 actual training runs; optimizer changed from historical Adam, do not compare absolute cross-cycle loss. U uses value-only auxiliary, G/W project and check actual finite same-step root-only alternative at current candidate state. This is relative empirical training-root protection only. Root-only steps themselves can increase loss. G is not equivalent to PCGrad with Adam and has no heldout guarantee. Report actual rejects, conflicts, CPU and independent replay discrepancy. W weights inside parent, no missing-class creation. Identical E/X/P and U/G target records; W weights differ, J ordinary pairing depth-preferred, not exact state identity.",
        "All23 main choices B, no active selected learner; actual Q=B games aliases, no strength credit. Main exact interior distribution remains biased; balanced TTT separate diagnostic (24 each class per split) uses independent exhaustive reachable board minimax, literal board and feature exclusion from main root and selected interior sets, not D4 symmetry exclusion or independent population sample. Actual 144 native B64 searches and ten SGD trainings, E/X/U/G same 72 aux states. Balanced extra evaluation cost separate; not free first-expansion or main selection. No class-balanced Hex/C4/general Go result.",
        "A/AH frozen one-arm Beta Bellman at slot12/horizon8, AH fixed utility .02 switch fee, not actual measured marginal cost or calibrated posterior. Fit/test paired intervention actual matching and clocks; no dynamic dual-price calibration or new stopping policy. V disabled after previous failure, no new deployment; finite successor reference and exact 40 root subset do not establish population safety. No untested H146 Chess960 conversion or allocator claim.",
        "23 native configurations, real compatible external Stockfish/GNU Go/Pascal Pons/MoHex/Rapfi and 40 root exact oracle subset. GNU Go resign/incompatible excluded, previous MoHex SIGSEGV and Renju mismatch not reproduced this time; not repaired. Real Rapfi24 native games same evaluator V off. No compatible KataGo from prior inventory. All diagnostic games actual distinct model content, reused openings and capped outcomes; censored not draws.",
        "18 new focused Rust tests, prior16 and proof18 regression, optimized release build, actual Python gradient guard test; whole suite not run. No native subagent capability; independent Python/NumPy/OpenSpiel and separate torch expression checks, not independent peer review. Research opt-in module, no production default or merge.",
        "Initial C10 report JSON used mixed numeric/string balanced class keys and failed before commit; corrected to string keys. No experiment or model changed.",
        "MathHarness typed updates only from matched costs or distinct main holdout learner/control contrast; no repeated historical/alias/censored/diagnostic strength credit or inactive V. Stage snapshots 20 and bank16384 preserved. Only current-cycle redundant cumulative bundles removed after ancestry/content checks; historical distinct evidence kept. Dropbox cloud synchronization unverified.",
    ]
    out = dict(
        base=BASE,
        branch=BR,
        status="LAZY_EXPORT_PARITY_COST_GAIN_PROTECTED_ROOT_STEP_LOCAL_ONLY_BALANCED_LEARNING_NO_PROMOTION",
        theory=read(D / "THEORY146.json"),
        drift=read(D / "DRIFT146.json"),
        panels=panels,
        timing=dict(
            macro={k: math.exp(-mean(z.values())) for k, z in a["cost_blocks"].items()},
            summed=timings,
        ),
        training=training,
        aux_pooled=auxmetrics,
        balanced_mse=bal,
        feedback=alloc,
        teacher_macro={k: mean(z.values()) for k, z in a["teacher_blocks"].items()},
        external_status=dict(ext),
        audit=a,
        model_hashes=model_hashes,
        source_hashes={str(x.relative_to(ROOT)): sha(x) for x in src},
        binary_sha=f["binary_sha"],
        limitations=lim,
    )
    write(D / "REPORT146.json", out)
    txt = f"""# Origin146: lazy evidence and protected learning

R1-R10/C1-C10. Historical P2 preserved, no new parallel A1 claim. Theory {out["theory"]}.

All panels {panels}. OX/LX exact selected data parity, matched timing {out["timing"]}. Capture payload unchanged; export and encoding measured separately.

Training {training}. Exact internal holdout metrics {auxmetrics}. Root proxy game-family macro {out["teacher_macro"]}; all23 B selected. Gradient audit {a["gradient"]}. Separate balanced TTT 144 genuine native root evaluations and 10 trainings, per-class mean {bal}, no selected-model promotion. Main diagnostic {a["diagnostic"]}. Main exact root/NN checks {q["search_exact"]} {q["neural_exact"]}.

A/AH actual fit and test equal-call comparisons {alloc}; V inactive. External {dict(ext)}, historical X1 {a["x1"]}. Actual native arena {q["arenas"]["arena_native"]["total"]}; main learner arena {q["arenas"]["arena"]["total"]}.

Audit {a["native_execution_receipts"]} native searches, {a["counts"]}. v16 {a["credits"]}/{a["blocks"]}, before {a["weight_before"]}, after {a["weight_after"]}. Independent backup restoration outside repository.

Review: CAUTION for bounded experimental continuation; BLOCK for production A/V/G/W/learner promotion. Lazy export cost gain with equal data identity is an engineering candidate; root-only trial guard is local protection, not demonstrated gameplay gain.
"""
    txt += "\n## Limitations\n" + "\n".join("- " + x for x in lim) + "\n"
    nxt = """# Origin147: inexpensive evidence materialization and constrained learning utility

O147 priority: lazy LX eliminates eager feature/JSON materialization, but rule replay, raw policy clone and capture memory remain. Measure actual allocation/peak (not payload alone), use a typed per-expansion validation token captured at actual evaluator boundary and replay only selected records while preserving eager record parity and legal validation. Remove duplicate legacy visited export if paired evidence says not useful. Test larger caps and parallel-compatible path before production.

L147 priority: finite root-only guard G rejects most auxiliary trials, can preserve local loss at current iterate yet lose exact knowledge. Compare relaxed trust-region guard R(theta_trial)<=R(theta_root)+delta, backtracking line search on auxiliary coefficient with root-only fixed step, and validation-driven held-in calibration selector using strictly separate inner/outer splits. Derive constrained Pareto descent and normalized gain per actual training cost. Use common SGD with stable root step control, and a separately matched Adam baseline/actual preconditioned step contract rather than conflating optimizers. Retain X same-state label mutation, soft optimal-support policy (alpha<1) and value-only U. Use independently sampled balanced TTT and extend only tractable Hex/C4 exact strata. Do not relabel wins. Report class MSE and actual games, distinct roots/board/features and heldout; all23 actual small model training. Positive balanced additional-data effect is not exact-label improvement.

A147: actual hysteresis .02 compared to original feedback; neither is calibrated. Instead collect prospective actual common-prefix A/C and AH/CH interventions with precomputed state features, evaluate independent exact/outcome references when available, fit measured cost-adjusted net improvement and abstain in low support. Dynamic shadow price from explicit measured budget and decision loss, not arbitrary switching threshold. V remains off pending discriminative outcome reference; preserve historical C3LI and original A1 contract. H147 general Chess960 UCI adapter and safe external rule tests; preserve failures. No production promotion from proxy alone. All23 native and compatible external engines, actual training, stagewise verified backup/push and weight evidence.
"""
    commit(
        "C10",
        "Close selective learning, lazy export and recoverable evidence",
        [
            D / "close146.py",
            D / "REPORT146.json",
            md("REPORT146.md", txt),
            D / "READBACK146.json",
            md("NEXT146.md", nxt),
        ],
    )
    print(
        "REPORT_SUMMARY",
        json.dumps(
            dict(
                training=training,
                panels={sp: z["counts"] for sp, z in panels.items()},
                timing=out["timing"],
                teacher_macro=out["teacher_macro"],
                aux={k: v["all"] for k, v in auxmetrics.items()},
                balanced=bal,
                external=dict(ext),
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
        for l in (BACKUP / "PUBLICATION146.jsonl").read_text().splitlines()
    ]
    ledger = [json.loads(l) for l in (D / "STAGES146.jsonl").read_text().splitlines()]
    with tempfile.TemporaryDirectory(prefix="quartz146-readback-") as td:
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
        for path, h in read(D / "REPORT146.json")["source_hashes"].items():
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
                    show(p["head"], str((D / "MATHHARNESS146.json").relative_to(ROOT)))
                ).hexdigest()
                == s["weights"]
            )
        assert count == r["source_snapshots"]
        assert (
            show(r["head"], str((D / "STAGES146.jsonl").relative_to(ROOT)))
            == (D / "STAGES146.jsonl").read_bytes()
        )
    model_hashes = read(D / "REPORT146.json")["model_hashes"]
    assert len(model_hashes) == 424
    data = read(BACKUP / r["manifest"])["data"]
    for path, h in model_hashes.items():
        assert data[path] == h and sha(BACKUP / "objects" / h) == h
    r.update(
        model_checkpoint_paths_verified=len(model_hashes),
        unique_model_objects_verified=len(set(model_hashes.values())),
        isolated_delta_restore="VERIFIED_FROM_SHALLOW_BASE",
        isolated_stage_snapshots=count,
        isolated_weight_snapshots=20,
        source_hash_policy="IMMUTABLE_FINAL_PLUS_STAGE_SCOPED_MUTABLE",
    )
    assert not git("status", "--porcelain")
    write(BACKUP / "FINAL_READBACK146.json", r)
    print(json.dumps(r, indent=2), flush=True)


if __name__ == "__main__":
    report()
    final()
