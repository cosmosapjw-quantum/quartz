from checkpoint147 import *
import tempfile, collections as C


def verify_stages(n):
    pub = [
        json.loads(l)
        for l in (BACKUP / "PUBLICATION147.jsonl").read_text().splitlines()
    ]
    ledger = [json.loads(l) for l in (D / "STAGES147.jsonl").read_text().splitlines()]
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
                r["head"] + ":" + str((D / "MATHHARNESS147.json").relative_to(ROOT)),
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

    a = read(D / "AUDIT147.json")
    t = read(D / "TRAIN147.json")
    v = read(D / "VALIDATE147.json")
    f = read(D / "FREEZE147.json")
    b = read(D / "BALANCED147.json")
    P = read(D / "PLAN147.json")
    before = verify_stages(19)
    write(D / "READBACK147.json", before)
    model_hashes = {**f["model_hashes"], **b["models"]}
    assert len(model_hashes) == 664
    data = read(BACKUP / before["manifest"])["data"]
    for p, h in model_hashes.items():
        assert data[p] == h and sha(BACKUP / "objects" / h) == h
    mutable = {D / "MATHHARNESS147.json", D / "STAGES147.jsonl"}
    src = [
        ROOT / x
        for x in git("diff", "--name-only", BASE, "HEAD").splitlines()
        if (ROOT / x).is_file() and ROOT / x not in mutable
    ] + [D / "close147.py"]
    panels = {}
    for sp, z in a["search"].items():
        keys = {k for x in z.values() for k, val in x.items() if isinstance(val, int)}
        panels[sp] = dict(
            counts={k: sum(x.get(k, 0) for x in z.values()) for k in sorted(keys)},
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
                    "TL",
                    "M0",
                    "V",
                    "A",
                    "C",
                    "AH",
                    "CH",
                    "AC",
                    "CC",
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
            == c["TL_parity"]
            == c["M0_parity"]
            == c["stream_fact_parity"]
            == c["roots"]
        )
        assert (
            len({z["cost"][k]["evals"] for k in ("B", "M0", "OS", "OX", "LX", "TL")})
            == 1
        )
        assert z["cost"]["LX"]["paid"] == z["cost"]["TL"]["paid"] == 0
        assert (
            z["cost"]["LX"]["capture_payload"] == z["cost"]["TL"]["capture_payload"]
            and z["cost"]["LX"]["encoded_bytes"] == z["cost"]["TL"]["encoded_bytes"]
        )
    q = a["quality"]
    assert set(q["selected"]) == {"gomoku15_omok", "gomoku7"}
    stop = read(D / "STOP147.json")
    assert all(x["choice"] is None for x in stop["native"].values())
    alloc = read(D / "ALLOC147.json")
    assert all(x["config"] == "B:B" for x in alloc["lanes"].values())
    e = read(D / "EXTERNAL147.json")
    r = read(D / "RAPFI_EXTERNAL147.json")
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
        for k in P["arms"]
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
        actual_main_models=23 * 2 * len(P["arms"]),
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
    assert (
        training["roots"] == 1471
        and training["pairs"]["retained"] == 590
        and training["label_changes"] == 544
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
        for k in ("M0", "OS", "LX", "TL")
    }
    bal = {
        arm: {
            str(field): mean(
                z[arm]["classes"][str(field)]["mse"] for z in b["results"].values()
            )
            for field in (-1, 0, 1)
        }
        | {"macro": mean(z[arm]["macro_mse"] for z in b["results"].values())}
        for arm in next(iter(b["results"].values()))
    }
    selected = {
        l: dict(
            choice=read(D / "SELECTION147.json")["lanes"][l]["choice"],
            loss={
                k: mean(x[k]["loss"] for x in v["lanes"][l]["seeds"].values())
                for k in P["arms"] + ["Q"]
            },
            arena=q["arenas"]["arena"]["per_lane"][l],
        )
        for l in q["selected"]
    }
    feedback = {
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
    h = a["external_pilots"]["profile"]
    assert len(h["parity"]) == 7
    hp = {
        arm: sum(
            int(z["metrics"]["calls to allocation functions"].split()[0])
            for z in h["results"]
            if z["arm"] == arm and z["status"] == "PASS"
        )
        for arm in ("LX", "TL")
    }
    lim = [
        "Historical C3LI X1 P2 retained at af2f4c19 with 75 actual historical replay receipts; no new parallel A1 P2 trial. Four genuine NN7 models used in 8 completed same-checkpoint C3LI/A1 single-thread cap16 diagnostic games, one shared opening pair each from existing confirm bank; no independent generalization/strength evidence or weight credit.",
        "3128 roots B/M0/OS/OX/LX/TL same empirical trace and actual calls. OX/LX/TL entire selected records and legacy interior/facts equal. TL validates actual scratch legal set and raw prior/value at paid evaluator boundary, no replay of unselected path; selected row and independent exact proof still replay. Private immutable in-process token not cryptographic identity, no proof-by-hash. Capture raw policy allocations and duplicate legacy export remain. Full timing includes moved validation, audit, export and expansion subrecord encoding, not all outer serialization. Heaptrack 14 fresh cap256 main-process profiles, 28 paired roots, allocation-call totals and peak requested heap rounded; no child heap, no zero-allocation/production-parallel or peak reduction claim.",
        "Main 13 arms, 48 updates, two seeds. D stable root SGD, T/R same actual finite root descent/aux grid, rho0/.25. Relative guarantee with numeric tolerance only on empirical training root. Not an outer validation or true regret theorem. T/R use raw auxiliary gradient recomputed after root step, unlike previous G projection; D matched stable-step control. R/T trajectories differ so same-state feasible-set monotonicity not whole-run acceptance proof. Separate BA/XA Adam controls: XA vs BA combines extra data and exact label; not isolated exact-label effect or direct SGD comparison. S soft .25 known-support projection preserves true value monotonicity only at target state. All models actual CPU, equal steps not equal optimizer CPU.",
        "Main exact class distribution remains heavily win-biased; no draws in main interior test. Balanced TTT uses actual independently selected board and feature-disjoint main and previous balanced panels, 24 each class in train/test, 20 actual training runs. Not D4 orbit-disjoint or a representative on-policy distribution; no general Hex/C4 balanced claim. Extra actual native teacher calls charged separately. Balanced E raw vs X exact same states, R/T relaxed benefit does not imply better than E. No main selection using this panel.",
        "Selected G Omok15 and R Gomoku7 from frozen calibration only; actual paired games and independent root proxy reported, no noninferiority/production promotion. Candidate diagnostics reuse openings, censored not draws. Main Q=B aliases in other lanes. Root finite references not true regret. Actual A/AH/C/CH prospective fit and test, AC finite empirical constrained per lane/branch stratum selection using actual cost (not dynamic dual price), all B; no active AC strength credit. TTT independent exact calibration, Hex exact subset if supported; others finite. V remains off after earlier independent rejection.",
        "External 23 native configurations and compatible Stockfish, GNU Go, Pons, MoHex, Rapfi; 37/38 normal, GNU Go resign/incompatible excluded. Prior MoHex crashes and Renju mismatch not reproduced but not remedied. 40 small exact root oracles. No compatible KataGo from prior inventory, no generalized Chess960 adapter change.",
        "Actual RED/GREEN and 20 new Rust tests, prior18 and proof18 regressions, optimized release; entire suite not run. Native subagent capability unavailable, serial orchestration plus parallel experiment lanes and independent Python/NumPy/OpenSpiel/torch replays, not independent peer review. Initial balanced script imported external146, failed before data generation, corrected import; raw failure retained, only unfinished jobs resumed. C10 initial invocation raced C09 publication and correctly refused stage verification; after both journals reached19, close rerun without mutating scientific data. No production merge. MathHarness v17 typed updates from eligible distinct main paired evidence; no fabricated updates at stages without new evidence, snapshots20 and bank16384 preserved. Only current-cycle redundant cumulative bundles removed; prior distinct backups and cloud synchronization unchanged.",
    ]
    out = dict(
        base=BASE,
        branch=BR,
        status="TOKEN_PARITY_MEASURED_ALLOCATION_GAIN_RELAXED_TRUST_ACCEPTANCE_INCREASE_NO_STRENGTH_PROMOTION",
        theory=read(D / "THEORY147.json"),
        drift=read(D / "DRIFT147.json"),
        panels=panels,
        timing=dict(
            macro={k: math.exp(-mean(z.values())) for k, z in a["cost_blocks"].items()},
            summed=timings,
        ),
        profile_alloc_calls=hp,
        training=training,
        aux_pooled=auxmetrics,
        balanced_mse=bal,
        feedback=feedback,
        selected=selected,
        teacher_macro={k: mean(z.values()) for k, z in a["teacher_blocks"].items()},
        external_status=dict(ext),
        audit=a,
        model_hashes=model_hashes,
        source_hashes={str(x.relative_to(ROOT)): sha(x) for x in src},
        binary_sha=f["binary_sha"],
        limitations=lim,
    )
    write(D / "REPORT147.json", out)
    txt = f"""# Origin147: token validation and constrained learning utility

R1-R10/C1-C10. Historical P2 preserved, no new parallel P2 claim. Theory {out["theory"]}.

Panel totals {panels}. OX/LX/TL exact selected record and fact parity. Matched timing {out["timing"]}; actual heaptrack calls {hp}, {h["parity"]}. No peak memory reduction claim.

Main training {training}; exact heldout metrics {auxmetrics}; root proxy family macro {out["teacher_macro"]}. Actual trust receipts {a["trust"]}; old gradient {a["gradient"]}. Selected {selected}; separate balanced TTT 144 real states, 20 models {bal}, trust {a["balanced_trust"]}. Distinct model diagnostics {a["diagnostic"]}.

A/AH paired controls {feedback}; frozen AC all B, V inactive. Actual external {dict(ext)}, exact roots {q["search_exact"]}, neural exact {q["neural_exact"]}. All four NN7 pilot {a["external_pilots"]["nn7"]}, historical X1 {a["x1"]}. Main learner arena {q["arenas"]["arena"]["total"]}, native arena {q["arenas"]["arena_native"]["total"]}.

Independent audit {a["native_execution_receipts"]} native executions; counts {a["counts"]}. v17 {a["credits"]}/{a["blocks"]}; before {a["weight_before"]}, after {a["weight_after"]}. Final restoration outside repository.

Review: CAUTION for bounded follow-up; TL measured engineering benefit without proof/output drift, R improves acceptance but local objective and actual decision quality tradeoffs remain. BLOCK for default trust/A/AC/V or general strength claim.
"""
    txt += "\n## Limitations\n" + "\n".join("- " + x for x in lim) + "\n"
    nxt = """# Origin148: measured value-of-learning and direct decision probes

L148 priority: use root stable step D and distinguish T/R loss-budget constraint from true heldout decision effect. Relaxed R accepts more actual auxiliary updates and has local MSE benefit, but additional forward/gradient cost and sparse/biased exact data remain. Compare a validation-informed learning controller using inner train-only calibration splits and outer frozen selection, not test gradients. Learn an actual local value-of-learning coefficient from paired trial data, including acceptance, auxiliary gain, root loss and CPU. Try lower-cost one-shot budget coefficient from directional derivative/curvature bound with one actual validation and fallback, and soft target alpha learned on calibration. Preserve same-state E/X, U, S, G, D/T/R, matched Adam BA/XA; add raw-label Adam EA to isolate exact value label vs extra data. Actual training all23 and new balanced small-domain states; expand independent losing/draw exact references using Hex/C4 only where feasible. Actual play and exact regret separately, no root-loss proxy strength claim.

O148 priority: TL reduces all seven profiled allocation-call counts but not rounded peak. Reduce raw prior clones and path storage by using validated compact immutable spans/arena storage scoped to one search, without relying on TT hash as exact identity. Compare full record parity, actual allocation peak/calls and native uninstrumented costs, larger cap and parallel-compatible scratch path. Separate removal of duplicated legacy visited export and measure. No production default until validated. Preserve true paid ordinal and raw policy order.

A148/V148: AC abstained in all strata; actual A/AH overhead and insufficient discriminative references remain. Do not increase arbitrary thresholds to force activity. Obtain exact or outcome-based decision references and paired actual common-prefix interventions, measure continuation cost and effect on decision change. Learn cheap policy using low-dimensional features with out-of-support abstention; only attempt dual budget price when actual informative pairs support it. V off; historical C3LI P2 and all four NN7 same-model pilot preserved. Generalized Chess960 typed castle adapter remains separate engineering task. Continue compatible engines and real training. Stagewise durable publication, typed evidence credits and safe redundant-backup cleanup.
"""
    commit(
        "C10",
        "Close constrained learning and recoverable measured evidence",
        [
            D / "close147.py",
            D / "REPORT147.json",
            md("REPORT147.md", txt),
            D / "READBACK147.json",
            md("NEXT147.md", nxt),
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
                balanced=bal,
                external=dict(ext),
                credits=a["credits"],
                blocks=a["blocks"],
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
        for l in (BACKUP / "PUBLICATION147.jsonl").read_text().splitlines()
    ]
    ledger = [json.loads(l) for l in (D / "STAGES147.jsonl").read_text().splitlines()]
    with tempfile.TemporaryDirectory(prefix="quartz147-readback-") as td:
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
        for path, h in read(D / "REPORT147.json")["source_hashes"].items():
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
                    show(p["head"], str((D / "MATHHARNESS147.json").relative_to(ROOT)))
                ).hexdigest()
                == s["weights"]
            )
        assert count == r["source_snapshots"]
        assert (
            show(r["head"], str((D / "STAGES147.jsonl").relative_to(ROOT)))
            == (D / "STAGES147.jsonl").read_bytes()
        )
    model_hashes = read(D / "REPORT147.json")["model_hashes"]
    assert len(model_hashes) == 664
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
    write(BACKUP / "FINAL_READBACK147.json", r)
    print(json.dumps(r, indent=2), flush=True)


if __name__ == "__main__":
    report()
    final()
