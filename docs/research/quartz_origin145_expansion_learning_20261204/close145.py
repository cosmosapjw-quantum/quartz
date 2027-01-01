from checkpoint145 import *
import tempfile, collections as C


def verify_stages(n):
    pub = [
        json.loads(l)
        for l in (BACKUP / "PUBLICATION145.jsonl").read_text().splitlines()
    ]
    ledger = [json.loads(l) for l in (D / "STAGES145.jsonl").read_text().splitlines()]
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
                r["head"] + ":" + str((D / "MATHHARNESS145.json").relative_to(ROOT)),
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

    a = read(D / "AUDIT145.json")
    t = read(D / "TRAIN145.json")
    v = read(D / "VALIDATE145.json")
    f = read(D / "FREEZE145.json")
    before = verify_stages(19)
    write(D / "READBACK145.json", before)
    model_hashes = f["model_hashes"]
    assert len(model_hashes) == 276
    data = read(BACKUP / before["manifest"])["data"]
    for p, h in model_hashes.items():
        assert data[p] == h and sha(BACKUP / "objects" / h) == h
    mutable = {D / "MATHHARNESS145.json", D / "STAGES145.jsonl"}
    src = [
        ROOT / x
        for x in git("diff", "--name-only", BASE, "HEAD").splitlines()
        if (ROOT / x).is_file() and ROOT / x not in mutable
    ] + [D / "close145.py"]
    panels = {}
    keys = (
        "roots",
        "O_parity",
        "OS_parity",
        "OX_parity",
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
        "A_C_matched",
        "A_changed_best_C",
        "A_changed_best_B",
        "F12_violations",
        "F32_violations",
        "forced",
        "switches",
        "OX_export_cpu",
        "OX_export_wall",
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
                    )
                }
                for arm in ("B", "O", "OS", "OX", "M0", "V", "A", "C", "F12", "F32")
            },
        )
    assert sum(z["counts"]["roots"] for z in panels.values()) == 3128
    for z in panels.values():
        c = z["counts"]
        assert (
            c["O_parity"]
            == c["OS_parity"]
            == c["OX_parity"]
            == c["M0_parity"]
            == c["stream_fact_parity"]
            == c["roots"]
        )
        assert len({z["cost"][k]["evals"] for k in ("B", "M0", "O", "OS", "OX")}) == 1
        assert z["cost"]["OX"]["paid"] == z["cost"]["OS"]["paid"] == 0
    assert panels["test"]["counts"]["A_C_matched"] == 552
    q = a["quality"]
    assert set(q["selected"]) == {"gravity_connect4", "hex5", "tictactoe"}
    stop = read(D / "STOP145.json")
    assert all(x["choice"] is None for x in stop["native"].values())
    e = read(D / "EXTERNAL145.json")
    r = read(D / "RAPFI_EXTERNAL145.json")
    assert len(r["rows"]) == 9
    old = read(RUN / "RAPFI_EXTERNAL145_EMPTY_SEED_MISMATCH.json")
    assert old["rows"] == []
    ext = C.Counter(x["status"] for x in e["references"] + r["rows"])
    aux_n = sum(x["aux"]["retained"] for x in v["lanes"].values())
    assert aux_n == 230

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
        for k in ("B", "J", "E", "X", "P")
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
        actual_models=230,
        model_paths=len(model_hashes),
        unique_model_objects=len(set(model_hashes.values())),
        test_roots=sum(z["test"] for z in v["lanes"].values()),
        test_aux=aux_n,
        inference_parity=v["inference_parity"],
        optimizer_cpu_ns={
            k: sum(
                z["seeds"][ss][k]["train_cpu_ns"]
                for z in t["lanes"].values()
                for ss in z["seeds"]
            )
            for k in ("B", "J", "E", "X", "P")
        },
    )
    assert (
        training["roots"] == 1469
        and training["pairs"]["retained"] == 588
        and training["label_changes"] == 522
        and training["policy_changes"] == 580
    )
    selected = {
        l: dict(
            choice=read(D / "SELECTION145.json")["lanes"][l]["choice"],
            loss={
                k: mean(x[k]["loss"] for x in v["lanes"][l]["seeds"].values())
                for k in ("B", "J", "E", "X", "P")
            },
            arena=q["arenas"]["arena"]["per_lane"][l],
        )
        for l in q["selected"]
    }
    timings = {
        k: {
            j: sum(z.get(k + "_timing_" + j, 0) for z in a["search"]["test"].values())
            for j in ("cpu", "wall")
        }
        for k in ("B", "M0", "O", "OS")
    }
    lim = [
        "Historical C3LI X1 P2 preserved at af2f4c19 and 75 actual X1 fixture receipts, no new parallel A1 arena. Historical .48427984 ratio, .55333333 score, 600 games/300 pairs; historical confidence bounds imported, not recomputed. Four NN7 hashes verified, only X1 actual rerun this cycle.",
        "All 3128 roots B/M0/O/OS/OX same empirical trace and actual evaluator calls, O/OS/OX identical fact sequence/bounds. 1104 paired reverse-order timing comparisons, 4416 searches. OS one stream of edge hints reduces counted edge reads modestly, macro OS/O .979259, not a large speedup. M0/B .680445, synchronous path only. OX capture+export not randomized paired timing; export creates rows for all captured evaluations and also repeats visited export, actual train export CPU 4.067s; no equal-wall or allocator claim. Raw selected receipt contains actual value/prior and paid ordinal, no extra calls or visit synthesis. Need avoid eager full row materialization for all captured candidates.",
        "Typed receipt exact association depth1..3, first genuine evaluator response passed directly to same expand_with_result_in_place. 588 paired training examples after joint feature/history duplicate exclusion; 455 same-depth, others nearest depth, not exact same-state J/E, no canonical state proof across transpositions. E/X/P identical states/weights; J/E share root and sample counts and .5 root mass, not identical depth for all. Exact labels and raw values differ 522; policy 580. Class imbalance remains severe, raw train selected 590 wins/9 losses/0 draws, heldout 224 wins/6 losses/0 draws. No claim generalization to all classes; losses remain poor, no draws measured. Actual 230 trainings two seeds, 32 Adam updates, measured optimizer CPU differs. Proof-selected versus ordinary data is descriptive, not randomized selection of exact fact existence.",
        "Local heldout exact MSE .762207 E -> .298258 X -> .234677 P on 230 paired exact states, two seed averages, no independent seed/sample multiplication. On disagreement subset 185 states, .678786 E -> .237780 X. Root macro X/E +1.492%, P/X -1.460%; exact policy support may exclude other true optimal actions. Selected X C4, P Hex and TTT; 24 selected games 13W11L, small and correlated. TTT actual exact-root B27/38 -> Q31/38, regret15->10, 5W3L; Hex/C4 4W4L each. No statistical strength/noninferiority claim. Reused-opening 640 distinct-checkpoint diagnostic games are not independent selection evidence, hard P/X diagnostic 46W89L2D23censored. P not promoted.",
        "A conditional one-arm Bellman utility per iteration .01, horizon8, receding actual root stats, recompute all arms after each purchase. 489 eligible root opportunities, 3756 feedback decisions, 3717 forced iterations, 3213 branch switches, 450/489 full 8 purchases; actual 552/552 physical-call match A/C, 5 changed final decisions, A/C CPU cost rises. Model assumes stationary Beta and fixed competitor within imagined horizon, actual MCTS not calibrated and actual replan multiarm not globally optimal. Not a true posterior, no superior performance claim. V remains inactive after prior rejection: no new risk re-fit or outcome-based full reference. Test finite refs 426/552 flat; fixed F12/F32 actual violations 34/20. Exact 40-root subset separate.",
        "All23 native configurations six game families; actual external Stockfish6 GNU Go12 Pascal Pons8 MoHex1 (two exit -11), official Rapfi8/9 (one Renju rule mismatch). Initial standalone Rapfi invocation used prior 144 seed selector and produced zero rows, preserved C08 historical evidence and raw empty JSON, corrected selector derives current seed from PLAN, asserts9 rows and actually ran; corrected script+JSON in C10. Chess960 prior single transition equivalence retained, no general adapter change. No compatible KataGo in previous inventory. Rapfi native24 games identical evaluator gate inactive. No force-incompatible engine rules.",
        "Actual R1-R10/C1-C10 stage evidence, observed RED/GREEN on Bellman fixture, new16+old14+proof18 tests, optimized release build; whole suite not run. Generator formatting assertion initially failed before new native source was written, fixed exact marker and retained successful run; no claim of clean first attempt. No native subagent capability; serial orchestration, parallel lane execution, independent Python/NumPy/OpenSpiel verification, not independent peer review. Only research CLI, no default or merge. Actual compute on local host, CPU training small models, no GPU/full self-play.",
        "MathHarness v15 typed 8 updates / 44 family blocks; historical bank16384 retained. No duplicate historical/alias/censored/diagnostic credit, inactive V unchanged, no isolated capture cost credit since unpaired. Stagewise snapshots, numerical updates only on new eligible evidence. Only current-cycle redundant cumulative bundles removed after hash and ancestry checks; prior distinct backups kept, Dropbox cloud sync unverified.",
    ]
    out = dict(
        base=BASE,
        branch=BR,
        status="AUTHENTIC_FIRST_EXPANSION_SIGNAL_RECOVERED_VALUE_LABEL_LOCAL_GAIN_FEEDBACK_NOT_PROMOTED",
        theory=read(D / "THEORY145.json"),
        drift=read(D / "DRIFT145.json"),
        panels=panels,
        timing=dict(
            macro={k: math.exp(-mean(z.values())) for k, z in a["cost_blocks"].items()},
            summed=timings,
        ),
        training=training,
        aux_pooled=auxmetrics,
        selected=selected,
        teacher_macro={k: mean(z.values()) for k, z in a["teacher_blocks"].items()},
        external_status=dict(ext),
        audit=a,
        model_hashes=model_hashes,
        source_hashes={str(x.relative_to(ROOT)): sha(x) for x in src},
        binary_sha=f["binary_sha"],
        limitations=lim,
    )
    write(D / "REPORT145.json", out)
    txt = f"""# Origin145: authentic first-expansion learning and finite-horizon feedback

R1-R10/C1-C10. Historical P2 preserved without new A1 claim. Theory {out["theory"]}.

Panel totals {panels}. Same empirical trace across all 3128 roots, O/OS/OX exact facts identical. Timing {out["timing"]}. Capture+export separately measured and not isolated randomized timing; export costly, next optimize lazy materialization.

Training {training}. J/E/X/P same sample counts and parent mass; E/X/P identical states, J depth-preferred ordinary controls. Actual exact label changes 522, policy580. Holdout exact metrics by class/disagreement {auxmetrics}. Root proxy macro {out["teacher_macro"]}; selected {selected}; exact root/NN checks {q["search_exact"]} {q["neural_exact"]}. Actual selected learner games 24 13W11L, not superiority. Diagnostics {a["diagnostic"]}.

Actual Bellman feedback { {k: x for k, x in a["counts"].items() if k.startswith("purchased_") or k in ("feedback_checks", "feedback_roots", "forced_steps", "feedback_switches")} }; A/C matched calls all552, 5 changed decisions, higher CPU. V inactive prior rejection. External {dict(ext)}; Rapfi selector repair preserved; X1 fixtures {a["x1"]}.

Audit {a["native_execution_receipts"]} actual native searches; {a["counts"]}; v15 {a["credits"]}/{a["blocks"]}, before {a["weight_before"]}, after {a["weight_after"]}. Actual native arena {q["arenas"]["arena_native"]["total"]}, learner arena {q["arenas"]["arena"]["total"]}. Final restoration outside repository.

Review verdict: CAUTION for bounded research and future controlled experiment; BLOCK for production A/V/P or general strength claim. Strong local value-label gain, positive TTT exact-root pilot, not general. No production default change.
"""
    txt += "\n## Limitations\n" + "\n".join("- " + x for x in lim) + "\n"
    nxt = """# Origin146: evidence-selective learning and calibrated receding-horizon control

L146 priority: X/E exact-label local gain confirmed, root macro small and TTT positive; P/X root and game diagnostics adverse. Keep X and conditional policy support as separate mutations. Replace eager export of all first-expansion rows with a typed-path index and selection using raw receipt scalar and proof value before materializing selected features/prior. Retain actual paid ordinal and exact rule replay, no fake visits. Compare OX old versus lazy export on same trace and selected pair identities, measure full capture/export/serialization CPU and memory. Use larger fresh class-balanced exact domains; deliberately sample losing and draw positions via actual on-policy or exact-oracle strata, not relabeling wins. Test per-class risk and gradient-conflict/dot product on disjoint calibration. Matched J/E/X/P plus value-only auxiliary head and gradient projection on root loss, actual neural training all23, select before independent roots/games. Preserve actual NN7/Rapfi and external engine identities.

A146: feedback switches 3213, full horizon450/489, only 5 changed final choices and higher CPU. Learn cost and action gain from actual paired interventions, using low-dimensional pre-decision sufficient features from actual prefix; freeze calibration before new holdout. Compare contiguous branch vs hysteresis/switch penalty vs adaptive replan, compare exact physical debit AND CPU, use real continuation outcomes where available. Dynamic shadow price via dual budget constraint, not arbitrary fixed .01. Use Bellman one-arm bound only within its assumptions; no true Bayesian claim.

V146: no refit 145; build actual outcome-based decision reference on bounded exact games and paired full continuation with frozen evaluator. Retain explicit fixed budget controls; sufficient discriminative coverage before tuning. Preserve C3LI historical P2; separate new A1 parallel tests.

M146/OS146: M0 native savings reproduced, OS reduces edge reads and small cost; benchmark actual parallel-compatible scratch reuse and allocation/peak under larger budget, no default until parity. H146 typed Chess960 mapping and independent transition tests, preserve Renju and MoHex failures. All23 native and actual compatible external references. Stagewise verified backup/push and evidence-based weights; do not convert local teacher MSE into strength credit.
"""
    commit(
        "C10",
        "Close first-expansion learning, feedback and recoverable evidence",
        [
            D / "close145.py",
            D / "REPORT145.json",
            md("REPORT145.md", txt),
            D / "READBACK145.json",
            md("NEXT145.md", nxt),
            D / "rapfi145.py",
            D / "RAPFI_EXTERNAL145.json",
        ],
    )


def final():
    r = verify_stages(20)
    bundle = BACKUP / r["bundle"]
    pub = [
        json.loads(l)
        for l in (BACKUP / "PUBLICATION145.jsonl").read_text().splitlines()
    ]
    ledger = [json.loads(l) for l in (D / "STAGES145.jsonl").read_text().splitlines()]
    with tempfile.TemporaryDirectory(prefix="quartz145-readback-") as td:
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
        for path, h in read(D / "REPORT145.json")["source_hashes"].items():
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
                    show(p["head"], str((D / "MATHHARNESS145.json").relative_to(ROOT)))
                ).hexdigest()
                == s["weights"]
            )
        assert count == r["source_snapshots"]
        assert (
            show(r["head"], str((D / "STAGES145.jsonl").relative_to(ROOT)))
            == (D / "STAGES145.jsonl").read_bytes()
        )
        rp = str((D / "RAPFI_EXTERNAL145.json").relative_to(ROOT))
        assert (
            json.loads(show(pub[17]["head"], rp))["rows"] == []
            and len(json.loads(show(r["head"], rp))["rows"]) == 9
        )
    model_hashes = read(D / "FREEZE145.json")["model_hashes"]
    assert len(model_hashes) == 276
    data = read(BACKUP / r["manifest"])["data"]
    for path, h in model_hashes.items():
        assert data[path] == h and sha(BACKUP / "objects" / h) == h
    r.update(
        model_checkpoint_paths_verified=len(model_hashes),
        unique_model_objects_verified=len(set(model_hashes.values())),
        isolated_delta_restore="VERIFIED_FROM_SHALLOW_BASE",
        isolated_stage_snapshots=count,
        isolated_weight_snapshots=20,
        rapfi_initial_empty_and_corrected_versions_verified=True,
        source_hash_policy="IMMUTABLE_FINAL_PLUS_STAGE_SCOPED_MUTABLE",
    )
    assert not git("status", "--porcelain")
    write(BACKUP / "FINAL_READBACK145.json", r)
    print(json.dumps(r, indent=2), flush=True)


if __name__ == "__main__":
    report()
    final()
