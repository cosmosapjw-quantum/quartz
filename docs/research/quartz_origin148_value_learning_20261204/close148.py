from checkpoint148 import *
import tempfile, collections as C


def verify_stages(n):
    pub = [
        json.loads(l)
        for l in (BACKUP / "PUBLICATION148.jsonl").read_text().splitlines()
    ]
    ledger = [json.loads(l) for l in (D / "STAGES148.jsonl").read_text().splitlines()]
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
                r["head"] + ":" + str((D / "MATHHARNESS148.json").relative_to(ROOT)),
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

    a = read(D / "AUDIT148.json")
    t = read(D / "TRAIN148.json")
    v = read(D / "VALIDATE148.json")
    f = read(D / "FREEZE148.json")
    b = read(D / "BALANCED148.json")
    P = read(D / "PLAN148.json")
    before = verify_stages(19)
    write(D / "READBACK148.json", before)
    model_hashes = {**f["model_hashes"], **b["models"]}
    assert len(model_hashes) == 846
    data = read(BACKUP / before["manifest"])["data"]
    for p, h in model_hashes.items():
        assert data[p] == h and sha(BACKUP / "objects" / h) == h
    mutable = {D / "MATHHARNESS148.json", D / "STAGES148.jsonl"}
    src = [
        ROOT / x
        for x in git("diff", "--name-only", BASE, "HEAD").splitlines()
        if (ROOT / x).is_file() and ROOT / x not in mutable
    ] + [D / "close148.py"]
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
                        "capture_owned",
                        "encoded_bytes",
                    )
                }
                for arm in (
                    "B",
                    "OS",
                    "OX",
                    "LX",
                    "TL",
                    "CA",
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
            == c["CA_parity"]
            == c["M0_parity"]
            == c["stream_fact_parity"]
            == c["roots"]
        )
        assert (
            len(
                {
                    z["cost"][k]["evals"]
                    for k in ("B", "M0", "OS", "OX", "LX", "TL", "CA")
                }
            )
            == 1
        )
        assert z["cost"]["CA"]["paid"] == z["cost"]["TL"]["paid"] == 0
        assert z["cost"]["CA"]["encoded_bytes"] == z["cost"]["TL"]["encoded_bytes"]
    q = a["quality"]
    sel = read(D / "SELECTION148.json")
    assert (
        set(q["selected"]) == {"rapfi15"} and sel["lanes"]["rapfi15"]["choice"] == "L"
    )
    stop = read(D / "STOP148.json")
    assert all(x["choice"] is None for x in stop["native"].values())
    alloc = read(D / "ALLOC148.json")
    assert all(x["config"] == "B:B" for x in alloc["lanes"].values())
    e = read(D / "EXTERNAL148.json")
    r = read(D / "RAPFI_EXTERNAL148.json")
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
        fit_roots=sum(x["rows"] for x in t["lanes"].values()),
        inner_roots=sum(x["inner"] for x in t["lanes"].values()),
        excluded=sum(x["excluded_roots"] for x in t["lanes"].values()),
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
        training["fit_roots"] == 1101
        and training["inner_roots"] == 368
        and training["pairs"]["retained"] == 399
        and training["label_changes"] == 352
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
        for k in ("M0", "OS", "TL", "CA")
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
            choice=sel["lanes"][l]["choice"],
            loss={
                k: mean(x[k]["loss"] for x in v["lanes"][l]["seeds"].values())
                for k in P["arms"] + ["Q"]
            },
            arena=q["arenas"]["arena"]["per_lane"][l],
        )
        for l in q["selected"]
    }
    soft = {}
    for l, z in v["lanes"].items():
        k = sel["lanes"][l]["inner_soft"]
        loss = lambda a: mean(s[a]["loss"] for s in z["seeds"].values())
        soft[l] = dict(
            choice=k,
            alpha={"X": 0.0, "S": 0.25, "S5": 0.5, "P": 1.0}[k],
            test_loss=loss(k),
            X=loss("X"),
            P=loss("P"),
        )
    h = a["external_pilots"]["profile"]
    hp = {
        arm: sum(
            int(z["metrics"]["calls to allocation functions"].split()[0])
            for z in h["results"]
            if z["arm"] == arm and z["status"] == "PASS"
        )
        for arm in ("TL", "CA")
    }
    lim = [
        "Historical C3LI X1 P2 retained at af2f4c19 with actual historical fixture receipts; no new parallel P2 trial. Four actual NN7 same-checkpoint cap16 pilots on one reused-bank confirm opening pair per model, no strength credit. Native MCTS controller root-only, ordinary interior PUCT, no true physical entropy production or FEP/IIT claim.",
        "3128 roots B/M0/OS/OX/LX/TL/CA same empirical trace and calls; OX/LX/TL/CA same selected typed record and fact sequence. CA flat ordered raw policy spans and inline typed suffix<=3, immutable range not pointer, invalid records accounted; selected materialization uses full replay and copies only selected spans. Old repeated legacy visited export retained for parity, not removed. Capture-owned capacity estimate excludes allocator rounding and unrelated memory; actual heaptrack separate fresh cap256 profiles (main process only, rounded peak requested heap). Timing includes moved capture/validation, audit and expansion subrecord encoding, not entire outer JSON serialization. No production parallel/zero-allocation claim.",
        "Main 17 actual arms, 48 updates two seeds; 1101 fit roots and 368 held-in inner roots, 3 excluded after feature/history dedup. All arms same fit subset and exact/ordinary pair weights, inner excluded from all fit and aux identities. Inner is adaptively consumed; finite B64 proxy, not clean unbiased oracle validation or independent generalization. L finite grid and K estimated local directional curvature with actual one trial and fallback; T/R retain baseline; numerical tolerance only empirical training/inner loss. K estimated positive curvature not global bound. Root stability guarantee relative to actual stable step and float tolerance. Same fit sample count not same actual CPU. EA/XA isolate label same-state same Adam; BA/EA extra data. Inner soft alpha recorded as chosen existing candidate (no new SA checkpoint or separate SA games); no independent credit for alias.",
        "Natural exact holdout remains 243 wins/5 losses/0 draws, not balanced. Separate TTT exact 24 W/D/L per split from independent reachable boards, disjoint main and both earlier balanced panels at board/feature level (not D4 orbits), actual B64 teacher costs and 18 new models. No generalized class-balanced Hex/C4 training. Direct probe covers actual TTT/late Hex/C4 root outcomes; PB/PF share prefix12, 4 ordinary vs forced iterations and ordinary continuation to cap32, only compare exact active matched physical calls, not all runs; branch fallback when VOC score zero. No causal population claim or dynamic price; AC all B after fit, V disabled. Original proposed one-arm posterior is a surrogate.",
        "Actual Rapfi NNUE shared native evaluator for rapfi15, all23 configurations use actual small trained neural models in native inference/arena. Stockfish, GNU Go, MoHex and Pons used as actual external references rather than shared leaf evaluator; standalone Rapfi reference. Finite external recommendations not exact proof. Previous engine mismatch/crash failures preserved; general Chess960 adapter not implemented and no compatible KataGo in previous inventory.",
        "22 new focused native tests, prior20 and proof18 regression and optimized release build, whole suite not run. Native subagent unavailable, independent Python/NumPy/OpenSpiel/torch checks and actual parallel experiment lanes, not independent human review. Corrected stale predecessor imports and file-name constants before actual dependent runs. No production default/main merge. MathHarness v18 evidence updates only from eligible distinct main outer contrasts, no inner-only or diagnostic/alias/censored/historical strength credit; historical bank16384 and stage snapshots20 preserved. Only current-cycle redundant bundles removed; old distinct evidence retained, Dropbox cloud sync unverified.",
    ]
    out = dict(
        base=BASE,
        branch=BR,
        status="COMPACT_RECEIPT_PARITY_INNER_ONE_SHOT_COST_REDUCTION_NO_STRENGTH_PROMOTION",
        theory=read(D / "THEORY148.json"),
        drift=read(D / "DRIFT148.json"),
        panels=panels,
        timing=dict(
            macro={k: math.exp(-mean(z.values())) for k, z in a["cost_blocks"].items()},
            summed=timings,
        ),
        profile_alloc_calls=hp,
        training=training,
        aux_pooled=auxmetrics,
        balanced_mse=bal,
        selected=selected,
        soft_inner_choice=soft,
        teacher_macro={k: mean(z.values()) for k, z in a["teacher_blocks"].items()},
        external_status=dict(ext),
        audit=a,
        model_hashes=model_hashes,
        source_hashes={str(x.relative_to(ROOT)): sha(x) for x in src},
        binary_sha=f["binary_sha"],
        limitations=lim,
    )
    write(D / "REPORT148.json", out)
    txt = f"""# Origin148: compact evidence arena and measured value-of-learning

R1-R10/C1-C10. Historical P2 preserved, no new parallel P2 claim. Theory {out["theory"]}.

Panel totals {panels}. OX/LX/TL/CA exact selected record and fact parity. Matched timing {out["timing"]}; actual heaptrack calls {hp}, {h["parity"]}.

Main training {training}; exact heldout metrics {auxmetrics}; root proxy family macro {out["teacher_macro"]}; actual value-of-learning {a["value"]}. Prior trust {a["trust"]}. Selected {selected}; inner-only soft choice {soft}. Separate balanced TTT 144 actual states {bal}, trust {a["balanced_trust"]}. Distinct model diagnostics {a["diagnostic"]}. No promotion.

Actual paired direct exact probes {a["probe"]}; A/AH actual paired controls; frozen AC all B and V inactive. External {dict(ext)}, exact roots {q["search_exact"]}, neural exact {q["neural_exact"]}. Four NN7 pilot {a["external_pilots"]["nn7"]}, historical X1 {a["x1"]}. Actual main learner arena {q["arenas"]["arena"]["total"]}, native arena {q["arenas"]["arena_native"]["total"]}.

Independent audit {a["native_execution_receipts"]} native executions; counts {a["counts"]}. v18 {a["credits"]}/{a["blocks"]}; before {a["weight_before"]}, after {a["weight_after"]}. Final restoration outside repository.

Review: CAUTION for bounded follow-up; compact memory and one-shot local optimization measured, but heldout playing strength and true decision utility still unresolved. BLOCK for default controller promotion or general P2 claim.
"""
    txt += "\n## Limitations\n" + "\n".join("- " + x for x in lim) + "\n"
    nxt = """# Origin149: decision-calibrated learning and compact evidence integration

L149: one-shot K reduces actual trial count and training cost vs L with similar effective acceptance; local inner gain is not independent decision gain. Fit a cheap per-lane or shared low-dimensional coefficient model on *actual* train-only pairs (slope, curvature residual, root budget, norm, class, cost), use cross-fitting/independent inner outer halves to separate repeated selection from evaluation. Compare same-fit D/R/L/K and matched SGD/Adam EA/XA, plus one-shot root-risk bound and low-cost adaptive soft alpha. Measure actual cost-normalized heldout regret and play; use exact small domains, genuine NN/Rapfi. Do not conflate label correction with additional data. Extend class-balanced TTT to feasible late Hex/C4 exact states; use class-aware loss and true support, not relabel wins.

O149: CA uses compact arena-owned raw policy spans but selected rows still allocate, duplicated legacy export remains. Use a borrowed expansion view for selected materialization and explicit legacy export off/on control, full typed output parity on retained fields. Use actual heaptrack and bounded peak/cost, larger budget; benchmark parallel-compatible ordinary A1 path separately before production. Preserve authentic evaluator debit and typed path proofs.

A149/V149: exact PB/PF probe observed very few actual active equal-debit exact pairs and no improved selected moves there. Enlarge genuinely informative independent matched intervention panel with exact local or complete outcome reference, pre-decision features and actual costs. Compare budget-capped incremental proof or ordinary continuation, no artificial equalization of NN/CPU. Use independent prospective acceptance before enabling risk gates, no threshold loosening simply to activate. Historical C3LI P2 unchanged and four NN7 pilot preserved. Generalized Chess960 typed UCI adapter remains separate engineering obligation. All23 native models and compatible engines; real training and stagewise verification/publish/backup.
"""
    commit(
        "C10",
        "Close value-of-learning and recoverable measured evidence",
        [
            D / "close148.py",
            D / "REPORT148.json",
            md("REPORT148.md", txt),
            D / "READBACK148.json",
            md("NEXT148.md", nxt),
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
                value=a["value"],
                probe=a["probe"],
                soft_counts=dict(C.Counter(z["choice"] for z in soft.values())),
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
        for l in (BACKUP / "PUBLICATION148.jsonl").read_text().splitlines()
    ]
    ledger = [json.loads(l) for l in (D / "STAGES148.jsonl").read_text().splitlines()]
    with tempfile.TemporaryDirectory(prefix="quartz148-readback-") as td:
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
        for path, h in read(D / "REPORT148.json")["source_hashes"].items():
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
                    show(p["head"], str((D / "MATHHARNESS148.json").relative_to(ROOT)))
                ).hexdigest()
                == s["weights"]
            )
        assert count == r["source_snapshots"]
        assert (
            show(r["head"], str((D / "STAGES148.jsonl").relative_to(ROOT)))
            == (D / "STAGES148.jsonl").read_bytes()
        )
    model_hashes = read(D / "REPORT148.json")["model_hashes"]
    assert len(model_hashes) == 846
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
    write(BACKUP / "FINAL_READBACK148.json", r)
    print(json.dumps(r, indent=2), flush=True)


if __name__ == "__main__":
    report()
    final()
