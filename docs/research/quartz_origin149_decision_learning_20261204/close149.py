from checkpoint149 import *
import tempfile, collections as C


def verify_stages(n):
    pub = [
        json.loads(l)
        for l in (BACKUP / "PUBLICATION149.jsonl").read_text().splitlines()
    ]
    ledger = [json.loads(l) for l in (D / "STAGES149.jsonl").read_text().splitlines()]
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
                r["head"] + ":" + str((D / "MATHHARNESS149.json").relative_to(ROOT)),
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

    a = read(D / "AUDIT149.json")
    t = read(D / "TRAIN149.json")
    v = read(D / "VALIDATE149.json")
    f = read(D / "FREEZE149.json")
    b = read(D / "BALANCED149.json")
    lb = read(D / "LATE_BALANCED149.json")
    P = read(D / "PLAN149.json")
    before = verify_stages(19)
    write(D / "READBACK149.json", before)
    model_hashes = {**f["model_hashes"], **b["models"], **lb["models"]}
    assert len(f["model_hashes"]) == 23 * 2 * (len(P["arms"]) + 1)
    data = read(BACKUP / before["manifest"])["data"]
    for p, h in model_hashes.items():
        assert data[p] == h and sha(BACKUP / "objects" / h) == h
    mutable = {D / "MATHHARNESS149.json", D / "STAGES149.jsonl"}
    src = [
        ROOT / x
        for x in git("diff", "--name-only", BASE, "HEAD").splitlines()
        if (ROOT / x).is_file() and ROOT / x not in mutable
    ] + [D / "close149.py"]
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
                    "DV",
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
    assert sum(z["counts"]["roots"] for z in panels.values()) == 23 * (64 + 3 * 24)
    for z in panels.values():
        c = z["counts"]
        assert (
            all(
                c[k + "_parity"] == c["roots"]
                for k in ("OS", "OX", "LX", "TL", "CA", "DV", "M0")
            )
            and c["stream_fact_parity"] == c["roots"]
        )
        assert (
            len(
                {
                    z["cost"][k]["evals"]
                    for k in ("B", "M0", "OS", "OX", "LX", "TL", "CA", "DV")
                }
            )
            == 1
        )
        assert z["cost"]["CA"]["paid"] == z["cost"]["DV"]["paid"] == 0
        assert z["cost"]["CA"]["encoded_bytes"] == z["cost"]["DV"]["encoded_bytes"]
    q = a["quality"]
    sel = read(D / "SELECTION149.json")
    stop = read(D / "STOP149.json")
    assert all(x["choice"] is None for x in stop["native"].values())
    alloc = read(D / "ALLOC149.json")
    e = read(D / "EXTERNAL149.json")
    r = read(D / "RAPFI_EXTERNAL149.json")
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
        decision_rows=sum(x["decision_rows"] for x in t["lanes"].values()),
        decision_exact=sum(x["decision_exact"] for x in t["lanes"].values()),
        decision_reference_wall_ns=sum(
            x["decision_wall_ns"] for x in t["lanes"].values()
        ),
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
        actual_late_models=len(lb["models"]),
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
        for k in ("OS", "CA", "BV", "DV")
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
        for arm in ("CA", "BV", "DV")
    }
    lim = [
        "Historical C3LI X1 P2 retained from af2f4c19 with actual historical fixtures; four genuine NN7 same-model short cap16 pilot, not independent P2 trial. Original root-only controller, ordinary interior PUCT, separate parallelism. No production default, main merge, or new parallel A1 result. No literal thermodynamic entropy or biological FEP/IIT claim.",
        "CA/BV/DV differ only selected-row borrowing and avoiding duplicate legacy export. DV retains the legacy output (not a separate lean-output ABI); raw policy still stored in arena, actual legal map and selected replay remain. Whole trace, proof and selected/legacy records parity on primary and reverse timing; capacity estimate not actual peak. Heaptrack fresh isolated processes, main process only, rounded peak heap. Timing includes audit/export and expansion encoding, not entire outer serialization; no peak/zero-allocation/parallel claim without measured evidence.",
        "Actual historical K feasibility model uses 555 tried proposals from prior train-only logs, excludes untried scales; leave-one-family-out predictive calibration is adverse in some families and gate is exploratory. H skips predicted p<=.5 in rectangular support, fallback K outside. Not calibrated gain estimator or counterfactual scale optimizer. Previous logs used for fitting, not counted again as new strength evidence. H and M trajectories can diverge from K. M guard upper delta exact over interval box and actual sampled prior distribution, averaged only informative inner roots relative to stable root-only step. No guarantee for each row, whole trajectory, final deterministic MCTS, or unseen roots. Exact inner acquisitions separately timed; training/inner/outer distinct histories/features, not D4 symmetry or independent population sampling. Numeric tolerance 1e-7. Separate exact prior regret measured on test roots, not actual MCTS choice regret. L/K independent replay; H/M full receipt math checked but not separate full optimizer reexecution.",
        "All19 actual arms, 48 updates, two init seeds; fit and inner separation preserved. EA/XA same state same Adam label correction, BA/EA extra data. Inner soft alpha selection is an alias of actual existing candidate, no separate SA training or arena. Root finite reference loss surrogate, not exact regret. Natural class bias persists. Balanced TTT and additional late Hex/C4 actual probe-labelled conditional training where available; exact class coverage and excluded classes explicit. Late balanced results are learned prior metrics, not native MCTS on those custom states, no main selection or strength credit.",
        "288 prospective PB/PF roots (96 each small lane) requested; actual legal history may end early, only independently exact late-domain references. Matched physical-debit active subset measured; selection on matching may bias sample, no all-state causal claim. Same prefix12, forced4 then ordinary to cap32, fallback visited branch when Bellman zero; no dynamic calibrated price. AC may abstain; V remains inactive. External engine references not all shared leaf evaluators; actual Rapfi NNUE in rapfi15 and standalone reference, all23 actual small NN. No generalized Chess960 mapping, no compatible KataGo from prior inventory.",
        "Actual RED/GREEN, 24 focused tests, prior22 and proof18, release optimized; full suite not run. R07 initial report failed due local D shadowing path, exact same finite computation rerun after fix. Native generator failed exact count assertion for two arm lists before writing source, repaired both and tested. Raw failure evidence retained. Native subagent unavailable; actual independent Python/NumPy/OpenSpiel and parallel lane execution, not independent peer review. Main loader trims only after full receipt validation, immutable raw retained.",
        "MathHarness v19 updates distinct prospective outer root, exact prior decision, measured matched cost and cost-only training axes; no inner-only or old historical/diagnostic/alias/censored strength credit. Stagewise snapshots and historical bank16384 preserved. Only same-cycle redundant cumulative bundles removed after ancestry, hashes, remote readback; previous unique evidence kept. Dropbox cloud synchronization not checked.",
    ]
    out = dict(
        base=BASE,
        branch=BR,
        status="BORROWED_EVIDENCE_PARITY_DECISION_GUARD_AND_HISTORICAL_GATE_SCOPED_NO_STRENGTH_PROMOTION",
        theory=read(D / "THEORY149.json"),
        drift=read(D / "DRIFT149.json"),
        panels=panels,
        timing=dict(
            macro={k: math.exp(-mean(z.values())) for k, z in a["cost_blocks"].items()},
            summed=timings,
            direct_DV_CA=math.exp(
                mean(
                    [
                        mean(
                            z["log_cost"]["DVvsCA"]
                            for l, z in a["search"]["test"].items()
                            if (
                                (
                                    "gomoku"
                                    if l.startswith(("gomoku", "rapfi"))
                                    else "go"
                                    if l.startswith("go")
                                    else "chess"
                                    if l.startswith("chess")
                                    else l
                                )
                                == g
                            )
                        )
                        for g in (
                            "gomoku",
                            "go",
                            "chess",
                            "gravity_connect4",
                            "hex5",
                            "tictactoe",
                        )
                    ]
                )
            ),
        ),
        profile_alloc_calls=hp,
        training=training,
        aux_pooled=auxmetrics,
        balanced_mse=bal,
        late_balanced=a["late_balanced"],
        selected=selected,
        soft_inner_choice=soft,
        teacher_macro={k: mean(z.values()) for k, z in a["teacher_blocks"].items()},
        external_status=dict(ext),
        allocation={l: z["config"] for l, z in alloc["lanes"].items()},
        audit=a,
        model_hashes=model_hashes,
        source_hashes={str(x.relative_to(ROOT)): sha(x) for x in src},
        binary_sha=f["binary_sha"],
        limitations=lim,
    )
    write(D / "REPORT149.json", out)
    txt = f"""# Origin149: borrowed evidence and decision-calibrated learning

R1-R10/C1-C10; original thesis and historical scoped P2 preserved. Theory {out["theory"]}.

Panels {panels}; exact CA/BV/DV selected and legacy parity. Matched timing {out["timing"]}; actual heaptrack calls {hp}, {h["parity"]}. No production parallel or generalized speed claim.

Training {training}; exact heldout interior {auxmetrics}; root proxy family macro {out["teacher_macro"]}. Previous actual K feasibility and family CV {a["decision"]["history"]}; actual H/M {a["decision"]["per_arm"]}; inner reference scope {a["decision"]["inner"]}. Original L/K {a["value"]}. Exact test prior regret {a["exact_prior"]}; actual native B/Q exact choices {q["neural_exact"]}; selected {selected}; inner soft {soft}. TTT balanced {bal}; late exact conditional learning {a["late_balanced"]}. Distinct actual games {a["diagnostic"]}.

Actual larger direct probes {a["probe"]}; AC {out["allocation"]} and V off. External {dict(ext)}; actual NN7 {a["external_pilots"]["nn7"]}; X1 {a["x1"]}; main learner arena {q["arenas"]["arena"]["total"]}, native arena {q["arenas"]["arena_native"]["total"]}.

Independent audit {a["native_execution_receipts"]} native executions; counts {a["counts"]}; v19 {a["credits"]}/{a["blocks"]}; weight before {a["weight_before"]} and after {a["weight_after"]}. Separate optimizer-cost axis {a["learner_cost"]}; exact prior credit {a["exact_prior_credit"]}.

Review: CAUTION bounded scientific follow-up; no general playing-strength, production promotion or new P2 claim. Robust paired prior certificate and measured cost are distinct from actual game outcome.
"""
    txt += "\n## Limitations\n" + "\n".join("- " + x for x in lim) + "\n"
    nxt = """# Origin150: decision-first metacontroller and authentic evidence economy

L150: use actual Origin149 H/M outcomes, historical family-transfer failures and measured exact test prior vs actual MCTS distinction. Replace single historical feasibility probability with a family-conditioned hierarchical estimate and a calibrated lower bound on *net gain*, including cost of trying vs abstaining; fit on previous train-only trajectories, retain K as fallback. Explore paired direct decision loss at stable base, gradient using exact legal value vector where available, or piecewise directional derivative of the robust paired bound when partial. Explicitly use mean prior regret versus final search decision, and train small networks with independent outer actual exact regret and real game results. Preserve EA/XA and E/X label controls; extend late balanced true classes with larger genuine acquisition, no artificial relabeling. Soft policy scale per state should be tied to proven dominance margin and uncertainty, not tuned to signature.

O150: DV preserves entire legacy output while eliminating repeated legacy export; next test explicit legacy-off ABI with actual consumer migration and semantic parity on retained fields. Further avoid duplicate path replay and temporary per-row map if measured beneficial, and use parallel-compatible scratch with actual allocator and timing. Keep main production unchanged until correct parallel equality and scoped P2 trial.

A150/V150: enlarge actual common-prefix intervention only on independently discriminative exact/complete-outcome roots; test multiple admissible computations (short ordinary continuation, targeted branch and bounded exact proof) with measured physical call and CPU cost separately. Estimate direct expected regret gain rather than entropy or proxy alone; avoid conditioning all claims on matched-call subset; collect prospective resource-controlled comparison. Freeze before independent acceptance. V remains off unless adequate actual evidence. Keep historical C3LI and all four NN7, compatible engines, all23 native actual training, stagewise publication and duplicate-safe recovery.
"""
    commit(
        "C10",
        "Close decision-calibrated learning and recoverable evidence",
        [
            D / "close149.py",
            D / "REPORT149.json",
            md("REPORT149.md", txt),
            D / "READBACK149.json",
            md("NEXT149.md", nxt),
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
                decision=a["decision"]["per_arm"],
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
        for l in (BACKUP / "PUBLICATION149.jsonl").read_text().splitlines()
    ]
    ledger = [json.loads(l) for l in (D / "STAGES149.jsonl").read_text().splitlines()]
    with tempfile.TemporaryDirectory(prefix="quartz149-readback-") as td:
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
        for path, h in read(D / "REPORT149.json")["source_hashes"].items():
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
                    show(p["head"], str((D / "MATHHARNESS149.json").relative_to(ROOT)))
                ).hexdigest()
                == s["weights"]
            )
        assert count == r["source_snapshots"]
        assert (
            show(r["head"], str((D / "STAGES149.jsonl").relative_to(ROOT)))
            == (D / "STAGES149.jsonl").read_bytes()
        )
    model_hashes = read(D / "REPORT149.json")["model_hashes"]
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
    write(BACKUP / "FINAL_READBACK149.json", r)
    print(json.dumps(r, indent=2), flush=True)


if __name__ == "__main__":
    report()
    final()
