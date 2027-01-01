from checkpoint144 import *
import tempfile, collections as C


def verify_stages(n):
    pub = [
        json.loads(l)
        for l in (BACKUP / "PUBLICATION144.jsonl").read_text().splitlines()
    ]
    ledger = [json.loads(l) for l in (D / "STAGES144.jsonl").read_text().splitlines()]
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
                r["head"] + ":" + str((D / "MATHHARNESS144.json").relative_to(ROOT)),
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

    a = read(D / "AUDIT144.json")
    t = read(D / "TRAIN144.json")
    v = read(D / "VALIDATE144.json")
    f = read(D / "FREEZE144.json")
    before = verify_stages(19)
    write(D / "READBACK144.json", before)
    model_hashes = f["model_hashes"]
    assert len(model_hashes) == 276
    data = read(BACKUP / before["manifest"])["data"]
    for p, h in model_hashes.items():
        assert data[p] == h and sha(BACKUP / "objects" / h) == h
    mutable = {D / "MATHHARNESS144.json", D / "STAGES144.jsonl"}
    src = [
        ROOT / x
        for x in git("diff", "--name-only", BASE, "HEAD").splitlines()
        if (ROOT / x).is_file() and ROOT / x not in mutable
    ] + [D / "close144.py"]
    panels = {}
    for sp, z in a["search"].items():
        keys = (
            "roots",
            "S_parity",
            "OX_parity",
            "M0_parity",
            "O_S_bound_match",
            "OX_root_exact_new",
            "OX_teacher_cert",
            "aux_rows",
            "aux_value_changed",
            "aux_policy_changed",
            "aux_exact_wins",
            "aux_exact_draws",
            "aux_exact_losses",
            "aux_examined",
            "aux_missing_node",
            "aux_missing_visits",
            "aux_mismatched_legal",
            "reference_flat",
            "reference_informative",
            "V_stops",
            "V_saved",
            "V_violations",
            "V_informative_stops",
            "F12_saved",
            "F12_violations",
            "F32_saved",
            "F32_violations",
            "A_C_matched",
            "A_changed_best_C",
            "A_changed_best_B",
            "A_C_informative",
            "timing_pairs",
            "OX_export_wall",
            "OX_export_cpu",
        )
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
                for arm in ("B", "S", "OX", "M0", "V", "A", "C", "F12", "F32")
            },
        )
    assert sum(z["counts"]["roots"] for z in panels.values()) == 3128
    for z in panels.values():
        c = z["counts"]
        assert c["S_parity"] == c["OX_parity"] == c["M0_parity"] == c["roots"]
        assert len({z["cost"][k]["evals"] for k in ("B", "M0", "S", "OX")}) == 1
        assert z["cost"]["OX"]["paid"] == z["cost"]["S"]["paid"] == 0
    assert panels["test"]["counts"]["A_C_matched"] == 552
    q = a["quality"]
    assert q["selected"] == ["tictactoe"]
    fit = read(D / "FIT144.json")
    stop = read(D / "STOP144.json")
    fit_n = sum(x["choice"] is not None for x in fit["native"].values())
    stop_n = sum(x["choice"] is not None for x in stop["native"].values())
    assert (fit_n, stop_n) == (1, 0)
    e = read(D / "EXTERNAL144.json")
    r = read(D / "RAPFI_EXTERNAL144.json")
    ext = C.Counter(x["status"] for x in e["references"] + r["rows"])
    castle = read(D / "CASTLE_RECHECK144.json")
    assert castle["native_result"] == castle["stockfish_result"]
    aux_n = sum(x["aux"]["retained"] for x in v["lanes"].values())
    assert aux_n == 179
    auxmetrics = {
        k: {
            j: sum(
                z["aux"]["retained"]
                * mean(x[k]["interior_exact"][j] for x in z["seeds"].values())
                for z in v["lanes"].values()
                if z["aux"]["retained"]
            )
            / aux_n
            for j in ("mse", "known_optimal_mass")
        }
        for k in ("B", "R", "I", "X", "P")
    }
    training = dict(
        configs=len(t["lanes"]),
        roots=sum(x["rows"] for x in t["lanes"].values()),
        aux={
            k: sum(z["aux"].get(k, 0) for z in t["lanes"].values())
            for k in (
                "raw",
                "retained",
                "parents",
                "duplicates_or_excluded",
                "conflicting_rows",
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
            for k in ("B", "R", "I", "X", "P")
        },
    )
    assert (
        training["roots"] == 1469
        and training["aux"]["retained"] == 409
        and training["label_changes"] == 19
        and training["policy_changes"] == 23
    )
    ttt = v["lanes"]["tictactoe"]
    ttt_gain = {
        k: mean(
            (z["B"]["loss"] - z[k]["loss"]) / z["B"]["loss"]
            for z in ttt["seeds"].values()
        )
        for k in ("R", "I", "X", "P")
    }
    timings = {
        k: {
            j: sum(z.get(k + "_timing_" + j, 0) for z in a["search"]["test"].values())
            for j in ("cpu", "wall")
        }
        for k in ("B", "M0", "S", "O")
    }
    lim = [
        "Historical C3LI X1 P2 preserved by git history and 75 actual fixture receipts, no new parallel A1 arena in this cycle. Historical cost ratio .48427984 and score .55333333, 600 games/300 pairs; prior confidence limits imported, not recomputed. Four NN7 external checkpoint hashes verified, new X1 historical fixture only.",
        "M0/O have the same reused synchronous scratch iteration and root-bound update path, differing only by observer; B/S use legacy engine.run segments. 3128 same empirical traces and equal physical evaluator calls per root, 1104 randomized/reversed timing pairs. Actual wall/CPU composite family macro is descriptive and does not measure a production parallel path or independent process latency. O timing includes validation/audit; OX export separately measured. O edge reads now include preflight inspection, unlike Origin143 partial edge counter. O/S root bounds match 3123/3128. No allocator or RSS measurement, no dense index claim.",
        "Interior examples are at most four per root, actual nonterminal path facts replayed and matched legal edge sets, positive child visits, exact value current actor, empiric value from same native node. Known optimal support may be a strict subset of all optimal actions. TT lookup used for empirical stats only; typed path proof authority. Feature collision exclusion and history dedup are conservative, not exhaustive canonical game-state equivalence. Parent auxiliary total .5 when retained examples exist. 338 independent small-game minimax checks and 569 independent feature checks, not complete independent all-game encoder proof.",
        "Among 2154 examined training facts 1735 have no positive child visits, so export missing those is intentional, no imputation. 419 raw exports, 411 after root dedup, 409 retained, 205 parent roots. Actual label changes 19 and policy changes 23, highly imbalanced exact values (411 wins, 6 draws, 2 losses before root dedup). Same-state I/X/P isolate label effects, root-only B/R differ in sample count, identical optimizer steps but not equal optimizer CPU. 179 deduplicated holdout interior examples, mostly exact wins; no all-state generalization claim. P selected only TTT, 8 games 4W4L; no promotion. Root proxy B256 and exact separate, diagnostic games reuse openings.",
        "V absolute pseudo-risk plus price plus informativeness: fit one lane Connect4, actual independent acceptance failure (10 halts, 226 saved, one >.1 violation .828125, mean .0237630). No lane accepted, test and native arena V inactive; not evidence of risk-free halts. F12/F32 fixed controls have 38/29 proxy violations. Reference 403/552 flat, 89/552 spread>.1; longer rollout references 16/32 are still finite, not true posterior or independent outcome samples, especially deterministic Rapfi. No new strength/efficiency claim.",
        "A uses total Beta-binomial expected gain minus .005*m logical price; conditional binary model only, not MCTS calibrated belief or CPU optimum. Actual 497 opportunities, 15 no block, 6 m2, 26 m4, 450 m8; 3716 forced steps. Equal actual calls matched on all 552 roots, decisions changed on 434, finite proxy effects heterogeneous. A vs C actual CPU increased; no playing-strength claim. A and C differ in visits and exact iteration path; same physical calls not same all-resource cost.",
        "All 23 native configurations in six families; Stockfish 6/6, GNU Go 11/12 (one resign/incompatible), Pascal Pons 8/8, MoHex 1/3 (two exit -11), official Rapfi 8/9 (one Renju rule mismatch). Actual historical Chess960 g1h1 vs g1g1 transitions produced identical FEN, localized notation mismatch, not global rules audit or production adapter correction. No compatible KataGo in previous inventory. 40 small root exact oracles, real pretrained Rapfi 24 same-evaluator native games gate inactive. Censored games not draws. External references not used to override native legal moves.",
        "14 focused Rust tests including observed RED/GREEN support and native extraction, previous 12+18 regression tests, optimized release build; whole suite not run. No native subagent capability; serial orchestration plus parallel lane execution and independent Python/NumPy/OpenSpiel checks, not independent expert review. Research-only CLI module, no default/merge. Actual code and model data held in authorized local repo and backup.",
        "MathHarness v14 9 updates / 43 blocks; no credit to historical fixtures, duplicate model aliases, censored/diagnostic playing strength, or flat reference risk. Stagewise mass snapshots, no invented evidence update on stages without new data. Historical bank retained. Only duplicate cumulative bundles of this cycle removed after content and ancestry checks; prior distinct evidence kept. Local Dropbox backup verified; cloud sync not verified.",
    ]
    out = dict(
        base=BASE,
        branch=BR,
        status="MATCHED_LOOP_COST_ATTRIBUTED_INTERIOR_DATA_GAIN_EXACT_LABEL_INCREMENT_WEAK_RISK_REJECTED",
        theory=read(D / "THEORY144.json"),
        drift=read(D / "DRIFT144.json"),
        panels=panels,
        timing=dict(
            macro={k: math.exp(-mean(z.values())) for k, z in a["cost_blocks"].items()},
            summed=timings,
        ),
        risk=dict(fit_lanes=fit_n, accepted_lanes=stop_n, stop=stop),
        training=training,
        aux_pooled=auxmetrics,
        ttt_relative_loss_gain=ttt_gain,
        teacher_macro={k: mean(z.values()) for k, z in a["teacher_blocks"].items()},
        external_status=dict(ext),
        castle=castle,
        audit=a,
        model_hashes=model_hashes,
        source_hashes={str(x.relative_to(ROOT)): sha(x) for x in src},
        binary_sha=f["binary_sha"],
        limitations=lim,
    )
    write(D / "REPORT144.json", out)
    txt = f"""# Origin144: interior evidence and matched observer cost

R1-R10/C1-C10. Historical P2 retained without new A1 claim. Theory {out["theory"]}.

Matched timing macro {out["timing"]["macro"]}; aggregate {timings}. O/M0 measures observer overhead after removing loop confound, including exact fact audit; OX export separate. All panel empirical traces match. Panel totals {panels}.

Interior learning {training}. Same-state I/X/P, no additional evaluator calls. Exact interior holdout pooled {auxmetrics}. Root proxy macro {out["teacher_macro"]}. TTT selected P; root gain vs B {ttt_gain}; native selected games {q["arenas"]["arena"]["active"]}. Exact root and small neural outcomes {q["search_exact"]} {q["neural_exact"]}. Diagnostic {a["diagnostic"]}.

Risk fit {fit_n} acceptance {stop_n}; {a["V_rejected"]}. No active gate in final test or arena. Fixed short controls and adaptive net-block exact call match; {a["A_blocks"]}, block counts { {k: x for k, x in a["counts"].items() if k.startswith("block_") or k in ("kg_blocks", "forced_steps")} }. No superiority claim.

External {dict(ext)}, historical Chess960 transition {castle}. Native arena {q["arenas"]["arena_native"]["total"]}, learner arena {q["arenas"]["arena"]["total"]}. Actual X1 fixtures {a["x1"]}.

Audit {a["native_execution_receipts"]} actual native searches; {a["counts"]}. MathHarness typed updates {a["credits"]}/{a["blocks"]}; before {a["weight_before"]}, after {a["weight_after"]}. Final restoration verified separately from published report.

Review: CAUTION for bounded research publication, BLOCK for default V/A/learner promotion, and no claim that O alone accelerates MCTS. M0 merits direct integration review; same-state exact-label increment remains unresolved. No production default altered.
"""
    txt += "\n## Limitations\n" + "\n".join("- " + x for x in lim) + "\n"
    nxt = """# Origin145: value-of-learning from actual expansion receipts

M145/O145 priority: retain M0 synchronous scratch reuse and explicit observer-off matched control. Separate traversal from metadata/serialization/audit costs, run larger cap and real parallel A1-compatible path before production. O costs +5.94% macro vs M0, not acceleration alone. Replace preflight double scan with a single indexed or streamed terminal-edge observation when exact typed history permits; compare complete edge reads, actual clock and allocation accounting. Do not conflate proof output and empirical trace.

L145 priority: 1735/2154 examined train interior facts lacked positive child visits. Capture actual evaluator-return value and prior at first native expansion, keyed by exact typed history with current actor and complete legal list. Reuse only genuine evaluator receipts, never fake visits or equate TT aliases to proofs. Compare identical states with raw evaluator labels vs exact verified labels, separate visited-node target, nonterminal-only policy support. Cap examples per parent, balance win/draw/loss and tactical uncertainty strata with cluster weights; use shared ordinary on-policy states and exact examples at equal measured acquisition budget. Use 23 native lanes and real external/evaluator identities. Report MSE by exact class and label-disagreement stratum, root heldout and actual games separately, not only pooled MSE. Use larger fresh TTT/Hex/C4 samples and matched Gomoku/real Rapfi; do not promote the tiny P result yet. All training candidates actual NN optimization with pre-freeze selection and independent holdout; diagnostic games remain separate.

V145: current pseudo-risk rejected all lanes after independent acceptance; longer finite references still flat on 403/552. Build outcome-based or exact local reference coverage first; preserve exact C3LI and historical A1 benchmark. Do not increase price to force halts. Use conservative absolute risk and out-of-reference abstention, compare against fixed short controls at identical evaluator; actual completed paired games and predeclared noninferiority criterion only when support sufficient.

A145: net KG moved from m1 saturation to m8 saturation, with heterogeneous loss and higher CPU at same physical debit. Derive finite-horizon continuation cost and empirical calibrated value of block intervention instead of arbitrary per-visit price. Pair forced and ordinary from identical prefix; account CPU and child calls, branch uncertainty, cap; no genuine posterior claim until evidence. Preserve exact resident proof and old positive fixtures.

H145: historical Chess960 discrepancy localized to UCI notation; implement typed castle conversion for external adapter with round-trip transition tests. Retain intermittent MoHex crash and Renju mismatch as distinct blockers. Continue real compatible external engines and all 23 native training lanes; no unsupported rule mixing. Keep original P1-P4, historical C3LI evidence, distinct model hashes and stagewise recoverable publication.
"""
    commit(
        "C10",
        "Close interior learning, matched cost and recoverable evidence",
        [
            D / "close144.py",
            D / "REPORT144.json",
            md("REPORT144.md", txt),
            D / "READBACK144.json",
            md("NEXT144.md", nxt),
        ],
    )


def final():
    r = verify_stages(20)
    bundle = BACKUP / r["bundle"]
    pub = [
        json.loads(l)
        for l in (BACKUP / "PUBLICATION144.jsonl").read_text().splitlines()
    ]
    ledger = [json.loads(l) for l in (D / "STAGES144.jsonl").read_text().splitlines()]
    with tempfile.TemporaryDirectory(prefix="quartz144-readback-") as td:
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
        for path, h in read(D / "REPORT144.json")["source_hashes"].items():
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
                    show(p["head"], str((D / "MATHHARNESS144.json").relative_to(ROOT)))
                ).hexdigest()
                == s["weights"]
            )
        assert count == r["source_snapshots"]
        assert (
            show(r["head"], str((D / "STAGES144.jsonl").relative_to(ROOT)))
            == (D / "STAGES144.jsonl").read_bytes()
        )
    model_hashes = read(D / "FREEZE144.json")["model_hashes"]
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
        source_hash_policy="IMMUTABLE_FINAL_PLUS_STAGE_SCOPED_MUTABLE",
    )
    assert not git("status", "--porcelain")
    write(BACKUP / "FINAL_READBACK144.json", r)
    print(json.dumps(r, indent=2), flush=True)


if __name__ == "__main__":
    report()
    final()
