from checkpoint143 import *
import tempfile, collections as C


def verify_stages(n):
    pub = [
        json.loads(l)
        for l in (BACKUP / "PUBLICATION143.jsonl").read_text().splitlines()
    ]
    ledger = [json.loads(l) for l in (D / "STAGES143.jsonl").read_text().splitlines()]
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
                r["head"] + ":" + str((D / "MATHHARNESS143.json").relative_to(ROOT)),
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

    a = read(D / "AUDIT143.json")
    t = read(D / "TRAIN143.json")
    v = read(D / "VALIDATE143.json")
    f = read(D / "FREEZE143.json")
    before = verify_stages(19)
    write(D / "READBACK143.json", before)
    model_hashes = f["model_hashes"]
    assert len(model_hashes) == 368
    data = read(BACKUP / before["manifest"])["data"]
    for p, h in model_hashes.items():
        assert data[p] == h and sha(BACKUP / "objects" / h) == h
    mutable = {D / "MATHHARNESS143.json", D / "STAGES143.jsonl"}
    src = [
        ROOT / x
        for x in git("diff", "--name-only", BASE, "HEAD").splitlines()
        if (ROOT / x).is_file() and ROOT / x not in mutable
    ]
    src += [D / "close143.py", D / "recover_c09_143.py"]
    s = a["search"]

    def totals(panel):
        z = s[panel]
        keys = (
            "roots",
            "S_parity",
            "O_parity",
            "O_S_bound_match",
            "S_root_exact_new",
            "O_root_exact_new",
            "S_teacher_cert",
            "O_teacher_cert",
            "S_strict",
            "O_strict",
            "S_inclusive",
            "O_inclusive",
            "S_value",
            "O_value",
            "T_more_calls",
            "T_less_calls",
            "T_over_wall",
            "V_stops",
            "V_saved",
            "V_changed_best",
            "V_violations",
            "V_informative_stops",
            "reference_flat",
            "A_C_matched",
            "A_changed_best_C",
            "A_changed_best_B",
            "A_C_informative",
            "timing_pairs",
        )
        return dict(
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
                    )
                }
                for arm in ("B", "S", "O", "T", "V", "A", "C")
            },
        )

    panels = {k: totals(k) for k in s}
    assert sum(z["counts"]["roots"] for z in panels.values()) == 3128
    for z in panels.values():
        assert (
            z["counts"]["B_parity"] == z["counts"]["roots"]
            if "B_parity" in z["counts"]
            else True
        )
        assert (
            z["counts"]["S_parity"] == z["counts"]["O_parity"] == z["counts"]["roots"]
        )
        assert (
            z["cost"]["B"]["evals"]
            == z["cost"]["S"]["evals"]
            == z["cost"]["O"]["evals"]
        )
        assert z["cost"]["S"]["paid"] == z["cost"]["O"]["paid"] == 0
    assert panels["train"]["cost"]["B"]["evals"] == 78504
    assert panels["test"]["counts"]["V_violations"] == 6
    assert panels["test"]["counts"]["A_C_matched"] == 551
    fit = read(D / "FIT143.json")
    stop = read(D / "STOP143.json")
    fit_n = sum(x["choice"] is not None for x in fit["native"].values())
    stop_n = sum(x["choice"] is not None for x in stop["native"].values())
    assert (fit_n, stop_n) == (21, 18)
    q = a["quality"]
    assert len(q["selected"]) == 0
    e = read(D / "EXTERNAL143.json")
    r = read(D / "RAPFI_EXTERNAL143.json")
    ext = C.Counter(x["status"] for x in e["references"] + r["rows"])
    training = dict(
        configs=len(t["lanes"]),
        rows=sum(x["rows"] for x in t["lanes"].values()),
        actual_models=322,
        model_paths=len(model_hashes),
        unique_model_objects=len(set(model_hashes.values())),
        test=sum(x["test"] for x in v["lanes"].values()),
        onpolicy_roots=sum(x["onpolicy_roots"] for x in t["lanes"].values()),
        shared_trajectory_calls=sum(x["trajectory_calls"] for x in t["lanes"].values()),
        inference_parity=v["inference_parity"],
        teacher=panels["train"]["cost"],
    )
    lim = [
        "Historical P2 C3LI X1: af2f4c19, 600 games, 300 opening pairs, cost ratio .48427984, score .55333333. Historical interval imported; no new A1/parallel P2 run in 143. Four NN7 hashes inherited/verified, only X1 fixture executed this cycle.",
        "S and O preserve empirical traces across 3128 panel roots at identical actual evaluator calls and no purchased proof. O learns exact typed-path facts from actual native events, bounded depth/cap, not complete TT-alias propagation. S/O root bounds match 3120/3128. They are different valid evidence collections, not bit-identical full proof logs.",
        "Timing: O uses a reused manual native scratch loop while B/S use engine.run segments. Reversed/randomized timing estimates end-to-end implementation cost, not causal observer-only overhead. Tracked O edge_reads exclude any-preflight inspection, not total edge work; no allocator or RSS claim. T uses an actual per-root wall target, with integer iteration/measurement overhead and overshoot, not exact wall or CPU equality.",
        "V price = residual pseudo-interval risk / estimated remaining calls; no calibrated posterior. The .04 threshold can admit saturated risk 2 when remaining calls are about 52, effectively fixed short-budget stopping. Fit/acceptance/test separated. Fit21, acceptance18; rejected Rapfi, Gomoku9, TTT. Test 400 halts, 389 changed decisions, six risk violations, 478 flat finite references of 552 roots, only 12 informative stops. Acceptance zero-event CP .117346 conditional on iid, unconditional event not conditional on stopping; assumptions unproved. No safe promotion. Rapfi 48 games with gate off, not new efficiency evidence.",
        "A adaptive conditional Beta-binomial proxy / logical length (not actual marginal CPU). 461/485 block opportunities choose m1; 535 actual forced iterations. Exact physical debit matched C on 551/552 roots, A/B one changed best and matched A/C nine; reference discriminates at >.1 for 47 matched roots. No actual strength gain established.",
        "Learning: 1472 unique rows, 736 shared on-policy roots, 11554 shared trajectory evaluator calls. B/S/O 78504 evaluator calls each. Strict policy target changes on only three roots, inclusive nine, projected value 20. All 23 select B under locked two-baseline/two-seed criteria, S25/O25 alias. Actual seven arms x 23 lanes x 2 seeds x 32 Adam updates; CPU small models, no GPU/full selfplay. T ordinary wall-target comparator 85076 calls, overshot O wall on 1298/1472 roots. Diagnostic games use reused openings after selection; no strength credit or selection reversal.",
        "Six native families, 23 configurations, 22 ShortRollout6 native evaluators plus pretrained Rapfi. External actual compatible reference subsets only, not every engine on every game. Stockfish 5/6, GNU Go 12, Pascal Pons 8, MoHex 3, official Rapfi 9; Chess960 castling notation/rule mismatch excluded. Prior MoHex crash not reproduced here; no remediation claim. No compatible KataGo in prior inventory. Exact minimax only 40 roots, TTT/Hex/C4. No global exact chess/Go truth.",
        "Native subagent capability unavailable; independent Python/NumPy/OpenSpiel checks are not independent peer review. Focused tests 12 + legacy 10 + proof13 18 and optimized release build passed; entire test suite not run. Initial legacy S/F test name conflict fixed by S_old; duplicate dispatch corrected before release. C09 temporary git index lock recovered without deleting lock or rerunning experiments, exact evidence verified, recovery script retained. Research branch only; no default activation/merge.",
        "Typed v13 proposal masses are not probabilities. Nine updates / 40 family blocks; no repeated credit for aliases, diagnostics, historical fixtures, flat references or censored strength. Stage snapshots retained; no arbitrary updates in absence of evidence. Only current-cycle redundant cumulative bundles removed after ancestry/hash verification; prior distinct evidence retained. Local Dropbox directory verified, cloud synchronization not verified.",
    ]
    out = dict(
        base=BASE,
        branch=BR,
        status="SINGLE_TRACE_NN_COST_PARITY_ONLINE_COST_SIGNAL_LEARNING_NOT_PROMOTED_RISK_PROXY_FAILED_HOLDOUT",
        theory=read(D / "THEORY143.json"),
        drift=read(D / "DRIFT143.json"),
        panels=panels,
        risk=dict(fit_lanes=fit_n, accepted_lanes=stop_n, stop=stop),
        training=training,
        cost_macro={
            k: math.exp(-mean(z.values())) for k, z in a["cost_blocks"].items()
        },
        teacher_macro={k: mean(z.values()) for k, z in a["teacher_blocks"].items()},
        external_status=dict(ext),
        audit=a,
        model_hashes=model_hashes,
        source_hashes={str(x.relative_to(ROOT)): sha(x) for x in src},
        binary_sha=f["binary_sha"],
        limitations=lim,
    )
    write(D / "REPORT143.json", out)
    txt = f"""# Origin143: single-trace learning and priced decision risk

R1-R10 and C1-C10 research artifacts and staged evidence. Historical P2 preserved; no new A1 strength trial. Theory {out["theory"]}.

Actual panel totals {panels}. Same native empirical trace B/S/O on 3128 roots. Test S/O exact root bound match 552/552; O captures more fact occurrences than S but fewer tracked observation nodes. Reversed-order paired end-to-end timing macro ratios {out["cost_macro"]}; not isolated observer cost.

Risk fit {fit_n}/23, acceptance {stop_n}/23; holdout 400 halts, 20499 calls saved, 6 violations, 478 flat reference roots. Only 12 informative stops; no V promotion. Adaptive A actual blocks: { {k: v for k, v in a["counts"].items() if k.startswith("block_") or k in ("kg_blocks", "forced_steps")} }; A/C exact-call matched 551/552; no strength claim.

Training {training}. Active-family teacher loss gains {out["teacher_macro"]}. All 23 selected B. S25/O25 model alias. Actual diagnostic games {a["diagnostic"]}. Native arena {q["arenas"]["arena_native"]["total"]}; active {q["arenas"]["arena_native"]["active"]}; selected learner arena {q["arenas"]["arena"]["total"]}. Exact roots {q["search_exact"]}. External {dict(ext)}.

Audit {a["native_execution_receipts"]} actual native search executions; {a["counts"]}; old X1 {a["x1"]}. v13 updates {a["credits"]}/{a["blocks"]}, before {a["weight_before"]}, after {a["weight_after"]}. C09 index-lock recovery successful; exact original evidence. Final readback outside repository.

Review verdict: CAUTION for experimental publication; BLOCK for default promotion of V and any asserted general P2/learning improvement. No new production path changed. Missing controls and remediation specified in NEXT143.
"""
    txt += "\n## Limitations\n" + "\n".join("- " + x for x in lim) + "\n"
    nxt = """# Origin144: selective event evidence and decision-relevant metacognition

O144/L144 priority. Matched manual native PUCT no-observer arm with same reused scratch, visit caps, serialization and clocks as O. Compare B/S/O/manual control in randomized reversed pairs. Separate pure observer overhead from loop refactor. Observe exact path facts at measured cost; no extra evaluator debit; test alias incompleteness and soundness, not hash-as-proof. Use depth-indexed acquisition and exact evidence density conditional on real decision. Do not integrate into production until parity and cost attributable.

L144: strict policy signal 3/1472, inclusive 9, value 20. Do not repeat indiscriminate root correction. Construct real on-policy decision-boundary strata, exact compatible small-domain labels, and convert validated observed interior facts into additional learning examples with correct state/player/features and typed history. Compare equal acquisition budget against ordinary additional data, root-only and value-only teacher; deduplicate canonical state/history, separate calibration/test, avoid test-label leakage. Actual small NN training in all 23 native configurations, fresh opening families and frozen selection. Record extra example generation, optimizer and evaluator/time cost. Preserve tied recipients and exact projection. Treat diagnostic OC wins as uncredited.

V144: V143 fails holdout and degenerates on flat references. Require reference discrimination coverage per lane, stronger independently seeded successor/outcome references, fixed-short-budget control, and absolute uncovered-arm/residual-risk constraint independent of price denominator. Fit, acceptance, heldout and final actual paired games separately; no flat-reference strength credit. Reuse historical A1/C3LI evidence without declaring new P2. Actual evaluator-specific calibration and completed outcomes.

A144: price per m favors m1 on 461/485 opportunities. Derive finite-horizon net value or constrained total expected gain with continuation and branch uncertainty, not only KG/m; actual block interventions and identical-prefix exact-call counterfactual, measure physical debit and actual decision loss. No posterior claim under correlated MCTS.

H144: selective alias-evidence retrieval or arena-local index only if measured marginal benefit, actual allocator/peak measurements instead of payload. Investigate Chess960 UCI castling mismatch, preserve previous intermittent MoHex failures and unresolved Renju adjudication. All 23 configurations and compatible real external engines, no force-incompatible rules or fabricate unavailable models. Preserve original P1-P4, historical P2 benchmark, stagewise publication and content-addressed evidence.
"""
    commit(
        "C10",
        "Close single-trace learning and recoverable evidence",
        [
            D / "close143.py",
            D / "recover_c09_143.py",
            D / "REPORT143.json",
            md("REPORT143.md", txt),
            D / "READBACK143.json",
            md("NEXT143.md", nxt),
        ],
    )


def final():
    r = verify_stages(20)
    bundle = BACKUP / r["bundle"]
    pub = [
        json.loads(l)
        for l in (BACKUP / "PUBLICATION143.jsonl").read_text().splitlines()
    ]
    ledger = [json.loads(l) for l in (D / "STAGES143.jsonl").read_text().splitlines()]
    with tempfile.TemporaryDirectory(prefix="quartz143-readback-") as td:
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
        for path, h in read(D / "REPORT143.json")["source_hashes"].items():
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
                    show(p["head"], str((D / "MATHHARNESS143.json").relative_to(ROOT)))
                ).hexdigest()
                == s["weights"]
            )
        assert count == r["source_snapshots"]
        assert (
            show(r["head"], str((D / "STAGES143.jsonl").relative_to(ROOT)))
            == (D / "STAGES143.jsonl").read_bytes()
        )
    model_hashes = read(D / "FREEZE143.json")["model_hashes"]
    assert len(model_hashes) == 368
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
    write(BACKUP / "FINAL_READBACK143.json", r)
    print(json.dumps(r, indent=2), flush=True)


if __name__ == "__main__":
    report()
    final()
