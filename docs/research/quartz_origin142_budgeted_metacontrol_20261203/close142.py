from checkpoint142 import *
import tempfile, collections as C


def verify_stages(n):
    pub = [
        json.loads(l)
        for l in (BACKUP / "PUBLICATION142.jsonl").read_text().splitlines()
    ]
    ledger = [json.loads(l) for l in (D / "STAGES142.jsonl").read_text().splitlines()]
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
                r["head"] + ":" + str((D / "MATHHARNESS142.json").relative_to(ROOT)),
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

    a = read(D / "AUDIT142.json")
    t = read(D / "TRAIN142.json")
    v = read(D / "VALIDATE142.json")
    f = read(D / "FREEZE142.json")
    before = verify_stages(19)
    write(D / "READBACK142.json", before)
    model_hashes = f["model_hashes"]
    assert len(model_hashes) == 368
    data = read(BACKUP / before["manifest"])["data"]
    for p, digest in model_hashes.items():
        assert data[p] == digest and sha(BACKUP / "objects" / digest) == digest
    src = [
        ROOT / x
        for x in git("diff", "--name-only", BASE, "HEAD").splitlines()
        if (ROOT / x).is_file()
    ]
    src += [D / "close142.py"]
    s = a["search"]["test"]
    q = a["quality"]
    e = read(D / "EXTERNAL142.json")
    r = read(D / "RAPFI_EXTERNAL142.json")
    ext = C.Counter(z["status"] for z in e["references"] + r["rows"])
    event = {
        k: sum(z.get(k, 0) for z in s.values())
        for k in (
            "roots",
            "matched",
            "A_changed_best",
            "A_changed_counts",
            "A_blocks",
            "A_forced",
            "V_stops",
            "V_saved",
            "event_comp",
            "N_E_parity",
            "H_N_parity",
            "N_reads",
            "H_reads",
            "E_reads",
            "N_payload_sum",
            "H_payload_sum",
        )
    }
    event["H_N_macro_cost_ratio"] = math.exp(-mean(a["event_blocks"].values()))
    event["peak_capacity_payload_bytes"] = {
        k: max(z[k + "_peak_capacity_payload"] for z in s.values()) for k in ("N", "H")
    }
    event["first_run_CPU_ns"] = {
        k: sum(z["totals"][k]["cpu"] for z in s.values()) for k in ("E", "N", "H")
    }
    rap = q["arenas"]["arena_native"]["cost"]["rapfi15"]
    rb = rap["B"]
    rv = rap["Q"]
    ratio = (rv["evals"] / rv["moves"]) / (rb["evals"] / rb["moves"])
    training = dict(
        configs=len(t["lanes"]),
        rows=sum(z["rows"] for z in t["lanes"].values()),
        actual_models=322,
        model_paths=len(model_hashes),
        unique_model_objects=len(set(model_hashes.values())),
        test=sum(z["test"] for z in v["lanes"].values()),
        inference_parity=v["inference_parity"],
        teacher={
            k: {
                j: sum(z["teacher"][k][j] for z in t["lanes"].values())
                for j in ("evals", "wall_ns", "thread_cpu_ns", "child_cpu_ns")
            }
            for k in ("B", "J", "K")
        },
        shared_trajectory_calls=sum(z["trajectory_calls"] for z in t["lanes"].values()),
    )
    assert (
        training["teacher"]["B"]["evals"] + training["teacher"]["J"]["evals"]
        == training["teacher"]["K"]["evals"]
        == 153993
    )
    lim = [
        "Historical P2 result preserved at af2f4c19: X1, 300 D4 opening pairs, C3LI versus A1 cost ratio .48427984 and score .55333333, historical preregistered bounds .49991 and .52667. Raw aggregate replay this round; historical confidence bounds imported, not recomputed. P2 generalization and new V/VC promotion are distinct.",
        "New A1 pilot uses 8 paired openings per model (same eight families across four models), 12 separate calibration roots, no exhaustive exclusion of all historical downstream states. Four verified real checkpoints, same evaluator per comparison, original A1 configuration. Small sample, all-win bootstrap degeneracy, not research-grade. Original A1 parallel semantics allow mixed snapshots and in-flight drain; all rows charged. Rejected gate frozen off; V/VC diagnostic fixed first gate on X1, reused pilot openings, no selection or strength credit.",
        "Native V inherited frozen 141 policy and is not the A1 gate. Rapfi native 24 games, 12 opening pairs, 383 new plies; 11W13L, no noninferiority. On new Rapfi roots mean/max paired restricted loss degradation .06197/1.05199 exceeds .02/.1; V stop saving is not safe transfer. C4 max .28125 also fails. Reference restricted contender set and finite successor searches, no global minimax or calibrated independent posterior.",
        "A4 Beta block KG is exact for stationary binary conjugate model and a proxy only in adaptive correlated MCTS. Actual block interventions change decisions but restricted proxy gain small; no playing-strength claim. No true posterior or calibrated costs per branch. A4 native synchronous path only.",
        "H packed depth key requires aligned addresses, arena scope, full materialization and no PW. Actual parity tested; capacity times entry payload is not measured allocation/RSS. H halves key payload but paired macro and aggregate CPU worsen. No promotion.",
        "Learning: 1472 raw train rows, 25 unmatched cap rows excluded and 2 exact feature duplicates removed; retained 1445 rows, 724 shared short on-policy prefixes, 11126 actual shared trajectory calls. K equals B+J in per-root evaluator debit, not wall/CPU; common exact-root alias counted once. Selection/exclusion can change population. 7 arms x 23 lanes x 2 seeds, 32 Adam updates, no GPU or full self-play. All Q=K aliases. D/DV equivalent, DP=B in this training; D diagnostics 184 games 68W50L4D62censored, A25 40 games23W17L on reused openings; do not promote or count as independent strength.",
        "External matching subsets only, not all engines on every game. 23 native configurations across six families, real Rapfi and four NN7 model checkpoints; external Stockfish6 GNU Go12 Pascal Pons8 official Rapfi9 MoHex1 successful, MoHex2 crashes. Prior MoHex failure reproduced, prior Renju recommendation mismatch rechecked with native legality, no adjudication. No compatible KataGo located in prior inventory. Independent exact oracle limited 40 roots TTT/Hex/C4; no full chess/Go/Renju rule proof.",
        "No native subagent available, serial research orchestration and parallel execution lanes with independent Python/NumPy/OpenSpiel checks, not independent peer review. Focused tests 2 gate, 10 native, 8 previous hetero141, 18 proof13; full suite not run. No default activation or merge. Backup local Dropbox path verified; cloud synchronization unverified. Only current-cycle redundant bundles removed. Historical distinct evidence preserved.",
        "Mutation weights are proposal masses, not probabilities; seven typed credits / 32 family blocks, all stage snapshots retained, no fabricated update for a stage without new eligible evidence. Correlated model contrasts pooled once by game family; no repeated historical/diagnostic/alias/censored strength credit.",
    ]
    out = dict(
        base=BASE,
        branch=BR,
        status="HISTORICAL_P2_PRESERVED_A1_GATE_REJECTED_EQUAL_DEBIT_K_SELECTED_BLOCK_MUTATION_EXECUTED",
        theory=read(D / "THEORY142.json"),
        historical_p2=read(D / "HISTORICAL_P2_142.json"),
        event=event,
        rapfi=dict(cost=rap, nn_per_move_ratio=ratio, score=11 / 24),
        training=training,
        teacher_macro={k: mean(z.values()) for k, z in a["teacher_blocks"].items()},
        external_status=dict(ext),
        audit=a,
        model_hashes=model_hashes,
        source_hashes={str(x.relative_to(ROOT)): sha(x) for x in src},
        binary_sha=f["binary_sha"],
        limitations=lim,
    )
    write(D / "REPORT142.json", out)
    txt = f"""# Origin142: budgeted metacognition
R1-R10 and C1-C10: actual derivation, implementation, validation and publication. Historical P2 provenance and replay in HISTORICAL_P2_142.json; 600 original X1 games, 300 pairs; cost ratio .48427984, score .55333333, historical upper/lower .49991/.52667. New gate separate.

Theory: {out["theory"]}. Nonmyopic block KG via Beta-binomial posterior martingale and convexity of max. Typed packed-depth key invariant. Actual debit matching, not merely equal optimizer steps.

A1 runtime gate actual calibration 528 searches, 384 gated, 5 halts, no selected gate. Four locked NN7 C3LI vs A1 pilots each 16 games, 64 total. X1 fixed rejected gate diagnostics 32 more games: {a["a1"]["models"]}. Physical row accounting and independent legal terminal replay. Small sample cannot establish new research-grade P2.

Native: {event}. A4 actual four-step block in 484/496 eligible test roots; changed best 413/552, changed counts 445/552, proxy family gains {a["A4_blocks"]}. V frozen native policy 31 stops and 1190 saved calls; Rapfi and C4 risk tolerance fails. Rapfi 24 actual native games 11W13L, 383 plies, costs {rap}, ratio {ratio:.8f}, no NI. H and N/E parity 1104/1104; H payload halves, cost worsens.

Learning {training}; A25/D family macro gains vs equal-debit K {out["teacher_macro"]}; all 23 selected K, no learned controller promoted. Exact policy changes A25 24, exact value 12; D no policy changes, 12 value; diagnostic {a["diagnostic"]}. Native exact roots {q["search_exact"]}. External {dict(ext)}. Old X1 fixture replay retained, no new credit.

Independent audit {a["native_execution_receipts"]} native executions; {a["counts"]}; A1 {a["a1"]["counts"]}. Typed v12 {a["credits"]} updates/{a["blocks"]} blocks, before {a["weight_before"]}, after {a["weight_after"]}. Final readback external.
"""
    txt += "\n## Limitations\n" + "\n".join("- " + z for z in lim) + "\n"
    nxt = """# Origin143: decision-risk calibrated block computation and learning efficiency

V143: preserve historical C3LI success and A1 runtime contract. Do not force V/VC into production: high share gate sparsity and adverse Rapfi transfer. Replace visit share alone with a price-calibrated estimate of residual contender decision loss, including unseen-arm bound and exact tactical override. Separate calibration of estimated risk and independent acceptance. Compare actual block intervention with pure extra B budget at equal debit, C3LI control, cost and predeclared paired intervals. Larger new opening-pair cohort, stratified rule/evaluator identity and completed game distribution. Keep new A1 pilot distinct from established historical P2.

A143: A4 changed 413/552 choices but tiny heterogeneous proxy gain. Mutate four-step challenger probe into adaptive batch length, evaluate actual decision value using two independently seeded successor continuations and uncertainty. Avoid pseudocount fabrication, sample-cost amortization and uncalibrated posterior claims. Preserve exact certificate/resident memory and evaluate interaction on held-out roots. Record outcome-conditioned debit and actual CPU.

L143: K wins all 23 selection lanes at equal evaluator calls. Reuse D/DV only where value correction genuinely changes targets; D policy had zero changes. Remove extra B+J traversal by single-trace online certificate collection with explicit debit and counterfactual B continuation; compare to K at equal calls AND measured generation CPU/wall. Learn selector on fresh calibration. Focus real on-policy decision-boundary examples rather than more indiscriminate corrections; compare cheap B, K, single-trace exact teacher and cross-validated value-of-learning curriculum. Keep actual small neural training in every configuration, freeze before new games, no retrospective promotion. Diagnostic D/A25 wins on reused openings do not override failed proxy selection.

H143: H packed key halves payload but slower; do not retain as default. Test dense arena slot/epoch bitset or compact small-buffer append-only frontier with independently measured actual allocation/peak and CPU. Preserve semantic parity, no unsafe lifetime or hash-as-proof. N versus E still aggregate CPU adverse. Separate MoHex failure reproduction from controller outcomes and Renju rule-level adjudication. Keep all 23 configurations and actual compatible available external engines, preserve historical distinct evidence, proposal masses and stagewise backups.
"""
    commit(
        "C10",
        "Close budgeted metacontrol and recoverable evidence",
        [
            D / "close142.py",
            D / "REPORT142.json",
            md("REPORT142.md", txt),
            D / "READBACK142.json",
            md("NEXT142.md", nxt),
        ],
    )


def final():
    r = verify_stages(20)
    bundle = BACKUP / r["bundle"]
    with tempfile.TemporaryDirectory(prefix="quartz142-readback-") as td:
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
        head = subprocess.check_output(
            ["git", "-C", td, "rev-parse", r["head"] + "^{tree}"], text=True
        ).strip()
        assert head == r["tree"]
        for path, h in read(D / "REPORT142.json")["source_hashes"].items():
            b = subprocess.check_output(
                ["git", "-C", td, "show", r["head"] + ":" + path]
            )
            assert hashlib.sha256(b).hexdigest() == h
    model_hashes = read(D / "FREEZE142.json")["model_hashes"]
    assert len(model_hashes) == 368
    data = read(BACKUP / r["manifest"])["data"]
    for path, h in model_hashes.items():
        assert data[path] == h
        assert sha(BACKUP / "objects" / h) == h
    r["model_checkpoint_paths_verified"] = len(model_hashes)
    r["unique_model_objects_verified"] = len(set(model_hashes.values()))
    r["isolated_delta_restore"] = "VERIFIED_FROM_SHALLOW_BASE"
    assert not git("status", "--porcelain")
    write(BACKUP / "FINAL_READBACK142.json", r)
    print(json.dumps(r, indent=2), flush=True)


if __name__ == "__main__":
    report()
    final()
