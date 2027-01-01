from checkpoint140 import *
import tempfile, collections as C


def verify_stages(n):
    pub = [
        json.loads(l)
        for l in (BACKUP / "PUBLICATION140.jsonl").read_text().splitlines()
    ]
    ledger = [json.loads(l) for l in (D / "STAGES140.jsonl").read_text().splitlines()]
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
                r["head"] + ":" + str((D / "MATHHARNESS140.json").relative_to(ROOT)),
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

    a = read(D / "AUDIT140.json")
    t = read(D / "TRAIN140.json")
    v = read(D / "VALIDATE140.json")
    f = read(D / "FREEZE140.json")
    before = verify_stages(19)
    write(D / "READBACK140.json", before)
    s = a["search"]
    q = a["quality"]
    agg = {
        k: {
            j: sum(z["totals"][k][j] for z in s.values())
            for j in (
                "evals",
                "visits",
                "cert",
                "nodes",
                "paid",
                "cpu",
                "wall",
                "thread",
                "child",
            )
        }
        for k in ("B", "J", "F", "E", "V", "Ref")
    }
    model_hashes = f["model_hashes"]
    assert len(model_hashes) == 414
    data = read(BACKUP / before["manifest"])["data"]
    for p, digest in model_hashes.items():
        assert data[p] == digest and sha(BACKUP / "objects" / digest) == digest
    src = [
        ROOT / x
        for x in (
            "src/mcts/hetero140.rs",
            "src/mcts/hetero139.rs",
            "src/mcts/hetero139_gravity.rs",
            "src/mcts/hetero139_hex.rs",
            "src/mcts/hetero139_nn.rs",
            "src/mcts/hetero139_rapfi.rs",
            "src/mcts/mod.rs",
            "src/main.rs",
            "scripts/research/quartz_mutation_harness_v10.py",
        )
    ]
    src += [
        D / x
        for x in (
            "PLAN140.json",
            "ENGINES140.json",
            "DRIFT140.json",
            "THEORY140.json",
            "theory140.py",
            "implement140.py",
            "run140.py",
            "metrics140.py",
            "calibrate140.py",
            "model140.py",
            "train140.py",
            "EPS140.json",
            "STOP140.json",
            "SELECTION140.json",
            "TRAIN140.json",
            "FREEZE140.json",
            "VALIDATE140.json",
            "RUN_CALIBRATION140.json",
            "RUN_TRAIN140.json",
            "RUN_TEST140.json",
            "RUN_NEURAL140.json",
            "RUN_ARENA140.json",
            "RUN_ARENA_V140.json",
            "external140.py",
            "EXTERNAL140.json",
            "rapfi140.py",
            "rapfi140_teacher.py",
            "RAPFI_EXTERNAL140.json",
            "x1140.py",
            "audit140.py",
            "AUDIT140.json",
        )
    ]
    lim = [
        "23 inventoried configurations, six game families. 22 seeded ShortRollout6 teachers, one actual pretrained Rapfi NNUE lane. Native small trained networks for all 23. Stockfish, GNU Go, MoHex, Pascal Pons, Rapfi official and OpenSpiel executed on matching subsets; no KataGo located. Not all engines on all rules. External finite recommendations are not exact labels.",
        "B128 uses same search seed and nested budget; proxy is finite, not an independent posterior or exact minimax. High-branch B64 disagrees with B128 on many states (427/552 overall); raw top1 agreement is fragile under ties. V calibrated with only 24 states per lane, threshold selection on calibration, prospective test with new seeds; no high-confidence noninferiority. V is native approximate halt, not certificate. E preflight is bounded terminal hint traversal, not event-driven notifications; observed semantic parity does not prove general equivalence.",
        "E/F and B/V fixed arm order and concurrent lanes confound wall/CPU comparison; no timing confidence or causal speedup. Node/visit and evaluator counts are exact receipts, not universally NN counts. E skips may change proof-work budget semantics and TT hint absence is not game-theoretic evidence.",
        "Soft teacher theorem pointwise only; empirical Gibbs Q tilt not exact. Epsilon is quantile of shared-visited nested B64/B128 errors, not simultaneous true-value coverage, sometimes zero due to sparse visits. Unvisited actions outside support. W0/W50 same weighted objective, not an actual resampled dataset. All candidates 32 updates, actual generation costs differ; not end-to-end selfplay. Hashed features and two optimizer seeds, exact feature dedup not full transposition/symmetry split.",
        "Only TTT selected A50; remaining 22 selected checkpoint aliases. 184 games with 52 censored; only 8 actual changed-selected-model games. V arena 92 with 38 censored; 12 active-policy games and same small trained B evaluator in both arms, not pretrained Rapfi. Rapfi transfer retained only one approximate halt; actual pretrained Rapfi same-evaluator arena still unperformed in this round.",
        "40 exact roots TTT/Hex/C4; OpenSpiel subset independent rule/fact replay, no universal independent chess/Go certification. 240 oracle search receipts not 240 independent roots. All test roots 552, independent student holdout 550 after duplicate exclusion; aliases and correlated candidate contrasts accounted separately, not independent significance evidence.",
        "No actual event notification hook, permanent Entry footprint removal, marginal cost calibration under fixed error, or lifetime memory price learned in this bounded round. No genuine calibrated posterior, full Bayesian VOC allocation, IIT or physical thermodynamic equivalence. Original P1-P4 preserved; original A1 P2 >=30% NN/move with noninferiority untested. No production default promotion.",
        "Native subagent NOT_RUN; serial fallback and parallel game lanes, independent computations and OpenSpiel rule checks not independent reviewer. New focused tests 6, prior hetero139 test filter 7 (includes reused adapter tests), proof13 18; full Rust suite not run. Patch duplicate-anchor and Send/Sync generic compilation failures corrected. Existing warnings retained.",
        "Git publication research branch only, raw receipts and 414 model path bytes local content-addressed backup; Dropbox cloud sync not independently verified. V9 historical bank preserved. V10 weight credit uses bounded descriptive signals with lane macro and correlated candidate contrasts; not probabilities. No credit to selected Q aliases, censored games or historical fixtures.",
    ]
    out = dict(
        base=BASE,
        branch=BR,
        status="NATIVE_APPROXIMATE_HALT_AND_SOFT_TEACHER_SMALL_DOMAIN_EVIDENCE_NO_PROMOTION",
        theory=read(D / "THEORY140.json"),
        counts=dict(
            generic=a["generic_receipts"],
            x1=a["x1"]["counts"]["receipts"],
            total=a["generic_receipts"] + a["x1"]["counts"]["receipts"],
        ),
        search=agg,
        search_detail=s,
        training=dict(
            configs=len(t["lanes"]),
            rows=sum(z["rows"] for z in t["lanes"].values()),
            actual_models=len(t["lanes"]) * len(read(D / "PLAN140.json")["arms"]) * 2,
            model_paths=len(model_hashes),
            unique_model_objects=len(set(model_hashes.values())),
            test=sum(z["test"] for z in v["lanes"].values()),
            inference_parity=v["inference_parity"],
        ),
        quality=q,
        audit=a,
        teacher_macro={k: mean(z.values()) for k, z in a["teacher_blocks"].items()},
        model_hashes=model_hashes,
        source_hashes={str(x.relative_to(ROOT)): sha(x) for x in src},
        binary_sha=f["binary_sha"],
        limitations=lim,
    )
    write(D / "REPORT140.json", out)
    txt = f"""# Origin140 risk-controlled teacher learning and runtime metacontrol

R1-R10 / C1-C10 executed on locked Origin139. Historical P1-P4 and data anchored in DRIFT140. Soft exact teacher mixture scales pointwise gain and logit gradient by alpha; Gibbs tilt maximizes empirical regularized value on visited support; true-value lower bound needs actual simultaneous error guarantee, not empirical nested-search discrepancy. Exact rational checks {out["theory"]}.

Native V runtime halts at one calibration-selected slot/share threshold without adding facts or empirical visits. 552 new roots across 23 lanes; 552 controlled same-seed prefix checks. Three calibrated gates. Rapfi pretrained NNUE 11 stops, 1311->756 evaluator calls (-42.33%), B128 mismatch 1->1; C4 6 stops, 514->360 (-29.96%), mismatch 3->3; TTT 6 stops, 560->507 (-9.46%), mismatch 2->3. Global 31151->30389, 23 stops, 427->428 B128 mismatches. B128 reference is nested same-seed finite search, very unstable in high-branch lanes. Exact oracle 40 roots: B,V both 37 optimal, TTT both regret5, C4/Hex8/8 each. No strength/noninferiority claim. E terminal-hint preflight skips 1579/1744 checks, matched F decision/count/bounds/certificate in all552 tested roots, proof nodes54221->14359. E/F six-family descriptive geometric cost ratio {math.exp(-mean(a["E_blocks"].values())):.6f}; raw CPU F2.411s E1.891s, B1.965s. Fixed order confounds timings. Full event notifications deferred. Aggregate {agg}.

Actual learning {out["training"]}; 1470 unique training feature vectors; 66 exact policy,32 exact value changes, G331 and C161 policy changes. Soft candidates alpha .25/.5/1, W0/W50 weight matched, approximate G/C. Calibration freeze before test, only TTT A50 selected; 22 selected aliases. TTT heldout 22 distinct features, two seeds proxy loss improvement 3.2258% and 2.7229%, mean 2.9744%. Native B/Q exact optimal38/44 ->40/44; decision regret10->6; prior regret30.7821->28.9985; 32-visit search evaluator calls512->447; finite proxy top1 agreement32->31. Actual changed-model 8 games4W4L, 89->90 evals across equal 12 own moves. All 184 neural games65W65L2D52censored. Weighted teacher pair shows TTT +4.5863% holdout proxy loss reduction but mixed across domains and not prospectively selected. Macro proxy gains on nonalias lanes {out["teacher_macro"]}. No general improvement claim.

V transfer arena (same small trained B evaluator): 92 games27W27L38censored, active12 games6W6L. C4 own moves19/19 calls847->559 but CPU increased11.72->14.20ms. Rapfi lane now small trained model not pretrained evaluator: 84/84 moves, calls5332->5280, only1 stop. TTT no stop. This transfer failure motivates evaluator-specific recertification. No paired arena against actual pretrained Rapfi for V yet. External refs 6 Stockfish+12 GNU Go+3 MoHex+8 Pascal Pons+9 official Rapfi successful; exact roots24TTT+8Hex+8C4; independent OpenSpiel rules. Historical X1 cases30/65/33->5 and memory5vs9 reproduced, not new evidence.

Independent generic receipt audit {a["generic_receipts"]}, X1 {a["x1"]["counts"]["receipts"]}, NumPy checkpoint loss checks414 test+368 calibration, native inference2200, target checks11760, independent rule roots1530, fact replays5182. Typed v10 {a["credits"]} events/{a["blocks"]} family blocks; no repeated selected alias, no censored arena or historical credit. Weight updates {a["weight_before"]} -> {a["weight_after"]}. Proposal weights not probabilities. Full training checkpoint bytes locally backed up. C10 publication and isolated delta restore verified separately.
"""
    txt += "\n## Limitations\n" + "\n".join("- " + z for z in lim) + "\n"
    nxt = """# Origin141: evaluator-specific calibrated stopping, stable decision loss and selective learning

V141 primary: preserve V140's actual runtime path but calibrate by game+rule+evaluator identity, not game alone. Use separate independent seeds/batches or exact oracle where affordable, finite reference value/rank sets instead of arbitrary B128 top1; include confidence/tie tolerance and near-optimal-set regret. Fit one predeclared threshold family on calibration, freeze, test on genuinely new roots. Use paired same pretrained Rapfi NNUE games and X1 model with A1 separately; no default promotion until original P2 noninferiority and NN/move evidence. Benchmark fixed-order confounding with randomized/reversed same-state repetitions, actual thread+child CPU, wall and counts. Distinguish cost of controller decisions and evaluator. Explicitly quantify risk when stopping and model drift. Compare B, V, and an actual root allocation mutation using finite-sample uncertainty. Approximate beliefs never become exact certificates.

E141: convert E140 successful terminal-hint skip into genuine changed-frontier notification or epoch index; maintain exact full-history fact identity and fallback, not TT proof. Candidate event count/edge bytes and measured cost, compare F/E/J on B128 stress with paired order. Preserve decision/certificates when contract permits; log lost evidence otherwise. No assumption absence of hint means absence of proof. Reuse J, F and failed P/T/M with useful components. Charge retention/retrieval and proof work.

L141: continue actual neural training for every one of 23 configurations; increase independent teacher families and match generation cost as well as optimizer updates in separate experiment. Compare B, frozen soft A25/A50, W0 vs W50, adaptive alpha bounded by exact dominance gain and target KL/TV, G/C with independent heldout reference error calibration; keep hard A100 as negative control. Stronger same-evaluator labels, exact small-game oracle, independent learner seeds, separate policy and value contributions. No posthoc selection from heldout. Test actual learned native inference and paired terminal games; exclude aliases and report censoring. W0 weighting may help independently of correction; distinguish sample distribution from information quality. Add learning-aware utility only after prospective signal validation.

H141: retain all 23 configurations and matching actual Stockfish/GNU Go/MoHex/Rapfi/C4/OpenSpiel references. Pretrained Rapfi same-evaluator controller arena prioritized; external engines finite, only exact oracles give exact WDL. Need wider high-branch evidence and deeper search to address B64/B128 top1 instability. Preserve six-family macro, historical X1 fixture regression, P1-P4 and original A1 P2. Maintain actual per-round small-network training, not just proposals.
"""
    commit(
        "C10",
        "Close risk-controlled learning and verify recoverable artifacts",
        [
            D / "close140.py",
            D / "REPORT140.json",
            md("REPORT140.md", txt),
            D / "READBACK140.json",
            md("NEXT140.md", nxt),
        ],
    )


def final():
    r = verify_stages(20)
    bundle = BACKUP / r["bundle"]
    with tempfile.TemporaryDirectory(prefix="quartz140-readback-") as td:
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
        for path, h in read(D / "REPORT140.json")["source_hashes"].items():
            b = subprocess.check_output(
                ["git", "-C", td, "show", r["head"] + ":" + path]
            )
            assert hashlib.sha256(b).hexdigest() == h
    model_hashes = read(D / "FREEZE140.json")["model_hashes"]
    assert len(model_hashes) == 414
    data = read(BACKUP / r["manifest"])["data"]
    for path, h in model_hashes.items():
        assert data[path] == h
        assert sha(BACKUP / "objects" / h) == h
    r["model_checkpoint_paths_verified"] = len(model_hashes)
    r["unique_model_objects_verified"] = len(set(model_hashes.values()))
    r["isolated_delta_restore"] = "VERIFIED_FROM_SHALLOW_BASE"
    assert not git("status", "--porcelain")
    write(BACKUP / "FINAL_READBACK140.json", r)
    print(json.dumps(r, indent=2), flush=True)


if __name__ == "__main__":
    report()
    final()
