from checkpoint139 import *
import tempfile, collections as C


def verify_stages(n):
    pub = [
        json.loads(l)
        for l in (BACKUP / "PUBLICATION139.jsonl").read_text().splitlines()
    ]
    ledger = [json.loads(l) for l in (D / "STAGES139.jsonl").read_text().splitlines()]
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
                r["head"] + ":" + str((D / "MATHHARNESS139.json").relative_to(ROOT)),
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
    a = read(D / "AUDIT139.json")
    h = read(D / "SUMMARY_HOLDOUT139.json")
    t = read(D / "TRAIN139.json")
    v = read(D / "VALIDATE139.json")
    f = read(D / "FREEZE139.json")
    before = verify_stages(19)
    write(D / "READBACK139.json", before)
    agg = {
        k: {
            j: sum(x[k][j] for x in h["lanes"].values())
            for j in (
                "evals",
                "visits",
                "cert",
                "nodes",
                "paid",
                "regret",
                "cpu",
                "wall",
                "thread",
                "child",
            )
        }
        for k in ("B", "S", "F", "M", "J")
    }
    model_hashes = f["model_hashes"]
    assert len(model_hashes) == 92
    data = read(BACKUP / before["manifest"])["data"]
    for p, digest in model_hashes.items():
        assert data[p] == digest and sha(BACKUP / "objects" / digest) == digest
    src = [
        ROOT / x
        for x in (
            "src/mcts/hetero139.rs",
            "src/mcts/hetero139_gravity.rs",
            "src/mcts/hetero139_hex.rs",
            "src/mcts/hetero139_nn.rs",
            "src/mcts/hetero139_rapfi.rs",
            "src/mcts/mod.rs",
            "src/main.rs",
            "scripts/research/quartz_mutation_harness_v9.py",
        )
    ]
    src += [
        D / x
        for x in (
            "PLAN139.json",
            "ENGINES139.json",
            "DRIFT139.json",
            "THEORY139.json",
            "theory139.py",
            "implement139.py",
            "run139.py",
            "metrics139.py",
            "train139.py",
            "SELECTION139.json",
            "TRAIN139.json",
            "FREEZE139.json",
            "VALIDATE139.json",
            "SUMMARY_CALIBRATION139.json",
            "SUMMARY_HOLDOUT139.json",
            "RUN_CALIBRATION139.json",
            "RUN_TRAIN139.json",
            "RUN_HOLDOUT139.json",
            "RUN_TEST139.json",
            "RUN_NEURAL139.json",
            "RUN_ARENA139.json",
            "external139.py",
            "EXTERNAL139.json",
            "rapfi139.py",
            "rapfi139_teacher.py",
            "RAPFI_EXTERNAL139.json",
            "x1139.py",
            "audit139.py",
            "AUDIT139.json",
        )
    ]
    lim = [
        "23 inventoried configurations and six broad game families; 22 use seeded ShortRollout6 teacher, one actual Rapfi NNUE teacher; separate historical X1 pretrained NN regression. Stockfish16, GNU Go3.8, MoHex, OpenSpiel, Pascal Pons C4 and official Rapfi references were executed on matching subsets, not every engine on every rule. No KataGo located.",
        "Native full-history proof identity within fixed initial game and rules. Independent OpenSpiel checks cover TTT/Hex/C4; no universal independent chess/Go legality certification.",
        "F/J sparse indexing and linear witness are semantically matched to S/M, not fully event-driven frontier notifications or permanent Entry footprint removal. Costs are concurrent descriptive paired wall and total thread+child CPU; no timing confidence claim. B is fixed-visit comparison not A1; visits 16/32/128, evaluator calls not universally NN.",
        "L frozen calibration selector evaluated offline against actual heldout arm receipts, not deployed as a separate controller. Median evaluator wall reference is not isolated marginal proof price. C4 cost generalization failed despite saved calls.",
        "Hashed 256 native features, 32 hidden units, masked policy and tanh value; CPU Adam 32 full-batch updates at .01, two matched seeds per config. B/Q use same initialization and training states/updates but teacher generation costs differ. No full selfplay learning or GPU run. Exact feature duplicate exclusion is not full symmetry or transposition exclusion.",
        "Q target correction theorem is pointwise at teacher states, not an improvement guarantee for the fitted student. Only five lanes have changed targets; 18 byte-identical model-pair lanes excluded from learning credit. B128 test target is finite search proxy, independent exact labels limited to 20 small-game roots. External finite references are not ground truth and not used for training.",
        "Arena first optimizer seed only; 92 capped games, 42 censored, 20 complete games in changed lanes / ten opening pairs, Q7W13L. No imputed draws or universal strength inference, no arena weight credit.",
        "Native subagent NOT_RUN; independent serialized mathematical/rule replay, not independent model review. Focused 5 new, 18 related proof13 and 5 previous hetero138 Rust tests; full test suite not run. Release rebuilt after eager hint baseline correction. C08 EOF whitespace failure repaired and logged; prior results retained.",
        "No P2 original A1 >=30% NN/move with noninferiority tested, no production default promotion. Published code/reports on research branch; raw receipts, model checkpoint bytes and binary backed up locally. Dropbox cloud synchronization not independently checked.",
    ]
    out = dict(
        base=BASE,
        branch=BR,
        status="SPARSE_COST_REDUCTION_VERIFIED_SMALL_NEURAL_DISTILLATION_NEGATIVE_NO_PROMOTION",
        theory=read(D / "THEORY139.json"),
        counts=dict(
            generic=a["total_generic_receipts"],
            x1=a["x1"]["counts"]["receipts"],
            total=a["total_generic_receipts"] + a["x1"]["counts"]["receipts"],
        ),
        holdout=agg,
        technical_macro=a["technical_macro"],
        routing=a["routing"],
        routing_macro=a["routing_macro"],
        training=dict(
            configs=len(t["lanes"]),
            rows=sum(x["rows"] for x in t["lanes"].values()),
            policy_changed=sum(x["policy_changed"] for x in t["lanes"].values()),
            value_changed=sum(x["value_changed"] for x in t["lanes"].values()),
            model_checkpoints=len(model_hashes),
            unique_model_objects=len(set(model_hashes.values())),
            inference_parity=a["quality"]["inference_parity"],
        ),
        quality=a["quality"],
        audit=a,
        model_hashes=model_hashes,
        source_hashes={str(x.relative_to(ROOT)): sha(x) for x in src},
        binary_sha=f["binary_sha"],
        limitations=lim,
    )
    write(D / "REPORT139.json", out)
    txt = f"""# Origin139 priced metacontrol and actual neural learning

R1-R10 / C1-C10 executed. Original P1-P4 anchored in DRIFT139. Preserve separation of metacontroller and ordinary PUCT, typed exact facts and genuine empirical visits. Six game families, 23 configured lanes including newly restored Go5 and Hex5. F/J use sparse eligible-index order and linear witness; exact semantic parity verified in 1474 checks. Pointwise teacher dominance theorem: moving probability from strictly dominated actions to max lower-bound action weakly improves expected true value for every compatible vector; does not imply fitted student generalization. Exact finite checks: {out["theory"]}.

Frozen calibration selector before prospective holdout: J only on TTT, Hex5, gravity C4; B elsewhere. Holdout 345 roots and 170 opponent states. Raw totals {agg}. Six-family macro F/S cost ratio .929289 and J/M .781341; J remains about 19.5% above B raw total CPU. Frozen selected J/B TTT .839520, Hex5 .785786, C4 1.102628; shared-bound regret delta zero in these panels. C4 failed measured cost transfer. L is offline routing evaluation, not a deployed runtime. Old X1 neural fixtures 30/65/33 -> 5, direct memory 5 vs 9, reproduced; no historical fixture credit.

All 23 lanes completed actual supervised neural training: {out["training"]}. B/Q two matched seeds per lane, 92 checkpoint paths, 32 full-batch Adam steps, identical initial weights and data; 735 distinct training feature vectors, 276 heldout, 22 policy and 14 value changes. 18 lanes byte-identical B/Q pairs. Five changed lanes have B128 proxy relative loss gains Gomoku7 -11.46%, Gomoku9 -1.28%, C4 -4.02%, Hex5 -.95%, TTT -7.88%; four active family macro -4.81%. This proxy is not exact playing strength. Rust/Python learned forward agreement 1104 checks. Exact heldout oracle 20 roots: C4 8/8 and Hex5 8/8 optimal both models across seeds; TTT B20/24 vs Q18/24. Prior regret sums C4 10.2623 -> 9.6626, Hex5 6.2020 -> 5.3697, TTT 13.1374 -> 13.4780. Actual arena 92 games, 50 terminated, 42 censored. Changed-model 20 complete games Q7W13L, only ten opening pairs. Alias 72 games not learning evidence. No training improvement claim.

Actual external reference calls successful: Stockfish 6, GNU Go 12, MoHex 3, Pascal Pons C4 exact 4, official Rapfi 9; OpenSpiel independent TTT/Hex/C4 verification and exact late small-game oracle. Finite external references not oracle truth. Total receipt audit {out["counts"]}; independent rule root checks 950 and fact replays 3918; exact teacher oracle comparisons 60. MathHarness v9 typed updates {a["credits"]} events, {a["blocks"]} blocks; weights before {a["weight_before"]}; after {a["weight_after"]}. Proposal mass is not probability; historical bank 16384 retained. No calibration, alias, historical or arena strength credit.

Focused tests RED/GREEN and release, independent Python audits. Final readback in external FINAL_READBACK139.json.
"""
    txt += (
        chr(10)
        + "## Limitations"
        + chr(10)
        + chr(10).join("- " + s for s in lim)
        + chr(10)
    )
    nxt = """# Origin140: risk-controlled metacognitive policy learning and marginal computation

L140 primary: implement teacher mixture q_alpha=(1-alpha)p+alpha q, alpha in [0,1]. Pointwise teacher-value difference is alpha times the certified gain; policy CE gradient difference is alpha(p-q). Do not claim fitted-student improvement. Compare alpha 0,.25,.5,1 and targeted certificate sampling versus naturally sampled states. Use matched initial weights, optimizer steps, actual teacher generation cost, multiple seeds, disjoint prospective opening families, exact-label regret and finite B128 proxy separately; freeze alpha/sample routing on calibration before new holdout. Retain all 23 configurations and explicitly report changed-target coverage/identical checkpoints. Test learned Rust inference and actual bounded paired games; report censoring and exclude aliases from learning credit.

V140: high-branch chess/Go exact proof sparsity requires proof-free calibrated decision-value estimates, posterior samples or robust value intervals, not fake empirical visits. Compare value-sensitive allocation with no-buy/PUCT. Use matching actual Stockfish, GNU Go, MoHex, Rapfi and Pascal Pons reference engines with finite proxy versus exact oracle status explicit; include real compatible pretrained NN evaluators where already available. No proxy promoted to exact certificate.

G140: build incremental frontier event notifications rather than repeated full observed scans, measure real source/child CPU, wall, bytes and proof work at matched budgets. Preserve F/S and J/M parity; add sparse index footprint and B128 stress. Learn conditional marginal benefit and cost including memory retention/retrieval, rather than reward evaluator reductions alone. Compare frozen cost selector against fixed B on fresh panels.

H140: six-family-balanced paired game panel; old fixtures regression only; extend actual arena with fixed larger caps where feasible. Original P1-P4 remain intact, P2 A1 >=30% NN per move at noninferior strength separate. Production default stays unchanged until an independent prospective acceptance test succeeds. Continue actual small neural training in each research round.
"""
    commit(
        "C10",
        "Close priced-learning research and verify recoverable artifacts",
        [
            D / "close139.py",
            D / "REPORT139.json",
            md("REPORT139.md", txt),
            D / "READBACK139.json",
            md("NEXT139.md", nxt),
        ],
    )


def final():
    r = verify_stages(20)
    bundle = BACKUP / r["bundle"]
    with tempfile.TemporaryDirectory(prefix="quartz139-readback-") as td:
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
        for path, h in read(D / "REPORT139.json")["source_hashes"].items():
            b = subprocess.check_output(
                ["git", "-C", td, "show", r["head"] + ":" + path]
            )
            assert hashlib.sha256(b).hexdigest() == h
    model_hashes = read(D / "FREEZE139.json")["model_hashes"]
    assert len(model_hashes) == 92
    data = read(BACKUP / r["manifest"])["data"]
    for path, h in model_hashes.items():
        assert data[path] == h
        assert sha(BACKUP / "objects" / h) == h
    r["model_checkpoint_paths_verified"] = len(model_hashes)
    r["unique_model_objects_verified"] = len(set(model_hashes.values()))
    r["isolated_delta_restore"] = "VERIFIED_FROM_SHALLOW_BASE"
    assert not git("status", "--porcelain")
    write(BACKUP / "FINAL_READBACK139.json", r)
    print(json.dumps(r, indent=2), flush=True)


if __name__ == "__main__":
    report()
    final()
