from checkpoint135 import *
import tempfile


def verify_stages(n):
    pub = [
        json.loads(l)
        for l in (BACKUP / "PUBLICATION135.jsonl").read_text().splitlines()
    ]
    ledger = [json.loads(l) for l in (D / "STAGES135.jsonl").read_text().splitlines()]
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
                r["head"] + ":" + str((D / "MATHHARNESS135.json").relative_to(ROOT)),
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
    a = read(D / "AUDIT135.json")
    cal = read(D / "CALIBRATION135.json")
    t = read(D / "TIMING135.json")
    p = read(D / "PLAN135.json")
    d = read(D / "SUMMARY_DEV135.json")
    w = read(D / "MATHHARNESS135.json")
    before = verify_stages(19)
    write(D / "READBACK135.json", before)
    sources = [
        ROOT / "src/mcts/proof130.rs",
        ROOT / "src/mcts/proof130_graph133.rs",
        ROOT / "Cargo.toml",
        ROOT / "Cargo.lock",
        ROOT / "scripts/research/quartz_mutation_harness_v5.py",
        D / "CALIBRATION135.json",
        D / "PLAN135.json",
        D / "experiment135.py",
        D / "reference135.py",
        D / "audit135.py",
        D / "THEORY135.json",
        D / "DRIFT135.json",
        D / "AUDIT135.json",
        D / "NEXT_MUTATIONS135.json",
        D / "SUMMARY_DEV135.json",
        D / "SUMMARY_ARENA135.json",
        D / "TIMING135.json",
    ]
    out = dict(
        base=BASE,
        branch=BR,
        model_sha=p["model_sha"],
        theory=read(D / "THEORY135.json"),
        historical_calibration=cal,
        dev=d["matches"],
        timing_matches=t["repeat_matches"],
        old_matches=t["old_matches"],
        audit=a,
        source_hashes={str(x.relative_to(ROOT)): sha(x) for x in sources},
        release_binary_sha=sha(RUN / "mcts_demo135"),
        status="EXPERIMENTAL_PROOF_DEBIT_REDUCED_NO_STRENGTH_OR_NN_GAIN_ESTABLISHED",
        limitations=[
            "No native delegation exposed; independent Python reference, not fresh-model review.",
            "Exact 96-game results on 12 opening families, same evaluator, not independent strength confirmation; all color-swapped trajectories matched within contrasts.",
            "Policy uses robust contraction surrogate, not calibrated posterior true WDL or horizon-aware VOC. E and V same decision table; no distinct epistemic policy result.",
            "Native thread CPU clock measured on Linux; timings are descriptive and include instrumentation, whole process time noisy.",
            "13 related Rust tests only, no full suite; existing warnings retained.",
            "Model frozen, no full training exclusion, no original A1 P2 confirmation.",
            "No paid reinvestment implemented; proof cost reduction did not reduce NN. Previous distinct backups preserved.",
        ],
        commands=[
            "cargo test --offline --bin mcts_demo proof135 -- --nocapture",
            "cargo test --offline --bin mcts_demo proof13",
            "cargo build --offline --release --bin mcts_demo",
            "PYTHONPATH=$PWD:$PWD/scripts <p2-env>/bin/python docs/research/quartz_origin135_priced_metacontrol_20261203/experiment135.py dev|arena|timing",
            "PYTHONPATH=$PWD:$PWD/scripts <p2-env>/bin/python docs/research/quartz_origin135_priced_metacontrol_20261203/audit135.py",
        ],
    )
    write(D / "REPORT135.json", out)
    receipts = sum(v["receipts"] for v in a["audited"].values())
    txt = f"""# Origin135 priced metacontrol

R1–R10: one-step Bayesian VOC theorem and nested robust interval monotonicity, depth-band fact support, paired endpoint memo and deferred path. Finite exact checks {out["theory"]}. Historical calibration {cal["rows"]} purchases/{cal["families"]} D4 opening families, {cal["positive"]} positive immediate robust gain, crossfit V net {cal["leave_family_out"]["V"]["net"]:.6f} versus never-buy 0 and always-buy {cal["leave_family_out"]["always"]["net"]:.6f}. V and E frozen decisions identical; entropy proxy is log product support, not posterior entropy or IIT Phi.

Native opt-in A/D/AD, V/AV/E/N; B instrumented baseline. 2 RED/GREEN tests, 13 related Rust tests, release build, 4 Python harness tests. New technical timing 6 families B16/32/64, {t["old_matches"]} old baseline and {t["repeat_matches"]} reverse-order repeat matches. AD planner CPU ratio {a["technical_ratios"]["AD"]["planner_all_cpu135"]:.6f}, thread loop {a["technical_ratios"]["AD"]["loop_cpu135"]:.6f}, whole CPU {a["technical_ratios"]["AD"]["cpu_ms"]:.6f}; A band retained same number of seed entries on sampled states, no general overhead claim.

96 prospective native games, 12 paired opening families per contrast, all contrasts score .5, all color-swapped histories matched. V/B: 9 vs152 fresh and 52 vs341 logical, 751 NN and 702 visits each, 7 vs47 admitted purchases, zero immediate robust gain both. N zero proof, identical NN and score. AV/V 182 exact receipt matches, cost-only alias evidence; E/V parity in development. V CPU ratio {a["arena"]["V__B"]["ratios"]["cpu_ms"]:.6f}, AV/B {a["arena"]["AV__B"]["ratios"]["cpu_ms"]:.6f}, N/B {a["arena"]["N__B"]["ratios"]["cpu_ms"]:.6f}. No global speed or stronger play claim.

Independent raw receipt replay {receipts} ({a["audited"]}). V5 typed proposal update {a["credited"]} distinct candidate-family blocks; old bank unchanged; one primary V/B and N/B policy contrast per family, AV/V cost-only, E/V no duplicate. Before {a["weight_before"]}; after {a["weight_after"]}. These are exploration weights, not strength probabilities. Design prices and shrinkage fixed before prospective arena; no post-hoc threshold selection.

P1 remains unresolved for true posterior decision value, P2 original A1 >=30% NN at noninferiority not tested here, P3 GM signatures not tuned, P4 measured. No default promotion. Next V136 randomized intervention horizon value and K136/J136 technical alternatives. Detailed raw SHA, source/binary hash, and cohort in REPORT135.json. C10 final publication and readback in external FINAL_READBACK135.json.
"""
    nextdoc = """# Origin136 next wave: causal value of computation
V136 (primary): use identical search prefixes and two independent replays with purchase vs no-buy, then continue to equal NN cap or exact stop. Preserve actual proof/NN/visit costs and compare final robust decision certificate, recommended action, and actual terminal WDL from paired continuations. Collect randomized admission outcomes at fixed price and split by opening family; distinguish immediate support contraction from horizon-level saved NN. Train pre-query gain and cost jointly, use no-buy and constant controls; do not infer true Bayesian WDL from interval box. Test actual conditional complementarity if supported; no forced extra proof.
K136: use slot-generation entry-resident endpoint pairs in the graph; preserve deterministic min/sum/path and trace; compare D135 and B with thread and whole CPU, larger graph stress.
J136: avoid full graph scan by rank bucket or direct rule-state lookup with explicit alias completeness. A135 band did not remove entries on the panel; avoid adding global index upkeep unless measured benefit.
I136: test genuine policy separation by estimating posterior action-value uncertainty and decision-relevant information, then compare FEP-inspired epistemic/instrumental objectives on supported cells; E/V current alias is negative evidence, not two independent policies. Conditional shared information only, no literal IIT Phi.
P136: certificate memory capacity stress and inverted cell index separately, exact certificate preservation.
Keep original P1–P4 and A1 >=30% target. No production default change. Original independent stronger evaluator/P2 confirmation separate. Paid reinvestment under hard fresh and logical cap is still unimplemented; only pursue with measured marginal benefit.
"""
    commit(
        "C10",
        "Close priced metacontrol with verified negative and positive evidence",
        [
            D / "close135.py",
            D / "REPORT135.json",
            md("REPORT135.md", txt),
            D / "READBACK135.json",
            md("NEXT135.md", nextdoc),
        ],
    )


def final():
    r = verify_stages(20)
    bundle = BACKUP / r["bundle"]
    with tempfile.TemporaryDirectory(prefix="quartz135-readback-") as td:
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
        for path, h in read(D / "REPORT135.json")["source_hashes"].items():
            b = subprocess.check_output(
                ["git", "-C", td, "show", r["head"] + ":" + path]
            )
            assert hashlib.sha256(b).hexdigest() == h
    r["isolated_delta_restore"] = "VERIFIED_FROM_SHALLOW_BASE"
    assert not git("status", "--porcelain")
    write(BACKUP / "FINAL_READBACK135.json", r)
    print(json.dumps(r, indent=2), flush=True)


if __name__ == "__main__":
    report()
    final()
