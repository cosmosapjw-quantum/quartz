from checkpoint134 import *
import tempfile, os


def verify_stages(n):
    pub = [
        json.loads(l)
        for l in (BACKUP / "PUBLICATION134.jsonl").read_text().splitlines()
    ]
    ledger = [json.loads(l) for l in (D / "STAGES134.jsonl").read_text().splitlines()]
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
                r["head"] + ":" + str((D / "MATHHARNESS134.json").relative_to(ROOT)),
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
    a = read(D / "AUDIT134.json")
    d = read(D / "SUMMARY_DEV134.json")
    g = read(D / "SUMMARY_ARENA134.json")
    t = read(D / "TIMING134.json")
    p = read(D / "PLAN134.json")
    before = verify_stages(19)
    write(D / "READBACK134.json", before)
    b = g["totals"]["B"]
    w = read(D / "MATHHARNESS134.json")
    out = dict(
        base=BASE,
        branch=BR,
        model_sha=p["model_sha"],
        theory=read(D / "THEORY134.json"),
        dev=d["moves"],
        arena=g["moves"],
        arena_families=g["families"],
        timing_repeats=t["repeat_matches"],
        arena_identical_debits={
            k: b[k]
            for k in ("moves", "physical", "visits", "extra_queries", "logical133")
        },
        audit=a,
        previous_bank_unchanged=sum(w["bank"].values()) == 16384,
        source_hashes={
            str(x.relative_to(ROOT)): sha(x)
            for x in [
                ROOT / "src/mcts/proof111.rs",
                ROOT / "src/mcts/proof130.rs",
                ROOT / "src/mcts/proof130_graph133.rs",
                ROOT / "scripts/research/quartz_mutation_harness_v4.py",
                D / "PLAN134.json",
                D / "experiment134.py",
                D / "reference134.py",
                D / "THEORY134.json",
                D / "DRIFT134.json",
                D / "AUDIT134.json",
                D / "NEXT_MUTATIONS134.json",
                D / "SUMMARY_DEV134.json",
                D / "SUMMARY_ARENA134.json",
                D / "TIMING134.json",
            ]
        },
        release_binary_sha=sha(RUN / "mcts_demo134"),
        status="EXPERIMENTAL_SEMANTIC_PARITY_COST_BENEFIT_NOT_ESTABLISHED",
        limitations=[
            "No native subagent exposed; serial execution and independent Python replay only.",
            "No independent strong evaluator or A1 P2 test; no play-strength or >=30% claim.",
            "Wall and process CPU are noisy, no separate thread CPU instrumentation.",
            "Scoped proof13 tests 11/11, not entire suite; original warnings retained.",
            "W/H/WH opt-in only; previous worktrees and distinct prior cycle backups preserved.",
            "Historical opening catalogue exclusion is bounded to parsed files, not full training exclusion.",
        ],
        commands=[
            "cargo test --bin mcts_demo proof134 -- --nocapture",
            "cargo test --bin mcts_demo proof13",
            "cargo build --release --bin mcts_demo",
            "PYTHONPATH=$PWD:$PWD/scripts <p2-env>/bin/python docs/research/quartz_origin134_incremental_metacontrol_20261203/experiment134.py dev|arena|timing",
            "PYTHONPATH=$PWD:$PWD/scripts <p2-env>/bin/python docs/research/quartz_origin134_incremental_metacontrol_20261203/audit134.py",
        ],
    )
    write(D / "REPORT134.json", out)
    txt = f"""# Origin134 incremental metacontrol

R1–R10: ordered-mask proof-only index theorem, associative provenance join, reverse dependency invalidation (including topology change without interval tightening). Exact finite checks {out["theory"]}. W/H/WH use existing proof controller mode18 with explicit QUARTZ_ORIGIN134 opt-in; standard PUCT, strict neural identity, real visits, stop certificate and proof caps unchanged.

C1–C10: behavior RED/green 2/2, related Rust regression 11/11, release build successful, 4 Python harness tests. Development 3 families / {d["moves"]} prefixes with old binary; arena {g["families"]} families / {g["moves"]} full matched trajectory prefixes. Each arm {b["physical"]} NN rows, {b["visits"]} visits, {b["extra_queries"]} fresh proof queries and {b["logical133"]} logical. All semantic outputs and independent eager reference replay agree. Timing 6 families B16/32/64, {t["repeat_matches"]} reversed-order repeated semantic matches; no independent strength credit.

Arena ratios relative to eager B: W cpu {a["arena_ratios"]["W"]["cpu_ms"]:.6f}, probe {a["arena_ratios"]["W"]["probe_ns"]:.6f}; H cpu {a["arena_ratios"]["H"]["cpu_ms"]:.6f}, planner {a["arena_ratios"]["H"]["planner_ns"]:.6f}; WH cpu {a["arena_ratios"]["WH"]["cpu_ms"]:.6f}, probe {a["arena_ratios"]["WH"]["probe_ns"]:.6f}. Index upkeep moves cost outside the probe. Whole CPU benefit NOT_ESTABLISHED; preserve failures as constructive design evidence.

V4 updates only proposal masses from 6 unique paired timing families per variant, 18 family-candidate credits, prior historical bank unchanged, no repeated credit. {a["weight_before"]} -> {a["weight_after"]}. Separate evidence of computational invariance and actual runtime, no P2 promotion.

Audit counts: {a["audited"]}. Source and binary hashes REPORT134.json. Stage readback before C10 READBACK134.json. C10 publication and final readback in external PUBLICATION134.jsonl and FINAL_READBACK134.json. Next A135/D135/V135, keep P135/I135 as alternatives.
"""
    nextdoc = """# Origin135 next experimental wave
A135: activate ordered-mask index only after first admitted query, restrict to reachable target/depth band, expire after last slot. Separate build/update/lookup/thread CPU; compare B/W134 and same trace. Derived break-even condition: total avoided eager seed wall must exceed actual index maintenance cost; observed local gain alone cannot imply speedup.
D135: avoid persistent map overhead by slot-local dense or entry-resident obligation memo; maintain deterministic order and cached dependency closure, compare same prefix and total cost.
V135: learn pre-query joint success and debit; use posterior decision gain, exact no-buy and marginal information; test paid reinvestment under separate logical work bound, same evaluator/independent families. FEP-inspired epistemic/instrumental distinction and conditional overlap only; no literal IIT or physical free-energy claim.
P135: inverted certificate index, capacity stress and actual byte measurements separately. I135: conditional shared-leaf information and distinct work union only if paired gain.
Do not automatically promote Origin134. Keep original P1–P4 and A1 ≥30% NN/noninferiority target. Stronger independent evaluator and actual independent strength experiment separately. Thread CPU instrumentation and measured index update overhead remain obligations.
"""
    commit(
        "C10",
        "Close Origin134 with actual parity and cost evidence",
        [
            D / "close134.py",
            D / "REPORT134.json",
            md("REPORT134.md", txt),
            D / "READBACK134.json",
            md("NEXT134.md", nextdoc),
        ],
    )


def final():
    r = verify_stages(20)
    # Restore the delta into a separate bare Git repository with only the shallow base.
    # If thin bundle requires other ancestors, preserve diagnostic rather than claiming standalone restore.
    bundle = BACKUP / r["bundle"]
    with tempfile.TemporaryDirectory(prefix="quartz134-readback-") as td:
        try:
            subprocess.run(
                ["git", "init", "--bare", td], check=True, capture_output=True
            )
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
            for path, h in read(D / "REPORT134.json")["source_hashes"].items():
                b = subprocess.check_output(
                    ["git", "-C", td, "show", r["head"] + ":" + path]
                )
                assert hashlib.sha256(b).hexdigest() == h
            r["isolated_delta_restore"] = "VERIFIED_FROM_SHALLOW_BASE"
        except (subprocess.CalledProcessError, AssertionError) as ex:
            r["isolated_delta_restore"] = "NOT_VERIFIED"
            r["restore_error"] = str(ex)
            r["restore_stderr"] = (
                getattr(ex, "stderr", b"").decode(errors="replace")[:2000]
                if getattr(ex, "stderr", None)
                else ""
            )
    assert not git("status", "--porcelain")
    write(BACKUP / "FINAL_READBACK134.json", r)
    print(json.dumps(r, indent=2), flush=True)


if __name__ == "__main__":
    report()
    final()
