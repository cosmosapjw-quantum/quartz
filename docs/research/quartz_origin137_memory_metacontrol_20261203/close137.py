from checkpoint137 import *
import tempfile, collections as C


def verify_stages(n):
    pub = [
        json.loads(l)
        for l in (BACKUP / "PUBLICATION137.jsonl").read_text().splitlines()
    ]
    ledger = [json.loads(l) for l in (D / "STAGES137.jsonl").read_text().splitlines()]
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
                r["head"] + ":" + str((D / "MATHHARNESS137.json").relative_to(ROOT)),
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
    a = read(D / "AUDIT137.json")
    m = read(D / "MODEL137.json")
    t = read(D / "TIMING137.json")
    p = read(D / "PLAN137.json")
    w = read(D / "MATHHARNESS137.json")
    before = verify_stages(19)
    write(D / "READBACK137.json", before)
    mem = a["fixture"]["memory"]
    leaf = a["fixture"]["leaf"]
    cal = a["calibration"]
    h = a["holdout"]
    q = a["audit"]["timing"]["ratios"]
    counts = {
        "fixture": a["fixture"]["counts"],
        "calibration": a["audit"]["calibration"]["counts"],
        "holdout": a["audit"]["holdout"]["counts"],
        "timing": a["audit"]["timing"]["counts"],
        **{k: z["counts"] for k, z in a["audit"]["arena"].items()},
    }
    receipts = sum(z["receipts"] for z in counts.values())
    sources = [
        ROOT / "src/mcts/proof130.rs",
        ROOT / "src/mcts/proof130_graph133.rs",
        ROOT / "scripts/research/quartz_mutation_harness_v7.py",
        D / "PLAN137.json",
        D / "MODEL137.json",
        D / "experiment137.py",
        D / "reference137.py",
        D / "fit137.py",
        D / "audit137.py",
        D / "THEORY137.json",
        D / "DRIFT137.json",
        D / "AUDIT137.json",
        D / "NEXT_MUTATIONS137.json",
        D / "SUMMARY_CALIBRATION137.json",
        D / "SUMMARY_HOLDOUT137.json",
        D / "TIMING137.json",
        D / "ARENA137.json",
    ]
    out = dict(
        base=BASE,
        branch=BR,
        model_sha=p["model_sha"],
        theory=read(D / "THEORY137.json"),
        model=m,
        audit=a,
        receipts=receipts,
        counts=counts,
        timing_matches=t["repeat_matches"],
        old_matches=t["old_matches"],
        source_hashes={str(x.relative_to(ROOT)): sha(x) for x in sources},
        release_binary_sha=sha(RUN / "mcts_demo137"),
        status="EXPERIMENTAL_AUTHENTIC_MEMORY_CAUSAL_EFFECT_AND_HELDOUT_NN_GAIN_POLICY_NOT_PROMOTED",
        limitations=[
            "Native subagent NOT_RUN; independent Python replay, not fresh-model review.",
            "Fixture M0300 deletion affects later purchase as well as visits; total causal effect under fixed adaptive policy, not direct memory-only effect with subsequent purchases disabled. Second move after any deletion bought 7 fresh queries. N retain/reset comparison has zero new proof and shows direct memory effect under no-buy.",
            "New families have fixed N-controlled two-own-move history; not on-policy trajectories if first recommended move differs. WDL under N32 deterministic continuation, not minimax or independent opponent strength.",
            "T/U alias at observed outcomes, no duplicate credit. Witness feasibility is conditional and not endpoint proof probability. Frozen calibration selector N after negative crossfit; holdout positives cannot justify retrospective promotion.",
            "Q/AQ use pointer identity only during immutable plan, no pointer dereference; inherited Entry size72 remains in all arms. Q has no permanent memo of its own, no measured Entry footprint reduction; timings descriptive, whole CPU benefit modest.",
            "Same X1 evaluator, no full training exclusion or original A1 >=30% P2 test. Actual T137 arena score .5, no NN gain against N.",
            "17 related Rust tests, not full suite. Initial Python Side.spec collision diagnosed, fixed; raw failed log preserved. Existing Rust warnings retained.",
            "No calibrated joint WDL posterior, actual IIT Phi, sparse J index, capacity P stress or paid reinvestment. Prices and shrinkage were design choices, not measured CPU exchange rates. No default-policy promotion.",
        ],
        commands=[
            "cargo test --offline --bin mcts_demo proof137 -- --nocapture",
            "cargo test --offline --bin mcts_demo proof13",
            "cargo build --offline --release --bin mcts_demo",
            "PYTHONPATH=$PWD:$PWD/scripts <p2-env>/bin/python docs/research/quartz_origin137_memory_metacontrol_20261203/experiment137.py fixtures|calibration|holdout|arena|timing",
            "PYTHONPATH=$PWD:$PWD/scripts <p2-env>/bin/python docs/research/quartz_origin137_memory_metacontrol_20261203/fit137.py calibration|holdout",
            "PYTHONPATH=$PWD:$PWD/scripts <p2-env>/bin/python docs/research/quartz_origin137_memory_metacontrol_20261203/audit137.py",
        ],
    )
    write(D / "REPORT137.json", out)
    txt = f"""# Origin137 memory-aware metacontrol

R1–R10: exact rule quotient transport, conditional root-witness sufficiency, monotone colored containment, lifetime debit and deletion effects, slot-local address identity memo. Exact finite checks {out["theory"]}. Original P1–P4 and A1 >=30% target unchanged; prior evidence/hash-bound, no recredit.

Native opt-in T137/U137 conditional leaf witness gates, Q/AQ slot-local memo, authenticated memory deletion at explicit ply in mode18. 2 actual RED/GREEN tests, 17 related Rust regressions, optimized release build and 4 harness tests. Independent raw replay {receipts} receipts {counts}, including 365 reached prefix checks on new cohorts. 36 prior binary and 252 repeated technical arm matches. Initial Python Side.spec collision corrected, failure evidence preserved.

Old leaf fixture: N30 vs L10/M0300/T/U5 NN, 3 fresh/4 logical for leaf proof, both exact decision certified and fixed WDL+1. Old memory fixture first own NN33, second Mretain5, Mreset/Mall9, Mprobe/Mnonprobe7, Mdrop1 7, Mdrop2 6, Nretain7, Nreset9. All second decisions same certified move23. Mretain source paid2/logical3, second paid0. M deletion/reset triggers second paid7 (adaptive downstream response), so full-vs-deleted difference is controlled total effect under same policy, not pure direct memory-only effect. N7 vs9 has no new proof. Group-deletion interaction in NN count 9-7-7+5=0 for this fixture; individual certificate effects need not add. Old fixtures excluded from weight credit and prospective panels.

New calibration 32 D4 families/64 fresh roots, holdout 24 families/48 fresh roots, all 56 second own roots controlled by N continuation. 116 fixed-policy continuations on new cohorts, WDL not minimax. Calibration raw pick L10, frozen selector N because crossfit {m["crossfit_mean"]:.8f}. No post-hoc threshold or policy promotion. Holdout L10 saved99 NN, fresh172/logical217, chosen-regret bound gain6, WDL sum gain2, net {h["arms"]["L10"]["fresh_net"]:.8f}; M0300 saved88, paid65/logical78, net {h["arms"]["M0300"]["fresh_net"]:.8f}; T/U saved60, paid41/logical48, net {h["arms"]["T137"]["fresh_net"]:.8f}; F10 saved28, net {h["arms"]["F10"]["fresh_net"]:.8f}. New h=[39,23,27,47] B64:65->5 NN, exact certificate, fixed WDL+1; h=[21,4,1,16,22,19] B32:33->5, fixed WDL -1->+1, exact certificate. Rare events, not generalization or strength. T/U outcome alias. All arms' retain/reset saved36 NN across 24 later roots, including N with zero paid proof; two states 34->1 and 4->1. This is evidence for preserving acquired ordinary search facts, not incremental purchased memory benefit in new cohort; lifetime objective includes source debit.

32 actual color-swapped games, 8 families per contrast T/N and T/B, score .5, all color-swapped histories identical. T/N NN715/715, paid29/0; T/B NN715/686, paid29/121. No stronger play or NN improvement in actual arena. Same frozen X1; not P2.

Q planner thread CPU ratio {q["Q"]["planner_cpu"]:.6f}, whole CPU {q["Q"]["cpu_ms"]:.6f}, AQ planner {q["AQ"]["planner_cpu"]:.6f}, whole CPU {q["AQ"]["cpu_ms"]:.6f}; K planner {q["K"]["planner_cpu"]:.6f}, AK {q["AK"]["planner_cpu"]:.6f}. Q/AQ exact semantics but local planner slower than K/AK; inherited 72-byte Entry remains; no footprint reduction or default promotion.

V7 typed proposal credit {a["credited"]} (72 root holdout,24 memory,12 technical,8 arena). U/T duplicate outcomes not recredited, learned N alias no new credit, no fixture or training credit. Previous bank and Origin136 unchanged. Before {a["weight_before"]}; after {a["weight_after"]}. Proposal weights are not success probabilities. C10 final publication and readback in external FINAL_READBACK137.json.
"""
    nextdoc = """# Origin138 next wave: rare tactical acquisition and lifetime memory value

V138 scientific primary: reproduce h=[39,23,27,47] B64 NN65->5 and h=[21,4,1,16,22,19] B32 NN33->5 with fixed-continuation WDL -1->+1 only as fixtures. Analyze why T/U miss the second, and construct cheap pre-query endpoint solvability features (forced replies, exact leaf classifier signature, known facts, obligation path parity, root/leaf alternate plans). Do not use post-query success as feature. Train on new D4 families and test independent holdout and actual same-evaluator arena. Use N, L10, M0300, T137, equal caps, record expected gain and actual costs, preserve negative cases. Frozen selector N in 137; holdout positivity is evidence for next design, not authorization to deploy.

M138: separate ordinary search-fact retention from extra purchased memory. New N retain/reset saved36 NN across24 fixed-history second roots, exactly same saving across policies; do not attribute it to purchase. Replicate old exact deletion with second-slot buying disabled to identify direct memory effect; compare no-buy resident against extra purchase plus resident over actual games and multiple own moves. Use authenticated per-key and group ablations and bound storage/retrieval costs. Measure lifetime benefit conditional on survival/usage, including source cost; avoid counting reused facts twice. FEP-inspired distinction of useful memory from entropy gain, IIT-inspired conditional overlap only; no literal Phi.

K138: pointer memo Q/AQ has same semantics, less planner improvement than K/AK; remove inherited persistent generation field in isolated compact-index variant/binary and measure actual Entry/arena bytes and B128 stress with same evaluator. J138 sparse rank/target lookup, P138 capacity and I138 calibrated decision-relevant posterior as bounded alternatives. No paid reinvestment until marginal benefit demonstrated; preserve original P1-P4 and A1 >=30% NN noninferiority. No production default change.
"""
    commit(
        "C10",
        "Close memory causal ablation and new rare proof evidence",
        [
            D / "close137.py",
            D / "REPORT137.json",
            md("REPORT137.md", txt),
            D / "READBACK137.json",
            md("NEXT137.md", nextdoc),
        ],
    )


def final():
    r = verify_stages(20)
    bundle = BACKUP / r["bundle"]
    with tempfile.TemporaryDirectory(prefix="quartz137-readback-") as td:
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
        for path, h in read(D / "REPORT137.json")["source_hashes"].items():
            b = subprocess.check_output(
                ["git", "-C", td, "show", r["head"] + ":" + path]
            )
            assert hashlib.sha256(b).hexdigest() == h
    r["isolated_delta_restore"] = "VERIFIED_FROM_SHALLOW_BASE"
    assert not git("status", "--porcelain")
    write(BACKUP / "FINAL_READBACK137.json", r)
    print(json.dumps(r, indent=2), flush=True)


if __name__ == "__main__":
    report()
    final()
