from checkpoint141 import *
import tempfile, collections as C


def verify_stages(n):
    pub = [
        json.loads(l)
        for l in (BACKUP / "PUBLICATION141.jsonl").read_text().splitlines()
    ]
    ledger = [json.loads(l) for l in (D / "STAGES141.jsonl").read_text().splitlines()]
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
                r["head"] + ":" + str((D / "MATHHARNESS141.json").relative_to(ROOT)),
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

    a = read(D / "AUDIT141.json")
    t = read(D / "TRAIN141.json")
    v = read(D / "VALIDATE141.json")
    f = read(D / "FREEZE141.json")
    before = verify_stages(19)
    write(D / "READBACK141.json", before)
    s = a["search"]
    q = a["quality"]

    def aggregate(sp):
        z = s[sp]
        return dict(
            roots=sum(x["roots"] for x in z.values()),
            stops=sum(x["stops"] for x in z.values()),
            saved=sum(x["saved"] for x in z.values()),
            arms={
                k: {
                    j: sum(x["totals"][k].get(j, 0) for x in z.values())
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
                for k in ("B", "V", "A", "J", "E", "N", "Ref")
            },
            forced=sum(x["forced"] for x in z.values()),
            kg=sum(x["kg"] for x in z.values()),
        )

    agg = {sp: aggregate(sp) for sp in ("test", "test_small")}
    model_hashes = f["model_hashes"]
    assert len(model_hashes) == 460
    data = read(BACKUP / before["manifest"])["data"]
    for p, digest in model_hashes.items():
        assert data[p] == digest and sha(BACKUP / "objects" / digest) == digest
    src = [
        ROOT / x
        for x in (
            "src/mcts/hetero141.rs",
            "src/mcts/hetero140.rs",
            "src/mcts/hetero139.rs",
            "src/mcts/hetero139_gravity.rs",
            "src/mcts/hetero139_hex.rs",
            "src/mcts/hetero139_nn.rs",
            "src/mcts/hetero139_rapfi.rs",
            "src/mcts/mod.rs",
            "src/main.rs",
            "scripts/research/quartz_mutation_harness_v11.py",
        )
    ]
    src += [
        D / x
        for x in (
            "PLAN141.json",
            "ENGINES141.json",
            "DRIFT141.json",
            "THEORY141.json",
            "theory141.py",
            "implement141.py",
            "run141.py",
            "metrics141.py",
            "calibrate141.py",
            "model141.py",
            "train141.py",
            "STOP141.json",
            "SELECTION141.json",
            "TRAIN141.json",
            "FREEZE141.json",
            "VALIDATE141.json",
            "RUN_CALIBRATION141.json",
            "RUN_CAL_SMALL141.json",
            "RUN_TRAIN141.json",
            "RUN_TEST141.json",
            "RUN_TEST_SMALL141.json",
            "RUN_NEURAL141.json",
            "RUN_ARENA141.json",
            "RUN_ARENA_NATIVE141.json",
            "RUN_ARENA_SMALL141.json",
            "external141.py",
            "EXTERNAL141.json",
            "rapfi141.py",
            "rapfi141_teacher.py",
            "RAPFI_EXTERNAL141.json",
            "x1141.py",
            "search_audit141.py",
            "learning_audit141.py",
            "audit141.py",
            "diagnostic141.py",
            "DIAGNOSTIC141.json",
            "AUDIT141.json",
        )
    ]
    e = read(D / "EXTERNAL141.json")
    r = read(D / "RAPFI_EXTERNAL141.json")
    ext = e["references"] + r["rows"]
    extstatus = C.Counter(z["status"] for z in ext)
    rap = q["arenas"]["arena_native"]["cost"]["rapfi15"]
    rb = rap["B"]
    rv = rap["Q"]
    ratio = (rv["evals"] / rv["moves"]) / (rb["evals"] / rb["moves"])
    pair = q["arenas"]["arena_native"]["complete_pair_scores"]["rapfi15"]
    assert len(pair) == 12
    # Conditional concentration bound on bounded independent pair scores, not an
    # established population model or preregistered noninferiority test.
    conditional_lower = max(0.0, mean(pair) - math.sqrt(math.log(20) / (2 * len(pair))))
    event = {
        k: sum(z[k] for z in s["test"].values())
        for k in (
            "event_matches",
            "event_semantic",
            "event_root_parity",
            "hint_E_reads",
            "event_N_reads",
            "watch_entries",
            "watch_payload",
            "events",
        )
    }
    event["macro_cost_ratio"] = math.exp(-mean(a["event_blocks"].values()))
    event["first_run_total_cpu_ratio"] = (
        agg["test"]["arms"]["N"]["cpu"] / agg["test"]["arms"]["E"]["cpu"]
    )
    lim = [
        "Six broad game families, 23 configurations, original locked ShortRollout6_seed139 (22) or real Rapfi NNUE (1); prior B140 seed1407 model separately calibrated in all 23 lanes, new small networks trained in all 23. External engines matching subsets, not every engine on every rule. No compatible KataGo located.",
        "Contender-reference regret is restricted to union of B64, its 12/32 prefix recommendations, A64 and B256 recommendations. It is not minimax regret on all legal actions. Two fresh successor B64 batches; distinct rollout streams for rollout teachers but same deterministic evaluator with different search seeds for neural teachers. 6743/7009 batch values coincide, so independence or probabilistic coverage is not established. B256 proxy used for neural loss, not exact oracle. Root tolerance .1 and mean .02 are design decisions, not clinical confidence bounds; only 24 calibration and 24 holdout roots per evaluator/lane.",
        "V actual native runtime with identity-scoped threshold; compared to B64, not A1. Rapfi 24 games/12 color pairs and only 171 additional plies from stratified random openings, near-terminal positions and small sample. 11W13L, paired mean .4583; no noninferiority margin tested. Conditional bounded-IID Hoeffding lower bound illustrative only. Original P2 unchanged, not tested. No claim of production superiority.",
        "N changed-frontier event registry is actual synchronous expansion hook using full materialization without PW, append-only graph links, immutable terminal hints and scoped arena addresses; exact facts still verified by typed history. No general parity for parallel or progressive widening path. Paired reverse order E/N eliminates fixed-order imbalance, but timings concurrent and descriptive, no confidence interval. Macro improves while first-run aggregate total CPU worsens. Registry entry/payload sums over repeated runs are not peak allocated memory, allocator overhead or footprint savings; permanent Entry removal unperformed.",
        "A forced-root Beta pseudo-model is not the actual nonstationary correlated MCTS return posterior. Genuine forced iterations were charged, but all native and old-small prospective final actions match B; no positive decision-value or economy established. No true posterior cost-calibrated VOC allocation.",
        "Learning 414 actual optimization runs with 460 checkpoint paths; 102 unique content hashes. Same data, 32 updates, 2 seeds, same initialization, exact feature dedup. Teacher generation cost not equalized; B+J for exact corrections incurs additional work. D robust-gain gate and TV bound apply to teacher policy only; value mix is separate. 87 policy and 36 value changes; D/DP only seven policy changes. All 23 selected Q models alias B. Post-selection A25/D 80 diagnostic games on reused arena openings, not independent selected-policy evidence or a preregistered strength claim. W0 weighting not actual resampling. No full selfplay or GPU training.",
        "Independent exact oracle 40 root histories (same 40 repeated for both evaluator strata); OpenSpiel verifies TTT/Hex/C4 subset, not full chess/Go or Renju rules. Stockfish6 GNU Go12 MoHex2 C4 8 official Rapfi8 successful, MoHex one SIGSEGV, one Renju legal mismatch excluded. Failure evidence preserved; do not infer which Renju implementation is correct. X1 old fixtures reproduced, original A1 comparison not executed in this bounded round.",
        "Native subagent NOT_RUN; serial implementation and parallel lane execution with independent NumPy and OpenSpiel checks, no independent reviewer. New focused test filter 8, old hetero140 6, proof13 18; whole Rust suite not run. Existing warnings retained. No default activation, no merge.",
        "Git research publication and local content-addressed backup. Dropbox cloud sync unverified. Proposal weights V updated by two evaluator strata on overlapping opening seed sets, correlated contrasts not independent probability; selected aliases, censored games and historical/diagnostic games not credited. The signed weight transform is an exploration heuristic, not a physical distribution.",
    ]
    counts = dict(
        generic_receipt_occurrences=a["generic_receipt_occurrences"],
        unique_execution_receipts=a["unique_execution_receipts"],
        x1=a["x1"]["counts"]["receipts"],
    )
    training = dict(
        configs=len(t["lanes"]),
        rows=sum(z["rows"] for z in t["lanes"].values()),
        actual_models=len(t["lanes"]) * len(read(D / "PLAN141.json")["arms"]) * 2,
        model_paths=len(model_hashes),
        unique_model_objects=len(set(model_hashes.values())),
        test=sum(z["test"] for z in v["lanes"].values()),
        inference_parity=v["inference_parity"],
        teacher={
            k: {
                j: sum(z["teacher"][k][j] for z in t["lanes"].values())
                for j in ("evals", "wall_ns", "thread_cpu_ns", "child_cpu_ns")
            }
            for k in ("B", "J")
        },
    )
    out = dict(
        base=BASE,
        branch=BR,
        status="SAME_PRETRAINED_RAPFI_ARENA_NN_SAVING_NOT_NONINFERIOR_EVENT_PARITY_LEARNING_NOT_PROMOTED",
        theory=read(D / "THEORY141.json"),
        counts=counts,
        search=agg,
        search_detail=s,
        event=event,
        rapfi=dict(
            cost=rap,
            nn_per_move_ratio=ratio,
            pair_scores=pair,
            score=mean(pair),
            conditional_iid_hoeffding_lower95=conditional_lower,
        ),
        training=training,
        quality=q,
        diagnostic=a["diagnostic"],
        external_status=dict(extstatus),
        audit=a,
        teacher_macro={k: mean(z.values()) for k, z in a["teacher_blocks"].items()},
        model_hashes=model_hashes,
        source_hashes={str(x.relative_to(ROOT)): sha(x) for x in src},
        binary_sha=f["binary_sha"],
        limitations=lim,
    )
    write(D / "REPORT141.json", out)
    txt = f"""# Origin141 evaluator-specific metacognition

R1-R10 and C1-C10 executed on locked Origin140. Original P1-P4 anchored in DRIFT141. Derived restricted reference regret error bound, conditional one-sample Beta pseudo KG, exact robust teacher gain and adaptive TV, append-only frontier registry invariant. Exact rational and synthetic DAG checks {out["theory"]}.

Prospective native 552 roots and prior-small 552 roots, separate frozen calibration gates. Native B29976 -> V29196 evaluator calls (19 stops,780 saved); small B29678 -> V29242 (17 stops,436 saved). Pretrained Rapfi 1155->443, 14 stops, mean restricted paired degradation .0012443, max two-batch .0298635; C4 627->560; TTT473->472. Old small Rapfi1160->952, four stops, one exceeds .1 (max .2640473, mean .011002); Hex725->564, TTT380->313. Same rule/evaluator calibration prevents blind transfer, but not assurance of true value. 7009 contender labels, 6743 equal batch values, 13450 actual successor search receipts. Candidate-relative finite reference, not minimax or independent posterior.

Actual pretrained Rapfi B64/V64, 12 opening pairs, 24 completed games, 11W13L. {rap}. NN/move52.6628->32.9176 (-{100 * (1 - ratio):.4f}%), actual thread+child CPU per own move11.7896->7.5349 ms. Pair scores {pair}, score {mean(pair):.6f}. 171 total new plies, stratified random prefixes; no noninferiority. Conditional iid Hoeffding 95% lower {conditional_lower:.6f} not an established sampling guarantee. This is not original A1 7x7 P2. Native controller 112 games 43W45L24censored, active32 games15W17L; prior-small92 27W27L38censored, active12 6W6L. Censored not draws.

A actual native forced root iteration: 1811/1896 native prospective,1822/1896 prior-small, all final choices equal B. Native visits/count changes only 2 roots, small16; small12 extra evaluator calls, native unchanged; no improvement in restricted decision loss. Preserve failure, no forced default. Beta pseudo one-step objective conditional, not real posterior.

N event registry versus E preflight at128: {event}. 552/552 roots and 1104/1104 reversed comparison semantic parity; hint reads17,658,830->11,954,104, first-run aggregate CPU4.0274s->4.1236s, macro geometric cost ratio .856068. Registry sums 11,089,580 entries /177,433,280 payload bytes across1104 runs, not peak allocation or memory saving. Event paths no PW, synchronous, TT arena identity not proof authority. Exact typed history proofs unchanged.

Learning {training}. 87 exact policy,36 exact value changes; D and DP seven policy changes; adaptive TV <=.125. Nine teacher candidates, two matched seeds, 32 updates; all23 selected B aliases, so selected184 games not changed-model efficacy (66W66L2D50censored). Post-selection A25 19W21L, D21W19L from80 diagnostic games in five active configurations on reused openings; no new selection/credit. Active-family macro proxy gains {out["teacher_macro"]}. D near neutral, hard negative, weighted W0 adverse on these families. Generation B123426 evals and7.765s wall; J122610 and9.792s wall, correction requires B+J, not equal-generation cost. Exact 40 root histories, B/V native both35/40 optimal and regret6, old-small both39/40 and regret1. Selected B/Q neural exact identical. Reference solver 40 exact roots; external status {dict(extstatus)}; MoHex crash and Renju recommendation incompatible with native legal set preserved. Old X1 30/65/33->5 and direct memory5vs9 reproduced, no new credit.

Independent audit {counts}, detailed {a["counts"]}. Duplicated first timing receipt exports excluded in distinct execution count. Typed v11 {a["credits"]} updates/{a["blocks"]} family blocks; weights before {a["weight_before"]}; after {a["weight_after"]}. Prior bank preserved, alias and censored/diagnostic/historical evidence excluded. Proposal weights are not probabilities. Final readback in external FINAL_READBACK141.json.
"""
    txt += "\n## Limitations\n" + "\n".join("- " + z for z in lim) + "\n"
    nxt = """# Origin142: same-evaluator risk-budgeted metacognition and curriculum

V142 primary: original A1_legacy_base and X1 NN7 in actual short-budget 7x7 must be measured directly, not relabel B64. Integrate opt-in V141-style gate into the historical search_nn runtime without changing A1's evaluator or baseline; preserve physical NN row counter and effective budgets, calibrate by evaluator identity, predeclare noninferiority margin and paired opening split. Use multiple real available NN7 checkpoints only if hashes verified; original P2 remains separate until research-grade paired CI. Also extend same pretrained Rapfi native games on earlier/middle/late legal histories, new seeds, stronger reference and more completed games; 37.49% savings in 141 but score .4583 and only171 plies, not noninferiority. Price stopping by expected decision regret decrease and actual measured marginal NN/CPU, not visit share alone. Use finite reference contender differences with independent randomized rollouts where possible, exact oracle and explicit uncovered-arm uncertainty, split selection from risk certification. Reuse V and failed A: no one-sample pseudo KG gain in actual decisions; propose block-valued two/three-step challenger probes, full budget debit, compare allocation only when potential to change decision, not artificial N/W.

N142: event registry semantically matched but macro improvement and total CPU increase; reduce watched entries using only expandable reachable nodes, exploit actual immutable edge publication and shallow expanded depth, packed slot/depth or small-vector index. Track peak capacity, real allocated bytes and per-node event/update cost, not sums across runs. Compare E/N/J at matched semantic trace, reversed paired order and larger B128/256. Keep full history exact facts, fallback on unsupported parallel/PW. Memory retention value and source/retrieval costs separately charged.

L142: adaptive D TV gate salvaged near-neutral learning and some diagnostic wins, not confirmed. Increase genuinely distinct training states from actual on-policy legal trajectories and tactical strata; separate natural sampling, matched importance weight, active selection by value of learning. Match total teacher generation cost (B+J versus larger-budget B), not just training updates. Freeze sample allocation, alpha and policy/value heads on calibration; no posthoc promotion. Compare soft exact correction, DP/DV, equal-generation reference B, and proof-free candidate advantage from fresh successor probes with uncertainty. Continue actual small neural training for all 23 configurations with same-evaluator controls and native learned-model inference. Exact labels and external finite references separate. Diagnostic A25/D arenas on reused openings not new strength credit.

H142: retain all 23 configurations and actual Stockfish/GNU Go/MoHex/Rapfi/C4/OpenSpiel. Investigate MoHex late-state segfault separately; Renju mismatch at history in RAPFI_EXTERNAL141.json needs rule-level comparison (do not force external action into native legal set or call either correct without proof). Original P1-P4, game-master metacognition independent of PUCT, statistical-mechanical proposal weighting, information-vs-decision loss, genuine small training each cycle. No default promotion.
"""
    commit(
        "C10",
        "Close evaluator-specific metacontrol and recoverable evidence",
        [
            D / "close141.py",
            D / "REPORT141.json",
            md("REPORT141.md", txt),
            D / "READBACK141.json",
            md("NEXT141.md", nxt),
        ],
    )


def final():
    r = verify_stages(20)
    bundle = BACKUP / r["bundle"]
    with tempfile.TemporaryDirectory(prefix="quartz141-readback-") as td:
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
        for path, h in read(D / "REPORT141.json")["source_hashes"].items():
            b = subprocess.check_output(
                ["git", "-C", td, "show", r["head"] + ":" + path]
            )
            assert hashlib.sha256(b).hexdigest() == h
    model_hashes = read(D / "FREEZE141.json")["model_hashes"]
    assert len(model_hashes) == 460
    data = read(BACKUP / r["manifest"])["data"]
    for path, h in model_hashes.items():
        assert data[path] == h
        assert sha(BACKUP / "objects" / h) == h
    r["model_checkpoint_paths_verified"] = len(model_hashes)
    r["unique_model_objects_verified"] = len(set(model_hashes.values()))
    r["isolated_delta_restore"] = "VERIFIED_FROM_SHALLOW_BASE"
    assert not git("status", "--porcelain")
    write(BACKUP / "FINAL_READBACK141.json", r)
    print(json.dumps(r, indent=2), flush=True)


if __name__ == "__main__":
    report()
    final()
