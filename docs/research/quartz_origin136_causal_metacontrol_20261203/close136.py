from checkpoint136 import *
import tempfile, collections as C


def verify_stages(n):
    pub = [
        json.loads(l)
        for l in (BACKUP / "PUBLICATION136.jsonl").read_text().splitlines()
    ]
    ledger = [json.loads(l) for l in (D / "STAGES136.jsonl").read_text().splitlines()]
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
                r["head"] + ":" + str((D / "MATHHARNESS136.json").relative_to(ROOT)),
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


def memory_analysis(code):
    p = RUN / f"arena136_{code}_N.jsonl"
    g = C.defaultdict(list)
    for x in map(json.loads, p.open()):
        g[x["family"]].append(x)
    differences = []
    matches = 0
    paired = 0

    def r(z):
        return z["meta"]["resident128"]

    def facts(z):
        a = r(z)
        return dict(
            nn=z["ec"],
            move=z["best"],
            certificate=a["certificate"],
            stop=a.get("proof130", {}).get("stop"),
            imports=a.get("proof131", {}).get("imports", []),
            exports=a.get("proof131", {}).get("exports", []),
            fresh=a.get("proof133", {}).get("paid", 0),
            logical=a.get("proof133", {}).get("logical", 0),
        )

    for f, pair in g.items():
        assert len(pair) == 2
        x, y = pair
        assert x["start"] == y["start"] and x["black"] != y["black"]
        h = x["start"].copy()
        if len(x["moves"]) != len(y["moves"]) or any(
            a["best"] != b["best"] for a, b in zip(x["moves"], y["moves"])
        ):
            continue
        matches += 1
        last = {}
        for a, b in zip(x["moves"], y["moves"]):
            assert a["best"] == b["best"] and a["arm"] != b["arm"]
            m, n = (a, b) if a["arm"] == code else (b, a)
            pairfacts = {code: facts(m), "N": facts(n)}
            if m["ec"] != n["ec"]:
                differences.append(
                    dict(
                        family=f,
                        history=h.copy(),
                        buy=facts(m),
                        skip=facts(n),
                        previous_same_color=last.get(len(h) % 2),
                    )
                )
            last[len(h) % 2] = pairfacts
            h = h + [a["best"]]
            paired += 1
    return dict(
        source_sha=sha(p),
        matching_families=matches,
        paired_move_positions=paired,
        nn_saved=sum(z["skip"]["nn"] - z["buy"]["nn"] for z in differences),
        differences=differences,
        scope="color-swapped equal-history resident-memory comparison, not isolated intervention on individual imported certificate; next causal reset/import ablation",
    )


def report():
    a = read(D / "AUDIT136.json")
    m = read(D / "MODEL136.json")
    t = read(D / "TIMING136.json")
    p = read(D / "PLAN136.json")
    w = read(D / "MATHHARNESS136.json")
    before = verify_stages(19)
    write(D / "READBACK136.json", before)
    memory = memory_analysis(m["code"])
    write(D / "MEMORY136.json", memory)
    sources = [
        ROOT / "src/mcts/proof130.rs",
        ROOT / "src/mcts/proof130_graph133.rs",
        ROOT / "scripts/research/quartz_mutation_harness_v6.py",
        D / "PLAN136.json",
        D / "MODEL136.json",
        D / "experiment136.py",
        D / "reference136.py",
        D / "fit136.py",
        D / "audit136.py",
        D / "THEORY136.json",
        D / "DRIFT136.json",
        D / "AUDIT136.json",
        D / "NEXT_MUTATIONS136.json",
        D / "SUMMARY_CALIBRATION136.json",
        D / "SUMMARY_HOLDOUT136.json",
        D / "TIMING136.json",
        D / "ARENA136.json",
        D / "MEMORY136.json",
    ]
    receipts = sum(
        v["receipts"]
        for k, z in a["audited"].items()
        for v in (z.values() if k == "arena" else [z])
    )
    out = dict(
        base=BASE,
        branch=BR,
        model_sha=p["model_sha"],
        theory=read(D / "THEORY136.json"),
        model=m,
        audit=a,
        memory=memory,
        receipts=receipts,
        timing_matches=t["repeat_matches"],
        old_matches=t["old_matches"],
        source_hashes={str(x.relative_to(ROOT)): sha(x) for x in sources},
        release_binary_sha=sha(RUN / "mcts_demo136"),
        status="EXPERIMENTAL_CAUSAL_RARE_NN_SAVING_HOLDOUT_NEGATIVE_TECHNICAL_PARITY_VERIFIED",
        limitations=[
            "Native subagent NOT_RUN; independent Python exact reference, not fresh-model reviewer.",
            "WDL is fixed X1 N32 continuation outcome, not minimax ground truth; deterministic paired states nested within families.",
            "Calibration leaf gain is a single case, fitted model crossfit and holdout negative; no strength improvement or original A1 P2.",
            "Arena resident-memory NN difference is observed with equal histories but not isolated import ablation. No recredit of secondary contrast.",
            "K/AK planner thread CPU reduced; entry size 72 bytes in new build for all variants, previous size not separately measured; no universal speed or production promotion.",
            "Same X1 model, no full training exclusion. 15 related Rust tests only, not full suite; existing warnings retained.",
            "No true calibrated posterior, paid reinvestment, J sparse index, P capacity stress or separate epistemic runtime policy in this node. Prices and feature cells are design choices, not empirical CPU exchange rates.",
        ],
        commands=[
            "cargo test --offline --bin mcts_demo proof136 -- --nocapture",
            "cargo test --offline --bin mcts_demo proof13",
            "cargo build --offline --release --bin mcts_demo",
            "PYTHONPATH=$PWD:$PWD/scripts <p2-env>/bin/python docs/research/quartz_origin136_causal_metacontrol_20261203/experiment136.py calibration|holdout|arena|timing",
            "PYTHONPATH=$PWD:$PWD/scripts <p2-env>/bin/python docs/research/quartz_origin136_causal_metacontrol_20261203/fit136.py calibration|holdout",
            "PYTHONPATH=$PWD:$PWD/scripts <p2-env>/bin/python docs/research/quartz_origin136_causal_metacontrol_20261203/audit136.py",
        ],
    )
    write(D / "REPORT136.json", out)
    c = a["calibration"]
    h = a["holdout"]
    q = a["technical_ratios"]
    ma = h["arms"][m["code"]]
    txt = f"""# Origin136 causal metacontrol

R1–R10: controlled finite-horizon intervention, factor interaction and paired variance identities, hard logical/paid caps, entry-local generation memo. Exact finite checks {out["theory"]}. Historical Origin135 data and proposal weights retained; no prior receipts double credited. Original P1–P4 and A1 >=30% target unchanged.

Native opt-in F00/F10/F01/F11, R10/R01 concentrated16, L10/L01 pivotal leaf8, frozen one-slot M model, K/AK generation cache. 2 actual RED/GREEN tests, 15 related Rust regressions, release build and 4 Python harness tests. Independent reference verifies each recorded proof and empirical return, exact caps, policy/trace and pre-slot strict prefix parity. 24 calibration families/48 roots; 16 holdout families/32 roots, 272 reached/planned matched contexts (contrasts not independent), 81 actual fixed-N continuation games. Fixed-policy WDL not minimax. Total independently replayed receipts {receipts} (including 450 continuation receipts, 360 technical, 240 arena).

L10 calibration rare success h=[20,43,2,24,26,11], B32: NN30->5, root move19->18, both certified, fixed-continuation WDL+1, paid3/logical4, immediate robust gain2. Net gain 0.18314394. Exactly one beneficial leaf case in calibration; all root-only purchases no saved NN. L10 mean net {c["arms"]["L10"]["net"]:.8f}. Model {m["code"]} selects leaf8 at slot4 when need==1, fit only calibration. Leave-family-out net {m["crossfit_mean"]:.8f}; holdout net {ma["net"]:.8f}, zero NN/decision/WDL gain, paid29/logical35. All heldout interventions negative net except no-buy; factor interaction zero to 1e-12 on all 80 roots. Support gain without horizon value in 9 purchased intervention instances in holdout; no literal IIT Phi, no posterior entropy.

32 new native color-swapped arena games across eight independent families per contrast. M/N and M/B score .5, same color-swapped histories, 444 vs446 NN across60 own moves. M/N extra paid63/logical74; no strength or compute-economy superiority. MEMORY136.json identifies actual ply6 debit5 vs7 at same root, no new proof at that move, two imported certificates vs one from preceding own move. Observed memory-mediated candidate mechanism; isolate by reset/import ablation, not proof of individual causal contribution.

K planner thread CPU ratio {q["K"]["planner_cpu"]:.6f}, whole request CPU {q["K"]["cpu_ms"]:.6f}; AK planner {q["AK"]["planner_cpu"]:.6f}, whole CPU {q["AK"]["cpu_ms"]:.6f}; D whole CPU {q["D"]["cpu_ms"]:.6f}, so K local benefit does not establish superiority over D. 36 old baseline and 180 reverse-order repeated arm matches, 6 families B16/32/64. Entry size 72 bytes, memory overhead and noise remain.

V6 typed proposal credits {a["credited"]} (128 heldout candidate-family, 12 technical, 8 arena); historical bank unchanged, secondary contrast and calibration not recredited. Weights {a["weight_before"]} -> {a["weight_after"]}. Negative holdout preserved; K/AK receive increased technical priority. No default promotion. C10 final source/binary and stage readback in external FINAL_READBACK136.json.
"""
    nextdoc = """# Origin137 next wave: rare decisive proof and memory-mediated horizon
V137 scientific primary: use the actual L10 calibration mechanism (h=[20,43,2,24,26,11], slot4, need1, pivotal graph leaf, 30->5 NN) as a reproduction fixture only. Do not include it in new heldout estimates. Derive pre-query cheap features for sound winning certificate reachability, root mobility, forced reply count, goal/path parity, and direct/derived/miss support. Enumerate useful root/leaf alternatives at same cap and select predicted continuation value, not entropy. Train on new D4 families, holdout independent, no-buy and F10/L10 controls. Rare-event conditioning must be based only on pre-query features and retain intention-to-treat denominator.

M137 cross-move memory: reproduce actual arena h=[3,39,17,15,10,24] debit5 vs7 with preceding own-move proof history, compare resident memory vs fresh-reset vs precise certificate import ablation from identical search root. Account two extra proof queries at preceding move and whole-game total. This is distinct from V136 fixed-root fresh-reset. Test exact certificate transport, not new empirical visits.

K137 technical high priority by proposal weights: entry-local generation cache vs D135 slot memo; avoid permanent Entry footprint with compact indexed per-slot arena, measure actual bytes, larger graph stress, exact plan/trace and baseline parity. J137 sparse target lookup only during admitted purchase; defer P137 capacity stress and I137 true decision posterior until source and support sufficient. No forced second probe: factorial interaction zero on current cohort. Keep FEP epistemic/instrumental separation and IIT-inspired conditional interaction as diagnostics, not literal identity.

Only claim whole-engine savings from actual matched costs and independent same-evaluator game tests. Preserve original P1–P4 and A1 >=30% NN/move noninferiority; separate stronger independent evaluator/production confirmation. No automatic promotion or paid reinvestment without measured marginal benefit.
"""
    commit(
        "C10",
        "Close causal metacontrol and memory-mediated next wave",
        [
            D / "close136.py",
            D / "REPORT136.json",
            md("REPORT136.md", txt),
            D / "READBACK136.json",
            D / "MEMORY136.json",
            md("NEXT136.md", nextdoc),
        ],
    )


def final():
    r = verify_stages(20)
    bundle = BACKUP / r["bundle"]
    with tempfile.TemporaryDirectory(prefix="quartz136-readback-") as td:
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
        for path, h in read(D / "REPORT136.json")["source_hashes"].items():
            b = subprocess.check_output(
                ["git", "-C", td, "show", r["head"] + ":" + path]
            )
            assert hashlib.sha256(b).hexdigest() == h
    r["isolated_delta_restore"] = "VERIFIED_FROM_SHALLOW_BASE"
    assert not git("status", "--porcelain")
    write(BACKUP / "FINAL_READBACK136.json", r)
    print(json.dumps(r, indent=2), flush=True)


if __name__ == "__main__":
    report()
    final()
