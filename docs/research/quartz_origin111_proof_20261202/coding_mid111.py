from checkpoint111 import *
import experiment111 as ex


def run():
    r = read(RUN / "GREEN111.log")
    assert len(r) == 5
    assert "1 passed; 0 failed" in (RUN / "RUSTTEST111.log").read_text()
    f = md(
        "C05_IMPLEMENT.md",
        """Implemented native graph backend and proof controller in src/mcts/proof111.rs, exact child values passed through existing TtLookup/backup. Four opt-in flags (base23 plus 32/64/128/256), guarded unrestricted 7x7 k4, original P2 unchanged. Actual old-binary missing-receipt RED before edit, new release GREEN on same five serial roots (25 requests) and F2 vs C3LI exact move, iteration, evaluation count, value and stop reason. Targeted Rust test compares 384 random states with old F2 and full root Win3, 64 explicit forcing reference checks, uncapped M5/F5 parity, unsupported rule guard; passed. First script stopped at whitespace-sensitive p2bench edit; repaired exact anchor before build. Inherited warnings present.""",
    )
    src = [
        ROOT / x
        for x in (
            "src/mcts/proof111.rs",
            "src/games/gomoku.rs",
            "src/mcts/expand.rs",
            "src/mcts/meta.rs",
            "src/mcts/mod.rs",
            "src/mcts/tt.rs",
            "src/mcts_server.rs",
            "scripts/p2/p2bench.py",
        )
    ]
    commit(
        "C05",
        "Integrate opt-in native proof solver and verify actual RED/GREEN",
        [f, *src],
    )
    p = read(D / "PLAN111.json")
    ex.freeze(
        "RUNFREEZE111.json",
        [
            D / "PLAN111.json",
            D / "experiment111.py",
            D / "proof_math111.py",
            D / "MUTATIONS111.json",
            *src,
            ex.NEW,
            *[Path(v["path"]) for v in p["panels"].values()],
            *[Path(v["path"]) for v in p["models"].values()],
        ],
    )
    # Budget and panel are already fixed at C01; do not alter after outcomes.
    ex.run("dev")
    rows = ex.summarize("dev")
    # Proposal update on actual direct component comparisons; CPU, quality and calls remain vector.
    # Bounded scheduling credit is conservative: penalize observed loss or CPU/call inflation, reward evidence of savings.
    signals = {}
    for v in rows.values():
        x, y = v["x"], v["y"]
        if v["restarts"]:
            continue
        # score difference in points vs direct opponent; cost gains scaled by 0.05.
        z = (
            (v["score"] - 0.5)
            + 0.05 * (1 - v["ec_ratio"])
            + 0.05 * (1 - v["cpu_ratio"])
        )
        if x not in signals:
            signals[x] = z
        else:
            signals[x] = min(signals[x], z)
    eid = "111:dev:" + sha(D / "SUMMARY_DEV111.json")
    credit(eid, signals, p["panels"]["dev"]["n"])
    f = md(
        "C06_DEV.md",
        """Completed fixed five direct comparisons, both roles on 12 fresh opening families, EXIT1. Replay legality/outcomes/physical rows, validate proof receipts and frozen identities. F2/C3LI isolates implementation equivalence and CPU; F3/F2 extra proof; F5/F3 forcing continuation; M5/F5 matched backend and cap; M5/C3LI combined. Record component-specific vectors, exploratory family bootstrap and bounded proposal updates on actual new evidence only.""",
    )
    commit(
        "C06",
        "Run fresh native development panel and update evidence-weighted mutations",
        [f, D / "RUNFREEZE111.json", D / "SUMMARY_DEV111.json", D / "coding_mid111.py"],
    )
    print(
        "DEV_RESULTS",
        json.dumps(
            {
                k: {
                    i: v[i]
                    for i in ("games", "score", "ec_ratio", "cpu_ratio", "restarts")
                }
                for k, v in rows.items()
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    run()
