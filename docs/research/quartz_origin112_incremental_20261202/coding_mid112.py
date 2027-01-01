from checkpoint112 import *
import experiment112 as ex


def main():
    r = read(RUN / "GREEN112.log")
    assert len(r) == 8
    assert "1 passed; 0 failed" in (RUN / "RUSTTEST112.log").read_text()
    f = md(
        "C05_IMPLEMENT.md",
        """Production opt-in flags D5/E5/R5 connected to original P2 native expansion. Exact delta pressure+residual+triple bitsets. D5 preserves F5 lexical cap4; E5 uncaps only the exact forcing family; R5 adds bounded full-key per-search proof memoization. Native RED before editing, release GREEN same request, eight serial roots x6 arms, D5/F5 and R5/E5 exact behavior on move/visits/physical NN/value/stop. Rust targeted test 768 random states x4 caps, exhaustive forcing parity and repeated key, real forced index collision, four concurrent cache callers, unsupported game guard. No default or frozen P2 mutation.""",
    )
    src = [
        ROOT / x
        for x in (
            "src/mcts/proof111.rs",
            "src/mcts/expand.rs",
            "src/mcts/meta.rs",
            "src/mcts/tt.rs",
            "src/mcts_server.rs",
            "scripts/p2/p2bench.py",
        )
    ]
    commit(
        "C05",
        "Implement exact delta and collision-safe cache, actual native GREEN",
        [f, *src],
    )
    p = read(D / "PLAN112.json")
    ex.freeze(
        "RUNFREEZE112.json",
        [
            D / "PLAN112.json",
            D / "experiment112.py",
            D / "delta112.py",
            D / "MUTATIONS112.json",
            ex.NEW,
            *src,
            *[Path(v["path"]) for v in p["panels"].values()],
            *[Path(v["path"]) for v in p["models"].values()],
        ],
    )
    ex.run("dev")
    rows = ex.summarize("dev")
    signals = {}
    for v in rows.values():
        if v["restarts"]:
            continue
        x = v["x"]
        z = (
            (v["score"] - 0.5)
            + 0.05 * (1 - v["ec_ratio"])
            + 0.05 * (1 - v["cpu_ratio"])
        )
        signals[x] = min(signals.get(x, z), z)
    credit(
        "112:dev:" + sha(D / "SUMMARY_DEV112.json"), signals, p["panels"]["dev"]["n"]
    )
    f = md(
        "C06_DEV.md",
        """Actual five paired direct comparisons on 12 fresh openings (120 games) with EXIT1. Compare D5 vs F5, E5 vs D5, R5 vs E5, R5 vs M5 and R5 vs F3. Actual legality, terminal result, physical NN receipt and proof/cache counts replayed; same binary, no future oracle. Separate score, calls and CPU estimates; experimental proposal weights only, not production selection. All raw records retained.""",
    )
    commit(
        "C06",
        "Execute native paired development panel and evidence-weight update",
        [f, D / "RUNFREEZE112.json", D / "SUMMARY_DEV112.json", D / "coding_mid112.py"],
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
    main()
