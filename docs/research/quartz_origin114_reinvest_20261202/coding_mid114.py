from checkpoint114 import *
import experiment114 as ex


def main():
    r = read(RUN / "GREEN114.log")
    assert len(r) == 8
    assert "1 passed; 0 failed" in (RUN / "RUSTTEST114.log").read_text()
    f = md(
        "C05.md",
        """New native resident serial run_reinvest114, visible root forced action with original subtree selection, shared exact B5 backend, actual hard evaluator cap including root. V/Q/J/K/H flags and A1V no proof, final recommendation consumed by best_move, receipt for every iteration. Prior binary RED, new release GREEN actual eight roots x8 requests, exact root cert bypass, paid and visit bounds checked. Focused Rust endpoint, known value and forced visibility test passed. One mechanical edit collision on duplicate test anchor was repaired inside isolated worktree before build. Original selection wrapper passes None. No default controller changed.""",
    )
    src = [
        ROOT / x
        for x in (
            "src/mcts/reinvest114.rs",
            "src/mcts/meta.rs",
            "src/mcts/mod.rs",
            "src/mcts/select.rs",
            "src/mcts_server.rs",
            "scripts/p2/p2bench.py",
        )
    ]
    commit(
        "C05",
        "Implement resident hard-budget metacontroller, native GREEN and unit test",
        [f, *src, D / "implement114.py"],
    )
    p = read(D / "PLAN114.json")
    ex.freeze(
        "RUNFREEZE114.json",
        [
            D / "PLAN114.json",
            D / "experiment114.py",
            D / "reinvest114.py",
            D / "MUTATIONS114.json",
            ex.NEW,
            *src,
            *[Path(v["path"]) for v in p["panels"].values()],
            *[Path(v["path"]) for v in p["models"].values()],
        ],
    )
    ex.run("dev")
    rows = ex.summarize("dev")
    signals = {}
    for name, v in rows.items():
        if v["restarts"]:
            continue
        x = v["x"][0]
        if x not in ("V", "Q", "J", "K", "H"):
            continue
        z = (
            (v["score"] - 0.5)
            + 0.05 * (1 - v["ec_ratio"])
            + 0.05 * (1 - v["cpu_ratio"])
        )
        signals[x] = min(signals.get(x, z), z)
    credit(
        "114:dev:" + sha(D / "SUMMARY_DEV114.json"), signals, p["panels"]["dev"]["n"]
    )
    f = md(
        "C06.md",
        """Six fixed paired development contrasts, 12 fresh opening families, both colors, EXIT1. Actual physical NN rows and hard cap receipts rechecked. V/B64 compares new resource+solver readout to visit baseline; Q/V isolates recommendation; J/Q, K/Q, H/Q isolate allocation; K/J isolates price. Proposal credit records weakest direct comparison across each candidate's observed policy contrasts, not independent component proof; no tuning after data.""",
    )
    commit(
        "C06",
        "Run actual six paired development contrasts, credit current policy evidence",
        [f, D / "RUNFREEZE114.json", D / "SUMMARY_DEV114.json", D / "coding_mid114.py"],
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
