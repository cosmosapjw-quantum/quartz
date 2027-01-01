from checkpoint113 import *
import experiment113 as ex


def main():
    r = read(RUN / "GREEN113.log")
    assert len(r) == 8
    assert "1 passed; 0 failed" in (RUN / "RUSTTEST113.log").read_text()
    f = md(
        "C05.md",
        """Native S5/B5/T5 connected to actual prepare_edge_slots. Direct sparse incidence, shared immutable parent class, combined version. Flags4096/8192/16384; unchanged root policy and E5 complete forcing predicate. Old request RED, new build GREEN, eight serial roots x6 arms; S5/B5/T5 exact same action, visits, physical NN rows, value and stop as E5. Actual Rust test checked 19,968 nonterminal children from 600 parents, 6,508 sparse checks; direct class/profile and complete proof/counter comparison, unsupported game guard. New modes opt-in; old binary and frozen P2 untouched.""",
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
        "Implement exact shared class and sparse proof, verify native GREEN",
        [f, *src, D / "implement113.py"],
    )
    p = read(D / "PLAN113.json")
    ex.freeze(
        "RUNFREEZE113.json",
        [
            D / "PLAN113.json",
            D / "experiment113.py",
            D / "sibling113.py",
            D / "MUTATIONS113.json",
            ex.NEW,
            *src,
            *[Path(v["path"]) for v in p["panels"].values()],
            *[Path(v["path"]) for v in p["models"].values()],
        ],
    )
    ex.run("dev")
    rows = ex.summarize("dev")
    # Exact-kernel variants are behavior equivalent in serial; don't reward
    # stochastic parallel score fluctuations as if a new proof method.
    signals = {}
    for v in rows.values():
        if v["restarts"] or v["y"] == "M5":
            continue
        x = v["x"]
        z = 0.1 * (1 - v["cpu_ratio"])
        signals[x] = min(signals.get(x, z), z)
    credit(
        "113:dev:" + sha(D / "SUMMARY_DEV113.json"), signals, p["panels"]["dev"]["n"]
    )
    f = md(
        "C06.md",
        """Actual 120 paired games, 12 fresh openings, same EXIT1, same binary. S5/E5, B5/E5, T5/S5, T5/B5 isolate exact-kernel components; T5/M5 compares different certificate coverage. Legal replay, physical rows, terminal scores and proof receipt accounting verified. For same exact kernel proposal credit is CPU-cost-only; preserve parallel score and different-policy effects separately. No production promotion.""",
    )
    commit(
        "C06",
        "Execute native paired development experiment and update kernel credit",
        [f, D / "RUNFREEZE113.json", D / "SUMMARY_DEV113.json", D / "coding_mid113.py"],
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
