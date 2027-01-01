from checkpoint115 import *
import experiment115 as ex


def main():
    assert len(read(RUN / "GREEN115.log")) == 8
    assert "1 passed; 0 failed" in (RUN / "RUSTTEST115.log").read_text()
    f = md(
        "C05.md",
        """Native opt-in causal115 policy marker, fixed versus NN cap, raw versus exact readout+early stop, known loss exclusion with viable visible alternative. Original selection wrappers pass false; original 114 mode default unchanged. Exact same B5 proof backend and resident MCTS. Old native RED, new 56 actual request GREEN, prefix transition equality for unpruned contrasts, resource and proof receipts, focused Rust ties/known-value test pass. No default promotion.""",
    )
    src = [
        ROOT / x
        for x in (
            "src/mcts/causal115.rs",
            "src/mcts/reinvest114.rs",
            "src/mcts/mod.rs",
            "src/mcts/select.rs",
            "scripts/p2/p2bench.py",
        )
    ]
    commit(
        "C05",
        "Integrate native factorial and proof-aware root loss exclusion",
        [f, *src, D / "implement115.py"],
    )
    p = read(D / "PLAN115.json")
    ex.freeze(
        "RUNFREEZE115.json",
        [
            D / "PLAN115.json",
            D / "experiment115.py",
            D / "causal115.py",
            D / "MUTATIONS115.json",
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
        z = (
            (v["score"] - 0.5)
            + 0.05 * (1 - v["ec_ratio"])
            + 0.05 * (1 - v["cpu_ratio"])
        )
        signals[v["x"]] = min(signals.get(v["x"], z), z)
    credit("115:dev:" + sha(D / "SUMMARY_DEV115.json"), signals, 12)
    f = md(
        "C06.md",
        """Actual six contrasts on 12 development opening families, 144 games, serial EXIT1. Separate exact readout/stop factor, budget factor and prune nested factor. Root NN and visit caps, per-arm backup/cost replay, legal play and outcome audited. Proposal credit weakest observed direct comparison per candidate, not factorial component identification. No fit to arena outcomes.""",
    )
    commit(
        "C06",
        "Execute actual development factorial and evidence-weighted candidate credit",
        [f, D / "RUNFREEZE115.json", D / "SUMMARY_DEV115.json", D / "coding_mid115.py"],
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
