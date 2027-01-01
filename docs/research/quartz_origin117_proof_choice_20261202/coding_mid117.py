from checkpoint117 import *
import experiment117 as ex, tail117 as tail


def main():
    assert len(read(RUN / "GREEN117.log")) == 6
    assert "2 passed; 0 failed" in (RUN / "RUSTTEST117.log").read_text()
    f = md(
        "C05.md",
        """Native bounded local proof, proof overlay, F action mask and A decision in actual resident path. Old actual RED, new release GREEN 24 requests, same prefix and proof-only NN cost, 2 targeted Rust tests (mask and proof bounds). Pre-fit A STOP, old defaults unchanged. No TT mutation. Candidate proof result independently recomputed in Python for actual roots.""",
    )
    src = [
        ROOT / x
        for x in (
            "src/mcts/adaptive117.rs",
            "src/mcts/adaptive117_weights.rs",
            "src/mcts/proof111.rs",
            "src/mcts/reinvest114.rs",
            "src/mcts/mod.rs",
            "scripts/p2/p2bench.py",
        )
    ]
    commit(
        "C05",
        "Implement masked native proof versus NN computation",
        [f, *src, D / "implement117.py", D / "tail117.py", D / "coding_mid117.py"],
    )
    s = tail.run("causaldev")
    g = tail.fit()
    w = read(D / "MATHHARNESS117.json")
    w["seq117_proposal"]["development"] = s
    write(D / "MATHHARNESS117.json", w)
    credit(
        "117:dev:" + s["source_sha"],
        {
            "C": s["pairs"]["C__P"]["mean"],
            "F": s["pairs"]["F__C"]["mean"],
            "B": s["pairs"]["B__P"]["mean"],
        },
        24,
    )
    f = md(
        "C06.md",
        """24 actual dev roots, four policies, two fixed opponent tails, all exact proof results and queries independently recomputed. Fit per-action ridge only on feasible states, average opponent utilities per root, freeze coefficients and code before prospective test. Root proof cost separate, no test-derived tuning.""",
    )
    commit(
        "C06",
        "Execute actual development and freeze feasible utility model",
        [
            f,
            D / "SUMMARY_CAUSALDEV117.json",
            D / "GATELOCK117.json",
            ROOT / "src/mcts/adaptive117_weights.rs",
        ],
    )
    print("DEV117", json.dumps(s), flush=True)
    print("GATE117", json.dumps(g), flush=True)


if __name__ == "__main__":
    main()
