from checkpoint121 import *
import experiment121 as ex, tail121 as tail


def main():
    assert len(read(RUN / "GREEN121.log")) == 6
    assert "1 passed; 0 failed" in (RUN / "RUSTTEST121.log").read_text()
    for row in read(RUN / "GREEN121.log"):
        b = [0] * 49
        for i, m in enumerate(row["opening"]["moves"]):
            b[m] = 1 if i % 2 == 0 else -1
        for z in row["arms"].values():
            tail.features(z, b, 1)
    f = md(
        "C05.md",
        """Actual empirical C/H native action selection and exact request-local leaf cache K/H; frozen table from historical real A slices. Initial Rust float literal type error repaired and log preserved. Old binary RED, release GREEN36 actual requests, exact T/K and C/H logical parity, independent full scheduler and cache replay, focused Rust repeated-state test incl cached UNKNOWN. No production default change.""",
    )
    src = [
        ROOT / x
        for x in (
            "src/mcts/proof111.rs",
            "src/mcts/adaptive117.rs",
            "src/mcts/calibration121_table.rs",
            "scripts/p2/p2bench.py",
        )
    ]
    commit(
        "C05",
        "Integrate frozen certificate predictor and exact leaf memoization",
        [f, *src, D / "implement121.py", D / "tail121.py", D / "coding_mid121.py"],
    )
    s = tail.run("causaldev")
    w = read(D / "MATHHARNESS121.json")
    w["seq121_proposal"]["dev"] = s
    write(D / "MATHHARNESS121.json", w)
    credit("121:dev:" + s["source_sha"], {"C": s["pairs"]["C__T"]["mean"]}, 24)
    f = md(
        "C06.md",
        """Actual24 development roots, six policies, two fixed opponent tails. Exact cache parity T/K and C/H, all proof paths and probability/score replay, logical vs physical proof costs. No fitting or algorithm changes after data. Credit C vs T; no additional logical utility credit for cache aliases.""",
    )
    commit(
        "C06",
        "Execute actual development roots with frozen model and cache controls",
        [f, D / "SUMMARY_CAUSALDEV121.json"],
    )
    print("DEV121", json.dumps(s), flush=True)


if __name__ == "__main__":
    main()
