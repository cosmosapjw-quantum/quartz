from checkpoint116 import *
import experiment116 as ex, tail116 as tail


def c05():
    assert len(read(RUN / "GREEN116.log")) == 6
    assert "1 passed; 0 failed" in (RUN / "RUSTTEST116.log").read_text()
    f = md(
        "C05.md",
        """Implemented optional resident P/C/F/R/U and A with zero prefit weights; actual previous binary RED, new release GREEN 30 native requests on six depths, common prefix parity and R/U cost parity; focused native nonmyopic witness test pass. Native A uses only t16 snapshot and frozen coefficient table, no tail or future data. Same B5 backend and original lower selection. No default changed.""",
    )
    files = [
        ROOT / x
        for x in (
            "src/mcts/adaptive116.rs",
            "src/mcts/adaptive116_weights.rs",
            "src/mcts/reinvest114.rs",
            "src/mcts/mod.rs",
            "scripts/p2/p2bench.py",
        )
    ]
    commit(
        "C05",
        "Implement resident focus and independent readout/stop switches",
        [f, *files, D / "implement116.py", D / "tail116.py", D / "coding_mid116.py"],
    )


def c06():
    # Pre-fit control code committed before actual development outcomes.
    s = tail.run("causaldev")
    g = tail.fit()
    w = read(D / "MATHHARNESS116.json")
    w["seq116_proposal"]["dev_causal"] = s
    write(D / "MATHHARNESS116.json", w)
    credit(
        "116:dev:" + s["source_sha"],
        {
            "C": s["pairs"]["C__P"]["mean"],
            "F": s["pairs"]["F__P"]["mean"],
            "R": s["pairs"]["R__U"]["mean"],
        },
        36,
    )
    f = md(
        "C06.md",
        """Actual 36 development roots across six depths, P/C/F/R/U queries and common tail trajectories. Verify features and focus from snapshot independently, common prefixes and legal terminal/cost replay. Fit constant/resource/joint ridge only on development decision-bearing roots; freeze generated joint weights before any new test. No separate fit to final outcomes. Keep unique tails and two binary identities. Record proposal credit from new causal effects, not aliases.""",
    )
    commit(
        "C06",
        "Execute paired development roots and freeze causal utility weights",
        [
            f,
            D / "SUMMARY_CAUSALDEV116.json",
            D / "GATELOCK116.json",
            ROOT / "src/mcts/adaptive116_weights.rs",
        ],
    )
    print("DEV116", json.dumps(s), flush=True)
    print("GATE116", json.dumps(g), flush=True)


if __name__ == "__main__":
    c05()
    c06()
