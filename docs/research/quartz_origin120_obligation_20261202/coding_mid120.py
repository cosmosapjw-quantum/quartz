from checkpoint120 import *
import experiment120 as ex, tail120 as tail


def main():
    assert len(read(RUN / "GREEN120.log")) == 6
    assert "1 passed; 0 failed" in (RUN / "RUSTTEST120.log").read_text()
    for row in read(RUN / "GREEN120.log"):
        b = [0] * 49
        for i, m in enumerate(row["opening"]["moves"]):
            b[m] = 1 if i % 2 == 0 else -1
        for z in row["arms"].values():
            tail.features(z, b, 1)
    f = md(
        "C05.md",
        """Implemented true min/sum proof obligation selection on retained exact frontier, N/T/A native actions, independent slice/work/path and score replay. Old binary RED, release GREEN 36 actual requests, identical NN prefix, focused Rust 256 random board split/resume and sign-path checks; draw neither target. Same B5 and exact readout, no default change.""",
    )
    src = [
        ROOT / x
        for x in (
            "src/mcts/proof111.rs",
            "src/mcts/adaptive117.rs",
            "scripts/p2/p2bench.py",
        )
    ]
    commit(
        "C05",
        "Integrate actual proof-work selection and decision-priced native controller",
        [
            f,
            *src,
            D / "native120.rs",
            D / "implement120.py",
            D / "tail120.py",
            D / "coding_mid120.py",
        ],
    )
    s = tail.run("causaldev")
    w = read(D / "MATHHARNESS120.json")
    w["seq120_proposal"]["dev"] = s
    write(D / "MATHHARNESS120.json", w)
    credit(
        "120:dev:" + s["source_sha"],
        {
            "N": s["pairs"]["N__G"]["mean"],
            "T": s["pairs"]["T__N"]["mean"],
            "A": s["pairs"]["A__J"]["mean"],
        },
        24,
    )
    f = md(
        "C06.md",
        """Actual 24 development roots, six policies, two actual tail opponents and strict alternating play, identical NN prefix, independent work and goal-path replay. Conditional utility and actual costs, no fit or policy modification after outcomes. Proposal credit from unique root comparisons, not old data.""",
    )
    commit(
        "C06",
        "Execute actual development proof-obligation interventions",
        [f, D / "SUMMARY_CAUSALDEV120.json"],
    )
    print("DEV120", json.dumps(s), flush=True)


if __name__ == "__main__":
    main()
