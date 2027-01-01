from checkpoint118 import *
import experiment118 as ex, tail118 as tail


def main():
    assert len(read(RUN / "GREEN118.log")) == 6
    assert "1 passed; 0 failed" in (RUN / "RUSTTEST118.log").read_text()
    f = md(
        "C05.md",
        """Implemented goal-directed exact proof with shared classes, singleton forced reply, no repeated oracle query on known-unknown children, targeted V/R/X in actual existing adaptive117 computation action. Prior binary RED, new release GREEN 30 real requests, focused Rust goal/cap check; all policies same 16-visit NN prefix. Existing B/P and root readout unchanged, no default promotion.""",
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
        "Integrate native polarity-targeted local proof and existing overlay",
        [f, *src, D / "implement118.py", D / "tail118.py", D / "coding_mid118.py"],
    )
    s = tail.run("causaldev")
    w = read(D / "MATHHARNESS118.json")
    w["seq118_proposal"]["dev"] = s
    write(D / "MATHHARNESS118.json", w)
    credit(
        "118:dev:" + s["source_sha"],
        {a: s["pairs"][a + "__B"]["mean"] for a in "VRX"},
        24,
    )
    f = md(
        "C06.md",
        """Actual 24 development roots, five computation policies, two fixed opponent tails, independent goal proof result and work checks, same root NN prefix. Strict turn parity and board count checks; no new model fit or outcome-based policy changes. Record actual utility and proof-work evidence, keep invalid historical records excluded.""",
    )
    commit(
        "C06",
        "Execute valid development proof-polarity interventions",
        [f, D / "SUMMARY_CAUSALDEV118.json"],
    )
    print("DEV118", json.dumps(s), flush=True)


if __name__ == "__main__":
    main()
