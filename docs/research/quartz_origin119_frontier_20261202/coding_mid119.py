from checkpoint119 import *
import experiment119 as ex, tail119 as tail


def main():
    assert len(read(RUN / "GREEN119.log")) == 6
    assert "1 passed; 0 failed" in (RUN / "RUSTTEST119.log").read_text()
    # Independent Python frontier and scheduler replay of actual native smoke.
    for row in read(RUN / "GREEN119.log"):
        b = [0] * 49
        for i, m in enumerate(row["opening"]["moves"]):
            b[m] = 1 if i % 2 == 0 else -1
        for z in row["arms"].values():
            tail.features(z, b, 1)
    f = md(
        "C05.md",
        """Implemented actual retained path-node frontier, interval negamax update and budget slices, same depth/order G/D and incumbent-directed J, opt-in flags on resident controller. Prior native RED, release GREEN 30 requests, exact common NN prefix, independent Python scheduler/interval replay, focused Rust fixed-goal split identity and cross-goal monotonicity test. Old P/X paths unchanged, no default promotion.""",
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
        "Integrate retained frontier and incumbent-directed proof allocation",
        [
            f,
            *src,
            D / "native119.rs",
            D / "implement119.py",
            D / "tail119.py",
            D / "coding_mid119.py",
        ],
    )
    s = tail.run("causaldev")
    w = read(D / "MATHHARNESS119.json")
    w["seq119_proposal"]["dev"] = s
    write(D / "MATHHARNESS119.json", w)
    credit(
        "119:dev:" + s["source_sha"],
        {
            "G": s["pairs"]["G__X"]["mean"],
            "D": s["pairs"]["D__G"]["mean"],
            "J": s["pairs"]["J__D"]["mean"],
        },
        24,
    )
    f = md(
        "C06.md",
        """Actual 24 development roots and 5 fixed policies, two fixed opponent tails, strict alternating play, same NN prefix and independent exact proof/interval/ordered scheduler replay. G/D same kernel and per-branch cap; J shared cap. No fit or change after data. Proposal credit from fresh direct paired utility, not prior evidence.""",
    )
    commit(
        "C06",
        "Execute valid development frontier interventions",
        [f, D / "SUMMARY_CAUSALDEV119.json"],
    )
    print("DEV119", json.dumps(s), flush=True)


if __name__ == "__main__":
    main()
