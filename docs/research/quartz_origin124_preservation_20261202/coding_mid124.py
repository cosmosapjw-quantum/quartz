from checkpoint124 import *
import experiment124 as ex, panel124 as p


def main():
    assert len(read(RUN / "GREEN124.log")) == 6
    for f in ("RUSTTEST124.log", "RUSTTEST_READOUT124.log"):
        assert "1 passed; 0 failed" in (RUN / f).read_text(), f
    for r in read(RUN / "GREEN124.log"):
        b = [0] * 49
        for i, m in enumerate(r["opening"]["moves"]):
            b[m] = 1 if i % 2 == 0 else -1
        for a, z in r["arms"].items():
            p.features(z, b, 1, a)
        p.common(r)
    f = md(
        "C05.md",
        """Actual native W/K/I implementation, release RED/GREEN30 requests, focused Rust512 comparisons of incremental/exact paths plus readout tie and early-win test. Independent actual path and recurrence counter replay. W same complete proof trace, K same exact result, I same readout. No new fit, no default change.""",
    )
    commit(
        "C05",
        "Implement incremental proof table and certified omission",
        [
            f,
            D / "implement124.py",
            D / "native124.rs",
            D / "panel124.py",
            D / "coding_mid124.py",
            ROOT / "src/mcts/adaptive117.rs",
            ROOT / "src/mcts/proof111.rs",
            ROOT / "scripts/p2/p2bench.py",
        ],
    )
    wit = p.witness()
    write(D / "WITNESS_SUMMARY124.json", wit)
    s = p.run("causaldev", ex.NEW)
    # New work-reduction credit only, not an independent strength claim.
    m = s["means"]
    signal = {
        a: 0.05 * (1 - m[a]["work_table_nodes"] / m[b]["work_table_nodes"])
        if m[b]["work_table_nodes"]
        else 0.0
        for a, b in (("W", "T"), ("K", "W"), ("I", "K"))
    }
    credit("124:dev:" + s["source_sha"], signal, 24)
    w = read(D / "MATHHARNESS124.json")
    w["seq124_proposal"]["dev"] = s
    write(D / "MATHHARNESS124.json", w)
    f = md(
        "C06.md",
        """24 actual development reached states, five policies with identical NN prefix, independent proof paths and guard/counter replay, actual T/T and T/X continuations with all own costs. Former negative-advantage witness separately replayed. No fit or source mutation after outcomes. Work-table credit from matched actual counters only.""",
    )
    commit(
        "C06",
        "Measure actual development and preserve rare-loss witness",
        [f, D / "SUMMARY_CAUSALDEV124.json", D / "WITNESS_SUMMARY124.json"],
    )
    print("DEV124", json.dumps(s), flush=True)


if __name__ == "__main__":
    main()
