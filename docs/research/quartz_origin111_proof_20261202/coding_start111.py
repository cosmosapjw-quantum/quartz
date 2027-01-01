from checkpoint111 import *
import experiment111 as ex


def main():
    p = read(D / "PLAN111.json")
    assert (
        len(
            {
                o["opening_id"]
                for x in p["panels"].values()
                for o in read(x["path"])["openings"]
            }
        )
        == 34
    )
    f = md(
        "C01_BASELINE.md",
        """Frozen C3LI P2 reference; same actual NNSearchClient/Rust search_nn, EXIT1 SHA and visit64, CPU physical rows, no cache. Fresh 12 development/16 prospective/6 historical evaluator101 diagnostic opening families; both colors; no P2 confirmatory claim. All comparisons directly against same solver-backed engine or nested operator ablations. Previous P2 independent training generality unchanged.""",
    )
    commit(
        "C01",
        "Freeze new disjoint paired panels, actual CPU baseline and comparator arms",
        [
            f,
            D / "PLAN111.json",
            D / "OPEN_DEV111.json",
            D / "OPEN_ARENA111.json",
            D / "OPEN_TRANSFER111.json",
        ],
    )
    f = md(
        "C02_MAP.md",
        """Native sources: src/mcts/expand.rs prepare_edge_slots currently calls meta::decided_value when tt.decided_leaf; proven value stored in TtLookup then normal terminal backup. MctsEngine::new config sets TT policy before materialization. New graph module only for Gomoku size7 win_len4, flags32/64/128/256 combined with INTERNAL and identical C3L root actions; other games fallback original. TT counters aggregate new proof work; meta_search_json exports them. Python p2bench ARM_BASES direct existing runtime. Old root certificate and lock unchanged.""",
    )
    commit(
        "C02",
        "Map proof actions to existing production expansion and physical telemetry",
        [f],
    )
    f = md(
        "C03_DESIGN.md",
        """Graph bitsets and 88 fixed windows, bounded arrays, no additional heap within graph kernel. F2 immediate and double threat, F3 adds fork, F5 and M5 loss4 forced-block plus cap4 continuation probes. M5 scores eligible exact proof branches, excludes score0 and sorts remainder, F5 lexical, same evaluator backend. Measure states/profiles/candidates/screened/probes/positive/negative. Exact F2 serial parity, targeted Rust randomized and independent small-game reference, direct head-to-head whole games. No extrapolation to Renju or capture games.""",
    )
    commit("C03", "Specify exact signs, fixed caps and computation receipts", [f])
    log = RUN / "RED111.log"
    with log.open("w") as o:
        r = subprocess.run(
            [str(ex.PY), str(D / "experiment111.py"), "smoke", "old"],
            cwd=ROOT,
            stdout=o,
            stderr=subprocess.STDOUT,
        )
    assert r.returncode != 0 and "missing proof111 receipt" in log.read_text(), (
        log.read_text()[-2000:]
    )
    f = md(
        "C04_RED.md",
        """Before editing Rust, old M1 binary run through actual A1-derived client with new flag: expected failure missing proof111 receipt. Preserve exact same smoke for green. Budget 2 parallel worker processes, existing CPU venv, no dependency install or training. Explicit fresh dev/arena/transfer panel freeze; no unrelated process changes.""",
    )
    commit(
        "C04",
        "Observe RED at actual native request boundary before implementation",
        [f, D / "experiment111.py", D / "coding_start111.py"],
    )


if __name__ == "__main__":
    main()
