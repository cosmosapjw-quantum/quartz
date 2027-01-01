from checkpoint123 import *
import experiment123 as ex, panel123 as p, learn123 as learn


def main():
    assert (
        len(read(RUN / "GREEN_PANEL123.log")) == 6
        and "1 passed; 0 failed" in (RUN / "RUSTTEST_PANEL123.log").read_text()
    )
    for r in read(RUN / "GREEN_PANEL123.log"):
        b = [0] * 49
        for i, m in enumerate(r["opening"]["moves"]):
            b[m] = 1 if i % 2 == 0 else -1
        for a, z in r["arms"].items():
            p.features(z, b, 1, a)
        p.common(r, ex.FIXED)
    f = md(
        "C05.md",
        """Real resident two-stage implementation and fixed panel build, RED/GREEN 54 actual requests; independent proof path replay, common first slice R/F/D and V/U/J. Rust mask/state test. New learned table placeholder only during fixed data, no default change.""",
    )
    commit(
        "C05",
        "Implement retained two-stage computation and actual prefix replay",
        [
            f,
            D / "implement123.py",
            D / "panel123.py",
            D / "learn123.py",
            D / "coding_mid123.py",
            ROOT / "src/mcts/adaptive117.rs",
            ROOT / "src/mcts/dynamic123_table.rs",
            ROOT / "scripts/p2/p2bench.py",
        ],
    )
    s = p.run("causaldev", RUN / "mcts_demo123_panel", ex.FIXED)
    learn.run()
    credit(
        "123:train:" + s["source_sha"],
        {a: s["pairs"][a + "__T"]["mean"] for a in "SRVFD UJ".replace(" ", "")},
        48,
    )
    w = read(D / "MATHHARNESS123.json")
    w["seq123_proposal"]["train"] = s
    write(D / "MATHHARNESS123.json", w)
    e = os.environ.copy()
    e.update(
        CARGO_TARGET_DIR=str(ROOT.parent / "quartz_origin123_target_20261202"),
        CARGO_PROFILE_RELEASE_LTO="thin",
        CARGO_PROFILE_RELEASE_CODEGEN_UNITS="16",
        CARGO_BUILD_JOBS="4",
    )
    with (RUN / "BUILD123.log").open("w") as o:
        r = subprocess.run(
            ["cargo", "build", "--release", "--bin", "mcts_demo"],
            cwd=ROOT,
            env=e,
            stdout=o,
            stderr=subprocess.STDOUT,
        )
    assert r.returncode == 0, (RUN / "BUILD123.log").read_text()[-3000:]
    shutil.copy2(Path(e["CARGO_TARGET_DIR"]) / "release/mcts_demo", ex.NEW)
    with (RUN / "GREEN123.log").open("w") as o:
        r = subprocess.run(
            [str(ex.PY), str(D / "experiment123.py"), "smoke", str(ex.NEW), "learned"],
            cwd=ROOT,
            stdout=o,
            stderr=subprocess.STDOUT,
        )
    assert r.returncode == 0, (RUN / "GREEN123.log").read_text()[-3000:]
    for row in read(RUN / "GREEN123.log"):
        b = [0] * 49
        for i, m in enumerate(row["opening"]["moves"]):
            b[m] = 1 if i % 2 == 0 else -1
        for a, z in row["arms"].items():
            p.features(z, b, 1, a)
        p.common(row, ex.ARMS)
    f = md(
        "C06.md",
        """48 reached training roots, all9 fixed actions, actual T/T and T/X continuations; baseline T/X suffix parity. Fit second table on24 and first table on other24, generate immutable native table, release rebuild, actual78-request learned smoke with fixed-path parity. Freeze before independent alternative labels. Training credit only fixed direct contrasts vs T.""",
    )
    commit(
        "C06",
        "Fit disjoint-stage causal controller and freeze native model",
        [
            f,
            D / "SUMMARY_CAUSALDEV123.json",
            D / "MODEL123.json",
            ROOT / "src/mcts/dynamic123_table.rs",
        ],
    )
    print("DEV123", json.dumps(s), flush=True)


if __name__ == "__main__":
    main()
