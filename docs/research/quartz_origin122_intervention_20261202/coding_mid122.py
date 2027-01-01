from checkpoint122 import *
import experiment122 as ex, panel122 as p, learn122 as learn


def main():
    assert (
        len(read(RUN / "GREEN_PANEL122.log")) == 6
        and "1 passed; 0 failed" in (RUN / "RUSTTEST_PANEL122.log").read_text()
    )
    for r in read(RUN / "GREEN_PANEL122.log"):
        b = [0] * 49
        for i, m in enumerate(r["opening"]["moves"]):
            b[m] = 1 if i % 2 == 0 else -1
        for a, z in r["arms"].items():
            p.features(z, b, 1, a)
        p.common(r, ex.FIXED)
    f = md(
        "C05.md",
        """Real native intervention macro implementation and fixed panel build, RED/GREEN 48 actual requests, independent exact proof path replay and R/F/D common first slice, resident NN prefix equality. Focused Rust mode mask and hash-draw test. Table placeholder only during fixed action panel, never evaluate learned modes until fit. No default change.""",
    )
    commit(
        "C05",
        "Implement fixed native treatment operators and verify actual prefix",
        [
            f,
            D / "implement122.py",
            D / "panel122.py",
            D / "learn122.py",
            D / "coding_mid122.py",
            ROOT / "src/mcts/adaptive117.rs",
            ROOT / "src/mcts/mod.rs",
            ROOT / "src/mcts/intervention122_table.rs",
            ROOT / "scripts/p2/p2bench.py",
        ],
    )
    s = p.run("causaldev", RUN / "mcts_demo122_panel", ex.FIXED)
    learn.run()
    m = read(D / "MODEL122.json")
    credit(
        "122:train:" + s["source_sha"],
        {a: s["means"][a]["U"] - s["means"]["S"]["U"] for a in "LRVFD"},
        48,
    )
    w = read(D / "MATHHARNESS122.json")
    w["seq122_proposal"]["train"] = s
    write(D / "MATHHARNESS122.json", w)
    e = os.environ.copy()
    e.update(
        CARGO_TARGET_DIR=str(ROOT.parent / "quartz_origin122_target_20261202"),
        CARGO_PROFILE_RELEASE_LTO="thin",
        CARGO_PROFILE_RELEASE_CODEGEN_UNITS="16",
        CARGO_BUILD_JOBS="4",
    )
    with (RUN / "BUILD122.log").open("w") as o:
        r = subprocess.run(
            ["cargo", "build", "--release", "--bin", "mcts_demo"],
            cwd=ROOT,
            env=e,
            stdout=o,
            stderr=subprocess.STDOUT,
        )
    assert r.returncode == 0, (RUN / "BUILD122.log").read_text()[-3000:]
    shutil.copy2(Path(e["CARGO_TARGET_DIR"]) / "release/mcts_demo", ex.NEW)
    with (RUN / "GREEN122.log").open("w") as o:
        r = subprocess.run(
            [str(ex.PY), str(D / "experiment122.py"), "smoke", str(ex.NEW), "learned"],
            cwd=ROOT,
            stdout=o,
            stderr=subprocess.STDOUT,
        )
    assert r.returncode == 0, (RUN / "GREEN122.log").read_text()[-3000:]
    for row in read(RUN / "GREEN122.log"):
        b = [0] * 49
        for i, mv in enumerate(row["opening"]["moves"]):
            b[mv] = 1 if i % 2 == 0 else -1
        for a, z in row["arms"].items():
            p.features(z, b, 1, a)
        p.common(row, ex.ARMS)
    f = md(
        "C06.md",
        """48 actual complete treatment training roots; full paired utilities, select EWM and Gibbs over120 policies using pre-treatment bins only. Immutable native table generated from fitted model, rebuild and actual learned smoke60 requests, E/G equal selected fixed macro receipt. Model and final binary frozen before independent test. Training credit only on actual fixed treatment differences; no test evidence consumed.""",
    )
    commit(
        "C06",
        "Train actual full-panel causal policies and build frozen native table",
        [
            f,
            D / "SUMMARY_CAUSALDEV122.json",
            D / "MODEL122.json",
            ROOT / "src/mcts/intervention122_table.rs",
        ],
    )
    print("DEV122", json.dumps(s), flush=True)


if __name__ == "__main__":
    main()
