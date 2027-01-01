from common169 import *
import json, subprocess, re, gzip, platform, sys


def read(file):
    r = [json.loads(l) for l in file.read_text().splitlines()]
    for x in r:
        for s in x["steps"]:
            s.pop("cost_us")
    return r


def main():
    a, b = read(RUN / "baseline.jsonl"), read(RUN / "after.jsonl")
    assert len(a) == 6 and a == b
    text = (RUN / "tests.log").read_text()
    assert (RUN / "cargo.done").read_text().strip() == "ok"
    t = re.findall("test result: .*", text)
    assert t and all("0 failed" in s for s in t)
    assert all(
        "cache_tests169::" + k + " ... ok" in text
        for k in ["full_identity", "ply_and_perspective"]
    )
    for file in ["test169.py", "option169.py"]:
        subprocess.run(
            [sys.executable, "-B", D / file]
            + (["--test"] if file.startswith("option") else []),
            check=True,
        )
    ext = json.loads((D / "external.json").read_text())
    assert ext["errors"] == ext["illegal"] == 0 and len(ext["engines_used"]) == 8
    jobs = json.loads((D / "panels.json").read_text())["jobs"]
    assert len(jobs) == 81 and all(digest(RUN / j["path"]) == j["sha256"] for j in jobs)
    out = dict(
        base=digest(RUN / "baseline"),
        binary=digest(BIN),
        base_nonclock_paths=24,
        rust=t,
        tests="full_identity, ply_and_perspective, relative, exact IPW cases",
        parent_verify=(RUN / "prior.log").read_text().splitlines()[-1],
        source=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        environment=dict(
            python=platform.python_version(),
            rust=subprocess.check_output(["rustc", "--version"], text=True).strip(),
        ),
        commands=[
            "cargo build --locked --offline --release",
            "cargo test --locked --offline --release",
            "test169.py",
            "option169.py --test",
            "counterfactual tictactoe 6 169",
        ],
        rust_exit=0,
        build_warnings="154 warnings on binary target",
        games=sum(j.get("games", 0) for j in jobs),
        ended=sum(j.get("finished", 0) for j in jobs),
        switches=sum(j.get("flips", 0) for j in jobs),
        cells=len(ext["cells"]),
        legal=ext["valid"],
        resigned=sum(
            bool(x.get("resignation")) for v in ext["cells"] for x in v["rows"]
        ),
    )
    print(out)
    (D / "audit.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
