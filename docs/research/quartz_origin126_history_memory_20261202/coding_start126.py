from checkpoint126 import *
import experiment126 as ex


def st(i, note, body, files=[]):
    f = md(f"C{i:02d}.md", body)
    commit(f"C{i:02d}", note, [f, *files])


assert git("log", "-1", "--format=%s").startswith("research(origin126 R10)")
ex.plan()
p = read(D / "PLAN126.json")
assert sum(x["n"] for x in p["panels"].values()) == 32
st(
    1,
    "Freeze fresh game families and exact physical-cost contrasts",
    """Dev8, independent arena12, transfer8, A1 supplementary4 families; same EXIT1 and prior two scratch evaluator identities. P2 baseline untouched. W/C reset, H/M/R/P history; X/A strong nonalias. Fixed cap128 and cold per-game side-specific memory. All actual logical requests and physical rows, no post-data tuning. H/W input treatment not semantic alias.""",
    [
        D / "PLAN126.json",
        D / "experiment126.py",
        *[Path(x["path"]) for x in p["panels"].values()],
    ],
)
st(
    2,
    "Map exact evaluator tensor and actual history path",
    """torch_inference_runtime.run_model_batch receives final float32 batch; hook on explicit per-model memo object, exact shape/dtype/full bytes; old default path unchanged. Rust handle_search_nn gomoku7 optional moves126 complete sequence, validated against board/turn, fail closed. Side.move optional state_meta forwards history; no change to default requests. Global fingerprint cache disabled. Scope actual CPU/eager/batch1.""",
)
st(
    3,
    "Specify receipt, bounded cache and independent replay",
    """Every actual logical row records compressed exact input bytes and full policy/value output bytes, hit/origin turn, colored masks. Independent replay of LRU including reset, prune, eviction; verify with forward hook and exact matched per-color game trajectories. Model state hash and version guard, per-side game reset, no cross-game reuse. Full history and reset encoder independently checked against actual root row. Logging cost included; separate same-root timing optional. Compare 208 actual games planned incl core/transfer/A1. No new training.""",
    [D / "red126.py"],
)
for a, msg in (
    ("hook", "missing exact memo126 inference hook"),
    ("old", "missing history126 rejection"),
):
    f = RUN / ("RED126_" + a + ".log")
    with f.open("w") as o:
        r = subprocess.run(
            [str(ex.PY), str(D / "red126.py"), a],
            cwd=ROOT,
            stdout=o,
            stderr=subprocess.STDOUT,
        )
    assert r.returncode != 0 and msg in f.read_text(), f.read_text()[-3000:]
st(
    4,
    "Observe both actual RED tests and freeze execution resources",
    """Actual eager forward hook misses reuse on old source; actual old Rust search accepts malformed move-history request because field ignored. Both observed expected failure. Dedicated worktree and target, CPU single-thread side; native subagents unavailable. No test outcomes inspected.""",
    [D / "coding_start126.py"],
)
