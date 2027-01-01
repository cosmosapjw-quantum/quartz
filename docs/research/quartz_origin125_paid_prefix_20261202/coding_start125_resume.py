from checkpoint125 import *
import experiment125 as ex, behavior125 as beh


def st(i, note, body, files=[]):
    f = md(f"C{i:02d}.md", body)
    commit(f"C{i:02d}", note, [f, *files])


log = RUN / "RED125.log"
with log.open("w") as o:
    r = subprocess.run(
        [str(ex.PY), str(D / "experiment125.py"), "smoke", "old"],
        cwd=ROOT,
        stdout=o,
        stderr=subprocess.STDOUT,
    )
assert r.returncode != 0 and "missing paid-prefix125 receipt" in log.read_text(), (
    log.read_text()[-3000:]
)
for s in ("behavdev", "behavtest"):
    beh.gen(s)
res = beh.extract()
print("REACHED125", json.dumps(res), flush=True)
st(
    4,
    "Observe native RED and collect actual reached baseline",
    """Old real binary lacks modes35..37 policy receipt semantics. First RED stopped at visit ceiling; reordered audit to identify missing mode receipt, original failure retained. Actual64 baseline W/X paired games, one selected root per family fixed before alternatives. Two workers, dedicated release target. No native agents. No test outcomes inspected.""",
    [
        D / "REACH125.json",
        *[Path(x["path"]) for x in res.values()],
        D / "coding_start125.py",
        D / "coding_start125_resume.py",
        D / "experiment125.py",
    ],
)
