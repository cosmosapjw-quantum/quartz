from external142 import *

prev = ROOT / "docs/research/quartz_origin141_evaluator_metacontrol_20261203"
old = read(prev / "EXTERNAL141.json")
bad = next(z for z in old["references"] if z["lane"] == "hex5" and z["status"] != "OK")
g = pyspiel.load_game("hex(board_size=5,swap=False)")
s = replay(g, bad["history"])
r = dict(lane="hex5", history=bad["history"], legal=list(s.legal_actions()))
try:
    z = mohex(r)
except (
    AssertionError,
    RuntimeError,
    OSError,
    subprocess.TimeoutExpired,
    ValueError,
) as e:
    z = dict(status="FAILED", error=repr(e)[:2000])
# Renju: check prior native legal set and candidate occupancy from exact historical receipt.
prev_run = ROOT.parent / "quartz_origin141_evaluator_metacontrol_run_20261203"
rr = next(
    x
    for x in read(prev / "RAPFI_EXTERNAL141.json")["rows"]
    if x["status"] == "RULE_MISMATCH"
)
q = next(
    x
    for x in map(json.loads, (prev_run / "test_gomoku15_renju.jsonl").open())
    if x["family"] == rr["family"]
)
assert rr["history"] == q["history"]
a = rr["flat_action"]
assert a not in q["legal"] and a not in q["history"]
# Local geometric counts, not full recursive Renju legality theorem.
b = {k: 1 if i % 2 == 0 else -1 for i, k in enumerate(q["history"])}
side = 1 if len(q["history"]) % 2 == 0 else -1
y, x = divmod(a, 15)
lines = []
for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
    line = []
    for j in range(-5, 6):
        X = x + j * dx
        Y = y + j * dy
        line.append(
            None
            if not (0 <= X < 15 and 0 <= Y < 15)
            else side
            if j == 0
            else b.get(Y * 15 + X, 0)
        )
    lines.append(dict(direction=[dx, dy], line=line))
write(
    D / "EXTERNAL_RECHECK142.json",
    dict(
        mohex=dict(history=bad["history"], prior_status=bad["status"], recheck=z),
        renju=dict(
            history=q["history"],
            action=a,
            side=side,
            empty=True,
            native_legal=False,
            local_lines=lines,
            scope="prior mismatch localized to rule interpretation, not occupancy/coordinate collision; not independent Renju adjudication",
        ),
        scope="bounded diagnostic; no forced external moves",
    ),
)
print("RECHECK", z.get("status"), "renju", lines, flush=True)
