from a1pilot142 import *

# Fixed first listed candidate, no refitting after failure to select. X1 only.
model = "X1"
g = P["a1_gates"][0]
o = read(D / "A1OPEN142.json")["splits"]["arena"]
out = []
for x, y in (("A1", "A1"), ("C3LI", "C3LI")):
    sides = {"X": Side(x + "@64", model, g), "Y": Side(y + "@64", model)}
    try:
        for op in o:
            for xb in (True, False):
                score, moves = pb.play(sides, op, xb)
                agg = {}
                for a in ("X", "Y"):
                    ms = [r for r in moves if r["side"] == a]
                    agg[a] = dict(
                        moves=len(ms),
                        rows=sum(r["rows"] for r in ms),
                        ec=sum(r["ec"] for r in ms),
                        wall_ms=sum(r["wall_ms"] for r in ms),
                        cpu_ms=sum(r["srv_cpu_ms"] + r["py_cpu_ms"] for r in ms),
                        halts=sum(
                            bool(
                                (r.get("meta") or {})
                                .get("origin142", {})
                                .get("halt", False)
                            )
                            for r in ms
                        ),
                    )
                out.append(
                    dict(
                        model=model,
                        comparison=("V:A1" if x == "A1" else "VC:C3LI"),
                        gate=g,
                        opening=op,
                        x_black=xb,
                        x_score=score,
                        agg=agg,
                        moves=moves,
                        manifest={a: v.manifest_hash for a, v in sides.items()},
                    )
                )
    finally:
        for v in sides.values():
            v.close()
    print("A1 DIAG", x, y, len(out), flush=True)
write(
    RUN / "a1_diagnostic_X1.json",
    dict(
        rows=out,
        scope="fixed first gate after selection failure; diagnostic only; reused arena openings; no P2 or strength credit",
    ),
)
