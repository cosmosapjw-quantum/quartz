"""Join three exact metric audits without treating numerical repetitions as new data."""

from pathlib import Path
from statistics import mean
import json

from . import joint_heads as h, joint_heads_audit as a, joint_heads_repeat as rp
from .dev_replay import digest, DEV, require


def leave_out(rows):
    groups = {
        k: rows["CC"]["by_family"][k] - v for k, v in rows["OO"]["by_family"].items()
    }
    require(len(groups) == 4, "family support")
    return {k: mean(x for family, x in groups.items() if family != k) for k in groups}


def main():
    reports = {k: a.audit(h.ROOT / k) for k in ("fit", "repeat1", "repeat2")}
    checks = rp.compare()
    require(checks == json.loads((h.ROOT / "compare.json").read_text()), "comparison")
    require(checks["inputs"] == [v["raw"] for v in reports.values()], "data")
    values = {}
    for k, r in reports.items():
        require(r["changes"] == reports["fit"]["changes"], "changed rows")
        values[k] = dict(omit=leave_out(r["summary"]), stats=r)
    return dict(
        **DEV,
        source=digest(Path(__file__)),
        runs=values,
        repeat=digest(h.ROOT / "compare.json"),
    )


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
