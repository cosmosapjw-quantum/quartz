import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from outcomes151 import *


def row(i, w, adm="validated", component="opening0"):
    return Outcome(
        str(i),
        "Go",
        "go9_cn",
        "LC151-vs-B",
        component,
        adm,
        "terminal" if adm == "validated" else adm,
        w,
    )


a = [row(1, 1), row(2, -1), row(3, None, "unresolved"), row(4, None, "alias")]
r = tally(a)
assert (r["W"], r["L"], r["unresolved"], r["aliases_excluded"]) == (1, 1, 1, 1)
assert r["finite_panel_score_bounds"] == [1 / 3, 2 / 3]
assert r["component_count"] == 1
assert tally(a + [a[0]]) == r
try:
    tally([row(1, 1), row(1, -1)])
    raise AssertionError("conflict missed")
except ValueError:
    pass
try:
    tally([row(1, 1, "unresolved")])
    raise AssertionError("inadmissible label admitted")
except ValueError:
    pass
p = tally([row(5, 1), row(6, 1)])
s = proposal_signal(p)
assert 0 < s["score"] < 0.5 and proposal_signal(p, s["new_components"])["score"] == 0
assert proposal_signal(r)["score"] == 0
assert tally([row(7, None, "unresolved")])["completed_score"] is None
try:
    positive_finite_cost(float("nan"), "cpu")
    raise AssertionError("NaN accepted")
except ValueError:
    pass
out = {
    "status": "implementation_verified",
    "checks": [
        "censor-identification bounds",
        "alias exclusion",
        "duplicate idempotence",
        "conflicting duplicate rejection",
        "unresolved label rejection",
        "semantic evidence dedup",
        "ambiguous panel neutral priority",
        "no terminal denominator",
        "nonfinite cost rejection",
    ],
    "finite_panel_example": {k: v for k, v in r.items() if k != "components"},
}
Path(__file__).with_name("OUTCOME_ACCOUNTING_TEST151.json").write_text(
    json.dumps(out, indent=2) + "\n"
)
print(json.dumps(out))
