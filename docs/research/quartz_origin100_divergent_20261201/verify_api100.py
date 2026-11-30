"""Versioned verifier for the Rapfi resident100 scalar/cell API.

The frozen verify100 scalar core is unchanged. This sidecar validates request
options and receipt echoes, then delegates using a copied effective scalar
request. It verifies successful API receipts, not native error responses.
"""
from copy import deepcopy
import math
import verify100 as scalar_core


def _delta(value):
    assert type(value) in (int, float) and math.isfinite(value)
    assert 0 <= value <= 1
    return value


def _options(q):
    assert q["cmd"] == "research_rapfi_k48"
    assert q["cap"] == 64 and q["lock"] is True
    assert q.get("budget88") is True and q.get("horizons") is None
    assert not any(q.get(k) for k in (
        "trace", "post93", "probe94", "target98_direct", "pre_gate84"
    ))
    assert q.get("target98") is None and q.get("target99") is None
    z = q["resident100"]
    assert isinstance(z, dict)
    assert set(z) <= {"delta", "guard", "audit", "mask", "cell_deltas"}
    delta = _delta(z["delta"])
    guard, audit, mask = z["guard"], z.get("audit", False), z.get("mask", 15)
    assert type(guard) is bool and type(audit) is bool
    assert type(mask) is int and 0 <= mask <= 15
    cells = z.get("cell_deltas")
    if cells is not None:
        assert isinstance(cells, list) and len(cells) == 4
        for d in cells:
            _delta(d)
    return delta, guard, audit, mask, cells


def verify_rap(a, q):
    """Verify one successful Rapfi response without modifying either input."""
    delta, guard, audit, mask, cells = _options(q)
    assert isinstance(a, dict) and "error" not in a
    z = a.get("resident100")
    if z is None:
        # Native cold/partial proof gates return before evaluating the root.
        assert a["NN_calls"] == a["visits"] == 0
        assert a.get("physical_nn", 0) == 0 and a["result"] is None
        scalar_core.verify_rap(a, q)
        return

    assert isinstance(z, dict)
    cell = z["cell"]
    assert type(cell) is int and 0 <= cell < 4
    assert type(z["mask"]) is int and z["mask"] == mask
    assert type(z["guard"]) is bool and z["guard"] == guard
    assert type(z["audit"]) is bool and z["audit"] == audit
    effective = delta if cells is None else cells[cell]
    assert _delta(z["delta"]) == effective
    assert z["played"] == a["best"]
    root = a["result"]
    # Reconstruct the native four-cell index from already returned root data.
    distance = scalar_core.old.safe.e.reach(root)
    expected_cell = int(root["candidates"][0][0] != z["incumbent"])
    expected_cell += 2 * int(distance is not None and distance <= 8)
    assert cell == expected_cell
    bounds = {b[0]: b[1:3] for b in a["partial"]["bounds"]}
    visits = {e["move"]: e["n"] for e in root["edges"]}
    eligible = [c for c in root["candidates"]
                if c[0] != z["incumbent"] and bounds[c[0]][1] > -1
                and bounds[c[0]][1] > bounds[z["incumbent"]][0]]
    rival = max(eligible, key=lambda c: (visits.get(c[0], 0), c[1], -c[0]))[0] if eligible else None
    assert z["rival"] == rival
    inactive = z.get("inactive", False)
    assert type(inactive) is bool
    if inactive:
        assert z["extra"] == 0 and z["played"] == z["incumbent"]
        assert a["physical_nn"] == a["NN_calls"]
        assert z["rival"] is None or not (mask & (1 << cell))
        assert "after" not in z
    else:
        assert mask & (1 << cell) and z["rival"] is not None
        assert ("after" in z) == audit

    normalized = deepcopy(q)
    normalized["resident100"]["delta"] = effective
    normalized["resident100"].pop("cell_deltas", None)
    scalar_core.verify_rap(a, normalized)
