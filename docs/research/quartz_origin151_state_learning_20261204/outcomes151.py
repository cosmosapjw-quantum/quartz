"""Finite-panel outcome accounting for Origin151; no iid or significance inference."""

from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib, json, math


@dataclass(frozen=True)
class Outcome:
    receipt_id: str
    family: str
    lane: str
    contrast: str
    component: str
    admissibility: str
    reason: str
    wdl: object

    def validate(self):
        if self.admissibility not in {"validated", "unresolved", "alias"}:
            raise ValueError("invalid admissibility")
        if self.admissibility == "validated" and (
            isinstance(self.wdl, bool) or self.wdl not in (-1, 0, 1)
        ):
            raise ValueError("validated WDL required")
        if self.admissibility != "validated" and self.wdl is not None:
            raise ValueError("unresolved or alias has no admitted outcome")
        if not all(
            (self.receipt_id, self.family, self.lane, self.contrast, self.component)
        ):
            raise ValueError("empty identity")
        return self


def canonical(v):
    return json.dumps(
        v, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def digest(v):
    return hashlib.sha256(canonical(v).encode()).hexdigest()


def tally(raw):
    rows = []
    seen = {}
    for r in raw:
        r = r if isinstance(r, Outcome) else Outcome(**r)
        r.validate()
        body = canonical(asdict(r))
        if r.receipt_id in seen:
            if seen[r.receipt_id] != body:
                raise ValueError("conflicting duplicate receipt " + r.receipt_id)
            continue
        seen[r.receipt_id] = body
        rows.append(r)
    statuses = Counter((r.admissibility + ":" + r.reason) for r in rows)
    alias = [r for r in rows if r.admissibility == "alias"]
    usable = [r for r in rows if r.admissibility != "alias"]
    valid = [r for r in usable if r.admissibility == "validated"]
    W = sum(r.wdl == 1 for r in valid)
    D = sum(r.wdl == 0 for r in valid)
    L = sum(r.wdl == -1 for r in valid)
    U = len(usable) - len(valid)
    N = len(usable)
    base = W + 0.5 * D
    components = defaultdict(list)
    for r in usable:
        components[(r.family, r.lane, r.contrast, r.component)].append(r)
    ci = []
    for key, rr in sorted(components.items()):
        known = sum((1 + r.wdl) / 2 for r in rr if r.admissibility == "validated")
        missing = sum(r.admissibility != "validated" for r in rr)
        n = len(rr)
        ci.append(
            {
                "key": list(key),
                "games": n,
                "lower": known / n,
                "upper": (known + missing) / n,
                "evidence_component": digest({"key": key}),
            }
        )
    return {
        "W": W,
        "D": D,
        "L": L,
        "unresolved": U,
        "aliases_excluded": len(alias),
        "unique_receipts": len(rows),
        "planned_nonalias": N,
        "completed_score": base / len(valid) if valid else None,
        "finite_panel_score_bounds": [base / N, (base + U) / N] if N else None,
        "component_count": len(ci),
        "component_equal_weight_bounds": [
            sum(x[k] for x in ci) / len(ci) for k in ("lower", "upper")
        ]
        if ci
        else None,
        "components": ci,
        "status_counts": dict(statuses),
        "interpretation": "descriptive finite-panel censor bounds; not confidence intervals or independent-game evidence",
    }


def context_cards(raw):
    groups = defaultdict(list)
    for r in raw:
        d = asdict(r) if isinstance(r, Outcome) else r
        groups[(d["family"], d["lane"], d["contrast"])].append(d)
    return [
        {"family": k[0], "lane": k[1], "contrast": k[2], **tally(v)}
        for k, v in sorted(groups.items())
    ]


def proposal_signal(card, seen_components=()):
    """Fixed heuristic only. No fresh components => no repeated strength credit."""
    seen = set(seen_components)
    fresh = [x for x in card["components"] if x["evidence_component"] not in seen]
    if not fresh:
        return {
            "score": 0.0,
            "new_components": [],
            "reason": "no new semantic component",
        }
    lo = sum(x["lower"] for x in fresh) / len(fresh)
    hi = sum(x["upper"] for x in fresh) / len(fresh)
    # Conservatively leave an unresolved finite panel neutral when its identification interval spans 1/2.
    effect = 2 * ((lo + hi) / 2 - 0.5) if (lo > 0.5 or hi < 0.5) else 0.0
    score = 0.5 * len(fresh) / (len(fresh) + 20) * effect
    return {
        "score": score,
        "new_components": [x["evidence_component"] for x in fresh],
        "bounds": [lo, hi],
        "reason": "bounded proposal allocation heuristic, not a calibrated superiority probability",
    }


def positive_finite_cost(value, name):
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid " + name)
    return value
