"""Source-bound, namespace-separated exploratory allocation for Origin156.

Pure utilities are importable without a live repository. An allocation is not
a posterior, a confidence statement, or a count of independent trials.
"""

import hashlib
import json
import math
from pathlib import Path
import statistics


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def clip(value):
    assert math.isfinite(value)
    return min(1.0, max(-1.0, value))


def relative_gain(candidate, baseline):
    assert math.isfinite(candidate) and math.isfinite(baseline)
    assert candidate >= 0 and baseline >= 0
    return clip((baseline - candidate) / max(abs(baseline), 1e-12))


def cost_utility(candidate, baseline):
    assert candidate > 0 and baseline > 0
    return -math.log2(candidate / baseline)


def learning_utility(candidate_base, baseline_base, candidate_regret, baseline_regret):
    return 0.5 * (
        relative_gain(candidate_base, baseline_base)
        + relative_gain(candidate_regret, baseline_regret)
    )


def strength_utility(lower, upper):
    assert -1 <= lower <= upper <= 1
    return lower if lower > 0 else (upper if upper < 0 else 0.0)


def macro(rows, value_key, expected_families):
    families = {}
    for row in rows:
        families.setdefault(row["family"], {}).setdefault(row["lane"], []).append(
            row[value_key]
        )
    assert set(families) == set(expected_families), (
        "missing family must not silently alter estimand"
    )
    means = {
        family: statistics.mean(statistics.mean(values) for values in lanes.values())
        for family, lanes in families.items()
    }
    return statistics.mean(means.values()), means


def normalize(harness):
    bank = harness["candidates"]
    assert bank
    maximum = max(c["log_priority"] for c in bank.values())
    total = sum(math.exp(c["log_priority"] - maximum) for c in bank.values())
    for c in bank.values():
        c["proposal_weight"] = (
            0.2 / len(bank) + 0.8 * math.exp(c["log_priority"] - maximum) / total
        )
    assert abs(sum(c["proposal_weight"] for c in bank.values()) - 1.0) < 1e-12


def register(
    harness, candidate, context, raw_id_map, artifact_identity, score, metrics
):
    required = {
        "plan_sha256",
        "binary_sha256",
        "scoring_sha256",
        "panel_sha256",
        "rules_sha256",
        "namespace",
        "contrast",
        "resource_estimand",
    }
    assert required <= set(context)
    assert context["namespace"] in ("cost", "learning", "strength")
    assert candidate in harness["candidates"] and raw_id_map
    digest_ok = lambda s: (
        isinstance(s, str) and len(s) == 64 and all(x in "0123456789abcdef" for x in s)
    )
    assert all(digest_ok(context[k]) for k in required if k.endswith("_sha256"))
    assert all(digest_ok(v) for v in raw_id_map.values())
    assert digest_ok(artifact_identity["sha256"])
    # The entire scientific context is pinned. Contrast labels cannot create a
    # second copy of a raw component within the same namespace/estimand.
    key_context = {k: v for k, v in context.items() if k != "contrast"}
    ck = hashlib.sha256(canonical(key_context)).hexdigest()
    keys = [ck + ":" + name for name in sorted(raw_id_map)]
    assert not any(k in harness["components"] for k in keys), (
        "duplicate raw component in exact namespace/estimand"
    )
    eid = (
        "empirical156:"
        + hashlib.sha256(
            canonical({"candidate": candidate, "context": context, "raw": raw_id_map})
        ).hexdigest()
    )
    assert eid not in harness["evidence"]
    before = harness["candidates"][candidate]["log_priority"]
    increment = clip(score)
    after = max(-4.0, min(4.0, before + increment))
    event = {
        "kind": "empirical",
        "candidate": candidate,
        "context": context,
        "raw_id_sha_map": raw_id_map,
        "artifact": artifact_identity,
        "log_priority_before": before,
        "log_priority_after": after,
        "score": increment,
        "unclipped_score": score,
        "metrics": metrics,
        "independence_claim": False,
        "scope": "finite-context exploratory allocation; repeated windows and correlated outcomes are not independent trials",
    }
    harness["evidence"][eid] = event
    for key in keys:
        harness["components"][key] = eid
    harness["candidates"][candidate]["log_priority"] = after
    harness["candidates"][candidate].setdefault("empirical_events", []).append(eid)
    normalize(harness)
    return eid


def credit(candidate, context, raw_paths, artifact, score, metrics):
    from common156 import D, ROOT, RUN, read, write, sha

    rules = D / "HARNESS_RULES156.json"
    assert context["rules_sha256"] == sha(rules)
    h = read(D / "MATHHARNESS156.json")
    assert h["parent"]["head"] == read(rules)["parent_head"]
    identities = {}
    for name, value in raw_paths.items():
        path = Path(value).resolve(strict=True)
        assert path.is_relative_to(ROOT.resolve()) or path.is_relative_to(RUN.resolve())
        identities[name] = sha(path)
    art = Path(artifact).resolve(strict=True)
    assert art.is_relative_to(ROOT.resolve()) or art.is_relative_to(RUN.resolve())
    identity = {"path": str(art), "sha256": sha(art)}
    eid = register(h, candidate, context, identities, identity, score, metrics)
    write(D / "MATHHARNESS156.json", h)
    return eid
