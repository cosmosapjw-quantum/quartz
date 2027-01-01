"""Inventory immutable evidence; no new statistical credit for inherited data."""

from checkpoint132 import *
import re

old = ROOT / "docs/research/quartz_origin131_proof_acquisition_20261203"
w = read(old / "MATHHARNESS131.json")
reports = []


def contrasts(v):
    out = {}
    if not isinstance(v, dict):
        return out
    for name, item in v.items():
        if not isinstance(item, dict):
            continue
        z = item.get("totals", item)
        if not isinstance(z, dict):
            z = item
        metrics = {
            k: t
            for k, t in z.items()
            if isinstance(t, (int, float))
            and ("ratio" in k or "score" in k or k in ("games", "families", "n"))
        }
        if metrics:
            out[name] = metrics
        else:
            out[name] = {"available_fields": sorted(item)}
    return out


for p in sorted((ROOT / "docs/research").glob("quartz_origin*/REPORT*.json")):
    j = read(p)
    v = j.get("arena", j.get("comparisons", j.get("summaries", {})).get("arena", {}))
    reports.append(
        dict(
            path=str(p.relative_to(ROOT)),
            sha256=sha(p),
            scope=j.get("scope"),
            arena=contrasts(v),
            verdict=j.get("verdict", j.get("claims")),
        )
    )
# Include sibling histories in their original commit identities, not as independent extra trials.
for prefix, branch in [
    (109, "research/quartz-origin109-paid-20261201"),
    (110, "research/quartz-origin110-sequential-20261201"),
]:
    try:
        h = git("rev-parse", branch)
        paths = git("ls-tree", "-r", "--name-only", h).splitlines()
        for p in paths:
            if p.endswith(f"/REPORT{prefix}.json"):
                raw = subprocess.check_output(["git", "show", h + ":" + p], cwd=ROOT)
                j = json.loads(raw)
                reports.append(
                    dict(
                        path=p,
                        commit=h,
                        sha256=hashlib.sha256(raw).hexdigest(),
                        scope=j.get("scope"),
                        arena=contrasts(
                            j.get("arena", j.get("comparisons", {}).get("arena", {}))
                        ),
                        verdict=j.get("verdict", j.get("claims")),
                    )
                )
    except subprocess.CalledProcessError:
        pass
proposals = {k: v for k, v in w.items() if k.endswith("_proposal")}
write(
    D / "HISTORY132.json",
    dict(
        report_count=len(reports),
        reports=reports,
        proposal_count=len(proposals),
        prior_proposals={
            k: v.get("masses", v.get("lanes", v.get("credits", {})))
            for k, v in proposals.items()
        },
        parent_sha=sha(old / "MATHHARNESS131.json"),
        bank=w["bank"],
        note="Different regimes, paired families and inherited masses; not independent pooled observations. All discovered reports inventoried, not each historical raw dataset re-executed.",
    ),
)
print("historical reports", len(reports), "proposal blocks", len(proposals))
