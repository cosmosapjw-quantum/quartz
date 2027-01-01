"""C08 scoped empirical allocation; never alter the archived Origin150 masses."""

from common151 import *
from harness151 import apply_empirical, update, PATH
from outcomes151 import context_cards, proposal_signal

r = read(D / "NORMALIZED_OUTCOMES151.json")
s = read(D / "SCORECARD151.json")
sources = [D / "NORMALIZED_OUTCOMES151.json", D / "SCORECARD151.json"]
primary = [x for x in r["native_fresh"] if x["contrast"] == "LC151vsB"]
updates = {}
updates["LC151_native_primary"] = apply_empirical("C08", "N151-14", primary, sources)
updates["NN7_balanced_null"] = apply_empirical(
    "C08", "N151-15", [x for x in r["nn7"] if x["contrast"] == "sampler"], sources
)
updates["cost_route_null"] = apply_empirical("C08", "N151-16", r["cost"], sources)
# Prove a repeated admission of this exact evidence changes no mass or ledger.
before = sha(PATH)
repeat = apply_empirical("C08", "N151-14", primary, sources)
assert repeat["already_credited"] and sha(PATH) == before
contexts = {}
for name, rows in {
    "native_LC151_vs_B": primary,
    "native_LC151_vs_S5R_diagnostic": [
        x for x in r["native_fresh"] if x["contrast"] == "LC151vsS5R"
    ],
    "native_S5R_vs_B_diagnostic": [
        x for x in r["native_fresh"] if x["contrast"] == "S5RvsB"
    ],
    "NN7_C3LI_search": [x for x in r["nn7"] if x["contrast"] == "controller"],
    "NN7_C3LI_teacher_data": [x for x in r["nn7"] if x["contrast"] == "teacher"],
}.items():
    contexts[name] = [
        {"scope": [c["family"], c["lane"], c["contrast"]], **proposal_signal(c)}
        for c in context_cards(rows)
    ]
h = read(PATH)
h["context_evidence151"] = {
    "source_sha": sha(D / "SCORECARD151.json"),
    "cards": contexts,
    "interpretation": "Scoped evidence for future experiments; these contexts are not multiplied into unrelated legacy mass labels.",
}
h["context_decisions"].update(
    {
        "LC151/native": "retain repair candidate; no promotion over baseline; isolate root-guard-only ablation and lower correction cost",
        "S5R/native": "do not deploy as improvement; even optimistic censor completion stays below B on the full fixed panel",
        "C3LI/NN7": "retain scoped search candidate, 60W4L over 8 shared opening clusters and 4 distinct tensor checkpoints; no universal transfer",
        "C3LI/NN7_teacher": "learning benefit not established, 14W18L under common A1 search; recollect balanced informative supervision",
        "balanced_sampler/NN7": "identity null: all train orbit multiplicities are one; no new strength credit",
        "meta23/native_smallMLP": "all 23 frozen routes baseline; high whole-pipeline cost in large Go; don't relax heldout gate",
        "Go/external": "GNU adjudication remains separate from native scoring; raw winner disagreements preserved",
        "external/all": "four wins have zero opponent search moves; no general external-engine strength credit",
    }
)
h["decision_status"] = (
    "Research allocation only; no default runtime deployment changed."
)
write(PATH, h)
write(
    D / "WEIGHT_UPDATE151.json",
    {
        "updates": updates,
        "context_cards": contexts,
        "repeated_evidence_unchanged": True,
        "old_mass_sha": h["legacy"]["sha256"],
        "new_harness_before_stage_admission": sha(PATH),
        "primary": "LC151 versus matched B only; reused old-test opening and byte aliases excluded",
        "secondary": "S5R rescue, NN7 teacher/search, cost and external outcomes retained separately; no mixed pooled score",
        "novelty": "N151-18 family DRO allocation is a reserve derivation, not an implemented DRO optimizer.",
    },
)
c = next(
    x for x in read(D / "CANDIDATES151.json")["candidates"] if x["id"] == "N151-18"
)
update(
    "C08",
    c,
    "C08:" + sha(D / "WEIGHT_UPDATE151.json"),
    "implementation_verified",
    D / "C08.md",
    0.0,
)
print(
    "UPDATES",
    json.dumps(
        {
            k: {
                "score": v["priority_score"],
                "performance_credit": v["performance_credit"],
                "family_scores": v["family_scores"],
            }
            for k, v in updates.items()
        },
        ensure_ascii=False,
    ),
)
print("HARNESS", sha(PATH))
checkpoint(
    "C08",
    "Apply scoped empirical allocation and revise research direction from completed panels",
)
