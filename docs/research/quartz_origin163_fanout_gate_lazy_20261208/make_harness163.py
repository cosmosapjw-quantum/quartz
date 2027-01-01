#!/usr/bin/env python3
"""Derive harness163.py from harness162.py: identifiers 162 -> 163, 161 -> 162, 160 -> 161, parent SHAs
(final162 MATHHARNESS162/MUTATIONS162), context accounting 1,191 + 20 = 1,211; Origin163 units and direct
consumers are added explicitly (C10)."""

import hashlib
from pathlib import Path

D = Path(__file__).resolve().parent
SRC = D.parent / "quartz_origin162_decision_rule_20261208" / "harness162.py"
OLD_PARENT = (
    "c66359e5b7dbdb3a31e3b3c43227ba51a445d75de8c2dd85426ab8be47108d57",
    "109a7f514dd76a3ba0156ff767d6354b5c9b3f03f724979ec9b1b077a868828a",
)
NEW_PARENT = (
    "33655921e121dcbf06f28688797ddbc2d01b21424c437ff78e7604e0a2eb69f2",
    "41837c0172b787abcfee773b418ae6b2c477054c0a79c7c2c3720b2190f4d655",
)

text = SRC.read_text()
tokens = ("@@PARENT_HARNESS_SHA@@", "@@PARENT_MUTATIONS_SHA@@")
for old, tok in zip(OLD_PARENT, tokens):
    assert text.count(old) == 1, f"expected 1 occurrence of {old}"
    text = text.replace(old, tok)

text = (
    text.replace("162", "@@ONE63@@")
    .replace("161", "162")
    .replace("160", "161")
    .replace("159", "160")
    .replace("@@ONE63@@", "163")
)
for tok, new in zip(tokens, NEW_PARENT):
    assert text.count(tok) == 1
    text = text.replace(tok, new)

old_count = (
    "dict(inherited162=1171, final162_candidates_added=20, retained163_contexts=1191)"
)
assert text.count(old_count) == 1, "expected 1 occurrence of context_accounting check"
text = text.replace(
    old_count,
    "dict(inherited162=1191, final162_candidates_added=20, retained163_contexts=1211)",
)

# Add Origin163 units
units_anchor = '    ("learning", "ridge_headroom_concentrated_side"),           # new163: R06 flat-prior diagnosis, diagnostic (C03)\n}'
assert text.count(units_anchor) == 1, "units anchor not found"
new_units = """    ("learning", "ridge_headroom_concentrated_side"),           # inherited162: flat-prior diagnosis, diagnostic
    ("learning", "prior_position_dependence_diag"),             # new163: R01 prior rank/static-logit diagnosis, diagnostic
    ("decision", "typed_regret_difference_repaired_vs_frozen"), # new163: R02/C06 GPU repair regret delta on frozen ref
    ("learning", "fanout_share_repaired_N32"),                  # new163: R02/C06 held-out fan-out diagnostic
    ("cost", "complete_cpu_saving_reuse_vs_V2"),                # new163: R03/C05 O(occupied) bucket reuse complete CPU
    ("cost", "complete_cpu_saving_lazypref_vs_V2"),             # new163: R03/C05 prefetch-kept lazy complete CPU (diagnostic)
    ("cost", "entry_cpu_ratio_reuse_vs_V2"),                    # new163: R03/C05 entry segment diagnostic (part of complete CPU)
    ("decision", "q_minus_prior_at_top1_repaired"),             # new163: R05/C06 Item 4 unconditional top-1 contribution
    ("selection", "bootstrap_seed_width_flip_rate"),            # new163: R06/C07 32-seed B=20,000 Holm stability, diagnostic
}"""
text = text.replace(units_anchor, new_units)

# Replace DIRECT_CONSUMERS block for Origin163
dc_start = text.index("DIRECT_CONSUMERS = {")
dc_end = text.index("}\nNON_EMPIRICAL", dc_start) + 1
new_dc = """DIRECT_CONSUMERS = {
    "diag:prior_position_dependence": "N163-R01",
    "repair:regret_vs_frozen": "N163-R02",
    "repair:fanout_N32": "N163-R02",
    "reuse:complete_cost": "N163-R03",
    "lazypref:complete_cost": "N163-R03",
    "reuse:entry_segment": "N163-R03",
    "reuse:budget_tail": "N163-R03",
    "identity:panels_and_E4": "N163-R04",
    "rule:hybrid_repaired": "N163-R05",
    "rule:q_vs_prior_top1_repaired": "N163-R05",
    "games:V2hybrid_rep_vs_V2_rep_23": "N163-R05",
    "selection:holm_20k_stability": "N163-R06",
    "games:V3_vs_V2_frozen32": "N163-R07",
    "games:V2hybrid_vs_V2_frozen32": "N163-R07",
    "games:V4_frozen_vs_V2_frozen32": "N163-R07",
    "games:V4_rep_vs_V2_frozen32_23": "N163-R08",
    "games:V4_rep_vs_V2_frozen32_repair8": "N163-R02",
    "gate:deploy_level": "N163-R08",
}"""
text = text[:dc_start] + new_dc + text[dc_end:]

for digest in NEW_PARENT:
    assert text.count(digest) == 1
(D / "harness163.py").write_text(text)
print(
    "HARNESS163_DERIVED",
    hashlib.sha256(SRC.read_bytes()).hexdigest()[:16],
    hashlib.sha256(text.encode()).hexdigest()[:16],
)
