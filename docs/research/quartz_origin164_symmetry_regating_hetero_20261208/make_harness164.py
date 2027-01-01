#!/usr/bin/env python3
"""Derive harness164.py from harness163.py: opaque tokens for OLD_PARENT SHAs before numeric
163 -> 164, 162 -> 163, 161 -> 162, 160 -> 161 replacements; parent SHAs = final163
MATHHARNESS163/MUTATIONS163; context accounting 1,211 + 20 = 1,231; Origin164 units and
direct consumers added explicitly (C10)."""

import hashlib
from pathlib import Path

D = Path(__file__).resolve().parent
SRC = D.parent / "quartz_origin163_fanout_gate_lazy_20261208" / "harness163.py"
OLD_PARENT = (
    "33655921e121dcbf06f28688797ddbc2d01b21424c437ff78e7604e0a2eb69f2",
    "41837c0172b787abcfee773b418ae6b2c477054c0a79c7c2c3720b2190f4d655",
)
NEW_PARENT = (
    "fc4c6763389aa84839bd1bc7ae7f410fe3db80f9fab662a9ebf3142a3bd3ca1b",
    "411cf969ff39d4696696f32d037a7e37ca58e0d6a34f89014ee0a5723dd11cf6",
)

text = SRC.read_text()
tokens = ("@@PARENT_HARNESS_SHA@@", "@@PARENT_MUTATIONS_SHA@@")
for old, tok in zip(OLD_PARENT, tokens):
    assert text.count(old) == 1, f"expected 1 occurrence of {old}"
    text = text.replace(old, tok)

text = (
    text.replace("163", "@@ONE64@@")
    .replace("162", "163")
    .replace("161", "162")
    .replace("160", "161")
    .replace("@@ONE64@@", "164")
)
for tok, new in zip(tokens, NEW_PARENT):
    assert text.count(tok) == 1
    text = text.replace(tok, new)

old_count = (
    "dict(inherited163=1191, final163_candidates_added=20, retained164_contexts=1211)"
)
assert text.count(old_count) == 1, "expected 1 occurrence of context_accounting check"
text = text.replace(
    old_count,
    "dict(inherited163=1211, final163_candidates_added=20, retained164_contexts=1231)",
)

# Add Origin164 units
units_anchor = '    ("selection", "bootstrap_seed_width_flip_rate"),            # new164: R06/C07 32-seed B=20,000 Holm stability, diagnostic\n}'
assert text.count(units_anchor) == 1, "units anchor not found"
new_units = """    ("selection", "bootstrap_seed_width_flip_rate"),            # inherited163: 32-seed B=20,000 Holm stability, diagnostic
    ("learning", "unrepaired_parity_saturation_diag"),          # new164: R01 15-lane saturation audit, diagnostic
    ("cost", "complete_cpu_saving_v5_vs_V2"),                   # new164: R03/C05 V5 complete CPU ablation, diagnostic
    ("cost", "server_lifecycle_g5d_audit"),                     # new164: R03/C05 4,600-query multi-TypeId G5d audit, diagnostic
    ("decision", "typed_regret_difference_eb_minus_last"),      # new164: R04/C06 Empirical-Bayes striatal rule eb regret delta
    ("learning", "cls_small_nn_impact_diag"),                   # new164: R05/C07 144-model CLS small-NN held-out diagnostic
    ("learning", "hetero_external_8engine_diag"),               # new164: R06/C06/C09 segregated 8-engine external diagnostic
}"""
text = text.replace(units_anchor, new_units)

# Replace DIRECT_CONSUMERS block for Origin164
dc_start = text.index("DIRECT_CONSUMERS = {")
dc_end = text.index("}\nNON_EMPIRICAL", dc_start) + 1
new_dc = """DIRECT_CONSUMERS = {
    "diag:unrepaired_parity_saturation": "N164-R01",
    "repair164:regret_vs_frozen": "N164-R02",
    "repair164:fanout_and_parity_N32": "N164-R02",
    "reuse164:complete_cost": "N164-R03",
    "v5:complete_cost": "N164-R03",
    "reuse164:server_g5d": "N164-R03",
    "reuse164:budget_tail": "N164-R03",
    "rule:hybrid_repaired16": "N164-R04",
    "rule:eb_repaired16": "N164-R04",
    "games:V2eb_rep16_vs_V2_rep16_23": "N164-R04",
    "cls:small_nn_w8_w16_eval": "N164-R05",
    "games:SmallNN_evb_vs_frozen_w8": "N164-R05",
    "games:SmallNN_evb_vs_frozen_w16": "N164-R05",
    "external:hetero_8engine_segregated": "N164-R06",
    "identity:panels_and_E4_c08": "N164-R07",
    "selection:holm_20k_stability164": "N164-R07",
    "games:V2hybrid_rep16_vs_V2_rep16_23": "N164-R07",
    "games:V4_rep16_vs_V2_frozen32_23": "N164-R08",
    "games:V4_rep16_vs_V2_frozen32_repair8_164": "N164-R02",
    "gate:deploy_level164": "N164-R08",
}"""
text = text[:dc_start] + new_dc + text[dc_end:]

for digest in NEW_PARENT:
    assert text.count(digest) == 1
(D / "harness164.py").write_text(text)
print(
    "HARNESS164_DERIVED",
    hashlib.sha256(SRC.read_bytes()).hexdigest()[:16],
    hashlib.sha256(text.encode()).hexdigest()[:16],
)
