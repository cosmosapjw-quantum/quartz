#!/usr/bin/env python3
"""Derive harness165.py from harness164.py: opaque tokens for OLD_PARENT SHAs before numeric
164 -> 165, 163 -> 164, 162 -> 163, 161 -> 162 replacements; parent SHAs = final164
MATHHARNESS164/MUTATIONS164; context accounting 1,231 + 20 = 1,251; Origin165 units and
direct consumers added explicitly (C10)."""

import hashlib
from pathlib import Path

D = Path(__file__).resolve().parent
SRC = D.parent / "quartz_origin164_symmetry_regating_hetero_20261208" / "harness164.py"
OLD_PARENT = (
    "fc4c6763389aa84839bd1bc7ae7f410fe3db80f9fab662a9ebf3142a3bd3ca1b",
    "411cf969ff39d4696696f32d037a7e37ca58e0d6a34f89014ee0a5723dd11cf6",
)
NEW_PARENT = (
    "a2abeab6f750a64c31a0eb2c2e9740c67d14337505e0417f46b4aec1077c7a02",
    "6cac78e1facff7f04bc4877249b19e4b9e507ad3bc9b36fd40992d93ca12edfb",
)

text = SRC.read_text()
tokens = ("@@PARENT_HARNESS_SHA@@", "@@PARENT_MUTATIONS_SHA@@")
for old, tok in zip(OLD_PARENT, tokens):
    assert text.count(old) == 1, f"expected 1 occurrence of {old}"
    text = text.replace(old, tok)

text = (
    text.replace("164", "@@ONE65@@")
    .replace("163", "164")
    .replace("162", "163")
    .replace("161", "162")
    .replace("@@ONE65@@", "165")
)
for tok, new in zip(tokens, NEW_PARENT):
    assert text.count(tok) == 1
    text = text.replace(tok, new)

old_count = (
    "dict(inherited164=1211, final164_candidates_added=20, retained165_contexts=1231)"
)
assert text.count(old_count) == 1, "expected 1 occurrence of context_accounting check"
text = text.replace(
    old_count,
    "dict(inherited164=1231, final164_candidates_added=20, retained165_contexts=1251)",
)

# Add Origin165 units
units_anchor = '    ("learning", "hetero_external_8engine_diag"),               # new165: R06/C06/C09 segregated 8-engine external diagnostic\n}'
assert text.count(units_anchor) == 1, "units anchor not found"
new_units = """    ("learning", "hetero_external_8engine_diag"),               # inherited164: segregated 8-engine external diagnostic
    ("learning", "chinese_go_d4_komi_diag"),                    # new165: R01/C03 Chinese-Go D4-komi diagnostic
    ("learning", "pass_barrier_d4_gauge_diag"),                 # new165: R02/C06 CN Go D4 + STN pass-barrier diagnostic
    ("decision", "typed_regret_abinitio_gen3_vs_gen0"),         # new165: R03/C07 zero-teacher ab-initio Gen3-Gen0 regret delta
    ("learning", "abinitio_selfplay_convergence_diag"),         # new165: R03/C04/C07 zero-teacher I9 + fan-out diagnostic
    ("cost", "abinitio_roofline_velocity_diag"),                # new165: R04/C05 Amdahl-Roofline width velocity diagnostic
    ("cost", "complete_cpu_saving_v5eb_vs_V2"),                 # new165: R05/C05 unified V5_eb complete CPU diagnostic
}"""
text = text.replace(units_anchor, new_units)

# Replace DIRECT_CONSUMERS block for Origin165
dc_start = text.index("DIRECT_CONSUMERS = {")
dc_end = text.index("}\nNON_EMPIRICAL", dc_start) + 1
new_dc = """DIRECT_CONSUMERS = {
    "diag:chinese_go_d4_komi": "N165-R01",
    "repair165:regret_vs_frozen": "N165-R02",
    "repair165:cn2_d4_pass_barrier": "N165-R02",
    "games:V5eb_rep16_165_vs_V2_frozen32_cn2": "N165-R02",
    "games:SmallNN_evb_vs_frozen_w8_go9cn": "N165-R02",
    "games:SmallNN_evb_vs_frozen_w16_go9cn": "N165-R02",
    "abinitio:regret_gen3_vs_gen0": "N165-R03",
    "abinitio:selfplay_and_i9_diag": "N165-R03",
    "games:AbInitio_w8_G3_vs_Gen0_w8": "N165-R03",
    "games:AbInitio_w16_G3_vs_Gen0_w16": "N165-R03",
    "cost:abinitio_roofline_velocity": "N165-R04",
    "games:AbInitio_w8_G3_V5eb_vs_V2_frozen32": "N165-R04",
    "games:AbInitio_w16_G3_V5eb_vs_V2_frozen32": "N165-R04",
    "reuse165:complete_cost": "N165-R05",
    "v5eb:complete_cost": "N165-R05",
    "reuse165:server_g5d": "N165-R05",
    "reuse165:budget_tail": "N165-R05",
    "rule:eb_repaired165": "N165-R05",
    "games:V2eb_rep16_165_vs_V2_rep16_165_23": "N165-R05",
    "external:hetero_8engine_segregated165": "N165-R06",
    "identity:panels_i1_i9_and_c08": "N165-R07",
    "selection:holm_20k_stability165": "N165-R07",
    "games:V5eb_rep16_165_vs_V2_frozen32_23": "N165-R08",
    "gate:deploy_level165": "N165-R08",
}"""
text = text[:dc_start] + new_dc + text[dc_end:]

for digest in NEW_PARENT:
    assert text.count(digest) == 1
(D / "harness165.py").write_text(text)
print(
    "HARNESS165_DERIVED",
    hashlib.sha256(SRC.read_bytes()).hexdigest()[:16],
    hashlib.sha256(text.encode()).hexdigest()[:16],
)
