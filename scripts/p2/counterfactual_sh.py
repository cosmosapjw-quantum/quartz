#!/usr/bin/env python3
"""Same-position (composition-free) cost of the certificate/lock controllers.

Input: p2bench JSONL of an ``SH@n`` arm (A1 with shadow certificates; its own
searches are unmodified A1).  For every searched move of the SH side we know
A1's NN evaluations, whether an exact certificate applied (kind) and the
first visit count at which the exact lock held.  Counterfactual cost on the
*same positions*:
  * C3  : 0 if any certificate applied, else A1's evaluations;
  * L   : A1's evaluations scaled by first_exact_lock / iterations if the lock
          held (the lock stops there and the decision is unchanged), else A1's;
  * C3L : 0 if certified, else the L cost.
This removes the position-composition difference between arms in head-to-head
games (a stronger arm reaches different, often shorter, games).
"""

from __future__ import annotations

import collections
import json
import random
import sys


def main(paths):
    per_open = collections.defaultdict(lambda: collections.Counter())
    for p in paths:
        with open(p) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                c = per_open[(r["model"], r["opening_id"])]
                for m in r["moves"]:
                    meta = m.get("meta")
                    if m["side"] != "X" or not meta:
                        continue
                    ec = int(m.get("ec") or 0)
                    it = int(m.get("it") or 0)
                    cert = meta.get("shadow_certificate")
                    fl = meta.get("first_exact_lock")
                    lock_cost = ec * (int(fl) / it) if (fl is not None and it) else ec
                    c["moves"] += 1
                    c["a1"] += ec
                    c["L"] += lock_cost
                    c["C3"] += 0 if cert else ec
                    c["C3L"] += 0 if cert else lock_cost
                    if cert:
                        c["cert_" + cert["kind"]] += 1
                        c["cert_ec_" + cert["kind"]] += ec
    # cluster bootstrap over openings (models of an opening resampled together)
    by_open = collections.defaultdict(list)
    for (model, oid), c in per_open.items():
        by_open[oid].append(c)
    keys = list(by_open)
    tot = collections.Counter()
    for cs in by_open.values():
        for c in cs:
            tot.update(c)
    out = {
        "openings": len(keys),
        "moves": tot["moves"],
        "a1_ec_per_move": tot["a1"] / tot["moves"],
    }
    rng = random.Random(7)
    for arm in ("L", "C3", "C3L"):
        point = tot[arm] / tot["a1"]
        vals = []
        for _ in range(3000):
            num = den = 0.0
            for _k in keys:
                for c in by_open[keys[rng.randrange(len(keys))]]:
                    num += c[arm]
                    den += c["a1"]
            vals.append(num / den)
        vals.sort()
        out[f"{arm}_same_position_ratio"] = point
        out[f"{arm}_ci95"] = (
            vals[int(0.025 * len(vals))],
            vals[int(0.975 * len(vals))],
        )
        out[f"{arm}_ub95_one_sided"] = vals[int(0.95 * len(vals))]
    out["certified_moves_by_kind"] = {
        k[5:]: v
        for k, v in tot.items()
        if k.startswith("cert_") and not k.startswith("cert_ec_")
    }
    out["a1_ec_in_certified_by_kind"] = {
        k[8:]: v for k, v in tot.items() if k.startswith("cert_ec_")
    }
    json.dump(out, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main(sys.argv[1:])
