#!/usr/bin/env python3
"""p2bench with comparator arms that need a per-side server environment.

Kept separate from p2bench.py so the runner used by the pre-registered
confirmatory queue stays byte-identical while these exploratory arms run.
Same command line as p2bench.py.

Extra arms: the engine's existing halt-only metareasoning policies, attached
through its ``QUARTZ_SEARCH_POLICY`` hook on top of the A1 shaping with a
fixed cap equal to the arm's iterations (``halt_mode = fixed``, so the policy
budget equals the cap, see ``apply_search_profile`` in src/mcts_server.rs):

  KLS@n  kl_lucb_stop  (KLLUCBStop::default_for_budget(n))
  KGS@n  kg_stop       (KgStop::default_for_budget(n))

Each side launches its own Rust server; ``scripts/p2/bin/mcts_demo_<policy>``
sets the variable for that server process only (server restarts included)
and execs the real binary named by ``P2_RUST_BINARY_REAL``.  The recorded
manifest hash is the FIX@n hash with ``+policy:<name>`` appended.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p2bench as pb  # noqa: E402

os.environ.setdefault("P2_RUST_BINARY_REAL", pb.RUST_BINARY)
POLICY_ARMS = {"KLS": "kl_lucb_stop", "KGS": "kg_stop"}
for _base in POLICY_ARMS:
    pb.ARM_BASES[_base] = {"halt_mode": "fixed"}


class PolicySide(pb.Side):
    def __init__(self, spec, model_id):
        policy = POLICY_ARMS.get(spec.split("@")[0].split("_")[0])
        if policy is None:
            super().__init__(spec, model_id)
            return
        saved = pb.RUST_BINARY
        pb.RUST_BINARY = str(HERE / "bin" / f"mcts_demo_{policy}")
        try:
            super().__init__(spec, model_id)
        finally:
            pb.RUST_BINARY = saved
        self.manifest_hash = f"{self.manifest_hash}+policy:{policy}"


pb.Side = PolicySide

if __name__ == "__main__":
    pb.main()
