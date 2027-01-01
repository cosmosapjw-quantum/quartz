#!/usr/bin/env python3
"""p2bench with comparator arms that need a per-side server environment.

Kept separate from p2bench.py so the runner used by the pre-registered
confirmatory queue stays byte-identical while these exploratory arms run.
Same command line as p2bench.py.

Extra arms: the engine's existing halt-only metareasoning policies, attached
through its ``QUARTZ_SEARCH_POLICY`` hook on top of the A1 shaping with a
fixed cap equal to the arm's iterations (``halt_mode = fixed``; see
``apply_search_profile`` in src/mcts_server.rs and the sizing note below):

  KLS@n  kl_lucb_stop  (KLLUCBStop::default_for_budget, min_total for n)
  KGS@n  kg_stop       (KgStop::default_for_budget, min_total for n)

Each side launches its own Rust server; ``scripts/p2/bin/mcts_demo_<policy>``
sets the variable for that server process only (server restarts included),
sends the server's stderr to ``results_p2/ext/server_stderr_<policy>.log``
(the engine prints one attachment line per search and the client never
drains stderr) and execs the real binary named by ``P2_RUST_BINARY_REAL``.
The hook sizes the policy from the halt mode, which is ``u32::MAX`` for
``halt_mode = fixed``; ``min_total`` is therefore set explicitly to
``clamp(n/4, 20, 200)`` (what ``default_for_budget(n)`` would give) through
``P2_POLICY_MIN_TOTAL`` -> ``QUARTZ_{KL,KG}_MIN_TOTAL`` (the KL override needs
commit ``fda4adf3``).  The recorded manifest hash is the FIX@n hash with
``+policy:<name>+min_total:<m>`` appended.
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
        # The engine hook sizes the policy from the halt mode (u32::MAX for
        # halt_mode=fixed), which sets min_total=200 and silences it in a
        # 64-visit search.  Size it for the arm's cap instead; the wrapper
        # exports this as QUARTZ_{KL,KG}_MIN_TOTAL (constant within a run, so
        # server restarts see the same value).
        iters = int(spec.split("@")[1])
        min_total = max(20, min(200, iters // 4))
        os.environ["P2_POLICY_MIN_TOTAL"] = str(min_total)
        saved = pb.RUST_BINARY
        pb.RUST_BINARY = str(HERE / "bin" / f"mcts_demo_{policy}")
        try:
            super().__init__(spec, model_id)
        finally:
            pb.RUST_BINARY = saved
        self.manifest_hash = (
            f"{self.manifest_hash}+policy:{policy}+min_total:{min_total}"
        )


pb.Side = PolicySide

# The other historical anchors of scripts/controller_sweep.py, for the "latest
# Quartz" comparison: A2 legacy + prior refresh, A3 theory base (GatedRefresh,
# root-only shaping), A4 theory + prior refresh.  Built by the same constructor
# path as A1, only the anchor id differs.
ANCHOR_ARMS = {
    "A2": "A2_legacy_krefresh",
    "A3": "A3_theory_base",
    "A4": "A4_theory_krefresh",
}
for _base in ANCHOR_ARMS:
    pb.ARM_BASES[_base] = {}
_orig_arm_cfg = pb.arm_cfg


def arm_cfg(spec, model_path):
    base, iters, over = pb.parse_arm(spec)
    if base not in ANCHOR_ARMS:
        return _orig_arm_cfg(spec, model_path)
    import controller_sweep as cs
    from quartz.eval_runtime_profile import load_eval_runtime_overrides_from_model

    base_cfg, device = cs.build_base_cfg("gomoku7", "cpu", iters_override=iters)
    cand = [
        c for c in cs.build_anchor_candidates(base_cfg) if c["id"] == ANCHOR_ARMS[base]
    ][0]
    cfg = cs.apply_runtime_overrides(base_cfg, cand["overrides"])
    cfg.update(load_eval_runtime_overrides_from_model(model_path, str(device)))
    cfg["iters"] = int(iters)
    cfg.update(over)
    return cfg, device


pb.arm_cfg = arm_cfg

if __name__ == "__main__":
    pb.main()
