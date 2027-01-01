"""Register the concrete definitions without admitting future empirical credit."""

import common157 as c

values = {
    "C07": {
        "name": "finite completion width per cost follow-up queue",
        "equation": "one resolved unknown removes exactly 2*w_i width; fractional ratio upper bound uses 2*w_i/c_i",
        "consumer": "unknown_resolution157.py actual queue; zero unplanned continuation games",
        "lineage": [],
        "in_cycle_dependencies": ["N157-R09", "N157-R10"],
        "novelty_scope": "concrete finite-panel unknown-resolution consumer with hierarchical family weights",
        "status": "implementation_verified_queue_only",
    },
    "C08": {
        "name": "persistent exact-probability native allocation transport",
        "equation": "equal requests/responses and common uniforms imply identical SGD trajectories; saved startup=47*S minus added framing/audit",
        "consumer": "allocation_stream157.rs and stream157.py,23 actual paired sampled-head fits",
        "lineage": ["N156-R02", "N156-R07"],
        "novelty_scope": "new persistent transport for the measured current-gradient allocator bottleneck; numerical kernel inherited",
        "status": "implementation_verified_measured_transport_cost",
    },
    "C09": {
        "name": "leave-one-family-out robust mixture sensitivity",
        "equation": "omitted-family delta=L[f].(x[-f]-x); allocation instability=norm1(x[-f]-x)",
        "consumer": "harness157.py actual compatible-group HiGHS and six leave-one-family-out solves",
        "lineage": [],
        "in_cycle_dependencies": ["N157-R09"],
        "novelty_scope": "explicit baseline/resource/unit-qualified family sensitivity of current mutation proposals",
        "status": "finite_panel_diagnostic_no_automatic_reward",
    },
    "C10": {
        "name": "four-atom current-gradient matching head mutation",
        "equation": "D[t+1]<=rho[t]*D[t]+eta[t]*norm(e[t]); actual greedy gradient matching does not imply global subset optimality",
        "consumer": "shadow157.run_coreset actual23 head fits and reference replays; deferred evidence admitted once at C10",
        "lineage": ["N156-C10", "N156-R04", "N156-R07"],
        "in_cycle_dependencies": ["N157-R03"],
        "novelty_scope": "source-bound four-atom teacher-head consumer with full scoring/selection cost and finite-step drift check",
        "status": "empirically_evaluated_negative_learning_retained",
    },
}
old = c.read(c.D / "CANDIDATES157.json")
for key, value in values.items():
    if key in old:
        assert old[key] == value
    else:
        old[key] = value
c.write(c.D / "CANDIDATES157.json", old)
print("candidate definitions registered; stage admission remains chronological")
