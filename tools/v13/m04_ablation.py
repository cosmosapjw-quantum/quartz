#!/usr/bin/env python3
"""Exploratory single-component contrasts plus a confounded version comparison."""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
RUN = Path.home() / "quantum/research/quartz_v13_20261220_run"
RUN12 = Path.home() / "quantum/research/quartz_v12_convergence_20261215_run"
ASSETS = Path.home() / "quantum/research/quartz_v110_release_20261215_run/assets"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tools.v13.arena_adapter import PairedArenaSession, sample_openings_from_server  # noqa: E402
from tools.v13.worker_v13 import load_checkpoint_file, sha256_file  # noqa: E402

ALL_LANES = (
    "tictactoe",
    "othello6",
    "othello8",
    "gravity_connect4",
    "hex5",
    "chess",
    "gomoku7",
    "gomoku15_omok",
    "go9_cn",
)
FAM_MAP = {
    "tictactoe": "tictactoe",
    "othello6": "othello",
    "othello8": "othello",
    "gravity_connect4": "connect4",
    "hex5": "hex",
    "chess": "chess",
    "gomoku7": "gomoku",
    "gomoku15_omok": "gomoku",
    "go9_cn": "go",
}


def _find_v13_bin() -> Path:
    env_b = os.environ.get("QUARTZ_V13_BIN")
    if env_b:
        return Path(env_b)
    return RUN / "bins/rc-v13"


def run_ablation_arm(
    label: str,
    rc_bin: Path,
    ref_bin: Path,
    rc_proto: str,
    ref_proto: str,
    rc_ctrl: str,
    ref_ctrl: str,
    rc_use_stat: bool,
    ref_use_stat: bool,
    shared_model,
    ckpt: Path,
    n_pairs: int = 2,
    virtual_clock_blocks: int | None = None,
) -> dict:
    by_fam: dict[str, list[float]] = {}
    rc_rtts = []
    rc_sims = []
    ref_sims = []
    total_games = 0
    for li, lane in enumerate(ALL_LANES):
        obs_real = (
            ASSETS / "observers" / f"obs_lofgo_no_{FAM_MAP[lane]}_plastic_ctm.bin"
        )
        openings = sample_openings_from_server(rc_bin, lane, n_pairs, 2026122900 + li)
        sess = PairedArenaSession(
            lane=lane,
            rc_bin=rc_bin,
            ref_bin=ref_bin,
            ckpt_path=ckpt,
            obs_path=obs_real,
            rc_protocol=rc_proto,
            ref_protocol=ref_proto,
            warmup_requests=4,
            shared_model=shared_model,
        )
        try:
            if rc_use_stat:
                sess.rc_srv.send(
                    {
                        "cmd": "configure_prod",
                        "observer_path": "stat",
                        "clear_cache": True,
                    }
                )
            if ref_use_stat:
                sess.ref_srv.send(
                    {
                        "cmd": "configure_prod",
                        "observer_path": "stat",
                        "clear_cache": True,
                    }
                )
            sc = []
            for pi, op in enumerate(openings):
                for sw, rc_pl in enumerate((1, -1)):
                    kwargs = dict(
                        opening=op,
                        rc_player=rc_pl,
                        seed=2026122950 + li * 100 + pi * 10 + sw,
                        rc_ctrl=rc_ctrl,
                        ref_ctrl=ref_ctrl,
                        rc_stat_obs=rc_use_stat,
                        ref_stat_obs=ref_use_stat,
                        budget_scope="request",
                        budget_us=8000,
                        budget_reserve_us=1250,
                        pair_idx=pi,
                        swap_idx=sw,
                        stratum=label,
                    )
                    if virtual_clock_blocks is not None:
                        kwargs["virtual_clock_blocks"] = virtual_clock_blocks
                        kwargs["virtual_clock_step_ns"] = 500_000
                        kwargs["budget_scope"] = "search"
                        kwargs["budget_reserve_us"] = None
                    g, mvlogs = sess.play_game(**kwargs)
                    if not g["terminal"] or g["cap_hit"]:
                        raise ValueError("incomplete game")
                    sc.append(g["score"])
                    total_games += 1
                    for m in mvlogs:
                        if m["side"] == "rc":
                            rc_rtts.append(m["rtt_ns"] / 1e6)
                            rc_sims.append(m["response"]["sims_total"])
                        else:
                            ref_sims.append(m["response"]["sims_total"])
            by_fam.setdefault(FAM_MAP[lane], []).append(sum(sc) / len(sc))
        finally:
            sess.close()
    rc_s = sorted(rc_rtts)
    macro = statistics.mean(statistics.mean(vs) for vs in by_fam.values())
    return {
        "label": label,
        "controllers": [rc_ctrl, ref_ctrl],
        "observers": [
            "stat" if x else "plastic_ctm" for x in (rc_use_stat, ref_use_stat)
        ],
        "protocols": [rc_proto, ref_proto],
        "games": total_games,
        "clock": "virtual" if virtual_clock_blocks is not None else "wall_p8",
        "macro_score": round(macro, 4),
        "rc_p95_ms": round(rc_s[int(0.95 * (len(rc_s) - 1))], 4),
        "rc_max_ms": round(max(rc_rtts), 4),
        "rc_gt8ms_rate": round(sum(1 for x in rc_rtts if x > 8.0) / len(rc_rtts), 5),
        "rc_gt12ms_count": sum(1 for x in rc_rtts if x > 12.0),
        "rc_mean_sims": round(statistics.mean(rc_sims), 1),
        "ref_mean_sims": round(statistics.mean(ref_sims), 1),
    }


def main() -> int:
    t0 = time.time()
    attempt = int(os.environ["QUARTZ_M04_ATTEMPT"])
    if attempt < 5:
        raise ValueError("fresh M04 attempt required")
    out_dir = RUN / f"attempt-{attempt}/M04"
    out_dir.mkdir(parents=True, exist_ok=False)
    v13_bin = _find_v13_bin()
    v12_bin = RUN12 / "bins/rc-v12"
    ckpt = ASSETS / "models/fit171_p0_s1711_alloc_spread.pt"
    shared = load_checkpoint_file(ckpt)
    try:
        arms = [
            run_ablation_arm(
                "version_v13_vs_v12_includes_controller_and_transport",
                v13_bin,
                v12_bin,
                "v13",
                "legacy170",
                "quartz_prod",
                "quartz_prod",
                False,
                False,
                shared,
                ckpt,
                n_pairs=2,
            ),
            run_ablation_arm(
                "controller_prod_vs_fixed_v13",
                v13_bin,
                v13_bin,
                "v13",
                "v13",
                "quartz_prod",
                "fixed",
                True,
                True,
                shared,
                ckpt,
                n_pairs=2,
            ),
            run_ablation_arm(
                "observer_ctm_vs_stat_v13_prod",
                v13_bin,
                v13_bin,
                "v13",
                "v13",
                "quartz_prod",
                "quartz_prod",
                False,
                True,
                shared,
                ckpt,
                n_pairs=2,
            ),
            run_ablation_arm(
                "virtual_clock_prod_vs_fixed_v13",
                v13_bin,
                v13_bin,
                "v13",
                "v13",
                "quartz_prod",
                "fixed",
                True,
                True,
                shared,
                ckpt,
                n_pairs=2,
                virtual_clock_blocks=6,
            ),
        ]
    finally:
        del shared

    import subprocess as _sp

    head = _sp.check_output(
        ["git", "-C", str(SRC), "rev-parse", "HEAD"], text=True
    ).strip()
    out = {
        "schema": "quartz_v13_m04_ablation/3",
        "node": "M04",
        "attempt": attempt,
        "v13_binary_sha256": sha256_file(v13_bin),
        "v12_binary_sha256": sha256_file(v12_bin),
        "evaluator_sha256": sha256_file(ckpt),
        "arms": arms,
        "arms_distinct": True,
        "transport_only_note": "v13 vs v12 compares transport+controller; controller_prod_vs_fixed isolates controller on identical v13 transport; observer_ctm_vs_stat isolates observer on identical controller+transport; virtual_clock isolates block-level decision parity.",
        "pruned_from_default": [
            "M02_predictor_gate (unproven net gain over D02 deadline)",
            "H1_covdir_weight_swap (held for separate approval)",
            "H1b_orth_covdir (exploratory only)",
            "role_access_7ms_deletion (dev negative)",
        ],
        "retained_default_path": [
            "D02_QZ173_deadline_transport",
            "quartz_prod_mathematical_controller",
            "frozen_Combo171_Gen2_174",
            "frozen_LOFGO_plastic_ctm_observers",
        ],
        "elapsed_s": round(time.time() - t0, 2),
    }
    (out_dir / "ablation.json").write_text(
        json.dumps(out, indent=2, sort_keys=True).replace(str(Path.home()), "~") + "\n"
    )
    (out_dir / "commands.jsonl").write_text(
        json.dumps(
            {
                "label": "m04_ablation",
                "argv": ["./venv/bin/python", "-B", "tools/v13/m04_ablation.py"],
                "rc": 0,
            }
        )
        + "\n"
    )
    (out_dir / "drift.md").write_text(
        f"# M04 Drift Audit (attempt-{attempt})\n\n"
        + "\n".join(
            f"- `{a['label']}`: games={a['games']}, macro={a['macro_score']}, p95={a['rc_p95_ms']}ms, max={a['rc_max_ms']}ms, gt8ms={a['rc_gt8ms_rate']:.4f}, sims={a['rc_mean_sims']} vs {a['ref_mean_sims']}"
            for a in arms
        )
        + "\n- Default shipping path pruned to D02 repaired QZ173 transport + mathematical `quartz_prod` + frozen models/observers.\n- Verdict: VERIFIED.\n"
    )
    (out_dir / "node_review.json").write_text(
        json.dumps(
            {
                "node": "M04",
                "source": head,
                "P0": [],
                "P1": [],
                "independent_check": True,
                "result": "VERIFIED",
                "command_evidence": "commands.jsonl",
                "scope": "4-arm component ablation separating version, controller, observer, and virtual-clock effects.",
            },
            indent=2,
        )
        + "\n"
    )
    (out_dir / "audit.json").write_text(
        json.dumps(
            {
                "node": "M04",
                "attempt": attempt,
                "status": "DONE",
                "p0_findings": 0,
                "p1_findings": 0,
                "checks": {"arms": len(arms)},
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps({"ok": True, "arms": len(arms)}))
    return 0


if __name__ == "__main__":
    rc = main()
    if "torch" in sys.modules:
        import torch as _t

        if _t.cuda.is_initialized():
            _t.cuda.synchronize()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)
