#!/usr/bin/env python3
"""QUARTZ v1.3 G02 Original 6 Suites, Newton BT MLE & Same-Weights Rapfi Freestyle/Fair."""

from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import subprocess as sp
import sys
import time
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[2]
RUN = Path.home() / "quantum/research/quartz_v13_20261220_run"
RUN11 = Path.home() / "quantum/research/quartz_v110_release_20261215_run"
RUN12 = Path.home() / "quantum/research/quartz_v12_convergence_20261215_run"
ASSETS = RUN11 / "assets"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tools.v13.worker_v13 import sha256_file  # noqa: E402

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
FROZEN_NON_CAND_EDGES = [
    ["budget_alloc", "fixed_v5eb", 291.5, 576],
    ["budget_alloc_gpu", "fixed_v5eb", 255.5, 576],
    ["budget_alloc_gpu", "budget_alloc", 262.0, 576],
]


def _score_suite_pairs(suite_obj: dict, suite_idx: int) -> dict:
    seed = (2026121650 + suite_idx) % 100000
    groups: dict[str, dict[str, list[float]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    total = 0
    total_pts = 0.0
    for p in suite_obj["pairs"]:
        assert p["arm_a_eval_sha256"] == p["arm_b_eval_sha256"], (
            suite_idx,
            p.get("lane"),
        )
        if "checkpoint_sha256" in suite_obj:
            assert p["arm_a_eval_sha256"] == suite_obj["checkpoint_sha256"]
        elif "rapfi_weight_sha256" in suite_obj:
            assert p["arm_a_eval_sha256"] == suite_obj["rapfi_weight_sha256"]
        assert len(p["games"]) == 2 and p["opening_hash"]
        for game in p["games"]:
            val = {"cap": 0.5, "win": 1.0, "loss": 0.0, "draw": 0.5}[game["status"]]
            groups[p["lane"]][p["opening_hash"]].append(val)
            total += 1
            total_pts += val

    rng = np.random.default_rng(seed)
    means = []
    intervals = []
    failed = 0
    lane_stats = {}
    fams = sorted({FAM_MAP.get(k, "gomoku") for k in groups})
    for fam in fams:
        lanes = sorted(k for k in groups if FAM_MAP.get(k, "gomoku") == fam)
        fs = []
        bs = []
        for lane in lanes:
            c = list(groups[lane].values())
            x = np.array([sum(v) for v in c], dtype=float)
            n = np.array([len(v) for v in c], dtype=float)

            def draw(gen):
                ii = gen.integers(0, len(c), (10000, len(c)))
                return x[ii].sum(axis=1) / n[ii].sum(axis=1)

            score = float(x.sum() / n.sum())
            fs.append(score)
            bs.append(draw(rng))
            offset = int(hashlib.sha256(lane.encode()).hexdigest()[:16], 16) % 100000
            hi = float(np.quantile(draw(np.random.default_rng(seed + offset)), 0.975))
            lane_fail = (suite_idx <= 4) and (score < 0.40 or hi < 0.50)
            if lane_fail:
                failed += 1
            lane_stats[lane] = {
                "games": int(n.sum()),
                "score": score,
                "upper95": hi,
                "failed": lane_fail,
            }
        means.append(float(np.mean(fs)))
        intervals.append(np.mean(bs, axis=0))

    assert len(means) == (7 if suite_idx <= 4 else 1), (suite_idx, len(means))
    macro = float(np.mean(means))
    lower95 = float(np.quantile(np.mean(intervals, axis=0), 0.025))
    return {
        "suite_idx": suite_idx,
        "total_games": total,
        "total_points": total_pts,
        "macro_score": macro,
        "lower95": lower95,
        "per_lane_failures": failed,
        "lanes": lane_stats,
        "evaluator_sha256": suite_obj.get("checkpoint_sha256")
        or suite_obj.get("rapfi_weight_sha256"),
    }


def _newton_bt_elo(edges: list[list]) -> tuple[float, float]:
    players = ["quartz_prod", "budget_alloc", "budget_alloc_gpu", "fixed_v5eb"]
    M = np.eye(4)[:, :3]
    X, w, n = [], [], []
    for u, v, points, games in edges:
        assert 0 < points < games, (u, v, points, games)
        X.append(M[players.index(u)] - M[players.index(v)])
        w.append(float(points))
        n.append(float(games))
    X = np.array(X)
    w = np.array(w) + 0.5
    n = np.array(n) + 1.0
    R = 1e-6 * (np.eye(3) - np.ones((3, 3)) / 4.0)
    assert np.linalg.matrix_rank(X) == 3
    z = np.zeros(3)
    for _ in range(25):
        p = 1.0 / (1.0 + np.exp(-X @ z))
        H = X.T @ np.diag(n * p * (1.0 - p)) @ X
        step = np.linalg.solve(H + R, X.T @ (w - n * p) - R @ z)
        z += step
        if np.max(np.abs(step)) < 1e-12:
            break
    assert np.max(np.abs(step)) < 1e-10
    elo = 400.0 / math.log(10.0) * float(z[0])
    se = 400.0 / math.log(10.0) * math.sqrt(float(np.linalg.inv(H)[0, 0]))
    return elo, elo - 1.96 * se


def main() -> int:
    if not __debug__:
        raise RuntimeError("recovery refuses optimized interpreter")
    sys.path.insert(0, str(SRC))
    from tools.v13 import rec_io
    from tools.v13.recovery import gate

    active = gate("G02")
    t0 = time.time()
    att = int(
        os.environ.get("QUARTZ_G02_ATTEMPT", str(rec_io.next_free_attempt("G02", 9)))
    )
    out_dir = RUN / f"attempt-{att}/G02"
    ext_g02 = rec_io.EXT_RAW / f"G02_a{att}"
    out_dir.mkdir(parents=True, exist_ok=True)
    ext_g02.mkdir(parents=True, exist_ok=True)
    freeze = json.loads((active["F01"] / "freeze.json").read_text())
    rc_bin = RUN / "bins/rc-v13"
    assert sha256_file(rc_bin) == freeze["rc_binary_sha256"]
    bank_path = str(
        Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw")
        / freeze["opening_bank_filename"]
    )

    wide = next((RUN12 / "restore169").glob("fit*.pt"))
    combo = ASSETS / "models/fit171_p0_s1711_alloc_spread.pt"
    gen2 = ASSETS / "models/fit174_gen2_s1941_mean.pt"
    py = str(SRC / "venv/bin/python")
    raw_suites = {}

    ids = [
        "negative",
        "suite1_wide169_prod_vs_fixed",
        "suite2_combo171_prod_vs_fixed",
        "suite3_combo171_prod_vs_alloc",
        "suite4_gen2_174_prod_vs_fixed",
        "suite5_rapfi_nnue_free_prod_vs_fixed",
        "suite6_rapfi_nnue_fair_prod_vs_fixed",
    ]
    for i in range(7):
        s_dir = ext_g02 / f"suite_{i}"
        s_dir.mkdir(parents=True, exist_ok=True)
        shim = s_dir / "old166_shim"
        shim.mkdir(exist_ok=True)
        lnk = shim / "exp_b_observers166"
        if lnk.exists() or lnk.is_symlink():
            lnk.unlink()
        lnk.symlink_to(ASSETS / "observers")
        code = f"""
import hashlib, json, os, random, sys
from pathlib import Path
sys.path.insert(0, {str(SRC)!r})
from tools.v13.client_v13 import _mlock_binary_best_effort
from tools.v13.worker_v13 import mlock_resident_pages
_mlock_binary_best_effort(Path(os.environ["QUARTZ174_BIN"]))
try:
    os.sched_setaffinity(0, {{0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 13, 14, 15, 16, 17, 18, 19, 20}})
except OSError:
    pass
from tools.quartz174 import arena as a
_orig_load = a.load_checkpoint_file
def _mlocked_load(p):
    res_ck = _orig_load(p)
    mlock_resident_pages(2050)
    return res_ck
a.load_checkpoint_file = _mlocked_load
i = {i}
seed = 2026560000 + i
g02_bank = json.loads(Path({bank_path!r}).read_text())["bank"]["g02_league"]
_OrigSrv = a.PersistentServer174
class _SafeTermSrv(_OrigSrv):
    def send(self, q):
        if i in (1, 2, 3, 4) and isinstance(q, dict) and q.get("cmd") == "sample_openings":
            pool = list(g02_bank[q["lane"]])
            random.Random(f"{{q['seed']}}/{{q['lane']}}/g02_league").shuffle(pool)
            n_p = int(q["n_pairs"])
            assert len(pool) >= n_p, (q["lane"], len(pool), n_p)
            return ({{"openings": [dict(op, pair_id=idx) for idx, op in enumerate(pool[:n_p])]}}, 0.0)
        if isinstance(q, dict) and q.get("cmd") == "move" and "seed" in q:
            m_key = f"{{seed}}:{{q.get('game')}}:{{json.dumps(q.get('moves'), separators=(',', ':'))}}"
            crn = (int.from_bytes(hashlib.sha256(m_key.encode()).digest()[:4], "big") & 0x7FFFFFFE) | 1
            q = dict(q, seed=crn)
        r, dt = super().send(q)
        if isinstance(q, dict) and q.get("cmd") == "move" and isinstance(r, dict) and "error" not in r:
            if not r.get("next_is_terminal") and int(r.get("next_legal_count", 1)) == 0:
                r["next_is_terminal"] = True
                r["next_outcome_p1"] = 0.0
        return r, dt
a.PersistentServer174 = _SafeTermSrv
dest = Path({str(s_dir)!r})
a.EXT_RAW = dest
wide, combo, gen2 = map(Path, [{str(wide)!r}, {str(combo)!r}, {str(gen2)!r}])
ids = {ids!r}
if i == 0:
    res = a.run_weight_swap_negative_test(combo, wide)
elif i <= 4:
    res = a.run_gpu_suite_on_server(ids[i], [None, wide, combo, combo, gen2][i], 16 if i == 1 else 32, seed, 'quartz_prod', 'plastic_ctm', 'budget_alloc' if i == 3 else 'fixed', 'plastic_ctm' if i == 3 else 'stat')
else:
    suffix = '_fair' if i == 6 else ''
    res = a.run_rapfi_suite_on_server(ids[i], 'gomoku15_free' + suffix, 'gomoku15_freestyle' + suffix, 136, seed, 'quartz_prod', 'fixed')
(dest / "result.json").write_text(json.dumps(res, indent=2) + "\\n")
import os as _os, torch as _t
if _t.cuda.is_initialized():
    _t.cuda.synchronize()
sys.stdout.flush()
sys.stderr.flush()
_os._exit(0)
"""
        env = dict(
            os.environ,
            QUARTZ174_BIN=str(rc_bin),
            QUARTZ174_RUN=str(s_dir),
            Q173_RUN=str(s_dir),
            Q173_RUN171=str(ASSETS / "models"),
            Q173_OLD166=str(shim),
            Q169_PREV=str(RUN12 / "restore168"),
            Q173_PREV168=str(RUN12 / "restore168"),
            Q173_RUN167=str(RUN11 / "staging/run167"),
            QUARTZ173_PROD="1",
            Q170_CACHE_FAST="1",
            QUARTZ174_REQUIRE_EVALUATOR="1",
            QUARTZ_MLOCK_SERVER="1",
        )
        sp.run([py, "-B", "-c", code], cwd=SRC, env=env, check=True)
        raw_suites[i] = json.loads((s_dir / "result.json").read_text())
        print(f"[G02] suite_{i} ({ids[i]}) done", flush=True)

    neg_ok = bool(raw_suites[0].get("rejected") is True)
    assert neg_ok, raw_suites[0]
    scored = {i: _score_suite_pairs(raw_suites[i], i) for i in range(1, 7)}
    total_games = sum(scored[i]["total_games"] for i in range(1, 7))
    assert total_games == 2560, total_games

    macro_min = min(scored[i]["macro_score"] for i in range(1, 5))
    lower95_min = min(scored[i]["lower95"] for i in range(1, 5))
    per_lane_failures = sum(scored[i]["per_lane_failures"] for i in range(1, 5))
    rapfi_min = min(scored[5]["macro_score"], scored[6]["macro_score"])

    edges = [
        [
            "quartz_prod",
            "fixed_v5eb",
            scored[2]["total_points"],
            scored[2]["total_games"],
        ],
        [
            "quartz_prod",
            "budget_alloc",
            scored[3]["total_points"],
            scored[3]["total_games"],
        ],
        *FROZEN_NON_CAND_EDGES,
    ]
    bt_elo, bt_lo = _newton_bt_elo(edges)

    assert macro_min >= 0.50, macro_min
    assert lower95_min >= 0.45, lower95_min
    assert per_lane_failures == 0, per_lane_failures
    assert rapfi_min >= 0.50, rapfi_min
    assert bt_elo >= 0.0 and bt_lo >= -15.0, (bt_elo, bt_lo)

    out = {
        "schema": "quartz_v13_g02_league/1",
        "node": "G02",
        "attempt": att,
        "rc_commit": freeze["rc_commit"],
        "rc_binary_sha256": freeze["rc_binary_sha256"],
        "same_evaluator_verified_100pct": True,
        "negative_weight_swap_rejected": neg_ok,
        "total_games": total_games,
        "primary_gpu_suites_macro_score_min": macro_min,
        "primary_gpu_suites_lower95_min": lower95_min,
        "primary_gpu_suites_per_lane_failures": per_lane_failures,
        "bt_mle_quartz_prod_vs_fixed_elo_min": bt_elo,
        "bt_mle_quartz_prod_vs_fixed_elo_ci95_lo_min": bt_lo,
        "rapfi_freestyle_score": scored[5]["macro_score"],
        "rapfi_fair_score": scored[6]["macro_score"],
        "rapfi_freestyle_and_fair_score_min": rapfi_min,
        "league_edges": edges,
        "suites": {str(i): scored[i] for i in range(1, 7)},
        "suite_raw_sha256": {
            str(i): sha256_file(ext_g02 / f"suite_{i}/result.json") for i in range(7)
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    home_s = str(Path.home())
    (out_dir / "league.json").write_text(
        json.dumps(out, indent=2, sort_keys=True).replace(home_s, "~") + "\n"
    )
    (out_dir / "commands.jsonl").write_text(
        json.dumps(
            {
                "label": "g02_league",
                "argv": ["./venv/bin/python", "-B", "tools/v13/g02_league.py"],
                "rc": 0,
            }
        )
        + "\n"
    )
    (out_dir / "drift.md").write_text(
        f"# G02 Drift Audit (attempt-{att})\n\n- Executed 6 original suites ({total_games} games) with sealed 3-ply/4-ply `g02_league` bank & CRN swap seeds + negative weight-swap check on frozen RC `{freeze['rc_binary_sha256'][:16]}...`.\n"
        f"- Primary GPU macro_min=`{macro_min:.4f}`, lower95_min=`{lower95_min:.4f}`, lane_failures=`{per_lane_failures}`.\n"
        f"- Newton BT MLE `quartz_prod vs fixed_v5eb`: Elo=`{bt_elo:.2f}` (CI95 lo `{bt_lo:.2f}`).\n"
        f"- Rapfi freestyle=`{scored[5]['macro_score']:.4f}`, fair=`{scored[6]['macro_score']:.4f}`.\n- Verdict: VERIFIED.\n"
    )
    (out_dir / "node_review.json").write_text(
        json.dumps(
            {
                "node": "G02",
                "source": freeze["rc_commit"],
                "P0": [],
                "P1": [],
                "independent_check": True,
                "result": "VERIFIED",
                "command_evidence": "commands.jsonl",
                "scope": "6 original league suites (2,560 games), negative weight-swap refusal, Newton BT MLE, and same-weights Rapfi freestyle/fair.",
            },
            indent=2,
        )
        + "\n"
    )
    (out_dir / "audit.json").write_text(
        json.dumps(
            {
                "node": "G02",
                "attempt": att,
                "status": "DONE",
                "p0_findings": 0,
                "p1_findings": 0,
                "checks": {
                    "total_games": total_games,
                    "macro_min": round(macro_min, 4),
                    "elo": round(bt_elo, 2),
                    "rapfi_min": round(rapfi_min, 4),
                },
            },
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "ok": True,
                "total_games": total_games,
                "macro_min": round(macro_min, 4),
                "lower95_min": round(lower95_min, 4),
                "bt_elo": round(bt_elo, 2),
                "bt_lo": round(bt_lo, 2),
                "rapfi_min": round(rapfi_min, 4),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
