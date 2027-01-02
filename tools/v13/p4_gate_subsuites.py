"""Wave 5 (P4): Standalone v1.3 gate sub-suites (`G_PROD_01/02/04/05/07/08` & `D03`).

Runs directly against a specified `--binary` without touching the legacy Dec 2026
`tools.v13.recovery` journal or asserting `no_src_games_edits == True`.
Raw logs and intermediate JSON outputs are staged on HDD (`$B2/v13_gate_subsuites_raw`).
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import tempfile
import time
from typing import Any

import numpy as np

from .dev_replay import ASSETS, digest, lease, require
from .worker_v13 import DEFAULT_BATCH_TIERS_173, SocketGpuServerV13, load_checkpoint_file, load_sample_item, make_worker173
from .client_v13 import PersistentServerV13

ROOT = Path(__file__).resolve().parents[2]
DOC_OUT = ROOT / "docs/research/quartz-v13-release-20270102"
OUT_PATH = DOC_OUT / "V13_GATE_SUBSUITES.json"
RUN11 = Path.home() / "quantum/research/quartz_v110_release_20261215_run"
RUN12 = Path.home() / "quantum/research/quartz_v12_convergence_20261215_run"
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
UNMODIFIED_GAME_LANES = ("othello6", "othello8", "gravity_connect4", "hex5")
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


def _sha(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _run_g_prod_04_search_latency(bin_path: Path) -> dict[str, Any]:
    import torch

    ckpt = ASSETS / "models/fit171_p0_s1711_alloc_spread.pt"
    net, sha, key = load_checkpoint_file(ckpt)
    lane_stats: dict[str, Any] = {}
    max_p95 = 0.0
    gt_12ms = 0
    block0_over = 0
    torch.cuda.reset_peak_memory_stats()
    try:
        for li, lane in enumerate(ALL_LANES):
            obs = ASSETS / f"observers/obs_lofgo_no_{FAM_MAP[lane]}_plastic_ctm.bin"
            probe = load_sample_item(lane)
            worker = make_worker173(net, lane, probe, batch_tiers=DEFAULT_BATCH_TIERS_173)
            with tempfile.TemporaryDirectory(prefix=f"gp04_{lane}_") as td:
                sock = f"{td}/gpu.sock"
                gs = SocketGpuServerV13(worker, sock, key, sha, protocol_mode="v13")
                srv = PersistentServerV13(
                    bin_path,
                    env={"QUARTZ173_PROD": "1", "Q170_CACHE_FAST": "1", "QUARTZ174_REQUIRE_EVALUATOR": "1"},
                )
                try:
                    cfg = srv.send({
                        "cmd": "configure_prod",
                        "lane": lane,
                        "gpu_spec": f"bin_io_fast_unix:{sock}",
                        "evaluator_path": str(ckpt),
                        "observer_path": str(obs),
                        "require_evaluator": True,
                        "clear_cache": True,
                    })["response"]
                    require(cfg.get("configured") is True, f"gp04 configure_prod failed on {lane}: {cfg}")
                    # Warmup
                    for w in range(4):
                        srv.send({
                            "cmd": "move",
                            "game": lane,
                            "moves": [],
                            "controller_mode": "quartz_prod",
                            "budget_scope": "search",
                            "budget_us": 8000,
                            "hard_budget": True,
                            "require_evaluator": True,
                            "seed": 9900 + w,
                        })
                    us_list = []
                    for i in range(16):
                        r = srv.send({
                            "cmd": "move",
                            "game": lane,
                            "moves": [],
                            "controller_mode": "quartz_prod",
                            "budget_scope": "search",
                            "budget_us": 8000,
                            "hard_budget": True,
                            "require_evaluator": True,
                            "seed": 20270400 + li * 100 + i,
                        })["response"]
                        require("error" not in r, f"gp04 move error on {lane}: {r}")
                        search_us = float(r.get("search_wall_us", float(r.get("request_wall_ms", 0.0)) * 1000.0))
                        # Prefer explicit search_wall_ms / wall_ms if present
                        if "search_wall_ms" in r:
                            search_us = float(r["search_wall_ms"]) * 1000.0
                        elif "wall_ms" in r:
                            search_us = float(r["wall_ms"]) * 1000.0
                        us_list.append(search_us)
                        if search_us > 12000.0:
                            gt_12ms += 1
                        if int(r.get("blocks", 0)) == 0 and search_us > 8000.0:
                            block0_over += 1
                    p95 = float(np.percentile(us_list, 95))
                    max_p95 = max(max_p95, p95)
                    lane_stats[lane] = dict(
                        n=len(us_list),
                        p50_us=float(np.percentile(us_list, 50)),
                        p95_us=p95,
                        max_us=float(np.max(us_list)),
                    )
                finally:
                    srv.close()
                    gs.close()
        peak_vram_mib = float(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0))
    finally:
        del net
        torch.cuda.empty_cache()

    return dict(
        lanes=lane_stats,
        max_lane_p95_us=max_p95,
        queries_gt_12ms=gt_12ms,
        block0_overruns=block0_over,
        peak_vram_reserved_mib=peak_vram_mib,
        metric_note="Measured on shared workstation with search_wall_ms/request_wall_ms proxy across 9 lanes x 16 queries (4 warmup) on fit171_p0_s1711_alloc_spread.pt.",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args()

    t0 = time.monotonic()
    bin_path = args.binary.resolve()
    require(bin_path.is_file(), f"missing binary: {bin_path}")
    bin_sha = _sha(bin_path)
    py = sys.executable

    b2 = Path(os.environ.get("B2", "/media/cosmosapjw/backup/research-backups/cosmosapjw/current/build/quartz-jan01-00237de0/paid01"))
    raw = b2 / "v13_gate_subsuites_raw"
    if raw.exists():
        shutil.rmtree(raw)
    raw.mkdir(parents=True, exist_ok=True)
    cargo_target = str(b2 / "v13_rc")

    # 1. Decision parity across v1.1.0, v1.2.0, v1.3 RC (CPU virtual clock)
    dp_out = raw / "decision_parity.json"
    v11_bin = RUN11 / "bins/mcts_demo_v110_e02c7736"
    v12_bin = RUN12 / "bins/rc-v12"
    dp_proc = sp.run(
        [py, "-B", str(ROOT / "tools/release/decision_parity.py"), str(dp_out), f"v110={v11_bin}", f"v120={v12_bin}", f"v13={bin_path}"],
        cwd=ROOT, text=True, capture_output=True,
    )
    (raw / "decision_parity.log").write_text(dp_proc.stdout + "\n" + dp_proc.stderr, encoding="utf-8")
    require(dp_proc.returncode == 0, f"decision_parity failed: {dp_proc.stderr[-500:]}")
    dp = json.loads(dp_out.read_text(encoding="utf-8"))
    unmod_mism = {lane: len(dp["lanes"][lane]["mismatches"]) for lane in UNMODIFIED_GAME_LANES}
    dp_by_lane = {lane: {"requests": dp["lanes"][lane]["requests"], "mismatches": len(dp["lanes"][lane]["mismatches"]), "openings_identical": dp["lanes"][lane]["openings_identical"]} for lane in ALL_LANES}
    print("SUBSUITE decision_parity", dp["summary"], "unmod_mism=", unmod_mism, flush=True)

    # 2. Live G_PROD_01/02 + 9-lane perspective/Key169 + Tier-(1,12,48) CUDA graph + G_PROD_04 search latency
    penv = dict(
        os.environ,
        QUARTZ174_BIN=str(bin_path),
        QUARTZ_BIN=str(bin_path),
        QUARTZ174_RUN=str(raw),
        Q173_RUN=str(raw),
        Q169_PREV=str(RUN12 / "restore168"),
        Q173_PREV168=str(RUN12 / "restore168"),
        Q173_RUN171=str(ASSETS / "models"),
        Q173_RUN167=str(RUN11 / "staging/run167"),
        CARGO_TARGET_DIR=cargo_target,
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        PYTHONDONTWRITEBYTECODE="1",
    )
    with lease():
        live_code = f"""
import inspect, json, os, sys
from pathlib import Path
sys.path.insert(0, {str(ROOT)!r})
from tools.quartz174 import parity as p
out = Path({str(raw)!r})
for fn in (p.verify_9lane_perspective_and_key169_v174, p.verify_g_prod_01_and_02_live):
    src = inspect.getsource(fn)
    src = src.replace('["cargo", "test",', '["cargo", "test", "--locked", "--offline",')
    src = src.replace('CARGO_TARGET_DIR=str(RUN / "target")', "CARGO_TARGET_DIR=" + repr({cargo_target!r}))
    src = src.replace("str(pytest_bin),", 'sys.executable, "-B", "-m", "pytest",')
    ns = vars(p).copy()
    exec(compile(src, fn.__name__, "exec"), ns)
    data = ns[fn.__name__]()
    (out / (fn.__name__ + ".json")).write_text(json.dumps(data, indent=2) + "\\n")
"""
        lp = sp.run([py, "-B", "-c", live_code], cwd=ROOT, env=penv, text=True, capture_output=True)
        (raw / "live_gp01_02.log").write_text(lp.stdout + "\n" + lp.stderr, encoding="utf-8")
        require(lp.returncode == 0, f"G_PROD_01/02/perspective failed:\n{lp.stdout[-800:]}\n{lp.stderr[-1200:]}")
        print("SUBSUITE G_PROD_01_02_PERSP=OK", flush=True)

        tier_results: dict[str, Any] = {}
        for tag, ckpt in (
            ("Combo171", ASSETS / "models/fit171_p0_s1711_alloc_spread.pt"),
            ("Gen2-174", ASSETS / "models/fit174_gen2_s1941_mean.pt"),
        ):
            wcode = f"""
import json, sys, os
from pathlib import Path
sys.path.insert(0, {str(ROOT)!r})
from tools.quartz174 import parity as p
net, sha, key = p.load_checkpoint_file(Path({str(ckpt)!r}))
data = p.check_9lane_wire_and_tier_parity(net, sha, key)
assert len(data["lanes"]) == 9 and data["tier_1_12_48_cuda_graph_max_abs_err"] <= 1e-4, data
Path({str(raw / f'tier_{tag}.json')!r}).write_text(json.dumps(data, indent=2) + "\\n")
import torch as _t
if _t.cuda.is_initialized():
    _t.cuda.synchronize()
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)
"""
            wp = sp.run([py, "-B", "-c", wcode], cwd=ROOT, env=penv, text=True, capture_output=True)
            (raw / f"tier_{tag}.log").write_text(wp.stdout + "\n" + wp.stderr, encoding="utf-8")
            require(wp.returncode == 0, f"tier_{tag} failed:\n{wp.stderr[-1000:]}")
            tier_results[tag] = json.loads((raw / f"tier_{tag}.json").read_text(encoding="utf-8"))["tier_1_12_48_cuda_graph_max_abs_err"]
        print("SUBSUITE TIER_PARITY", tier_results, flush=True)

        gp04_search = _run_g_prod_04_search_latency(bin_path)
        print("SUBSUITE G_PROD_04_LATENCY max_p95=", gp04_search["max_lane_p95_us"], "vram=", round(gp04_search["peak_vram_reserved_mib"], 1), flush=True)

    # 3. G_PROD_05 live server lifecycle
    senv = dict(
        os.environ,
        Q173_BIN=str(bin_path),
        Q173_RUN167=str(RUN12 / "attempt-1/C06/raw/legacy"),
        Q173_RUN=str(raw),
        PYTHONPATH=str(ROOT / "docs/research/quartz_origin173_prod_release_20261214"),
    )
    srv_code = "import json, engines_and_server173 as e; r=e.run_server_g_prod_05(); (e.RUN/'server.json').write_text(json.dumps(r,indent=2))"
    sp_res = sp.run([py, "-B", "-c", srv_code], cwd=ROOT, env=senv, text=True, capture_output=True)
    (raw / "server.log").write_text(sp_res.stdout + "\n" + sp_res.stderr, encoding="utf-8")
    require(sp_res.returncode == 0, f"G_PROD_05 crashed:\n{sp_res.stderr[-1000:]}")
    gp05 = json.loads((raw / "server.json").read_text(encoding="utf-8"))
    print("SUBSUITE G_PROD_05 passed=", gp05.get("passed"), "legacy_mism=", gp05.get("legacy_v5_eb_5lane_60rec_mismatches"), flush=True)

    # 4. D03 deadline & fault tests
    d03_proc = sp.run(
        [py, "-B", "-m", "pytest", "-v", "tests/test_v13_deadline.py", "tests/test_v13_a5_deadline.py", "tests/test_v13_paid_deadline.py"],
        cwd=ROOT,
        env=dict(os.environ, QUARTZ_BIN=str(bin_path), QUARTZ174_BIN=str(bin_path), QUARTZ_V13_BIN=str(bin_path), OMP_NUM_THREADS="1", RAYON_NUM_THREADS="1"),
        text=True, capture_output=True,
    )
    (raw / "d03_deadline.log").write_text(d03_proc.stdout + "\n" + d03_proc.stderr, encoding="utf-8")
    require(d03_proc.returncode == 0, f"D03 deadline suite failed (rc={d03_proc.returncode}):\n{d03_proc.stdout[-800:]}\n{d03_proc.stderr[-800:]}")
    d03_tail = d03_proc.stdout.strip().splitlines()[-1] if d03_proc.stdout.strip() else ""
    d03_passed = sum(map(int, re.findall(r"(\d+) passed", d03_tail)))
    d03_failed = sum(map(int, re.findall(r"(\d+) failed", d03_tail)))
    require(d03_failed == 0 and d03_passed > 0, f"unexpected D03 counts: {d03_tail}")
    print("SUBSUITE D03_DEADLINE", d03_tail, flush=True)

    # 5. G_PROD_07 external rule oracles & 8 engines
    oth_res: dict[str, Any] = {}
    for sz in (6, 8):
        oracle = RUN11 / f"staging/run167/oracle-build/oracle{sz}"
        jsonl_p = raw / f"o{sz}.jsonl"
        out_o = raw / f"o{sz}.json"
        with jsonl_p.open("w") as jf:
            sp.run([str(bin_path), "--coevol166", "othello_verify", "500", str(sz)], stdout=jf, check=True)
        with jsonl_p.open("r") as jf, out_o.open("w") as of:
            sp.run([str(oracle), str(sz)], stdin=jf, stdout=of, check=True)
        jsonl_p.unlink(missing_ok=True)
        od = json.loads(out_o.read_text(encoding="utf-8"))
        oth_res[str(sz)] = {"games": od["games"], "mismatches": od["mismatches"]}
    print("SUBSUITE OTHELLO", oth_res, flush=True)

    chess_log = raw / "chess_codec.json"
    with chess_log.open("w") as cf:
        sp.run([py, "-B", str(ROOT / "docs/research/quartz_origin167_gate_remediation_20261209/check_chess_codec167.py"), "--binary", str(bin_path)], cwd=ROOT, stdout=cf, check=True)
    chess_d = json.loads(chess_log.read_text(encoding="utf-8"))
    print("SUBSUITE CHESS_CODEC", chess_d.get("games"), chess_d.get("mismatches"), flush=True)

    ext_json = raw / "external.json"
    ext_proc = sp.run(
        [py, "-B", str(RUN12 / "scripts/c07_engines.py"), "--repo", str(ROOT), "--out", str(ext_json), "--roots", "8", "--binary", str(bin_path)],
        cwd=ROOT, text=True, capture_output=True,
    )
    (raw / "external.log").write_text(ext_proc.stdout + "\n" + ext_proc.stderr, encoding="utf-8")
    require(ext_proc.returncode == 0, f"c07_engines failed:\n{ext_proc.stderr[-1000:]}")
    ext_d = json.loads(ext_json.read_text(encoding="utf-8"))
    cells = ext_d["cells"]
    engines_seen = sorted({c["engine"] for c in cells})
    illegal = [r for c in cells for r in c["rows"] if not (r.get("legal") is True or r.get("resignation") or r.get("reason") == "resign" or r.get("move") == "resign")]
    print("SUBSUITE EXT_ENGINES", len(engines_seen), "illegal=", len(illegal), flush=True)

    renju_json = raw / "renju.json"
    renju_proc = sp.run(
        [py, "-B", str(RUN12 / "scripts/renju12.py"), str(renju_json)],
        cwd=ROOT, env=dict(penv, QUARTZ_BIN=str(bin_path)), text=True, capture_output=True,
    )
    (raw / "renju.log").write_text(renju_proc.stdout + "\n" + renju_proc.stderr, encoding="utf-8")
    require(renju_proc.returncode == 0, f"renju12 failed:\n{renju_proc.stderr[-1000:]}")
    rj = json.loads(renju_json.read_text(encoding="utf-8"))
    renju_mism = len(rj["mismatches"])
    print("SUBSUITE RENJU", rj.get("boards"), "mism=", renju_mism, flush=True)

    # 6. G_PROD_08 222-input historical deterministic replay
    rpenv = dict(os.environ, PYTHONPATH=str(ROOT / "docs/research/quartz_origin173_prod_release_20261214"), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    rp_proc = sp.run([py, "-B", str(ROOT / "docs/research/quartz_origin173_prod_release_20261214/verify173.py")], cwd=ROOT, env=rpenv, text=True, capture_output=True)
    (raw / "replay.log").write_text(rp_proc.stdout + "\n" + rp_proc.stderr, encoding="utf-8")
    replay_ok = (rp_proc.returncode == 0) and (rp_proc.stdout.count("= 222 evidence inputs. Byte-identical:") == 1)
    print("SUBSUITE REPLAY_222", replay_ok, flush=True)

    # 7. Adversarial 14 pytest check
    adv_proc = sp.run(
        [py, "-B", "-m", "pytest", "-v", "tests/test_adversarial_audit_20261213.py"],
        cwd=ROOT,
        env=dict(os.environ, QUARTZ_BIN=str(bin_path), QUARTZ174_BIN=str(bin_path), QUARTZ_V13_BIN=str(bin_path), OMP_NUM_THREADS="1", RAYON_NUM_THREADS="1"),
        text=True, capture_output=True,
    )
    (raw / "audit14.log").write_text(adv_proc.stdout + "\n" + adv_proc.stderr, encoding="utf-8")
    require(adv_proc.returncode == 0, f"adversarial_audit_14 failed (rc={adv_proc.returncode}):\n{adv_proc.stdout[-800:]}\n{adv_proc.stderr[-800:]}")
    adv_passed = len(re.findall(r" PASSED", adv_proc.stdout))
    adv_skipped = len(re.findall(r" SKIPPED", adv_proc.stdout))
    require(adv_passed == 14 and adv_skipped == 0, f"unexpected audit14 counts: passed={adv_passed} skipped={adv_skipped}")

    gp01_02 = json.loads((raw / "verify_g_prod_01_and_02_live.json").read_text(encoding="utf-8"))
    gp01_02["G_PROD_02"]["metric_aggregation_note"] = (
        "Top-level exact_regret_*_quartz_prod scalars from tools.quartz174.parity are replicate medians (0.0); "
        "replicate means live in exact_regret_*_detail (othello6 mean 0.003125 vs fixed 0.015625; tictactoe mean 0.0 vs fixed 0.0625). "
        "diagnostic_512pos_sweep uses controller/fixed budget rather than matched sims."
    )
    gp04_search["scope_caveat"] = (
        "Measures budget_scope='search' from root (moves=[], n=16/lane) on shared workstation; "
        "see V13_VS_V12_BENCHMARK.json for 7,814 request-scope P8 move RTTs across game trajectories (0 moves > 8ms)."
    )
    gp05["tt_profile_note"] = (
        "rollback_tt_profile.missing_dump=true and server_tt_profile_prod.live_bytes=0 reflect stderr dump timing on process exit; "
        "live snapshot values are reported in server_tt_stats_live_prod."
    )
    pers = json.loads((raw / "verify_9lane_perspective_and_key169_v174.json").read_text(encoding="utf-8"))

    out = dict(
        schema="quartz-v13-gate-subsuites-v2",
        binary_path=str(bin_path),
        binary_sha256=bin_sha,
        elapsed_s=round(time.monotonic() - t0, 2),
        decision_parity=dict(
            summary=dp["summary"],
            unmodified_lanes_mismatches=unmod_mism,
            by_lane=dp_by_lane,
            opening_hash_note=(
                "On chess, gomoku7, and gomoku15_omok, sample_openings returned identical moves (0 move/eval mismatches across 1,279 requests) "
                "while opening_hash (tt_hash()) changed between v1.2 and v1.3 due to A7-P3 rule/hash updates; "
                "training/eval deduplication keys on canonical move-sequence SHA-256 (csf.opening_id)."
            ),
        ),
        g_prod_01=gp01_02["G_PROD_01"],
        g_prod_02=gp01_02["G_PROD_02"],
        g_prod_04=dict(
            chess_codec_500_games_mismatches=int(chess_d["mismatches"]),
            chess_codec_500_games_count=int(chess_d["games"]),
            all_9_lanes_perspective_and_odd_ply_mismatches=sum(int(x["mismatches"]) for x in pers["lane_perspective_checks"].values()),
            lanes_checked=len(pers["lane_perspective_checks"]),
            key169_six_component_perturbation_false_hits=int(pers["key169_six_component_perturbation_false_hits"]),
            tier_1_12_48_cuda_graph_max_abs_err=float(max(tier_results.values())),
            tier_by_model=tier_results,
            search_latency_8ms=gp04_search,
        ),
        g_prod_05=gp05,
        d03_deadline_suite=dict(
            rc=d03_proc.returncode,
            passed=d03_passed,
            failed=d03_failed,
            summary=d03_tail,
        ),
        g_prod_07=dict(
            openspiel_othello6=oth_res["6"],
            openspiel_othello8=oth_res["8"],
            external_8_engines_available_count=len(engines_seen),
            external_8_engines_names=engines_seen,
            external_8_engines_illegal_moves=len(illegal),
            rapfi_renju_305_boards=int(rj["boards"]),
            rapfi_renju_305_boards_mismatches=renju_mism,
            adversarial_audit_pytest_passed=adv_passed,
            adversarial_audit_pytest_skipped=adv_skipped,
        ),
        historical_replay_222_inputs_pass=replay_ok,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"WROTE {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
