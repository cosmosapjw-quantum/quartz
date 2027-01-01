"""C03: Shared production search dispatch, evaluator digest, observer digest, and rollback tests."""

from pathlib import Path
import hashlib
import json
import math
import os
import subprocess

RUN_BIN = Path(
    os.environ.get(
        "QUARTZ174_BIN",
        "/home/cosmosapjw/quantum/research/quartz_origin174_production_run/target/release/mcts_demo",
    )
)
OLD166 = Path(
    "/home/cosmosapjw/quantum/research/quartz_origin166_coevol_arch_run_20261208"
)
OBS_CHESS = OLD166 / "exp_b_observers166/obs_lofgo_no_chess_plastic_ctm.bin"
EXT_RT = Path(
    "/home/cosmosapjw/quantum/research/quartz_current_data_20261205/data/external_assets/runtime"
)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_srv(reqs: list[dict], extra_env: dict | None = None) -> tuple[int, list[dict]]:
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    proc = subprocess.run(
        [str(RUN_BIN), "--server"],
        input="\n".join(json.dumps(r) for r in reqs) + "\n",
        text=True,
        capture_output=True,
        timeout=60,
        env=env,
    )
    out = [json.loads(l) for l in proc.stdout.splitlines() if l.strip()]
    return proc.returncode, out


def test_c03_all_9_lanes_dispatch_to_shared_coevol_and_cardinality_fpu():
    lanes = [
        ("tictactoe", 0.0),
        ("othello6", 0.0),
        ("othello8", 0.0),
        ("gravity_connect4", 0.0),
        ("hex5", 0.25 * (25 - 12) / 36.0),
        ("chess", 0.25 * (20 - 12) / 36.0),
        ("gomoku7", 0.25),
        ("gomoku15_omok", 0.25),
        ("go9_cn", 0.25),
    ]
    reqs = [
        {
            "cmd": "move",
            "game": l,
            "controller_mode": "quartz_prod",
            "iters": 16,
            "seed": 174,
        }
        for l, _ in lanes
    ] + [
        {
            "cmd": "move",
            "game": "chess",
            "controller_mode": "quartz_voi_lc174",
            "iters": 32,
            "seed": 174,
        },
        {"cmd": "move", "game": "chess", "controller_mode": "baseline", "iters": 8},
    ]
    rc, resps = run_srv(reqs)
    assert rc == 0 and len(resps) == 11, (rc, resps)
    for (lane, exp_fpu), r in zip(lanes, resps[:9]):
        assert "error" not in r and "move" in r, (lane, r)
        assert r["search_path"] == "coevol166::run_coevol_search_ex", (lane, r)
        assert r["controller_mode"] == "quartz_prod", (lane, r)
        assert math.isclose(r["fpu_reduction"], exp_fpu, abs_tol=1e-5), (
            lane,
            r["fpu_reduction"],
            exp_fpu,
        )
    # New R05 QuartzVoiLc174 candidate also routes through shared kernel
    assert resps[9]["search_path"] == "coevol166::run_coevol_search_ex"
    assert resps[9]["controller_mode"] == "quartz_voi_lc174"
    # Baseline rollback stays strictly isolated
    assert resps[10]["search_path"] == "mcts_server::baseline_isolated"
    assert resps[10]["controller_mode"] == "baseline"


def test_c03_require_evaluator_rejects_unattached_prod_no_silent_fallback():
    reqs = [
        {
            "cmd": "move",
            "game": "chess",
            "controller_mode": "quartz_prod",
            "require_evaluator": True,
            "iters": 16,
        },
        {
            "cmd": "move",
            "game": "gomoku15_omok",
            "controller_mode": "quartz_prod",
            "evaluator": "gpu",
            "iters": 16,
        },
        {
            "cmd": "move",
            "game": "gomoku15_free",
            "controller_mode": "quartz_prod",
            "evaluator": "rapfi",
            "iters": 16,
        },
    ]
    rc, resps = run_srv(reqs)
    assert rc == 0 and len(resps) == 3
    for r in resps:
        assert r.get("error_code") == "evaluator_not_loaded", r
        assert "move" not in r

    # Environment variable QUARTZ174_REQUIRE_EVALUATOR=1 enforces the same guard globally
    rc2, resps2 = run_srv(
        [
            {
                "cmd": "move",
                "game": "chess",
                "controller_mode": "quartz_prod",
                "iters": 16,
            }
        ],
        extra_env={"QUARTZ174_REQUIRE_EVALUATOR": "1"},
    )
    assert rc2 == 0 and resps2[0].get("error_code") == "evaluator_not_loaded"


def test_c03_configure_prod_loads_real_observer_and_rapfi_digests():
    reqs = []
    exp_obs_sha = None
    if OBS_CHESS.is_file():
        exp_obs_sha = sha256_file(OBS_CHESS)
        reqs.append({"cmd": "configure_prod", "observer_path": str(OBS_CHESS)})
        reqs.append(
            {
                "cmd": "move",
                "game": "chess",
                "controller_mode": "quartz_prod",
                "iters": 32,
                "seed": 174,
            }
        )
    rapfi_exe = EXT_RT / "rapfi/rapfi"
    rapfi_wt = None
    if (EXT_RT / "rapfi").is_dir():
        cands = sorted((EXT_RT / "rapfi").glob("*.bin.lz4")) + sorted(
            (EXT_RT / "rapfi").glob("*.bin")
        )
        if cands:
            rapfi_wt = cands[0]
    exp_rapfi_sha = None
    if rapfi_exe.is_file() and rapfi_wt is not None:
        exp_rapfi_sha = sha256_file(rapfi_wt)
        reqs.append(
            {
                "cmd": "configure_prod",
                "rapfi_exe": str(rapfi_exe),
                "rapfi_weight": str(rapfi_wt),
            }
        )
        reqs.append(
            {
                "cmd": "move",
                "game": "gomoku15_free",
                "controller_mode": "quartz_prod",
                "evaluator": "rapfi",
                "budget_us": 8000,
            }
        )

    assert reqs, "Neither observer nor rapfi runtime asset found"
    rc, resps = run_srv(reqs)
    assert rc == 0 and len(resps) == len(reqs), (rc, resps)
    idx = 0
    if exp_obs_sha is not None:
        assert (
            resps[idx]["configured"] is True
            and resps[idx]["observer_sha256"] == exp_obs_sha
        )
        assert resps[idx + 1]["observer_sha256"] == exp_obs_sha
        assert resps[idx + 1]["observer_kind"] == "plastic_ctm"
        idx += 2
    if exp_rapfi_sha is not None:
        assert (
            resps[idx]["configured"] is True
            and resps[idx]["evaluator_sha256"] == exp_rapfi_sha
        )
        assert resps[idx + 1]["search_path"] == "coevol166::run_rapfi_search170"
        assert resps[idx + 1]["evaluator_loaded"] is True
        assert resps[idx + 1]["evaluator_sha256"] == exp_rapfi_sha
