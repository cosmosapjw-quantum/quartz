"""C07 (N04): Generate 4 independent self-play panels (1,728 games) + extended-ply Chess/Go9 completion study,
and audit exact + canonical D4/Z2 board-symmetry train-vs-eval leakage."""

from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from common170 import BIN, D, FAMILY, OLD166, RUN, digest
from model168 import Q

N_PANELS = 4
TRAIN_GAMES = 16
EVAL_GAMES = 8


def exact_state_key(r):
    arr = np.asarray(r["planes"], dtype=np.float32)
    return (int(r["player"]), arr.tobytes(), tuple(sorted(int(a) for a in r["legal"])))


def symmetry_orbit_key(lane: str, r):
    """Canonical board symmetry orbit key under lane's exact spatial automorphism group:
    - D4 (8 elements) for square boards: tictactoe, othello6, othello8, gomoku7, gomoku15_omok, go9_cn
    - Z2 horizontal flip for gravity_connect4
    - Z2 180-deg rotation for hex5 (preserves connecting edges and player)
    - Identity for chess (castling/file asymmetry)
    """
    meta = Q.LANE_META[lane]
    R, C = meta["rows"], meta["cols"]
    N = R * C
    arr = np.asarray(r["planes"], dtype=np.float32)
    ch, rem = divmod(arr.size, N)
    assert rem == 0 and ch > 0
    grid = arr.reshape(ch, R, C)
    if lane in (
        "tictactoe",
        "othello6",
        "othello8",
        "gomoku7",
        "gomoku15_omok",
        "go9_cn",
    ):
        cands = []
        for k in range(4):
            rot = np.rot90(grid, k, axes=(1, 2))
            cands.append(np.ascontiguousarray(rot).tobytes())
            cands.append(np.ascontiguousarray(rot[:, :, ::-1]).tobytes())
        best = min(cands)
    elif lane == "gravity_connect4":
        best = min(
            np.ascontiguousarray(grid).tobytes(),
            np.ascontiguousarray(grid[:, :, ::-1]).tobytes(),
        )
    elif lane == "hex5":
        best = min(
            np.ascontiguousarray(grid).tobytes(),
            np.ascontiguousarray(np.rot90(grid, 2, axes=(1, 2))).tobytes(),
        )
    else:
        best = np.ascontiguousarray(grid).tobytes()
    return (int(r["player"]), hashlib.blake2b(best, digest_size=16).digest())


def run_job(task):
    tag_prefix, lane, panel, mode, max_plies_override = task
    seed = (
        17000000
        + 10000 * panel
        + 100 * list(FAMILY).index(lane)
        + {"fixed": 0, "signed": 0, "tfix": 1, "tsign": 2}[mode]
    )
    if max_plies_override is not None:
        seed += 500000
    signed = mode in ("signed", "tsign")
    n_games = EVAL_GAMES if mode.startswith("t") else TRAIN_GAMES
    obs = OLD166 / "exp_b_observers166" / f"obs_lofgo_no_{FAMILY[lane]}_plastic_ctm.bin"
    args = [
        BIN,
        "--coevol166",
        "selfplay_data",
        lane,
        str(n_games),
        str(seed),
        "signed_switch" if signed else "fixed",
        "plastic_ctm" if signed else "stat",
        str(obs) if signed else "none",
        "none",
        "2000",
    ]
    if max_plies_override is not None:
        args.append(str(max_plies_override))
    path = RUN / f"{tag_prefix}_{lane}_{mode}.jsonl.gz"
    t0 = time.monotonic()
    raw = subprocess.check_output(args, timeout=600)
    dt = time.monotonic() - t0
    rows = [json.loads(l) for l in raw.splitlines()]
    assert len({r["game_id"] for r in rows}) == n_games, (
        path.name,
        len({r["game_id"] for r in rows}),
    )
    finished_games = len({r["game_id"] for r in rows if r["finished"]})
    path.write_bytes(gzip.compress(raw, mtime=0))
    print(
        f"{path.name:40s} rows={len(rows):4d} fin={finished_games:2d}/{n_games:2d} ({dt:.2f}s)",
        flush=True,
    )
    return {
        "panel": panel,
        "tag": tag_prefix,
        "lane": lane,
        "mode": mode,
        "path": path.name,
        "seed": seed,
        "max_plies_override": max_plies_override,
        "games": n_games,
        "finished_games": finished_games,
        "rows": len(rows),
        "finished_rows": sum(1 for r in rows if r["finished"]),
        "seconds": dt,
        "sha256": digest(path),
        "observer_sha256": digest(obs) if signed else None,
    }


def audit_panel_leakage(tag_prefix: str, lanes):
    audit = {}
    for lane in lanes:

        def load(m):
            with gzip.open(RUN / f"{tag_prefix}_{lane}_{m}.jsonl.gz", "rt") as f:
                return [json.loads(l) for l in f]

        a, b, u, v = map(load, ("fixed", "signed", "tfix", "tsign"))
        seen_exact = {exact_state_key(r) for r in (a + b)}
        seen_sym = {symmetry_orbit_key(lane, r) for r in (a + b)}

        raw_eval = len(u) + len(v)
        u_ex = [r for r in u if exact_state_key(r) not in seen_exact]
        v_ex = [r for r in v if exact_state_key(r) not in seen_exact]
        exact_dropped = raw_eval - (len(u_ex) + len(v_ex))

        u_sym = [r for r in u_ex if symmetry_orbit_key(lane, r) not in seen_sym]
        v_sym = [r for r in v_ex if symmetry_orbit_key(lane, r) not in seen_sym]
        sym_extra_dropped = (len(u_ex) + len(v_ex)) - (len(u_sym) + len(v_sym))

        train_pol_matched = min(len(a), len(b))
        train_val_matched = min(
            sum(r["finished"] for r in a), sum(r["finished"] for r in b)
        )
        eval_pol_matched = min(len(u_sym), len(v_sym))
        eval_val_matched = min(
            sum(r["finished"] for r in u_sym), sum(r["finished"] for r in v_sym)
        )

        audit[lane] = {
            "train_raw_fixed": len(a),
            "train_raw_signed": len(b),
            "train_matched_policy": train_pol_matched,
            "train_matched_terminal_value": train_val_matched,
            "eval_raw_total": raw_eval,
            "eval_exact_overlap_dropped": exact_dropped,
            "eval_symmetry_orbit_extra_dropped": sym_extra_dropped,
            "eval_clean_tfix": len(u_sym),
            "eval_clean_tsign": len(v_sym),
            "eval_matched_policy_each": eval_pol_matched,
            "eval_matched_terminal_value_each": eval_val_matched,
            "finished_games": {
                "fixed": len({r["game_id"] for r in a if r["finished"]}),
                "signed": len({r["game_id"] for r in b if r["finished"]}),
                "tfix": len({r["game_id"] for r in u if r["finished"]}),
                "tsign": len({r["game_id"] for r in v if r["finished"]}),
            },
        }
    return audit


def main():
    jobs = [
        (f"p170_{p}", lane, p, mode, None)
        for p in range(N_PANELS)
        for lane in FAMILY
        for mode in ("fixed", "signed", "tfix", "tsign")
    ]
    # Extended-ply symmetric completion experiment on Chess (180) and Go9 (160)
    ext_jobs = [
        ("ext170", "chess", 9, mode, 180)
        for mode in ("fixed", "signed", "tfix", "tsign")
    ] + [
        ("ext170", "go9_cn", 9, mode, 160)
        for mode in ("fixed", "signed", "tfix", "tsign")
    ]
    all_jobs = jobs + ext_jobs
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(run_job, all_jobs))

    panel_audits = {
        str(p): audit_panel_leakage(f"p170_{p}", list(FAMILY)) for p in range(N_PANELS)
    }
    ext_audit = audit_panel_leakage("ext170", ["chess", "go9_cn"])

    tot_exact_drops = sum(
        a["eval_exact_overlap_dropped"]
        for pa in panel_audits.values()
        for a in pa.values()
    )
    tot_sym_drops = sum(
        a["eval_symmetry_orbit_extra_dropped"]
        for pa in panel_audits.values()
        for a in pa.values()
    )
    tot_games = sum(r["games"] for r in results if r["panel"] < N_PANELS)
    tot_fin_games = sum(r["finished_games"] for r in results if r["panel"] < N_PANELS)

    index = {
        "schema": "origin170_panel_index_n04/v1",
        "binary_sha256": digest(BIN),
        "n_panels": N_PANELS,
        "train_games_per_arm_per_lane": TRAIN_GAMES,
        "eval_games_per_arm_per_lane": EVAL_GAMES,
        "total_main_panel_games": tot_games,
        "total_main_panel_finished_games": tot_fin_games,
        "total_eval_exact_overlap_dropped": tot_exact_drops,
        "total_eval_symmetry_orbit_extra_dropped": tot_sym_drops,
        "panels": panel_audits,
        "extended_ply_study": {
            "chess_max_plies": 180,
            "go9_cn_max_plies": 160,
            "audit": ext_audit,
        },
        "jobs": results,
    }
    (D / "panel_index.json").write_text(json.dumps(index, indent=2) + "\n")
    print(
        f"N04 panel_index.json written: {tot_games} main games ({tot_fin_games} finished), "
        f"exact_drops={tot_exact_drops}, sym_extra_drops={tot_sym_drops}, "
        f"ext_chess_fin={ext_audit['chess']['finished_games']}, ext_go9_fin={ext_audit['go9_cn']['finished_games']}"
    )


if __name__ == "__main__":
    main()
