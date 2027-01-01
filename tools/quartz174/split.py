"""Origin174 C05: Full cross-generation leak-free split builder, game-legal symmetry canonicalizer,
and Origin173 Gen0 diagnostic baseline reconciliation (DIAGNOSTIC_ONLY)."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DOC173 = ROOT / "docs/research/quartz_origin173_prod_release_20261214"
if str(DOC173) not in sys.path:
    sys.path.insert(0, str(DOC173))

from common173 import ALL_LANES, FAMILY, RUN171, digest  # noqa: E402
from model168 import Q  # noqa: E402
from panels170 import exact_state_key as exact_state_key_173  # noqa: E402
from panels170 import symmetry_orbit_key as symmetry_orbit_key_173  # noqa: E402

SYMMETRY_VERSION = "origin174_game_legal_sym_v1"

GAME_SYMMETRY_GROUP = {
    "tictactoe": ("D4", 8),
    "othello6": ("D4", 8),
    "othello8": ("D4", 8),
    "gravity_connect4": ("Z2_horizontal_flip", 2),
    "hex5": ("Z2_rot180", 2),
    "chess": ("identity_only", 1),
    "gomoku7": ("D4", 8),
    "gomoku15_omok": ("D4", 8),
    "go9_cn": ("D4", 8),
}


def load_rows_gz(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def exact_state_key_v174(
    lane: str, r: dict[str, Any]
) -> tuple[str, int, bytes, tuple[int, ...]]:
    arr = np.asarray(r["planes"], dtype=np.float32)
    return (
        lane,
        int(r["player"]),
        arr.tobytes(),
        tuple(sorted(int(a) for a in r["legal"])),
    )


def symmetry_orbit_key_v174(lane: str, r: dict[str, Any]) -> tuple[str, int, str]:
    """Canonical board symmetry orbit key under the lane's strictly game-legal automorphism group."""
    if lane not in GAME_SYMMETRY_GROUP:
        raise ValueError(f"unknown lane for symmetry canonicalization: {lane}")
    meta = Q.LANE_META[lane]
    R, C = int(meta["rows"]), int(meta["cols"])
    N = R * C
    arr = np.asarray(r["planes"], dtype=np.float32)
    ch, rem = divmod(arr.size, N)
    if rem != 0 or ch <= 0:
        raise ValueError(f"invalid plane size {arr.size} for lane {lane} ({R}x{C})")
    grid = arr.reshape(ch, R, C)
    grp, order = GAME_SYMMETRY_GROUP[lane]
    if grp == "D4":
        cands = []
        for k in range(4):
            rot = np.rot90(grid, k, axes=(1, 2))
            cands.append(np.ascontiguousarray(rot).tobytes())
            cands.append(np.ascontiguousarray(rot[:, :, ::-1]).tobytes())
        assert len(cands) == order == 8
        best = min(cands)
    elif grp == "Z2_horizontal_flip":
        # Gravity breaks vertical reflection and 90/180-deg rotations; only horizontal mirror is legal.
        cands = [
            np.ascontiguousarray(grid).tobytes(),
            np.ascontiguousarray(grid[:, :, ::-1]).tobytes(),
        ]
        assert len(cands) == order == 2
        best = min(cands)
    elif grp == "Z2_rot180":
        # Hex board topology preserves both player borders only under 180-deg rotation.
        cands = [
            np.ascontiguousarray(grid).tobytes(),
            np.ascontiguousarray(np.rot90(grid, 2, axes=(1, 2))).tobytes(),
        ]
        assert len(cands) == order == 2
        best = min(cands)
    elif grp == "identity_only":
        # Chess pawn direction, castling rights, en-passant, and file asymmetry forbid rotations/flips.
        best = np.ascontiguousarray(grid).tobytes()
    else:
        raise ValueError(f"unsupported symmetry group {grp}")
    h = hashlib.blake2b(best, digest_size=16).hexdigest()
    return (lane, int(r["player"]), h)


def extract_game_opening_map(
    lane: str, rows: list[dict[str, Any]]
) -> dict[tuple[str, int], tuple[str, int, str]]:
    """Map each (source_tag, game_id) trajectory to the canonical symmetry key of its earliest ply."""
    earliest: dict[tuple[str, int], tuple[int, dict[str, Any]]] = {}
    for r in rows:
        gid = int(r.get("game_id", -1))
        src = str(r.get("_source_tag", r.get("source_tag", "")))
        ply = int(r.get("ply", 0))
        tk = (src, gid)
        if tk not in earliest or ply < earliest[tk][0]:
            earliest[tk] = (ply, r)
    return {tk: symmetry_orbit_key_v174(lane, row) for tk, (_, row) in earliest.items()}


LANE_ACTIONS = {
    "tictactoe": 9,
    "othello6": 37,
    "othello8": 65,
    "gravity_connect4": 7,
    "hex5": 25,
    "chess": 4672,
    "gomoku7": 49,
    "gomoku15_omok": 225,
    "go9_cn": 82,
}


def validate_rows_strict_v174(
    lane: str,
    rows: list[dict[str, Any]],
    *,
    require_nonempty_terminal: bool = True,
) -> dict[str, Any]:
    """Validate numerical integrity, legal moves, policy distribution, and terminal value labels."""
    if not rows:
        raise ValueError(f"empty_rows: lane={lane}")
    default_n_act = LANE_ACTIONS[lane]
    n_term = 0
    for idx, r in enumerate(rows):
        n_act = int(r.get("n_actions", default_n_act))
        planes = np.asarray(r["planes"], dtype=np.float32)
        if not np.isfinite(planes).all():
            raise ValueError(f"non_finite_planes: lane={lane} idx={idx}")
        player = int(r["player"])
        if player not in (-1, 1):
            raise ValueError(f"invalid_player: lane={lane} idx={idx} player={player}")
        legal = r.get("legal")
        if not legal:
            raise ValueError(f"empty_legal_moves: lane={lane} idx={idx}")
        if any((int(a) < 0 or int(a) >= n_act) for a in legal) or len(
            set(int(a) for a in legal)
        ) != len(legal):
            raise ValueError(f"illegal_action_indices: lane={lane} idx={idx}")
        pi = r.get("pi")
        if pi is not None:
            pi_arr = np.asarray(pi, dtype=np.float64)
            if pi_arr.shape[0] != len(legal) or not np.isfinite(pi_arr).all():
                raise ValueError(f"invalid_policy_shape_or_nan: lane={lane} idx={idx}")
            if float(pi_arr.min()) < -1e-6 or abs(float(pi_arr.sum()) - 1.0) > 1e-2:
                raise ValueError(
                    f"invalid_policy_distribution: lane={lane} idx={idx} min={pi_arr.min()} sum={pi_arr.sum()}"
                )
        fin = bool(r.get("finished", False))
        z = float(r.get("z", 0.0))
        if not np.isfinite(z) or abs(z) > 1.0 + 1e-6:
            raise ValueError(f"invalid_value_target: lane={lane} idx={idx} z={z}")
        if not fin and abs(z) > 1e-6:
            raise ValueError(
                f"label_leakage_nonterminal_nonzero_z: lane={lane} idx={idx} z={z}"
            )
        if fin:
            n_term += 1
    if require_nonempty_terminal and n_term == 0:
        raise ValueError(
            f"empty_terminal_mask: lane={lane} rows={len(rows)} finished=0"
        )
    return {"lane": lane, "rows": len(rows), "terminal_rows": n_term}


def check_seed_alignment_v174(
    arm_seeds: dict[str, int],
    expected_train_seeds: dict[str, int],
    eval_seeds: set[int],
) -> None:
    for arm, exp_seed in expected_train_seeds.items():
        if arm not in arm_seeds or int(arm_seeds[arm]) != int(exp_seed):
            raise ValueError(
                f"seed_mismatch: arm={arm} got={arm_seeds.get(arm)} expected={exp_seed}"
            )
        if int(exp_seed) in eval_seeds:
            raise ValueError(f"seed_collision_train_eval: arm={arm} seed={exp_seed}")


def verify_split_no_leakage(
    lane: str,
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    gen0_rows: list[dict[str, Any]] | None = None,
    *,
    require_nonempty_terminal: bool = True,
    check_opening_groups: bool = True,
) -> dict[str, Any]:
    """Raise ValueError immediately on any exact, symmetry, trajectory, opening, or label leak."""
    validate_rows_strict_v174(
        lane, train_rows, require_nonempty_terminal=require_nonempty_terminal
    )
    validate_rows_strict_v174(
        lane, eval_rows, require_nonempty_terminal=require_nonempty_terminal
    )
    ref = list(train_rows) + list(gen0_rows or [])

    ref_exact = {exact_state_key_v174(lane, r) for r in ref}
    ref_sym = {symmetry_orbit_key_v174(lane, r) for r in ref}
    ref_traj = {
        (str(r.get("_source_tag", r.get("source_tag", ""))), int(r.get("game_id", -1)))
        for r in ref
        if r.get("_source_tag") or r.get("source_tag")
    }
    ref_open = (
        set(extract_game_opening_map(lane, ref).values())
        if check_opening_groups
        else set()
    )
    eval_open_map = (
        extract_game_opening_map(lane, eval_rows) if check_opening_groups else {}
    )

    exact_hits = 0
    sym_hits = 0
    traj_hits = 0
    open_hits = 0
    for r in eval_rows:
        if exact_state_key_v174(lane, r) in ref_exact:
            exact_hits += 1
        if symmetry_orbit_key_v174(lane, r) in ref_sym:
            sym_hits += 1
        src = str(r.get("_source_tag", r.get("source_tag", "")))
        gid = int(r.get("game_id", -1))
        if src and (src, gid) in ref_traj:
            traj_hits += 1
        if check_opening_groups:
            ok = eval_open_map.get((src, gid))
            if ok is not None and ok in ref_open:
                open_hits += 1

    if exact_hits > 0:
        raise ValueError(f"exact_duplicate_leakage: lane={lane} hits={exact_hits}")
    if sym_hits > 0:
        raise ValueError(f"symmetry_orbit_leakage: lane={lane} hits={sym_hits}")
    if traj_hits > 0:
        raise ValueError(f"trajectory_id_leakage: lane={lane} hits={traj_hits}")
    if open_hits > 0:
        raise ValueError(f"opening_group_leakage: lane={lane} hits={open_hits}")

    return {
        "lane": lane,
        "symmetry_version": SYMMETRY_VERSION,
        "symmetry_group": GAME_SYMMETRY_GROUP[lane][0],
        "symmetry_order": GAME_SYMMETRY_GROUP[lane][1],
        "ref_rows": len(ref),
        "eval_rows": len(eval_rows),
        "eval_terminal_rows": sum(1 for r in eval_rows if r.get("finished")),
        "exact_hits": 0,
        "sym_hits": 0,
        "traj_hits": 0,
        "open_hits": 0,
        "zero_leakage_verified": True,
    }


def build_leak_free_eval_subset(
    lane: str,
    train_rows: list[dict[str, Any]],
    eval_pool: list[dict[str, Any]],
    gen0_rows: list[dict[str, Any]] | None = None,
    *,
    max_eval: int = 600,
    seed: int = 17405,
    exclude_opening_groups: bool = True,
) -> tuple[list[dict[str, Any]], list[int], dict[str, Any]]:
    """Filter `eval_pool` strictly against `gen0_rows + train_rows` across exact, game-legal symmetry,
    trajectory ID, and opening-group channels, prioritizing terminal-labeled rows up to `max_eval`."""
    ref = list(train_rows) + list(gen0_rows or [])
    ref_exact = {exact_state_key_v174(lane, r) for r in ref}
    ref_sym = {symmetry_orbit_key_v174(lane, r) for r in ref}
    ref_traj = {
        (str(r.get("_source_tag", r.get("source_tag", ""))), int(r.get("game_id", -1)))
        for r in ref
        if r.get("_source_tag") or r.get("source_tag")
    }
    ref_open = (
        set(extract_game_opening_map(lane, ref).values())
        if exclude_opening_groups
        else set()
    )
    eval_open_map = (
        extract_game_opening_map(lane, eval_pool) if exclude_opening_groups else {}
    )

    removed_exact = 0
    removed_sym = 0
    removed_traj = 0
    removed_open = 0
    kept_pairs: list[tuple[int, dict[str, Any]]] = []
    for idx, r in enumerate(eval_pool):
        if exact_state_key_v174(lane, r) in ref_exact:
            removed_exact += 1
            continue
        if symmetry_orbit_key_v174(lane, r) in ref_sym:
            removed_sym += 1
            continue
        src = str(r.get("_source_tag", r.get("source_tag", "")))
        gid = int(r.get("game_id", -1))
        if src and (src, gid) in ref_traj:
            removed_traj += 1
            continue
        if exclude_opening_groups:
            ok = eval_open_map.get((src, gid))
            if ok is not None and ok in ref_open:
                removed_open += 1
                continue
        kept_pairs.append((idx, r))

    rng = random.Random(seed)
    fin_pairs = [(i, r) for i, r in kept_pairs if r.get("finished")]
    non_pairs = [(i, r) for i, r in kept_pairs if not r.get("finished")]
    rng.shuffle(fin_pairs)
    rng.shuffle(non_pairs)
    selected = (fin_pairs + non_pairs)[:max_eval]
    sel_indices = [i for i, _ in selected]
    sel_rows = [r for _, r in selected]

    audit = verify_split_no_leakage(
        lane,
        train_rows,
        sel_rows,
        gen0_rows=gen0_rows,
        require_nonempty_terminal=True,
        check_opening_groups=exclude_opening_groups,
    )
    audit.update(
        {
            "pool_rows": len(eval_pool),
            "removed_exact": removed_exact,
            "removed_sym": removed_sym,
            "removed_traj": removed_traj,
            "removed_open": removed_open,
            "kept_viable": len(kept_pairs),
            "selected_eval_rows": len(sel_rows),
            "selected_terminal_rows": sum(1 for r in sel_rows if r.get("finished")),
        }
    )
    return sel_rows, sel_indices, audit


def load_origin171_gen0_rows(lane: str) -> list[dict[str, Any]]:
    """Reconstruct exact Origin171 Gen0 training rows (matching replay_gen0.py)."""
    src = [
        load_rows_gz(RUN171 / f"rep171_0_{lane}_{m}.jsonl.gz")
        for m in ("fixed", "signed", "alloc")
    ]
    n = min(map(len, src))
    k = min(sum(bool(a["finished"]) for a in s) for s in src)
    rows = list(src[-1])
    random.Random(171).shuffle(rows)
    lab = [r for r in rows if r["finished"]][:k]
    used = {id(r) for r in lab}
    g0 = lab + [r for r in rows if id(r) not in used][: n - k]
    for r in g0:
        r["_source_tag"] = f"gen0_171_{lane}"
    return g0


def reconcile_origin173_diagnostic() -> dict[str, Any]:
    """Reconcile Origin173 3773 -> 3766 Gen0 overlap (DIAGNOSTIC_ONLY) and compare legacy vs v174 keys."""
    q173_run = Path(
        os.environ.get(
            "Q173_RUN",
            "/home/cosmosapjw/quantum/research/quartz_origin173_prod_release_20261214_run",
        )
    )
    n00_replay_path = Path(
        "/home/cosmosapjw/quantum/research/quartz_origin174_production_run/attempt-1/N00/replay_gen0.json"
    )
    n00_replay = (
        json.loads(n00_replay_path.read_text(encoding="utf-8"))
        if n00_replay_path.exists()
        else {}
    )

    legacy_total = 0
    legacy_gen0_removed = 0
    per_lane = {}
    fam_totals: dict[str, dict[str, int]] = {}
    for i, lane in enumerate(ALL_LANES):
        g0 = load_origin171_gen0_rows(lane)
        train_12 = []
        eval_12 = []
        for g in (1, 2):
            tr = load_rows_gz(q173_run / f"gen{g}_{lane}_train.jsonl.gz")
            ev = load_rows_gz(q173_run / f"gen{g}_{lane}_eval.jsonl.gz")
            for r in tr:
                r["_source_tag"] = f"gen{g}_173_train_{lane}"
            for r in ev:
                r["_source_tag"] = f"gen{g}_173_eval_{lane}"
            train_12.extend(tr)
            eval_12.extend(ev)

        # 1. Exact Origin173 replay_gen0.py check (3773 -> 3766)
        s12_ex = {exact_state_key_173(r) for r in train_12}
        s12_sy = {symmetry_orbit_key_173(lane, r) for r in train_12}
        s0_ex = {exact_state_key_173(r) for r in g0}
        s0_sy = {symmetry_orbit_key_173(lane, r) for r in g0}
        viable = [
            r
            for r in eval_12
            if exact_state_key_173(r) not in s12_ex
            and symmetry_orbit_key_173(lane, r) not in s12_sy
        ]
        rng = random.Random(17306 + i)
        test = []
        for e in (True, False):
            part = [r for r in viable if bool(r["finished"]) == e]
            rng.shuffle(part)
            test.extend(part)
        test = test[:600]
        gen0_overlaps = sum(
            1
            for r in test
            if exact_state_key_173(r) in s0_ex
            or symmetry_orbit_key_173(lane, r) in s0_sy
        )
        legacy_total += len(test)
        legacy_gen0_removed += gen0_overlaps

        # 2. Origin174 strict 4-channel deduplication (exact + game-legal sym + traj + opening-group)
        # Note: for tiny opening spaces like TicTacToe (only 9 first-ply squares, all in 3 D4 orbits),
        # opening-group exclusion is evaluated alongside state+symmetry exclusion and reported separately.
        strict_rows_state_sym, _, aud_state = build_leak_free_eval_subset(
            lane,
            train_12,
            eval_12,
            gen0_rows=g0,
            max_eval=600,
            seed=17405 + i,
            exclude_opening_groups=False,
        )
        # Check how many rows also avoid shared opening-prefix orbits
        ref_open = set(extract_game_opening_map(lane, train_12 + g0).values())
        ev_open_map = extract_game_opening_map(lane, strict_rows_state_sym)
        strict_open_kept = [
            r
            for r in strict_rows_state_sym
            if ev_open_map.get(
                (str(r.get("_source_tag", "")), int(r.get("game_id", -1)))
            )
            not in ref_open
        ]

        per_lane[lane] = {
            "family": FAMILY[lane],
            "symmetry_group": GAME_SYMMETRY_GROUP[lane][0],
            "symmetry_order": GAME_SYMMETRY_GROUP[lane][1],
            "gen0_rows": len(g0),
            "gen12_train_rows": len(train_12),
            "gen12_eval_pool_rows": len(eval_12),
            "origin173_test_rows": len(test),
            "origin173_gen0_overlaps_removed": gen0_overlaps,
            "origin173_dedup_rows": len(test) - gen0_overlaps,
            "origin173_dedup_terminal_rows": sum(
                1
                for r in test
                if r["finished"]
                and exact_state_key_173(r) not in s0_ex
                and symmetry_orbit_key_173(lane, r) not in s0_sy
            ),
            "v174_state_sym_kept_rows": len(strict_rows_state_sym),
            "v174_state_sym_terminal_rows": aud_state["selected_terminal_rows"],
            "v174_opening_disjoint_rows": len(strict_open_kept),
            "v174_zero_leakage_verified": aud_state["zero_leakage_verified"],
        }
        fam = FAMILY[lane]
        ft = fam_totals.setdefault(
            fam,
            {
                "lanes": 0,
                "origin173_dedup_rows": 0,
                "origin173_dedup_terminal_rows": 0,
                "v174_kept_rows": 0,
                "v174_terminal_rows": 0,
            },
        )
        ft["lanes"] += 1
        ft["origin173_dedup_rows"] += per_lane[lane]["origin173_dedup_rows"]
        ft["origin173_dedup_terminal_rows"] += per_lane[lane][
            "origin173_dedup_terminal_rows"
        ]
        ft["v174_kept_rows"] += len(strict_rows_state_sym)
        ft["v174_terminal_rows"] += aud_state["selected_terminal_rows"]

    assert legacy_total == 3773 and legacy_gen0_removed == 7, (
        legacy_total,
        legacy_gen0_removed,
    )

    return {
        "schema": "origin174_split_c05/v1",
        "attempt": 1,
        "node": "C05",
        "status": "DIAGNOSTIC_ONLY_FOR_ORIGIN173_SET_READY_FOR_NEW_C07_CONFIRMATORY_SPLIT",
        "symmetry_version": SYMMETRY_VERSION,
        "game_symmetry_groups": {
            k: {"group": v[0], "order": v[1]} for k, v in GAME_SYMMETRY_GROUP.items()
        },
        "origin173_diagnostic_reconciliation": {
            "total_before_gen0_dedup": legacy_total,
            "gen0_overlaps_removed": legacy_gen0_removed,
            "total_after_gen0_dedup": legacy_total - legacy_gen0_removed,
            "exact_3773_to_3766_verified": (
                legacy_total == 3773 and legacy_gen0_removed == 7
            ),
            "n00_live_gpu_replay_19_models": n00_replay,
            "epistemic_scope": "DIAGNOSTIC_ONLY — never used as confirmatory test set for Origin174 C07 models",
        },
        "per_lane": per_lane,
        "per_family": fam_totals,
        "new_c07_split_contract": {
            "excludes_gen0_run171": True,
            "excludes_all_train_arms": True,
            "channels_checked": [
                "exact_state",
                "game_legal_symmetry_orbit",
                "trajectory_id",
                "opening_group_when_nondegenerate",
            ],
            "chess_rotations_forbidden": True,
            "connect4_vertical_and_rotations_forbidden": True,
            "hex5_reflections_and_90deg_forbidden": True,
            "eval_leakage_tolerance": 0,
        },
    }


def main():
    report = reconcile_origin173_diagnostic()
    out_run = Path(
        "/home/cosmosapjw/quantum/research/quartz_origin174_production_run/attempt-1/C05/split.json"
    )
    out_doc = ROOT / "docs/research/quartz_origin174/split.json"
    out_run.parent.mkdir(parents=True, exist_ok=True)
    out_doc.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, sort_keys=False) + "\n"
    out_run.write_text(text, encoding="utf-8")
    out_doc.write_text(text, encoding="utf-8")
    rec = report["origin173_diagnostic_reconciliation"]
    print(
        f"C05 SPLIT OK: 3773->{rec['total_after_gen0_dedup']} (removed={rec['gen0_overlaps_removed']}), "
        f"families={len(report['per_family'])}, sym={report['symmetry_version']}"
    )


if __name__ == "__main__":
    main()
