"""C06 (N10 Sealed Panels): Generate 4 brand-new sealed self-play panels x 9 lanes x 3 controller sources
(fixed, signed, alloc) = 2,592 main games + 72 extended-ply Chess games (max_plies=180) = 2,664 games total,
with exact + canonical D4/Z2 board-symmetry train-vs-eval leakage filtering."""

from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import subprocess
import time

from common171 import BIN, D, FAMILY, OLD166, RUN, digest
from panels170 import exact_state_key, symmetry_orbit_key

N_PANELS = 4
TRAIN_GAMES = 16
EVAL_GAMES = 8
MODES = ("fixed", "signed", "alloc", "tfix", "tsign", "talloc")
MODE_CTRL = {
    "fixed": ("fixed", False),
    "tfix": ("fixed", False),
    "signed": ("signed_switch", True),
    "tsign": ("signed_switch", True),
    "alloc": ("budget_alloc", True),
    "talloc": ("budget_alloc", True),
}
MODE_SEED_OFF = {
    "fixed": 0,
    "signed": 0,
    "alloc": 0,
    "tfix": 1,
    "tsign": 2,
    "talloc": 3,
}


def run_job(task):
    tag_prefix, lane, panel, mode, max_plies_override = task
    seed = (
        17100000 + 10000 * panel + 100 * list(FAMILY).index(lane) + MODE_SEED_OFF[mode]
    )
    if max_plies_override is not None:
        seed += 500000
    ctrl_name, uses_obs = MODE_CTRL[mode]
    n_games = EVAL_GAMES if mode.startswith("t") else TRAIN_GAMES
    obs = OLD166 / "exp_b_observers166" / f"obs_lofgo_no_{FAMILY[lane]}_plastic_ctm.bin"
    args = [
        str(BIN),
        "--coevol166",
        "selfplay_data",
        lane,
        str(n_games),
        str(seed),
        ctrl_name,
        "plastic_ctm" if uses_obs else "stat",
        str(obs) if uses_obs else "none",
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
    fin = len({r["game_id"] for r in rows if r["finished"]})
    path.write_bytes(gzip.compress(raw, mtime=0))
    print(
        f"{path.name:42s} rows={len(rows):4d} fin={fin:2d}/{n_games:2d} ({dt:.2f}s)",
        flush=True,
    )
    return {
        "panel": panel,
        "tag": tag_prefix,
        "lane": lane,
        "mode": mode,
        "source": "fixed"
        if mode in ("fixed", "tfix")
        else ("signed" if mode in ("signed", "tsign") else "alloc"),
        "split": "eval" if mode.startswith("t") else "train",
        "path": path.name,
        "seed": seed,
        "max_plies_override": max_plies_override,
        "games": n_games,
        "finished_games": fin,
        "rows": len(rows),
        "finished_rows": sum(1 for r in rows if r["finished"]),
        "seconds": dt,
        "sha256": digest(path),
        "observer_sha256": digest(obs) if uses_obs else None,
    }


def audit_panel_leakage(tag_prefix: str, lanes):
    audit = {}
    for lane in lanes:

        def load(m):
            with gzip.open(RUN / f"{tag_prefix}_{lane}_{m}.jsonl.gz", "rt") as f:
                return [json.loads(l) for l in f]

        tr = {s: load(s) for s in ("fixed", "signed", "alloc")}
        ev = {m: load(m) for m in ("tfix", "tsign", "talloc")}
        all_train = tr["fixed"] + tr["signed"] + tr["alloc"]
        seen_exact = {exact_state_key(r) for r in all_train}
        seen_sym = {symmetry_orbit_key(lane, r) for r in all_train}

        raw_eval = sum(len(v) for v in ev.values())
        ev_ex = {
            m: [r for r in rows if exact_state_key(r) not in seen_exact]
            for m, rows in ev.items()
        }
        exact_dropped = raw_eval - sum(len(v) for v in ev_ex.values())

        ev_sym = {
            m: [r for r in rows if symmetry_orbit_key(lane, r) not in seen_sym]
            for m, rows in ev_ex.items()
        }
        sym_extra_dropped = sum(len(v) for v in ev_ex.values()) - sum(
            len(v) for v in ev_sym.values()
        )

        train_pol_matched = min(len(tr[s]) for s in tr)
        train_val_matched = min(sum(r["finished"] for r in tr[s]) for s in tr)
        eval_pol_matched = min(len(ev_sym[m]) for m in ev_sym)
        eval_val_matched = min(sum(r["finished"] for r in ev_sym[m]) for m in ev_sym)

        audit[lane] = {
            "train_raw": {s: len(tr[s]) for s in tr},
            "train_matched_policy": train_pol_matched,
            "train_matched_terminal_value": train_val_matched,
            "eval_raw_total": raw_eval,
            "eval_exact_overlap_dropped": exact_dropped,
            "eval_symmetry_orbit_extra_dropped": sym_extra_dropped,
            "eval_clean": {m: len(ev_sym[m]) for m in ev_sym},
            "eval_matched_policy_each": eval_pol_matched,
            "eval_matched_terminal_value_each": eval_val_matched,
            "finished_games": {
                m: len(
                    {
                        r["game_id"]
                        for r in (tr[m] if m in tr else ev[m])
                        if r["finished"]
                    }
                )
                for m in MODES
            },
        }
    return audit


def main():
    jobs = [
        (f"rep171_{p}", lane, p, mode, None)
        for p in range(N_PANELS)
        for lane in FAMILY
        for mode in MODES
    ]
    ext_jobs = [("ext171", "chess", 9, mode, 180) for mode in MODES]
    all_jobs = jobs + ext_jobs
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(run_job, all_jobs))

    panel_audits = {
        str(p): audit_panel_leakage(f"rep171_{p}", list(FAMILY))
        for p in range(N_PANELS)
    }
    ext_audit = audit_panel_leakage("ext171", ["chess"])

    gen_seconds_by_source = {
        src: float(
            sum(
                r["seconds"]
                for r in results
                if r["panel"] < N_PANELS and r["source"] == src
            )
        )
        for src in ("fixed", "signed", "alloc")
    }
    tot_exact = sum(
        a["eval_exact_overlap_dropped"]
        for pa in panel_audits.values()
        for a in pa.values()
    )
    tot_sym = sum(
        a["eval_symmetry_orbit_extra_dropped"]
        for pa in panel_audits.values()
        for a in pa.values()
    )
    tot_games = sum(r["games"] for r in results if r["panel"] < N_PANELS)
    tot_fin = sum(r["finished_games"] for r in results if r["panel"] < N_PANELS)

    index = {
        "schema": "origin171_panel_index_n10/v1",
        "binary_sha256": digest(BIN),
        "n_panels": N_PANELS,
        "sources": ["fixed", "signed", "alloc"],
        "train_games_per_arm_per_lane": TRAIN_GAMES,
        "eval_games_per_arm_per_lane": EVAL_GAMES,
        "total_main_panel_games": tot_games,
        "total_main_panel_finished_games": tot_fin,
        "total_extended_chess_games": sum(
            r["games"] for r in results if r["panel"] == 9
        ),
        "total_eval_exact_overlap_dropped": tot_exact,
        "total_eval_symmetry_orbit_extra_dropped": tot_sym,
        "gen_seconds_by_source": gen_seconds_by_source,
        "panels": panel_audits,
        "extended_ply_chess": {"max_plies": 180, "audit": ext_audit["chess"]},
        "jobs": results,
    }
    (D / "panel_index.json").write_text(json.dumps(index, indent=2) + "\n")
    print(
        f"C06 panel_index.json written: {tot_games} main games ({tot_fin} finished), "
        f"exact_drops={tot_exact}, sym_extra_drops={tot_sym}, "
        f"ext_chess_fin={ext_audit['chess']['finished_games']}, gen_s={gen_seconds_by_source}"
    )


if __name__ == "__main__":
    main()
