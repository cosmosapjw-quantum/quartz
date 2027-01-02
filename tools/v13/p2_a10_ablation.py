"""Matched-budget 2-generation ablation: A10_full vs A9_base from identical N3 parent.

Isolates the A10 training objective mechanisms strictly on the same games, same
openings, same seed replay, same FP32 batch size/epochs/LR schedule, and same
held-out orbit exclusions (strictly I9_teacher_free):
- A10_full: self-play + sf_afterstate_v (policy_weight=0.0) + EXT_LOSS_POLICY_W=0.25 + TD_MC_BLEND=0.7
- A9_base:  self-turns only (no afterstate value rows) + policy_weight=1.0 + pure MC (TD_MC_BLEND=1.0)
"""

from __future__ import annotations

from contextlib import closing
import gzip
import json
import os
from pathlib import Path
import time

from quartz import chess_stockfish as csf
from . import a10_cycle as ac
from .dev_replay import digest, lease, require

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "docs/research/quartz-v13-release-20270102/P2_A10_ABLATION.json"


def _extract_a9_base_rows(games: list[dict], enc, learn) -> list[dict]:
    from .a6_rules import index
    from quartz.dead import Board

    rows: list[dict] = []
    for g in games:
        end_ply = max(len(g["moves"]) - 1, 0)
        ids: list[int] = []
        b = Board()
        open_len = len(g["opening_moves"])
        for ply, mv in enumerate(g["moves"]):
            m_obj = b.parse_uci(mv)
            idx = index(m_obj)
            if ply >= open_len:
                t = g["turns"][ply - open_len]
                if t["actor"] in ("G1", "clone") and t["sims"] > 0 and t["pi"]:
                    row = enc.read("chess", ids)
                    orbit = learn.symmetry_orbit_key_v174("chess", row)[2]
                    dist = max(0, end_ply - ply)
                    raw_z = float(g["winner"] * t["side"])
                    disc_mc = (ac.MC_GAMMA ** dist) * raw_z
                    rows.append(
                        dict(
                            row,
                            lane="chess",
                            ply=ply,
                            finished=True,
                            visit_probs=t["pi"],
                            terminal_z=float(max(-1.0, min(1.0, disc_mc))),
                            raw_terminal_z=raw_z,
                            policy_weight=1.0,
                            source_actor=t["actor"],
                            teacher_free=True,
                            orbit=orbit,
                        )
                    )
            b.push(m_obj)
            ids.append(idx)
    return rows


def main() -> int:
    from . import dev_learning as learn

    t0 = time.monotonic()
    exe = ac.binary()
    b2 = Path(os.environ["B2"])
    n3_model = b2 / "alpha06-sessions/a9_engine01/round-00003/model.pt"
    n3_resume = b2 / "alpha06-sessions/a9_engine01/round-00003/resume.pt"
    seed_rep = b2 / "alpha06-sessions/a10_sf19_engine01/seed-n3/seed_replay.gz"
    ab_root = b2 / "alpha06-sessions/a10_ablation_check"
    ab_root.mkdir(parents=True, exist_ok=True)
    require(n3_model.is_file() and seed_rep.is_file(), "missing N3 seed inputs")

    excluded = ac._collect_all_exclusions("a10_sf19_engine01")
    heldout_orbits = ac._collect_heldout_orbits(learn)
    seed_rows = json.loads(gzip.decompress(seed_rep.read_bytes()))
    seed_rows = [
        r for r in seed_rows
        if (r.get("orbit") or learn.symmetry_orbit_key_v174("chess", r)[2]) not in heldout_orbits
    ]

    with closing(learn.PlanesEncoder(exe)) as enc:
        ops_g1 = ac._draw_unique_openings(enc, exe, "ablation_g1", 16, excluded)
        excluded |= {csf.opening_id(o["moves"]) for o in ops_g1}
        ops_g2 = ac._draw_unique_openings(enc, exe, "ablation_g2", 16, excluded)

        arms_out: dict[str, list[dict]] = {"A10_full": [], "A9_base": []}
        with lease():
            # Generate 2 matched rounds of games from N3 once (shared games across both arms for exact paired attribution)
            for gen_i, ops in ((1, ops_g1), (2, ops_g2)):
                eps = 0.25 if gen_i == 1 else 0.20
                jobs = []
                for i, op in enumerate(ops):
                    for seat in (1, -1):
                        jobs.append((i, op, seat, ("G1", "clone"), None))
                        opp = "sf_dil" if i % 2 == 0 else "sf"
                        jobs.append((i, op, seat, ("G1", opp), eps if opp == "sf_dil" else None))
                games = ac._parallel_play_jobs(
                    jobs,
                    exe,
                    {"G1": n3_model, "clone": n3_model},
                    n_actors=6,
                    vblocks=4,
                    seed_base=9110000 + gen_i * 10000,
                    use_sf=True,
                    out_dir=ab_root / f"shared_games_g{gen_i}",
                )
                rows_a10, counts_a10, _ = ac._extract_rows_from_games(games, enc, learn)
                rows_a9 = _extract_a9_base_rows(games, enc, learn)
                rows_a10 = [r for r in rows_a10 if r["orbit"] not in heldout_orbits]
                rows_a9 = [r for r in rows_a9 if r["orbit"] not in heldout_orbits]
                if gen_i == 1:
                    pool_a10 = list(seed_rows) + rows_a10
                    pool_a9 = list(seed_rows) + rows_a9
                    parent_a10 = n3_model
                    parent_a9 = n3_model
                    res_a10 = n3_resume
                    res_a9 = n3_resume
                else:
                    pool_a10 = pool_a10 + rows_a10
                    pool_a9 = pool_a9 + rows_a9
                    parent_a10 = ab_root / "A10_full_g1/model.pt"
                    parent_a9 = ab_root / "A9_base_g1/model.pt"
                    res_a10 = ab_root / "A10_full_g1/resume.pt"
                    res_a9 = ab_root / "A9_base_g1/resume.pt"

                for arm, pool, par, res, extra_cnt in (
                    ("A10_full", pool_a10, parent_a10, res_a10, counts_a10),
                    ("A9_base", pool_a9, parent_a9, res_a9, {"self_only": len(rows_a9)}),
                ):
                    fdir = ab_root / f"{arm}_g{gen_i}"
                    fdir.mkdir(parents=True, exist_ok=True)
                    fit = ac._train_on_pool(
                        fdir, pool, par, res, gen_i,
                        batch_size=128, amp_bf16=False, epochs_override=2, lr_start=1e-4, lr_cycle_start=1,
                    )
                    val = ac._eval_quiet_and_proof(fdir / "model.pt")
                    arms_out[arm].append(dict(gen=gen_i, pool_rows=len(pool), counts=extra_cnt, fit=fit, val=val))
                    print(f"ABL {arm} g{gen_i} pool={len(pool)} mse={val['quiet_mse']:.5f} corr={val['quiet_corr']:+.4f} ce={val['quiet_ce']:.4f} p3_mse={val['proof3_raw_mse']:.4f}", flush=True)

    d_mse = arms_out["A10_full"][-1]["val"]["quiet_mse"] - arms_out["A9_base"][-1]["val"]["quiet_mse"]
    d_corr = arms_out["A10_full"][-1]["val"]["quiet_corr"] - arms_out["A9_base"][-1]["val"]["quiet_corr"]
    d_ce = arms_out["A10_full"][-1]["val"]["quiet_ce"] - arms_out["A9_base"][-1]["val"]["quiet_ce"]
    d_p3 = arms_out["A10_full"][-1]["val"]["proof3_raw_mse"] - arms_out["A9_base"][-1]["val"]["proof3_raw_mse"]
    out = dict(
        schema="quartz-p2-a10-ablation-v1",
        parent_n3_sha256=digest(n3_model),
        engine_sha256=digest(exe),
        shared_games_per_gen=64,
        vblocks=4,
        teacher_free_I9=True,
        elapsed_s=round(time.monotonic() - t0, 2),
        arms=arms_out,
        gen2_delta_a10_minus_a9=dict(
            quiet_mse=round(d_mse, 6),
            quiet_corr=round(d_corr, 6),
            quiet_ce=round(d_ce, 6),
            proof3_raw_mse=round(d_p3, 6),
        ),
        human_elo=None,
    )
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(out["gen2_delta_a10_minus_a9"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
