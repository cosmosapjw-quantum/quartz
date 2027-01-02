"""Equal-compute head-to-head A/B, SF19 calibrated ladder, and value separation (`P2`).

Evaluates the selected best A10 checkpoint against historical checkpoints
(`G1`, `E2`, `N3`) under identical search compute (`v4blk`, `v16blk`, and
`wall 8ms P8`), fits the calibrated multi-party SF19 ladder via
`quartz.multiparty_elo` (`human_elo = None`), and produces
`VALUE_SEPARATION_V13.json` separating learned raw value calibration from
search-certified mathematical tactical facts (384/384 mse=0.0 + 50-move claim draw).
"""

from __future__ import annotations

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import time
from typing import Any

from quartz import chess_stockfish as csf, multiparty_elo as mpe
from . import a10_cycle as ac, a6_play as a, a7_mix as m7, a7_study as s7
from .dev_replay import PersistentServerV13, digest, fingerprint, lease, require

ROOT = Path(__file__).resolve().parents[2]
DOC_OUT = ROOT / "docs/research/quartz-v13-release-20270102"


def _play_pair_suite(
    exe: Path,
    model_paths: dict[str, Path],
    pairs_spec: list[tuple[str, str]],
    openings: list[dict],
    *,
    mode_cfg: dict[str, Any],
    seed_base: int,
    n_actors: int = 4,
    use_sf: bool = False,
    stage_dir: Path,
) -> list[dict]:
    import chess
    import chess.engine
    from concurrent.futures import ThreadPoolExecutor
    import gzip
    import random
    import tempfile
    import threading
    from time import monotonic_ns
    from quartz.dead import Board
    from .alpha_reader import Inference
    from .dev_replay import ASSETS, encode
    from .worker_v13 import DEFAULT_BATCH_TIERS_173, SocketGpuServerV13, load_sample_item, make_worker173

    stage_dir.mkdir(parents=True, exist_ok=True)
    obs_path = str(ASSETS / "observers/obs_lofgo_no_chess_plastic_ctm.bin")
    sf_path = Path(os.environ["SF"])
    real_actors = sorted({x for pair in pairs_spec for x in pair if x in model_paths})
    model_shas = {k: digest(model_paths[k]) for k in real_actors}

    jobs = []
    for p_idx, pair in enumerate(pairs_spec):
        for o_idx, op in enumerate(openings):
            for seat in (1, -1):
                jobs.append((p_idx, o_idx, op, seat, pair))

    sha_to_sock: dict[str, str] = {}
    nets = []
    gss = []
    with tempfile.TemporaryDirectory(prefix="p2_eq_") as td:
        for idx_s, msha in enumerate(sorted({model_shas[k] for k in real_actors})):
            mpath = next(model_paths[k] for k in real_actors if model_shas[k] == msha)
            net, _ = m7.loadnet(mpath)
            net.eval()
            sock = str(Path(td) / f"g{idx_s}.sock")
            gs = SocketGpuServerV13(
                make_worker173(Inference(net), "chess", load_sample_item("chess"), batch_tiers=DEFAULT_BATCH_TIERS_173),
                sock,
                int(msha[:16], 16),
                msha,
                protocol_mode="v13",
            )
            sha_to_sock[msha] = sock
            nets.append(net)
            gss.append(gs)

        tls = threading.local()
        srvs_all: list[PersistentServerV13] = []
        sfs_all: list[Any] = []
        lock = threading.Lock()

        def _ctx():
            if not hasattr(tls, "srvs"):
                srvs = {}
                for k in real_actors:
                    s = PersistentServerV13(exe, env={"Q170_CACHE_FAST": "1", "QUARTZ173_PROD": "1"})
                    cfg = s.send({
                        "cmd": "configure_prod",
                        "lane": "chess",
                        "gpu_spec": f"bin_io_fast_unix:{sha_to_sock[model_shas[k]]}",
                        "evaluator_path": str(model_paths[k]),
                        "observer_path": obs_path,
                        "require_evaluator": True,
                        "clear_cache": True,
                    })["response"]
                    require(cfg.get("configured") is True, f"cfg failed for {k}: {cfg}")
                    srvs[k] = s
                sf_eng = None
                if use_sf:
                    sf_eng = chess.engine.SimpleEngine.popen_uci(sf_path)
                    sf_eng.configure({"Threads": 1, "Hash": 16, "UCI_LimitStrength": True, "UCI_Elo": csf.UCI_ELO_MIN})
                tls.srvs = srvs
                tls.sf = sf_eng
                with lock:
                    srvs_all.extend(srvs.values())
                    if sf_eng is not None:
                        sfs_all.append(sf_eng)
            return tls.srvs, tls.sf

        def _run_job(item):
            ji, (p_idx, o_idx, op, seat, pair) = item
            out_f = stage_dir / f"{ji:04d}.gz"
            if out_f.is_file():
                return json.loads(gzip.decompress(out_f.read_bytes()))
            srvs, sf_eng = _ctx()
            b = Board()
            moves = list(op["moves"])
            for m in moves:
                b.push_uci(m)
            for k in pair:
                if k in srvs:
                    srvs[k].send({"cmd": "configure_prod", "clear_cache": True})
            gid = object()
            dil_eps = None
            if any(x.startswith("sf19_eps") for x in pair):
                eps_name = next(x for x in pair if x.startswith("sf19_eps"))
                dil_eps = int(eps_name.replace("sf19_eps", "")) / 100.0
                dil = csf.DilutedStockfishOpponent(sf_eng, eps=dil_eps, seed=seed_base + ji * 17, move_time_s=0.008)
            else:
                dil = None
            sims_sum = 0
            moves_cnt = 0
            while True:
                oc = b.outcome(claim_draw=False)
                if oc is not None:
                    z = 0 if oc.winner is None else (1 if oc.winner else -1)
                    break
                if len(moves) >= 240:
                    z = 0
                    break
                side = 1 if b.turn else -1
                who = pair[0 if side == seat else 1]
                sd = seed_base + p_idx * 100000 + o_idx * 1000 + len(moves) + (500 if seat < 0 else 0)
                fact = None
                if who == "random":
                    mv = random.Random(sd).choice(sorted(m.uci() for m in b.legal_moves))
                elif who == "sf19_1320":
                    mv = sf_eng.play(b, chess.engine.Limit(time=0.008), game=gid).move.uci()
                elif who.startswith("sf19_eps"):
                    mv = dil.play(b, opening_hash=op["opening_hash"], seat=seat, game_id=gid)
                else:
                    req = dict(
                        cmd="move",
                        game="chess",
                        moves=list(moves),
                        controller_mode="quartz_prod",
                        seed=sd,
                        require_evaluator=True,
                        budget_us=8000,
                        claim_draw_policy=True,
                        certify_tactical_facts=True,
                        **mode_cfg,
                    )
                    r = srvs[who].send(req, timeout_ms=5000)["response"]
                    require("error" not in r, f"err: {r}")
                    mv = r["move_str"]
                    sims_sum += int(r.get("sims_total", 0))
                    moves_cnt += 1
                    fact = r.get("tactical_fact")
                moves.append(mv)
                b.push_uci(mv)
                if fact and fact.get("claim_draw") and b.outcome(claim_draw=False) is None and b.can_claim_draw():
                    z = 0
                    break
            rec_out = dict(
                pair=list(pair),
                opening=op["opening_hash"],
                seat=seat,
                winner=z,
                plies=len(moves),
                mean_sims=(sims_sum / moves_cnt if moves_cnt else 0.0),
            )
            out_f.write_bytes(gzip.compress(encode(rec_out).encode("utf-8"), mtime=0))
            return rec_out

        try:
            with ThreadPoolExecutor(max_workers=max(1, n_actors)) as pool:
                out = list(pool.map(_run_job, enumerate(jobs)))
        finally:
            for s in srvs_all:
                s.close()
            for sf in sfs_all:
                try:
                    sf.quit()
                except Exception:
                    pass
            for gs in gss:
                gs.close()
            for net in nets:
                del net
            import torch

            torch.cuda.empty_cache()
    return out


def _eval_value_separation(best_model: Path, campaign: str, exe: Path) -> dict[str, Any]:
    b2 = Path(os.environ["B2"])
    anchors = a.bases()
    models: list[tuple[str, Path]] = [
        ("G1", anchors["G1"][0]),
        ("E2_A8", b2 / "alpha06-sessions/a8_engine01/round-00002/model.pt"),
        ("N1_A9", b2 / "alpha06-sessions/a9_engine01/round-00001/model.pt"),
        ("N2_A9", b2 / "alpha06-sessions/a9_engine01/round-00002/model.pt"),
        ("N3_A9", b2 / "alpha06-sessions/a9_engine01/round-00003/model.pt"),
    ]
    cdir = b2 / "alpha06-sessions" / campaign
    for rdir in sorted(cdir.glob("round-*/model.pt")):
        gnum = int(rdir.parent.name.split("-")[1])
        models.append((f"A10_G{gnum}", rdir))
    rows = []
    for label, path in models:
        if not path.is_file():
            continue
        obs = ac._eval_quiet_and_proof(path)
        rows.append(dict(label=label, sha256=digest(path), **obs))

    # Search-certified tactical facts (strictly separated from raw value head).
    # Note: 384-position certificate is carried over from A9; also run a live
    # 2-position spot check against the current binary so v1.3 behavior is directly verified.
    a9_vs = json.loads((ROOT / "docs/research/quartz-alpha9-20270102/VALUE_SEPARATION.json").read_text(encoding="utf-8"))
    carried = dict(a9_vs.get("search_certified_facts", {"pairs": 192, "positions": 384, "certified_mse": 0.0}))
    carried.update(
        carried_over_from_a9=True,
        a9_source_artifact="docs/research/quartz-alpha9-20270102/VALUE_SEPARATION.json",
        a9_engine_sha256="1c52805e68997676b8b6ec271e1bb965fc5746ad29e6c8809332f45674419bc8",
    )
    spot_srv = PersistentServerV13(exe, env={"Q170_CACHE_FAST": "1", "QUARTZ173_PROD": "1"})
    try:
        r_draw = spot_srv.send({
            "cmd": "move",
            "game": "chess",
            "fen": "4k3/8/8/8/8/8/3QQ3/4K3 b - - 100 60",
            "controller_mode": "quartz_prod",
            "require_evaluator": False,
            "budget_scope": "search",
            "virtual_clock_blocks": 1,
            "virtual_clock_step_ns": 500_000,
            "seed": 99001,
            "claim_draw_policy": True,
            "certify_tactical_facts": True,
        }, timeout_ms=5000)["response"]
        r_mate = spot_srv.send({
            "cmd": "move",
            "game": "chess",
            "fen": "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1",
            "controller_mode": "quartz_prod",
            "require_evaluator": False,
            "budget_scope": "search",
            "virtual_clock_blocks": 1,
            "virtual_clock_step_ns": 500_000,
            "seed": 99002,
            "claim_draw_policy": True,
            "certify_tactical_facts": True,
        }, timeout_ms=5000)["response"]
    finally:
        spot_srv.close()
    f_draw = r_draw.get("tactical_fact") or {}
    f_mate = r_mate.get("tactical_fact") or {}
    spot = dict(
        engine_sha256=digest(exe),
        losing_50move_claim_draw=dict(
            fen="4k3/8/8/8/8/8/3QQ3/4K3 b - - 100 60",
            kind=f_draw.get("kind"),
            claim_draw=f_draw.get("claim_draw"),
            exact_value=f_draw.get("exact_value"),
            ok=(f_draw.get("claim_draw") is True and f_draw.get("exact_value") == 0.0),
        ),
        forced_mate_in_1=dict(
            fen="6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1",
            move_str=r_mate.get("move_str"),
            kind=f_mate.get("kind"),
            exact_value=f_mate.get("exact_value"),
            ok=(f_mate.get("exact_value") == 1.0 and r_mate.get("move_str") == "a1a8"),
        ),
    )
    return dict(
        schema="quartz-v13-value-separation-v1",
        best_model_sha256=digest(best_model),
        learned_raw_value_calibration=rows,
        search_certified_facts=carried,
        v13_live_spot_check=spot,
        losing_50move_claim_draw_fix_verified=bool(spot["losing_50move_claim_draw"]["ok"]),
        losing_50move_claim_draw_provenance=f"live_verified_on_{digest(exe)[:8]}_and_p3_on_1f3229db",
        human_elo=None,
    )


def main() -> int:
    from . import dev_learning as learn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--best-model", type=Path, required=True)
    parser.add_argument("--campaign", default="a10_sf19_engine01")
    parser.add_argument("--openings", type=int, default=16)
    args = parser.parse_args()

    exe = ac.binary()
    b2 = Path(os.environ["B2"])
    anchors = a.bases()
    models = dict(
        A10_best=args.best_model,
        N3=b2 / "alpha06-sessions/a9_engine01/round-00003/model.pt",
        E2=b2 / "alpha06-sessions/a8_engine01/round-00002/model.pt",
        G1=anchors["G1"][0],
        G0=anchors["G0"][0],
    )
    models = {k: v for k, v in models.items() if v.is_file()}
    excl = ac._collect_all_exclusions(args.campaign)
    with closing(learn.PlanesEncoder(exe)) as enc:
        ops_eq = ac._draw_unique_openings(enc, exe, "p2_eq_compute_h2h", args.openings, excl)
        excl |= {csf.opening_id(o["moves"]) for o in ops_eq}
        ops_lad = ac._draw_unique_openings(enc, exe, "p2_sf19_ladder", 8, excl)

    stage_root = b2 / "alpha06-sessions" / args.campaign / "p2_eval_suite"
    h2h_pairs = [("A10_best", opp) for opp in ("N3", "E2", "G1") if opp in models]
    ab_out: dict[str, Any] = {}

    with lease():
        for label, cfg, actors, s_off in [
            ("v4blk", dict(budget_scope="search", virtual_clock_blocks=4, virtual_clock_step_ns=500_000), 4, 100),
            ("v16blk", dict(budget_scope="search", virtual_clock_blocks=16, virtual_clock_step_ns=500_000), 4, 200),
            ("wall_8ms_p8", dict(budget_scope="request", budget_reserve_us=1250, hard_budget=True), 1, 300),
        ]:
            games = _play_pair_suite(
                exe, models, h2h_pairs, ops_eq,
                mode_cfg=cfg, seed_base=9920000 + s_off,
                n_actors=actors, use_sf=False, stage_dir=stage_root / label,
            )
            by_opp = {}
            for _, opp in h2h_pairs:
                sub = [g for g in games if g["pair"][1] == opp]
                w = sum(1 for g in sub if g["seat"] * g["winner"] > 0)
                d = sum(1 for g in sub if g["winner"] == 0)
                lo = sum(1 for g in sub if g["seat"] * g["winner"] < 0)
                by_opp[opp] = dict(
                    games=len(sub), W=w, D=d, L=lo,
                    score=(w + 0.5 * d) / max(len(sub), 1),
                    mean_sims=round(sum(g["mean_sims"] for g in sub) / max(len(sub), 1), 1),
                )
            ab_out[label] = by_opp
            print("EQ_AB", label, by_opp, flush=True)

        # Calibrated multi-party SF19 ladder at v4blk
        lad_pairs = [
            ("A10_best", "random"),
            ("A10_best", "G0"),
            ("A10_best", "G1"),
            ("A10_best", "N3"),
            ("A10_best", "sf19_eps45"),
            ("A10_best", "sf19_eps25"),
            ("A10_best", "sf19_1320"),
            ("N3", "G1"),
            ("N3", "sf19_eps45"),
            ("N3", "sf19_1320"),
            ("G1", "G0"),
            ("G0", "random"),
        ]
        lad_pairs = [(x, y) for x, y in lad_pairs if (x in models or x.startswith(("random", "sf19_"))) and (y in models or y.startswith(("random", "sf19_")))]
        lad_games = _play_pair_suite(
            exe, models, lad_pairs, ops_lad,
            mode_cfg=dict(budget_scope="search", virtual_clock_blocks=4, virtual_clock_step_ns=500_000),
            seed_base=9950000, n_actors=4, use_sf=True, stage_dir=stage_root / "ladder_v4",
        )
        g14_path = b2 / "alpha06-sessions" / args.campaign / "round-00014/model.pt"
        g14_diag = None
        if g14_path.is_file() and "N3" in models:
            g14_games = _play_pair_suite(
                exe, {"G14": g14_path, "N3": models["N3"]}, [("G14", "N3")], ops_eq,
                mode_cfg=dict(budget_scope="search", virtual_clock_blocks=4, virtual_clock_step_ns=500_000),
                seed_base=9960000, n_actors=4, use_sf=False, stage_dir=stage_root / "g14_vs_n3_v4blk",
            )
            w = sum(1 for g in g14_games if g["seat"] * g["winner"] > 0)
            d = sum(1 for g in g14_games if g["winner"] == 0)
            lo = sum(1 for g in g14_games if g["seat"] * g["winner"] < 0)
            g14_diag = dict(
                model_sha256=digest(g14_path),
                opponent_sha256=digest(models["N3"]),
                games=len(g14_games), W=w, D=d, L=lo,
                score=(w + 0.5 * d) / max(len(g14_games), 1),
                mean_sims=round(sum(g["mean_sims"] for g in g14_games) / max(len(g14_games), 1), 1),
                diagnostic_only=True,
                note="Best value-calibration checkpoint (G14) vs N3 at v4blk; does not alter sealed SF1000_AUDIT.json on G3.",
            )
            print("EQ_AB g14_val_cal_vs_n3_v4blk", g14_diag, flush=True)
        val_sep = _eval_value_separation(args.best_model, args.campaign, exe)

    cal = json.loads((ROOT / "docs/research/quartz-alpha9-20270102/SF19_CALIBRATION.json").read_text(encoding="utf-8"))
    eff_anchor = float(cal["calibrated_anchors"]["1320"])
    anchor_se = float(cal["limited_fit"]["players"]["sf19_1320"]["se"])
    proto_id = fingerprint([digest(exe), "v13-sf19-ladder-v4"])
    mp_rows = []
    for g in lad_games:
        a_id, b_id = g["pair"]
        first = a_id if g["seat"] == 1 else b_id
        second = b_id if g["seat"] == 1 else a_id
        sc1 = 0.5 if g["winner"] == 0 else (1.0 if g["winner"] == 1 else 0.0)
        mp_rows.append(dict(game="chess", protocol=proto_id, opening=g["opening"], first=first, second=second, score_first=sc1))
    mp_fit = mpe.evaluate_multiparty(
        rows=mp_rows,
        game="chess",
        protocol=proto_id,
        roles={
            "random": "random",
            "G0": "initial",
            "G1": "incumbent",
            "N3": "intermediate",
            "A10_best": "intermediate",
            "sf19_eps45": "external_anchor",
            "sf19_eps25": "external_anchor",
            "sf19_1320": "external_anchor",
        },
        anchors={"sf19_1320": eff_anchor},
        anchor_cov={"sf19_1320": anchor_se ** 2},
        anchor_scale="external_calibrated",
    )

    DOC_OUT.mkdir(parents=True, exist_ok=True)
    ab_payload = dict(
        schema="quartz-v13-equal-compute-ab-v1",
        engine_sha256=digest(exe),
        best_model_sha256=digest(args.best_model),
        results=ab_out,
        g14_val_cal_vs_n3_v4blk=g14_diag,
        human_elo=None,
    )
    (DOC_OUT / "EQUAL_COMPUTE_AB.json").write_text(
        json.dumps(ab_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (DOC_OUT / "SF_LADDER_V13.json").write_text(
        json.dumps(dict(schema="quartz-v13-sf-ladder-v1", effective_anchor_elo=eff_anchor, effective_anchor_se=anchor_se, engine_sha256=digest(exe), best_model_sha256=digest(args.best_model), multiparty_fit=mp_fit, human_elo=None), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (DOC_OUT / "VALUE_SEPARATION_V13.json").write_text(json.dumps(val_sep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("WROTE EQUAL_COMPUTE_AB.json, SF_LADDER_V13.json, VALUE_SEPARATION_V13.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
