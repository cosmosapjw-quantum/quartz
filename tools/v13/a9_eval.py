"""A9 live GPU evaluations: value separation, claim-draw integration,
64-pair Stockfish-1000 campaign with `{[%emt ...]}` PGN timestamps, and
calibrated multi-rung Stockfish BT ladder (including diluted intermediate rungs).
"""

from __future__ import annotations

from contextlib import closing, ExitStack
import json
import os
from pathlib import Path
import random
from unittest.mock import patch

from quartz import chess_stockfish as csf, panel_elo as pe
from . import (
    a6_play as a,
    a7_cycle as c7,
    a7_mix as m7,
    a7_study as s7,
    a8_cycle as c8,
    a8_study as st8,
    a9_cycle as c9,
    dev_learning as learn,
)
from .dev_replay import digest, require

TODAY_PGN = "2027.01.02"
DOC = Path(__file__).resolve().parents[2] / "docs/research/quartz-alpha9-20270102"
A7_DOC = Path(__file__).resolve().parents[2] / "docs/research/quartz-alpha7-20270101"


def _write_atomic(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fp:
        fp.write(raw)
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(tmp, path)


def _format_pgn_with_emt(
    moves: list[str],
    turn_ns: list[int],
    *,
    candidate: str,
    opp: str,
    seat: int,
    k: int,
    clock: str,
    result: str,
    term: str,
) -> str:
    from quartz.dead import Board

    b = Board()
    tokens = []
    for idx, mv in enumerate(moves):
        if b.turn:
            tokens.append(f"{b.fullmove_number}.")
        m = b.parse_uci(mv)
        tokens.append(b.san(m))
        if idx >= 8:
            t_ns = int(turn_ns[idx - 8])
            tokens.append(csf.format_emt_comment(max(0, t_ns)))
        b.push(m)
    tokens.append(result)
    w, bk = (candidate, opp)[::seat]
    headers = [
        '[Event "Quartz stockfish"]',
        '[Site "Local"]',
        f'[Date "{TODAY_PGN}"]',
        f'[Round "{k}"]',
        f'[White "{w}"]',
        f'[Black "{bk}"]',
        f'[Result "{result}"]',
        f'[TimeControl "{clock}"]',
        f'[Termination "{term}"]',
    ]
    return "\n".join(headers) + "\n\n" + " ".join(tokens) + "\n"


def _collect_exclusions() -> list[str]:
    seen = set()
    b2 = Path(os.environ["B2"]) / "alpha06-sessions"
    for sess in ("readiness01", "a7_engine01", "a8_engine01", "a9_engine01"):
        sdir = b2 / sess
        if not sdir.is_dir():
            continue
        for roster in sorted(sdir.glob("round-*/roster.json")):
            data = json.loads(roster.read_text(encoding="utf-8"))
            for part in ("train", "eval"):
                for op in data.get(part, []):
                    seen.add(csf.opening_id(op["moves"]))
    return sorted(seen)


def _draw_openings(enc, exe: Path, label: str, n_pairs: int, excluded: set[str]) -> list[dict]:
    chosen = []
    used = set(excluded)
    for salt in range(24):
        bank = learn.opening_pools(enc, exe, ["chess"], f"L04_alpha09_{label}_{salt}")
        for part in ("eval", "train"):
            for op in bank[part]["chess"]:
                oid = csf.opening_id(op["moves"])
                if oid not in used:
                    used.add(oid)
                    chosen.append(op)
                    if len(chosen) == n_pairs:
                        return chosen
    require(False, f"insufficient unseen openings ({len(chosen)}/{n_pairs})")


def _quiet_bias_variance(net, quiet: list[dict]) -> dict:
    import torch

    zs = [float(r["terminal_z"]) for r in quiet]
    vals = []
    net.eval()
    with torch.no_grad():
        for i in range(0, len(quiet), 64):
            b = learn.build_batch(quiet[i : i + 64])
            _, v, *_ = net(b)
            vals.extend(v.flatten().tolist())
    n = len(vals)
    mean_z = sum(zs) / n
    mean_v = sum(vals) / n
    std_z = (sum((z - mean_z) ** 2 for z in zs) / n) ** 0.5
    std_v = (sum((x - mean_v) ** 2 for x in vals) / n) ** 0.5
    cov = sum((x - mean_v) * (z - mean_z) for x, z in zip(vals, zs)) / n
    corr = cov / (std_v * std_z + 1e-12)
    return dict(
        quiet_mean_z=mean_z,
        quiet_mean_v=mean_v,
        quiet_std_v=std_v,
        quiet_corr=corr,
    )


def run_value_separation(n_paths: dict[str, Path], out_path: Path) -> dict:
    import torch

    a.c.tr.configure()
    torch.set_num_threads(1)
    study_root = Path(os.environ.get("R7") or (Path(os.environ["B2"]) / "a7")) / "study"
    quiet = s7.read(study_root / "paired/quiet.gz")
    proof3 = s7.read(study_root / "balance/pairs.gz")

    def _eval_ckpt(path: Path) -> dict:
        net, _ = m7.loadnet(path)
        obs = m7.observe(net, proof3, quiet)
        bv = _quiet_bias_variance(net, quiet)
        del net
        return dict(
            sha=digest(path),
            quiet_mse=obs["control"]["mse"],
            quiet_ce=obs["control"]["ce"],
            quiet_zero_mse=obs["control"]["zero_mse"],
            quiet_n=obs["control"]["n"],
            **bv,
            proof3_raw_mse=obs["proof"]["mse"],
            proof3_raw_top1=obs["proof"]["top1"],
            proof3_raw_correct=obs["proof"]["correct"],
            proof3_raw_ordered=obs["proof"]["ordered"],
        )

    raw_eval = {}
    for label, path in n_paths.items():
        row = _eval_ckpt(path)
        raw_eval[label] = row
        print(
            f"A9_VALSEP {label}: quiet_mse={row['quiet_mse']:.6f} "
            f"(zero={row['quiet_zero_mse']:.6f}) mean_v={row['quiet_mean_v']:+.4f} "
            f"std_v={row['quiet_std_v']:.4f} corr={row['quiet_corr']:+.4f} "
            f"proof3_raw_top1={row['proof3_raw_top1']}/64",
            flush=True,
        )

    b2_sess = Path(os.environ["B2"]) / "alpha06-sessions"
    ref_paths = {
        "G1": a.bases()["G1"][0],
        "F2_A7": b2_sess / "a7_engine01/round-00002/model.pt",
        "E2_A8": b2_sess / "a8_engine01/round-00002/model.pt",
    }
    baseline_reference = {
        label: _eval_ckpt(rpath) for label, rpath in ref_paths.items() if rpath.is_file()
    }

    exe = c9.binary()
    latest_label = sorted(n_paths.keys())[-1]
    latest_path = n_paths[latest_label]
    latest_sha = digest(latest_path)
    with (
        patch.object(a, "binary", c9.binary),
        closing(learn.PlanesEncoder(exe)) as enc,
        a.c.LegalProbe(exe) as rules,
        ExitStack() as st,
    ):
        srv, osh = a.setup(st, enc, {latest_label: (latest_path, latest_sha)})
        search_cert = st8._search_certify_epds(
            enc,
            rules,
            srv[latest_label],
            latest_sha,
            osh,
            [A7_DOC / "ONE.json", A7_DOC / "TWO.json", A7_DOC / "THREE.json"],
        )
    print(f"A9_SEARCH_CERTIFIED: {search_cert}", flush=True)
    payload = dict(
        engine=digest(exe),
        candidate=latest_label,
        candidate_sha=latest_sha,
        raw_neural=raw_eval,
        baseline_reference=baseline_reference,
        search_certified_facts=search_cert,
    )
    _write_atomic(out_path, payload)
    return payload


def run_claim_draw_integration(model_path: Path, out_path: Path) -> dict:
    """Verify live GPU A9 engine claims draw when losing and declines when winning."""
    import torch

    a.c.tr.configure()
    torch.set_num_threads(1)
    exe = c9.binary()
    model_sha = digest(model_path)
    cases = []
    with (
        patch.object(a, "binary", c9.binary),
        closing(learn.PlanesEncoder(exe)) as enc,
        ExitStack() as st,
    ):
        srv, _ = a.setup(st, enc, {"N": (model_path, model_sha)})
        for label, fen, moves in [
            (
                "losing_two_queens_down_3fold",
                "7k/8/8/8/Q7/8/3Q4/4K3 w - - 0 40",
                ["a4b4", "h8g8", "b4a4", "g8h8", "a4b4", "h8g8", "b4a4"],
            ),
            (
                "winning_two_queens_up_3fold",
                "7k/8/8/8/Q7/8/3Q4/4K3 b - - 0 40",
                ["h8g8", "a4b4", "g8h8", "b4a4", "h8g8", "a4b4", "g8h8"],
            ),
            (
                "losing_two_queens_down_50m",
                "4k3/8/8/8/8/8/3QQ3/4K3 b - - 100 60",
                None,
            ),
            (
                "opening_cycle_equal_3fold",
                None,
                ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"],
            ),
        ]:
            srv["N"][0].send(dict(cmd="configure_prod", clear_cache=True))
            req = dict(
                cmd="move",
                game="chess",
                controller_mode=a.d.A,
                budget_us=8000,
                seed=9300100,
                claim_draw_policy=True,
                certify_tactical_facts=True,
            )
            if fen is not None:
                req["fen"] = fen
            if moves is not None:
                req["moves"] = moves
            resp = a.c.arena.c.c.play.send(srv["N"], req)["response"]
            fact = resp.get("tactical_fact") or {}
            cases.append(
                dict(
                    label=label,
                    move_str=resp["move_str"],
                    root_value=resp.get("root_value"),
                    request_wall_ms=resp.get("request_wall_ms"),
                    request_deadline_miss=resp.get("request_deadline_miss"),
                    tactical_fact=fact,
                )
            )
            print(f"CLAIM_DRAW_CASE {label}: {fact}", flush=True)
    by_label = {c["label"]: c["tactical_fact"] for c in cases}
    require(
        by_label["losing_two_queens_down_3fold"].get("claim_draw") is True,
        f"losing 3-fold failed to claim draw: {by_label['losing_two_queens_down_3fold']}",
    )
    require(
        bool(by_label["winning_two_queens_up_3fold"].get("claim_draw")) is False,
        f"winning 3-fold falsely claimed draw: {by_label['winning_two_queens_up_3fold']}",
    )
    payload = dict(engine=digest(exe), model_sha=model_sha, cases=cases)
    _write_atomic(out_path, payload)
    return payload


def run_sf19_calibration(out_path: Path, n_pairs: int = 16) -> dict:
    """Empirically calibrate Stockfish 19 UCI_Elo tiers onto legacy CCRL Elo."""
    import chess
    import chess.engine
    import math
    from quartz.dead import Board

    sf19_path = Path(os.environ["SF"])
    sf19_sha = digest(sf19_path)
    require(sf19_sha == csf.STOCKFISH_19_SHA256, f"unexpected SF19 SHA: {sf19_sha}")
    sf16_path = sf19_path.parent / "stockfish-16-00628bd9c9855c1b"
    sf16_sha = digest(sf16_path)
    require(sf16_sha == csf.STOCKFISH_16_LEGACY_SHA256, f"unexpected SF16 SHA: {sf16_sha}")

    exe = c9.binary()
    used = set(_collect_exclusions())
    with (
        patch.object(chess, "Board", Board),
        closing(learn.PlanesEncoder(exe)) as enc,
    ):
        ops = _draw_openings(enc, exe, "sf19_calibration", n_pairs, used)

    def _play_edge(eng_a, eng_b, max_plies: int = 240) -> tuple[int, int, int]:
        lim = chess.engine.Limit(time=0.008)
        w = d = lo = 0
        for op in ops:
            for seat in (True, False):
                b = chess.Board()
                for m in op["moves"]:
                    b.push_uci(m)
                while not b.is_game_over(claim_draw=True) and b.ply() < max_plies:
                    eng = eng_a if (b.turn == seat) else eng_b
                    b.push(eng.play(b, lim).move)
                oc = b.outcome(claim_draw=True)
                if oc is None or oc.winner is None:
                    d += 1
                elif oc.winner == seat:
                    w += 1
                else:
                    lo += 1
        return w, d, lo

    limited_edges = [
        ("sf19_1320", "sf16_1320"),
        ("sf19_1530", "sf16_1320"),
        ("sf19_1530", "sf16_1450"),
        ("sf19_1600", "sf16_1450"),
        ("sf19_1600", "sf16_1600"),
        ("sf19_1320", "sf19_1530"),
        ("sf19_1530", "sf19_1600"),
    ]
    limited_matches = []
    with ExitStack() as st:
        engines = {}
        for key, path, elo_val in [
            ("sf19_1320", sf19_path, 1320),
            ("sf19_1530", sf19_path, 1530),
            ("sf19_1600", sf19_path, 1600),
            ("sf16_1320", sf16_path, 1320),
            ("sf16_1450", sf16_path, 1450),
            ("sf16_1600", sf16_path, 1600),
        ]:
            eng = chess.engine.SimpleEngine.popen_uci(path)
            st.callback(eng.quit)
            eng.configure(
                {"Threads": 1, "Hash": 16, "UCI_LimitStrength": True, "UCI_Elo": elo_val}
            )
            engines[key] = eng
        for a_, b_ in limited_edges:
            w, d, lo = _play_edge(engines[a_], engines[b_])
            limited_matches.append((a_, b_, w, d, lo))
            print(f"SF19_CAL {a_} vs {b_}: W={w} D={d} L={lo}", flush=True)

        sf19_full = chess.engine.SimpleEngine.popen_uci(sf19_path)
        st.callback(sf19_full.quit)
        sf19_full.configure({"Threads": 1, "Hash": 16, "UCI_LimitStrength": False})
        sf16_full = chess.engine.SimpleEngine.popen_uci(sf16_path)
        st.callback(sf16_full.quit)
        sf16_full.configure({"Threads": 1, "Hash": 16, "UCI_LimitStrength": False})
        fw, fd, fl = _play_edge(sf19_full, sf16_full)
        fp = (fw + 0.5 * fd) / (fw + fd + fl)
        f_delta = 400.0 * math.log10(fp / (1.0 - fp)) if 0.0 < fp < 1.0 else None
        print(
            f"SF19_CAL_FULL sf19_full vs sf16_full: W={fw} D={fd} L={fl} score={fp:.4f} delta={f_delta}",
            flush=True,
        )

    fit = csf.calibrate_ladder(
        matches=limited_matches,
        anchors=[
            dict(id="sf16_1320", engine_hash=sf16_sha, target_elo=1320.0),
            dict(id="sf16_1450", engine_hash=sf16_sha, target_elo=1450.0),
            dict(id="sf16_1600", engine_hash=sf16_sha, target_elo=1600.0),
        ],
    )
    players = fit["players"]
    cal_anchors = {
        "1320": round(float(players["sf19_1320"]["calibrated_sf_elo"]), 2),
        "1530": round(float(players["sf19_1530"]["calibrated_sf_elo"]), 2),
        "1600": round(float(players["sf19_1600"]["calibrated_sf_elo"]), 2),
    }
    payload = dict(
        schema="quartz-sf19-calibration-v1",
        stockfish_19_sha256=sf19_sha,
        stockfish_16_sha256=sf16_sha,
        stockfish_19_version=csf.STOCKFISH_19_VERSION,
        sf19_ccrl_full_elo=csf.STOCKFISH_19_CCRL_FULL_ELO,
        sf16_ccrl_full_elo=csf.STOCKFISH_16_CCRL_FULL_ELO,
        n_pairs=n_pairs,
        calibration_openings=[csf.opening_id(op["moves"]) for op in ops],
        limited_matches=[dict(a=a_, b=b_, W=w, D=d, L=lo) for a_, b_, w, d, lo in limited_matches],
        limited_fit=fit,
        calibrated_anchors=cal_anchors,
        full_strength_h2h=dict(
            W=fw,
            D=fd,
            L=fl,
            score=fp,
            delta_elo=f_delta,
            sf19_ccrl_full_elo=csf.STOCKFISH_19_CCRL_FULL_ELO,
            sf16_ccrl_full_elo=csf.STOCKFISH_16_CCRL_FULL_ELO,
        ),
        note=(
            "Stockfish 19 changed PawnValue from 126 (SF16) to 208 without rescaling "
            "Skill::pick_best's /128 noise divisor; UCI_Elo tiers are empirically mapped "
            "onto the CCRL Elo scale anchored at Stockfish 16 {1320, 1450, 1600}."
        ),
    )
    _write_atomic(out_path, payload)
    print(f"SF19_CALIBRATED_ANCHORS={cal_anchors}", flush=True)
    return payload


def run_sf1000_64pairs(model_path: Path, label: str, out_dir: Path, n_pairs: int = 64) -> dict:
    import chess
    import chess.engine
    import torch
    from quartz.dead import Board

    a.c.tr.configure()
    torch.set_num_threads(1)
    require(n_pairs >= csf.MIN_CUTOFF_PAIRS, f"require >= {csf.MIN_CUTOFF_PAIRS} pairs")
    exe = c9.binary()
    model_sha = digest(model_path)
    sf_path = Path(os.environ["SF"])
    sf_sha = digest(sf_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    camp_path = out_dir / "SF1000_CAMPAIGN.json"
    wit_path = out_dir / "SF1000_WITNESS.json"
    audit_path = out_dir / "SF1000_AUDIT.json"
    pgn_path = out_dir / "SF1000.pgn"

    exclusions = _collect_exclusions()
    cal_path = out_dir / "SF19_CALIBRATION.json"
    spec = dict(
        game="chess",
        pool=csf.TARGET_POOL,
        target=1000,
        anchor_uci_elo=csf.UCI_ELO_MIN,
        stockfish_sha256=sf_sha,
        uci_options=dict(
            Threads=1,
            Hash=16,
            UCI_LimitStrength=True,
            UCI_Elo=csf.UCI_ELO_MIN,
        ),
        rules=csf.RULES,
        clock="v4blk+sf8ms",
        sampling=f"L04_alpha09_sf1000_eval_{n_pairs}pairs_emt_disjoint",
    )
    if sf_sha == csf.STOCKFISH_19_SHA256:
        require(cal_path.is_file(), f"missing Stockfish 19 calibration: {cal_path}")
        cal_doc = json.loads(cal_path.read_text(encoding="utf-8"))
        require(cal_doc["stockfish_19_sha256"] == sf_sha, "SF19 calibration SHA mismatch")
        exclusions = sorted(set(exclusions) | set(cal_doc.get("calibration_openings", [])))
        spec["stockfish_version"] = csf.STOCKFISH_19_VERSION
        spec["stockfish_full_elo"] = csf.STOCKFISH_19_CCRL_FULL_ELO
        spec["effective_anchor_elo"] = float(cal_doc["calibrated_anchors"]["1320"])
        spec["sampling"] = f"L04_alpha09_sf19_sf1000_eval_{n_pairs}pairs_emt_disjoint"
    opp = csf.opponent_id(spec)
    campaign = dict(spec=spec, exclusions=exclusions, attempts=[])
    used = set(exclusions)
    all_pgns = []

    with (
        patch.object(chess, "Board", Board),
        patch.object(a, "binary", c9.binary),
        closing(learn.PlanesEncoder(exe)) as enc,
        a.c.LegalProbe(exe) as rules,
    ):
        draw_tag = f"sf19_sf1000_{label}" if sf_sha == csf.STOCKFISH_19_SHA256 else f"sf1000_{label}"
        ops = _draw_openings(enc, exe, draw_tag, n_pairs, used)
        roster = [
            dict(unit_id=f"k1-u{i:02d}-{label}", moves=list(op["moves"]))
            for i, op in enumerate(ops)
        ]
        campaign["attempts"].append(dict(candidate=model_sha, roster=roster, results=None))
        pre_seals = csf.stamps(campaign)
        _write_atomic(camp_path, campaign)
        _write_atomic(wit_path, pre_seals)
        pre_reg = pre_seals[-1]["registration"]

        results = []
        void_reason = None
        claim_draw_fires = 0
        with ExitStack() as st:
            srv, osh = a.setup(st, enc, {label: (model_path, model_sha)})
            sf = chess.engine.SimpleEngine.popen_uci(sf_path)
            st.callback(sf.quit)
            sf.configure(spec["uci_options"])
            lim = chess.engine.Limit(time=0.008)
            for i, op in enumerate(ops):
                pair_pgns = []
                for seat in (1, -1):
                    g = c9.play_game(
                        op,
                        i,
                        seat,
                        (label, "sf"),
                        "virtual",
                        enc,
                        rules,
                        srv,
                        {label: model_sha},
                        osh,
                        sf,
                        claim_draw_policy=True,
                        certify_tactical_facts=True,
                        sf_limit=lim,
                    )
                    if g["winner"] is None:
                        void_reason = f"incomplete game i={i} seat={seat} plies={len(g['moves'])}"
                        break
                    if g["termination"] == "CLAIM_DRAW":
                        claim_draw_fires += 1
                    res = {1: "1-0", 0: "1/2-1/2", -1: "0-1"}[g["winner"]]
                    term = "claim draw" if g["termination"] == "CLAIM_DRAW" else "normal"
                    turn_ns = [int(t["ns"]) for t in g["turns"]]
                    pgn = _format_pgn_with_emt(
                        g["moves"],
                        turn_ns,
                        candidate=model_sha,
                        opp=opp,
                        seat=seat,
                        k=1,
                        clock=spec["clock"],
                        result=res,
                        term=term,
                    )
                    pair_pgns.append(pgn)
                    all_pgns.append(pgn)
                    if (i + 1) % 8 == 0 or i == 0:
                        print(
                            f"A9_SF1000 i={i:02d}/{n_pairs} seat={seat:+d} res={res} term={term} plies={len(g['moves'])}",
                            flush=True,
                        )
                if void_reason is not None:
                    break
                results.append(pair_pgns)

        campaign["attempts"][-1]["results"] = None if void_reason else results
        seals = csf.stamps(campaign)
        require(seals[-1]["registration"] == pre_reg, "registration drifted")
        _write_atomic(camp_path, campaign)
        _write_atomic(wit_path, seals)
        pgn_path.write_text("\n".join(all_pgns), encoding="utf-8")
        if void_reason is not None:
            out = dict(
                spec_sha=pe._digest(spec),
                final_receipt=seals[-1]["receipt"],
                void=True,
                reason=void_reason,
                claim_draw_fires=claim_draw_fires,
            )
        else:
            rep_k = csf.audit(
                campaign,
                seals,
                candidate=model_sha,
                spec=pe._digest(spec),
                receipt=seals[-1]["receipt"],
                excluded=exclusions,
                require_cutoff_power=True,
            )
            out = dict(
                spec_sha=pe._digest(spec),
                final_receipt=seals[-1]["receipt"],
                engine=digest(exe),
                label=label,
                claim_draw_fires=claim_draw_fires,
                audit=rep_k,
            )
            print(
                f"A9_SF1000_SEALED score={rep_k['score']:.4f} sf_elo={rep_k['sf_elo']} "
                f"ci={rep_k['sf_elo_interval']} sf_1000={rep_k['sf_1000']} "
                f"claim_draw_fires={claim_draw_fires}",
                flush=True,
            )
        _write_atomic(audit_path, out)
        return out


def run_ladder(n3_path: Path, out_path: Path, n_pairs: int = 8) -> dict:
    """Calibrated multi-rung Stockfish 19 ladder bridging [random .. sf1320_eps55 .. sf_1320 .. sf_1530 .. sf_1600]."""
    import chess
    import chess.engine
    import torch
    from quartz.dead import Board

    a.c.tr.configure()
    torch.set_num_threads(1)
    a9_exe = c9.binary()
    a8_exe = c8.binary()
    a7_exe = c7.binary()
    sf_path = Path(os.environ["SF"])
    sf_sha = digest(sf_path)
    cal_path = DOC / "SF19_CALIBRATION.json"
    require(cal_path.is_file(), f"missing Stockfish 19 calibration: {cal_path}")
    cal_doc = json.loads(cal_path.read_text(encoding="utf-8"))
    require(cal_doc["stockfish_19_sha256"] == sf_sha, "SF19 calibration SHA mismatch")
    cal_anchors = cal_doc["calibrated_anchors"]
    b2 = Path(os.environ["B2"]) / "alpha06-sessions"
    f2_path = b2 / "a7_engine01/round-00002/model.pt"
    e2_path = b2 / "a8_engine01/round-00002/model.pt"
    models = dict(
        F2=(f2_path, digest(f2_path)),
        E2=(e2_path, digest(e2_path)),
        N3=(n3_path, digest(n3_path)),
    )
    bin_for = dict(F2=c7.binary, E2=c8.binary, N3=c9.binary)
    used = set(_collect_exclusions()) | set(cal_doc.get("calibration_openings", []))
    match_pairs = [
        ("sf_1530", "sf_1600"),
        ("sf_1320", "sf_1530"),
        ("sf1320_eps30", "sf_1320"),
        ("sf1320_eps55", "sf1320_eps30"),
        ("sf1320_eps55", "random"),
        ("N3", "sf1320_eps55"),
        ("N3", "sf1320_eps30"),
        ("N3", "sf_1320"),
        ("N3", "E2"),
        ("N3", "F2"),
        ("N3", "random"),
        ("E2", "sf1320_eps55"),
        ("F2", "sf1320_eps55"),
    ]
    results = []
    with (
        patch.object(chess, "Board", Board),
        closing(learn.PlanesEncoder(a9_exe)) as enc,
        a.c.LegalProbe(a9_exe) as rules,
        ExitStack() as st,
    ):
        ops = _draw_openings(enc, a9_exe, "sf19_ladder_diag", n_pairs, used)
        srv = {}
        for label, (mpath, msha) in models.items():
            with patch.object(a, "binary", bin_for[label]):
                s_map, _ = a.setup(st, enc, {label: (mpath, msha)})
                srv.update(s_map)
        sfs = {}
        for key, opts in [
            ("sf_1320", {"Threads": 1, "Hash": 16, "UCI_LimitStrength": True, "UCI_Elo": 1320}),
            ("sf_1530", {"Threads": 1, "Hash": 16, "UCI_LimitStrength": True, "UCI_Elo": 1530}),
            ("sf_1600", {"Threads": 1, "Hash": 16, "UCI_LimitStrength": True, "UCI_Elo": 1600}),
            ("sf_base", {"Threads": 1, "Hash": 16, "UCI_LimitStrength": True, "UCI_Elo": 1320}),
        ]:
            eng = chess.engine.SimpleEngine.popen_uci(sf_path)
            st.callback(eng.quit)
            eng.configure(opts)
            sfs[key] = eng
        dil = {
            "sf1320_eps30": csf.DilutedStockfishOpponent(sfs["sf_base"], eps=0.30, seed=9400030, move_time_s=0.008),
            "sf1320_eps55": csf.DilutedStockfishOpponent(sfs["sf_base"], eps=0.55, seed=9400055, move_time_s=0.008),
        }
        lim8 = chess.engine.Limit(time=0.008)
        for p_a, p_b in match_pairs:
            w = d = lo = 0
            for i, op in enumerate(ops):
                for seat in (1, -1):
                    b = chess.Board()
                    ids = list(op["indices"])
                    moves = list(op["moves"])
                    for m in moves:
                        b.push_uci(m)
                    for s in srv.values():
                        s[0].send(dict(cmd="configure_prod", clear_cache=True))
                    z = None
                    while len(ids) < 300:
                        state = enc.read("chess", ids)
                        z = a.c.outcome(b, state)
                        if z is not None:
                            break
                        side = 1 if b.turn else -1
                        who = p_a if side == seat else p_b
                        table = rules.read("chess", moves)
                        if who in ("sf_1320", "sf_1530", "sf_1600"):
                            mv = sfs[who].play(b, lim8).move.uci()
                            idx = {v: k for k, v in table.items()}[mv]
                        elif who in dil:
                            mv = dil[who].play(b, opening_hash=op["opening_hash"], seat=seat)
                            idx = {v: k for k, v in table.items()}[mv]
                        elif who == "random":
                            seed = 9400000 + i * 512 + len(ids) + (256 if seat < 0 else 0)
                            mv = random.Random(seed).choice(sorted(table.values()))
                            idx = {v: k for k, v in table.items()}[mv]
                        else:
                            seed = 9400000 + i * 512 + len(ids) + (256 if seat < 0 else 0)
                            req = a.d.request("chess", moves, a.d.A, seed, True, "virtual")
                            req["virtual_clock_blocks"] = 4
                            if who in ("E2", "N3"):
                                req["claim_draw_policy"] = True
                            r = a.c.arena.c.c.play.send(srv[who], req)["response"]
                            idx, mv = r["chosen_idx"], r["move_str"]
                        moves.append(mv)
                        ids.append(idx)
                        b.push_uci(mv)
                        if b.outcome(claim_draw=False) is None and b.can_claim_draw():
                            z = 0
                            break
                    if z is None or z == 0:
                        d += 1
                    elif z == seat:
                        w += 1
                    else:
                        lo += 1
            results.append((p_a, p_b, w, d, lo))
            print(f"A9_LADDER {p_a} vs {p_b}: W={w} D={d} L={lo}", flush=True)

    fit = csf.calibrate_ladder(
        matches=results,
        anchors=[
            dict(id="sf_1320", engine_hash=sf_sha, target_elo=float(cal_anchors["1320"])),
            dict(id="sf_1530", engine_hash=sf_sha, target_elo=float(cal_anchors["1530"])),
            dict(id="sf_1600", engine_hash=sf_sha, target_elo=float(cal_anchors["1600"])),
        ],
    )
    payload = dict(
        engine=digest(a9_exe),
        a8_engine=digest(a8_exe),
        a7_engine=digest(a7_exe),
        stockfish_version=csf.STOCKFISH_19_VERSION,
        stockfish_sha256=sf_sha,
        calibrated_anchors=cal_anchors,
        n_pairs=n_pairs,
        matches=[dict(a=a_, b=b_, W=w, D=d, L=lo) for a_, b_, w, d, lo in results],
        fit=fit,
    )
    _write_atomic(out_path, payload)
    return payload


def main():
    mode = os.environ.get("A9_EVAL_MODE", "all")
    b2_sess = Path(os.environ["B2"]) / "alpha06-sessions/a9_engine01"
    n_paths = {
        f"N{k}": b2_sess / f"round-{k:05}/model.pt"
        for k in (1, 2, 3)
        if (b2_sess / f"round-{k:05}/model.pt").is_file()
    }
    require(n_paths, "no trained a9_engine01 checkpoints found")
    latest = sorted(n_paths.keys())[-1]
    latest_path = n_paths[latest]
    if mode in ("all", "calibrate_sf19"):
        cpairs = int(os.environ.get("A9_CAL_PAIRS", "16"))
        run_sf19_calibration(DOC / "SF19_CALIBRATION.json", n_pairs=cpairs)
    if mode in ("all", "valsep"):
        run_value_separation(n_paths, DOC / "VALUE_SEPARATION.json")
    if mode in ("all", "claim_draw"):
        run_claim_draw_integration(latest_path, DOC / "CLAIM_DRAW_INTEGRATION.json")
    if mode in ("all", "sf1000"):
        pairs = int(os.environ.get("A9_SF_PAIRS", "64"))
        run_sf1000_64pairs(latest_path, latest, DOC, n_pairs=pairs)
    if mode in ("all", "ladder"):
        lpairs = int(os.environ.get("A9_LADDER_PAIRS", "8"))
        run_ladder(latest_path, DOC / "SF_LADDER.json", n_pairs=lpairs)


if __name__ == "__main__":
    main()
