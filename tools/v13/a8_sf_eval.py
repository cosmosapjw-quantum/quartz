"""Pre-registered, witness-sealed live Stockfish-1000 evaluator & BT ladder."""

from __future__ import annotations

import argparse
from contextlib import closing, ExitStack
import gzip
import json
import os
from pathlib import Path
import random
from unittest.mock import patch

from quartz import chess_stockfish as csf, panel_elo as pe
from . import a6_play as a, a7_cycle as c7, a8_cycle as c8, dev_learning as learn
from .dev_replay import digest, fingerprint, require

TODAY_PGN = "2027.01.02"
DOC = Path(__file__).resolve().parents[2] / "docs/research/quartz-alpha8-20270102"


def _write_atomic(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fp:
        fp.write(raw)
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(tmp, path)


def _format_pgn(moves: list[str], *, candidate: str, opp: str, seat: int, k: int, clock: str, result: str, term: str) -> str:
    from quartz.dead import Board

    b = Board()
    tokens = []
    for mv in moves:
        if b.turn:
            tokens.append(f"{b.fullmove_number}.")
        m = b.parse_uci(mv)
        tokens.append(b.san(m))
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
    for sess in ("readiness01", "a7_engine01", "a8_engine01"):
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
    # Draw across deterministic sub-tags if one pool slice has fewer than n_pairs.
    for salt in range(8):
        bank = learn.opening_pools(enc, exe, ["chess"], f"L04_alpha08_{label}_{salt}")
        for part in ("eval", "train"):
            for op in bank[part]["chess"]:
                oid = csf.opening_id(op["moves"])
                if oid not in used:
                    used.add(oid)
                    chosen.append(op)
                    if len(chosen) == n_pairs:
                        return chosen
    require(False, f"insufficient unseen openings ({len(chosen)}/{n_pairs})")


def run_campaign(out_dir: Path, candidates: list[tuple[str, Path, str, str]], n_pairs: int = 16, anchor_elo: int = 1320) -> dict:
    """Execute pre-registered attempts against Stockfish 16 UCI_Elo=`anchor_elo`."""
    import chess
    import chess.engine
    import torch
    from quartz.dead import Board

    a.c.tr.configure()
    torch.set_num_threads(1)
    a8_exe = c8.binary()
    a7_exe = c7.binary()
    sf_path = Path(os.environ["SF"])
    sf_sha = digest(sf_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    camp_path = out_dir / "SF1000_CAMPAIGN.json"
    wit_path = out_dir / "SF1000_WITNESS.json"
    audit_path = out_dir / "SF1000_AUDIT.json"
    pgn_path = out_dir / "SF1000.pgn"

    exclusions = _collect_exclusions()
    spec = dict(
        game="chess",
        pool=csf.TARGET_POOL,
        target=1000,
        anchor_uci_elo=anchor_elo,
        stockfish_sha256=sf_sha,
        uci_options=dict(
            Threads=1,
            Hash=16,
            UCI_LimitStrength=True,
            UCI_Elo=anchor_elo,
        ),
        rules=csf.RULES,
        clock="v4blk+sf8ms",
        sampling=f"L04_alpha08_sf1000_eval_{n_pairs}pairs_disjoint",
    )
    opp = csf.opponent_id(spec)
    campaign = dict(spec=spec, exclusions=exclusions, attempts=[])
    used = set(exclusions)
    all_pgns = []
    summaries = []

    with (
        patch.object(chess, "Board", Board),
        closing(learn.PlanesEncoder(a8_exe)) as enc,
        a.c.LegalProbe(a8_exe) as rules,
    ):
        for k, (label, weights_path, weights_sha, mode) in enumerate(candidates, 1):
            require(digest(weights_path) == weights_sha, f"weights drift {label}")
            require(mode in ("a7", "a8"), f"invalid candidate mode {mode}")
            use_a8 = mode == "a8"
            bin_fn = c8.binary if use_a8 else c7.binary
            bin_sha = digest(a8_exe if use_a8 else a7_exe)
            ops = _draw_openings(enc, a8_exe, f"sf1000_k{k}_{label}", n_pairs, used)
            for op in ops:
                used.add(csf.opening_id(op["moves"]))
            roster = [
                dict(unit_id=f"k{k}-u{i:02d}-{label}", moves=list(op["moves"]))
                for i, op in enumerate(ops)
            ]
            # Phase 1: pre-play registration seal written BEFORE running games.
            campaign["attempts"].append(
                dict(candidate=weights_sha, roster=roster, results=None)
            )
            pre_seals = csf.stamps(campaign)
            _write_atomic(camp_path, campaign)
            _write_atomic(wit_path, pre_seals)
            pre_reg = pre_seals[-1]["registration"]

            # Phase 2: live paired games against pinned Stockfish 16.
            results = []
            void_reason = None
            with ExitStack() as st, patch.object(a, "binary", bin_fn):
                srv, osh = a.setup(st, enc, {label: (weights_path, weights_sha)})
                sf = chess.engine.SimpleEngine.popen_uci(sf_path)
                st.callback(sf.quit)
                sf.configure(spec["uci_options"])
                lim = chess.engine.Limit(time=0.008)
                for i, op in enumerate(ops):
                    pair_pgns = []
                    for seat in (1, -1):
                        g = c8.play_game(
                            op,
                            i,
                            seat,
                            (label, "sf"),
                            "virtual",
                            enc,
                            rules,
                            srv,
                            {label: weights_sha},
                            osh,
                            sf,
                            claim_draw_policy=use_a8,
                            certify_tactical_facts=use_a8,
                            sf_limit=lim,
                        )
                        if g["winner"] is None:
                            void_reason = f"incomplete game k={k} i={i} seat={seat} plies={len(g['moves'])}"
                            break
                        res = {1: "1-0", 0: "1/2-1/2", -1: "0-1"}[g["winner"]]
                        term = "claim draw" if g["termination"] == "CLAIM_DRAW" else "normal"
                        pgn = _format_pgn(
                            g["moves"],
                            candidate=weights_sha,
                            opp=opp,
                            seat=seat,
                            k=k,
                            clock=spec["clock"],
                            result=res,
                            term=term,
                        )
                        pair_pgns.append(pgn)
                        all_pgns.append(pgn)
                        print(
                            f"SF1000 k={k} ({label}/{mode}) i={i:02d} seat={seat:+d} res={res} term={term} plies={len(g['moves'])}",
                            flush=True,
                        )
                    if void_reason is not None:
                        break
                    results.append(pair_pgns)

            # Phase 3: seal post-play receipt (preserving void slot if incomplete).
            campaign["attempts"][-1]["results"] = None if void_reason else results
            seals = csf.stamps(campaign)
            require(seals[-1]["registration"] == pre_reg, "registration drifted")
            _write_atomic(camp_path, campaign)
            _write_atomic(wit_path, seals)
            if void_reason is not None:
                summaries.append(dict(attempt=k, label=label, mode=mode, engine=bin_sha, void=True, reason=void_reason))
            else:
                rep_k = csf.audit(
                    campaign,
                    seals,
                    candidate=weights_sha,
                    spec=pe._digest(spec),
                    receipt=seals[-1]["receipt"],
                    excluded=exclusions,
                )
                summaries.append(dict(attempt=k, label=label, mode=mode, engine=bin_sha, audit=rep_k))
                print(
                    f"SF1000 SEALED k={k} ({label}/{mode}) score={rep_k['score']:.4f} "
                    f"sf_elo={rep_k['sf_elo']} ci={rep_k['sf_elo_interval']} sf_1000={rep_k['sf_1000']}",
                    flush=True,
                )

    pgn_path.write_text("\n".join(all_pgns), encoding="utf-8")
    out = dict(
        spec_sha=pe._digest(spec),
        final_receipt=seals[-1]["receipt"],
        attempts=summaries,
    )
    _write_atomic(audit_path, out)
    return out


def run_ladder(out_path: Path, extra_models: list[tuple[str, Path, str, str]], n_pairs: int = 8) -> dict:
    """Diagnostic multi-rung Stockfish-anchored BT-MLE ladder."""
    import chess
    import chess.engine
    import torch
    from quartz.dead import Board

    a.c.tr.configure()
    torch.set_num_threads(1)
    a8_exe = c8.binary()
    a7_exe = c7.binary()
    sf_path = Path(os.environ["SF"])
    sf_sha = digest(sf_path)
    anchors = a.bases()
    models = dict(
        G0=anchors["G0"],
        G1=anchors["G1"],
    )
    modes = dict(G0="a8", G1="a8")
    for label, path, sha, mode in extra_models:
        require(digest(path) == sha, f"weights drift {label}")
        require(mode in ("a7", "a8"), f"invalid candidate mode {mode}")
        models[label] = (path, sha)
        modes[label] = mode
    sf_rungs = {
        "sf_1320": (
            {"Threads": 1, "Hash": 16, "UCI_LimitStrength": True, "UCI_Elo": 1320},
            chess.engine.Limit(time=0.008),
            1320.0,
        ),
        "sf_1450": (
            {"Threads": 1, "Hash": 16, "UCI_LimitStrength": True, "UCI_Elo": 1450},
            chess.engine.Limit(time=0.008),
            1450.0,
        ),
        "sf_s0_n1": (
            {"Threads": 1, "Hash": 16, "UCI_LimitStrength": False, "Skill Level": 0},
            chess.engine.Limit(nodes=1),
            None,
        ),
    }
    used = set(_collect_exclusions())
    match_pairs = [
        ("sf_1320", "sf_1450"),
        ("sf_s0_n1", "sf_1320"),
    ]
    for label in models:
        match_pairs.append((label, "sf_s0_n1"))
        match_pairs.append((label, "random"))
    if "F2" in models and "E2" in models:
        match_pairs.append(("E2", "F2"))
    match_pairs.append(("G1", "G0"))

    results = []
    with (
        patch.object(chess, "Board", Board),
        closing(learn.PlanesEncoder(a8_exe)) as enc,
        a.c.LegalProbe(a8_exe) as rules,
        ExitStack() as st,
    ):
        ops = _draw_openings(enc, a8_exe, "sf_ladder_diag", n_pairs, used)
        a8_models = {k: v for k, v in models.items() if modes[k] == "a8"}
        a7_models = {k: v for k, v in models.items() if modes[k] == "a7"}
        srv = {}
        osh = None
        if a8_models:
            with patch.object(a, "binary", c8.binary):
                s8, o8 = a.setup(st, enc, a8_models)
                srv.update(s8)
                osh = o8
        if a7_models:
            with patch.object(a, "binary", c7.binary):
                s7, o7 = a.setup(st, enc, a7_models)
                require(osh is None or o7 == osh, "observer mismatch")
                srv.update(s7)
        sfs = {}
        for k, (opts, _, _) in sf_rungs.items():
            eng = chess.engine.SimpleEngine.popen_uci(sf_path)
            st.callback(eng.quit)
            eng.configure(opts)
            sfs[k] = eng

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
                        if who in sfs:
                            mv = sfs[who].play(b, sf_rungs[who][1]).move.uci()
                            idx = {v: k for k, v in table.items()}[mv]
                        elif who == "random":
                            seed = 9400000 + i * 512 + len(ids) + (256 if seat < 0 else 0)
                            mv = random.Random(seed).choice(sorted(table.values()))
                            idx = {v: k for k, v in table.items()}[mv]
                        else:
                            seed = 9400000 + i * 512 + len(ids) + (256 if seat < 0 else 0)
                            req = a.d.request("chess", moves, a.d.A, seed, True, "virtual")
                            req["virtual_clock_blocks"] = 4
                            if modes[who] == "a8":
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
            print(f"LADDER {p_a} vs {p_b}: W={w} D={d} L={lo}", flush=True)

    fit = csf.calibrate_ladder(
        matches=results,
        anchors=[
            dict(id="sf_1320", engine_hash=sf_sha, target_elo=1320.0),
            dict(id="sf_1450", engine_hash=sf_sha, target_elo=1450.0),
        ],
    )
    payload = dict(
        engine=digest(a8_exe),
        a7_engine=digest(a7_exe),
        modes=modes,
        stockfish_sha256=sf_sha,
        n_pairs=n_pairs,
        matches=[dict(a=a_, b=b_, W=w, D=d, L=lo) for a_, b_, w, d, lo in results],
        fit=fit,
    )
    _write_atomic(out_path, payload)
    return payload


def _parse_cand(spec: str) -> tuple[str, Path, str, str]:
    parts = spec.split(":")
    require(len(parts) in (3, 4), "candidate format is LABEL:PATH:SHA256[:a7|a8]")
    mode = parts[3] if len(parts) == 4 else "a8"
    require(mode in ("a7", "a8"), f"invalid mode: {mode}")
    return parts[0], Path(parts[1]), parts[2], mode


def main(argv=None):
    import shlex

    if argv is None and os.getenv("A8_SF_ARGS"):
        argv = shlex.split(os.environ["A8_SF_ARGS"])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DOC)
    parser.add_argument("--pairs", type=int, default=16)
    parser.add_argument("--anchor-elo", type=int, default=1320)
    parser.add_argument("--candidate", action="append", required=True, help="LABEL:PATH:SHA256")
    parser.add_argument("--ladder", action="store_true")
    parser.add_argument("--ladder-pairs", type=int, default=8)
    args = parser.parse_args(argv)
    cands = [_parse_cand(s) for s in args.candidate]
    if args.ladder:
        res = run_ladder(args.out_dir / "SF_LADDER.json", cands, n_pairs=args.ladder_pairs)
    else:
        res = run_campaign(args.out_dir, cands, n_pairs=args.pairs, anchor_elo=args.anchor_elo)
    print(json.dumps(res, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
