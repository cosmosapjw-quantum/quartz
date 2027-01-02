"""A8 controlled studies:
1. Search-certified tactical facts vs pure natural neural value calibration (`VALUE_SEPARATION.json`).
2. Equal-cost & unseen-opening repetition duel: A8 (E2 + a8 binary) vs A7 (F2 + a7 binary).
"""

from __future__ import annotations

from collections import Counter
from contextlib import closing, ExitStack
import gzip
import json
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from quartz import panel_elo as pe
from . import (
    a6_cycle as q,
    a6_dual as d,
    a6_fit as f,
    a6_play as a,
    a6_report as rep,
    a7_cycle as c7,
    a7_mix as m7,
    a7_study as s7,
    a8_cycle as c8,
    dev_learning as learn,
)
from .dev_replay import digest, encode, fingerprint, require

DOC = Path(__file__).resolve().parents[2] / "docs/research/quartz-alpha8-20270102"
A7_DOC = Path(__file__).resolve().parents[2] / "docs/research/quartz-alpha7-20270101"
F2_SHA = "bc7de80590a94de590e55b98d3972acf03597927c420d7ebd4ca4d2874488826"


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _search_certify_epds(enc, rules, srv_entry, weights_sha, osh, epd_files: list[Path]) -> dict:
    """Evaluate A8 search-fact path directly on held-out A7 tactical proof sets."""
    import chess

    total_pos = total_neg = 0
    pos_hit = pos_val_ok = 0
    neg_val_ok = 0
    sq_err = 0.0
    for path in epd_files:
        doc = json.loads(path.read_text(encoding="utf-8"))
        for pair in doc["pairs"]:
            # Positive mate-in-1 position
            moves_pos = list(pair["moves"])
            expected_mates = set(pair["mate"])
            req_p = a.d.request("chess", moves_pos, a.d.A, 9300001, True, "virtual")
            req_p["virtual_clock_blocks"] = 4
            req_p["certify_tactical_facts"] = True
            req_p["claim_draw_policy"] = True
            resp_p = a.c.arena.c.c.play.send(srv_entry, req_p)["response"]
            fact_p = resp_p.get("tactical_fact") or {}
            total_pos += 1
            if resp_p["move_str"] in expected_mates:
                pos_hit += 1
            if fact_p.get("kind") == "mate_in_1" and fact_p.get("exact_value") == 1.0:
                pos_val_ok += 1
                sq_err += (fact_p["exact_value"] - 1.0) ** 2
            else:
                rv = resp_p.get("root_value")
                v_p = 0.0 if rv is None else float(rv)
                sq_err += (v_p - 1.0) ** 2

            # Negative forced-loss-in-2 predecessor
            moves_neg = list(pair["loss"]["moves"])
            req_n = a.d.request("chess", moves_neg, a.d.A, 9300002, True, "virtual")
            req_n["virtual_clock_blocks"] = 4
            req_n["certify_tactical_facts"] = True
            req_n["claim_draw_policy"] = True
            resp_n = a.c.arena.c.c.play.send(srv_entry, req_n)["response"]
            fact_n = resp_n.get("tactical_fact") or {}
            total_neg += 1
            if fact_n.get("kind") == "forced_loss_in_2" and fact_n.get("exact_value") == -1.0:
                neg_val_ok += 1
                sq_err += (fact_n["exact_value"] - (-1.0)) ** 2
            else:
                rv = resp_n.get("root_value")
                v_n = 0.0 if rv is None else float(rv)
                sq_err += (v_n - (-1.0)) ** 2
    n = total_pos + total_neg
    return dict(
        pairs=total_pos,
        positions=n,
        mate_top1=pos_hit,
        mate_certified=pos_val_ok,
        loss2_certified=neg_val_ok,
        certified_mse=sq_err / n,
    )


def run_value_separation(e1_path: Path, e2_path: Path, out_path: Path) -> dict:
    """Compare pure natural value head (C3_nat, E1, E2) vs A7 mixed proof heads + search facts."""
    import torch

    a.c.tr.configure()
    torch.set_num_threads(1)
    c2_path = s7.C2 / "model.pt"
    c3_path = s7.C3 / "model.pt"
    c3_off_path = s7.ROOT / "gpu/off/model.pt"
    f2_path = Path(os.environ["B2"]) / "alpha06-sessions/a7_engine01/round-00002/model.pt"
    quiet = s7.read(m7.D / "quiet.gz")
    proof3 = s7.read(s7.ROOT / "balance/pairs.gz")

    # Matched ablation from C2 on C3's natural games with ZERO proof rows (distinct from C3_no_proof's diluted denominator).
    games = s7.read(s7.C3 / "games.gz")
    ops = s7.read(s7.C3 / "roster.json")["train"]
    natural = []
    with closing(learn.PlanesEncoder(q.wire())) as enc:
        for g in games[:32]:
            natural.extend(f.rows_for(g, ops[g["index"]], enc, learn))
    ablate_dir = Path(os.environ["B2"]) / "a8_value_ablation"
    ablate_dir.mkdir(parents=True, exist_ok=True)
    ablate_info = c8.optimize_natural(
        ablate_dir, natural, c2_path, s7.C2 / "resume.pt", 3, learn
    )

    models = {
        "C2": c2_path,
        "C3_mixed_proof": c3_path,
        "C3_no_proof_masked": c3_off_path,
        "C3_pure_natural": ablate_dir / "model.pt",
        "F2_a7_mixed": f2_path,
        "E1_a8_natural": e1_path,
        "E2_a8_natural": e2_path,
    }
    raw_eval = {}
    for label, path in models.items():
        net, _ = m7.loadnet(path)
        obs = m7.observe(net, proof3, quiet)
        raw_eval[label] = dict(
            sha=digest(path),
            quiet_mse=obs["control"]["mse"],
            quiet_ce=obs["control"]["ce"],
            quiet_zero_mse=obs["control"]["zero_mse"],
            quiet_n=obs["control"]["n"],
            proof3_raw_mse=obs["proof"]["mse"],
            proof3_raw_top1=obs["proof"]["top1"],
            proof3_raw_correct=obs["proof"]["correct"],
            proof3_raw_ordered=obs["proof"]["ordered"],
        )
        print(
            f"VALSEP {label}: quiet_mse={obs['control']['mse']:.6f} "
            f"proof3_raw_mse={obs['proof']['mse']:.6f} top1={obs['proof']['top1']}/64",
            flush=True,
        )
        del net

    exe = c8.binary()
    e2_sha = digest(e2_path)
    with (
        patch.object(a, "binary", c8.binary),
        closing(learn.PlanesEncoder(exe)) as enc,
        a.c.LegalProbe(exe) as rules,
        ExitStack() as st,
    ):
        srv, osh = a.setup(st, enc, {"E2": (e2_path, e2_sha)})
        search_cert = _search_certify_epds(
            enc,
            rules,
            srv["E2"],
            e2_sha,
            osh,
            [A7_DOC / "ONE.json", A7_DOC / "TWO.json", A7_DOC / "THREE.json"],
        )
    print(f"SEARCH_CERTIFIED (ONE+TWO+THREE): {search_cert}", flush=True)

    payload = dict(
        engine=digest(exe),
        ablation_fit=dict(
            parent=ablate_info["parent"],
            candidate=ablate_info["candidate"],
            natural=ablate_info["natural"],
            proof=ablate_info["proof"],
            steps=len(ablate_info["losses"]),
            time=ablate_info["time"],
        ),
        raw_neural=raw_eval,
        search_certified_facts=search_cert,
    )
    _write_json(out_path, payload)
    return payload


def run_duel(e2_path: Path, out_json: Path, out_pgn: Path, n_pairs: int = 16) -> dict:
    """Paired head-to-head duel: E2 (A8 engine + draw claim) vs F2 (A7 engine)."""
    import chess
    import torch
    from quartz.dead import Board

    a.c.tr.configure()
    torch.set_num_threads(1)
    f2_path = Path(os.environ["B2"]) / "alpha06-sessions/a7_engine01/round-00002/model.pt"
    require(digest(f2_path) == F2_SHA, "F2 drift")
    e2_sha = digest(e2_path)
    a8_exe = c8.binary()
    a7_exe = c7.binary()

    # Exclude all prior training & eval openings.
    used = set()
    b2 = Path(os.environ["B2"]) / "alpha06-sessions"
    for sess in ("readiness01", "a7_engine01", "a8_engine01"):
        for roster in sorted((b2 / sess).glob("round-*/roster.json")):
            data = json.loads(roster.read_text(encoding="utf-8"))
            for part in ("train", "eval"):
                for op in data.get(part, []):
                    used.add(fingerprint(op["moves"]))

    with (
        patch.object(chess, "Board", Board),
        closing(learn.PlanesEncoder(a8_exe)) as enc,
        a.c.LegalProbe(a8_exe) as rules,
        ExitStack() as st,
    ):
        ops = []
        for salt in range(6):
            bank = learn.opening_pools(enc, a8_exe, ["chess"], f"L04_alpha08_duel_{salt}")
            for part in ("eval", "train"):
                for op in bank[part]["chess"]:
                    h = fingerprint(op["moves"])
                    if h not in used:
                        used.add(h)
                        ops.append(op)
                        if len(ops) == n_pairs:
                            break
                if len(ops) == n_pairs:
                    break
            if len(ops) == n_pairs:
                break
        require(len(ops) == n_pairs, "insufficient duel openings")

        with patch.object(a, "binary", c8.binary):
            srv8, osh8 = a.setup(st, enc, {"E2": (e2_path, e2_sha)})
        with patch.object(a, "binary", c7.binary):
            srv7, osh7 = a.setup(st, enc, {"F2": (f2_path, F2_SHA)})
        require(osh8 == osh7, "observer mismatch")
        srv = dict(E2=srv8["E2"], F2=srv7["F2"])
        weights = dict(E2=e2_sha, F2=F2_SHA)

        clocks = ("virtual", "wall")
        results = {}
        pgns = []
        for clock in clocks:
            games = []
            t0 = perf_counter()
            for i, op in enumerate(ops):
                for seat in (1, -1) if i % 2 else (-1, 1):
                    b = chess.Board()
                    ids = list(op["indices"])
                    moves = list(op["moves"])
                    for m in moves:
                        b.push_uci(m)
                    for s in srv.values():
                        require(
                            s[0].send(dict(cmd="configure_prod", clear_cache=True))["response"]["configured"],
                            "reset",
                        )
                    turns = []
                    claimed = False
                    z = None
                    while len(ids) < 600:
                        state = enc.read("chess", ids)
                        z = a.c.outcome(b, state)
                        if z is not None:
                            break
                        side = 1 if b.turn else -1
                        who = "E2" if side == seat else "F2"
                        seed = 9500000 + i * 4096 + len(ids) + (1024 if seat < 0 else 0)
                        table = rules.read("chess", moves)
                        a.c.legal(b, table, state["legal"])
                        req = a.d.request("chess", moves, a.d.A, seed, True, clock)
                        if clock == "virtual":
                            req["virtual_clock_blocks"] = 4
                        if who == "E2":
                            req["claim_draw_policy"] = True
                            req["certify_tactical_facts"] = True
                        got = a.c.arena.c.c.play.send(srv[who], req)
                        r = got["response"]
                        idx, mv = r["chosen_idx"], r["move_str"]
                        fact = r.get("tactical_fact")
                        turns.append(
                            dict(
                                actor=who,
                                side=side,
                                idx=idx,
                                move=mv,
                                seed=seed,
                                pi=r["visit_probs"],
                                sims=r["sims_total"],
                                blocks=r["blocks"],
                                ns=got["e2e_ns"],
                                orbit=learn.symmetry_orbit_key_v174("chess", state)[2],
                                position=fingerprint(b.epd()),
                                fact=fact,
                            )
                        )
                        moves.append(mv)
                        ids.append(idx)
                        b.push_uci(mv)
                        if who == "E2" and fact and fact.get("claim_draw") and b.outcome(claim_draw=False) is None:
                            if b.can_claim_draw():
                                claimed = True
                                z = 0
                                break
                    require(z is not None, f"incomplete duel game {clock} {i} {seat}")
                    term = "CLAIM_DRAW" if claimed else b.outcome(claim_draw=False).termination.name
                    g = dict(
                        index=i,
                        seat=seat,
                        actors=["E2", "F2"],
                        clock=clock,
                        opening=op["opening_hash"],
                        winner=z,
                        moves=moves,
                        turns=turns,
                        termination=term,
                    )
                    pgns.append(c8.replay_game(g, op, "A8DUEL"))
                    games.append(g)
            wall_s = perf_counter() - t0
            protocol = fingerprint([digest(a8_exe), digest(a7_exe), e2_sha, F2_SHA, clock, n_pairs])
            rows = [rep.row(g, protocol, weights) for g in games]
            rating = a.c.elo.rate(
                rows, game="chess", protocol=protocol, anchor=F2_SHA, candidate=e2_sha
            )
            st_sum = rep.stats(games)
            rep_terms = sum(
                1 for g in games if g["termination"] in ("FIVEFOLD_REPETITION", "CLAIM_DRAW")
            )
            results[clock] = dict(
                **{k: dict(v) if isinstance(v, Counter) else v for k, v in st_sum.items()},
                wall_seconds=wall_s,
                repetition_or_claim_games=rep_terms,
                repetition_or_claim_rate=rep_terms / len(games),
                rating=rating,
            )
            print(
                f"DUEL {clock}: W={st_sum['W']} D={st_sum['D']} L={st_sum['L']} "
                f"score={st_sum['score']:.4f} rep_rate={rep_terms/len(games):.4f} "
                f"wall_s={wall_s:.2f}",
                flush=True,
            )
    out_pgn.write_text("".join(pgns), encoding="utf-8")
    payload = dict(
        a8_engine=digest(a8_exe),
        a7_engine=digest(a7_exe),
        e2_sha=e2_sha,
        f2_sha=F2_SHA,
        n_pairs=n_pairs,
        clocks=results,
    )
    _write_json(out_json, payload)
    return payload


def main():
    import argparse
    import sys

    if os.getenv("A8_E1") and os.getenv("A8_E2"):
        e1 = Path(os.environ["A8_E1"])
        e2 = Path(os.environ["A8_E2"])
        pairs = int(os.getenv("A8_PAIRS", "16"))
        only = os.getenv("A8_ONLY", "all")
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--e1", type=Path, required=True)
        parser.add_argument("--e2", type=Path, required=True)
        parser.add_argument("--pairs", type=int, default=16)
        parser.add_argument("--only", choices=("value", "duel", "all"), default="all")
        args = parser.parse_args()
        e1, e2, pairs, only = args.e1, args.e2, args.pairs, args.only
    if only in ("value", "all"):
        run_value_separation(e1, e2, DOC / "VALUE_SEPARATION.json")
    if only in ("duel", "all"):
        run_duel(e2, DOC / "EQUAL_COST_DUEL.json", DOC / "EQUAL_COST_DUEL.pgn", n_pairs=pairs)


if __name__ == "__main__":
    main()
