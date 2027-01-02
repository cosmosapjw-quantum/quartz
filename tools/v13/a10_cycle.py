"""High-throughput parallel shared-GPU SF19 training cycle (`A10` / `P2`).

Key upgrades over A9 (all strictly `I9_teacher_free`, zero external distillation):
1. Runs from explicitly migrated `a10_sf19_engine01` (seeded from sealed `N3`).
2. Profiled concurrent `PersistentServerV13` actors share ONE `SocketGpuServerV13`.
3. Full P8-consistent search budget (`virtual_clock_blocks = 10`, `budget_us = 8000`).
4. Teacher-free bootstrapped value target (`exact_value` when certified; else
   `0.7 * gamma^(T-t) * z_T + 0.3 * Q_MCTS`) + outcome-consistent policy weighting
   (`value` weight 1.0 everywhere; `policy` weight 0.25 on decisive external losses).
5. Larger per-gen batches (`128` games/gen = `32` unseen openings x 4 games) with
   `1-2` epochs over a capped `48,000`-row sliding replay window (no 12x overfitting).
6. Evaluates every gen via P1 zero-hyperparameter multi-party Elo, held-out
   `quiet.gz` calibration, and a disjoint 16-pair `sf19_1320` dev probe (recorded
   permanently in exclusions). Official `>= 64`-pair sealed `SF1000` campaign is
   run strictly on fresh unexposed openings via `--seal-sf1000`.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, ExitStack
import fcntl
import gzip
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import tempfile
import threading
from time import monotonic, monotonic_ns
from typing import Any

from quartz import chess_stockfish as csf, multiparty_elo as mpe
from . import a6_cycle as q, a6_dual as dual, a6_play as a, a6_proof as p, a6_state as journal, a7_mix as m7, a7_recovery as rec, a7_study as s7
from .dev_replay import ASSETS, PersistentServerV13, digest, encode, fingerprint, lease, request, require

ROOT = Path(__file__).resolve().parents[2]
DOC_OUT = ROOT / "docs/research/quartz-v13-release-20270102"
PIN_PATH = DOC_OUT / "engine_pin.json"
CAL_PATH = ROOT / "docs/research/quartz-alpha9-20270102/SF19_CALIBRATION.json"
TODAY_PGN = "2027.01.02"

MAX_PLIES_SAFE = 360
VIRTUAL_BLOCKS = 10
REPLAY_MAX_ROWS = 48_000
MC_GAMMA = 0.99
TD_MC_BLEND = 0.7
EXT_LOSS_POLICY_W = 0.25


def binary() -> Path:
    exe = Path(os.environ["B2"]) / "v13_rc/release/mcts_demo"
    require(exe.is_file(), f"missing pinned v1.3 RC binary: {exe}")
    if PIN_PATH.is_file():
        expected = json.loads(PIN_PATH.read_text(encoding="utf-8"))["sha256"]
        require(digest(exe) == expected, f"v1.3 RC binary SHA mismatch: {digest(exe)} != {expected}")
    return exe


def _write_atomic(path: Path, data: Any) -> None:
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


def _collect_all_exclusions(extra_campaign: str | None = None) -> set[str]:
    seen: set[str] = set()
    b2 = Path(os.environ["B2"]) / "alpha06-sessions"
    names = ["readiness01", "a7_engine01", "a8_engine01", "a9_engine01", "a10_sf19_seed01"]
    if extra_campaign and extra_campaign not in names:
        names.append(extra_campaign)
    for sess in names:
        sdir = b2 / sess
        if not sdir.is_dir():
            continue
        for roster in sorted(sdir.glob("round-*/roster.json")):
            data = json.loads(roster.read_text(encoding="utf-8"))
            for part in ("train", "eval", "probe"):
                for op in data.get(part, []):
                    seen.add(csf.opening_id(op["moves"]))
        for probe in sorted(sdir.glob("probe-*.json")):
            data = json.loads(probe.read_text(encoding="utf-8"))
            for op in data.get("openings", []):
                seen.add(csf.opening_id(op["moves"]))
    if CAL_PATH.is_file():
        cal = json.loads(CAL_PATH.read_text(encoding="utf-8"))
        seen.update(cal.get("calibration_openings", []))
    # Also exclude A9 SF1000 openings
    a9_camp = ROOT / "docs/research/quartz-alpha9-20270102/SF1000_CAMPAIGN.json"
    if a9_camp.is_file():
        c = json.loads(a9_camp.read_text(encoding="utf-8"))
        for att in c.get("attempts", []):
            for u in att.get("roster", []):
                seen.add(csf.opening_id(u["moves"]))
    return seen


def _draw_unique_openings(enc, exe: Path, tag: str, count: int, excluded: set[str]) -> list[dict]:
    from . import dev_learning as learn

    chosen: list[dict] = []
    used = set(excluded)
    for salt in range(64):
        bank = learn.opening_pools(enc, exe, ["chess"], f"L04_alpha10_{tag}_{salt}")
        for part in ("train", "eval"):
            for op in bank[part]["chess"]:
                oid = csf.opening_id(op["moves"])
                if oid not in used:
                    used.add(oid)
                    chosen.append(op)
                    if len(chosen) == count:
                        return chosen
    require(False, f"insufficient unique openings for {tag}: {len(chosen)}/{count}")


def _play_one_game(
    op: dict,
    game_idx: int,
    seat: int,
    pair: tuple[str, str],
    srv_map: dict[str, PersistentServerV13],
    sf_eng,
    *,
    vblocks: int = VIRTUAL_BLOCKS,
    diluted_eps: float | None = None,
    seed_base: int = 9500000,
    max_plies: int = MAX_PLIES_SAFE,
) -> dict[str, Any]:
    import chess
    import chess.engine
    from quartz.dead import Board

    b = Board()
    moves = list(op["moves"])
    for m in moves:
        b.push_uci(m)
    for s in srv_map.values():
        cfg_r = s.send(dict(cmd="configure_prod", clear_cache=True))["response"]
        require(cfg_r.get("configured") is True, f"reset failed: {cfg_r}")
    gid = object()
    diluted = (
        csf.DilutedStockfishOpponent(sf_eng, eps=float(diluted_eps), seed=seed_base + game_idx * 37, move_time_s=0.008)
        if sf_eng is not None and diluted_eps is not None
        else None
    )
    turns: list[dict[str, Any]] = []
    claimed_draw = False
    z = None
    while True:
        oc = b.outcome(claim_draw=False)
        if oc is not None:
            z = 0 if oc.winner is None else (1 if oc.winner else -1)
            break
        if len(moves) >= max_plies:
            z = 0
            break
        side = 1 if b.turn else -1
        who = pair[0 if side == seat else 1]
        seed = seed_base + game_idx * 4096 + len(moves) + (1024 if seat < 0 else 0)
        pi = None
        root_v = None
        sims = blocks = 0
        fact = None
        before = monotonic_ns()
        if who == "sf":
            mv = sf_eng.play(b, chess.engine.Limit(time=0.008), game=gid).move.uci()
            ns = monotonic_ns() - before
        elif who == "sf_dil":
            mv = diluted.play(b, opening_hash=op["opening_hash"], seat=seat, game_id=gid)
            ns = monotonic_ns() - before
        elif who == "random":
            mv = random.Random(seed).choice(sorted(m.uci() for m in b.legal_moves))
            ns = monotonic_ns() - before
        else:
            req = dict(
                cmd="move",
                game="chess",
                moves=list(moves),
                controller_mode="quartz_prod",
                seed=seed,
                require_evaluator=True,
                include_visit_probs=True,
                budget_us=8000,
                budget_scope="search",
                virtual_clock_blocks=vblocks,
                virtual_clock_step_ns=500_000,
                claim_draw_policy=True,
                certify_tactical_facts=True,
            )
            res = srv_map[who].send(req, timeout_ms=5000)
            ns = res["e2e_ns"]
            r = res["response"]
            require("error" not in r, f"server error: {r}")
            mv = r["move_str"]
            pi = r["visit_probs"]
            root_v = r.get("root_value")
            sims = int(r.get("sims_total", 0))
            blocks = int(r.get("blocks", 0))
            fact = r.get("tactical_fact")
        require(chess.Move.from_uci(mv) in b.legal_moves, f"illegal move {mv} by {who}")
        turns.append(
            dict(
                actor=who,
                side=side,
                move=mv,
                seed=seed,
                pi=pi,
                root_v=root_v,
                sims=sims,
                blocks=blocks,
                ns=ns,
                fact=fact,
            )
        )
        moves.append(mv)
        b.push_uci(mv)
        if fact and fact.get("claim_draw") and b.outcome(claim_draw=False) is None and b.can_claim_draw():
            claimed_draw = True
            z = 0
            break
    term = "CLAIM_DRAW" if claimed_draw else ("MAX_PLIES" if len(moves) >= max_plies and b.outcome(claim_draw=False) is None else b.outcome(claim_draw=False).termination.name)
    return dict(
        index=game_idx,
        seat=seat,
        actors=list(pair),
        opening=op["opening_hash"],
        opening_moves=list(op["moves"]),
        winner=z,
        moves=moves,
        turns=turns,
        termination=term,
    )


def _parallel_play_jobs(
    jobs: list[tuple[int, dict, int, tuple[str, str], float | None]],
    exe: Path,
    model_paths: dict[str, Path],
    *,
    n_actors: int,
    vblocks: int,
    seed_base: int,
    use_sf: bool,
    out_dir: Path,
) -> list[dict[str, Any]]:
    import chess.engine
    from . import dev_learning as learn
    from .alpha_reader import Inference
    from .worker_v13 import DEFAULT_BATCH_TIERS_173, SocketGpuServerV13, load_sample_item, make_worker173

    out_dir.mkdir(parents=True, exist_ok=True)
    obs_path = str(ASSETS / "observers/obs_lofgo_no_chess_plastic_ctm.bin")
    model_shas = {k: digest(v) for k, v in model_paths.items()}
    sf_path = Path(os.environ["SF"])
    unique_actors = sorted({act for _, _, _, pair, _ in jobs for act in pair if act not in ("sf", "sf_dil", "random")})

    # Spin up ONE shared SocketGpuServerV13 per distinct weight SHA!
    sha_to_sock: dict[str, str] = {}
    nets = []
    gpu_servers = []
    with tempfile.TemporaryDirectory(prefix="a10_gpu_") as td:
        for idx_s, msha in enumerate(sorted({model_shas[k] for k in unique_actors})):
            mpath = next(model_paths[k] for k in unique_actors if model_shas[k] == msha)
            net, _ = m7.loadnet(mpath)
            net.eval()
            worker = make_worker173(Inference(net), "chess", load_sample_item("chess"), batch_tiers=DEFAULT_BATCH_TIERS_173)
            sock = str(Path(td) / f"g{idx_s}.sock")
            gs = SocketGpuServerV13(worker, sock, int(msha[:16], 16), msha, protocol_mode="v13")
            sha_to_sock[msha] = sock
            nets.append(net)
            gpu_servers.append(gs)

        tls = threading.local()
        created_srvs: list[PersistentServerV13] = []
        created_sfs: list[Any] = []
        lock = threading.Lock()

        def _get_worker_ctx():
            if not hasattr(tls, "srvs"):
                srvs = {}
                for k in unique_actors:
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
                    require(cfg.get("configured") is True, f"configure_prod failed for {k}: {cfg}")
                    srvs[k] = s
                sf_eng = None
                if use_sf:
                    sf_eng = chess.engine.SimpleEngine.popen_uci(sf_path)
                    sf_eng.configure({"Threads": 1, "Hash": 16, "UCI_LimitStrength": True, "UCI_Elo": csf.UCI_ELO_MIN})
                tls.srvs = srvs
                tls.sf = sf_eng
                with lock:
                    created_srvs.extend(srvs.values())
                    if sf_eng is not None:
                        created_sfs.append(sf_eng)
            return tls.srvs, tls.sf

        def _run_one(item):
            job_i, (gidx, op, seat, pair, eps) = item
            cache_key = fingerprint([
                digest(exe),
                str(vblocks),
                str(seed_base),
                str(job_i),
                [model_shas.get(x, x) for x in pair],
            ])[:16]
            out_file = out_dir / f"{job_i:03d}_{cache_key}.gz"
            if out_file.is_file():
                return json.loads(gzip.decompress(out_file.read_bytes()))
            srvs, sf_eng = _get_worker_ctx()
            sub_map = {k: srvs[k] for k in pair if k in srvs}
            g = _play_one_game(
                op,
                gidx,
                seat,
                pair,
                sub_map,
                sf_eng,
                vblocks=vblocks,
                diluted_eps=eps,
                seed_base=seed_base,
            )
            out_file.write_bytes(gzip.compress(encode(g).encode("utf-8"), mtime=0))
            return g

        try:
            with ThreadPoolExecutor(max_workers=max(1, n_actors)) as pool:
                results = list(pool.map(_run_one, enumerate(jobs)))
        finally:
            for s in created_srvs:
                s.close()
            for sf in created_sfs:
                try:
                    sf.quit()
                except Exception:
                    pass
            for gs in gpu_servers:
                gs.close()
            for net in nets:
                del net
            import torch

            torch.cuda.empty_cache()
    return results


def _collect_heldout_orbits(learn) -> set[str]:
    study_root = Path(os.environ.get("R7") or (Path(os.environ["B2"]) / "a7")) / "study"
    quiet = s7.read(study_root / "paired/quiet.gz")
    proof3 = s7.read(study_root / "balance/pairs.gz")
    dual_test = json.loads(gzip.decompress((dual.DST / "data.gz").read_bytes()))["test"]
    out: set[str] = set()
    for grp in (quiet, proof3, dual_test):
        for r in grp:
            out.add(learn.symmetry_orbit_key_v174("chess", r)[2])
    return out


def _game_orbits(games: list[dict], enc, learn) -> set[str]:
    from .a6_rules import index
    from quartz.dead import Board

    out: set[str] = set()
    for g in games:
        ids: list[int] = []
        b = Board()
        open_len = len(g["opening_moves"])
        for ply, mv in enumerate(g["moves"]):
            if ply >= open_len:
                row = enc.read("chess", ids)
                out.add(learn.symmetry_orbit_key_v174("chess", row)[2])
            m_obj = b.parse_uci(mv)
            ids.append(index(m_obj))
            b.push(m_obj)
    return out


def _extract_rows_from_games(games: list[dict], enc, learn) -> tuple[list[dict], dict[str, int], dict[str, int]]:
    from .a6_rules import index
    from quartz.dead import Board

    rows: list[dict] = []
    counts: Counter[str] = Counter()
    wdl: Counter[str] = Counter()
    for g in games:
        opp_name = g["actors"][1]
        res_for_cand = int(g["seat"] * g["winner"])
        wdl[f"{opp_name}:{res_for_cand}"] += 1
        end_ply = max(len(g["moves"]) - 1, 0)
        ids: list[int] = []
        b = Board()
        open_len = len(g["opening_moves"])
        for ply, mv in enumerate(g["moves"]):
            m_obj = b.parse_uci(mv)
            idx = index(m_obj)
            if ply >= open_len:
                t = g["turns"][ply - open_len]
                dist = max(0, end_ply - ply)
                raw_z = float(g["winner"] * t["side"])
                disc_mc = (MC_GAMMA ** dist) * raw_z
                if t["actor"] in ("G1", "clone") and t["sims"] > 0 and t["pi"]:
                    row = enc.read("chess", ids)
                    orbit = learn.symmetry_orbit_key_v174("chess", row)[2]
                    fact = t.get("fact") or {}
                    if fact.get("exact_value") is not None:
                        target_z = float(fact["exact_value"])
                    elif t.get("root_v") is not None and math.isfinite(float(t["root_v"])):
                        rv = max(-1.0, min(1.0, float(t["root_v"])))
                        target_z = TD_MC_BLEND * disc_mc + (1.0 - TD_MC_BLEND) * rv
                    else:
                        target_z = disc_mc
                    # Outcome-consistent policy weighting: value MSE always 1.0;
                    # down-weight policy CE on decisive external losses.
                    is_ext_loss = opp_name in ("sf", "sf_dil") and res_for_cand < 0
                    pol_w = EXT_LOSS_POLICY_W if is_ext_loss else 1.0
                    rows.append(
                        dict(
                            row,
                            lane="chess",
                            ply=ply,
                            finished=True,
                            visit_probs=t["pi"],
                            terminal_z=float(max(-1.0, min(1.0, target_z))),
                            raw_terminal_z=raw_z,
                            policy_weight=pol_w,
                            source_actor=t["actor"],
                            teacher_free=True,
                            orbit=orbit,
                        )
                    )
                    counts[opp_name] += 1
                elif t["actor"] in ("sf", "sf_dil"):
                    # Teacher-free afterstate value-only MC row (policy_weight == 0.0;
                    # opponent's move NEVER enters visit_probs, zero Stockfish evals).
                    row = enc.read("chess", ids)
                    legal = row.get("legal") or []
                    if legal:
                        orbit = learn.symmetry_orbit_key_v174("chess", row)[2]
                        unif = 1.0 / len(legal)
                        rows.append(
                            dict(
                                row,
                                lane="chess",
                                ply=ply,
                                finished=True,
                                visit_probs=[[a_id, unif] for a_id in legal],
                                terminal_z=float(max(-1.0, min(1.0, disc_mc))),
                                raw_terminal_z=raw_z,
                                policy_weight=0.0,
                                source_actor=t["actor"],
                                teacher_free=True,
                                orbit=orbit,
                            )
                        )
                        counts[f"{opp_name}_afterstate_v"] += 1
            b.push(m_obj)
            ids.append(idx)
    return rows, dict(counts), dict(wdl)


def _train_on_pool(
    folder: Path,
    pool: list[dict],
    model_path: Path,
    resume_path: Path | None,
    k: int,
    *,
    batch_size: int = 128,
    amp_bf16: bool = True,
    epochs_override: int | None = None,
    lr_start: float = 1e-4,
    lr_min: float = 2e-5,
    lr_cycle_start: int = 1,
) -> dict[str, Any]:
    import torch
    from . import dev_learning as learn
    from .l02_architectures import take

    require(len(pool) > 0, "empty replay pool")
    init = torch.load(model_path, map_location="cpu", weights_only=True)
    net = learn.ReaderV13().cuda()
    net.load_state_dict(init["model_state_dict"])
    epochs = epochs_override if epochs_override is not None else (1 if len(pool) >= 24_000 else 2)
    step_idx = max(0, k - lr_cycle_start)
    lr = max(lr_min, lr_start * (0.5 * (1.0 + math.cos(math.pi * min(step_idx, 10) / 10.0))))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    rng_restored = False
    if resume_path is not None:
        old = torch.load(resume_path, map_location="cpu", weights_only=True)
        require(old.get("model") == digest(model_path), f"resume model SHA mismatch for gen {k}")
        if "optimizer" in old:
            opt.load_state_dict(old["optimizer"])
            for pg in opt.param_groups:
                pg["lr"] = lr
        if "cpu" in old and "cuda" in old:
            torch.set_rng_state(old["cpu"].cpu())
            torch.cuda.set_rng_state(old["cuda"].cpu())
            rng_restored = True
    if not rng_restored:
        torch.manual_seed(p.SEED + 1000 + k)
    torch.cuda.reset_peak_memory_stats()
    t0 = monotonic()
    losses: list[float] = []
    orders: list[list[int]] = []
    net.train()
    for _ep in range(epochs):
        perm = torch.randperm(len(pool), device="cpu").tolist()
        orders.append(perm)
        for off in range(0, len(perm), batch_size):
            idxs = perm[off : off + batch_size]
            sub = [pool[i] for i in idxs]
            require(
                all(float(r.get("policy_weight", 1.0)) == 0.0 for r in sub if r.get("source_actor") not in ("G1", "clone", "seed_a9")),
                "I9 violation: nonzero policy_weight on non-self or untagged actor row",
            )
            b = learn.build_batch(sub)
            pw = torch.tensor([float(r.get("policy_weight", 1.0)) for r in sub], device="cuda", dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_bf16):
                logits, val, *_ = net(b)
            ce = -(b["pi"] * logits.float().log_softmax(1)).sum(1)
            mse = (val.float() - b["z"].float()).square()
            loss = (pw * ce + mse).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss.detach()))
    elapsed = monotonic() - t0
    peak = torch.cuda.max_memory_allocated()
    weights_out = folder / "model.pt"
    torch.save(dict(model_state_dict=net.state_dict(), cfg=init["cfg"]), weights_out)
    fresh = torch.load(weights_out, map_location="cpu", weights_only=True)
    require(
        all(torch.equal(t.cpu(), fresh["model_state_dict"][key]) for key, t in net.state_dict().items()),
        "saved model.pt reload mismatch",
    )
    torch.save(
        dict(
            generation=k,
            model=digest(weights_out),
            optimizer=opt.state_dict(),
            cpu=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state(),
            orders_sha=fingerprint(orders),
        ),
        folder / "resume.pt",
    )
    del net, opt
    torch.cuda.empty_cache()
    return dict(
        parent=digest(model_path),
        candidate=digest(weights_out),
        epochs=epochs,
        batch_size=batch_size,
        amp_bf16=amp_bf16,
        lr=lr,
        rng_restored=rng_restored,
        pool_rows=len(pool),
        steps=len(losses),
        loss_first=losses[0],
        loss_last=losses[-1],
        loss_mean=sum(losses) / len(losses),
        peak_alloc_mib=round(peak / (1024 ** 2), 2),
        train_s=round(elapsed, 3),
    )


def _eval_quiet_and_proof(model_path: Path) -> dict[str, Any]:
    import torch
    from . import dev_learning as learn

    study_root = Path(os.environ.get("R7") or (Path(os.environ["B2"]) / "a7")) / "study"
    quiet = s7.read(study_root / "paired/quiet.gz")
    proof3 = s7.read(study_root / "balance/pairs.gz")
    net, _ = m7.loadnet(model_path)
    obs = m7.observe(net, proof3, quiet)
    zs = [float(r["terminal_z"]) for r in quiet]
    vals = []
    net.eval()
    with torch.no_grad():
        for i in range(0, len(quiet), 64):
            b = learn.build_batch(quiet[i : i + 64])
            _, v, *_ = net(b)
            vals.extend(v.flatten().tolist())
    n = len(vals)
    mz = sum(zs) / n
    mv = sum(vals) / n
    sz = (sum((z - mz) ** 2 for z in zs) / n) ** 0.5
    sv = (sum((x - mv) ** 2 for x in vals) / n) ** 0.5
    corr = sum((x - mv) * (z - mz) for x, z in zip(vals, zs)) / (n * sz * sv + 1e-12)
    del net
    torch.cuda.empty_cache()
    return dict(
        quiet_mse=obs["control"]["mse"],
        quiet_zero_mse=obs["control"]["zero_mse"],
        quiet_ce=obs["control"]["ce"],
        quiet_mean_v=mv,
        quiet_std_v=sv,
        quiet_corr=corr,
        proof3_raw_mse=obs["proof"]["mse"],
        proof3_raw_top1=obs["proof"]["top1"],
        proof3_raw_correct=obs["proof"]["correct"],
    )


def _eval_dev_probe(exe: Path, model_path: Path, openings: list[dict], folder: Path, *, n_actors: int, vblocks: int, k: int) -> tuple[dict[str, Any], list[dict]]:
    jobs = []
    for i, op in enumerate(openings):
        for seat in (1, -1):
            jobs.append((i, op, seat, ("child", "sf"), None))
    games = _parallel_play_jobs(
        jobs,
        exe,
        {"child": model_path},
        n_actors=n_actors,
        vblocks=vblocks,
        seed_base=9800000 + k * 100000,
        use_sf=True,
        out_dir=folder / "probe_sf19",
    )
    w = sum(1 for g in games if g["seat"] * g["winner"] > 0)
    d = sum(1 for g in games if g["winner"] == 0)
    lo = sum(1 for g in games if g["seat"] * g["winner"] < 0)
    score = (w + 0.5 * d) / len(games)
    cal = json.loads(CAL_PATH.read_text(encoding="utf-8"))
    eff_anchor = float(cal["calibrated_anchors"]["1320"])
    sf_elo = csf.calibrated_sf_elo_from_score(score, eff_anchor)
    return dict(
        pairs=len(openings),
        games=len(games),
        W=w,
        D=d,
        L=lo,
        score=score,
        sf_elo=sf_elo,
        effective_anchor_elo=eff_anchor,
        target_score=csf.calibrated_target_score(1000, eff_anchor),
        claim_draw_fires=sum(1 for g in games if g["termination"] == "CLAIM_DRAW"),
    ), games


def run_generation(
    k: int,
    *,
    campaign: str = "a10_sf19_engine01",
    n_openings: int = 32,
    n_actors: int = 6,
    vblocks: int = VIRTUAL_BLOCKS,
    diluted_eps: float = 0.45,
    batch_size: int = 128,
    amp_bf16: bool = True,
    epochs_override: int | None = None,
    lr_start: float = 1e-4,
    lr_cycle_start: int = 1,
    probe_pairs: int = 16,
) -> dict[str, Any]:
    import torch
    from . import dev_learning as learn

    torch.set_num_threads(1)
    a.c.tr.configure()
    exe = binary()
    primary = Path(os.environ["V6"]) / "sessions" / campaign
    backup = Path(os.environ["Z"]) / "alpha06/live" / campaign
    run_dir = Path(os.environ["B2"]) / "alpha06-sessions" / campaign
    require(shutil.disk_usage(p.ROOT).free > 200_250_000_000, "NVMe below 200 GB reserve")

    head = journal.load(primary, backup)
    require(head is not None and not head["degraded"], f"missing or degraded campaign {campaign}")
    if head["generation"] == k:
        print(f"A10_ALREADY_SEALED gen={k} receipt={head['receipt']}", flush=True)
        return json.loads((run_dir / f"round-{k:05d}/summary.json").read_text(encoding="utf-8"))
    require(head["generation"] == k - 1, f"expected gen {k - 1}, got {head['generation']}")

    meta = head["metadata"]
    model_path = head["files"]["model.pt"]
    resume_path = head["files"].get("resume.pt")
    continued_from_gen = k - 1
    rollback_triggered = False
    best_gen = meta.get("best_model_gen")
    best_probe_score = meta.get("best_probe_score")
    best_quiet_mse = meta.get("best_quiet_mse")
    if k >= 2 and best_gen is not None and best_gen != k - 1 and best_probe_score is not None and best_quiet_mse is not None:
        prev_sum_path = run_dir / f"round-{k - 1:05d}/summary.json"
        if prev_sum_path.is_file():
            prev_sum = json.loads(prev_sum_path.read_text(encoding="utf-8"))
            prev_score = float(prev_sum["sf19_dev_probe"]["score"])
            prev_mse = float(prev_sum["value_calibration"]["quiet_mse"])
            if prev_score < float(best_probe_score) - 0.08 and prev_mse > float(best_quiet_mse):
                cand_m = run_dir / f"round-{best_gen:05d}/model.pt"
                cand_r = run_dir / f"round-{best_gen:05d}/resume.pt"
                if cand_m.is_file() and cand_r.is_file():
                    model_path = cand_m
                    resume_path = cand_r
                    continued_from_gen = int(best_gen)
                    rollback_triggered = True
                    print(
                        f"A10_ROLLBACK gen={k} prev_score={prev_score:.4f} best_gen={best_gen} best_score={best_probe_score:.4f}",
                        flush=True,
                    )

    folder = run_dir / f"round-{k:05d}"
    folder.mkdir(parents=True, exist_ok=True)
    excluded = _collect_all_exclusions(campaign) | set(meta.get("train_ids", [])) | set(meta.get("eval_ids", []))

    with closing(learn.PlanesEncoder(exe)) as enc:
        ops_tr = _draw_unique_openings(enc, exe, f"{campaign}_g{k}_tr", n_openings, excluded)
        excluded |= {csf.opening_id(o["moves"]) for o in ops_tr}
        ops_ev = _draw_unique_openings(enc, exe, f"{campaign}_g{k}_ev", 8, excluded)
        excluded |= {csf.opening_id(o["moves"]) for o in ops_ev}
        ops_pr = _draw_unique_openings(enc, exe, f"{campaign}_g{k}_pr", probe_pairs, excluded)

        _write_atomic(
            folder / "roster.json",
            dict(
                train=ops_tr,
                eval=ops_ev,
                probe=ops_pr,
                diluted_eps=diluted_eps,
                vblocks=vblocks,
                parent=digest(model_path),
                continued_from_gen=continued_from_gen,
                rollback_triggered=rollback_triggered,
                previous=head["receipt"],
            ),
        )

        train_jobs = []
        for i, op in enumerate(ops_tr):
            for seat in (1, -1):
                train_jobs.append((i, op, seat, ("G1", "clone"), None))
                opp = "sf_dil" if (i % 2 == 0 and diluted_eps > 0.0) else "sf"
                train_jobs.append((i, op, seat, ("G1", opp), diluted_eps if opp == "sf_dil" else None))

        with lease():
            t0 = monotonic()
            train_games = _parallel_play_jobs(
                train_jobs,
                exe,
                {"G1": model_path, "clone": model_path},
                n_actors=n_actors,
                vblocks=vblocks,
                seed_base=9500000 + k * 100000,
                use_sf=True,
                out_dir=folder / "train",
            )
            play_s = round(monotonic() - t0, 3)

            new_rows, counts, wdl = _extract_rows_from_games(train_games, enc, learn)
            (folder / "new_rows.gz").write_bytes(gzip.compress(encode(new_rows).encode("utf-8"), mtime=0))

            # Build sliding replay pool from seed_replay.gz + prior rounds + new_rows
            pool: list[dict] = []
            seed_rep = run_dir / "seed-n3/seed_replay.gz"
            if seed_rep.is_file():
                seed_rows = json.loads(gzip.decompress(seed_rep.read_bytes()))
                for sr in seed_rows:
                    sr.setdefault("source_actor", "seed_a9")
                pool.extend(seed_rows)
            for r_prev in range(1, k):
                rp = run_dir / f"round-{r_prev:05d}/new_rows.gz"
                if rp.is_file():
                    pool.extend(json.loads(gzip.decompress(rp.read_bytes())))
            pool.extend(new_rows)
            if len(pool) > REPLAY_MAX_ROWS:
                pool = pool[-REPLAY_MAX_ROWS:]

            # Enforce strict symmetry-orbit disjointness vs held-out quiet/proof3/dual_test
            heldout_orbits = _collect_heldout_orbits(learn)
            pool_before = len(pool)
            pool = [r for r in pool if (r.get("orbit") or learn.symmetry_orbit_key_v174("chess", r)[2]) not in heldout_orbits]
            heldout_filtered_rows = pool_before - len(pool)
            pool_orbits = {(r.get("orbit") or learn.symmetry_orbit_key_v174("chess", r)[2]) for r in pool}
            require(len(pool_orbits & heldout_orbits) == 0, "heldout orbit overlap")

            fit_info = _train_on_pool(
                folder,
                pool,
                model_path,
                resume_path,
                k,
                batch_size=batch_size,
                amp_bf16=amp_bf16,
                epochs_override=epochs_override,
                lr_start=lr_start,
                lr_cycle_start=lr_cycle_start,
            )
            child_path = folder / "model.pt"
            val_info = _eval_quiet_and_proof(child_path)

            # Evaluate on multi-party panel ({random, G0, G1, parent})
            anchors = a.bases()
            eval_assets = dict(child=child_path, G0=anchors["G0"][0], G1=anchors["G1"][0], parent=model_path)
            eval_jobs = []
            for i, op in enumerate(ops_ev):
                for opp in ("random", "G0", "G1", "parent"):
                    for seat in (1, -1):
                        eval_jobs.append((i, op, seat, ("child", opp), None))
            eval_games = _parallel_play_jobs(
                eval_jobs,
                exe,
                eval_assets,
                n_actors=min(n_actors, 4),
                vblocks=vblocks,
                seed_base=9700000 + k * 100000,
                use_sf=False,
                out_dir=folder / "eval",
            )
            probe_info, probe_games = _eval_dev_probe(exe, child_path, ops_pr, folder, n_actors=n_actors, vblocks=vblocks, k=k)

        # Update cumulative exposure orbits cleanly on main thread
        old_train: set[str] = set()
        old_eval: set[str] = set()
        if "exposure.gz" in head["files"]:
            o_pair = json.loads(gzip.decompress(head["files"]["exposure.gz"].read_bytes()))
            old_train, old_eval = set(o_pair[0]), set(o_pair[1])
        eval_orbits = _game_orbits(eval_games, enc, learn)
        probe_orbits = _game_orbits(probe_games, enc, learn)
        new_train_orbits = old_train | pool_orbits
        new_eval_orbits = old_eval | eval_orbits | probe_orbits
        require(new_train_orbits.isdisjoint(new_eval_orbits), "train/eval cumulative orbit overlap")
        (folder / "exposure.gz").write_bytes(
            gzip.compress(encode([sorted(new_train_orbits), sorted(new_eval_orbits)]).encode("utf-8"), mtime=0)
        )

    # Fit P1 zero-hyperparameter multi-party Elo on eval games
    proto_id = fingerprint([digest(exe), "a10-sf19", vblocks, k])
    id_map = {"random": a.RAND, **{lbl: digest(pth) for lbl, pth in eval_assets.items()}}
    mp_rows = []
    for g in eval_games:
        first = id_map[g["actors"][0 if g["seat"] == 1 else 1]]
        second = id_map[g["actors"][1 if g["seat"] == 1 else 0]]
        score_first = 0.5 if g["winner"] == 0 else (1.0 if g["winner"] == 1 else 0.0)
        mp_rows.append(dict(game="chess", protocol=proto_id, opening=g["opening"], first=first, second=second, score_first=score_first))
    mp_fit = mpe.evaluate_multiparty(
        rows=mp_rows,
        game="chess",
        protocol=proto_id,
        roles={
            id_map["random"]: "random",
            id_map["G0"]: "initial",
            id_map["G1"]: "incumbent",
            id_map["parent"]: "intermediate",
            id_map["child"]: "intermediate",
        },
        anchors={id_map["G0"]: 0.0},
    )

    is_new_best = (
        best_probe_score is None
        or probe_info["score"] > float(best_probe_score)
        or (probe_info["score"] == float(best_probe_score) and val_info["quiet_mse"] < float(best_quiet_mse or 1e9))
    )
    new_best_gen = k if is_new_best else int(best_gen)
    new_best_sha = digest(child_path) if is_new_best else str(meta.get("best_model_sha", digest(child_path)))
    new_best_score = float(probe_info["score"]) if is_new_best else float(best_probe_score)
    new_best_mse = float(val_info["quiet_mse"]) if is_new_best else float(best_quiet_mse)

    summary = dict(
        schema="quartz-a10-sf19-gen-v1",
        generation=k,
        campaign=campaign,
        engine_sha256=digest(exe),
        model_sha256=digest(child_path),
        parent_sha256=digest(model_path),
        continued_from_gen=continued_from_gen,
        rollback_triggered=rollback_triggered,
        best_model_gen=new_best_gen,
        best_model_sha=new_best_sha,
        best_probe_score=new_best_score,
        diluted_eps=diluted_eps,
        virtual_clock_blocks=vblocks,
        train_games=len(train_games),
        play_seconds=play_s,
        new_rows=len(new_rows),
        replay_rows=len(pool),
        heldout_filtered_rows=heldout_filtered_rows,
        heldout_orbit_overlap=0,
        exposure_train_orbits=len(new_train_orbits),
        exposure_eval_orbits=len(new_eval_orbits),
        teacher_free_I9=True,
        counts=counts,
        wdl=wdl,
        fit=fit_info,
        value_calibration=val_info,
        multiparty_eval=dict(
            child_elo=mp_fit["players"][id_map["child"]]["elo"],
            parent_elo=mp_fit["players"][id_map["parent"]]["elo"],
            component_count=mp_fit["component_count"],
            separated_edge_count=mp_fit["separated_edge_count"],
        ),
        sf19_dev_probe=probe_info,
        human_elo=None,
    )
    _write_atomic(folder / "summary.json", summary)
    _write_atomic(folder / "multiparty_eval.json", mp_fit)

    new_meta = dict(
        meta,
        train_ids=meta["train_ids"] + [csf.opening_id(o["moves"]) for o in ops_tr],
        eval_ids=meta["eval_ids"] + [csf.opening_id(o["moves"]) for o in ops_ev] + [csf.opening_id(o["moves"]) for o in ops_pr],
        replay_ids=meta["replay_ids"] + [csf.opening_id(o["moves"]) for o in ops_tr],
        best_model_gen=new_best_gen,
        best_model_sha=new_best_sha,
        best_probe_score=new_best_score,
        best_quiet_mse=new_best_mse,
    )
    assets_snap = {
        "model.pt": child_path,
        "resume.pt": folder / "resume.pt",
        "roster.json": folder / "roster.json",
        "new_rows.gz": folder / "new_rows.gz",
        "exposure.gz": folder / "exposure.gz",
        "summary.json": folder / "summary.json",
        "multiparty_eval.json": folder / "multiparty_eval.json",
    }
    state = q.snapshot((primary, backup), head, k, new_meta, assets_snap, True)
    print(
        f"A10_SEALED gen={k} model={digest(child_path)[:12]} play={play_s}s "
        f"train={fit_info['train_s']}s new={len(new_rows)} pool={len(pool)} "
        f"quiet_mse={val_info['quiet_mse']:.5f} corr={val_info['quiet_corr']:+.4f} "
        f"probe={probe_info['W']}W/{probe_info['D']}D/{probe_info['L']}L "
        f"score={probe_info['score']:.4f} sf_elo={probe_info['sf_elo']}",
        flush=True,
    )
    return dict(summary, receipt=state["receipt"])


def seal_sf1000(model_path: Path, *, campaign: str = "a10_sf19_engine01", n_pairs: int = 96, n_actors: int = 6, vblocks: int = VIRTUAL_BLOCKS, out_dir: Path = DOC_OUT) -> dict[str, Any]:
    from . import dev_learning as learn

    require(n_pairs >= csf.MIN_CUTOFF_PAIRS, f"require >= {csf.MIN_CUTOFF_PAIRS} pairs")
    exe = binary()
    model_sha = digest(model_path)
    sf_sha = digest(Path(os.environ["SF"]))
    require(sf_sha == csf.STOCKFISH_19_SHA256, "expected SF19 binary")
    cal_doc = json.loads(CAL_PATH.read_text(encoding="utf-8"))
    eff_anchor = float(cal_doc["calibrated_anchors"]["1320"])
    exclusions = sorted(_collect_all_exclusions(campaign))

    spec = dict(
        game="chess",
        pool=csf.TARGET_POOL,
        target=1000,
        anchor_uci_elo=csf.UCI_ELO_MIN,
        effective_anchor_elo=eff_anchor,
        stockfish_version=csf.STOCKFISH_19_VERSION,
        stockfish_full_elo=csf.STOCKFISH_19_CCRL_FULL_ELO,
        stockfish_sha256=sf_sha,
        uci_options=dict(Threads=1, Hash=16, UCI_LimitStrength=True, UCI_Elo=csf.UCI_ELO_MIN),
        rules=csf.RULES,
        clock=f"v{vblocks}blk+sf8ms",
        sampling=f"L04_alpha10_sf19_sf1000_eval_{n_pairs}pairs_emt_disjoint",
    )
    opp = csf.opponent_id(spec)
    with closing(learn.PlanesEncoder(exe)) as enc:
        ops = _draw_unique_openings(enc, exe, f"sf1000_seal_{model_sha[:8]}", n_pairs, set(exclusions))
    roster = [dict(unit_id=f"k1-u{i:03d}-v13", moves=list(op["moves"])) for i, op in enumerate(ops)]
    camp = dict(spec=spec, exclusions=exclusions, attempts=[dict(candidate=model_sha, roster=roster, results=None)])
    pre_seals = csf.stamps(camp)
    pre_reg = pre_seals[-1]["registration"]
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_atomic(out_dir / "SF1000_CAMPAIGN.json", camp)
    _write_atomic(out_dir / "SF1000_WITNESS.json", pre_seals)

    jobs = [(i, op, seat, ("cand", "sf"), None) for i, op in enumerate(ops) for seat in (1, -1)]
    stage_dir = Path(os.environ["B2"]) / "alpha06-sessions" / campaign / f"sf1000_seal_{model_sha[:8]}"
    with lease():
        games = _parallel_play_jobs(
            jobs,
            exe,
            {"cand": model_path},
            n_actors=n_actors,
            vblocks=vblocks,
            seed_base=9900000,
            use_sf=True,
            out_dir=stage_dir,
        )

    results = []
    all_pgns = []
    claim_fires = 0
    for i in range(n_pairs):
        pair_pgns = []
        for seat in (1, -1):
            g = games[2 * i + (0 if seat == 1 else 1)]
            require(g["winner"] is not None and g["seat"] == seat and g["index"] == i, "incomplete sealed game")
            if g["termination"] == "CLAIM_DRAW":
                claim_fires += 1
            res_str = {1: "1-0", 0: "1/2-1/2", -1: "0-1"}[g["winner"]]
            term_str = "claim draw" if g["termination"] == "CLAIM_DRAW" else "normal"
            turn_ns = [int(t["ns"]) for t in g["turns"]]
            pgn = _format_pgn_with_emt(
                g["moves"], turn_ns, candidate=model_sha, opp=opp, seat=seat, k=1, clock=spec["clock"], result=res_str, term=term_str
            )
            pair_pgns.append(pgn)
            all_pgns.append(pgn)
        results.append(pair_pgns)

    camp["attempts"][-1]["results"] = results
    seals = csf.stamps(camp)
    require(seals[-1]["registration"] == pre_reg, "registration drifted")
    _write_atomic(out_dir / "SF1000_CAMPAIGN.json", camp)
    _write_atomic(out_dir / "SF1000_WITNESS.json", seals)
    (out_dir / "SF1000.pgn").write_text("\n".join(all_pgns), encoding="utf-8")

    rep_k = csf.audit(
        camp,
        seals,
        candidate=model_sha,
        spec=pe_digest(spec),
        receipt=seals[-1]["receipt"],
        excluded=exclusions,
        require_cutoff_power=True,
    )
    out = dict(
        schema="quartz-v13-sf1000-audit",
        spec_sha=pe_digest(spec),
        final_receipt=seals[-1]["receipt"],
        engine_sha256=digest(exe),
        claim_draw_fires=claim_fires,
        audit=rep_k,
    )
    _write_atomic(out_dir / "SF1000_AUDIT.json", out)
    print(f"V13_SF1000_SEALED pairs={n_pairs} score={rep_k['score']:.4f} sf_elo={rep_k['sf_elo']} ci={rep_k['sf_elo_interval']} sf_1000={rep_k['sf_1000']} claim_draw={claim_fires}", flush=True)
    return out


def pe_digest(obj):
    from quartz import panel_elo as pe

    return pe._digest(obj)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", default="a10_sf19_engine01")
    parser.add_argument("--gen", type=int, default=1)
    parser.add_argument("--to-gen", type=int, default=None)
    parser.add_argument("--n-openings", type=int, default=32)
    parser.add_argument("--n-actors", type=int, default=6)
    parser.add_argument("--vblocks", type=int, default=VIRTUAL_BLOCKS)
    parser.add_argument("--eps", type=float, default=0.45)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr-start", type=float, default=1e-4)
    parser.add_argument("--lr-cycle-start", type=int, default=1)
    parser.add_argument("--probe-pairs", type=int, default=16)
    parser.add_argument("--seal-sf1000", type=Path, default=None)
    parser.add_argument("--seal-pairs", type=int, default=96)
    args = parser.parse_args()

    if args.seal_sf1000 is not None:
        seal_sf1000(args.seal_sf1000, campaign=args.campaign, n_pairs=args.seal_pairs, n_actors=args.n_actors, vblocks=args.vblocks)
        return 0

    end_gen = args.to_gen if args.to_gen is not None else args.gen
    eps = args.eps
    for g in range(args.gen, end_gen + 1):
        res = run_generation(
            g,
            campaign=args.campaign,
            n_openings=args.n_openings,
            n_actors=args.n_actors,
            vblocks=args.vblocks,
            diluted_eps=eps,
            batch_size=args.batch_size,
            amp_bf16=not args.fp32,
            epochs_override=args.epochs,
            lr_start=args.lr_start,
            lr_cycle_start=args.lr_cycle_start,
            probe_pairs=args.probe_pairs,
        )
        # Adaptive black-box curriculum progression (never retiring external SF before sf_1000!)
        probe = res.get("sf19_dev_probe", {})
        if probe.get("score", 0.0) >= 0.25 and eps > 0.0:
            eps = 0.0
        elif g >= 2 and eps > 0.25:
            eps = 0.25
        elif g >= 4 and eps > 0.10:
            eps = 0.10
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
