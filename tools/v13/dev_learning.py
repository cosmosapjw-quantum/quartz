"""Development-only paired CPU self-play and teacher-free CUDA fits.

The sole architecture and optimizer are inherited from L02. No trial registry,
checkpoint teacher, official pools, or parameters selected from the outcomes.
"""

from __future__ import annotations

import argparse
from contextlib import closing
import gzip
import json
from pathlib import Path
import tempfile

from .dev_replay import (
    A,
    B,
    BIN,
    BINARY,
    DEV,
    OUT,
    PersistentServerV13,
    digest,
    encode,
    fingerprint,
    lease,
    request,
    require,
)
from .l02_architectures import (
    ALL_LANES,
    BATCH_SZ,
    EPOCHS,
    LR,
    SELFPLAY_MAX_PLIES,
    PlanesEncoder,
    ReaderV13,
    _eval_reader,
    _train_fit,
    build_batch,
    evaluation_batch,
)
from .learning_guard import Exclusion, opening_pools, sample_pool
from .replay_contract import rules
from ..quartz174.split import symmetry_orbit_key_v174, validate_rows_strict_v174

BASE = OUT / "p01/learn"
ROLES = {"train": 8, "eval": 4}
DEV_SEED = 301230000
SOURCES = (A, B)
INIT_SEEDS = (301230001, 301230002, 301230003)


def selfplay(srv, enc, lane, op, arm, seed, gid):
    moves, ids = list(op["moves"]), list(op["indices"])
    state = enc.read(lane, ids)
    require(
        symmetry_orbit_key_v174(lane, state)[2] == op["opening_hash"],
        "opening mismatch",
    )
    require(
        srv.send(dict(cmd="configure_prod", clear_cache=True))["response"][
            "configured"
        ],
        "reset",
    )
    rows = []
    while (
        not state["finished"] and state["legal"] and len(ids) < SELFPLAY_MAX_PLIES[lane]
    ):
        req = request(lane, list(moves), arm, seed + len(ids), False, "virtual")
        res = srv.send(req, timeout_ms=5000)["response"]
        if res["blocks"]:
            # Record legal actions outside the positive visit support separately.
            # Preserve the observed policy exactly and quarantine such games in pairs.
            require(
                not res["evaluator_loaded"]
                and res["gpu_blocks"] == 0
                and res["sims_total"] > 0
                and res["clock"] == "virtual"
                and res["budget_scope"] == "search"
                and res["controller_mode"] == ("fixed_v5eb" if arm == B else A),
                "protocol",
            )
        else:
            forced = state["legal"] == [res["chosen_idx"]]
            win = res["next_is_terminal"] and res["next_outcome_p1"] == state["player"]
            require(
                (forced or win)
                and res["visit_probs"] == [[res["chosen_idx"], 1.0]]
                and not res["evaluator_loaded"]
                and res["sims_total"] == 0
                and res["clock"] == "virtual"
                and res["controller_mode"] == ("fixed_v5eb" if arm == B else A),
                f"unexpected zero-work action {res}",
            )
        idx = res["chosen_idx"]
        pi = res["visit_probs"]
        require(
            idx in state["legal"]
            and all(i in state["legal"] for i, _ in pi)
            and len(dict(pi)) == len(pi)
            and all(0 <= p <= 1 for _, p in pi)
            and abs(sum(p for _, p in pi) - 1) < 1e-5
            and 0 <= res["blocks"] <= 10,
            "illegal policy or quota",
        )
        rows.append(
            dict(
                lane=lane,
                player=state["player"],
                planes=state["planes"],
                legal=state["legal"],
                n_actions=state["n_actions"],
                game_id=gid,
                arm=arm,
                ply=len(ids),
                chosen_idx=idx,
                opening_hash=op["opening_hash"],
                visit_probs=pi,
                sims=res["sims_total"],
                blocks=res["blocks"],
            )
        )
        moves.append(res["move_str"] if lane == "chess" else idx)
        ids.append(idx)
        state = enc.read(lane, ids)
    require(bool(rows), "empty game")
    draw = (
        lane == "gomoku15_omok"
        and len(ids) == 224
        and state["player"] == 1
        and not state["legal"]
        and state["outcome_p1"] == 0
    )
    finished = bool(state["finished"] or draw)
    outcome = float(state["outcome_p1"]) if finished else None
    if finished:
        for row in rows:
            z = outcome * row["player"]
            row.update(terminal_z=z, z=z, finished=True)
    return dict(
        arm=arm,
        seed=seed,
        moves=moves,
        opening=op,
        rows=rows,
        outcome=outcome,
        off_support=sum(r["chosen_idx"] not in dict(r["visit_probs"]) for r in rows),
    )


def generate(folder):
    require(digest(BIN) == BINARY, "RC changed")
    with (
        closing(PlanesEncoder(BIN)) as enc,
        closing(
            PersistentServerV13(
                BIN,
                env={
                    "QUARTZ173_PROD": "1",
                    "Q170_CACHE_FAST": "1",
                    "RAYON_NUM_THREADS": "1",
                },
            )
        ) as srv,
    ):
        pools = opening_pools(enc, BIN, ALL_LANES, "L02_dev_only_301230")
        inputs = {k: sample_pool(pools, k, n, DEV_SEED) for k, n in ROLES.items()}
        (folder / "inputs.json").write_text(encode(inputs))
        for li, lane in enumerate(ALL_LANES):
            with gzip.open(folder / (lane + ".jsonl.gz"), "xt") as f:
                for ri, (role, count) in enumerate(ROLES.items()):
                    for gid in range(count):
                        seed = DEV_SEED + li * 100000 + ri * 20000 + gid * 1000
                        pair = [
                            selfplay(
                                srv, enc, lane, inputs[role][lane][gid], a, seed, gid
                            )
                            for a in SOURCES
                        ]
                        f.write(encode(dict(role=role, gid=gid, games=pair)) + "\n")
                        print(
                            lane,
                            role,
                            gid,
                            [
                                (len(g["rows"]), g["outcome"], g["off_support"])
                                for g in pair
                            ],
                            flush=True,
                        )
    manifest = {p.name: digest(p) for p in folder.iterdir() if p.is_file()}
    (folder / "panel.json").write_text(
        encode(dict(**DEV, binary=BINARY, files=manifest))
    )


def matched(rows, n):
    """Match the shorter trajectory length, uniform ply indices, independent of targets."""
    require(0 < n <= len(rows), "bad row count")
    return [rows[i * (len(rows) - 1) // max(1, n - 1)] for i in range(n)]


def verify_pair(pair, lane, opening, seed, replay):
    games = pair["games"]
    require([g["arm"] for g in games] == list(SOURCES), "wrong sources")
    for g in games:
        rows, moves = g["rows"], g["moves"]
        require(
            g["seed"] == seed
            and g["opening"] == opening
            and moves[: len(opening["moves"])] == opening["moves"],
            "mismatched opening",
        )
        require(
            all(
                r["game_id"] == pair["gid"]
                and r["arm"] == g["arm"]
                and r["lane"] == lane
                and r["opening_hash"] == opening["opening_hash"]
                and r["chosen_idx"] in r["legal"]
                and r["ply"] == i + opening["open_plies"]
                for i, r in enumerate(rows)
            ),
            "row identity",
        )
        require(
            g["off_support"]
            == sum(r["chosen_idx"] not in dict(r["visit_probs"]) for r in rows),
            "support mismatch",
        )
        if g["outcome"] is None:
            require(
                len(moves) == SELFPLAY_MAX_PLIES[lane]
                and all("z" not in r for r in rows),
                "censored data",
            )
        else:
            validate_rows_strict_v174(lane, rows)
            replay(
                lane,
                moves,
                [r["chosen_idx"] for r in rows],
                opening["open_plies"],
                [r["player"] for r in rows],
                g["outcome"],
            )
            require(
                all(
                    r["finished"]
                    and r["z"] == r["terminal_z"] == r["player"] * g["outcome"]
                    for r in rows
                ),
                "value sign",
            )
    if any(g["outcome"] is None for g in games):
        return "censored"
    if any(g["off_support"] for g in games):
        return "off_support"
    return "ok"


def rows_for_loss(game, mask):
    """Retain complete trajectories in exclusion checks, mask before loss construction."""
    if mask:
        return [r for r in game["rows"] if r["chosen_idx"] in dict(r["visit_probs"])]
    require(not game["off_support"], "unmasked unsupported action")
    return game["rows"]


def prepare(folder, mask=False):
    mf = json.loads((folder / "panel.json").read_text())
    require(
        mf["binary"] == BINARY == digest(BIN)
        and all(mf[k] == v for k, v in DEV.items()),
        "wrong source",
    )
    for fn in ["inputs.json"] + [lane + ".jsonl.gz" for lane in ALL_LANES]:
        require(mf["files"][fn] == digest(folder / fn), "inconsistent panel")
    inputs = json.loads((folder / "inputs.json").read_text())
    train = {a: {} for a in SOURCES}
    test, audit = {}, {}
    with rules(BIN) as replay:
        for li, lane in enumerate(ALL_LANES):
            with gzip.open(folder / (lane + ".jsonl.gz"), "rt") as stream:
                pairs = [json.loads(line) for line in stream]
            expected = [(k, j) for k in ROLES for j in range(ROLES[k])]
            require(
                [(r["role"], r["gid"]) for r in pairs] == expected, "incomplete panel"
            )
            chosen = {k: [] for k in ROLES}
            audit[lane] = d = dict(
                rejected=[], terminal=0, off_support_rows=0, early_rows=0
            )
            for p in pairs:
                role, j = p["role"], p["gid"]
                seed = (
                    DEV_SEED + li * 100000 + list(ROLES).index(role) * 20000 + j * 1000
                )
                reason = verify_pair(p, lane, inputs[role][lane][j], seed, replay)
                for g in p["games"]:
                    d["terminal"] += int(g["outcome"] is not None)
                    d["off_support_rows"] += g["off_support"]
                    d["early_rows"] += sum(r["blocks"] < 10 for r in g["rows"])
                if mask and reason == "off_support":
                    require(
                        all(rows_for_loss(g, mask) for g in p["games"]),
                        "no supported rows",
                    )
                    reason = "ok"
                if reason != "ok":
                    d["rejected"].append([role, j, reason])
                else:
                    chosen[role].append(p)
            evaluation = [g for p in chosen["eval"] for g in p["games"]]
            test[lane] = [r for g in evaluation for r in rows_for_loss(g, mask)]
            require(bool(test[lane]), f"no eligible eval games for {lane}")
            exclusion = Exclusion(lane, [r for g in evaluation for r in g["rows"]])
            for a in SOURCES:
                train[a][lane] = []
            d["train_pairs"] = 0
            for p in chosen["train"]:
                why = next(
                    (
                        w
                        for g in p["games"]
                        for r in g["rows"]
                        if (w := exclusion.conflict(r))
                    ),
                    None,
                )
                if why:
                    d["rejected"].append(["train", p["gid"], why])
                    continue
                n = min(len(rows_for_loss(g, mask)) for g in p["games"])
                d["train_pairs"] += 1
                for g in p["games"]:
                    train[g["arm"]][lane].extend(matched(rows_for_loss(g, mask), n))
            require(
                len(train[A][lane]) == len(train[B][lane]) > 0,
                f"unmatched training for {lane}",
            )
            for a in SOURCES:
                exclusion.batch(train[a][lane], lambda x: None)
                Exclusion(lane, train[a][lane]).batch(test[lane], lambda x: None)
            d.update(
                eval_pairs=len(chosen["eval"]),
                eval_rows=len(test[lane]),
                rows_per_fit=len(train[A][lane]),
                eval_sha256=fingerprint(test[lane]),
                train_sha256={a: fingerprint(train[a][lane]) for a in SOURCES},
            )
            print(lane, {k: v for k, v in d.items() if "sha" not in k}, flush=True)
    return train, test, audit


def predictive_metrics(net, batches):
    """Same L02 loss metrics, omit per-example SVD in secondary diagnostics."""
    import torch
    from statistics import mean
    from .l02_architectures import take
    from .dev_replay import GAMES

    net.eval()
    lanes = {}
    with torch.inference_mode():
        for lane, b in batches.items():
            n = len(b["X"])
            preds, ces = [], []
            for i in range(0, n, 256):
                bp = take(b, torch.arange(i, min(i + 256, n), device="cuda"))
                logits, v, *_ = net(bp)
                preds.append(v)
                ces.append(-(bp["pi"] * logits.log_softmax(1)).sum(1))
            mse = ((torch.cat(preds) - b["z"]).square() * b["mse_weight"]).sum()
            ce = (torch.cat(ces) * b["ce_weight"]).sum()
            lanes[lane] = {"n": n, "mse": float(mse), "ce": float(ce)}
    out = {"lanes": lanes}
    for metric in ("mse", "ce"):
        by_family = {
            fam: mean(r[metric] for lane, r in lanes.items() if GAMES[lane] == fam)
            for fam in sorted(set(GAMES.values()))
        }
        out["family_" + metric] = by_family
        out["macro_" + metric] = mean(by_family.values())
    return out


def fit_masked(
    train_batches,
    test_batches,
    *,
    mode,
    use_se,
    use_transformer,
    seed,
    batch_order_seed,
    save_path,
):
    """Mirror L02 _train_fit optimization verbatim. Omit auxiliary SVD in evaluation."""
    import numpy as np
    import time
    import torch
    from .l02_architectures import take

    torch.manual_seed(seed)
    rng = np.random.default_rng(batch_order_seed)
    net = ReaderV13(mode=mode, use_se=use_se, use_transformer=use_transformer).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=LR)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    losses, steps = [], 0
    for _ in range(EPOCHS):
        jobs = []
        for lane, g in train_batches.items():
            idx = rng.permutation(len(g["X"]))
            for k in range(0, len(idx), BATCH_SZ):
                jobs.append((lane, idx[k : k + BATCH_SZ]))
        rng.shuffle(jobs)
        terms = []
        for lane, ip in jobs:
            bp = take(train_batches[lane], torch.as_tensor(ip, device="cuda"))
            logits, pred, *_ = net(bp)
            loss = (
                -(bp["pi"] * logits.log_softmax(1)).sum(1)
                + (pred - bp["z"]).square() * bp["end"]
            ).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            steps += 1
            terms.append(loss.detach())
        losses.append(float(torch.stack(terms).mean()))
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    peak = torch.cuda.max_memory_reserved() / (1024**2)
    metrics = predictive_metrics(net, test_batches)
    config = dict(
        mode=mode,
        use_se=use_se,
        use_transformer=use_transformer,
        seed=seed,
        teacher_free=True,
    )
    torch.save({"cfg": config, "model_state_dict": net.state_dict()}, save_path)
    del net, opt
    torch.cuda.empty_cache()
    return dict(
        **config,
        train_s=dt,
        peak_vram_mib=peak,
        steps=steps,
        metrics=metrics,
        loss_first=losses[0],
        loss_last=losses[-1],
        ckpt_sha256=digest(save_path),
    )


def fit(folder, output, mask=False):
    import math
    import torch
    from statistics import mean

    train, test, audit = prepare(folder, mask)
    fit_fn, evaluate = (
        (fit_masked, predictive_metrics) if mask else (_train_fit, _eval_reader)
    )
    result = dict(
        **DEV,
        sensitivity=mask,
        architecture="ReaderV13 matched_mean + SE + Transformer",
        epochs=EPOCHS,
        lr=LR,
        batch_size=BATCH_SZ,
        seeds=INIT_SEEDS,
        fits=[],
        audit=audit,
        rc_sha256=BINARY,
        source_sha256=digest(Path(__file__)),
        panel_sha256=digest(folder / "panel.json"),
        init={},
        mode="paired CPU virtual selfplay / CUDA train+reload+inference",
    )
    expected_steps = EPOCHS * sum(
        math.ceil(len(xs) / BATCH_SZ) for xs in train[A].values()
    )
    with lease():
        require(torch.cuda.is_available(), "CUDA required")
        result.update(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__))
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        ev = {lane: evaluation_batch(rows) for lane, rows in test.items()}
        tr = {
            arm: {lane: build_batch(rows) for lane, rows in train[arm].items()}
            for arm in SOURCES
        }
        for seed in INIT_SEEDS:
            torch.manual_seed(seed)
            net = ReaderV13(
                mode="matched_mean", use_se=True, use_transformer=True
            ).cuda()
            result["parameters"] = sum(p.numel() for p in net.parameters())
            result["width"] = net.width
            result["init"][seed] = evaluate(net, ev)
            del net
            for arm in SOURCES:
                path = output / f"{arm}-{seed}.pt"
                rec = fit_fn(
                    tr[arm],
                    ev,
                    mode="matched_mean",
                    use_se=True,
                    use_transformer=True,
                    seed=seed,
                    batch_order_seed=seed,
                    save_path=path,
                )
                require(
                    rec["steps"] == expected_steps
                    and digest(path) == rec["ckpt_sha256"],
                    "fit integrity",
                )
                ckpt = torch.load(path, map_location="cpu", weights_only=True)
                model = ReaderV13(
                    mode="matched_mean", use_se=True, use_transformer=True
                )
                model.load_state_dict(ckpt["model_state_dict"], strict=True)
                restored = evaluate(model.cuda(), ev)
                for k in ("macro_mse", "macro_ce"):
                    require(
                        math.isfinite(restored[k])
                        and abs(restored[k] - rec["metrics"][k]) <= 1e-6,
                        "reloaded metric mismatch",
                    )
                del model
                rec.update(arm=arm, verified_reload=True)
                result["fits"].append(rec)
                print(
                    arm,
                    seed,
                    rec["steps"],
                    rec["metrics"]["macro_mse"],
                    rec["metrics"]["macro_ce"],
                    flush=True,
                )
                (output / "partial.json").write_text(encode(result))
        result["metrics"] = {}
        for name in ("macro_mse", "macro_ce"):
            by_arm = {
                a: [r["metrics"][name] for r in result["fits"] if r["arm"] == a]
                for a in SOURCES
            }
            result["metrics"][name] = dict(
                init=mean(r[name] for r in result["init"].values()),
                means={k: mean(v) for k, v in by_arm.items()},
                paired_deltas=[x - y for x, y in zip(by_arm[A], by_arm[B])],
                delta=mean(by_arm[A]) - mean(by_arm[B]),
            )
    result.update(
        status="DEVELOPMENT_ONLY",
        terminal_games=sum(d["terminal"] for d in audit.values()),
        rows_per_fit=sum(len(x) for x in train[A].values()),
        eval_rows=sum(len(x) for x in test.values()),
    )
    print(result["metrics"], flush=True)
    (output / "learning.json").write_text(
        json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("generate", "audit", "fit", "sensitivity"))
    parser.add_argument(
        "--panel", help="existing panel directory name under development root"
    )
    args = parser.parse_args()
    require(BASE.resolve() == BASE, "output symlink")
    BASE.mkdir(exist_ok=True, parents=True, mode=0o700)
    if args.mode == "generate":
        panel = Path(tempfile.mkdtemp(prefix="panel-", dir=BASE))
        print(panel, flush=True)
        generate(panel)
        return
    panel = BASE / (args.panel or "")
    require(
        panel.parent == BASE
        and panel.resolve() == panel
        and panel.name.startswith("panel-"),
        "bad panel",
    )
    if args.mode == "audit":
        prepare(panel)
    else:
        out = Path(tempfile.mkdtemp(prefix="fit-", dir=BASE))
        print(out, flush=True)
        fit(panel, out, args.mode == "sensitivity")


if __name__ == "__main__":
    main()
