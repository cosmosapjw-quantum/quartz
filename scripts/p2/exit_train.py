#!/usr/bin/env python3
"""NN7 expert-iteration training with family/orbit-disjoint validation.

The intentional engine_nohistory_all8 evaluator contract is unchanged. Training
validation is split before augmentation. The balanced sampler is an explicit
BatchNorm-changing experiment, not an exact-gradient-equivalence claim.
"""

from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
import torch.nn.functional as F
from quartz.models_torch import AlphaZeroNet
from quartz.training_catalog import GAME_CONFIGS
from quartz.game_adapters import GomokuGameAdapter
from learning151 import (
    nn7_maps,
    nn7_transform,
    nn7_orbit_key,
    filter_validation,
    aggregate_nn7,
    choose_nn7_sampler,
)

N = 7


def sym_maps():
    return nn7_maps()


def encode_engine_nohistory(board, player):
    a = np.asarray(board)
    enc = np.zeros((17, 49), dtype=np.float32)
    for t in range(8):
        enc[2 * t] = a == player
        enc[2 * t + 1] = (a != 0) & (a != player)
    if player == 1:
        enc[16] = 1.0
    return enc


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def _state_sha(model):
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(str(v.dtype).encode())
        h.update(json.dumps(list(v.shape)).encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def load_records(paths):
    records = []
    games = 0
    game_receipts = []
    for path in paths:
        with open(path) as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                game = json.loads(line)
                games += 1
                if game.get("protocol_failure") or any(
                    m.get("illegal") or m.get("server_restart") for m in game["moves"]
                ):
                    raise ValueError(f"invalid teacher game: {path}:{line_no}")
                adapter = GomokuGameAdapter(7, 4, variant="gomoku7")
                opening = game.get("opening_moves") or [
                    int(x) for x in game["opening_id"].split("_")[1:]
                ]
                for action in opening:
                    if adapter.is_terminal() or action not in adapter.legal_moves():
                        raise ValueError("illegal/terminal teacher opening")
                    adapter.apply_move(action)
                opening_family = hashlib.sha256(
                    repr(nn7_orbit_key(adapter._board, adapter._player)).encode()
                ).hexdigest()
                pending = []
                for ply, move in enumerate(game["moves"], len(opening)):
                    action = int(move.get("best", -1))
                    player = int(adapter._player)
                    if adapter.is_terminal() or action not in adapter.legal_moves():
                        raise ValueError(
                            f"illegal recorded teacher action: {path}:{line_no}:{ply}"
                        )
                    expected_side = (
                        "X" if ((player == 1) == bool(game["x_black"])) else "Y"
                    )
                    if move.get("side") != expected_side:
                        raise ValueError("recorded side/perspective mismatch")
                    entries = move.get("pi")
                    if entries:
                        policy = np.zeros(49, dtype=np.float32)
                        for index, prob in entries:
                            if (
                                not 0 <= int(index) < 49
                                or not math.isfinite(float(prob))
                                or prob < 0
                            ):
                                raise ValueError("invalid teacher policy")
                            if adapter._board[int(index)] == 0:
                                policy[int(index)] += float(prob)
                            elif float(prob) > 1e-6:
                                raise ValueError("illegal teacher policy mass")
                        if float(policy.sum()) > 0:
                            policy /= policy.sum()
                            pending.append(
                                dict(
                                    board=list(adapter._board),
                                    player=player,
                                    policy=policy,
                                    opening_family=opening_family,
                                    opening_id=game["opening_id"],
                                    source=str(path),
                                    game=line_no,
                                    ply=ply,
                                    teacher=game.get("teacher", game.get("x")),
                                    value=None,
                                )
                            )
                    adapter.apply_move(action)
                if not adapter.is_terminal():
                    raise ValueError(
                        "censored teacher game cannot supply terminal value targets"
                    )
                outcome = adapter.outcome_for_black()
                if outcome is None:
                    raise ValueError("void teacher game")
                expected_score = (
                    0.5
                    if outcome == 0
                    else float((outcome == 1) == bool(game["x_black"]))
                )
                if abs(expected_score - float(game["x_score"])) > 1e-7:
                    raise ValueError(
                        "teacher outcome differs from existing game referee"
                    )
                for row in pending:
                    row["value"] = float(outcome * row["player"])
                records.extend(pending)
                game_receipts.append(
                    dict(
                        path=str(path),
                        line=line_no,
                        opening_family=opening_family,
                        positions=len(pending),
                        natural_terminal=True,
                        outcome_black=outcome,
                    )
                )
    if not records:
        raise ValueError("no valid teacher records")
    return records, dict(games=games, records=len(records), game_receipts=game_receipts)


def load_samples(paths):
    """Legacy reader API retained, now validates actual terminal/policy records."""
    rows, info = load_records(paths)
    return (
        np.stack([encode_engine_nohistory(r["board"], r["player"]) for r in rows]),
        np.stack([r["policy"] for r in rows]),
        np.asarray([r["value"] for r in rows], dtype=np.float32),
        info["games"],
    )


def _family_split(records, seed):
    families = sorted({r["opening_family"] for r in records})
    if len(families) < 2:
        raise ValueError(
            "at least two opening families required without explicit validation files"
        )
    random.Random(seed).shuffle(families)
    held = set(families[: max(1, len(families) // 20)])
    return (
        [r for r in records if r["opening_family"] not in held],
        [r for r in records if r["opening_family"] in held],
    )


def _rows_sha(rows):
    h = hashlib.sha256()
    for row in rows:
        h.update(np.asarray(row["board"], dtype=np.int8).tobytes())
        h.update(bytes([row["player"] + 1]))
        h.update(np.asarray(row["policy"], dtype="<f4").tobytes())
        h.update(np.asarray([row["value"]], dtype="<f4").tobytes())
    return h.hexdigest()


def _batch(rows, indices, rng, maps):
    xs = []
    ps = []
    vs = []
    for index in indices:
        r = rows[int(index)]
        mapping = maps[int(rng.integers(len(maps)))]
        board, policy = nn7_transform(r["board"], r["policy"], mapping)
        xs.append(encode_engine_nohistory(board, r["player"]).reshape(17, 7, 7))
        ps.append(policy)
        vs.append(r["value"])
    return (
        torch.from_numpy(np.stack(xs)),
        torch.from_numpy(np.stack(ps)),
        torch.tensor(vs, dtype=torch.float32),
    )


def _validation(model, rows, batch):
    if not rows:
        return dict(
            status="EMPTY_AFTER_ORBIT_EXCLUSION", rows=0, policy_ce=None, value_mse=None
        )
    model.eval()
    ce = mse = 0.0
    count = 0
    with torch.inference_mode():
        for i in range(0, len(rows), batch):
            rr = rows[i : i + batch]
            x = torch.from_numpy(
                np.stack(
                    [
                        encode_engine_nohistory(r["board"], r["player"]).reshape(
                            17, 7, 7
                        )
                        for r in rr
                    ]
                )
            )
            p = torch.from_numpy(np.stack([r["policy"] for r in rr]))
            z = torch.tensor([r["value"] for r in rr], dtype=torch.float32)
            logits, v = model(x)
            ce += float(-(p * F.log_softmax(logits, dim=1)).sum())
            mse += float((v.view(-1) - z).square().sum())
            count += len(rr)
    return dict(
        status="MEASURED_GROUP_DISJOINT",
        rows=count,
        policy_ce=ce / count,
        value_mse=mse / count,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--validation-files", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--init")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--sampler", choices=("rows", "balanced"), default="rows")
    ap.add_argument("--data-seed", type=int, default=1516000)
    args = ap.parse_args()
    if args.batch < 1 or (args.steps is not None and args.steps < 1):
        ap.error("positive batch/update counts required")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    train, train_info = load_records(args.files)
    if args.validation_files:
        validation, val_info = load_records(args.validation_files)
        train_f = {r["opening_family"] for r in train}
        val_f = {r["opening_family"] for r in validation}
        if train_f & val_f:
            raise ValueError("train and validation opening families overlap")
    else:
        train, validation = _family_split(train, args.data_seed)
        val_info = dict(source="pre-augmentation opening-family split")
    validation, split_receipt = filter_validation(train, validation)
    validation, val_aggregation = aggregate_nn7(validation)
    fit, aggregation = choose_nn7_sampler(train, args.sampler)
    if not fit:
        raise ValueError("empty fitting data")
    steps = (
        args.steps
        if args.steps is not None
        else args.epochs * math.ceil(8 * len(fit) / args.batch)
    )
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    cfg = dict(GAME_CONFIGS["gomoku7"])
    model = AlphaZeroNet(cfg)
    if args.init:
        payload = torch.load(args.init, map_location="cpu", weights_only=True)
        model.load_state_dict(payload.get("model_state_dict", payload), strict=True)
    init_state_sha = _state_sha(model)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    rng = np.random.default_rng(args.seed)
    maps = nn7_maps()
    log = []
    start = time.perf_counter()
    cpu = time.process_time()
    total_examples = 0
    total_forward_rows = 0
    for step in range(steps):
        indices = rng.integers(0, len(fit), size=args.batch)
        xb, pb, zb = _batch(fit, indices, rng, maps)
        model.train()
        logits, v = model(xb)
        lp = -(pb * F.log_softmax(logits, dim=1)).sum(1).mean()
        lv = F.mse_loss(v.view(-1), zb)
        loss = lp + lv
        if not bool(torch.isfinite(loss)):
            raise ValueError("nonfinite NN7 loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if any(
            p.grad is not None and not bool(torch.isfinite(p.grad).all())
            for p in model.parameters()
        ):
            raise ValueError("nonfinite NN7 gradients")
        opt.step()
        total_examples += len(indices)
        total_forward_rows += len(indices)
        if step == 0 or (step + 1) % 8 == 0 or step + 1 == steps:
            row = dict(
                step=step + 1,
                train_policy_ce=float(lp.detach()),
                train_value_mse=float(lv.detach()),
                validation=_validation(model, validation, args.batch),
                elapsed_s=time.perf_counter() - start,
            )
            total_forward_rows += len(validation)
            log.append(row)
            print(json.dumps(row), flush=True)
    model.eval()
    state_sha = _state_sha(model)
    sources = [dict(path=str(p), sha256=_sha(p)) for p in args.files]
    val_sources = [
        dict(path=str(p), sha256=_sha(p)) for p in args.validation_files or []
    ]
    provenance = dict(
        script="scripts/p2/exit_train.py",
        script_sha=_sha(__file__),
        helper_sha=_sha(Path(__file__).with_name("learning151.py")),
        sources=sources,
        validation_sources=val_sources,
        samples=len(train),
        fit_rows=len(fit),
        games=train_info["games"],
        train_info=train_info,
        validation_info=val_info,
        split=split_receipt,
        aggregation=aggregation,
        validation_aggregation=val_aggregation,
        train_rows_sha=_rows_sha(train),
        fit_rows_sha=_rows_sha(fit),
        validation_rows_sha=_rows_sha(validation),
        init=args.init,
        init_state_sha=init_state_sha,
        final_state_sha=state_sha,
        seed=args.seed,
        data_seed=args.data_seed,
        sampler=args.sampler,
        steps=steps,
        batch=args.batch,
        optimizer="AdamW",
        lr=args.lr,
        weight_decay=1e-4,
        training_examples=total_examples,
        total_forward_rows=total_forward_rows,
        selection="fixed final update; no validation/test selection",
        encoding="engine_nohistory_all8",
        bn_mode="train during updates; eval during validation",
        gradient_identity_with_training_bn=False,
        log=log,
        train_wall_seconds=time.perf_counter() - start,
        train_cpu_seconds=time.process_time() - cpu,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    temporary = out.with_name(out.name + ".partial")
    torch.save(
        dict(
            model_state_dict=model.state_dict(),
            cfg={
                k: cfg[k] for k in ("board", "ch", "actions", "filters", "blocks", "vh")
            },
            provenance=provenance,
        ),
        temporary,
    )
    restored = torch.load(temporary, map_location="cpu", weights_only=True)
    check = AlphaZeroNet(cfg)
    check.load_state_dict(restored["model_state_dict"], strict=True)
    if _state_sha(check) != state_sha:
        raise ValueError("NN7 checkpoint tensor readback mismatch")
    os.replace(temporary, out)
    receipt = dict(
        saved=str(out),
        sha256=_sha(out),
        provenance=provenance,
        model_parameters=sum(p.numel() for p in model.parameters()),
        readback_state_sha=_state_sha(check),
    )
    receipt_path = out.with_suffix(".fit.json")
    receipt_tmp = receipt_path.with_name(receipt_path.name + ".partial")
    receipt_tmp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    os.replace(receipt_tmp, receipt_path)
    print(
        json.dumps(
            dict(
                saved=str(out),
                sha256=receipt["sha256"],
                steps=steps,
                samples=len(train),
                fit_rows=len(fit),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
