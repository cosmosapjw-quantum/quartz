"""Development-only return of the paired ReaderV13 checkpoints to live MCTS."""

from __future__ import annotations

from contextlib import ExitStack, closing
from collections import Counter
import gzip
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from .dev_learning import (
    ALL_LANES,
    BASE,
    DEV,
    INIT_SEEDS,
    PlanesEncoder,
    ReaderV13,
    SELFPLAY_MAX_PLIES,
    build_batch,
    prepare,
    rules,
    symmetry_orbit_key_v174,
)
from .dev_replay import (
    A,
    B,
    ASSETS,
    BIN,
    BINARY,
    GAMES,
    PersistentServerV13,
    digest,
    encode,
    fingerprint,
    lease,
    load_assets,
    request,
    require,
)
from .worker_v13 import DEFAULT_BATCH_TIERS_173, SocketGpuServerV13, Worker170

PANEL = BASE / "panel-1s4_ui8m"
PRIMARY = BASE / "fit-vrr6q9v8"
PRIMARY_SHA = "3305302da2156ba03aba59ccb5e560ec1482ddb64a873527b0ec003f11dfd460"
OUTPUT = BASE.parent / "return"


class Deployment(torch.nn.Module):
    """ReaderV13 returns (logits, learned value, base value, capsules, alternative)."""

    def __init__(self, reader):
        super().__init__()
        self.reader = reader

    def forward(self, batch):
        logits, value, _, capsules, _ = self.reader(batch)
        return {"logits": logits, "value": value, "capsules": capsules}


def validate_record(r, sha, obs, legal, player):
    require("error" not in r, str(r.get("error")))
    require(
        r["controller_mode"] == A
        and r["observer_kind"] == "plastic_ctm"
        and r["clock"] == "virtual"
        and r["budget_scope"] == "search"
        and r["budget_us"] == 8000
        and 0 <= r["blocks"] <= 10,
        "wrong controller or budget",
    )
    require(
        r["evaluator_loaded"]
        and r["evaluator_sha256"] == sha
        and r["weights_digest"] == int(sha[:16], 16)
        and r["observer_sha256"] == obs,
        "evaluator or observer identity",
    )
    target = r["visit_probs"]
    require(
        r["chosen_idx"] in legal
        and len(target) == len(dict(target))
        and all(i in legal and 0 <= p <= 1 for i, p in target)
        and abs(sum(p for _, p in target) - 1) < 1e-5,
        "illegal policy",
    )
    if r["blocks"] == 0:
        require(
            (
                len(legal) == 1
                or (r["next_is_terminal"] and r["next_outcome_p1"] == player)
            )
            and r["sims_total"] == 0
            and target == [[r["chosen_idx"], 1.0]],
            "invalid zero-work",
        )
    return r["chosen_idx"] not in dict(target)


def load_network(path, seed, sha):
    require(digest(path) == sha, "checkpoint digest")
    ckpt = torch.load(path, weights_only=True, map_location="cpu")
    require(
        ckpt["cfg"]
        == dict(
            mode="matched_mean",
            use_se=True,
            use_transformer=True,
            seed=seed,
            teacher_free=True,
        ),
        "wrong architecture",
    )
    reader = ReaderV13(mode="matched_mean", use_se=True, use_transformer=True)
    reader.load_state_dict(ckpt["model_state_dict"], strict=True)
    return Deployment(reader).eval().cuda()


def configure(stack, lane, probe, net, ckpt, sha, obs, obs_sha, sock):
    with torch.inference_mode():
        worker = Worker170(net, lane, probe, batch_tiers=DEFAULT_BATCH_TIERS_173)
        logits, value, *_ = net.reader(build_batch([probe]))
        direct = torch.cat([value[:, None], logits.softmax(1)], dim=1)[0].cpu().numpy()
        actual = worker.run_rows([probe])[0][0, : len(direct)]
        diff = float(np.max(np.abs(actual - direct)))
        require(
            np.isfinite(diff) and diff < 1e-4, f"{lane} direct/graph mismatch {diff}"
        )
    server = stack.enter_context(
        closing(SocketGpuServerV13(worker, str(sock), int(sha[:16], 16), sha))
    )
    client = stack.enter_context(
        closing(
            PersistentServerV13(
                BIN, env={"QUARTZ173_PROD": "1", "Q170_CACHE_FAST": "1"}
            )
        )
    )
    config = client.send(
        dict(
            cmd="configure_prod",
            lane=lane,
            gpu_spec=f"bin_io_fast_unix:{sock}",
            observer_path=str(obs),
            evaluator_path=str(ckpt),
            require_evaluator=True,
            clear_cache=True,
        )
    )["response"]
    require(
        config.get("configured")
        and config["evaluator_sha256"] == sha
        and config["observer_sha256"] == obs_sha
        and config["weights_digest"] == int(sha[:16], 16),
        f"configuration identity mismatch {config}",
    )
    return client, server, diff


def play(enc, replay, lane, op, seed, q_seat, services, shas, obs_sha, log):
    moves, ids = list(op["moves"]), list(op["indices"])
    state = enc.read(lane, ids)
    require(
        symmetry_orbit_key_v174(lane, state)[2] == op["opening_hash"],
        "opening mismatch",
    )
    players = []
    counts = {a: Counter() for a in (A, B)}
    for client, _, _ in services.values():
        require(
            client.send(dict(cmd="configure_prod", clear_cache=True))["response"][
                "configured"
            ],
            "reset failed",
        )
    while (
        not state["finished"] and state["legal"] and len(ids) < SELFPLAY_MAX_PLIES[lane]
    ):
        player = state["player"]
        require(player in (-1, 1), "bad player")
        players.append(player)
        arm = A if player == q_seat else B
        req = request(lane, moves, A, seed + len(ids), True, "virtual")
        r = services[arm][0].send(req, timeout_ms=5000)["response"]
        log.write(
            encode(
                dict(
                    lane=lane,
                    seed=seed,
                    q_seat=q_seat,
                    ply=len(ids),
                    player=player,
                    model_source=arm,
                    response=r,
                )
            )
            + "\n"
        )
        off = validate_record(r, shas[arm], obs_sha, state["legal"], player)
        counts[arm].update(
            moves=1,
            off_support=int(off),
            zero_work=int(not r["blocks"]),
            sims=r["sims_total"],
            gpu_blocks=r["gpu_blocks"],
        )
        ids.append(r["chosen_idx"])
        moves.append(r["move_str"] if lane == "chess" else ids[-1])
        state = enc.read(lane, ids)
        require(
            state["finished"] == r["next_is_terminal"]
            and (
                state["finished"]
                or state["player"]
                == (-1 if r["next_player"] == 2 else r["next_player"])
            ),
            "next state mismatch",
        )
    omok = (
        lane == "gomoku15_omok"
        and len(ids) == 224
        and not state["legal"]
        and state["player"] == 1
        and state["outcome_p1"] == 0
    )
    if state["finished"] or omok:
        outcome = state["outcome_p1"]
        replay(
            lane, moves, ids[len(op["indices"]) :], len(op["indices"]), players, outcome
        )
        result = {1: "W", 0: "D", -1: "L"}[outcome * q_seat]
    else:
        require(len(ids) == SELFPLAY_MAX_PLIES[lane], "unexplained censoring")
        result = "C"
    return dict(
        lane=lane,
        seed=seed,
        q_seat=q_seat,
        opening=op["opening_hash"],
        result=result,
        turns=len(players),
        counts=counts,
    )


def summarize(games):
    counts = Counter(g["result"] for g in games)
    require(games and set(counts) <= set("WDLC"), "invalid outcome")
    n = len(games)
    scored = counts["W"] + 0.5 * counts["D"]
    return dict(
        n=n,
        **{k: counts[k] for k in "WDLC"},
        score_bounds=[scored / n, (scored + counts["C"]) / n],
    )


def run(folder):
    require(
        digest(PRIMARY / "learning.json") == PRIMARY_SHA and digest(BIN) == BINARY,
        "stale record",
    )
    record = json.loads((PRIMARY / "learning.json").read_text())
    _, evaluation, audit = prepare(PANEL)
    require(
        record["audit"] == audit
        and record["panel_sha256"] == digest(PANEL / "panel.json"),
        "training and evaluation split mismatch",
    )
    ops = json.loads((PANEL / "inputs.json").read_text())["eval"]
    probes = {}
    for lane in ALL_LANES:
        op = ops[lane][0]
        rows = [
            r
            for r in evaluation[lane]
            if r["game_id"] == 0 and r["ply"] == op["open_plies"]
        ]
        require(
            {r["arm"] for r in rows} == {A, B}
            and len(rows) == 2
            and all(r["opening_hash"] == op["opening_hash"] for r in rows),
            "held-out opening",
        )
        probes[lane] = rows[0]
    games, bindings = [], []
    inv = load_assets()
    with (
        lease(),
        closing(PlanesEncoder(BIN)) as enc,
        rules(BIN) as replay,
        gzip.open(folder / "moves.jsonl.gz", "xt") as log,
    ):
        require(torch.cuda.is_available(), "CUDA required")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        gpu = torch.cuda.get_device_name()
        for seed in INIT_SEEDS:
            shas = {
                r["arm"]: r["ckpt_sha256"] for r in record["fits"] if r["seed"] == seed
            }
            require(len(set(shas.values())) == 2, "identical checkpoints")
            paths = {a: PRIMARY / f"{a}-{seed}.pt" for a in (A, B)}
            models = {a: load_network(paths[a], seed, shas[a]) for a in (A, B)}
            for lane in ALL_LANES:
                obs = (
                    ASSETS / "observers" / f"obs_lofgo_no_{GAMES[lane]}_plastic_ctm.bin"
                )
                obs_sha = inv["observers"][obs.name]
                with ExitStack() as st:
                    tmp = Path(
                        st.enter_context(
                            tempfile.TemporaryDirectory(prefix="quartz_dev_return_")
                        )
                    )
                    services = {
                        a: configure(
                            st,
                            lane,
                            probes[lane],
                            models[a],
                            paths[a],
                            shas[a],
                            obs,
                            obs_sha,
                            tmp / f"{a}.sock",
                        )
                        for a in (A, B)
                    }
                    for seat in (1, -1):
                        rec = play(
                            enc,
                            replay,
                            lane,
                            ops[lane][0],
                            seed,
                            seat,
                            services,
                            shas,
                            obs_sha,
                            log,
                        )
                        games.append(rec)
                        print(lane, seed, seat, rec["result"], rec["turns"], flush=True)
                        with (folder / "games.jsonl").open("a") as f:
                            f.write(encode(rec) + "\n")
                    for a, (_, server, diff) in services.items():
                        require(
                            not server.expired_skips and not server.slow_peer_drops,
                            "worker drop",
                        )
                        bindings.append(
                            dict(
                                lane=lane,
                                seed=seed,
                                source=a,
                                sha=shas[a],
                                obs=obs_sha,
                                graph_max_abs=diff,
                                calls=len(server.batch_sizes),
                                states=sum(server.batch_sizes),
                            )
                        )
                del services
            del models
    require(len(games) == 54 and len(bindings) == 54, "partial panel")
    result = dict(
        **DEV,
        gpu=gpu,
        primary=PRIMARY_SHA,
        binary=BINARY,
        source=digest(Path(__file__)),
        panel=record["panel_sha256"],
        games=games,
        bindings=bindings,
        summary=summarize(games),
        lanes={l: summarize([g for g in games if g["lane"] == l]) for l in ALL_LANES},
        seeds={s: summarize([g for g in games if g["seed"] == s]) for s in INIT_SEEDS},
        moves_sha256=digest(folder / "moves.jsonl.gz"),
        games_sha256=digest(folder / "games.jsonl"),
    )
    (folder / "return.json").write_text(
        json.dumps(result, indent=2, allow_nan=False, sort_keys=True) + "\n"
    )
    print(result["summary"])


def main():
    require(OUTPUT.resolve() == OUTPUT, "output symlink")
    OUTPUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(dir=OUTPUT, prefix="return-"))
    print(folder, flush=True)
    run(folder)


if __name__ == "__main__":
    main()
