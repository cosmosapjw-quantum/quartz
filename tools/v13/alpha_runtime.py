"""Standalone QUARTZ alpha.2 CLI and persistent in-process proof client."""

import argparse
from contextlib import ExitStack, closing
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from .client_v13 import PersistentServerV13

ROOT = Path(__file__).resolve().parents[2]
FAMILY = dict(
    tictactoe="tictactoe",
    othello6="othello",
    othello8="othello",
    gravity_connect4="connect4",
    hex5="hex",
    chess="chess",
    gomoku7="gomoku",
    gomoku15_omok="gomoku",
    go9_cn="go",
)
CAP = dict(
    tictactoe=9,
    othello6=37,
    othello8=65,
    gravity_connect4=7,
    hex5=25,
    gomoku7=49,
    gomoku15_omok=225,
    go9_cn=82,
)
SUPPORTED = {"othello6", "othello8", "gravity_connect4", "hex5", "gomoku7"}
ENV = {"QUARTZ173_PROD": "1", "Q170_CACHE_FAST": "1", "RAYON_NUM_THREADS": "1"}


def history(lane, moves):
    if lane not in FAMILY or type(moves) is not list or len(moves) > 1024:
        raise ValueError("invalid game or move list")
    if lane == "chess":
        valid = all(
            type(x) is str and re.fullmatch(r"[a-h][1-8][a-h][1-8][qrbn]?", x)
            for x in moves
        )
    else:
        valid = all(type(x) is int and 0 <= x < CAP[lane] for x in moves)
    if not valid:
        raise ValueError("invalid move encoding")
    return moves


def request(game, moves, gpu, mode, seed, trace):
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed out of range")
    q = dict(
        cmd="move",
        game=game,
        moves=history(game, moves),
        seed=seed,
        controller_mode="quartz_prod",
        budget_us=8000,
        include_visit_probs=True,
        require_evaluator=gpu,
    )
    if gpu:
        q.update(budget_scope="request", budget_reserve_us=1250, hard_budget=True)
    else:
        q.update(
            budget_scope="search", virtual_clock_blocks=4, virtual_clock_step_ns=500000
        )
    if mode != "off":
        if mode not in ("veto", "proof") or game not in SUPPORTED:
            raise ValueError("unsupported gate or game, use --gate off")
        q.update(gq4=mode, gq4_trace=trace)
    return q


def check_file(root, name):
    data = json.loads((root / "manifest.json").read_text())
    p = root / name
    if (
        not p.is_file()
        or p.is_symlink()
        or hashlib.sha256(p.read_bytes()).hexdigest() != data["files"][name]
    ):
        raise ValueError("invalid component " + name)
    return p, data["files"][name]


def probe(binary, game, moves=None):
    raw = subprocess.run(
        [str(binary), "--coevol166", "planes"],
        input=json.dumps([game, moves or []]) + "\n",
        text=True,
        capture_output=True,
        timeout=20,
        check=True,
    )
    r = json.loads(raw.stdout)
    if not r.get("legal") or r.get("lane") != game:
        raise ValueError("missing probe")
    r["ply"] = len(moves or [])
    return r


def network(path, fast):
    import torch
    from .models_v13 import ReaderV13
    from .alpha_reader import Inference

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for neural mode")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    frozen = torch.load(path, weights_only=True, map_location="cpu")
    if frozen["cfg"] != dict(
        mode="matched_mean",
        use_se=True,
        use_transformer=True,
        seed=4109201,
        teacher_free=True,
    ):
        raise ValueError("unexpected checkpoint architecture")
    reader = ReaderV13()
    reader.load_state_dict(frozen["model_state_dict"], strict=True)
    reader.eval().cuda()

    class Reference(torch.nn.Module):
        def forward(self, b):
            logits, value, _, caps, _ = reader(b)
            return dict(logits=logits, value=value, capsules=caps)

    return Inference(reader) if fast else Reference().eval()


def connect(stack, root, game, model, fast):
    binary, _ = check_file(root, "bin/mcts_demo")
    if model == "cpu":
        return stack.enter_context(closing(PersistentServerV13(binary, env=ENV)))
    if model not in ("OO", "CC", "PR"):
        raise ValueError("model")
    import torch
    from .worker_v13 import Worker170, SocketGpuServerV13, DEFAULT_BATCH_TIERS_173

    path, sha = check_file(root, "weights/" + model + ".pt")
    obs, osh = check_file(root, "weights/" + FAMILY[game] + ".bin")
    sock = Path(stack.enter_context(tempfile.TemporaryDirectory())) / "worker.sock"
    with torch.inference_mode():
        worker = Worker170(
            network(path, fast),
            game,
            probe(binary, game),
            batch_tiers=DEFAULT_BATCH_TIERS_173,
        )
    stack.enter_context(
        closing(SocketGpuServerV13(worker, str(sock), int(sha[:16], 16), sha))
    )
    srv = stack.enter_context(closing(PersistentServerV13(binary, env=ENV)))
    config = srv.send(
        dict(
            cmd="configure_prod",
            lane=game,
            gpu_spec="bin_io_fast_unix:" + str(sock),
            observer_path=str(obs),
            evaluator_path=str(path),
            require_evaluator=True,
            clear_cache=True,
        )
    )["response"]
    if (
        not config.get("configured")
        or config["evaluator_sha256"] != sha
        or config["observer_sha256"] != osh
    ):
        raise RuntimeError("configuration mismatch: " + str(config))
    return srv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", choices=FAMILY, default="gomoku7")
    parser.add_argument("--model", choices=["cpu", "OO", "CC", "PR"], default="cpu")
    parser.add_argument("--gate", choices=["off", "proof", "veto"])
    parser.add_argument(
        "--reference", action="store_true", help="retain auxiliary heads"
    )
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--seed", type=int, default=6500021)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--moves", default="[]", help="JSON array, chess uses UCI strings"
    )
    group.add_argument(
        "--stream", action="store_true", help="one complete history per line"
    )
    a = parser.parse_args()
    mode = a.gate or ("veto" if a.game in SUPPORTED else "off")
    if not 0 <= a.seed < 2**63:
        parser.error("seed out of range")
    with ExitStack() as stack:
        srv = connect(stack, ROOT, a.game, a.model, not a.reference)
        for line in sys.stdin if a.stream else [a.moves]:
            try:
                q = request(
                    a.game, json.loads(line), a.model != "cpu", mode, a.seed, a.trace
                )
                if not srv.send(dict(cmd="configure_prod", clear_cache=True))[
                    "response"
                ].get("configured"):
                    raise RuntimeError("reset failure")
                z = srv.send(q)
                r = z["response"]
                if "error" in r or "chosen_idx" not in r:
                    raise ValueError(str(r))
                if mode != "off" and r.get("gq4", {}).get("mode") != mode:
                    raise RuntimeError("missing gate")
                if a.model != "cpu" and not r.get("evaluator_loaded"):
                    raise RuntimeError("missing reader")
                print(
                    json.dumps(
                        dict(response=r, client_ns=z["e2e_ns"], model=a.model),
                        allow_nan=False,
                    ),
                    flush=True,
                )
            except ValueError as e:
                if not a.stream:
                    parser.error(str(e))
                print(json.dumps(dict(error=str(e))), flush=True)


if __name__ == "__main__":
    main()
