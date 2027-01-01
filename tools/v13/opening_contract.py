"""Sealed role disjointness. History is the ordered move list including passes."""

import hashlib
import json
import random
from pathlib import Path

LANES = (
    "tictactoe",
    "othello6",
    "othello8",
    "gravity_connect4",
    "hex5",
    "chess",
    "gomoku7",
    "gomoku15_omok",
    "go9_cn",
)
FINITE = frozenset(("tictactoe", "othello6", "othello8", "gravity_connect4"))
ROLES = ("dev_pilot", "v01_search", "g01_p8", "g03_thesis", "g02_league")
V12_BANK = (
    Path.home()
    / "quantum/research/quartz_v12_convergence_20261215_run/attempt-5/C03/raw/bank.json"
)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def identifier(lane, moves):
    return hashlib.sha256(
        f"{lane}:{json.dumps(moves, separators=(',', ':'))}".encode()
    ).hexdigest()


def orbit(lane, moves):
    """Chess uses literal UCI, Hex uses half-turn, Go and Gomoku use D4."""
    if lane == "chess" or lane in FINITE:
        return tuple(moves)
    n = {"hex5": 5, "go9_cn": 9, "gomoku7": 7, "gomoku15_omok": 15}[lane]
    if lane == "hex5":
        return min(tuple(moves), tuple(n * n - 1 - m for m in moves))
    seq = tuple(moves)
    variants = []
    for _ in range(4):
        variants.extend(
            (seq, tuple(m // n * n + n - 1 - m % n if m < n * n else m for m in seq))
        )
        seq = tuple(m % n * n + n - 1 - m // n if m < n * n else m for m in seq)
    return min(variants)


def exposures(root, exclude, extra=(), current=()):
    """Require all declared inputs. Include prior aborted schedules and all roles."""
    files = set(root.glob("opening_bank_v13*.json")) | set(
        root.glob("G01*/**/schedule.jsonl")
    )
    files.update(extra)
    files.discard(exclude)
    files.difference_update(current)
    files = sorted(files)
    if not files or any(not p.is_file() for p in files) or not V12_BANK.is_file():
        raise ValueError("missing previous bank or exposure ledger")
    prior = {l: set() for l in LANES}
    v12 = json.loads(V12_BANK.read_bytes())
    for l in LANES:
        for role in ("exploration", "confirmation"):
            for moves in v12.get(l, {}).get(role, {}).values():
                prior[l].add(orbit(l, moves))
    ids = set()
    for f in files:
        if f.suffix == ".jsonl":
            continue
        for lanes in json.loads(f.read_bytes())["bank"].values():
            for lane, ops in lanes.items():
                for op in ops:
                    h = identifier(lane, op["moves"])
                    if h != op["opening_hash"]:
                        raise ValueError("prior opening ID mismatch")
                    ids.add((lane, h))
                    prior[lane].add(orbit(lane, op["moves"]))
    if not ids:
        raise ValueError("no prior openings")
    for f in files:
        if f.suffix == ".jsonl":
            with f.open() as stream:
                for line in stream:
                    r = json.loads(line)
                    if (r["lane"], r["opening_hash"]) not in ids:
                        raise ValueError("exposed opening without recoverable history")
    return prior, sorted(digest(f) for f in files + [V12_BANK])


def validate_pool(bank, prior):
    if set(bank) != set(ROLES):
        raise ValueError("role coverage")
    for lane in LANES:
        used = set(prior[lane])
        for role in ROLES:
            ops = bank[role][lane]
            if not ops:
                raise ValueError("empty role")
            for op in ops:
                h = identifier(lane, op["moves"])
                if h != op["opening_hash"] or len(op["moves"]) != op["open_plies"]:
                    raise ValueError("opening history mismatch")
                if lane in FINITE:
                    continue
                key = orbit(lane, op["moves"])
                if key in used:
                    raise ValueError(f"reused opening orbit {lane}/{role}")
                used.add(key)


def load_bank(root, freeze):
    path = root / freeze["opening_bank_filename"]
    if path.parent != root or digest(path) != freeze["opening_bank_sha256"]:
        raise ValueError("wrong opening bank")
    obj = json.loads(path.read_bytes())
    if (
        obj["schema"] != "quartz_v13_opening_bank/2"
        or obj["k"] != freeze["confirmation_k"]
    ):
        raise ValueError("wrong opening schema or k")
    # Ignore exactly this k's schedule, never other interrupted runs.
    files = root.glob(f"G01_k{obj['k']}/*/schedule.jsonl")
    prior, inputs = exposures(root, path, current=set(files))
    if inputs != obj["exposure_inputs"]:
        raise ValueError("changed exposure ledger")
    validate_pool(obj["bank"], prior)
    return obj["bank"]


def schedule(pools, k, label, count):
    """Distinct reproducible streams with replacement. Never cycle bank entries."""
    order = random.Random(f"quartz-v1.3/g01-order-k{k}/{label}")
    draws = {l: random.Random(f"v13/draw/{k}/{label}/{l}") for l in LANES}
    for r in range(count):
        lanes = list(LANES)
        order.shuffle(lanes)
        for lane in lanes:
            op = draws[lane].choice(pools[lane])
            yield (
                dict(
                    stratum=label,
                    round=r,
                    lane=lane,
                    opening_hash=op["opening_hash"],
                    first_rc_p1=order.choice([True, False]),
                    seed=order.randrange(2**52),
                ),
                op,
            )
