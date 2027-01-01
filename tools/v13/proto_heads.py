"""K08. Bind the existing paired runner to the deterministic repeat cohort."""

from contextlib import closing
import fcntl
import json
from pathlib import Path
import sys
from unittest.mock import patch

from .dev_replay import DEV, GAMES, OUT, digest, encode, require, fingerprint

ROOT = OUT / "proto01/k08"
TRAIN = OUT / "joint01/heads/repeat1"
OLD = Path(__file__).resolve().parents[2] / "docs/research/quartz-joint-20270101"
REPEAT = OLD / "HEADS_REPEAT.json"
PIN = "c05a780709923a455b980b06532728d08620568f6e04ba97f10f5b688ae3ad44"
PROTOCOL = "598da01fbf15d1f8b630b2249fcbeeb61248f864ad75961b70787eaefd141f96"
PLAY = "6d9d9a65341c4aca8f837192906b805f759c3e248ad983f0be91ed09210e0d0d"


def read(path):
    return json.loads(path.read_text())


def check_repeat(repeat, sha):
    checks = repeat["checks"]
    require(
        sha == repeat["inputs"][1]
        and len(checks) == 12
        and len({x["model"] for x in checks}) == 12
        and all(
            row["equal"] is True
            and row["equal_scores"] is True
            and row["tensors"] == 67
            for row in checks
        ),
        "repeat",
    )


def search_seed(k, j):
    require(k in GAMES and j == 0, "unknown opening")
    return 6400000 + 10000 * list(GAMES).index(k)


def prepare():
    from . import joint_heads_play as old, dev_learning as learn

    require(
        digest(REPEAT) == PIN
        and digest(ROOT / "protocol.txt") == PROTOCOL
        and digest(OLD / "HEADS_PLAY.json") == PLAY,
        "design",
    )
    play = read(OLD / "HEADS_PLAY.json")
    require(digest(Path(old.__file__)) == play["runner"], "runner")
    raw_path = TRAIN / "TRAIN.json"
    check_repeat(read(REPEAT), digest(raw_path))
    raw = read(raw_path)
    checkpoints = {}
    for fit in raw["fits"]:
        name = f"{fit['seed']}-{fit['treatment']}.pt"
        require(
            digest(TRAIN / name) == fit["checkpoint"] and fit["verified_reload"],
            "weights",
        )
        checkpoints[name] = fit["checkpoint"]
    require(
        len(set(checkpoints.values())) == 12
        and set(checkpoints) == set(play["design"]["checkpoints"])
        and not (
            set(checkpoints.values()) & set(play["design"]["checkpoints"].values())
        ),
        "models",
    )
    t = old.t
    train, test, tr, ev = t.f.panel()
    train[t.f.LANE].extend(r for r, c in tr)
    require(
        fingerprint(train) == raw["training"]
        and fingerprint(test) == raw["test"]
        and raw["binary"] == old.BINARY == digest(old.BIN),
        "training",
    )
    prior, _ = old.j.preflight()
    from . import online_arena, future_head

    archived = [
        read(mod.ROOT / "design.json") for mod in (online_arena, future_head, old)
    ]
    require(
        archived[-1] == play["design"] and archived[-1]["training"] == raw["training"],
        "old protocol",
    )
    auth = read(t.f.PANEL / "inputs.json")
    ops = {}
    with closing(learn.PlanesEncoder(old.BIN)) as enc:
        pools = learn.opening_pools(
            enc, old.BIN, learn.ALL_LANES, "L03_dev_proto_20270101"
        )
        for k in GAMES:
            prior_keys = {o["opening_hash"] for bank in auth.values() for o in bank[k]}
            prior_keys.update(
                o["opening_hash"] for z in [prior, *archived] for o in z["ops"][k]
            )
            prior_keys.update(
                learn.symmetry_orbit_key_v174(k, r)[2] for r in train[k] + test[k]
            )
            if k == t.f.LANE:
                prior_keys.update(learn.symmetry_orbit_key_v174(k, r)[2] for r, c in ev)
            ops[k] = [
                p
                for p in pools["eval"][k] + pools["train"][k]
                if p["opening_hash"] not in prior_keys
            ][:1]
            require(len(ops[k]) == 1, "no opening")
    return dict(
        **DEV,
        training=raw["training"],
        binary=old.BINARY,
        protocol=PROTOCOL,
        checkpoints=checkpoints,
        prior=PIN,
        ops=ops,
        source=digest(Path(__file__)),
        repeat=digest(raw_path),
        previous_arena=PLAY,
    )


def bind(old, data):
    # The unchanged runner records its own hash and fingerprints the entire
    # new design, including this module. Bind only within a separate CLI process.
    return patch.multiple(
        old,
        ROOT=ROOT,
        TRAIN=TRAIN,
        PIN=PIN,
        search_seed=search_seed,
        preflight=lambda: data,
    )


def main():
    from . import joint_heads_play as old

    require(sys.argv[1:] in (["run"], ["prepare"]), "run | prepare")
    with (ROOT / ".running").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        data = prepare()
        target = ROOT / "design.json"
        if target.exists():
            require(data == read(target), "design mismatch")
        else:
            with target.open("x") as f:
                f.write(encode(data))
        if sys.argv[1:] == ["run"]:
            with bind(old, data):
                old.run(data)


if __name__ == "__main__":
    main()
