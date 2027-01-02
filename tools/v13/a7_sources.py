"""Resolve historical A6 assertions while requiring the exact live successor."""

from pathlib import Path
from .dev_replay import digest, require

ROOT = Path(__file__).resolve().parents[2]
PAIRS = {
    "quartz/evaluation.py": [
        "7e8e2326e9b390de9fe1e80cc78ba5d0ecaec3706fb64be0c303e3fe89b08a87",
        "d86286a02804ebecbcee0a8e4b048afa05a3b5629e4b0f37ac06d97b6d9e8126",
    ],
    "src/games/chess.rs": [
        "0d12d565bb39dd66561dc3b2f61c0f6232cabe0a2423e2c423bc87b27faeb014",
        "40591b9f2e2ebee9a76198d3e81d83607cdb327f9ce1793faef271e452281604",
    ],
    "src/mcts/state151.rs": [
        "abbe56e42e6453463cd2debd23f99e8bfee16a73a85a438873b3112059660925",
        "db4bd63ba110e5d971ca44612f0bcb581b17e6f3fa0642b0b1f7cd8348041fa4",
    ],
    "src/mcts/state152.rs": [
        "b42f852e51b9074825889190b7bbfd01d3d309b01993d5d7e99f54aaf60ae603",
        "aea31896eb8d50c5cb896215ab5b738ced161f861fa3c6746c8803a4e0b9e7f6",
    ],
    "src/mcts_server.rs": [
        "b338e1266300d0c0403d32bf9e375a25d7e352a93c246ef94d842e8b565ae488",
        "e1065858f5697446d53f46b7b65fcfd15dbdb49d4c1a243702e95f89e945be41",
    ],
    "tools/v13/a6_migration.py": [
        "d4078b39e736a40ea6ea4bcf686c9f626a78c5743d1515a8ebb8349d38602e16",
        "9cea0fa3d79d2e3fbfcb3ea3b8635765bccd6bd8ebcba4de324a67b78d2ef9e4",
    ],
    "tools/v13/a6_plan.py": [
        "4c5138659bb7e8dc2921c2f97b24d78f50bc0a68e982640acbf06a0409b9f789",
        "0c407abb01353a6867ffa995b7fe475728bfdb3f39267ededd813415254b6d6b",
    ],
}


def successor(name, sha):
    if name in PAIRS:
        old, new = PAIRS[name]
        require(old == sha, "wrong predecessor")
        from .a8_sources import live_successor

        return live_successor(name, new)
    return sha


def historical(path):
    name = path.relative_to(ROOT).as_posix()
    if name not in PAIRS:
        from .a9_sources import historical_a6

        return historical_a6(path)
    old, new = PAIRS[name]
    from .a8_sources import live_successor

    expected_live = live_successor(name, new)
    archived = (
        ROOT / "docs/research/quartz-alpha7-20270101/sources" / (name + ".before")
    )
    for obj, sha in [(archived, old), (path, expected_live)]:
        require(
            obj.resolve() == obj and obj.is_file() and digest(obj) == sha,
            "historical or current source mismatch: " + name,
        )
    return old
