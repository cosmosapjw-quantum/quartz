"""Resolve A7 historical assertions while pinning exact live A8 successors."""

from pathlib import Path
from .dev_replay import digest, require

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = ROOT / "docs/research/quartz-alpha8-20270102/sources"
PAIRS = {
    "quartz/evaluation.py": [
        "d86286a02804ebecbcee0a8e4b048afa05a3b5629e4b0f37ac06d97b6d9e8126",
        "d7a7299ba964d9e019032e082860b9de16bfe7c8077b6f17f8eb530e7fc19849",
    ],
    "src/games/chess.rs": [
        "40591b9f2e2ebee9a76198d3e81d83607cdb327f9ce1793faef271e452281604",
        "d4a607721250270917be7cc6c9619f61baae3ae3d5a103054d5d12ae53974963",
    ],
    "src/mcts_server.rs": [
        "e1065858f5697446d53f46b7b65fcfd15dbdb49d4c1a243702e95f89e945be41",
        "0467f18fc10deed3f5a860a6dea7ed5c913ff0ffc00fa41bee937fcf34dc419c",
    ],
    "tools/v13/a7_sources.py": [
        "748d7c6c2aaea4526879895df9acb6d7799b3ae4d00668096ebee8c9fe741e2c",
        "91172491fe72b82b05bba0e13eb209d1ae9739b08171380c87e918e4816c3cf3",
    ],
    "tools/v13/a7_review.py": [
        "a765e819c4e6a8b60c1b2d479281b80c7a3d7ef2d94e9e4ecf818760228da48d",
        "15f0eb64c97de54b4c9a8d143f63608f8d3d73d0cd9d6b2527f42fdd611248a2",
    ],
}


def _check_real(obj: Path, expected: str, label: str) -> None:
    require(
        not obj.is_symlink()
        and obj.is_file()
        and obj.resolve() == obj
        and obj.is_relative_to(ROOT)
        and digest(obj) == expected,
        f"A8 source migration drift ({label}): {obj}",
    )


def live_successor(name: str, a7_sha: str) -> str:
    from .a9_sources import live_successor as a9_live_successor

    if name not in PAIRS:
        return a9_live_successor(name, a7_sha)
    old, new = PAIRS[name]
    require(old == a7_sha, "wrong A7 predecessor: " + name)
    archived = SNAPSHOT / (name + ".before")
    live = ROOT / name
    _check_real(archived, old, "archived")
    expected_live = a9_live_successor(name, new)
    _check_real(live, expected_live, "live")
    return expected_live


def historical_a7(path: Path) -> str:
    from .a9_sources import historical_a7 as a9_historical_a7, live_successor as a9_live_successor

    name = path.relative_to(ROOT).as_posix()
    if name not in PAIRS:
        return a9_historical_a7(path)
    old, new = PAIRS[name]
    archived = SNAPSHOT / (name + ".before")
    _check_real(archived, old, "archived")
    _check_real(path, a9_live_successor(name, new), "live")
    return old
