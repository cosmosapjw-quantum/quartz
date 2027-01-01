"""Ensure predecessor and successor evidence cannot be interchanged."""

import shutil
from zipfile import ZipFile

import pytest
from tools.v13 import a6_migration as m
from tools.v13 import alpha_package as a2, a3_package as a3, a4_package as a4


@pytest.mark.parametrize("package", [a2, a3, a4])
def test_build_sources_exactly_match_archived_release(package):
    live = m.verify()
    assert len(live) == 10
    members = package.code()
    with ZipFile(package.ZIP) as z:
        for name, path in members.items():
            assert z.read(package.NAME + "/" + name) == path.read_bytes()
            if name in live:
                assert name.startswith("src/")
                assert path != m.ROOT / name
                assert m.digest(path) == live[name]["original"]
                assert m.digest(m.ROOT / name) == live[name]["current"]
                assert m.binding(path) == (name, live[name]["original"])
                assert live[name]["current"] != live[name]["original"]
    assert {name for name in members if name in live} == {
        "src/games/chess.rs",
        "src/mcts_server.rs",
        "src/mcts/state151.rs",
        "src/mcts/state152.rs",
    }


def test_extraneous_source_changes_inventory():
    with pytest.raises(ValueError, match="inventory"):
        m.package_sources({"extra.rs": m.ROOT / "src/games/chess.rs"})


@pytest.mark.parametrize("side", ["current", "original", "manifest"])
@pytest.mark.parametrize("damage", ["bytes", "remove", "symlink"])
def test_migration_fails_closed(tmp_path, monkeypatch, side, damage):
    relative = "src/mcts_server.rs"
    live = tmp_path / relative
    live.parent.mkdir()
    snapshot = tmp_path / "migration"
    old = snapshot / (relative + ".before")
    old.parent.mkdir(parents=True)
    manifest = snapshot / "manifest.json"
    shutil.copyfile(m.ROOT / relative, live)
    shutil.copyfile(m.SNAPSHOT / (relative + ".before"), old)
    shutil.copyfile(m.SNAPSHOT / "manifest.json", manifest)
    monkeypatch.setattr(m, "ROOT", tmp_path)
    monkeypatch.setattr(m, "SNAPSHOT", snapshot)
    assert m.historical_path(live) == old
    assert m.binding(live) == m.binding(old)
    target = dict(current=live, original=old, manifest=manifest)[side]
    if damage == "bytes":
        target.write_bytes(target.read_bytes() + b" ")
    elif damage == "remove":
        target.unlink()
    else:
        copy = tmp_path / "other"
        target.rename(copy)
        target.symlink_to(copy)
    with pytest.raises(ValueError, match="migration drift"):
        m.historical_path(live)
    with pytest.raises(ValueError, match="migration drift"):
        m.binding(old)
