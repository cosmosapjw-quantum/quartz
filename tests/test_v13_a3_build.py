from hashlib import sha256

import pytest

from tools.v13 import a3_build as b


def test_soft_keyword_on_valid_historical_source():
    raw = b'def check(p,z):\n   q=p["search"];match=q["best"]==z\n   return match\n'
    with pytest.raises(ValueError, match="archive"):
        b.prepare(b.ARCHIVE, raw)
    assert b.prepare("other.py", raw) == raw
    assert b.syntax(b.split_match(raw)) == b.syntax(raw)


def test_reject_silent_semantic_or_formatter_drift():
    b.compare("old.py", b"x=1", b"x = 1\n", True)
    with pytest.raises(ValueError, match="semantic"):
        b.compare("old.py", b"x=1", b"x = 2\n", True)
    with pytest.raises(ValueError, match="format"):
        b.compare("new.py", b"x=1", b"x = 1\n", False)


def test_fixture_contract(tmp_path):
    p = tmp_path / "test.py"
    data = b"x=1"
    with pytest.raises(ValueError):
        b.verify(p, sha256(data).hexdigest())
    p.write_bytes(data)
    assert b.verify(p, sha256(data).hexdigest()) == data
    p.write_bytes(b"x=2")
    with pytest.raises(ValueError):
        b.verify(p, sha256(data).hexdigest())


def test_observer_archive_binding(tmp_path):
    b.extract_observers(tmp_path)
    for key, pin in b.OBSERVERS.items():
        assert b.verify(tmp_path / b.observer(key), pin)
    with pytest.raises(FileExistsError):
        b.extract_observers(tmp_path)


def test_public_and_local_split():
    assert (
        b.PRIVATE
        == "tests/test_v13_red_repro.py::test_c01_autosim_08508_failure_detected"
    )
    b.verify(b.ROOT / ".github/workflows/tests-gate.yml", b.OLD_GATE)
    with pytest.raises(ValueError):
        b.split_match(b"x=1")


def test_multiline_literal_keeps_exact_observable_docstring():
    src = 'def foo():\n """예시\n\n 들여쓰기  \n """\n return 2\n'.encode()
    converted = b.quote_docstrings(src)
    assert converted != src
    assert b.syntax(src) == b.syntax(converted)
    with pytest.raises(ValueError, match="semantic"):
        b.compare("old.py", src, src.replace(b"  \n", b"\n"), True)


@pytest.mark.parametrize("extra", [[], [b.PRIVATE, "unrelated::test"]])
def test_public_partition_cannot_omit_an_extra_case(tmp_path, extra):
    from types import SimpleNamespace as NS

    b.extract_observers(tmp_path)
    plugin = b.PublicFixtures(tmp_path)
    plugin.pytest_deselected([NS(nodeid=x) for x in extra])
    items = [
        NS(nodeid=b.DISPATCH + "::test", module=NS(OBS_CHESS=tmp_path)),
        NS(nodeid=b.RED + "::test", module=NS(OBS_TTT=tmp_path)),
        NS(nodeid=b.DEADLINE + "::test", module=NS(OBS_TTT=tmp_path)),
    ]
    with pytest.raises(ValueError, match="test partition"):
        plugin.pytest_collection_finish(NS(items=items))


def test_reject_wrong_public_weights(tmp_path):
    from types import SimpleNamespace as NS

    b.extract_observers(tmp_path)
    plugin = b.PublicFixtures(tmp_path)
    plugin.pytest_deselected([NS(nodeid=b.PRIVATE)])
    (tmp_path / b.observer("chess")).write_bytes(b"not an observer")
    with pytest.raises(ValueError, match="changed"):
        plugin.pytest_collection_finish(
            NS(items=[NS(nodeid=b.DISPATCH + "::test", module=NS(OBS_CHESS=tmp_path))])
        )
