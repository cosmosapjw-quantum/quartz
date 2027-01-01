from pathlib import Path
import pytest
from tools.v13 import joint_ci as c


def test_missing_or_different_input(tmp_path):
    path = tmp_path / "artifact"
    with pytest.raises(ValueError, match="missing"):
        c.verify(path, "00", "test")
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        c.verify(path, "00", "test")


def test_mismatch_is_not_git_history():
    assert c.classify(None, b"original") == "unavailable"
    assert c.classify(b"changed", b"original") == "different"
    assert c.classify(b"original", b"original") == "equal"


def test_historical_failure_is_detected(tmp_path):
    import numpy as np

    p = tmp_path / "constant.npz"
    np.savez(
        p,
        block_us=np.ones((36, 8)),
        partition=np.array(["train"] * 18 + ["val"] * 9 + ["test"] * 9),
    )
    with pytest.raises(ValueError, match="historical failure"):
        c.regression(p)


def test_missing_fixture_in_archive(tmp_path):
    with pytest.raises(ValueError, match="missing"):
        c.legacy_assets(tmp_path, Path("missing-binary"))


def test_test_inventory_cannot_be_truncated():
    with pytest.raises(ValueError, match="selection"):
        c.failed_tests("FAILED tests/test_foo.py::test_fake")
