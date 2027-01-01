import zipfile
import pytest
from tools.v13 import alpha_package as p


def test_reject_archive(tmp_path):
    path = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(p.NAME + "/../bad", "invalid")
    with pytest.raises(ValueError):
        p.verify(path)


def test_engine():
    data = p.verify(p.ZIP)
    assert data["version"] == "1.3.0-alpha.2" and len(data["models"]) == 3
    assert len(data["observers"]) == 7
    assert data["files"]["bin/mcts_demo"] == p.NATIVE
