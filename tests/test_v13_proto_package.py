import pytest
from tools.v13 import proto_package as p
import zipfile


def test_package(tmp_path):
    p.verify(p.ZIP)
    bad = tmp_path / "wrong.zip"
    with zipfile.ZipFile(bad, "w") as f:
        f.writestr("../bin", "bad")
    with pytest.raises(ValueError):
        p.verify(bad)


def test_corrupt(tmp_path):
    copy = tmp_path / "bad.zip"
    with zipfile.ZipFile(p.ZIP) as src, zipfile.ZipFile(copy, "w") as out:
        for info in src.infolist():
            s = src.read(info)
            out.writestr(info, s + b"!" if info.filename.endswith("proto_gate") else s)
    with pytest.raises(ValueError):
        p.verify(copy)
