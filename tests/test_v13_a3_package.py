import json
import shutil
import subprocess
import sys
from zipfile import ZipFile
import pytest
from tools.v13 import a3_package as pkg


def test_manifest(tmp_path):
    meta = pkg.verify(pkg.ZIP)
    assert meta["version"] == "1.3.0-alpha.3"
    assert set(meta["models"]) == {"OO", "CC", "PR", "TR"}
    assert len(set(meta["models"].values())) == 4
    assert len(meta["observers"]) == 7
    f = tmp_path / pkg.ZIP.name
    shutil.copyfile(pkg.ZIP, f)
    with ZipFile(f, "a") as z:
        z.writestr("../unknown", "forbidden")
    with pytest.raises(ValueError):
        pkg.verify(f)


@pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("unzip") is None, reason="Linux ZIP"
)
def test_cpu(tmp_path):
    subprocess.run(["unzip", "-q", pkg.ZIP, "-d", tmp_path], check=True)
    root = tmp_path / pkg.NAME
    rows = json.loads((pkg.REPORT / "rows.json").read_text())
    for game in ("othello6", "othello8", "gravity_connect4"):
        panel = [r for r in rows if r["strict"] and r["lane"] == game]
        cmd = [
            sys.executable,
            "-B",
            "-S",
            "-m",
            "tools.v13.a3_runtime",
            "--game",
            game,
            "--stream",
            "--exact-endgame",
        ]
        out = subprocess.run(
            cmd,
            input="".join(json.dumps(r["moves"]) + "\n" for r in panel),
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        )
        for r, line in zip(panel, out.stdout.splitlines(), strict=True):
            y = json.loads(line)
            assert y["exact"]["values"] == r["bounds"]
            values = {i: v for i, v, w in r["bounds"]}
            assert values[y["action"]] == max(values.values())
            assert (
                y["exact"]["delta"]
                == values[y["action"]] - values[y["response"]["chosen_idx"]]
            )


def test_exact_first_skips_reader(tmp_path):
    if sys.platform != "linux" or shutil.which("unzip") is None:
        pytest.skip("Linux ZIP")
    subprocess.run(["unzip", "-q", pkg.ZIP, "-d", tmp_path], check=True)
    root = tmp_path / pkg.NAME
    for k in ("othello6", "othello8", "gravity_connect4", "hex5"):
        items = [
            r
            for r in json.loads((pkg.REPORT / "rows.json").read_text())
            if "exact_nodes" in r and r["lane"] == k
        ]
        assert items
        cmd = [
            sys.executable,
            "-B",
            "-S",
            "-m",
            "tools.v13.a3_runtime",
            "--game",
            k,
            "--stream",
            "--model",
            "TR",
            "--exact-first",
        ]
        o = subprocess.run(
            cmd,
            input="".join(json.dumps(r["moves"]) + "\n" for r in items),
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        )
        for r, line in zip(items, o.stdout.splitlines(), strict=True):
            z = json.loads(line)
            assert z["exact"]["values"] == r["bounds"]
            assert z["response"] is None and z["model"] is None
            assert z["action"] == min(
                i for i, v, w in r["bounds"] if v == max(b[1] for b in r["bounds"])
            )
