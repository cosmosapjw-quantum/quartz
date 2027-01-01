"""alpha.4 deployment checks. No GPU or torch needed."""

from collections import defaultdict
from contextlib import nullcontext
from io import StringIO
import json
import shutil
import subprocess
import sys
from zipfile import ZipFile

import pytest
from tools.v13 import a4_package as pkg, a4_runtime as runtime


def test_archive_identity(tmp_path):
    meta = pkg.verify(pkg.ZIP)
    assert meta["version"] == "1.3.0-alpha.4"
    assert meta["inherited_base_commit"] == pkg.SRC
    assert meta["runtime_sha256"] == pkg.digest(pkg.BASE / "tools/v13/a4_runtime.py")
    assert meta["seed"] == 4109201 and len(set(meta["models"].values())) == 4
    assert len(meta["observers"]) == 7
    for name in ("a3_runtime", "a3_worker", "a4_runtime", "a4_cost", "a4_fault"):
        assert f"tools/v13/{name}.py" in meta["files"]
    copy = tmp_path / "dirty.zip"
    shutil.copyfile(pkg.ZIP, copy)
    with ZipFile(copy, "a") as out:
        out.writestr("../extra", "unknown")
    with pytest.raises(ValueError, match="unexpected entry"):
        pkg.verify(copy)


@pytest.fixture(scope="module")
def install(tmp_path_factory):
    if sys.platform != "linux" or not shutil.which("unzip"):
        pytest.skip("Linux archive")
    root = tmp_path_factory.mktemp("quartz4")
    subprocess.run(["unzip", "-q", pkg.ZIP, "-d", root], check=True)
    return root / pkg.NAME


def cli(root, lane, histories, *options):
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-S",
            "-m",
            "tools.v13.a4_runtime",
            "--game",
            lane,
            "--stream",
            *options,
        ],
        input="".join(json.dumps(m) + "\n" for m in histories),
        text=True,
        capture_output=True,
        check=True,
        timeout=45,
        cwd=root,
    )
    rows = list(map(json.loads, result.stdout.splitlines()))
    assert len(rows) == len(histories)
    return rows


def test_cpu_and_post_search(install):
    (r,) = cli(install, "gomoku7", [[0, 7, 1, 8, 2, 16]])
    assert r["action"] == 3 and r["response"]["gq4"]["skipped"]
    x = next(
        r for r in json.loads((pkg.REPORT / "rows.json").read_text()) if r["strict"]
    )
    (y,) = cli(install, x["lane"], [x["moves"]], "--exact-endgame")
    values = {a: m for a, m, _ in x["bounds"]}
    assert values[y["action"]] == max(values.values())
    assert (
        y["exact"]["delta"] == values[y["action"]] - values[y["response"]["chosen_idx"]]
    )


def test_all_strict_cold_and_hot_without_torch(install):
    panel = defaultdict(list)
    for row in json.loads((pkg.REPORT / "rows.json").read_text()):
        if row["strict"]:
            panel[row["lane"]].append(row)
    assert sum(map(len, panel.values())) == 116
    for lane, items in panel.items():
        histories = [r["moves"] for r in items for _ in range(2)]
        results = cli(
            install, lane, histories, "--model", "TR", "--exact-first", "--guard"
        )
        for row, a, b in zip(items, results[::2], results[1::2], strict=True):
            assert not a["exact"]["cache_hit"] and b["exact"]["cache_hit"]
            assert a["exact"]["nodes"] == b["exact"]["source_nodes"] > 0
            assert b["exact"]["nodes"] == 0
            for result in (a, b):
                assert result["response"] is result["model"] is None
                assert sorted(result["exact"]["values"]) == sorted(row["bounds"])
                top = max(v for _, v, _ in row["bounds"])
                assert result["action"] == min(
                    i for i, v, _ in row["bounds"] if v == top
                )


def test_recover_invalid_stream(install):
    x = next(
        r for r in json.loads((pkg.REPORT / "rows.json").read_text()) if r["strict"]
    )
    bad = x["moves"][:]
    bad[1] = bad[0]
    a, b, c = cli(install, x["lane"], [bad, x["moves"], x["moves"]], "--exact-first")
    assert "error" in a and b["exact"]["cache_hit"] is False and c["exact"]["cache_hit"]


def test_guard_reconnect_after_emitting(monkeypatch):
    log = []
    wire = StringIO()

    class Service:
        def send(self, q):
            assert q == dict(cmd="configure_prod", clear_cache=True)
            return {"response": {"configured": True}}

    class Probe:
        def read(self, k, h):
            assert (k, h) == ("hex5", [])
            return {3: "legal"}

    def connect(st, *args):
        log.append("start")

        def close():
            assert len(wire.getvalue().splitlines()) == log.count("start")
            log.append("retired")

        st.callback(close)
        return Service()

    def guarded(srv, q, legal, **kw):
        assert kw["expected_evaluator"] == "sha" and kw["started_ns"] > 0
        assert q["game"] == "hex5" and legal == {3: "legal"}
        return dict(
            fallback=True, restart=True, reason="transport", response=None, action=3
        )

    monkeypatch.setattr(runtime, "connect", connect)
    monkeypatch.setattr(runtime, "check_file", lambda *a: ("file", "sha"))
    monkeypatch.setattr(runtime, "LegalProbe", lambda path: nullcontext(Probe()))
    monkeypatch.setattr(runtime, "guarded", guarded)
    monkeypatch.setattr(sys, "stdin", StringIO("[]\n[]\n"))
    monkeypatch.setattr(sys, "stdout", wire)
    monkeypatch.setattr(
        sys, "argv", ["run", "--stream", "--model", "TR", "--guard", "--game", "hex5"]
    )
    runtime.main()
    assert log == ["start", "retired", "start", "retired"]
    assert all(json.loads(s)["model"] is None for s in wire.getvalue().splitlines())


@pytest.mark.parametrize(
    "args", [["--guard"], ["--model", "TR", "--guard", "--exact-endgame"]]
)
def test_guard_contract(monkeypatch, args):
    monkeypatch.setattr(sys, "argv", ["run", *args])
    with pytest.raises(SystemExit) as ex:
        runtime.main()
    assert ex.value.code == 2
