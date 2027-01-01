"""Check executable copies of historical Python alongside strict new source.

The default full test mode requires the original local AutoSim fixture. Public
CI records that case separately and supplies three published observer files.
"""

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[2]
BASE = "2f56a18e9c3d23584c458ba7703f1c51f4944c38"
OLD_GATE = "a70342356b304c794d38fa11d4522592bc454c1554743638f649179f0d7bca24"
ARCHIVE = "docs/research/quartz_origin139_priced_learning_20261203/audit139.py"
SOURCE = "988ff05ed109ba9e9788dbb020d4f4941316e185c641b1680bef516384c03ec9"
PRIVATE = "tests/test_v13_red_repro.py::test_c01_autosim_08508_failure_detected"
COST = "660034ecadfb944d8a1180995edd0fb45aa8963984d928d881151ec3bdefbc60"
DIST = "quartz-engine-1.3.0-alpha.2-linux-x86_64"
ZIP = "96ce82a26406b72e1eae30f026ec0dd0b4c7549757a3c0c319e131ded2ead540"
OBSERVERS = {
    "gomoku": "1b35c518739533c755c24a41924a21f22a21eaeeeadb34fa4925fc688e578cdf",
    "chess": "e54e21de81ee5abac502d0161ba29accf8c0780dbc83315a7431168f2d025dff",
    "tictactoe": "0bce3b76e83db9871ebc9be50435617da0456ff2f6d50158749983c0a234faa7",
}
DISPATCH = "tests/test_origin174_dispatch.py"
RED = "tests/test_v13_red_repro.py"
DEADLINE = "tests/test_v13_deadline.py"


def observer(key):
    return f"obs_lofgo_no_{key}_plastic_ctm.bin"


def verify(path, pin):
    if not path.is_file() or path.is_symlink():
        raise ValueError(str(path))
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != pin:
        raise ValueError(f"changed {path}")
    return data


def split_match(data):
    if data.count(b";match=") != 1:
        raise ValueError("ambiguous match repair")
    return data.replace(b";match=", b"\n   match=")


# Ruff reindents these multiline literals, observably changing __doc__.
DOCS = {
    "docs/research/quartz_origin152_adaptive_memory_20261204/harness152.py",
    "docs/research/quartz_origin166_coevol_arch_20261208/evidence166.py",
    "docs/research/quartz_origin166_coevol_arch_20261208/qcn_rt166.py",
    "scripts/research/quartz_mutation_harness.py",
}


def quote_docstrings(data):
    """Protect exact string values using compiler byte columns in the staging copy."""
    lines = data.splitlines(keepends=True)
    edits = []
    for node in ast.walk(ast.parse(data)):
        if isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            literal = ast.get_docstring(node, clean=False)
            if literal and "\n" in literal:
                span = node.body[0].value
                edits.append(
                    (
                        span.lineno - 1,
                        span.col_offset,
                        span.end_lineno - 1,
                        span.end_col_offset,
                        ascii(literal).replace(" ", r"\x20").encode(),
                    )
                )
    for i, j, k, m, token in sorted(edits, reverse=True):
        lines[i : k + 1] = [lines[i][:j] + token + lines[k][m:]]
    return b"".join(lines)


def prepare(name, data):
    if name == ARCHIVE:
        if hashlib.sha256(data).hexdigest() != SOURCE:
            raise ValueError("archive changed")
        return split_match(data)
    if name in DOCS:
        return quote_docstrings(data)
    return data


def syntax(data):
    return ast.dump(ast.parse(data))


def compare(name, before, after, legacy):
    if before == after:
        return False
    if not legacy:
        raise ValueError(f"format changed source {name}")
    if syntax(before) != syntax(after):
        raise ValueError(f"semantic change {name}")
    return True


def git(*args):
    return subprocess.check_output(["git", "-C", ROOT, *args]).decode().strip("\x00\n")


def format_tree():
    verify(ROOT / ".github/workflows/tests-gate.yml", OLD_GATE)
    paths = git("ls-files", "-z", "--", "*.py", "*.pyi", ":!docs/legacy/**").split(
        "\x00"
    )
    if ARCHIVE not in paths or len(paths) < 1980:
        raise ValueError("incomplete tree")
    changed = set(
        git("diff", "--no-renames", "--name-only", "-z", BASE, "--").split("\x00")
    )
    with tempfile.TemporaryDirectory() as td:
        staged = Path(td)
        shutil.copyfile(ROOT / "pyproject.toml", staged / "pyproject.toml")
        for name in paths:
            raw = ROOT / name
            if raw.is_symlink() or not raw.resolve().is_relative_to(ROOT):
                raise ValueError(name)
            out = staged / name
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(
                raw.read_bytes() if name in changed else prepare(name, raw.read_bytes())
            )
        for opts in ([], ["--check"]):
            subprocess.run(
                [sys.executable, "-B", "-m", "ruff", "format", "-n", *opts, "."],
                cwd=staged,
                check=True,
            )
        converted = 0
        for name in paths:
            before = (ROOT / name).read_bytes()
            after = (staged / name).read_bytes()
            compile(after, name, "exec", dont_inherit=True)
            converted += compare(name, before, after, name not in changed)
        print(
            json.dumps(
                dict(
                    python=len(paths),
                    changed=len(set(paths) & changed),
                    normalized=converted,
                    base=BASE,
                )
            )
        )


def extract_observers(dest):
    archive = ROOT / "prototype/releases" / (DIST + ".zip")
    verify(archive, ZIP)
    with zipfile.ZipFile(archive) as z:
        for key, pin in OBSERVERS.items():
            path = dest / observer(key)
            with path.open("xb") as f:
                f.write(z.read(f"{DIST}/weights/{key}.bin"))
            verify(path, pin)


class PublicFixtures:
    """Route the public job to exact observer bytes without machine-specific paths."""

    def __init__(self, dest):
        self.dest = dest
        self.omitted = []
        self.mapped = set()

    def pytest_deselected(self, items):
        self.omitted.extend(i.nodeid for i in items)

    def pytest_collection_finish(self, session):
        paths = {
            DISPATCH: ("OBS_CHESS", "chess"),
            RED: ("OBS_TTT", "tictactoe"),
            DEADLINE: ("OBS_TTT", "tictactoe"),
        }
        for item in session.items:
            name = item.nodeid.split("::", 1)[0]
            if name in paths and name not in self.mapped:
                attr, key = paths[name]
                path = self.dest / observer(key)
                verify(path, OBSERVERS[key])
                if not isinstance(getattr(item.module, attr), Path):
                    raise ValueError("fixture interface")
                setattr(item.module, attr, path)
                self.mapped.add(name)
        if self.omitted != [PRIVATE] or self.mapped != set(paths):
            raise ValueError("test partition")


def suite(binary, public=False):
    import pytest

    if Path.cwd() != ROOT or not (ROOT / "venv/bin/python").samefile(sys.executable):
        raise ValueError("run in full checkout using venv/bin/python")
    if git("rev-parse", "--is-shallow-repository") != "false":
        raise ValueError("full git history required")
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise ValueError("release executable missing")
    verify(
        ROOT / DISPATCH,
        "53f45cbeba192003f2e55c29571cb00f43eb47a23c4a598e4e4e6c0854c83e53",
    )
    verify(
        ROOT / RED, "bd9f8438395712e2524c3d7cd505807eda6bbbe0404ac2f9618d296becc96227"
    )
    verify(
        ROOT / DEADLINE,
        "3f1fe2f69f5e8ddb227685a4863f601c8e3c4f9b0a5e298054f4d61ec84de3a0",
    )
    for key in (
        "QUARTZ_PROBE",
        "QUARTZ_LEARNING_PROBE",
        "QUARTZ_V13_BIN",
        "QUARTZ_BIN",
        "QUARTZ174_BIN",
    ):
        os.environ[key] = str(binary.resolve())
    args = ["-p", "no:cacheprovider", "-q", "--tb=short", "tests/"]
    if not public:
        verify(
            Path.home()
            / "quantum/research/quartz_v12_convergence_20261215_run/attempt-1/M01/raw/cost.npz",
            COST,
        )
        return pytest.main(args)
    print("PUBLIC PARTITION, LOCAL EXECUTION REQUIRED FOR", PRIVATE, flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        extract_observers(Path(tmp))
        return pytest.main(
            [*args, "--deselect", PRIVATE], plugins=[PublicFixtures(Path(tmp))]
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["format", "full", "public"])
    p.add_argument("--binary", type=Path, default=ROOT / "target/release/mcts_demo")
    args = p.parse_args()
    if args.mode == "format":
        format_tree()
    else:
        raise SystemExit(suite(args.binary, args.mode == "public"))
