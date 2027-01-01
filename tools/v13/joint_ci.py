"""Audit the 12 prior Linux CI failures on identical format-branch trees.

The executable and private fixtures stay at their original host. No test or
evidence file is rewritten. Temporary checkouts are removed at scope exit.
"""

from collections import Counter
from pathlib import Path
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile

from .dev_replay import DEV, digest, require

ROOT = Path(__file__).resolve().parents[2]
FORMAT = "da2c5216e8851b978be465f23ce7a6a402ecea50"
TREE = "551c3ac29df5e62f200fcb904291a69cbbc8299b"
BUNDLE = "b0eb7e44203394dd16b6da19e887a56c9d5726c9de55890a070b61940c413734"
LOG = "7c79156966f6482e64ae845f0506e3024a618c440bfc3d55fef676b8026e5997"
SELECTION = "bb65e16db35cd6d95fe6477c4a6bafdb7e878c69a427235f1be3b8f272c473d7"
BINARY = "718214d0ec5c37f7ef096e78c397ea3b7a67caaffd39948ffd6887d530ecf6ed"
OBSERVER = "e54e21de81ee5abac502d0161ba29accf8c0780dbc83315a7431168f2d025dff"
AUTOSIM = "660034ecadfb944d8a1180995edd0fb45aa8963984d928d881151ec3bdefbc60"


def verify(path, expected, key):
    require(path.is_file(), key + " missing")
    actual = digest(path)
    require(actual == expected, key + " changed")
    return actual


def failed_tests(log):
    cases = re.findall(r"FAILED (tests/test_\w+\.py::test_\w+)(?: |$)", log)
    require(
        len(set(cases)) == len(cases) == 12
        and hashlib.sha256(("\n".join(cases) + "\n").encode()).hexdigest() == SELECTION,
        "selection",
    )
    return cases


def regression(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        y, part = data["block_us"], data["partition"]
    require(
        y.shape == (36, 8)
        and np.isfinite(y).all()
        and (y > 0).all()
        and Counter(part) == {"train": 18, "val": 9, "test": 9},
        "fixture shape",
    )
    tr, va = y[part == "train"], y[part == "val"]
    # Direct OLS normal equation for seven repeats, no test partition used.
    scale = float((tr[:, 0] @ tr[:, 1:].sum(axis=1)) / (7 * (tr[:, 0] @ tr[:, 0])))
    old, new = [
        float(np.abs(va[:, 1:] - va[:, :1] * factor).mean()) for factor in (1, scale)
    ]
    require(
        abs(scale - 0.8508006456) < 1e-8 and old < 85 and new > 105,
        "historical failure",
    )
    return dict(
        scale=scale, baseline_mae_us=old, trial_mae_us=new, train=18, val=9, test_used=0
    )


def legacy_assets(research, binary):
    obs = (
        research
        / "quartz_origin166_coevol_arch_run_20261208/exp_b_observers166/obs_lofgo_no_chess_plastic_ctm.bin"
    )
    fixture = (
        research / "quartz_v12_convergence_20261215_run/attempt-1/M01/raw/cost.npz"
    )
    info = dict(
        executable=verify(binary, BINARY, "legacy binary"),
        observer=verify(obs, OBSERVER, "chess observer"),
        autosim=verify(fixture, AUTOSIM, "historical costs"),
    )
    require(os.access(binary, os.X_OK), "binary permission")
    return dict(**info, rejection=regression(fixture))


def git(folder, *args):
    return subprocess.check_output(
        ["git", "-C", folder, *args], stderr=subprocess.PIPE, text=True, timeout=120
    ).strip()


def has_commit(folder, sha):
    return (
        subprocess.run(
            ["git", "-C", folder, "cat-file", "-e", sha + "^{commit}"],
            capture_output=True,
        ).returncode
        == 0
    )


def classify(data, original):
    if data is None:
        return "unavailable"
    return "equal" if data == original else "different"


def history(folder):
    def load(relative):
        return json.loads((folder / relative).read_text())

    require(
        git(folder, "rev-parse", "HEAD") == FORMAT
        and git(folder, "rev-parse", "HEAD^{tree}") == TREE,
        "format ref",
    )
    receipt = load("docs/idea_foundry/IMPORT_RECEIPT.json")
    for item in receipt["archives"]:
        verify(folder / item["path"], item["sha256"], "archive")
    anchor = receipt["applied_commit"]["commit"]
    found = has_commit(folder, anchor)
    if found:
        require(
            git(folder, "rev-parse", anchor + "^{tree}")
            == receipt["applied_commit"]["tree"],
            "payload tree",
        )
    payloads = (
        (folder / receipt["baseline_verification"]["payload_manifest"])
        .read_text()
        .splitlines()
    )
    statuses = Counter()
    with zipfile.ZipFile(folder / "quartz_idea_foundry_skeleton.zip") as z:
        require(
            len(payloads) == len(set(payloads)) == 21
            and sorted(payloads)
            == sorted(n for n in z.namelist() if not n.endswith("/")),
            "payload membership",
        )
        for rel in payloads:
            raw = (
                subprocess.check_output(
                    ["git", "-C", folder, "show", anchor + ":" + rel]
                )
                if found
                else None
            )
            statuses[classify(raw, z.read(rel))] += 1
    receipt_heads = set()
    for path in (folder / "docs/idea_foundry/receipts").glob("*.receipt.json"):
        j = load(path)
        for z in [j, *j["runs"]]:
            if z.get("git_head"):
                receipt_heads.add(z["git_head"])
    require(bool(receipt_heads), "receipt audit")
    shallow = git(folder, "rev-parse", "--is-shallow-repository") == "true"
    accessible = sum(has_commit(folder, h) for h in receipt_heads)
    return dict(
        depth_one=shallow,
        anchor=anchor,
        reachable=found,
        archive_counts=dict(statuses),
        receipt_commits=sorted(receipt_heads),
        resolved=accessible,
    )


def run_cases(folder, selected, env, dest, tag, expected):
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "pytest",
            "-q",
            "--tb=short",
            "-p",
            "no:cacheprovider",
            *selected,
        ],
        cwd=folder,
        env=dict(env, PYTHONPATH=str(folder)),
        timeout=180,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    log = dest / (tag + ".log")
    log.write_text(proc.stdout)
    require(
        proc.returncode == (1 if expected else 0)
        and f"{len(selected)} {'failed' if expected else 'passed'}" in proc.stdout
        and all(x in proc.stdout for x in expected),
        "unexpected " + tag + " result",
    )
    return dict(cases=selected, log=digest(log), exit_code=proc.returncode)


def run(dest, bundle, original, binary, tmp):
    require(not (dest / "CI.json").exists(), "receipt already present")
    verify(bundle, BUNDLE, "format bundle")
    verify(original, LOG, "previous log")
    cases = failed_tests(original.read_text())
    require("fetch-depth: 1" in original.read_text(), "checkout depth")
    assets = legacy_assets(Path.home() / "quantum/research", binary)
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        QUARTZ174_BIN=str(binary),
        PYTHONDONTWRITEBYTECODE="1",
    )
    env.pop("QUARTZ_TEST_TARGET_MODE", None)
    with tempfile.TemporaryDirectory(prefix="legacy-", dir=tmp) as td:
        full = Path(td) / "full"
        shallow = Path(td) / "shallow"
        git(ROOT, "clone", "--quiet", "--shared", "--no-checkout", str(ROOT), str(full))
        ref = "refs/heads/research/quartz-v1.3-format-check-20270101"
        git(
            full,
            "fetch",
            "--no-auto-maintenance",
            "--quiet",
            str(bundle),
            ref + ":refs/heads/formatted",
        )
        git(full, "checkout", "--quiet", "formatted")
        git(
            full,
            "clone",
            "--quiet",
            "--depth=1",
            "--single-branch",
            "--no-tags",
            "--branch",
            "formatted",
            full.as_uri(),
            str(shallow),
        )
        h1, h2 = history(shallow), history(full)
        workflow = ".github/workflows/tests-gate.yml"
        workflow_pin = (
            "a70342356b304c794d38fa11d4522592bc454c1554743638f649179f0d7bca24"
        )
        for checkout in (ROOT, full, shallow):
            verify(checkout / workflow, workflow_pin, "historical workflow")
        require(
            h1["depth_one"]
            and not h2["depth_one"]
            and h1["archive_counts"] == {"unavailable": 21}
            and h2["archive_counts"] == {"equal": 21}
            and not h1["resolved"]
            and h2["resolved"] == len(h2["receipt_commits"]),
            "history isolation",
        )
        neg = run_cases(
            shallow,
            [cases[0], cases[2]],
            env,
            dest,
            "depth-one",
            [
                "cannot be resolved in repository history",
                "applied commit payload differs from ZIP: APPLY_TO_REPO.md",
            ],
        )
        require(not (full / "venv").exists(), "preexisting environment")
        (full / "venv").symlink_to(
            Path(sys.executable).parents[1], target_is_directory=True
        )
        require(
            (full / "venv/bin/python").samefile(sys.executable), "python interpreter"
        )
        pos = run_cases(full, cases, env, dest, "full-history", [])
        require(
            git(full, "status", "--porcelain")
            == git(shallow, "status", "--porcelain")
            == "",
            "tracked edits",
        )
    report = dict(
        **DEV,
        source=digest(Path(__file__)),
        global_release=False,
        workflow_unchanged=True,
        workflow=workflow_pin,
        tree=TREE,
        commit=FORMAT,
        bundle=BUNDLE,
        original_log=LOG,
        previous_failures=len(cases),
        assets=assets,
        shallow=h1,
        complete=h2,
        negative=neg,
        verified=pos,
    )
    (dest / "CI.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(h1, h2, assets["rejection"], len(cases), "passed")


if __name__ == "__main__":
    run(*(Path(x).absolute() for x in sys.argv[1:]))
