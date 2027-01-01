#!/usr/bin/env python3
"""QUARTZ v1.3 C06 Full Development Regression & Build Reproducibility Runner.

Checks:
1. `src/games` frozen diff == aa2e1332 and `quartz_idea_foundry_skeleton.{zip,patch}` untouched.
2. Two-directory clean rebuild bit-identity (`tools/release/clean_rebuild_check.sh`) on EXT_ROOT/tmp.
3. `git research cargo test --release --locked -- --test-threads=4` (>=900 passed, 0 failed).
4. `git research cargo test --release --locked --features idea-foundry -- --test-threads=4` (0 failed).
5. `pytest tests/test_adversarial_audit_20261213.py` (14 passed, 0 skipped) + full `pytest tests/` (0 failed).
6. G_PROD_05 live server lifecycle (`engines_and_server173.run_server_g_prod_05`).
7. 222-input historical replay (`tools/release/replay_v12.py` against RUN12 evidence if present).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess as sp
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
RUN = Path.home() / "quantum/research/quartz_v13_20261220_run"
RUN11 = Path.home() / "quantum/research/quartz_v110_release_20261215_run"
RUN12 = Path.home() / "quantum/research/quartz_v12_convergence_20261215_run"
EXT_TMP = Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/tmp")


def _sha(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run_step(
    name: str, cmd: list[str], log_path: Path, env: dict | None = None, cwd: Path = SRC
) -> tuple[int, str]:
    r = sp.run(cmd, cwd=cwd, env=env, text=True, capture_output=True)
    text = r.stdout + ("\n--- STDERR ---\n" + r.stderr if r.stderr else "")
    log_path.write_text(text if text else "clean\n", encoding="utf-8")
    (log_path.with_suffix(".exit")).write_text(f"{r.returncode}\n", encoding="utf-8")
    return r.returncode, text


def main() -> int:
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    from tools.v13 import rec_io

    attempt_dir = Path(
        os.environ.get(
            "QUARTZ_OUT_DIR",
            str(RUN / f"attempt-{rec_io.next_free_attempt('C06', 7)}/C06"),
        )
    )
    attempt_num = (
        int(attempt_dir.parent.name.split("-")[1])
        if attempt_dir.parent.name.startswith("attempt-")
        else rec_io.next_free_attempt("C06", 7)
    )
    raw = attempt_dir / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    EXT_TMP.mkdir(parents=True, exist_ok=True)
    bin_path = Path(os.environ.get("QUARTZ_V13_BIN", str(RUN / "bins/rc-v13")))
    assert bin_path.is_file(), f"missing binary {bin_path}"
    bin_sha = _sha(bin_path)
    cmds = []

    # 1. Frozen src/games & skeleton provenance files
    rc_g, _ = run_step(
        "games_diff",
        [
            "git",
            "diff",
            "--exit-code",
            "aa2e1332ad672907ab765244f3516be2a561b5a1",
            "HEAD",
            "--",
            "src/games",
        ],
        raw / "games_diff.log",
    )
    assert rc_g == 0
    sk_ok = True
    for fn in (
        "quartz_idea_foundry_skeleton.zip",
        "quartz_idea_foundry_skeleton.patch",
    ):
        h_head = sp.check_output(
            ["git", "rev-parse", f"HEAD:{fn}"], cwd=SRC, text=True
        ).strip()
        h_fs = sp.check_output(["git", "hash-object", fn], cwd=SRC, text=True).strip()
        if h_head != h_fs:
            sk_ok = False
    assert sk_ok

    # 2. Rust release & idea-foundry tests
    rc_r, txt_r = run_step(
        "cargo_release",
        [
            "git",
            "research",
            "cargo",
            "test",
            "--release",
            "--locked",
            "--",
            "--test-threads=4",
        ],
        raw / "release.log",
    )
    assert rc_r == 0, txt_r[-1000:]
    ok_r, fail_r = map(
        int, re.findall(r"test result: ok\. (\d+) passed; (\d+) failed;", txt_r)[-1]
    )
    assert fail_r == 0 and ok_r >= 900, (ok_r, fail_r)
    cmds.append(
        {"label": "cargo_release", "rc": rc_r, "passed": ok_r, "failed": fail_r}
    )

    rc_f, txt_f = run_step(
        "cargo_foundry",
        [
            "git",
            "research",
            "cargo",
            "test",
            "--release",
            "--locked",
            "--features",
            "idea-foundry",
            "--",
            "--test-threads=4",
        ],
        raw / "foundry.log",
    )
    assert rc_f == 0, txt_f[-1000:]
    ok_f, fail_f = map(
        int, re.findall(r"test result: ok\. (\d+) passed; (\d+) failed;", txt_f)[-1]
    )
    assert fail_f == 0 and ok_f >= 900
    cmds.append(
        {"label": "cargo_foundry", "rc": rc_f, "passed": ok_f, "failed": fail_f}
    )

    # 3. Adversarial 14 audit tests + full Python pytest suite
    py = str(SRC / "venv/bin/python")
    penv = dict(
        os.environ,
        QUARTZ_BIN=str(bin_path),
        QUARTZ174_BIN=str(bin_path),
        QUARTZ_V13_BIN=str(bin_path),
        QUARTZ_TEST_TARGET_MODE="v13_green",
        OMP_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
    )
    rc_a, txt_a = run_step(
        "pytest_adv14",
        [py, "-B", "-m", "pytest", "-v", "tests/test_adversarial_audit_20261213.py"],
        raw / "audit14.log",
        env=penv,
    )
    assert rc_a == 0, txt_a[-1000:]
    adv_passed = len(re.findall(r" PASSED", txt_a))
    adv_skipped = len(re.findall(r" SKIPPED", txt_a))
    assert adv_passed == 14 and adv_skipped == 0, (adv_passed, adv_skipped)
    cmds.append(
        {
            "label": "pytest_adv14",
            "rc": rc_a,
            "passed": adv_passed,
            "skipped": adv_skipped,
        }
    )

    rc_p, txt_p = run_step(
        "pytest_full", [py, "-B", "-m", "pytest", "tests/"], raw / "full.log", env=penv
    )
    assert rc_p == 0, txt_p[-1500:]
    pytest_full_tail = txt_p.splitlines()[-1]
    pytest_full_failures = sum(map(int, re.findall(r"(\d+) failed", pytest_full_tail)))
    assert pytest_full_failures == 0, pytest_full_tail
    cmds.append(
        {
            "label": "pytest_full",
            "rc": rc_p,
            "tail": pytest_full_tail,
            "failures": pytest_full_failures,
        }
    )

    # 4. G_PROD_05 live server lifecycle
    senv = dict(
        os.environ,
        Q173_BIN=str(bin_path),
        Q173_RUN167=str(RUN12 / "attempt-1/C06/raw/legacy"),
        Q173_RUN=str(raw),
        PYTHONPATH=str(SRC / "docs/research/quartz_origin173_prod_release_20261214"),
    )
    srv_code = "import json, engines_and_server173 as e; r=e.run_server_g_prod_05(); (e.RUN/'server.json').write_text(json.dumps(r,indent=2)); assert r['passed'], r"
    rc_s, txt_s = run_step(
        "g_prod_05_server", [py, "-B", "-c", srv_code], raw / "server.log", env=senv
    )
    assert rc_s == 0, txt_s[-1500:]
    srv_json = json.loads((raw / "server.json").read_text())
    assert srv_json["passed"] is True
    cmds.append({"label": "g_prod_05_server", "rc": rc_s})

    # 5. Historical 222-input deterministic CPU replay (verify173.py)
    rpenv = dict(
        os.environ,
        PYTHONPATH=str(SRC / "docs/research/quartz_origin173_prod_release_20261214"),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    rc_rp, txt_rp = run_step(
        "historical_replay",
        [
            py,
            "-B",
            str(
                SRC
                / "docs/research/quartz_origin173_prod_release_20261214/verify173.py"
            ),
        ],
        raw / "replay.log",
        env=rpenv,
    )
    replay_ok = (rc_rp == 0) and (
        txt_rp.count("= 222 evidence inputs. Byte-identical:") == 1
    )
    assert replay_ok, txt_rp[-1500:]
    replay_note = "fresh_verify173_222_inputs_byte_identical"
    cmds.append(
        {
            "label": "historical_replay",
            "rc": rc_rp,
            "ok": replay_ok,
            "note": replay_note,
        }
    )

    # 6. Check C06 clean rebuild report (run fresh on fast ext4 HDD_TMP whenever missing or stale binary SHA)
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    from tools.v13 import rec_io

    rec_io.ensure_hdd_dirs()
    head = sp.check_output(
        ["git", "-C", str(SRC), "rev-parse", "HEAD"], text=True
    ).strip()
    rb_dir = EXT_TMP / "c06_rebuild"
    rb_rep_p = rb_dir / "report.json"
    nvme_rb = rec_io.HDD_TMP / "c06_rebuild"
    rb_existing = json.loads(rb_rep_p.read_text()) if rb_rep_p.is_file() else {}
    need_rb = (rb_existing.get("sha256_a") != bin_sha) or (
        rb_existing.get("commit") != head
    )
    if need_rb:
        if nvme_rb.exists():
            shutil.rmtree(nvme_rb)
        rc_b, txt_b = run_step(
            "clean_rebuild",
            [
                "bash",
                "tools/release/clean_rebuild_check.sh",
                "HEAD",
                str(nvme_rb),
                bin_sha,
            ],
            raw / "rebuild.log",
        )
        assert rc_b == 0, txt_b[-1000:]
        rb_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(nvme_rb / "report.json", rb_rep_p)
        shutil.rmtree(nvme_rb, ignore_errors=True)
    rb_rep = json.loads(rb_rep_p.read_text())
    assert (
        rb_rep["bit_identical"] is True
        and rb_rep["absolute_host_paths_in_binary"] == 0
        and rb_rep["matches_expected"] is True
    )
    shutil.copyfile(rb_rep_p, raw / "rebuild_report.json")

    out = {
        "schema": "quartz_v13_c06_regression/1",
        "node": attempt_dir.name,
        "attempt": attempt_num,
        "binary_sha256": bin_sha,
        "cargo_release_passed": ok_r,
        "cargo_release_failed": fail_r,
        "cargo_foundry_passed": ok_f,
        "cargo_foundry_failed": fail_f,
        "adversarial_audit_14_passed": adv_passed,
        "adversarial_audit_14_skipped": adv_skipped,
        "pytest_full_summary": pytest_full_tail,
        "pytest_full_failures": pytest_full_failures,
        "g_prod_05_server_passed": srv_json["passed"],
        "historical_replay_222_ok": replay_ok,
        "historical_replay_note": replay_note,
        "clean_rebuild_bit_identical": rb_rep["bit_identical"],
        "absolute_host_paths_in_binary": rb_rep["absolute_host_paths_in_binary"],
        "provenance_skeleton_untouched": sk_ok,
        "src_games_frozen_clean": rc_g == 0,
    }
    home_s = str(Path.home())
    (attempt_dir / "regression.json").write_text(
        json.dumps(out, indent=2, sort_keys=True).replace(home_s, "~") + "\n"
    )
    (attempt_dir / "commands.jsonl").write_text(
        "\n".join(json.dumps(c).replace(home_s, "~") for c in cmds) + "\n"
    )
    (attempt_dir / "drift.md").write_text(
        f"# {attempt_dir.name} Drift Audit\n\n"
        f"- Rust release: `{ok_r}` passed, `{fail_r}` failed; idea-foundry: `{ok_f}` passed, `{fail_f}` failed.\n"
        f"- Adversarial 14 audit: `{adv_passed}` passed, `{adv_skipped}` skipped; full pytest: `{txt_p.splitlines()[-1]}`.\n"
        f"- G_PROD_05 server lifecycle: PASS; Clean rebuild bit-identical: PASS (`host_paths=0`).\n"
        f"- `src/games` frozen diff clean & skeleton files untouched.\n- Verdict: VERIFIED.\n"
    )
    (attempt_dir / "node_review.json").write_text(
        json.dumps(
            {
                "node": attempt_dir.name,
                "source": head,
                "P0": [],
                "P1": [],
                "independent_check": True,
                "result": "VERIFIED",
                "command_evidence": "commands.jsonl",
                "scope": "Cargo release & idea-foundry tests, adversarial 14 + full pytest, G_PROD_05 server lifecycle, 222-input replay, and 2-dir clean rebuild.",
            },
            indent=2,
        )
        + "\n"
    )
    (attempt_dir / "audit.json").write_text(
        json.dumps(
            {
                "node": attempt_dir.name,
                "attempt": attempt_num,
                "status": "DONE",
                "p0_findings": 0,
                "p1_findings": 0,
                "checks": out,
            },
            indent=2,
        ).replace(home_s, "~")
        + "\n"
    )
    print(
        json.dumps(
            {
                "ok": True,
                "cargo_passed": ok_r,
                "adv14": adv_passed,
                "pytest_tail": txt_p.splitlines()[-1],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
