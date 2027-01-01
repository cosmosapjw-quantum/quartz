#!/usr/bin/env python3
"""Run unchanged historical theory controls in an explicit temporary layout."""

import argparse, hashlib, json, shutil, subprocess, sys, tempfile, time
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--evidence-root", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    evidence = args.evidence_root.resolve()
    out = args.out_dir.resolve()
    assert (evidence / "PACKAGE_MANIFEST.json").is_file()
    out.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve().parent
    names = (
        "verify_theory157.py",
        "theory157_independent_checks.py",
        "theory_attachment_review.md",
    )
    identities = {name: digest(source / name) for name in names}
    w0 = time.perf_counter_ns()
    with tempfile.TemporaryDirectory(prefix="quartz157_theory_replay_") as temp:
        root = Path(temp)
        main_dir = root / "main"
        main_dir.mkdir()
        (root / "evidence").mkdir()
        (root / "evidence/frg_quartz_focus_20261205").symlink_to(
            evidence, target_is_directory=True
        )
        for name in names:
            shutil.copyfile(source / name, main_dir / name)
            assert digest(main_dir / name) == identities[name]
        (main_dir / "theory157_agent").mkdir()
        shutil.copyfile(
            source / "theory_attachment_review.md",
            main_dir / "theory157_agent/theory_attachment_review.md",
        )
        for script in names[:2]:
            with (
                (out / (script + ".stdout.log")).open("xb") as stdout,
                (out / (script + ".stderr.log")).open("xb") as stderr,
            ):
                result = subprocess.run(
                    [sys.executable, str(main_dir / script)],
                    stdout=stdout,
                    stderr=stderr,
                )
            assert result.returncode == 0, (script, result.returncode)
        for name in (
            "theory157_checks_results.json",
            "theory157_independent_checks_results.json",
        ):
            shutil.copyfile(main_dir / name, out / name)
    receipt = {
        "schema": "origin157_portable_theory_reproduction/v1",
        "status": "completed",
        "source_sha256": digest(__file__),
        "unchanged_control_sources": identities,
        "attachment_manifest_sha256": digest(evidence / "PACKAGE_MANIFEST.json"),
        "runtime_interpreter": sys.executable,
        "wall_ns": time.perf_counter_ns() - w0,
        "scope": "unchanged proof controls only; no new training/game/evidence credit",
        "outputs": {x.name: digest(x) for x in out.iterdir() if x.is_file()},
    }
    (out / "RECEIPT157.json").write_text(
        json.dumps(receipt, sort_keys=True, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                "status": receipt["status"],
                "unchanged_sources": identities,
                "output": str(out),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
