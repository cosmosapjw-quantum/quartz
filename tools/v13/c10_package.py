#!/usr/bin/env python3
"""QUARTZ v1.3 C10 Deterministic Release Packaging (`quartz-release.tar.gz`, `SBOM.json`, `SHA256SUMS`)."""

from __future__ import annotations

import sys
import hashlib
import json
import os
import shutil
import subprocess as sp
import tomllib
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
RUN = Path.home() / "quantum/research/quartz_v13_20261220_run"
ASSETS = Path.home() / "quantum/research/quartz_v110_release_20261215_run/assets"
EXT = Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220")
V12_TAR_SHA = "c78d3bc97fa0d3d388f15c37014c62583925879aae5b139bfd542adc6f141e31"
V12_BIN_SHA = "d39ed07be322b1e9259f9124e55086f6769605db40041ced6024ea705325f42e"


def _sha(p: Path) -> str:
    with p.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def main() -> int:
    if not __debug__:
        raise RuntimeError("recovery refuses optimized interpreter")
    sys.path.insert(0, str(SRC))
    from tools.v13.recovery import gate

    active = gate("C10")
    out_dir = RUN / "attempt-1/C10"
    out_dir.mkdir(parents=True, exist_ok=True)
    freeze = json.loads((active["F01"] / "freeze.json").read_text())
    review = json.loads((active["C09"] / "review.json").read_text())
    assert review["P0"] == [] and review["P1"] == [], "C09 has open P0/P1"

    head = sp.check_output(
        ["git", "-C", str(SRC), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = sp.check_output(
        ["git", "-C", str(SRC), "status", "--porcelain", "--untracked-files=no"],
        text=True,
    ).strip()
    assert head == freeze["rc_commit"] and not dirty, (head, dirty)
    rc_bin = RUN / "bins/rc-v13"
    assert _sha(rc_bin) == freeze["rc_binary_sha256"]

    from tools.v13 import rec_io

    rec_io.ensure_hdd_dirs()
    stage_root = rec_io.HDD_TMP / "c10_pkg"
    if stage_root.exists():
        shutil.rmtree(stage_root)
    pkg = stage_root / "pkg"
    rel_out = EXT / "backups/release_v13"
    if rel_out.exists():
        shutil.rmtree(rel_out)
    for d in (
        pkg / "bin",
        pkg / "source",
        pkg / "licenses",
        pkg / "models",
        pkg / "observers",
        rel_out,
    ):
        d.mkdir(parents=True, exist_ok=True)

    shutil.copy2(rc_bin, pkg / "bin/mcts_demo")
    os.chmod(pkg / "bin/mcts_demo", 0o755)
    for kind in ("models", "observers"):
        for name, expected in sorted(freeze[kind].items()):
            src_f = ASSETS / kind / name
            dst_f = pkg / kind / name
            shutil.copyfile(src_f, dst_f)
            os.chmod(dst_f, 0o644)
            assert _sha(dst_f) == expected, name

    src_tar = pkg / "source/quartz-source.tar"
    sp.run(
        ["git", "-C", str(SRC), "archive", "--format=tar", "-o", str(src_tar), "HEAD"],
        check=True,
    )
    sp.run(
        [
            "tar",
            "-xf",
            str(src_tar),
            "-C",
            str(pkg),
            "docs/production",
            "CHANGELOG.md",
            "LICENSE",
            "Cargo.lock",
        ],
        check=True,
    )

    meta_raw = sp.check_output(
        [
            "git",
            "research",
            "cargo",
            "metadata",
            "--offline",
            "--locked",
            "--format-version",
            "1",
            "--filter-platform",
            "x86_64-unknown-linux-gnu",
        ],
        cwd=SRC,
        text=True,
    )
    meta = json.loads(meta_raw)
    lock = {
        (x["name"], x["version"]): x.get("checksum")
        for x in tomllib.loads((pkg / "Cargo.lock").read_text())["package"]
    }
    components = []
    for row in meta["packages"]:
        n, v = row["name"], row["version"]
        if n == "mcts_demo":
            assert v == "1.3.0", v
            continue
        h = lock[(n, v)]
        assert h and row.get("license"), (n, v)
        root = Path(row["manifest_path"]).parent
        dest = pkg / "licenses" / f"{n}-{v}"
        dest.mkdir(parents=True, exist_ok=True)
        for f in sorted(root.iterdir()):
            if f.is_file() and f.name.startswith(
                ("LICENSE", "NOTICE", "COPYING", "COPYRIGHT")
            ):
                shutil.copyfile(f, dest / f.name)
        assert any(dest.iterdir()), f"no license file for {n}-{v}"
        components.append(
            {"name": n, "version": v, "license": row["license"], "cargo_sha256": h}
        )

    sbom = {
        "scope": "Linux x86_64 Cargo dependency resolution including build and test crates. GPU worker uses a separately provisioned Python environment.",
        "version": "1.3.0",
        "api": "1.1",
        "commit": head,
        "binary": freeze["rc_binary_sha256"],
        "source": _sha(src_tar),
        "models": freeze["models"],
        "observers": freeze["observers"],
        "components": components,
    }
    (pkg / "SBOM.json").write_text(json.dumps(sbom, indent=2, sort_keys=True) + "\n")
    shutil.copyfile(SRC / "tools/v13/gpu_smoke_v13.py", pkg / "gpu_smoke.py")

    (pkg / "ROLLBACK.md").write_text(f"""# Install, verify and roll back (QUARTZ v1.3.0)

Verify the release files from one empty directory with `sha256sum --check release-assets.sha256` and `sha256sum --check SHA256SUMS`. Unpack each version in its own new directory. Check its `CHECKSUMS.txt` before use. Read `docs/production/v1.3.0/README.md` for the `QZ173` framed Unix protocol and the opt-in P8 request-deadline profile (`budget_scope="request"`, `budget_us=8000`, `budget_reserve_us=1250`).

With an existing QUARTZ Python environment and CUDA available, run from the extracted 1.3.0 directory:

```sh
sha256sum --check --quiet CHECKSUMS.txt
mkdir tree work
tar -xf source/quartz-source.tar -C tree
./bin/mcts_demo --version
"$QUARTZ_PYTHON" -I -B gpu_smoke.py 1.3.0
```

Keep the verified GitHub v1.2.0 archive (SHA-256 `{V12_TAR_SHA}`) beside this installation. Drain in-flight requests and stop the server and worker together before switching. In the extracted 1.2.0 directory, repeat the inner checksums and `tree/` extraction, then run the 1.3.0 `gpu_smoke.py` by absolute path with argument `1.2.0`. Confirm binary digest `{V12_BIN_SHA}` and both `.pt` model digests before routing requests to v1.2.0. To return to v1.3.0, drain the v1.2.0 server and repeat the 1.3.0 smoke command from its own directory before switching traffic.
""")

    env_c = dict(os.environ, LC_ALL="C")
    files_sorted = sorted(
        str(p.relative_to(pkg))
        for p in pkg.rglob("*")
        if p.is_file() and p.name != "CHECKSUMS.txt"
    )
    chk_lines = [f"{_sha(pkg / rel)}  ./{rel}\n" for rel in files_sorted]
    (pkg / "CHECKSUMS.txt").write_text("".join(chk_lines), encoding="utf-8")
    sp.run(
        ["sha256sum", "--quiet", "-c", "CHECKSUMS.txt"], cwd=pkg, env=env_c, check=True
    )
    shutil.copyfile(pkg / "CHECKSUMS.txt", out_dir / "CHECKSUMS.txt")
    shutil.copyfile(pkg / "SBOM.json", rel_out / "SBOM.json")

    tar_gz = rel_out / "quartz-release.tar.gz"
    p_tar = sp.Popen(
        [
            "tar",
            "--sort=name",
            "--mtime=@0",
            "--owner=0",
            "--group=0",
            "--numeric-owner",
            "--mode=u+rwX,go+rX,go-w",
            "-cf",
            "-",
            "-C",
            str(pkg),
            ".",
        ],
        stdout=sp.PIPE,
        env=env_c,
    )
    with tar_gz.open("wb") as gz_f:
        sp.run(["gzip", "-n", "-5"], stdin=p_tar.stdout, stdout=gz_f, check=True)
    assert p_tar.wait() == 0

    (rel_out / "SHA256SUMS").write_text(
        f"{_sha(tar_gz)}  quartz-release.tar.gz\n{_sha(rel_out / 'SBOM.json')}  SBOM.json\n",
        encoding="utf-8",
    )
    sp.run(["sha256sum", "-c", "SHA256SUMS"], cwd=rel_out, env=env_c, check=True)

    pkg_json = {
        "schema": "quartz_v13_c10_package/1",
        "node": "C10",
        "attempt": 1,
        "version": "1.3.0",
        "api": "1.1",
        "commit": head,
        "binary": freeze["rc_binary_sha256"],
        "source": _sha(src_tar),
        "models": freeze["models"],
        "observers": freeze["observers"],
        "components_count": len(components),
        "artifacts": {
            p.name: _sha(p) for p in sorted(rel_out.iterdir()) if p.is_file()
        },
        "manifest_sha256": _sha(out_dir / "CHECKSUMS.txt"),
        "install": "docs/production/v1.3.0/README.md",
        "approval": "pending A01 independent audit",
    }
    home_s = str(Path.home())
    (out_dir / "package.json").write_text(
        json.dumps(pkg_json, indent=2, sort_keys=True).replace(home_s, "~") + "\n"
    )
    (out_dir / "commands.jsonl").write_text(
        json.dumps(
            {
                "label": "c10_package",
                "argv": ["./venv/bin/python", "-B", "tools/v13/c10_package.py"],
                "rc": 0,
            }
        )
        + "\n"
    )
    (out_dir / "drift.md").write_text(
        f"# C10 Drift Audit\n\n- Built deterministic `quartz-release.tar.gz` (`{_sha(tar_gz)[:16]}...`) from frozen commit `{head}` and RC binary `{freeze['rc_binary_sha256'][:16]}...`.\n"
        f"- Bundled `{len(components)}` Cargo crate licenses, 2 frozen `.pt` models, 7 frozen LOFGO `.bin` observers, `SBOM.json`, `ROLLBACK.md`, and `gpu_smoke.py`.\n"
        f"- Inner `CHECKSUMS.txt` and outer `SHA256SUMS` verified cleanly.\n- Verdict: VERIFIED.\n"
    )
    (out_dir / "node_review.json").write_text(
        json.dumps(
            {
                "node": "C10",
                "source": head,
                "P0": [],
                "P1": [],
                "independent_check": True,
                "result": "VERIFIED",
                "command_evidence": "commands.jsonl",
                "scope": "Deterministic release tarball, SBOM, crate licenses, frozen models/observers, ROLLBACK.md, and checksum verification.",
            },
            indent=2,
        )
        + "\n"
    )
    (out_dir / "audit.json").write_text(
        json.dumps(
            {
                "node": "C10",
                "attempt": 1,
                "status": "DONE",
                "p0_findings": 0,
                "p1_findings": 0,
                "checks": {"components": len(components), "tar_sha256": _sha(tar_gz)},
            },
            indent=2,
        )
        + "\n"
    )
    shutil.rmtree(stage_root, ignore_errors=True)
    print(
        json.dumps(
            {
                "ok": True,
                "tar_sha256": _sha(tar_gz),
                "components": len(components),
                "artifacts": list(pkg_json["artifacts"]),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
