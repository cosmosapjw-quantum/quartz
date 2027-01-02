"""Wave 5 (P4): License/SBOM audit, wheel + clean-venv test, and deterministic release bundle.

Produces:
- `docs/research/quartz-v13-release-20270102/LICENSE_AUDIT_V13.json`
- `docs/research/quartz-v13-release-20270102/CLEAN_VENV_WHEEL_V13.json`
- `docs/research/quartz-v13-release-20270102/PACKAGE_BUNDLE_V13.json`
- Under `--out-dir` (HDD):
  - `quartz-release.tar.gz` (verified deterministic across two independent builds)
  - `quartz_mcts-1.3.0-py3-none-any.whl`
  - `SBOM.json`
  - `SHA256SUMS`

Does NOT call legacy `tools.v13.recovery.gate(...)` and does NOT touch `PRODUCTION_GATES_SPEC.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import tomllib
from typing import Any

from .dev_replay import ASSETS, require

ROOT = Path(__file__).resolve().parents[2]
DOC_OUT = ROOT / "docs/research/quartz-v13-release-20270102"
V12_TAR_SHA = "c78d3bc97fa0d3d388f15c37014c62583925879aae5b139bfd542adc6f141e31"
V12_BIN_SHA = "d39ed07be322b1e9259f9124e55086f6769605db40041ced6024ea705325f42e"


def _sha(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _build_deterministic_tar(pkg: Path, out_tar_gz: Path, env_c: dict[str, str]) -> str:
    p_tar = sp.Popen(
        [
            "tar", "--sort=name", "--mtime=@0", "--owner=0", "--group=0",
            "--numeric-owner", "--mode=u+rwX,go+rX,go-w", "-cf", "-", "-C", str(pkg), ".",
        ],
        stdout=sp.PIPE,
        env=env_c,
    )
    with out_tar_gz.open("wb") as gz_f:
        sp.run(["gzip", "-n", "-5"], stdin=p_tar.stdout, stdout=gz_f, check=True)
    require(p_tar.wait() == 0, "tar failed")
    return _sha(out_tar_gz)


def _populate_pkg(
    pkg: Path,
    bin_path: Path,
    head: str,
    components: list[dict[str, Any]],
    sbom: dict[str, Any],
    b2: Path,
    *,
    include_experimental_models: bool = False,
) -> dict[str, Any]:
    dirs = [pkg / "bin", pkg / "source", pkg / "licenses", pkg / "models", pkg / "observers"]
    if include_experimental_models:
        dirs.append(pkg / "models_experimental")
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    shutil.copy2(bin_path, pkg / "bin/mcts_demo")
    os.chmod(pkg / "bin/mcts_demo", 0o755)

    shipping_models: dict[str, str] = {}
    for src_f in sorted((ASSETS / "models").glob("*.pt")):
        dst_f = pkg / "models" / src_f.name
        shutil.copyfile(src_f, dst_f)
        os.chmod(dst_f, 0o644)
        shipping_models[src_f.name] = _sha(dst_f)
    require(len(shipping_models) == 2, f"expected 2 shipping models, got {list(shipping_models)}")

    observers: dict[str, str] = {}
    for src_f in sorted((ASSETS / "observers").glob("*.bin")):
        dst_f = pkg / "observers" / src_f.name
        shutil.copyfile(src_f, dst_f)
        os.chmod(dst_f, 0o644)
        observers[src_f.name] = _sha(dst_f)
    require(len(observers) == 7, f"expected 7 observers, got {list(observers)}")

    exp_models: dict[str, str] = {}
    if include_experimental_models:
        for dst_name, rel in (
            ("a10_g3_sf19.pt", "alpha06-sessions/a10_sf19_engine01/round-00003/model.pt"),
            ("a10_g14_valcal_sf19.pt", "alpha06-sessions/a10_sf19_engine01/round-00014/model.pt"),
        ):
            src_f = b2 / rel
            require(src_f.is_file(), f"missing requested experimental model: {src_f}")
            dst_f = pkg / "models_experimental" / dst_name
            shutil.copyfile(src_f, dst_f)
            os.chmod(dst_f, 0o644)
            exp_models[dst_name] = _sha(dst_f)

    src_tar = pkg / "source/quartz-source.tar"
    sp.run(["git", "-C", str(ROOT), "archive", "--format=tar", "-o", str(src_tar), head], check=True)
    sp.run(["tar", "-xf", str(src_tar), "-C", str(pkg), "docs/production", "CHANGELOG.md", "LICENSE", "Cargo.lock"], check=True)

    for comp in components:
        root = Path(comp["_manifest_dir"])
        dest = pkg / "licenses" / f"{comp['name']}-{comp['version']}"
        dest.mkdir(parents=True, exist_ok=True)
        for f in sorted(root.iterdir()):
            if f.is_file() and f.name.startswith(("LICENSE", "NOTICE", "COPYING", "COPYRIGHT")):
                shutil.copyfile(f, dest / f.name)
        require(any(dest.iterdir()), f"no license file for {comp['name']}-{comp['version']}")

    clean_sbom = dict(sbom)
    clean_sbom["models"] = shipping_models
    clean_sbom["models_experimental"] = exp_models
    clean_sbom["observers"] = observers
    clean_sbom["source"] = _sha(src_tar)
    clean_sbom["components"] = [{k: v for k, v in c.items() if not k.startswith("_")} for c in components]
    (pkg / "SBOM.json").write_text(json.dumps(clean_sbom, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    shutil.copyfile(ROOT / "tools/v13/gpu_smoke_v13.py", pkg / "gpu_smoke.py")
    (pkg / "ROLLBACK.md").write_text(
        f"""# Install, verify and roll back (QUARTZ v1.3.0 RC)

Verify outer release files with `sha256sum --check SHA256SUMS`. Unpack each version in its own fresh directory and verify `CHECKSUMS.txt` before use. Read `docs/production/v1.3.0/README.md` for `QZ173`, `quartz-uci`, `quartz-migrate`, and the optional P8 profile (`budget_scope="request"`, `budget_us=8000`, `budget_reserve_us=1250`).

```sh
sha256sum --check --quiet CHECKSUMS.txt
mkdir tree work
tar -xf source/quartz-source.tar -C tree
./bin/mcts_demo --version
"$QUARTZ_PYTHON" -I -B gpu_smoke.py 1.3.0
```

Keep the verified v1.2.0 archive (SHA-256 `{V12_TAR_SHA}`) side-by-side. Drain in-flight requests and stop server + worker together before switching. In the extracted 1.2.0 directory, verify `CHECKSUMS.txt`, extract `tree/`, run 1.3.0's `gpu_smoke.py` with argument `1.2.0`, and confirm binary digest `{V12_BIN_SHA}` and both shipping `.pt` digests before routing traffic.
""",
        encoding="utf-8",
    )

    files_sorted = sorted(str(p.relative_to(pkg)) for p in pkg.rglob("*") if p.is_file() and p.name != "CHECKSUMS.txt")
    (pkg / "CHECKSUMS.txt").write_text("".join(f"{_sha(pkg / rel)}  ./{rel}\n" for rel in files_sorted), encoding="utf-8")
    return clean_sbom


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("/media/cosmosapjw/backup/quartz_v13_release_20270102/release_v13"))
    parser.add_argument("--include-experimental-models", action="store_true", help="Explicitly include A10 experimental checkpoints (off by default for shipping tarballs)")
    args = parser.parse_args()

    bin_path = args.binary.resolve()
    require(bin_path.is_file(), f"missing binary: {bin_path}")
    bin_sha = _sha(bin_path)
    head = sp.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    dirty = sp.check_output(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"], text=True).strip()
    require(not dirty, f"tracked working tree is dirty: {dirty}")

    b2 = Path(os.environ.get("B2", "/media/cosmosapjw/backup/research-backups/cosmosapjw/current/build/quartz-jan01-00237de0/paid01"))
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stage_root = b2 / "v13_pkg_stage"
    if stage_root.exists():
        shutil.rmtree(stage_root)
    stage_root.mkdir(parents=True, exist_ok=True)

    # 1. Offline Cargo license audit + pyproject deps
    meta_raw = sp.check_output(
        ["git", "research", "cargo", "metadata", "--offline", "--locked", "--format-version", "1", "--filter-platform", "x86_64-unknown-linux-gnu"],
        cwd=ROOT, text=True,
    )
    meta = json.loads(meta_raw)
    lock = {(x["name"], x["version"]): x.get("checksum") for x in tomllib.loads((ROOT / "Cargo.lock").read_text(encoding="utf-8"))["package"]}
    components: list[dict[str, Any]] = []
    license_counts: dict[str, int] = {}
    for row in meta["packages"]:
        n, v = row["name"], row["version"]
        if n == "mcts_demo":
            require(v == "1.3.0", f"expected Cargo version 1.3.0, got {v}")
            continue
        h = lock[(n, v)]
        lic = row.get("license")
        require(h and lic, f"missing lock checksum or license for {n}-{v}")
        license_counts[lic] = license_counts.get(lic, 0) + 1
        components.append({
            "name": n,
            "version": v,
            "license": lic,
            "cargo_sha256": h,
            "_manifest_dir": str(Path(row["manifest_path"]).parent),
        })
    import importlib.metadata as im
    import re as _re

    def _audit_py_dep(spec: str, extra: str | None) -> dict[str, Any]:
        pkg_name = _re.split(r"[<>=!~;\s\[]", spec.strip(), maxsplit=1)[0]
        ver = None
        lic = None
        note = None
        try:
            dist = im.distribution(pkg_name)
            ver = dist.version
            lic = dist.metadata.get("License-Expression") or dist.metadata.get("License")
            if not lic:
                clfs = [c.split("::")[-1].strip() for c in dist.metadata.get_all("Classifier", []) if c.startswith("License ::")]
                lic = "; ".join(clfs) if clfs else "unknown"
            lic = " ".join(lic.splitlines()).strip()[:160]
        except im.PackageNotFoundError:
            ver = "not_installed"
            lic = "unknown"
        if pkg_name.lower() == "chess":
            note = "GPL-3.0+ isolated strictly inside optional extra [uci]; NOT a core quartz-mcts wheel dependency."
        elif pkg_name.lower() == "scipy":
            note = "Core BSD-3-Clause; official binary wheels may bundle LGPL-2.1+ libquadmath (dynamically linked in separate user Python env)."
        return dict(
            name=pkg_name,
            declared_spec=spec,
            optional_extra=extra,
            installed_version=ver,
            license=lic,
            bundled_in_tarball=False,
            bundled_in_wheel=False,
            note=note,
        )

    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    py_deps_audit = [_audit_py_dep(s, None) for s in pyproject["project"]["dependencies"]]
    for ex_name, ex_list in sorted(pyproject["project"].get("optional-dependencies", {}).items()):
        py_deps_audit.extend(_audit_py_dep(s, ex_name) for s in ex_list)

    license_audit = dict(
        schema="quartz-v13-license-audit-v2",
        commit=head,
        project_license=pyproject["project"]["license"],
        rust_component_count=len(components),
        rust_license_counts=dict(sorted(license_counts.items())),
        python_dependencies=pyproject["project"]["dependencies"],
        python_optional_dependencies=pyproject["project"].get("optional-dependencies", {}),
        python_dependencies_audit=py_deps_audit,
        compliance_notes=[
            "Core quartz-mcts dependencies contain no GPL-3.0+ packages; python-chess (GPL-3.0+) is isolated in optional extra [uci].",
            "Python packages are NOT bundled into quartz-release.tar.gz or quartz_mcts-1.3.0-py3-none-any.whl; users install them in their own Python environment.",
        ],
        rust_components=[{k: v for k, v in c.items() if not k.startswith("_")} for c in components],
    )
    (DOC_OUT / "LICENSE_AUDIT_V13.json").write_text(json.dumps(license_audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # 2. Build Python wheel + clean-venv install & CLI smoke
    for old_whl in out_dir.glob("quartz_mcts-*.whl"):
        old_whl.unlink()
    sp.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", str(ROOT), "-w", str(out_dir)], check=True)
    whls = sorted(out_dir.glob("quartz_mcts-1.3.0-*.whl"))
    require(len(whls) == 1, f"expected 1 built wheel, got {whls}")
    whl_path = whls[0]

    venv_dir = b2 / "v13_clean_venv"
    if venv_dir.exists():
        shutil.rmtree(venv_dir)
    try:
        import site

        parent_sites = [p for p in site.getsitepackages() if Path(p).is_dir()]
        extra_py = [
            p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep)
            if p and Path(p).is_dir() and Path(p).resolve() != ROOT.resolve() and not Path(p).resolve().is_relative_to(ROOT.resolve())
        ]
        sp.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)
        vpy = venv_dir / "bin/python"
        # Expose pre-installed runtime deps (torch, numpy, chess) offline via .pth while
        # ensuring `quartz` itself resolves strictly from the newly installed wheel.
        vsites = sp.check_output(
            [str(vpy), "-c", "import site; print(site.getsitepackages()[0])"], text=True
        ).strip()
        (Path(vsites) / "z_parent_deps.pth").write_text("\n".join(parent_sites + extra_py) + "\n", encoding="utf-8")
        sp.run([str(vpy), "-m", "pip", "install", "--no-deps", "--force-reinstall", str(whl_path)], check=True)
        clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        clean_env["CUDA_VISIBLE_DEVICES"] = ""
        clean_env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        # Verify quartz resolves strictly inside the clean venv (not the git checkout)
        qfile = sp.check_output([str(vpy), "-c", "import quartz; print(quartz.__file__)"], cwd=str(venv_dir), env=clean_env, text=True).strip()
        require(Path(qfile).resolve().is_relative_to(venv_dir.resolve()), f"wheel not isolated: {qfile}")
        uci_help = sp.check_output([str(venv_dir / "bin/quartz-uci"), "--help"], cwd=str(venv_dir), env=clean_env, text=True)
        # Verify quartz-uci --help works even when optional python-chess is absent
        sp.check_call(
            [str(vpy), "-c", "import sys; sys.modules['chess']=None; from quartz import uci; uci.main(['--help'])"],
            cwd=str(venv_dir), env=clean_env, stdout=sp.DEVNULL,
        )
        eval_help = sp.check_output([str(venv_dir / "bin/quartz-eval"), "--help"], cwd=str(venv_dir), env=clean_env, text=True)
        mig_help = sp.check_output([str(venv_dir / "bin/quartz-migrate"), "--help"], cwd=str(venv_dir), env=clean_env, text=True)
        ckpt_chk = json.loads(
            sp.check_output(
                [str(venv_dir / "bin/quartz-migrate"), "--check-checkpoint", str(ASSETS / "models/fit171_p0_s1711_alloc_spread.pt")],
                cwd=str(venv_dir), env=clean_env, text=True,
            )
        )
        require(ckpt_chk.get("ok") is True and ckpt_chk.get("all_finite") is True, ckpt_chk)
        # 1-move CPU-fallback UCI roundtrip
        uci_in = "uci\nisready\nposition startpos\ngo movetime 50\nquit\n"
        uci_out = sp.check_output(
            [str(venv_dir / "bin/quartz-uci"), "--binary", str(bin_path), "--allow-cpu-fallback"],
            input=uci_in, cwd=str(venv_dir), env=clean_env, text=True,
            timeout=60,
        )
        require("uciok" in uci_out and "readyok" in uci_out and "bestmove " in uci_out, uci_out[-500:])
        best_line = next(ln.strip() for ln in uci_out.splitlines() if ln.startswith("bestmove "))
        wheel_report = dict(
            schema="quartz-v13-clean-venv-wheel-v2",
            wheel=whl_path.name,
            wheel_sha256=_sha(whl_path),
            wheel_bytes=whl_path.stat().st_size,
            isolated_quartz_file=qfile,
            isolation_mode="offline_parent_pth_with_no_deps",
            isolated_quartz_package_verified=True,
            full_pypi_dependency_resolution_tested=False,
            caveat="Uses z_parent_deps.pth and pip --no-deps for offline execution; full solver resolution is covered by .github/workflows/quartz-v13-release.yml.",
            quartz_uci_help_ok=("--allow-cpu-fallback" in uci_help),
            quartz_uci_help_without_chess_ok=True,
            quartz_eval_help_ok=("--multiparty" in eval_help or "evaluation" in eval_help.lower()),
            quartz_migrate_help_ok=("--check-checkpoint" in mig_help),
            checkpoint_check_ok=True,
            cpu_fallback_uci_bestmove=best_line,
            ok=True,
        )
    finally:
        shutil.rmtree(venv_dir, ignore_errors=True)
    (DOC_OUT / "CLEAN_VENV_WHEEL_V13.json").write_text(json.dumps(wheel_report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # 3. Build deterministic tarball TWICE and assert byte identity
    base_sbom = dict(
        scope="Linux x86_64 Cargo dependency resolution including build and test crates. GPU worker uses a separately provisioned Python environment.",
        version="1.3.0",
        api="1.1",
        commit=head,
        binary=bin_sha,
        status="RC_PACKAGE_VERIFIED_HOLD",
        include_experimental_models=bool(args.include_experimental_models),
        python_dependencies_audit=py_deps_audit,
        human_elo=None,
    )
    env_c = dict(os.environ, LC_ALL="C")
    pkg_a = stage_root / "a"
    pkg_b = stage_root / "b"
    sbom_a = _populate_pkg(pkg_a, bin_path, head, components, base_sbom, b2, include_experimental_models=args.include_experimental_models)
    _populate_pkg(pkg_b, bin_path, head, components, base_sbom, b2, include_experimental_models=args.include_experimental_models)
    sp.run(["sha256sum", "--quiet", "-c", "CHECKSUMS.txt"], cwd=pkg_a, env=env_c, check=True)
    sp.run(["sha256sum", "--quiet", "-c", "CHECKSUMS.txt"], cwd=pkg_b, env=env_c, check=True)

    tar_a = stage_root / "a.tar.gz"
    tar_b = stage_root / "b.tar.gz"
    sha_a = _build_deterministic_tar(pkg_a, tar_a, env_c)
    sha_b = _build_deterministic_tar(pkg_b, tar_b, env_c)
    require(sha_a == sha_b, f"non-deterministic release tarball: {sha_a} vs {sha_b}")

    final_tar = out_dir / "quartz-release.tar.gz"
    shutil.copyfile(tar_a, final_tar)
    final_sbom = out_dir / "SBOM.json"
    shutil.copyfile(pkg_a / "SBOM.json", final_sbom)
    outer_sums = out_dir / "SHA256SUMS"
    outer_sums.write_text(
        f"{_sha(final_tar)}  quartz-release.tar.gz\n"
        f"{_sha(final_sbom)}  SBOM.json\n"
        f"{_sha(whl_path)}  {whl_path.name}\n",
        encoding="utf-8",
    )
    sp.run(["sha256sum", "-c", "SHA256SUMS"], cwd=out_dir, env=env_c, check=True)

    bundle_report = dict(
        schema="quartz-v13-package-bundle-v1",
        version="1.3.0",
        api="1.1",
        commit=head,
        binary_sha256=bin_sha,
        source_tar_sha256=sbom_a["source"],
        models=sbom_a["models"],
        models_experimental=sbom_a["models_experimental"],
        observers=sbom_a["observers"],
        rust_components_count=len(components),
        deterministic_tarball_verified=True,
        tarball_sha256_a=sha_a,
        tarball_sha256_b=sha_b,
        out_dir=str(out_dir),
        artifacts={p.name: _sha(p) for p in sorted(out_dir.iterdir()) if p.is_file()},
        inner_checksums_sha256=_sha(pkg_a / "CHECKSUMS.txt"),
        ok=True,
    )
    (DOC_OUT / "PACKAGE_BUNDLE_V13.json").write_text(json.dumps(bundle_report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    shutil.rmtree(stage_root, ignore_errors=True)
    print(json.dumps({"ok": True, "tar_sha256": sha_a, "wheel": whl_path.name, "components": len(components), "deterministic": True}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
