"""Create a checkout-local environment using a read-only parent dependency tree."""

from pathlib import Path
import os
import sys
import subprocess
import sysconfig


def main():
    root = Path(__file__).resolve().parents[2]
    v = root / "venv"
    if not v.is_symlink() or v.resolve() != Path(sys.prefix).resolve():
        raise SystemExit(
            "need the original shared-environment link and its interpreter"
        )
    parent = v.resolve()
    site = Path(sysconfig.get_path("purelib")).resolve()
    if not site.is_relative_to(parent):
        raise SystemExit("wrong dependency tree")
    link = root / ".a7-prior-env"
    if link.is_symlink() or link.exists():
        raise SystemExit("already initialized")
    v.rename(link)
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(v)], check=True)
    local = next((v / "lib").glob("python*/site-packages"))
    extra = Path(os.environ["V5"]) / "py"
    (local / "a7.pth").write_text(
        f"{root}\n{extra}\nimport site; site.addsitedir({str(site)!r})\n"
    )
    for name, entry in {
        "quartz-eval": "from quartz.evaluation import main",
        "pytest": "from pytest import console_main as main",
    }.items():
        script = v / "bin" / name
        script.write_text(f"#!{v}/bin/python\n{entry}\nraise SystemExit(main())\n")
        script.chmod(0o755)
    for item in (parent / "bin").iterdir():
        out = v / "bin" / item.name
        if (
            not out.exists()
            and not out.is_symlink()
            and item.is_file()
            and os.access(item, os.X_OK)
        ):
            out.symlink_to(item)
    # Keep the original link outside checkout for a reversible rollback.
    link.rename(Path(os.environ["A7"]) / "shared-venv-link")


if __name__ == "__main__":
    main()
