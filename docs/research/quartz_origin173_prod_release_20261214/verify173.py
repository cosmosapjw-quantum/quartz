"""C10: Verify six immutable evidence packages
(OBSERVATIONS 98 + PANEL169 91 + PANEL170 27 + PANEL171 2 + PANEL172 2 + PANEL173 2 = 222)
and perform a deterministic CPU-only byte-identical replay in a fresh temporary directory."""

import gzip
import json
import os
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from common173 import D, DOC168, DOC169, DOC170, DOC171, DOC172, RUN, digest
import theory173
import lineage173
import decide173


def pack():
    files = {}
    for fn in ("regret173_ttt.json", "regret173_oth6.json"):
        p = RUN / fn
        assert p.is_file(), f"Missing {p}"
        files[f"run/{fn}"] = p
    assert len(files) == 2
    tar = D / "PANEL173.tar.gz"
    with (
        tar.open("wb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gf,
        tarfile.open(fileobj=gf, mode="w|") as t,
    ):
        for name in sorted(files):
            file = files[name]
            info = tarfile.TarInfo(name)
            info.size = file.stat().st_size
            with file.open("rb") as f:
                t.addfile(info, f)
    manifest = {
        "schema": "origin173_panel_archive/v1",
        "archive": digest(tar),
        "count": len(files),
        "files": {k: digest(files[k]) for k in sorted(files)},
    }
    (D / "PANEL173.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"Packed PANEL173.tar.gz ({len(files)} files, sha256={manifest['archive'][:16]})"
    )


def extract(stem: Path, dst: Path) -> int:
    data = json.loads(stem.with_suffix(".json").read_text())
    archive = stem.with_suffix(".tar.gz")
    assert data["archive"] == digest(archive), f"Archive SHA mismatch for {archive}"
    with tarfile.open(archive, "r:gz") as t:
        members = t.getmembers()
        assert all(m.isfile() for m in members), f"Non-file member in {archive}"
        assert sorted(t.getnames()) == sorted(data["files"]), (
            f"Member list mismatch in {archive}"
        )
        t.extractall(dst, filter="data")
    assert all(digest(dst / p) == sha for p, sha in data["files"].items()), (
        f"Extracted digest mismatch for {archive}"
    )
    return len(data["files"])


def verify():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        old = root / "input"
        p169 = root / "p169"
        p170 = root / "p170"
        p171 = root / "p171"
        p172 = root / "p172"
        p173 = root / "p173"
        out = root / "out"
        out.mkdir()

        n168 = extract(DOC168 / "OBSERVATIONS", old)
        n169 = extract(DOC169 / "PANEL169", p169)
        n170 = extract(DOC170 / "PANEL170", p170)
        n171 = extract(DOC171 / "PANEL171", p171)
        n172 = extract(DOC172 / "PANEL172", p172)
        n173 = extract(D / "PANEL173", p173)
        assert (n168, n169, n170, n171, n172, n173) == (98, 91, 27, 2, 2, 2), (
            n168,
            n169,
            n170,
            n171,
            n172,
            n173,
        )

        prev168 = root / "quartz_origin168_switch_20261212_run"
        run169 = root / "quartz_origin169_option_20261212_run"
        (old / "run").rename(prev168)
        (p169 / "run").rename(run169)

        # 1. R01-R10 deterministic proofs
        theory173.D = out
        theory173.main()

        # 2. C03 1,392-rule lineage quotient + regret summary (offline replay from PANEL170 + PANEL173)
        shutil.copy2(D / "g_prod_01_02.json", out / "g_prod_01_02.json")
        lineage173.OFFLINE_REPLAY = True
        lineage173.D = out
        lineage173.OLD166 = old / "old"
        lineage173.PREV168 = prev168
        lineage173.RUN169 = run169
        lineage173.RUN170 = p170 / "run"
        lineage173.RUN = p173 / "run"
        lineage173.main()

        # 3. C09 deterministic replication.json & decision.md synthesis
        decide173.IN_DIR = D
        decide173.OUT_DIR = out
        decide173.main()

        identical = []
        for fn in (
            "proofs173.json",
            "lineage173.json",
            "frozen_controller.json",
            "descendants173.jsonl",
            "replication.json",
            "decision.md",
        ):
            if digest(out / fn) == digest(D / fn):
                identical.append(fn)
            else:
                raise ValueError("CPU replay divergence in " + fn)

        print(
            "Verified 98 + 91 + 27 + 2 + 2 + 2 = 222 evidence inputs. Byte-identical:",
            *identical,
        )


if __name__ == "__main__":
    if sys.argv[1:] == ["--pack"]:
        pack()
    verify()
