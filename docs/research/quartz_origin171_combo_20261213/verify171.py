"""C10: Verify four immutable evidence packages (OBSERVATIONS 98 + PANEL169 91 + PANEL170 27 + PANEL171 2 = 218)
and perform a deterministic CPU-only replay in a fresh temporary directory."""

import gzip
import json
import os
import sys
import tarfile
import tempfile
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from common171 import D, DOC168, DOC169, DOC170, RUN, digest
import theory171
import lineage171
import decide171


def pack():
    files = {}
    for fn in ("regret171_ttt.json", "regret171_oth6.json"):
        p = RUN / fn
        assert p.is_file(), f"Missing {p}"
        files[f"run/{fn}"] = p
    assert len(files) == 2
    tar = D / "PANEL171.tar.gz"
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
        "schema": "origin171_panel_archive/v1",
        "archive": digest(tar),
        "count": len(files),
        "files": {k: digest(files[k]) for k in sorted(files)},
    }
    (D / "PANEL171.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"Packed PANEL171.tar.gz ({len(files)} files, sha256={manifest['archive'][:16]})"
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
        out = root / "out"
        out.mkdir()

        n168 = extract(DOC168 / "OBSERVATIONS", old)
        n169 = extract(DOC169 / "PANEL169", p169)
        n170 = extract(DOC170 / "PANEL170", p170)
        n171 = extract(D / "PANEL171", p171)
        assert (n168, n169, n170, n171) == (98, 91, 27, 2), (n168, n169, n170, n171)

        prev168 = root / "quartz_origin168_switch_20261212_run"
        run169 = root / "quartz_origin169_option_20261212_run"
        (old / "run").rename(prev168)
        (p169 / "run").rename(run169)

        # 1. R02-R10 deterministic proofs
        theory171.D = out
        theory171.main()

        # 2. C03 1,352-lineage quotient + regret summary (offline replay from PANEL170 + PANEL171)
        lineage171.OFFLINE_REPLAY = True
        lineage171.D = out
        lineage171.OLD166 = old / "old"
        lineage171.PREV168 = prev168
        lineage171.RUN169 = run169
        lineage171.RUN170 = p170 / "run"
        lineage171.RUN = p171 / "run"
        lineage171.main()

        # 3. C09 N10 replication.json & N12 decision.md deterministic synthesis
        decide171.IN_DIR = D
        decide171.OUT_DIR = out
        decide171.main()

        identical = []
        for fn in (
            "proofs171.json",
            "lineage171.json",
            "frozen_controller.json",
            "descendants171.jsonl",
            "replication.json",
            "decision.md",
        ):
            if digest(out / fn) == digest(D / fn):
                identical.append(fn)
            else:
                raise ValueError("CPU replay divergence in " + fn)

        print(
            "Verified 98 + 91 + 27 + 2 = 218 evidence inputs. Byte-identical:",
            *identical,
        )


if __name__ == "__main__":
    if sys.argv[1:] == ["--pack"]:
        pack()
    verify()
