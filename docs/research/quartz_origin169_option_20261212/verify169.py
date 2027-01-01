"""Verify two immutable evidence packages and perform a CPU-only replay in a temporary directory."""

from common169 import *
import tempfile, gzip, tarfile, io, json, subprocess, shutil

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import option169 as opt
import mutation169 as mut


def pack():
    files = {f"run/{p.name}": p for p in sorted(RUN.glob("*.jsonl.gz"))}
    assert len(files) == 90
    ckpt = RUN / "fit_0_1691_fixed_1.pt"
    files["run/" + ckpt.name] = ckpt
    tar = D / "PANEL169.tar.gz"
    with (
        tar.open("wb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gf,
        tarfile.open(fileobj=gf, mode="w|") as t,
    ):
        for name, file in files.items():
            info = tarfile.TarInfo(name)
            info.size = file.stat().st_size
            with file.open("rb") as f:
                t.addfile(info, f)
    (D / "PANEL169.json").write_text(
        json.dumps(
            dict(archive=digest(tar), files={k: digest(v) for k, v in files.items()}),
            indent=2,
        )
        + "\n"
    )


def extract(stem, d):
    data = json.loads(stem.with_suffix(".json").read_text())
    archive = stem.with_suffix(".tar.gz")
    assert data["archive"] == digest(archive)
    with tarfile.open(archive, "r:gz") as t:
        assert all(m.isfile() for m in t.getmembers())
        assert sorted(t.getnames()) == sorted(data["files"])
        t.extractall(d, filter="data")
    assert all(digest(d / p) == sha for p, sha in data["files"].items())
    return len(data["files"])


def verify():
    with tempfile.TemporaryDirectory() as tmp:
        a = Path(tmp)
        old = a / "input"
        assert extract(DOC168 / "OBSERVATIONS", old) == 98
        assert extract(D / "PANEL169", a) == 91
        prev = a / "quartz_origin168_switch_20261212_run"
        (old / "run").rename(prev)
        for mod in (mut, opt):
            mod.D = a
            mod.OLD = old / "old"
            mod.PREV = prev
            mod.RUN = a / "run"
        for r in json.loads((D / "panels.json").read_text())["jobs"]:
            assert digest(a / "run" / r["path"]) == r["sha256"]
        fit = json.loads((D / "wide.json").read_text())
        assert digest(a / "run" / fit["source"]) == fit["model"]
        opt.tests()
        opt.main()
        mut.main()
        identical = []
        for k in ("option.json", "mutation.json", "descendants169.jsonl"):
            if digest(a / k) == digest(D / k):
                identical.append(k)
            else:
                raise ValueError("CPU replay divergence in " + k)
        print("Verified 98 + 91 evidence inputs. Byte-identical:", *identical)


if __name__ == "__main__":
    if sys.argv[1:] == ["--pack"]:
        pack()
    verify()
