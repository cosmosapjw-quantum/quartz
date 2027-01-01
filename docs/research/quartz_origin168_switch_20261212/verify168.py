"""Replay CPU summaries from the archived panel without a CUDA runtime."""

from generate168 import *
import tarfile, tempfile, io
from pathlib import Path
import harness168 as h
import replay168 as p

archive = D / "OBSERVATIONS.tar.gz"
manifest = D / "OBSERVATIONS.json"


def sources():
    for path in sorted(RUN.glob("*.jsonl.gz")):
        yield "run/" + path.name, path
    for path in sorted((OLD / "exp_a_counterfactual166").glob("*_cf.jsonl.gz")):
        yield "old/exp_a_counterfactual166/" + path.name, path
    for path in sorted(
        (OLD / "exp_b_observers166").glob("obs_lofgo_no_*_plastic_ctm.bin")
    ):
        yield "old/exp_b_observers166/" + path.name, path
    for path in [RUN / "model_168_1_event.pt"]:
        yield "run/" + path.name, path


def pack():
    items = dict(sources())
    assert len(items) == 98
    with (
        archive.open("wb") as f,
        gzip.GzipFile(fileobj=f, mode="wb", mtime=0) as outer,
        tarfile.open(fileobj=outer, mode="w|") as t,
    ):
        for name, path in items.items():
            data = path.read_bytes()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    manifest.write_text(
        json.dumps(
            dict(
                archive=digest(archive), files={k: digest(v) for k, v in items.items()}
            ),
            indent=2,
        )
        + "\n"
    )


def check():
    x = json.loads(manifest.read_text())
    assert x["archive"] == digest(archive)
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        with tarfile.open(archive, "r:gz") as t:
            assert all(i.isfile() for i in t.getmembers())
            t.extractall(base, filter="data")
        assert len(x["files"]) == 98 and all(
            digest(base / k) == v for k, v in x["files"].items()
        )
        for mod in (h, p):
            mod.OLD, mod.RUN, mod.D = base / "old", base / "run", base
        h.main()
        p.main()
        for k in [
            "weights.json",
            "mutations.jsonl",
            "descendants.jsonl",
            "replay.json",
        ]:
            assert digest(base / k) == digest(D / k), k
        for k, v in json.loads((D / "paired_panel.json").read_text()).items():
            assert x["files"]["run/" + k] == v
        panel = json.loads((D / "panel.json").read_text())
        for r in panel["jobs"]:
            assert (
                x["files"]["run/" + r["lane"] + "_" + r["mode"] + ".jsonl.gz"]
                == r["sha256"]
            )
        arena = json.loads((D / "arena.json").read_text())
        assert x["files"]["run/model_168_1_event.pt"] == arena["model"]
        assert all(
            r["observer"] in x["files"].values() for r in arena["lanes"].values()
        )
        print("98 evidence files verified, 4 derived files byte-identical.")


if __name__ == "__main__":
    if sys.argv[1:] == ["--pack"]:
        pack()
    check()
