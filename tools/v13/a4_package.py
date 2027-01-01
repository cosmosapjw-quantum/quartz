"""Build the self-contained CPU engine and the optional CUDA Reader bundle."""

import hashlib
import json
import os
from pathlib import Path
import stat
import zipfile
from .dev_replay import require, digest, ASSETS, load_assets
from .alpha_runtime import FAMILY

BASE = Path(__file__).resolve().parents[2]
REPORT = BASE / "docs/research/quartz-alpha4-20270101"
VERSION = "1.3.0-alpha.4"
NAME = f"quartz-engine-{VERSION}-linux-x86_64"
ZIP = BASE / "prototype/releases" / (NAME + ".zip")
NATIVE = "f8efca056bea76f8680b093f3305b964a6a916e7779a3228e01a7dd0a3cabe44"
SRC = "cf3e5b28b4b01ed33cb64356d1a7527b5a2db432"


def code():
    from .a3_package import code as prior

    files = prior()
    for f in (
        "tools/v13/a4_runtime.py",
        "tools/v13/a4_cost.py",
        "tools/v13/a4_fault.py",
    ):
        files[f] = BASE / f
    files["README.md"] = BASE / "prototype/engine4/README.md"
    return files


def sha(b):
    return hashlib.sha256(b).hexdigest()


def metadata(files):
    fits = [
        r
        for r in json.loads((REPORT / "MODEL.json").read_text())["fits"]
        if r["seed"] == 4109201
    ]
    require(len(fits) == 3 and all(r["verified_reload"] is True for r in fits), "seed")
    models = {r["treatment"]: r["checkpoint"] for r in fits}
    models["OO"] = "b01bfe49bb3d77127dca7d67fa023a16660a9dc7ccc8225c38209074439c4e4d"
    require(
        files["bin/endings"]
        == json.loads((REPORT / "DATA.json").read_text())["engine"],
        "solver",
    )
    require(
        set(models) == {"OO", "CC", "PR", "TR"}
        and all(files[f"weights/{k}.pt"] == v for k, v in models.items()),
        "models",
    )
    obs = {k: files[f"weights/{k}.bin"] for k in sorted(set(FAMILY.values()))}
    prior = json.loads(
        (BASE / "docs/research/quartz-alpha3-20270101/DELIVERY.json").read_text()
    )
    require(
        files["bin/mcts_demo"] == NATIVE == prior["engine"]
        and files["bin/endings"] == prior["solver"],
        "engine",
    )
    return dict(
        version=VERSION,
        inherited_base_commit=SRC,
        runtime_sha256=files["tools/v13/a4_runtime.py"],
        files=files,
        models=models,
        observers=obs,
        seed=4109201,
    )


def sums(files):
    return "".join(f"{h}  {f}\n" for f, h in sorted(files.items())).encode()


def build(path):
    assets = code() | {
        "bin/mcts_demo": Path(os.environ["D_BUILD"]) / "native/release/mcts_demo"
    }
    assets["bin/endings"] = Path(os.environ["V3"]) / "data/solver"
    auth = load_assets()
    for game in set(FAMILY.values()):
        source = ASSETS / "observers" / f"obs_lofgo_no_{game}_plastic_ctm.bin"
        require(digest(source) == auth["observers"][source.name], "observer")
        assets[f"weights/{game}.bin"] = source
    for m in ("OO", "CC", "PR", "TR"):
        assets[f"weights/{m}.pt"] = (
            Path(os.environ["V2"]) / "learn/fit"
            if m == "OO"
            else Path(os.environ["V4"]) / "signal/fit"
        ) / f"4109201-{m}.pt"
    content = {f: p.read_bytes() for f, p in assets.items()}
    hashes = {f: sha(b) for f, b in content.items()}
    meta = metadata(hashes)
    content["manifest.json"] = (
        json.dumps(meta, indent=2, sort_keys=True) + "\n"
    ).encode()
    content["SHA256SUMS"] = sums(
        hashes | {"manifest.json": sha(content["manifest.json"])}
    )
    with zipfile.ZipFile(path, "x") as z:
        for f, b in sorted(content.items()):
            info = zipfile.ZipInfo(NAME + "/" + f, (2027, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = (
                stat.S_IFREG
                | (
                    0o755
                    if f in ("bin/mcts_demo", "bin/endings", "src/alpha2/build.sh")
                    else 0o644
                )
            ) << 16
            z.writestr(info, b, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    Path(str(path) + ".sha256").write_text(digest(path) + "  " + ZIP.name + "\n")


def verify(path):
    local = code()
    names = (
        set(local)
        | {"weights/" + m + ".pt" for m in ("OO", "CC", "PR", "TR")}
        | {"weights/" + k + ".bin" for k in FAMILY.values()}
        | {"bin/mcts_demo", "bin/endings"}
    )
    with zipfile.ZipFile(path) as z:
        require(
            sorted(z.namelist())
            == sorted(NAME + "/" + f for f in names | {"SHA256SUMS", "manifest.json"}),
            "unexpected entry",
        )
        for e in z.infolist():
            require(
                stat.S_ISREG(e.external_attr >> 16) and e.file_size < 64000000,
                "unsafe member",
            )
        files = {f: sha(z.read(NAME + "/" + f)) for f in names}
        require(all(files[f] == digest(p) for f, p in local.items()), "source drift")
        raw = z.read(NAME + "/manifest.json")
        meta = metadata(files)
        require(
            json.loads(raw) == meta
            and z.read(NAME + "/SHA256SUMS")
            == sums(files | {"manifest.json": sha(raw)}),
            "manifest",
        )
        require(
            all(
                z.getinfo(NAME + "/" + n).external_attr >> 16 & 0o111
                for n in ("bin/mcts_demo", "bin/endings")
            ),
            "mode",
        )
    require(
        Path(str(path) + ".sha256").read_text()
        == digest(path) + "  " + ZIP.name + "\n",
        "external checksum",
    )
    return meta


if __name__ == "__main__":
    build(ZIP)
    print(verify(ZIP)["models"], digest(ZIP))
