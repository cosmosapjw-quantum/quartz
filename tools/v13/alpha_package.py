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
REPORT = BASE / "docs/research/quartz-alpha2-20270101"
VERSION = "1.3.0-alpha.2"
NAME = f"quartz-engine-{VERSION}-linux-x86_64"
ZIP = BASE / "prototype/releases" / (NAME + ".zip")
NATIVE = "f8efca056bea76f8680b093f3305b964a6a916e7779a3228e01a7dd0a3cabe44"
SRC = "e00225fd2b8855fac790ada359e102c017063f53"


def python_files():
    for f in (
        "client_v13",
        "worker_v13",
        "models_v13",
        "alpha_reader",
        "alpha_runtime",
    ):
        yield BASE / "tools/v13" / f"{f}.py"
    for k, mods in {
        166: "qcn_rt",
        167: "qcn_rt",
        168: "model generate",
        169: "common training",
        170: "common worker",
        171: "common worker",
        173: "common worker",
    }.items():
        for part in mods.split():
            paths = list(
                (BASE / "docs/research").glob(f"quartz_origin{k}_*/{part}{k}.py")
            )
            require(len(paths) == 1, part)
            yield paths[0]


def code():
    paths = [
        BASE / f
        for f in (
            "LICENSE",
            "Cargo.lock",
            "Cargo.toml",
            ".cargo/config.toml",
            "rust-toolchain.toml",
            "prototype/gq4/src/lib.rs",
        )
    ]
    paths.extend(python_files())
    paths.extend(
        x
        for x in (BASE / "src").rglob("*")
        if x.is_file() and (x.suffix in (".rs", ".md") or x.parent.name == "alpha2")
    )
    from .a6_migration import package_sources

    return package_sources(
        {str(p.relative_to(BASE)): p for p in paths}
        | {"README.md": BASE / "prototype/engine/README.md"}
    )


def sha(b):
    return hashlib.sha256(b).hexdigest()


def metadata(files):
    models = {
        r["treatment"]: r["checkpoint"]
        for r in json.loads((REPORT / "LEARN.json").read_text())["fits"]
        if r["seed"] == 4109201
    }
    require(
        set(models) == {"OO", "CC", "PR"}
        and all(files[f"weights/{k}.pt"] == v for k, v in models.items()),
        "models",
    )
    obs = {k: files[f"weights/{k}.bin"] for k in sorted(set(FAMILY.values()))}
    require(files["bin/mcts_demo"] == NATIVE, "engine")
    return dict(
        version=VERSION,
        runtime_commit=SRC,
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
    auth = load_assets()
    for game in set(FAMILY.values()):
        source = ASSETS / "observers" / f"obs_lofgo_no_{game}_plastic_ctm.bin"
        require(digest(source) == auth["observers"][source.name], "observer")
        assets[f"weights/{game}.bin"] = source
    for m in ("OO", "CC", "PR"):
        assets[f"weights/{m}.pt"] = (
            Path(os.environ["V2"]) / "learn/fit" / f"4109201-{m}.pt"
        )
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
                | (0o755 if f in ("bin/mcts_demo", "src/alpha2/build.sh") else 0o644)
            ) << 16
            z.writestr(info, b, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    Path(str(path) + ".sha256").write_text(digest(path) + "  " + ZIP.name + "\n")


def verify(path):
    local = code()
    names = (
        set(local)
        | {"weights/" + m + ".pt" for m in ("OO", "CC", "PR")}
        | {"weights/" + k + ".bin" for k in FAMILY.values()}
        | {"bin/mcts_demo"}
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
        require(z.getinfo(NAME + "/bin/mcts_demo").external_attr >> 16 & 0o111, "mode")
    require(
        Path(str(path) + ".sha256").read_text()
        == digest(path) + "  " + ZIP.name + "\n",
        "external checksum",
    )
    return meta


if __name__ == "__main__":
    build(ZIP)
    print(verify(ZIP)["models"], digest(ZIP))
