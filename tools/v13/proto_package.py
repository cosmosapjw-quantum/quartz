"""Reproducible source + workstation executable archive with a strict file list."""

from hashlib import sha256
import sys
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import json
from .dev_replay import require, digest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "prototype/gq4"
NAME = "quartz-gq4-1.3.0-alpha.1-linux-x86_64"
ZIP = SRC.parent / "releases" / (NAME + ".zip")
EVIDENCE = ROOT / "docs/research/quartz-proto-20270101/REPLAY.json"
FILES = (
    "Cargo.toml",
    "rust-toolchain.toml",
    "Cargo.lock",
    "LICENSE",
    "README.md",
    "adapter.py",
    "demo.py",
    "src/main.rs",
    "src/lib.rs",
    "tests/contract.rs",
    "tests/test_adapter.py",
)
BIN = "bin/proto_gate"


def payload(binary):
    require(
        sha256(binary).hexdigest() == json.loads(EVIDENCE.read_text())["gate"],
        "unmeasured binary",
    )
    require(
        digest(SRC / "adapter.py") == json.loads(EVIDENCE.read_text())["adapter"],
        "adapter changed",
    )
    data = {p: (SRC / p).read_bytes() for p in FILES}
    data[BIN] = binary
    data["SHA256SUMS"] = "".join(
        sha256(v).hexdigest() + "  " + k + "\n" for k, v in sorted(data.items())
    ).encode()
    return data


def build(exe, target):
    with ZipFile(target, "x") as z:
        for key, val in sorted(payload(exe.read_bytes()).items()):
            meta = ZipInfo(NAME + "/" + key, (2027, 1, 1, 0, 0, 0))
            meta.create_system = 3
            meta.external_attr = (0o100755 if key == BIN else 0o100644) << 16
            z.writestr(meta, val, compress_type=ZIP_DEFLATED, compresslevel=9)
    verify(target)


def verify(path):
    with ZipFile(path) as z:
        keys = [NAME + "/" + v for v in sorted((*FILES, BIN, "SHA256SUMS"))]
        require(
            z.namelist() == keys
            and all(
                0 < i.file_size < 2000000
                and (i.external_attr >> 16)
                == (0o100755 if i.filename.endswith("/" + BIN) else 0o100644)
                for i in z.infolist()
            ),
            "layout",
        )
        for key, v in payload(z.read(NAME + "/" + BIN)).items():
            require(z.read(NAME + "/" + key) == v, key)
    return digest(path)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        build(Path(sys.argv[1]), Path(sys.argv[2]))
    else:
        print(verify(ZIP))
