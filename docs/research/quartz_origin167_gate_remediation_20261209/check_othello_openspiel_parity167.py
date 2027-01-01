"""Replay 500 complete games per size against the pinned OpenSpiel executables."""

import hashlib
import json
import os
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
RUN = Path(
    os.getenv(
        "QUARTZ167_RUN", ROOT.parent / "quartz_origin167_gate_remediation_run_20261209"
    )
)
PIN = "2615cf5bc3ef5c41705a942072ab37408d786241"
PATCH = Path(__file__).with_name("othello_oracle") / "othello6.patch"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    rust = ROOT / "target/release/mcts_demo"
    report = {
        "upstream": PIN,
        "rust_sha256": digest(rust),
        "patch_sha256": digest(PATCH),
        "boards": [],
    }
    for size in (6, 8):
        tree = RUN / f"openspiel-{size}x{size}"
        head = (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tree)
            .decode()
            .strip()
        )
        diff = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=tree)
        if head != PIN or diff != (PATCH.read_bytes() if size == 6 else b""):
            raise RuntimeError(f"OpenSpiel source mismatch for {size}x{size}")
        oracle = RUN / f"oracle-build/oracle{size}"
        trace = RUN / f"othello{size}.jsonl"
        with trace.open("wb") as output:
            subprocess.run(
                [rust, "--coevol166", "othello_verify", "500", str(size)],
                stdout=output,
                check=True,
            )
        with trace.open("rb") as source:
            data = json.loads(
                subprocess.check_output([oracle, str(size)], stdin=source)
            )
        if (data["size"], data["games"], data["mismatches"]) != (size, 500, 0):
            raise RuntimeError(f"incomplete parity result: {data}")
        report["boards"].append(
            dict(data, oracle_sha256=digest(oracle), trace_sha256=digest(trace))
        )
    result = json.dumps(report, indent=2) + "\n"
    (RUN / "OTHELLO_PARITY167.json").write_text(result)
    print(result, end="")


if __name__ == "__main__":
    main()
