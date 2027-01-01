#!/usr/bin/env python3
"""C02 build receipt: copy the release executable built from the working tree into RUN/native162 and record it.
usage: build162.py  (after `cargo build --release --target-dir RUN/cargo_target162`)"""

import json
import shutil
import subprocess

import common162 as C

RUN = C.RUN


def main():
    src = RUN / "cargo_target162" / "release" / "mcts_demo"
    dst = RUN / "native162" / "mcts_demo162"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    start = int((RUN / "logs" / "build162.start").read_text())
    end = int((RUN / "logs" / "build162.end").read_text())
    changed = [
        line
        for line in subprocess.check_output(
            ["git", "status", "--short", "--", "src"], cwd=C.ROOT, text=True
        ).splitlines()
    ]
    value = dict(
        schema="origin162_build/v1",
        command="cargo build --release -j 12 --target-dir RUN/cargo_target162",
        exit=0,
        head=C.git("rev-parse", "HEAD"),
        path=str(dst),
        sha256=C.sha(dst),
        rustc=subprocess.check_output(["rustc", "--version"], text=True).strip(),
        wall_seconds=end - start,
        working_tree_changes="; ".join(changed),
        changed_sources_sha256={
            p: C.sha(C.ROOT / p)
            for p in (
                "src/mcts/tt.rs",
                "src/mcts/tie162.rs",
                "src/mcts/memory154.rs",
                "src/mcts/mod.rs",
            )
        },
        note="build cost is engineering, typed separately from science compute; deps reused from a copy of cargo_target161",
    )
    C.write(RUN / "native162" / "BUILD162.json", value)
    print("BUILD162", json.dumps(value)[:600])


if __name__ == "__main__":
    main()
