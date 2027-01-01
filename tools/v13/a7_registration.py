"""Exercise the sealed F1 registration in isolated processes and directories.
Neither the test nor its injected storage failure writes to a live campaign.
"""

from pathlib import Path
import tempfile
import os
import sys
import signal
import subprocess
import json
import errno
from unittest.mock import patch
import torch
from .a7_confirm import FIX
from .a7_study import read
from .a7_recovery import publish
from .dev_replay import require, digest
from .a6_cycle import pe

BASE = FIX / "round-00001"


def simulate(local, mirror, point):
    torch.cuda.set_per_process_memory_fraction(0.38)
    state = torch.load(BASE / "model.pt", weights_only=True, map_location="cpu")
    sums = sum(
        float(t.cuda().float().square().sum().item())
        for t in state["model_state_dict"].values()
    )
    require(sums > 0, "CUDA reload")
    ledger = read(BASE / "ledger.json")
    attempt = ledger["attempts"][0]
    expected = pe.campaign(**ledger)["attempts"][0]
    require(
        digest(BASE / "model.pt") == attempt["candidate"]
        and expected == read(BASE / "summary.json")["panel"],
        "F1 binding",
    )
    stamp = pe.registration(
        **{k: v for k, v in ledger.items() if k != "attempts"},
        **{k: v for k, v in attempt.items() if k != "rows"},
    )
    require(stamp == expected["registration"], "stamp")
    for j, root in enumerate((local, mirror)):
        if point == f"before{j}":
            os.kill(os.getpid(), signal.SIGKILL)
        publish(root / "registration-00001.json", dict(registration=stamp))
        if point == f"after{j}":
            os.kill(os.getpid(), signal.SIGKILL)
    return stamp


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        simulate(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
        raise RuntimeError("missed interruption")
    rows = []
    for point, expected in [
        ("before0", 0),
        ("after0", 1),
        ("before1", 1),
        ("after1", 2),
    ]:
        with (
            tempfile.TemporaryDirectory(dir=os.environ["A7"]) as a,
            tempfile.TemporaryDirectory(dir=os.environ["R7"]) as b,
        ):
            u, v = Path(a), Path(b)
            require(u.stat().st_dev != v.stat().st_dev, "two disks")
            r = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "tools.v13.a7_registration",
                    "--worker",
                    a,
                    b,
                    point,
                ]
            )
            require(
                r.returncode == -signal.SIGKILL
                and sum(len(list(d.glob("registration-*.json"))) for d in (u, v))
                == expected,
                "publication boundary",
            )
            stamp = simulate(u, v, None)
            require(
                (u / "registration-00001.json").read_bytes()
                == (v / "registration-00001.json").read_bytes(),
                "replica",
            )
            path = u / "summary.json"
            original = read(BASE / "summary.json")
            with patch(
                "os.fsync", side_effect=OSError(errno.ENOSPC, "injected full disk")
            ):
                try:
                    publish(path, original)
                except OSError as error:
                    require(
                        error.errno == errno.ENOSPC and not path.exists(),
                        "partial publish",
                    )
                else:
                    raise AssertionError("missed fault")
            publish(path, original)
            publish(path, dict(original, fit=dict(original["fit"], time=0.0)))
            require(read(path) == original, "duration collision")
            rows.append(
                dict(
                    point=point,
                    visible=expected,
                    signal=r.returncode,
                    stamp=stamp,
                    enospc="injected_fsync",
                    receipt=digest(path),
                )
            )
            print(point, stamp, flush=True)
    (Path(os.environ["A7"]) / "registration.json").write_text(
        json.dumps(rows, indent=2)
    )


if __name__ == "__main__":
    main()
