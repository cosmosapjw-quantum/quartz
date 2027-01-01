"""Origin169 paths. Every generated run lives outside the source checkout."""

from pathlib import Path
import os, sys, hashlib

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
DOC168 = D.parent / "quartz_origin168_switch_20261212"
sys.path.insert(0, str(DOC168))
RUN = Path(os.environ.get("Q169_RUN", str(ROOT) + "_run"))
OLD = Path(
    os.environ.get(
        "Q169_OLD", ROOT.parent / "quartz_origin166_coevol_arch_run_20261208"
    )
)
PREV = Path(
    os.environ.get("Q169_PREV", ROOT.parent / "quartz_origin168_switch_20261212_run")
)
BIN = RUN / "target/release/mcts_demo"
from generate168 import FAMILY


def digest(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
