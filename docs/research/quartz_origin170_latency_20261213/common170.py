"""Origin170 paths, constants, and shared hashing helpers."""

from pathlib import Path
import hashlib
import os
import sys

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
DOC169 = D.parent / "quartz_origin169_option_20261212"
DOC168 = D.parent / "quartz_origin168_switch_20261212"
DOC167 = D.parent / "quartz_origin167_gate_remediation_20261209"
DOC166 = D.parent / "quartz_origin166_coevol_arch_20261208"
DOC165 = D.parent / "quartz_origin165_abinitio_komi_v5eb_20261208"

for p in (str(DOC169), str(DOC168), str(DOC167), str(DOC166)):
    if p not in sys.path:
        sys.path.append(p)

RUN = Path(os.environ.get("Q170_RUN", str(ROOT) + "_run"))
RUN169 = Path(
    os.environ.get("Q170_RUN169", ROOT.parent / "quartz_origin169_option_20261212_run")
)
PREV168 = Path(
    os.environ.get("Q170_PREV168", ROOT.parent / "quartz_origin168_switch_20261212_run")
)
OLD166 = Path(
    os.environ.get(
        "Q170_OLD166", ROOT.parent / "quartz_origin166_coevol_arch_run_20261208"
    )
)
RUN167 = Path(
    os.environ.get(
        "Q170_RUN167", ROOT.parent / "quartz_origin167_gate_remediation_run_20261209"
    )
)
BK = Path("/mnt/extdrive/QuartzResearch/quartz_origin170_backups")
EXT_RT = Path(
    "/home/cosmosapjw/quantum/research/quartz_current_data_20261205/data/external_assets/runtime"
)

BIN = Path(os.environ.get("Q170_BIN", str(RUN / "target/release/mcts_demo")))
BASE169_BIN = RUN / "baseline169"
BASE168_BIN = RUN / "baseline168"
CKPT_SMALL = PREV168 / "model_168_1_event.pt"
CKPT_WIDE = RUN / "fit_0_1691_fixed_1.pt"

FAMILY = {
    "tictactoe": "tictactoe",
    "othello6": "othello",
    "othello8": "othello",
    "gravity_connect4": "connect4",
    "hex5": "hex",
    "chess": "chess",
    "gomoku7": "gomoku",
    "gomoku15_omok": "gomoku",
    "go9_cn": "go",
}

LANE_ID = {
    "tictactoe": 1,
    "othello6": 2,
    "othello8": 3,
    "gravity_connect4": 4,
    "hex5": 5,
    "chess": 6,
    "gomoku7": 7,
    "gomoku15_omok": 8,
    "go9_cn": 9,
}

ID_TO_LANE = {v: k for k, v in LANE_ID.items()}
LARGE_LANES = ("chess", "gomoku15_omok", "go9_cn")


def digest(path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
