"""Origin172 GPU worker helpers supporting Tier-(1, 12, 48) CUDA graphs and arbitrary Reader checkpoints."""

from pathlib import Path
import torch

from common172 import CKPT_COMBO171, CKPT_SMALL, CKPT_WIDE, digest
from worker170 import DeployWide170, SocketGpuServer170, Worker170, load_checkpoint
from worker171 import DeployReader171, load_checkpoint_file

DEFAULT_BATCH_TIERS_172 = (1, 12, 48)


def make_worker172(
    net, lane: str, probe: dict, batch_tiers=DEFAULT_BATCH_TIERS_172
) -> Worker170:
    """Create a persistent Worker170 configured with Origin172 Tier-(1, 12, 48) static CUDA graphs."""
    return Worker170(net, lane, probe, batch_tiers=batch_tiers)


__all__ = [
    "CKPT_COMBO171",
    "CKPT_SMALL",
    "CKPT_WIDE",
    "DEFAULT_BATCH_TIERS_172",
    "DeployReader171",
    "DeployWide170",
    "SocketGpuServer170",
    "Worker170",
    "digest",
    "load_checkpoint",
    "load_checkpoint_file",
    "make_worker172",
]
