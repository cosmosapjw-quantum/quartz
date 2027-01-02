"""
QUARTZ — Calibrated Metacontroller for Neural MCTS
===================================================

A research-grade AlphaZero training framework with:
- QUARTZ adaptive search controller (6 modes)
- Game-agnostic board encoders (Gomoku, Go, Chess)
- Frozen-panel internal Elo and a separate legacy two-agent promotion gate
- ONNX export/inference for deployment
- Auto GPU detection (CUDA, ROCm, Metal)
- 3-tier self-play architecture (Rust MCTS / Rust+NN / Python TreeMCTS)
"""

__version__ = "1.3.0"

from .encoders import (
    GameEncoder,
    GomokuEncoder,
    GoEncoder,
    ChessEncoder,
    get_encoder,
    ENCODERS,
)

from .onnx_support import (
    export_onnx,
    OnnxPredictor,
    OnnxModelWrapper,
)

from .gpu_detect import (
    detect_gpu,
    recommend_install,
    GpuInfo,
)


def evaluate_panel(*, campaign=False, **ledger):
    """Default internal evaluation. Reject incomplete records without falling back."""
    from . import panel_elo

    if type(campaign) is not bool:
        raise ValueError("campaign must be a boolean")
    return (panel_elo.campaign if campaign else panel_elo.rate_panel)(**ledger)


def evaluate_multiparty(*, campaign=False, **ledger):
    """Zero-hyperparameter game-agnostic multi-party Elo & sequential promotion."""
    from . import multiparty_elo

    return multiparty_elo.evaluate_multiparty(campaign=campaign, **ledger)


__all__ = [
    "evaluate_panel",
    "evaluate_multiparty",
    "GameEncoder",
    "GomokuEncoder",
    "GoEncoder",
    "ChessEncoder",
    "get_encoder",
    "ENCODERS",
    "export_onnx",
    "OnnxPredictor",
    "OnnxModelWrapper",
    "detect_gpu",
    "recommend_install",
    "GpuInfo",
    "encoders",
    "onnx_support",
    "gpu_detect",
]
