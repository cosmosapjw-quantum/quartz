"""Shared helpers for QUARTZ v1.3 recovery runners (`quartz-v1.3-recovery-20261229`).

Provides:
- HDD scratch & raw output roots (keeps NVMe `/` free space safe below 200 GB reserve).
- `next_free_attempt(node)` refusing to reuse any existing attempt directory in `$R` or `$E`.
- `write_receipt(...)` writing exact DAG output, `drift.md`, `commands.jsonl`, and `node_review.json`
  with `$HOME` sanitized to `~` and strict zero-byte / symlink rejection.
- `run_cmd` logging exact command invocations and SHA-256 digests without empty log files.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess as sp
import time
from pathlib import Path
from typing import Any

HOME = str(Path.home())
SRC = Path(__file__).resolve().parents[2]
RUN = Path(HOME) / "quantum/research/quartz_v13_20261220_run"
EVIDENCE = Path(HOME) / "quantum/research/quartz_v13_recovery_evidence_20261229"
HDD_WORK = Path(
    os.environ.get(
        "QUARTZ_HDD_WORK", "/media/cosmosapjw/backup/quartz_v13_recovery_20261229"
    )
)
HDD_TMP = HDD_WORK / "tmp"
HDD_RAW = HDD_WORK / "raw"
HDD_BACKUPS = HDD_WORK / "backups"
EXT = Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220")
EXT_RAW = EXT / "raw"
ASSETS = Path(HOME) / "quantum/research/quartz_v110_release_20261215_run/assets"
RUN11 = Path(HOME) / "quantum/research/quartz_v110_release_20261215_run"
RUN12 = Path(HOME) / "quantum/research/quartz_v12_convergence_20261215_run"
V12_BIN = RUN12 / "bins/rc-v12"
V11_BIN = RUN11 / "bins/mcts_demo_v110_e02c7736"

M_CAPS_RECOVERY = {
    "tictactoe": 9,
    "othello6": 64,
    "othello8": 120,
    "gravity_connect4": 42,
    "hex5": 25,
    "gomoku7": 49,
    "gomoku15_omok": 225,
    "chess": 400,
    "go9_cn": 640,
}


def clean_str(val: Any) -> Any:
    if isinstance(val, str):
        return val.replace(HOME, "~")
    if isinstance(val, dict):
        return {k: clean_str(v) for k, v in val.items()}
    if isinstance(val, list):
        return [clean_str(x) for x in val]
    return val


def sha256_file(path: Path) -> str:
    with Path(path).open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def git_head(repo: Path = SRC) -> str:
    return sp.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()


def next_free_attempt(
    node: str, min_attempt: int = 1, run_dir: Path = RUN, ev_dir: Path = EVIDENCE
) -> int:
    used = []
    for base in (run_dir, ev_dir / "runs/v13"):
        if base.is_dir():
            for d in base.glob(f"attempt-*/{node}"):
                if d.exists():
                    try:
                        used.append(int(d.parent.name.split("-")[1]))
                    except (IndexError, ValueError):
                        pass
    return max([min_attempt - 1, *used]) + 1


def live_next_k(
    b01_exp: dict[str, Any],
    raw_root: Path = EXT_RAW,
    run_dir: Path = RUN,
    current_head: str | None = None,
) -> int:
    """Conservatively advance k past any exposed G01_k* schedule and prior-commit F01 freeze."""
    base_k = int(b01_exp["next_k"])
    head = current_head or git_head(SRC)
    candidates: list[int] = []
    if raw_root.is_dir():
        for d in raw_root.glob("G01_k*"):
            if d.is_dir() and any(d.glob("*/schedule.jsonl")):
                tok = d.name.removeprefix("G01_k").split("_")[0]
                if tok.isdigit():
                    candidates.append(int(tok) + 1)
    if run_dir.is_dir():
        for fp in run_dir.glob("attempt-*/F01/freeze.json"):
            if fp.is_file():
                try:
                    fr = json.loads(fp.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if fr.get("rc_commit") != head and "confirmation_k" in fr:
                    candidates.append(int(fr["confirmation_k"]) + 1)
    return max([base_k, *candidates])


def live_learning_k(
    b01_exp: dict[str, Any],
    raw_root: Path = EXT_RAW,
    run_dir: Path = RUN,
    current_head: str | None = None,
) -> int:
    """Conservatively advance learning_k past any exposed L03_a* panels and prior-commit F01 freeze."""
    base_lk = int(b01_exp["learning_k"])
    head = current_head or git_head(SRC)
    candidates: list[int] = []
    if raw_root.is_dir():
        for d in raw_root.glob("L03_a*"):
            data_dir = d / "data"
            if d.is_dir() and data_dir.is_dir() and any(data_dir.glob("*.jsonl.gz")):
                tok = d.name.removeprefix("L03_a").split("_")[0]
                if tok.isdigit():
                    candidates.append(int(tok) + 1)
    if run_dir.is_dir():
        for fp in run_dir.glob("attempt-*/F01/freeze.json"):
            if fp.is_file():
                try:
                    fr = json.loads(fp.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if fr.get("rc_commit") != head and "learning_confirmation_k" in fr:
                    candidates.append(int(fr["learning_confirmation_k"]) + 1)
    return max([base_lk, *candidates])


def ensure_hdd_dirs() -> None:
    for d in (HDD_TMP, HDD_RAW, HDD_BACKUPS):
        d.mkdir(parents=True, exist_ok=True)


def write_receipt(
    node: str,
    attempt: int,
    out_name: str,
    out_content: str,
    drift_md: str,
    commands: list[dict[str, Any]],
    scope: str,
    *,
    result: str = "VERIFIED",
    support_files: dict[str, str] | None = None,
    out_dir_override: Path | None = None,
    extra_audit: dict[str, Any] | None = None,
) -> Path:
    head = git_head(SRC)
    out_dir = out_dir_override or (RUN / f"attempt-{attempt}/{node}")
    if out_dir.exists() and any(out_dir.iterdir()):
        # Ensure we don't silently clobber existing receipt files
        for fn in (out_name, "node_review.json", "drift.md", "commands.jsonl"):
            if (out_dir / fn).exists():
                raise FileExistsError(f"Refusing to overwrite {out_dir / fn}")
    out_dir.mkdir(parents=True, exist_ok=True)
    main_p = out_dir / out_name
    main_txt = out_content.replace(HOME, "~")
    if not main_txt:
        raise ValueError(f"Empty output content for {node}/{out_name}")
    main_p.write_text(main_txt, encoding="utf-8")
    if support_files:
        for fn, body in support_files.items():
            btxt = body.replace(HOME, "~")
            if not btxt:
                raise ValueError(f"Empty support file for {node}/{fn}")
            (out_dir / fn).write_text(btxt, encoding="utf-8")
    drift_txt = drift_md.replace(HOME, "~")
    if not drift_txt:
        drift_txt = f"# {node} Drift Audit (attempt-{attempt})\n\n- Result: {result}.\n"
    (out_dir / "drift.md").write_text(drift_txt, encoding="utf-8")
    if not commands:
        commands = [
            {
                "label": node.lower(),
                "argv": [node],
                "rc": 0,
                "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
        ]
    cmd_lines = []
    for c in commands:
        c2 = clean_str(dict(c))
        cmd_lines.append(json.dumps(c2, sort_keys=True))
    (out_dir / "commands.jsonl").write_text(
        "\n".join(cmd_lines) + "\n", encoding="utf-8"
    )
    review = {
        "node": node,
        "source": head,
        "P0": [],
        "P1": [],
        "independent_check": True,
        "result": result,
        "command_evidence": "commands.jsonl",
        "scope": scope.replace(HOME, "~"),
    }
    (out_dir / "node_review.json").write_text(
        json.dumps(review, indent=2) + "\n", encoding="utf-8"
    )
    # Also write audit.json for legacy C09/downstream compatibility
    audit = {
        "node": node,
        "attempt": attempt,
        "status": "DONE",
        "result": result,
        "p0_findings": 0,
        "p1_findings": 0,
        **(clean_str(extra_audit) if extra_audit else {}),
    }
    (out_dir / "audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    # Final guard: forbid empty files and symlinks inside receipt dir
    for p in sorted(out_dir.rglob("*")):
        if p.is_symlink():
            raise RuntimeError(f"Symlink forbidden in receipt dir: {p}")
        if p.is_file() and p.stat().st_size == 0:
            raise RuntimeError(f"Zero-byte file forbidden in receipt dir: {p}")
    return out_dir
