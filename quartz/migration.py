"""Version migration & checkpoint/protocol verification CLI (`quartz-migrate`).

Provides:
- ``--check-checkpoint <path>``: validates PyTorch checkpoint schema,
  ``model_state_dict`` finiteness, parameter count, and SHA-256 digest without
  mutating the file.
- ``--verify-protocol <dir>``: validates a campaign directory's ``protocol.json``
  and reports its Stockfish binary pin / migration state (SF16 legacy vs SF19).
- ``--migrate-campaign``: invokes the read-only-source SF16 -> SF19 migration
  implemented in ``tools.v13.a10_migrate`` (refuses in-place overwrites).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

from quartz import chess_stockfish as csf


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_checkpoint(path: Path) -> dict[str, Any]:
    import torch

    if not path.is_file() or path.is_symlink():
        raise ValueError(f"checkpoint not found or symlink: {path}")
    sha = _sha256_file(path)
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(obj, dict) or "model_state_dict" not in obj:
        raise ValueError("checkpoint must be a dict containing 'model_state_dict'")
    sd = obj["model_state_dict"]
    if not isinstance(sd, dict) or not sd:
        raise ValueError("empty model_state_dict")
    n_params = 0
    nonfinite = []
    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            raise ValueError(f"non-tensor entry in model_state_dict: {k}")
        n_params += int(v.numel())
        if v.is_floating_point() and not bool(torch.isfinite(v).all().item()):
            nonfinite.append(k)
    if nonfinite:
        raise ValueError(f"non-finite tensors in checkpoint: {nonfinite[:5]}")
    return dict(
        schema="quartz-checkpoint-check-v1",
        path=str(path),
        sha256=sha,
        has_cfg=("cfg" in obj),
        tensor_count=len(sd),
        param_count=n_params,
        all_finite=True,
        ok=True,
    )


def verify_protocol(campaign_dir: Path) -> dict[str, Any]:
    proto_path = campaign_dir / "protocol.json"
    if not proto_path.is_file() or proto_path.is_symlink():
        raise ValueError(f"missing protocol.json: {proto_path}")
    proto = json.loads(proto_path.read_text(encoding="utf-8"))
    if not isinstance(proto, dict):
        raise ValueError("protocol.json must be a JSON object")
    sf_sha = proto.get("sf")
    if sf_sha == csf.STOCKFISH_16_LEGACY_SHA256:
        status = "LEGACY_SF16_REQUIRES_MIGRATION"
    elif sf_sha == csf.STOCKFISH_19_SHA256:
        status = "SF19_CURRENT"
    else:
        status = "OTHER_OR_UNPINNED"
    return dict(
        schema="quartz-protocol-check-v1",
        campaign_dir=str(campaign_dir),
        protocol_sha256=_sha256_file(proto_path),
        protocol_schema=proto.get("schema"),
        sf_sha256=sf_sha,
        sf_version=proto.get("sf_version"),
        effective_anchor_elo=proto.get("effective_anchor_elo"),
        status=status,
        ok=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check-checkpoint", type=Path, help="Verify checkpoint integrity & finiteness")
    group.add_argument("--verify-protocol", type=Path, help="Inspect campaign protocol.json SF pin")
    group.add_argument("--migrate-campaign", action="store_true", help="Run explicit SF16 -> SF19 migration")
    parser.add_argument("--src", default="a9_engine01")
    parser.add_argument("--dst", default="a10_sf19_engine01")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        if args.check_checkpoint is not None:
            res = check_checkpoint(args.check_checkpoint)
        elif args.verify_protocol is not None:
            res = verify_protocol(args.verify_protocol)
        else:
            from tools.v13 import a10_migrate

            mig_argv = ["--src", args.src, "--dst", args.dst]
            if args.execute:
                mig_argv.append("--execute")
            if args.report is not None:
                mig_argv.extend(["--report", str(args.report)])
            return a10_migrate.main(mig_argv)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
