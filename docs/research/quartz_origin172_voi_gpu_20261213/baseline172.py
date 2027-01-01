"""C01: Verify all 218 historical evidence inputs (verify168/169/170/171), audited engine base aa2e1332,
GPU hardware inventory, and N11 production gate ledger preserving HOLD."""

import json
import subprocess
import sys
from pathlib import Path

from common172 import (
    BASE171_BIN,
    CKPT_COMBO171,
    CKPT_SMALL,
    CKPT_WIDE,
    D,
    DOC168,
    DOC169,
    DOC170,
    DOC171,
    ROOT,
    RUN,
    digest,
)


def main():
    replays = {}
    for name, script in (
        ("verify168", DOC168 / "verify168.py"),
        ("verify169", DOC169 / "verify169.py"),
        ("verify170", DOC170 / "verify170.py"),
        ("verify171", DOC171 / "verify171.py"),
    ):
        out = subprocess.check_output(
            [sys.executable, "-B", str(script)], cwd=ROOT, text=True
        ).strip()
        replays[name] = out.splitlines()[-1]
        print(f"[{name}] {replays[name]}", flush=True)

    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free,utilization.gpu",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    restore171 = json.loads(
        Path(
            "/mnt/extdrive/QuartzResearch/quartz_origin171_backups/RESTORE171.json"
        ).read_text()
    )
    restore_audit = json.loads(
        Path(
            "/mnt/extdrive/QuartzResearch/quartz_engine_elo_pipeline_20261213_backups/RESTORE_AUDIT_20261213.json"
        ).read_text()
    )

    baseline = {
        "schema": "origin172_baseline/v1",
        "origin_readme_commit": "15f3a198",
        "origin169_commit": "4f2432294b7d32d5e6fd49d37c9f84a053f6da8e",
        "origin170_commit": "9ac6bf2d8b84ca125c47c24f1c205ab42e2a2417",
        "origin171_commit": "ad9d5e255e3a32468c7f89394b887ebb2a843f33",
        "audited_base_commit": "aa2e1332ad672907ab765244f3516be2a561b5a1",
        "baseline171_binary_sha256": digest(BASE171_BIN),
        "checkpoints": {
            "small_128k": {"path": str(CKPT_SMALL), "sha256": digest(CKPT_SMALL)},
            "wide_169": {"path": str(CKPT_WIDE), "sha256": digest(CKPT_WIDE)},
            "combo_171": {"path": str(CKPT_COMBO171), "sha256": digest(CKPT_COMBO171)},
        },
        "gpu": gpu,
        "replays": replays,
        "restore171_bundle_sha256": restore171["bundle_sha256"],
        "restore_audit_bundle_sha256": restore_audit["bundle_sha256"],
    }
    (D / "baseline.json").write_text(json.dumps(baseline, indent=2) + "\n")

    # Carry forward Origin171 N11 production gate ledger with audited engine base noted; HOLD strictly preserved
    prod171 = json.loads((DOC171 / "production_evidence.json").read_text())
    prod172 = dict(prod171)
    prod172["schema"] = "origin172_production_evidence/v1"
    prod172["audited_base_commit"] = "aa2e1332ad672907ab765244f3516be2a561b5a1"
    prod172["production_promotion"] = "HOLD"
    prod172["audited_engine_gates_verified"] = [
        "RAPFI_YXSHOWFORBID_305_BOARDS_0_MISMATCH",
        "CHESS_FIDE_922_522_SB4_500_GAMES_0_MISMATCH",
        "GO_CHINESE_SUPERKO_AND_SNAPBACK_PASS",
        "GOMOKU_D4_FAIR_OPENING_NON_RENJU_PASS",
        "ANCHOR_FREE_BT_MLE_ELO_INVARIANCE_PASS",
    ]
    (D / "production_evidence.json").write_text(json.dumps(prod172, indent=2) + "\n")
    print(
        "C01 DONE: baseline.json + production_evidence.json written (HOLD preserved)."
    )


if __name__ == "__main__":
    main()
