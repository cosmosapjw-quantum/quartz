"""C01: Verify all 220 historical evidence inputs (verify168/169/170/171/172),
pin baseline binary/checkpoints/GPU state, and verify frozen PRODUCTION_GATES_SPEC.json."""

import json
import subprocess
import sys
from pathlib import Path

from common173 import (
    BASE172_BIN,
    CKPT_COMBO171,
    CKPT_SMALL,
    CKPT_WIDE,
    D,
    DOC168,
    DOC169,
    DOC170,
    DOC171,
    DOC172,
    PROD_SPEC,
    ROOT,
    digest,
)


def main():
    replays = {}
    for name, script in (
        ("verify168", DOC168 / "verify168.py"),
        ("verify169", DOC169 / "verify169.py"),
        ("verify170", DOC170 / "verify170.py"),
        ("verify171", DOC171 / "verify171.py"),
        ("verify172", DOC172 / "verify172.py"),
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
    restore172 = json.loads(
        Path(
            "/mnt/extdrive/QuartzResearch/quartz_origin172_backups/RESTORE172.json"
        ).read_text()
    )
    spec = json.loads(PROD_SPEC.read_text())
    assert list(spec["gates"].keys()) == [f"G_PROD_{i:02d}" for i in range(1, 9)]

    baseline = {
        "schema": "origin173_baseline/v1",
        "origin_readme_commit": "15f3a198",
        "origin169_commit": "4f2432294b7d32d5e6fd49d37c9f84a053f6da8e",
        "origin170_commit": "9ac6bf2d8b84ca125c47c24f1c205ab42e2a2417",
        "origin171_commit": "ad9d5e255e3a32468c7f89394b887ebb2a843f33",
        "audited_base_commit": "aa2e1332ad672907ab765244f3516be2a561b5a1",
        "origin172_commit": "db9489446a1c32cfa7453cb148183d522ffba5d8",
        "baseline172_binary_sha256": digest(BASE172_BIN),
        "production_gates_spec_sha256": digest(PROD_SPEC),
        "gates_registered": list(spec["gates"].keys()),
        "checkpoints": {
            "small_128k": {"path": str(CKPT_SMALL), "sha256": digest(CKPT_SMALL)},
            "wide_169": {"path": str(CKPT_WIDE), "sha256": digest(CKPT_WIDE)},
            "combo_171": {"path": str(CKPT_COMBO171), "sha256": digest(CKPT_COMBO171)},
        },
        "gpu": gpu,
        "replays": replays,
        "restore172_bundle_sha256": restore172["bundle_sha256"],
        "restore172_raw_sha256": restore172["raw_sha256"],
        "initial_production_status": "HOLD_UNTIL_ALL_8_GATES_AND_AUDIT_PASS",
    }
    (D / "baseline.json").write_text(json.dumps(baseline, indent=2) + "\n")
    print("C01 DONE: 220 historical inputs verified + baseline.json written.")


if __name__ == "__main__":
    main()
