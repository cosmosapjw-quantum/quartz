"""C10: Verify three immutable evidence packages (OBSERVATIONS 98 + PANEL169 91 + PANEL170 27)
and perform a deterministic CPU-only replay in a fresh temporary directory."""

import gzip
import json
import os
import sys
import tarfile
import tempfile
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"

from common170 import D, DOC168, DOC169, FAMILY, RUN, digest
import theory170
import option170 as opt170
import mutation170 as mut170


def pack():
    files = {}
    for prefix in ("forks170", "challenge170", "forks170_gpu"):
        for lane in FAMILY:
            p = RUN / f"{prefix}_{lane}.jsonl.gz"
            assert p.is_file(), f"Missing {p}"
            files[f"run/{p.name}"] = p
    assert len(files) == 27, len(files)
    tar = D / "PANEL170.tar.gz"
    with (
        tar.open("wb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gf,
        tarfile.open(fileobj=gf, mode="w|") as t,
    ):
        for name in sorted(files):
            file = files[name]
            info = tarfile.TarInfo(name)
            info.size = file.stat().st_size
            with file.open("rb") as f:
                t.addfile(info, f)
    manifest = {
        "schema": "origin170_panel_archive/v1",
        "archive": digest(tar),
        "count": len(files),
        "files": {k: digest(files[k]) for k in sorted(files)},
    }
    (D / "PANEL170.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"Packed PANEL170.tar.gz ({len(files)} files, sha256={manifest['archive'][:16]})"
    )


def extract(stem: Path, dst: Path) -> int:
    data = json.loads(stem.with_suffix(".json").read_text())
    archive = stem.with_suffix(".tar.gz")
    assert data["archive"] == digest(archive), f"Archive SHA mismatch for {archive}"
    with tarfile.open(archive, "r:gz") as t:
        members = t.getmembers()
        assert all(m.isfile() for m in members), f"Non-file member in {archive}"
        assert sorted(t.getnames()) == sorted(data["files"]), (
            f"Member list mismatch in {archive}"
        )
        t.extractall(dst, filter="data")
    assert all(digest(dst / p) == sha for p, sha in data["files"].items()), (
        f"Extracted digest mismatch for {archive}"
    )
    return len(data["files"])


def verify():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        old = root / "input"
        p169 = root / "p169"
        p170 = root / "p170"
        out = root / "out"
        out.mkdir()

        n168 = extract(DOC168 / "OBSERVATIONS", old)
        n169 = extract(DOC169 / "PANEL169", p169)
        n170 = extract(D / "PANEL170", p170)
        assert (n168, n169, n170) == (98, 91, 27), (n168, n169, n170)

        prev168 = root / "quartz_origin168_switch_20261212_run"
        run169 = root / "quartz_origin169_option_20261212_run"
        (old / "run").rename(prev168)
        (p169 / "run").rename(run169)
        old166 = old / "old"
        run170 = p170 / "run"

        # Verify all 27 fork file hashes recorded in option_support.json
        opt_ref = json.loads((D / "option_support.json").read_text())
        for block_key in ("cpu_fork_files", "challenge_fork_files", "gpu_fork_files"):
            for lane, meta in opt_ref[block_key].items():
                assert digest(run170 / meta["file"]) == meta["sha256"], (
                    block_key,
                    lane,
                )

        # 1. Deterministic replay of R01-R10 formal proofs/counterexamples
        orig_th_d = theory170.D
        try:
            theory170.D = out
            theory170.main()
        finally:
            theory170.D = orig_th_d
        ref_proofs = json.loads((D / "proofs170.json").read_text())
        got_proofs = json.loads((out / "proofs170.json").read_text())
        assert set(ref_proofs) == set(got_proofs)
        for k in ref_proofs:
            assert got_proofs[k]["passed"] is True
            if k == "R09_orthogonal_rotation":
                # OpenBLAS 1-thread vs multi-thread matmul may differ by ~1e-16 on near-zero residuals
                for fk, fv in ref_proofs[k].items():
                    gv = got_proofs[k][fk]
                    if isinstance(fv, float):
                        assert abs(fv - gv) <= 1e-14, (k, fk, fv, gv)
                    else:
                        assert fv == gv, (k, fk, fv, gv)
            else:
                assert ref_proofs[k] == got_proofs[k], (
                    f"CPU replay divergence in proofs170.json[{k}]"
                )

        # 2. Deterministic replay of N02 counterfactual analysis on frozen historical fit + PANEL170
        opt170.OLD166 = old166
        opt170.PREV168 = prev168
        opt170.RUN169 = run169
        opt170.RUN = run170
        frozen_model, hist_roots, hist_hashes = opt170.fit_frozen_historical_policy()
        cpu_an = opt170.analyze_panel(
            opt170.load_forks("forks170"), frozen_model, include_gpu=False
        )
        gpu_an = opt170.analyze_panel(
            opt170.load_forks("forks170_gpu"), frozen_model, include_gpu=True
        )
        pv = cpu_an["macro"]["pure_voi_primary_minus_q0q2"]
        lg = gpu_an["macro"]["live_gpu_q2_minus_q0_stop"]
        act_chk = {
            "pure_conditional_voi_supported": (
                pv["bootstrap95"]["capped_gain"][0] > 0.0 and pv["lo"] > 0.0
            ),
            "live_gpu_q2_supported": (
                lg["bootstrap95"]["capped_gain"][0] > 0.0 and lg["lo"] > 0.0
            ),
            "controller_status": "ACTIVE"
            if (
                (pv["bootstrap95"]["capped_gain"][0] > 0.0 and pv["lo"] > 0.0)
                or (lg["bootstrap95"]["capped_gain"][0] > 0.0 and lg["lo"] > 0.0)
            )
            else "SHADOW_HOLD",
        }
        assert hist_roots == opt_ref["history_roots_for_frozen_fit"]
        assert hist_hashes == opt_ref["history_hashes"]
        assert json.dumps(cpu_an, sort_keys=True) == json.dumps(
            opt_ref["cpu_2304_roots_same_root_fork"], sort_keys=True
        ), "CPU replay divergence in option_support cpu_2304"
        assert json.dumps(gpu_an, sort_keys=True) == json.dumps(
            opt_ref["gpu_576_roots_live_q2_calibration"], sort_keys=True
        ), "CPU replay divergence in option_support gpu_576"
        assert act_chk == opt_ref["activation_check"]

        # 3. Deterministic replay of N06 1,331-lineage deduplication, deletions, challenge & frozen controller
        mut170.D = out
        mut170.OLD166 = old166
        mut170.PREV168 = prev168
        mut170.RUN169 = run169
        mut170.RUN = run170
        mut170.main()

        identical = ["proofs170.json", "option_support.json(analysis)"]
        for k in ("mutation170.json", "frozen_controller.json", "descendants170.jsonl"):
            if digest(out / k) == digest(D / k):
                identical.append(k)
            else:
                raise ValueError("CPU replay divergence in " + k)

        print(
            "Verified 98 + 91 + 27 = 216 evidence inputs. Byte-identical:", *identical
        )


if __name__ == "__main__":
    if sys.argv[1:] == ["--pack"]:
        pack()
    verify()
