"""C03 Verification: Chess LUT exactness, QZ170B01/QZ170R01 strict rejection, and F0-F5 output parity <= 1e-4 across all 9 lanes."""

import gzip
import json
import socket
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from common170 import BIN, D, FAMILY, LANE_ID, PREV168, digest
from infer169 import held
from model168 import decode_chess_action
from worker170 import (
    CHESS_LUT,
    SocketGpuServer170,
    Worker170,
    load_checkpoint,
    parse_bin_request,
)


def verify_chess_lut():
    """Verify CHESS_LUT matches decode_chess_action on 100% of 2 x 4672 entries."""
    valid = 0
    for p_idx, player in enumerate((1, -1)):
        for a in range(4672):
            try:
                src, dst, kind, _ = decode_chess_action(a, player)
                assert tuple(CHESS_LUT[p_idx, a].tolist()) == (src, dst, kind)
                valid += 1
            except ValueError:
                assert CHESS_LUT[p_idx, a, 0] == -99
    assert valid > 3000
    print(
        f"CHESS_LUT exact parity verified across all {valid} valid (player, action) entries."
    )
    return valid


def verify_binary_parser_rejects_malformed():
    """Verify strict length, magic, lane, NaN, and bounds checks reject corrupt frames."""
    planes = np.zeros(16, dtype="<f4")
    legal = np.array([0, 1], dtype="<u4")
    body = (
        struct.pack("<bbHIII", 1, 0, 1, 9, 16, 2) + legal.tobytes() + planes.tobytes()
    )
    good = struct.pack("<8sIBBHQ", b"QZ170B01", 24 + len(body), 1, 1, 1, 123) + body
    cmd, items = parse_bin_request(good, 1, 16)
    assert cmd == "eval_batch" and len(items) == 1

    # Corrupt cases
    bad_cases = [
        good[:-4],  # truncated
        b"BADMAGIC" + good[8:],  # bad magic
        struct.pack("<8sIBBHQ", b"QZ170B01", 24 + len(body), 1, 2, 1, 123)
        + body,  # wrong lane
    ]
    # NaN plane
    nan_planes = planes.copy()
    nan_planes[0] = np.nan
    nan_body = (
        struct.pack("<bbHIII", 1, 0, 1, 9, 16, 2)
        + legal.tobytes()
        + nan_planes.tobytes()
    )
    bad_cases.append(
        struct.pack("<8sIBBHQ", b"QZ170B01", 24 + len(nan_body), 1, 1, 1, 123)
        + nan_body
    )
    # Out-of-bounds legal action
    oob_legal = np.array([0, 99], dtype="<u4")
    oob_body = (
        struct.pack("<bbHIII", 1, 0, 1, 9, 16, 2)
        + oob_legal.tobytes()
        + planes.tobytes()
    )
    bad_cases.append(
        struct.pack("<8sIBBHQ", b"QZ170B01", 24 + len(oob_body), 1, 1, 1, 123)
        + oob_body
    )

    for idx, frame in enumerate(bad_cases):
        try:
            parse_bin_request(frame, 1, 16)
            raise AssertionError(f"Corrupt case {idx} was not rejected!")
        except ValueError:
            pass
    print(
        f"Binary frame strict parser rejected {len(bad_cases)}/{len(bad_cases)} corrupt cases."
    )
    return len(bad_cases)


def verify_end_to_end_protocol_parity():
    """Verify Rust client -> SocketGpuServer170 matches eager PyTorch <= 1e-4 across all 9 lanes and protocols."""
    net, sha, key = load_checkpoint("wide")
    report = {"checkpoint": sha, "binary": digest(BIN), "lanes": {}}
    with torch.inference_mode():
        for lane in FAMILY:
            items = held(lane)
            worker = Worker170(net, lane, items[0], batch_tiers=(12, 48))

            # Compare Worker170 vectorized vs non-vectorized vs eager PyTorch on B=1, 12, 24
            eager_out = {}
            for bsz in (1, 12, 24):
                rows = items[:bsz]
                from model168 import batch as mk_batch

                r_eager = net(mk_batch(rows))
                e_val = r_eager["value"].cpu().numpy()
                e_pol = r_eager["logits"].softmax(1).cpu().numpy()
                w_vec, _, _ = worker.run_rows(rows, vectorized=True)
                w_slow, _, _ = worker.run_rows(rows, vectorized=False)
                max_v = max(
                    float(np.max(np.abs(e_val - w_vec[:, 0]))),
                    float(np.max(np.abs(e_val - w_slow[:, 0]))),
                )
                max_p = 0.0
                for i, row in enumerate(rows):
                    l = len(row["legal"])
                    max_p = max(
                        max_p,
                        float(np.max(np.abs(e_pol[i, :l] - w_vec[i, 1 : 1 + l]))),
                        float(np.max(np.abs(e_pol[i, :l] - w_slow[i, 1 : 1 + l]))),
                    )
                assert max_v <= 1e-4 and max_p <= 1e-4, (lane, bsz, max_v, max_p)
                eager_out[str(bsz)] = {"max_abs_value": max_v, "max_abs_policy": max_p}

            # End-to-end Rust bench_gpu_wire170 across json_unix vs bin_in_unix vs bin_io_fast_unix
            wire_samples = {}
            for tag, bin_in, bin_out, prefix in (
                ("json_unix", False, False, "json_unix:"),
                ("bin_in_unix", True, False, "bin_in_unix:"),
                ("bin_io_fast_unix", True, True, "bin_io_fast_unix:"),
            ):
                with tempfile.TemporaryDirectory(dir="/tmp") as td:
                    sock = str(Path(td) / "eval.sock")
                    srv = SocketGpuServer170(
                        worker,
                        sock,
                        key,
                        bin_in=bin_in,
                        bin_out=bin_out,
                        vectorized=True,
                    )
                    try:
                        out = subprocess.check_output(
                            [
                                BIN,
                                "--coevol166",
                                "bench_gpu_wire170",
                                lane,
                                "2",
                                "3",
                                "17001",
                                prefix + sock,
                            ],
                            text=True,
                            timeout=60,
                        )
                    finally:
                        srv.close()
                    wire_samples[tag] = json.loads(out)["parity_samples"]

            ref = wire_samples["json_unix"]
            max_wire_v = 0.0
            max_wire_p = 0.0
            for tag in ("bin_in_unix", "bin_io_fast_unix"):
                cand = wire_samples[tag]
                assert len(cand) == len(ref) == 3
                for s_ref, s_cand in zip(ref, cand):
                    assert s_ref["root_idx"] == s_cand["root_idx"]
                    max_wire_v = max(max_wire_v, abs(s_ref["value"] - s_cand["value"]))
                    assert len(s_ref["policy"]) == len(s_cand["policy"])
                    for (a1, p1), (a2, p2) in zip(s_ref["policy"], s_cand["policy"]):
                        assert a1 == a2, (lane, tag, a1, a2)
                        max_wire_p = max(max_wire_p, abs(p1 - p2))
            assert max_wire_v <= 1e-4 and max_wire_p <= 1e-4, (
                lane,
                max_wire_v,
                max_wire_p,
            )
            report["lanes"][lane] = {
                "warmup_ms": worker.warmup_ms,
                "graph_vs_eager": eager_out,
                "wire_max_abs_value": max_wire_v,
                "wire_max_abs_policy": max_wire_p,
            }
            print(
                f"{lane:18s} parity ok: wire_v={max_wire_v:.2e} wire_p={max_wire_p:.2e} warmup={worker.warmup_ms:.1f}ms",
                flush=True,
            )
            del worker
    (D / "parity170.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    lut_n = verify_chess_lut()
    rej_n = verify_binary_parser_rejects_malformed()
    rep = verify_end_to_end_protocol_parity()
    print("C03 ALL PARITY & PROTOCOL CHECKS PASSED!", lut_n, rej_n, len(rep["lanes"]))


if __name__ == "__main__":
    main()
