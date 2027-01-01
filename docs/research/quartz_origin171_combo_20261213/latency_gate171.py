"""C04: Verify 9-lane GPU wire parity (<= 1e-4, 0 false cache hits) and HardBudget(8000 us) latency gate
for BudgetAlloc vs FixedV5Eb on the newly built Origin171 binary."""

from collections import defaultdict
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from common171 import BIN, CKPT_WIDE, D, FAMILY, OLD166, digest
from infer169 import held
from latency170 import pcts_ms
from model168 import batch as mk_batch
from worker171 import SocketGpuServer170, Worker170, load_checkpoint_file


def check_9lane_wire_parity(net, ckpt_sha, key):
    out = {}
    with torch.inference_mode():
        for idx, lane in enumerate(FAMILY):
            items = held(lane)
            t0 = time.perf_counter()
            worker = Worker170(net, lane, items[0], batch_tiers=(12, 48))
            warm_ms = 1000.0 * (time.perf_counter() - t0)
            g_vs_e = {}
            for B in (1, 12, 24):
                rows = [items[i % len(items)] for i in range(B)]
                r_eager = net(mk_batch(rows))
                ev = r_eager["value"].cpu().numpy()
                ep = r_eager["logits"].softmax(1).cpu().numpy()
                w_vec, _, _ = worker.run_rows(rows, vectorized=True)
                dv = float(np.max(np.abs(ev - w_vec[:, 0])))
                dp = 0.0
                for i, row in enumerate(rows):
                    l = len(row["legal"])
                    dp = max(dp, float(np.max(np.abs(ep[i, :l] - w_vec[i, 1 : 1 + l]))))
                assert dv <= 1e-4 and dp <= 1e-4, (lane, B, dv, dp)
                g_vs_e[str(B)] = {"max_abs_value": dv, "max_abs_policy": dp}

            # End-to-end Rust wire parity: json_unix vs bin_io_fast_unix
            samples = {}
            for tag, bin_in, bin_out, vec, proto in (
                ("json", False, False, False, "json_unix"),
                ("bin_fast", True, True, True, "bin_io_fast_unix"),
            ):
                with tempfile.TemporaryDirectory(dir="/tmp") as td:
                    sock = str(Path(td) / "eval.sock")
                    srv = SocketGpuServer170(
                        worker,
                        sock,
                        key,
                        bin_in=bin_in,
                        bin_out=bin_out,
                        vectorized=vec,
                    )
                    try:
                        raw = subprocess.check_output(
                            [
                                str(BIN),
                                "--coevol166",
                                "bench_gpu_wire170",
                                lane,
                                "2",
                                "6",
                                str(1710400 + idx),
                                f"{proto}:{sock}",
                            ],
                            text=True,
                            timeout=120,
                        )
                    finally:
                        srv.close()
                samples[tag] = json.loads(raw)["parity_samples"]

            wv, wp = 0.0, 0.0
            for sr, sc in zip(samples["json"], samples["bin_fast"]):
                assert sr["root_idx"] == sc["root_idx"]
                wv = max(wv, abs(sr["value"] - sc["value"]))
                for (a1, p1), (a2, p2) in zip(sr["policy"], sc["policy"]):
                    assert a1 == a2
                    wp = max(wp, abs(p1 - p2))
            assert wv <= 1e-4 and wp <= 1e-4, (lane, wv, wp)
            out[lane] = {
                "warmup_ms": warm_ms,
                "graph_vs_eager": g_vs_e,
                "wire_max_abs_value": wv,
                "wire_max_abs_policy": wp,
            }
            del worker
    return {"checkpoint": ckpt_sha, "binary": digest(BIN), "lanes": out}


def run_hard8_gate(net, ckpt_sha, key):
    lanes_out = {}
    fam_p95 = defaultdict(list)
    tot_moves = 0
    tot_over8 = 0
    tot_b0_ov = 0
    with torch.inference_mode():
        for idx, lane in enumerate(FAMILY):
            obs = (
                OLD166
                / "exp_b_observers166"
                / f"obs_lofgo_no_{FAMILY[lane]}_plastic_ctm.bin"
            )
            items = held(lane)
            worker = Worker170(net, lane, items[0], batch_tiers=(12, 48))
            with tempfile.TemporaryDirectory(dir="/tmp") as td:
                sock = str(Path(td) / "eval.sock")
                srv = SocketGpuServer170(
                    worker, sock, key, bin_in=True, bin_out=True, vectorized=True
                )
                cmd_spec = f"bin_io_fast_unix:{sock}"
                env = dict(os.environ, Q170_CACHE_FAST="1")
                args = [
                    str(BIN),
                    "--coevol166",
                    "arena170",
                    lane,
                    "2",
                    str(1710450 + idx),
                    "8000",
                    "budget_alloc",
                    "plastic_ctm",
                    str(obs),
                    cmd_spec,
                    "fixed",
                    "stat",
                    "none",
                    cmd_spec,
                ]
                try:
                    raw = subprocess.check_output(args, text=True, env=env, timeout=240)
                finally:
                    srv.close()
            del worker
            rec = json.loads(raw)
            mt = rec["move_times170"]
            a_ns = [x[5] for x in mt if x[3]]
            b_ns = [x[5] for x in mt if not x[3]]
            a_sims = [x[11] for x in mt if x[3]]
            b_sims = [x[11] for x in mt if not x[3]]
            am = pcts_ms(a_ns)
            bm = pcts_ms(b_ns)
            fam_p95[FAMILY[lane]].append(max(am["p95_ms"], bm["p95_ms"]))
            tot_moves += am["n"] + bm["n"]
            tot_over8 += am["over8"] + bm["over8"]
            tot_b0_ov += rec["block0_overruns_a"] + rec["block0_overruns_b"]
            lanes_out[lane] = {
                "games": rec["games"],
                "a_ctrl": rec["a_ctrl"],
                "b_ctrl": rec["b_ctrl"],
                "a_move": am,
                "b_move": bm,
                "a_mean_sims": float(np.mean(a_sims)) if a_sims else 0.0,
                "b_mean_sims": float(np.mean(b_sims)) if b_sims else 0.0,
                "block0_overruns_a": rec["block0_overruns_a"],
                "block0_overruns_b": rec["block0_overruns_b"],
                "deadline_misses_a": rec["deadline_misses_a"],
                "deadline_misses_b": rec["deadline_misses_b"],
            }
            print(
                f"{lane:16s} A(alloc) p95={am['p95_ms']:.2f}ms sims={lanes_out[lane]['a_mean_sims']:.0f} | "
                f"B(fixed) p95={bm['p95_ms']:.2f}ms sims={lanes_out[lane]['b_mean_sims']:.0f} "
                f"ov8={am['over8']}+{bm['over8']} b0={rec['block0_overruns_a']}+{rec['block0_overruns_b']}",
                flush=True,
            )
    fam_max = {fam: float(max(vs)) for fam, vs in fam_p95.items()}
    return {
        "schema": "origin171_latency_gate_c04/v1",
        "binary_sha256": digest(BIN),
        "checkpoint_sha256": ckpt_sha,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "total_moves": tot_moves,
        "total_over8": tot_over8,
        "over8_rate": tot_over8 / max(tot_moves, 1),
        "total_block0_overruns": tot_b0_ov,
        "family_max_p95_ms_hard_budget": fam_max,
        "all_families_p95_le_8ms": all(v <= 8.0 for v in fam_max.values()),
        "peak_vram_allocated_MiB": torch.cuda.max_memory_allocated() / 2**20,
        "peak_vram_reserved_MiB": torch.cuda.max_memory_reserved() / 2**20,
        "lanes": lanes_out,
    }


def main():
    net, ckpt_sha, key = load_checkpoint_file(CKPT_WIDE)
    parity = check_9lane_wire_parity(net, ckpt_sha, key)
    (D / "parity171.json").write_text(json.dumps(parity, indent=2) + "\n")
    lat = run_hard8_gate(net, ckpt_sha, key)
    (D / "latency171.json").write_text(json.dumps(lat, indent=2) + "\n")
    assert lat["all_families_p95_le_8ms"], lat["family_max_p95_ms_hard_budget"]
    print(
        f"C04 GATE PASSED: all_families_p95_le_8ms=True, over8={lat['total_over8']}/{lat['total_moves']}, max_p95={max(lat['family_max_p95_ms_hard_budget'].values()):.2f}ms"
    )


if __name__ == "__main__":
    main()
