"""C04 (N03): One-factor-at-a-time GPU inference & MCTS search latency decomposition
(50 warmup + 500 measured requests per setting, single & concurrent multi-root M in {1,2,4,8},
DynamicBank vs Common HardBudget 8ms on Chess, Omok15, Go9 and all 9 lanes)."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from common170 import BIN, D, DOC169, FAMILY, LARGE_LANES, OLD166, digest
from infer169 import held
from worker170 import SocketGpuServer170, Worker170, load_checkpoint

WARMUP = 50
MEAS = 500
BRIDGE_SCRIPT = DOC169 / "infer169.py"


def pcts_ms(ns_list):
    arr = np.asarray(ns_list, dtype=np.float64) / 1e6
    if arr.size == 0:
        return dict(
            n=0,
            mean_ms=0.0,
            p50_ms=0.0,
            p95_ms=0.0,
            p99_ms=0.0,
            max_ms=0.0,
            over8=0,
            over8_rate=0.0,
        )
    return dict(
        n=int(arr.size),
        mean_ms=float(arr.mean()),
        p50_ms=float(np.percentile(arr, 50)),
        p95_ms=float(np.percentile(arr, 95)),
        p99_ms=float(np.percentile(arr, 99)),
        max_ms=float(arr.max()),
        over8=int(np.sum(arr > 8.0)),
        over8_rate=float(np.mean(arr > 8.0)),
    )


def summarize_traces(traces):
    if not traces:
        return {}
    fields = (
        "key_encode_ns",
        "ser_ns",
        "send_ns",
        "wait_recv_ns",
        "resp_parse_cache_ns",
        "total_ns",
    )
    out = {f.replace("_ns", ""): pcts_ms([t[f] for t in traces]) for f in fields}
    wnames = (
        "worker_recv",
        "worker_parse_pack_h2d",
        "worker_gpu_d2h",
        "worker_resp_enc",
        "worker_queue_wait",
    )
    for idx, name in enumerate(wnames):
        out[name] = pcts_ms([t["worker_timings_ns"][idx] for t in traces])
    return out


def run_wire_step(
    worker,
    key,
    lane,
    spec_name,
    bin_in,
    bin_out,
    vectorized,
    fast_cache,
    use_bridge,
    n_clients=1,
    coalesce_ms=0.0,
):
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        sock = str(Path(td) / "eval.sock")
        srv = SocketGpuServer170(
            worker,
            sock,
            key,
            bin_in=bin_in,
            bin_out=bin_out,
            vectorized=vectorized,
            coalesce_ms=coalesce_ms,
        )
        env = dict(
            os.environ,
            Q170_CACHE_FAST="1" if fast_cache else "0",
            Q170_TRACE_LATENCY="1",
        )
        if use_bridge:
            cmd_spec = f"{sys.executable} -B {BRIDGE_SCRIPT} bridge {sock}"
        elif not bin_in and not bin_out:
            cmd_spec = f"json_unix:{sock}"
        elif bin_in and not bin_out:
            cmd_spec = f"bin_in_unix:{sock}"
        elif fast_cache:
            cmd_spec = f"bin_io_fast_unix:{sock}"
        else:
            cmd_spec = f"bin_io_unix:{sock}"

        def one_client(cid):
            out = subprocess.check_output(
                [
                    BIN,
                    "--coevol166",
                    "bench_gpu_wire170",
                    lane,
                    str(WARMUP),
                    str(MEAS),
                    str(17040 + cid),
                    cmd_spec,
                ],
                text=True,
                env=env,
                timeout=240,
            )
            return json.loads(out)

        t0 = time.perf_counter()
        try:
            if n_clients == 1:
                results = [one_client(0)]
            else:
                with ThreadPoolExecutor(max_workers=n_clients) as pool:
                    results = list(pool.map(one_client, range(n_clients)))
        finally:
            srv.close()
        wall_s = time.perf_counter() - t0

    all_req_ns = [x for r in results for x in r["req_total_ns"]]
    all_bk_ns = [x for r in results for x in r["mcts_backup_ns"]]
    all_traces = [t for r in results for t in r["traces"]]
    total_reqs = len(all_req_ns)
    total_states = sum(int(t["n_states"]) for t in all_traces)
    return {
        "spec": spec_name,
        "clients": n_clients,
        "coalesce_ms": coalesce_ms,
        "warmup_per_client": WARMUP,
        "measured_per_client": MEAS,
        "total_measured_reqs": total_reqs,
        "total_states": total_states,
        "wall_s": wall_s,
        "req_per_sec": total_reqs / max(wall_s, 1e-9),
        "states_per_sec": total_states / max(wall_s, 1e-9),
        "mean_server_batch_size": float(np.mean(srv.batch_sizes))
        if srv.batch_sizes
        else 0.0,
        "request_total": pcts_ms(all_req_ns),
        "mcts_root_backup": pcts_ms(all_bk_ns),
        "stages": summarize_traces(all_traces),
        "parity_samples": results[0]["parity_samples"],
    }


def check_parity(ref_samples, cand_samples, tag):
    max_v, max_p = 0.0, 0.0
    for sr, sc in zip(ref_samples, cand_samples):
        assert sr["root_idx"] == sc["root_idx"]
        max_v = max(max_v, abs(sr["value"] - sc["value"]))
        for (a1, p1), (a2, p2) in zip(sr["policy"], sc["policy"]):
            assert a1 == a2, (tag, a1, a2)
            max_p = max(max_p, abs(p1 - p2))
    assert max_v <= 1e-4 and max_p <= 1e-4, (tag, max_v, max_p)
    return {"max_abs_value": max_v, "max_abs_policy": max_p}


def run_arena_diag(
    worker,
    key,
    lane,
    mode_tag,
    hard_budget: bool,
    bin_in: bool,
    bin_out: bool,
    vectorized: bool,
    fast_cache: bool,
    use_bridge: bool,
    seed: int,
):
    obs = OLD166 / "exp_b_observers166" / f"obs_lofgo_no_{FAMILY[lane]}_plastic_ctm.bin"
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        sock = str(Path(td) / "eval.sock")
        srv = SocketGpuServer170(
            worker, sock, key, bin_in=bin_in, bin_out=bin_out, vectorized=vectorized
        )
        if use_bridge:
            cmd_spec = f"{sys.executable} -B {BRIDGE_SCRIPT} bridge {sock}"
        else:
            cmd_spec = f"bin_io_fast_unix:{sock}"
        subcmd = "arena170" if hard_budget else "arena"
        env = dict(
            os.environ,
            Q169_PROFILE="1",
            Q170_TRACE_LATENCY="1",
            Q170_CACHE_FAST="1" if fast_cache else "0",
        )
        args = [
            BIN,
            "--coevol166",
            subcmd,
            lane,
            "2",
            str(seed),
            "8000",
            "signed_switch",
            "plastic_ctm",
            str(obs),
            cmd_spec,
            "fixed",
            "stat",
            "none",
            cmd_spec,
        ]
        try:
            out = subprocess.check_output(args, text=True, env=env, timeout=240)
        finally:
            srv.close()
    r = json.loads(out)
    mt = r["move_times170"]
    a_ns = [x[5] for x in mt if x[3]]
    b_ns = [x[5] for x in mt if not x[3]]
    a_pf = [x[6] for x in mt if x[3]]
    a_b0 = [x[7] for x in mt if x[3]]
    b_pf = [x[6] for x in mt if not x[3]]
    b_b0 = [x[7] for x in mt if not x[3]]
    all_traces = r.get("gpu_call_traces_a", []) + r.get("gpu_call_traces_b", [])
    return {
        "mode": mode_tag,
        "hard_budget": hard_budget,
        "games": r["games"],
        "wins_a": r["wins_a"],
        "losses_a": r["losses_a"],
        "draws": r["draws"],
        "censored": r["censored_in_draws"],
        "a_move": pcts_ms(a_ns),
        "b_move": pcts_ms(b_ns),
        "a_prefetch0": pcts_ms(a_pf),
        "a_block0": pcts_ms(a_b0),
        "b_prefetch0": pcts_ms(b_pf),
        "b_block0": pcts_ms(b_b0),
        "block0_overruns_a": r["block0_overruns_a"],
        "block0_overruns_b": r["block0_overruns_b"],
        "deadline_misses_a": r["deadline_misses_a"],
        "deadline_misses_b": r["deadline_misses_b"],
        "gpu_a": r["gpu_a"],
        "gpu_b": r["gpu_b"],
        "gpu_call_stages": summarize_traces(all_traces),
    }


def main():
    out = {
        "schema": "origin170_latency_n03/v1",
        "binary_sha256": digest(BIN),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "warmup_per_setting": WARMUP,
        "measured_per_setting": MEAS,
        "checkpoints": {},
        "ladder_large_lanes": {},
        "all_lanes_f4_wire": {},
        "end_to_end_mcts_search": {},
    }

    # 1. Detailed one-factor-at-a-time ladder F0..F5 on Chess, Omok15, Go9 for BOTH wide (1.32M) and small (128K) checkpoints
    for ckpt_kind in ("wide", "small"):
        net, sha, key = load_checkpoint(ckpt_kind)
        out["checkpoints"][ckpt_kind] = sha
        out["ladder_large_lanes"][ckpt_kind] = {}
        with torch.inference_mode():
            for lane in LARGE_LANES:
                items = held(lane)
                worker = Worker170(net, lane, items[0], batch_tiers=(12, 48, 96))
                lane_rec = {
                    "warmup_ms": worker.warmup_ms,
                    "steps": {},
                    "concurrent_roots": {},
                }
                steps = [
                    ("F0_json_bridge", False, False, False, False, True),
                    ("F1_json_unix", False, False, False, False, False),
                    ("F2_bin_in_unix", True, False, False, False, False),
                    ("F3_bin_io_unix", True, True, False, False, False),
                    ("F4_bin_io_vec_fastcache", True, True, True, True, False),
                ]
                ref_samples = None
                for name, bi, bo, vec, fc, br in steps:
                    res = run_wire_step(
                        worker,
                        key,
                        lane,
                        name,
                        bi,
                        bo,
                        vec,
                        fc,
                        br,
                        n_clients=1,
                        coalesce_ms=0.0,
                    )
                    if ref_samples is None:
                        ref_samples = res["parity_samples"]
                        res["parity_vs_F0"] = {
                            "max_abs_value": 0.0,
                            "max_abs_policy": 0.0,
                        }
                    else:
                        res["parity_vs_F0"] = check_parity(
                            ref_samples,
                            res["parity_samples"],
                            f"{ckpt_kind}:{lane}:{name}",
                        )
                    res.pop("parity_samples", None)
                    lane_rec["steps"][name] = res
                    print(
                        f"[{ckpt_kind:5s}] {lane:14s} {name:24s} p50={res['request_total']['p50_ms']:6.3f}ms "
                        f"p95={res['request_total']['p95_ms']:6.3f}ms p99={res['request_total']['p99_ms']:6.3f}ms "
                        f"states/s={res['states_per_sec']:7.0f}",
                        flush=True,
                    )
                # F5 concurrent multi-root batching for M in {1, 2, 4, 8} (wide ckpt)
                if ckpt_kind == "wide":
                    for m_roots in (1, 2, 4, 8):
                        cm = 0.0 if m_roots == 1 else 0.15
                        res = run_wire_step(
                            worker,
                            key,
                            lane,
                            f"F5_multi_root_M{m_roots}",
                            True,
                            True,
                            True,
                            True,
                            False,
                            n_clients=m_roots,
                            coalesce_ms=cm,
                        )
                        res["parity_vs_F0"] = check_parity(
                            ref_samples,
                            res["parity_samples"],
                            f"{ckpt_kind}:{lane}:M{m_roots}",
                        )
                        res.pop("parity_samples", None)
                        lane_rec["concurrent_roots"][f"M{m_roots}"] = res
                        print(
                            f"[wide ] {lane:14s} F5_M{m_roots:<2d} p50={res['request_total']['p50_ms']:6.3f}ms "
                            f"p95={res['request_total']['p95_ms']:6.3f}ms q_p50={res['stages']['worker_queue_wait']['p50_ms']:5.3f}ms "
                            f"batch={res['mean_server_batch_size']:4.1f} states/s={res['states_per_sec']:7.0f}",
                            flush=True,
                        )
                out["ladder_large_lanes"][ckpt_kind][lane] = lane_rec
                del worker
        del net
        torch.cuda.empty_cache()

    # 2. All 9 lanes F4 wire summary + end-to-end MCTS search (DynamicBank F0 vs HardBudget F4) on 1.32M wide ckpt
    net, sha, key = load_checkpoint("wide")
    with torch.inference_mode():
        for i, lane in enumerate(FAMILY):
            items = held(lane)
            worker = Worker170(net, lane, items[0], batch_tiers=(12, 48))
            if lane in out["ladder_large_lanes"]["wide"]:
                out["all_lanes_f4_wire"][lane] = out["ladder_large_lanes"]["wide"][
                    lane
                ]["steps"]["F4_bin_io_vec_fastcache"]
            else:
                res = run_wire_step(
                    worker,
                    key,
                    lane,
                    "F4_bin_io_vec_fastcache",
                    True,
                    True,
                    True,
                    True,
                    False,
                )
                res.pop("parity_samples", None)
                out["all_lanes_f4_wire"][lane] = res

            # End-to-end MCTS search timing: Baseline F0 DynamicBank vs F4 DynamicBank vs F4 HardBudget(8ms)
            diag = {"warmup_ms": worker.warmup_ms}
            if lane in LARGE_LANES:
                diag["F0_dynamic_bank"] = run_arena_diag(
                    worker,
                    key,
                    lane,
                    "F0_dynamic_bank",
                    False,
                    False,
                    False,
                    False,
                    False,
                    True,
                    170500 + i,
                )
            diag["F4_dynamic_bank"] = run_arena_diag(
                worker,
                key,
                lane,
                "F4_dynamic_bank",
                False,
                True,
                True,
                True,
                True,
                False,
                170500 + i,
            )
            diag["F4_hard_budget_8ms"] = run_arena_diag(
                worker,
                key,
                lane,
                "F4_hard_budget_8ms",
                True,
                True,
                True,
                True,
                True,
                False,
                170500 + i,
            )
            out["end_to_end_mcts_search"][lane] = diag
            hb = diag["F4_hard_budget_8ms"]
            print(
                f"[E2E 8ms HardBudget] {lane:16s} A: mean={hb['a_move']['mean_ms']:5.2f} p95={hb['a_move']['p95_ms']:5.2f} "
                f"over8={hb['a_move']['over8']}/{hb['a_move']['n']} blk0_ov={hb['block0_overruns_a']} | "
                f"B: mean={hb['b_move']['mean_ms']:5.2f} p95={hb['b_move']['p95_ms']:5.2f} over8={hb['b_move']['over8']}/{hb['b_move']['n']}",
                flush=True,
            )
            del worker

    out["peak_vram_allocated_MiB"] = torch.cuda.max_memory_allocated() / 2**20
    out["peak_vram_reserved_MiB"] = torch.cuda.max_memory_reserved() / 2**20

    # Family-level p95 check under F4_hard_budget_8ms
    fam_p95 = {}
    for lane, diag in out["end_to_end_mcts_search"].items():
        fam = FAMILY[lane]
        hb = diag["F4_hard_budget_8ms"]
        fam_p95.setdefault(fam, []).append(
            max(hb["a_move"]["p95_ms"], hb["b_move"]["p95_ms"])
        )
    out["family_max_p95_ms_hard_budget"] = {k: max(v) for k, v in fam_p95.items()}
    out["all_families_p95_le_8ms"] = all(
        v <= 8.0 for v in out["family_max_p95_ms_hard_budget"].values()
    )

    (D / "latency.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(
        "N03 latency.json written! peak_reserved_MiB=",
        round(out["peak_vram_reserved_MiB"], 1),
        "all_families_p95_le_8ms=",
        out["all_families_p95_le_8ms"],
        out["family_max_p95_ms_hard_budget"],
    )


if __name__ == "__main__":
    main()
