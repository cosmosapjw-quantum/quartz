"""P2 live hardware profiling on RTX 3070 Ti + Ryzen 9 5900X.

Measures:
1. Self-play / inference throughput with {1, 2, 4, 6, 8} concurrent
   PersistentServerV13 actors sharing ONE SocketGpuServerV13 on Chess across
   virtual_clock_blocks in {4, 8, 10} and wall 8000 us.
2. ReaderV13 (CLIPR-Net) GPU training throughput & peak VRAM across batch sizes
   {64, 128, 256}, FP32 vs AMP BF16 (with FP32 loss/covdir), and modes
   {matched_mean, covdir, orth_covdir} on real migrated a9_engine01 replay data.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import gzip
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import torch

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "docs/research/quartz-v13-release-20270102/P2_GPU_PROFILING.json"


def _hw_snapshot() -> dict:
    smi = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu,driver_version", "--format=csv,noheader"],
        text=True,
    ).strip()
    mem = subprocess.check_output(["free", "-b"], text=True).strip()
    return dict(nvidia_smi=smi, free_b=mem, torch=torch.__version__, cuda=torch.version.cuda)


def _profile_training(replay_path: Path) -> list[dict]:
    from tools.v13 import dev_learning as learn
    from tools.v13.l02_architectures import take

    rows = json.loads(gzip.decompress(replay_path.read_bytes()))
    sample = rows[: min(len(rows), 2048)]
    big_batch = learn.build_batch(sample)
    n = len(big_batch["z"])
    results = []
    for mode in ("matched_mean", "covdir", "orth_covdir"):
        for bs in (64, 128, 256):
            for amp_bf16 in (False, True):
                if mode != "matched_mean" and bs != 128:
                    continue
                torch.manual_seed(20270130)
                net = learn.ReaderV13(mode=mode).cuda()
                opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=1e-4)
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                steps = 0
                grad_ok = True
                for _epoch in range(2):
                    order = torch.randperm(n, device="cuda")
                    for idx in order.split(bs):
                        b = take(big_batch, idx)
                        opt.zero_grad(set_to_none=True)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_bf16):
                            logits, val, *_ = net(b)
                        ce = -(b["pi"] * logits.float().log_softmax(1)).sum(1)
                        mse = (val.float() - b["z"].float()).square()
                        loss = (ce + mse).mean()
                        loss.backward()
                        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                        if not torch.isfinite(gn):
                            grad_ok = False
                        opt.step()
                        steps += 1
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
                res_mib = torch.cuda.max_memory_reserved() / (1024 ** 2)
                row = dict(
                    mode=mode,
                    batch_size=bs,
                    amp_bf16=amp_bf16,
                    steps=steps,
                    rows_processed=2 * n,
                    elapsed_s=round(dt, 4),
                    samples_per_s=round((2 * n) / max(dt, 1e-6), 1),
                    peak_alloc_mib=round(peak_mib, 2),
                    peak_reserved_mib=round(res_mib, 2),
                    grad_finite=grad_ok,
                    params=sum(p.numel() for p in net.parameters()),
                )
                results.append(row)
                print("TRAIN_PROF", row, flush=True)
                del net, opt
                torch.cuda.empty_cache()
    return results


def _profile_concurrent_actors(binary: Path, model_path: Path) -> list[dict]:
    from tools.v13 import dev_learning as learn
    from tools.v13.alpha_reader import Inference
    from tools.v13.dev_replay import ASSETS, PersistentServerV13, digest, request
    from tools.v13.worker_v13 import DEFAULT_BATCH_TIERS_173, SocketGpuServerV13, load_sample_item, make_worker173

    ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
    net = learn.ReaderV13().cuda()
    net.load_state_dict(ckpt["model_state_dict"])
    net.eval()
    worker = make_worker173(Inference(net), "chess", load_sample_item("chess"), batch_tiers=DEFAULT_BATCH_TIERS_173)
    obs_path = str(ASSETS / "observers/obs_lofgo_no_chess_plastic_ctm.bin")
    model_sha = digest(model_path)
    key = int(model_sha[:16], 16)

    results = []
    with tempfile.TemporaryDirectory(prefix="p2_prof_") as td:
        sock = str(Path(td) / "g.sock")
        gs = SocketGpuServerV13(worker, sock, key, model_sha, protocol_mode="v13")
        try:
            for n_actors, vblocks in [(1, 4), (1, 10), (1, 16), (2, 10), (4, 10), (4, 16), (6, 10), (6, 16), (8, 10)]:
                moves_per_actor = 12
                srvs = [
                    PersistentServerV13(binary, env={"Q170_CACHE_FAST": "1", "QUARTZ173_PROD": "1"})
                    for _ in range(n_actors)
                ]
                try:
                    for s in srvs:
                        cfg = s.send({
                            "cmd": "configure_prod",
                            "lane": "chess",
                            "gpu_spec": f"bin_io_fast_unix:{sock}",
                            "evaluator_path": str(model_path),
                            "observer_path": obs_path,
                            "require_evaluator": True,
                            "clear_cache": True,
                        })["response"]
                        assert cfg.get("configured") is True, cfg
                        # 1 warmup move
                        s.send(dict(cmd="move", game="chess", moves=[], controller_mode="quartz_prod",
                                    budget_scope="search", virtual_clock_blocks=vblocks, virtual_clock_step_ns=500_000,
                                    budget_us=8000, require_evaluator=True, seed=9001))

                    def _run_actor(aid: int) -> tuple[int, int, float]:
                        s = srvs[aid]
                        sims = 0
                        ok = 0
                        t_a = time.perf_counter()
                        for j in range(moves_per_actor):
                            s.send({"cmd": "configure_prod", "clear_cache": True})
                            req = request("chess", [], "quartz_prod", 940000 + aid * 100 + j, True, "virtual")
                            req["virtual_clock_blocks"] = vblocks
                            r = s.send(req, timeout_ms=5000)["response"]
                            if "error" not in r:
                                ok += 1
                                sims += int(r.get("sims_total", 0))
                        return ok, sims, time.perf_counter() - t_a

                    t0 = time.perf_counter()
                    with ThreadPoolExecutor(max_workers=n_actors) as pool:
                        outs = list(pool.map(_run_actor, range(n_actors)))
                    dt = time.perf_counter() - t0
                    tot_moves = sum(x[0] for x in outs)
                    tot_sims = sum(x[1] for x in outs)
                    mean_actor_ms = sum(x[2] for x in outs) * 1000.0 / max(tot_moves, 1)
                    row = dict(
                        n_actors=n_actors,
                        virtual_clock_blocks=vblocks,
                        total_moves=tot_moves,
                        elapsed_s=round(dt, 4),
                        moves_per_s=round(tot_moves / max(dt, 1e-6), 2),
                        sims_per_s=round(tot_sims / max(dt, 1e-6), 1),
                        mean_sims_per_move=round(tot_sims / max(tot_moves, 1), 1),
                        mean_actor_ms_per_move=round(mean_actor_ms, 2),
                        est_games_per_min_80ply=round((tot_moves / max(dt, 1e-6)) * 60.0 / 40.0, 2),
                    )
                    results.append(row)
                    print("ACTOR_PROF", row, flush=True)
                finally:
                    for s in srvs:
                        s.close()
        finally:
            gs.close()
    del net
    torch.cuda.empty_cache()
    return results


def main() -> int:
    from tools.v13.dev_replay import digest, lease

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    b2 = Path(os.environ["B2"])
    model_path = b2 / "alpha06-sessions/a9_engine01/round-00003/model.pt"
    replay_path = b2 / "alpha06-sessions/a10_sf19_seed01/seed-n3/seed_replay.gz"

    with lease():
        hw = _hw_snapshot()
        train_prof = _profile_training(replay_path)
        actor_prof = _profile_concurrent_actors(args.binary, model_path)

    best_actor = max(actor_prof, key=lambda r: r["moves_per_s"])
    best_train = max((r for r in train_prof if r["grad_finite"]), key=lambda r: r["samples_per_s"])
    out = dict(
        schema="quartz-p2-gpu-profiling-v1",
        binary=str(args.binary),
        binary_sha256=digest(args.binary),
        model_sha256=digest(model_path),
        hardware=hw,
        training_profiles=train_prof,
        concurrent_actor_profiles=actor_prof,
        recommended=dict(
            n_actors=best_actor["n_actors"],
            virtual_clock_blocks=10,
            train_batch_size=best_train["batch_size"],
            amp_bf16=best_train["amp_bf16"],
        ),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "recommended": out["recommended"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
