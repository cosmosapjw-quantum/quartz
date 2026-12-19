#!/usr/bin/env python3
"""C02: reproduce the GPU-path A/B defect of tools/release/gpu_ab_v12.py (opt branch a1fdf4e1).

Same request sequence as gpu_ab_v12.run_lane (virtual clock, cache clear before each request,
quartz_prod/fixed alternating by ply), REF = v1.1.0 published, CAND = C14R. Each request is sent twice
per binary: as gpu_ab_v12 sends it (no include_visit_probs) and with include_visit_probs=true. Raw
responses are kept. The legacy comparison `[f for f in FIELDS if a.get(f) != b.get(f)]` is applied
to the first form; a strict comparison (field present and finite on both sides, visit_probs
normalized over legal indices) to the second.

usage: c02_gpu_repro.py OUT.json REF CAND CKPT OBS_DIR [lanes,comma] [openings] [plies]
"""
from __future__ import annotations

import gc
import json
import math
import sys
import tempfile
from pathlib import Path

OUT, REF, CAND, CKPT, OBS_DIR = (Path(a) for a in sys.argv[1:6])
LANES = sys.argv[6].split(",") if len(sys.argv) > 6 else ["go9_cn", "gomoku15_omok", "chess"]
N_OPEN = int(sys.argv[7]) if len(sys.argv) > 7 else 2
PLIES = int(sys.argv[8]) if len(sys.argv) > 8 else 4
sys.path.insert(0, str(Path.cwd()))

import torch  # noqa: E402

from tools.quartz174.parity import (  # noqa: E402
    DEFAULT_BATCH_TIERS_173, FAMILY, GAME_NAME_FOR_SERVER, PersistentServer174, SocketGpuServer174,
    digest, held, load_checkpoint_file, make_worker173)

FIELDS = ("move", "chosen_idx", "move_str", "visit_probs", "sims_total", "blocks", "root_value", "error_code")
PROD_ENV = {"Q170_CACHE_FAST": "1", "QUARTZ174_REQUIRE_EVALUATOR": "1", "QUARTZ173_PROD": "1"}


def strict_diff(a: dict, b: dict) -> list[str]:
    out = []
    for f in ("move", "chosen_idx", "sims_total", "blocks", "root_value", "visit_probs"):
        if f not in a or f not in b:
            out.append(f"{f}:missing")
            continue
        if f == "root_value":
            if not (math.isfinite(a[f]) and math.isfinite(b[f])):
                out.append("root_value:nonfinite")
            elif a[f] != b[f]:
                out.append("root_value")
        elif f == "visit_probs":
            for side in (a, b):
                s = sum(p for _, p in side[f])
                if not side[f] or abs(s - 1.0) > 1e-5 or any(not math.isfinite(p) or p < 0 for _, p in side[f]):
                    out.append("visit_probs:invalid")
                    break
            else:
                if a[f] != b[f]:
                    out.append("visit_probs")
        elif a[f] != b[f]:
            out.append(f)
    if "error" in a or "error" in b:
        out.append("error_response")
    return out


def run_lane(net, ckpt_sha, key, idx, lane):
    obs = OBS_DIR / f"obs_lofgo_no_{FAMILY[lane]}_plastic_ctm.bin"
    worker = make_worker173(net, lane, held(lane)[0], batch_tiers=DEFAULT_BATCH_TIERS_173)
    rows = []
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        sock = str(Path(td) / "c02.sock")
        gc.collect()
        gc.disable()
        gpu = SocketGpuServer174(worker, sock, key, ckpt_sha, bin_in=True, bin_out=True, vectorized=True)
        srvs = {"ref": PersistentServer174(REF, env=PROD_ENV), "cand": PersistentServer174(CAND, env=PROD_ENV)}
        try:
            for s in srvs.values():
                cfg, _ = s.send({"cmd": "configure_prod", "lane": lane, "gpu_spec": f"bin_io_fast_unix:{sock}",
                                 "evaluator_path": str(CKPT), "observer_path": str(obs),
                                 "require_evaluator": True, "clear_cache": True})
                assert cfg.get("configured") is True and cfg.get("evaluator_sha256") == ckpt_sha, cfg
            ops, _ = srvs["ref"].send({"cmd": "sample_openings", "lane": lane, "n_pairs": N_OPEN, "seed": 2026121500 + idx})
            game = GAME_NAME_FOR_SERVER[lane]
            for oi, op in enumerate(ops["openings"][:N_OPEN]):
                moves = list(op["moves"])
                for step in range(PLIES):
                    base = {"cmd": "move", "game": game, "moves": moves,
                            "controller_mode": "quartz_prod" if step % 2 == 0 else "fixed",
                            "seed": 2026121510 + idx * 100 + oi * 20 + step,
                            "virtual_clock_blocks": 16, "virtual_clock_step_ns": 500000}
                    resp = {}
                    for name in ("ref", "cand"):
                        for form, extra in (("legacy", {}), ("with_vp", {"include_visit_probs": True})):
                            srvs[name].send({"cmd": "configure_prod", "clear_cache": True})
                            r, dt = srvs[name].send(dict(base, **extra))
                            resp[(name, form)] = r
                    legacy = [f for f in FIELDS if resp[("ref", "legacy")].get(f) != resp[("cand", "legacy")].get(f)]
                    rows.append({"lane": lane, "opening": oi, "step": step,
                                 "visit_probs_in_legacy_ref": "visit_probs" in resp[("ref", "legacy")],
                                 "visit_probs_in_legacy_cand": "visit_probs" in resp[("cand", "legacy")],
                                 "legacy_diff": legacy,
                                 "strict_diff": strict_diff(resp[("ref", "with_vp")], resp[("cand", "with_vp")]),
                                 "legacy_vs_with_vp_same_move_ref": resp[("ref", "legacy")].get("chosen_idx") == resp[("ref", "with_vp")].get("chosen_idx"),
                                 "raw": {f"{k[0]}_{k[1]}": {kk: v for kk, v in r.items() if kk in FIELDS or kk in ("evaluator_sha256", "weights_digest", "error")} for k, r in resp.items()}})
                    r = resp[("ref", "with_vp")]
                    if "error" in r or r.get("next_is_terminal"):
                        break
                    moves.append(r["move_str"] if lane == "chess" else int(r["chosen_idx"]))
        finally:
            for s in srvs.values():
                s.close()
            gpu.close()
            gc.enable()
    return rows


def main():
    net, ckpt_sha, key = load_checkpoint_file(CKPT)
    assert ckpt_sha == digest(CKPT)
    rows = []
    with torch.inference_mode():
        for idx, lane in enumerate(LANES):
            rows += run_lane(net, ckpt_sha, key, idx, lane)
    summary = {
        "requests_compared": len(rows),
        "legacy_requests_without_visit_probs_on_both_sides": sum(not r["visit_probs_in_legacy_ref"] and not r["visit_probs_in_legacy_cand"] for r in rows),
        "legacy_mismatches": sum(bool(r["legacy_diff"]) for r in rows),
        "strict_mismatches": sum(bool(r["strict_diff"]) for r in rows),
        "strict_mismatch_fields": sorted({f for r in rows for f in r["strict_diff"]}),
    }
    OUT.write_text(json.dumps({"schema": "quartz_v12conv_c02_gpu_repro/1", "ref": str(REF), "cand": str(CAND),
                               "checkpoint_sha256": ckpt_sha, "lanes": LANES, "openings": N_OPEN, "plies": PLIES,
                               "summary": summary, "rows": rows}, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
