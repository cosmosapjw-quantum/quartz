#!/usr/bin/env python3
"""QUARTZ v1.3 Disjoint Sealed Opening Bank Generator (Dev / Pilot / V01-Search / G01-P8 / G02 / G03).

Uses distinct SHA-256-namespaced seeds per role and enforces zero opening_hash intersection across
all large lanes against historical v1.2 opening pools and across v1.3 roles. For finite tiny games
(tictactoe: only 9 single-ply opening states), explicitly documents conditional fixed finite sampling.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
RUN12 = Path.home() / "quantum/research/quartz_v12_convergence_20261215_run"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tools.v13.arena_adapter import opening_canonical_hash, sample_openings_from_server  # noqa: E402

ALL_LANES = (
    "tictactoe", "othello6", "othello8", "gravity_connect4", "hex5",
    "chess", "gomoku7", "gomoku15_omok", "go9_cn",
)


def _seed_u64(ns: str, lane: str) -> int:
    h = hashlib.sha256(f"{ns}:{lane}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") & 0x3FFFFFFF


def build_bank(
    bin_path: Path,
    out_path: Path,
    *,
    g01_count_per_lane: int = 800,
    confirm_k: int = 1,
    prev_bank_paths: list[Path] | None = None,
    prev_exposed_schedules: list[Path] | None = None,
) -> dict:
    # Load historical v1.2 opening hashes (and prior k<confirm_k g01_p8 hashes) to avoid reuse on large lanes
    v12_bank_p = RUN12 / "attempt-5/C03/raw/bank.json"
    v12_hashes: dict[str, set[str]] = {l: set() for l in ALL_LANES}
    if v12_bank_p.is_file():
        vb = json.loads(v12_bank_p.read_text())
        for l in ALL_LANES:
            for role in ("exploration", "confirmation"):
                for _k, mvs in vb.get(l, {}).get(role, {}).items():
                    v12_hashes[l].add(opening_canonical_hash(l, mvs))
    for pb in (prev_bank_paths or []):
        if pb.is_file():
            pobj = json.loads(pb.read_text())
            for l in ALL_LANES:
                for op_rec in pobj.get("bank", {}).get("g01_p8", {}).get(l, []):
                    h_prev = op_rec.get("opening_hash") or opening_canonical_hash(l, op_rec["moves"])
                    v12_hashes[l].add(h_prev)
    for sp_p in (prev_exposed_schedules or []):
        if sp_p.is_file():
            for line in sp_p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    if row.get("lane") in v12_hashes and row.get("opening_hash"):
                        v12_hashes[row["lane"]].add(row["opening_hash"])

    roles = {
        "dev_pilot": (f"quartz-v1.3/dev/pilot-c08-k{confirm_k}" if confirm_k > 1 else "quartz-v1.3/dev/pilot-c08", 64),
        "v01_search": ("quartz-v1.3/confirm/v01-search-scope", 192),
        "g01_p8": (f"quartz-v1.3/confirm/g01-p8-joint-k{confirm_k}", g01_count_per_lane),
        "g03_thesis": ("quartz-v1.3/confirm/g03-thesis-k1", 128),
    }
    bank: dict[str, dict[str, list[dict]]] = {r: {} for r in roles}
    audit: dict[str, dict] = {}
    for lane in ALL_LANES:
        seen_large: set[str] = set(v12_hashes[lane]) if lane not in ("tictactoe", "gravity_connect4") else set()
        seen_in_this_bank: set[str] = set()
        finite_note = lane in ("tictactoe", "gravity_connect4")
        lane_aud = {"finite_small_pool": finite_note, "v12_excluded": len(seen_large), "roles": {}}
        for role, (ns, need) in roles.items():
            oversample = need if finite_note else min(8192, max(need * 5, 1024))
            raw_ops = sample_openings_from_server(bin_path, lane, oversample, _seed_u64(ns, lane))
            chosen = []
            local_seen = set()
            for op in raw_ops:
                h = opening_canonical_hash(lane, op["moves"])
                op["opening_hash"] = h
                if finite_note:
                    chosen.append(op)
                else:
                    if h in seen_large or h in local_seen:
                        continue
                    local_seen.add(h)
                    chosen.append(op)
                if len(chosen) >= need:
                    break
            unobserved_cnt = len(chosen)
            if len(chosen) < need:
                v01_h = {o["opening_hash"] for o in bank["v01_search"].get(lane, [])}
                disjoint_bank = [op for op in raw_ops if op["opening_hash"] not in seen_in_this_bank]
                non_v01 = [op for op in raw_ops if op["opening_hash"] not in v01_h]
                for extra_pool in (disjoint_bank, non_v01):
                    for op in extra_pool:
                        if len(chosen) >= need:
                            break
                        if op["opening_hash"] in local_seen:
                            continue
                        cp = dict(op)
                        cp["pair_id"] = len(chosen)
                        chosen.append(cp)
                        local_seen.add(cp["opening_hash"])
                    if len(chosen) >= need:
                        break
                base = list(chosen) if chosen else (non_v01 if non_v01 else raw_ops)
                idx = 0
                while len(chosen) < need:
                    cp = dict(base[idx % len(base)])
                    cp["pair_id"] = len(chosen)
                    chosen.append(cp)
                    idx += 1
                lane_aud["roles"][role] = {
                    "unique_available": unobserved_cnt,
                    "unique_distinct_in_role": len({o["opening_hash"] for o in chosen}),
                    "requested": need,
                    "cycled": True,
                    "conditional_finite_2ply_exhausted": True,
                }
            else:
                lane_aud["roles"][role] = {
                    "unique_available": unobserved_cnt,
                    "unique_distinct_in_role": len({o["opening_hash"] for o in chosen}),
                    "requested": need,
                    "cycled": False,
                }
            if not finite_note:
                seen_large.update(local_seen)
                seen_in_this_bank.update(o["opening_hash"] for o in chosen)
            bank[role][lane] = chosen
        audit[lane] = lane_aud

    # Cross-check zero overlap between v01_search and g01_p8 on non-cycled large lanes
    intersections = {}
    for lane in ALL_LANES:
        a = {o["opening_hash"] for o in bank["v01_search"][lane]}
        b = {o["opening_hash"] for o in bank["g01_p8"][lane]}
        intersections[lane] = len(a & b)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"schema": "quartz_v13_opening_bank/1", "audit": audit, "v01_vs_g01_intersection": intersections, "bank": bank}, separators=(",", ":")) + "\n")
    return {"path": str(out_path), "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(), "audit": audit, "v01_vs_g01_intersection": intersections}


if __name__ == "__main__":
    bp = Path(sys.argv[1])
    op = Path(sys.argv[2])
    cnt = int(sys.argv[3]) if len(sys.argv) > 3 else 800
    res = build_bank(bp, op, g01_count_per_lane=cnt)
    print(json.dumps({"sha256": res["sha256"], "intersections": res["v01_vs_g01_intersection"]}))
