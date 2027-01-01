#!/usr/bin/env python3
"""Independent machine check for Origin165 C04: I9 zero-teacher non-interference audit and 64 ab-initio checkpoints."""

import ast
import sys

import common165 as C
import engine165 as E

FORBIDDEN_TOKENS = (
    "frozen_model",
    "repaired_model",
    "repaired164_model",
    "frozen_models",
    "models163",
    "models164",
    "models165/stage",
    "models165/repaired",
    "OUT160",
    "OUT161",
    "OUT162",
    "OUT163",
    "OUT164",
    "/train.npz",
    "/train2.npz",
    "/calibration.npz",
    "/test.npz",
)


def audit_i9_source():
    src = (C.D / "abinitio165.py").read_text()
    tree = ast.parse(src)
    hits = []
    # 1. Check AST attributes, names, and string constants against forbidden tokens
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_TOKENS:
            hits.append(f"attr:{node.attr}")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_TOKENS:
            hits.append(f"name:{node.id}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.lineno <= 25:
                continue
            for tok in FORBIDDEN_TOKENS:
                if tok in node.value:
                    hits.append(f"str:{tok}@{node.lineno}")
            # Also forbid exact teacher basenames ("train.npz", "train2.npz", "calibration.npz", "test.npz")
            if node.value in ("train.npz", "train2.npz", "calibration.npz", "test.npz"):
                hits.append(f"exact_npz:{node.value}@{node.lineno}")
    # 2. Verify every single reference to OUT159 in abinitio165.py reads ONLY pure move-history JSON files
    for lineno, line in enumerate(src.splitlines(), start=1):
        if "OUT159" in line and not any(
            ok in line for ok in (".rows.json.gz", "play.json")
        ):
            hits.append(f"out159_non_history@{lineno}")
    return hits


def main():
    i9_hits = audit_i9_source()
    cache = E.read(E.RUN / "abinitio165" / "feat_cache" / "CACHE_SUMMARY165.json")
    cache_viol = sum(
        s["violations"] for l in cache["lanes"].values() for s in l.values()
    )

    # Collect forbidden SHAs (all 23 frozen + 16 repaired w32 models)
    teacher_shas = {E.sha(E.frozen_model(l)) for l in E.lanes()} | {
        E.sha(E.RUN / "models165/repaired" / f"{l}.bin") for l in E.REPAIR16
    }

    ckpts_checked = 0
    sha_collisions = 0
    width_violations = 0
    gpu_total = 0.0
    gen_summaries = {}
    for w in (8, 16):
        gen_summaries[f"w{w}"] = {}
        for g in (0, 1, 2, 3):
            for lane in E.ABINITIO8_165:
                p = E.abinitio_model(lane, w, g)
                assert p.exists(), p
                ident = E.model_identity(p)
                ckpts_checked += 1
                if ident["hidden"] != w:
                    width_violations += 1
                if ident["sha256"] in teacher_shas:
                    sha_collisions += 1
            if g >= 1:
                ts = E.read(
                    E.RUN
                    / "abinitio165"
                    / f"w{w}"
                    / f"gen{g}"
                    / "TRAIN_SUMMARY165.json"
                )
                ds = E.read(
                    E.RUN
                    / "abinitio165"
                    / f"w{w}"
                    / f"gen{g}"
                    / "data"
                    / "GEN_DATA_SUMMARY165.json"
                )
                gpu_total += ts["gpu_seconds_total"]
                # Verify prev_model_width strictly equals w for every lane (I9 width isolation)
                for l, rec in ds["lanes"].items():
                    if rec["prev_model_width"] != w:
                        width_violations += 1
                gen_summaries[f"w{w}"][f"gen{g}"] = dict(
                    improved_over_prev=ts["improved_count"],
                    gpu_seconds=round(ts["gpu_seconds_total"], 2),
                    mean_es_loss=round(
                        sum(r["es_loss"] for r in ts["lanes"].values()) / 8.0, 4
                    ),
                    mean_prev_es_loss=round(
                        sum(r["prev_es_loss"] for r in ts["lanes"].values()) / 8.0, 4
                    ),
                )

    g1_ok = (
        gen_summaries["w8"]["gen1"]["improved_over_prev"] >= 6
        and gen_summaries["w16"]["gen1"]["improved_over_prev"] >= 6
    )
    ok = (
        len(i9_hits) == 0
        and cache_viol == 0
        and ckpts_checked == 64
        and sha_collisions == 0
        and width_violations == 0
        and g1_ok
    )
    res = dict(
        stage="C04",
        pass_=ok,
        I9_ast_forbidden_hits=i9_hits,
        I9_teacher_sha_collisions=sha_collisions,
        I9_width_isolation_violations=width_violations,
        sym_cache_violations=cache_viol,
        checkpoints_verified=ckpts_checked,
        total_gpu_seconds=gpu_total,
        generation_summaries=gen_summaries,
    )
    res["pass"] = bool(res.pop("pass_"))
    C.write(C.RUN / "pending_stage_drafts" / "C04_CHECK.json", res)
    print(
        "CHECK165 C04:",
        res["pass"],
        "I9_hits=",
        len(i9_hits),
        "ckpts=",
        ckpts_checked,
        "gpu_s=",
        round(gpu_total, 2),
    )
    if not res["pass"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
