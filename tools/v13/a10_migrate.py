"""Explicit SF16 -> SF19 campaign migration preserving sealed A9 N3 state.

Reads the sealed Stockfish 16 campaign (`a9_engine01`) strictly read-only,
verifies its immutable `protocol.json`, receipt chain, `N3` weights, AdamW
optimizer buffers, CPU/CUDA RNG states, historical replay shards, and disjoint
exposure orbits, and initializes a NEW two-store Stockfish 19 campaign at
`seq=0, generation=0` carrying forward full parent lineage and all prior
opening exclusions. Refuses in-place overwrites and never mutates the source.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import fcntl
import gzip
import json
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Any

from quartz import chess_stockfish as csf
from . import a6_cycle as q, a6_state as journal, a7_recovery as rec
from .dev_replay import digest, encode, require

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SRC = "a9_engine01"
DEFAULT_DST = "a10_sf19_engine01"
DEFAULT_SRC_RECEIPT = "240d739a334f39ed711e17230295958c2f9b58d3cd096fe24a5b13a5242aba34"
DEFAULT_SRC_MODEL = "ae12565f9d9e5d1181473bb10dffcfbadb374eb5c9215c68810295f96d7393b3"
DEFAULT_CAL_PATH = ROOT / "docs/research/quartz-alpha9-20270102/SF19_CALIBRATION.json"
DEFAULT_REPORT_PATH = (
    ROOT / "docs/research/quartz-v13-release-20270102/P0_SF19_MIGRATION.json"
)
MIN_FREE_BYTES = 200_250_000_000


def _snapshot_tree_digests(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not root.is_dir():
        return out
    for p in sorted(root.rglob("*")):
        if p.is_file() and not p.is_symlink():
            out[p.relative_to(root).as_posix()] = digest(p)
    return out


def _validate_campaign_name(name: str) -> None:
    require(
        bool(re.fullmatch(r"[a-z][a-z0-9_]{2,44}", name)),
        f"invalid campaign name: {name}",
    )


def _load_calibration(cal_path: Path, sf_sha: str) -> dict[str, Any]:
    require(cal_path.is_file() and not cal_path.is_symlink(), f"missing calibration: {cal_path}")
    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    require(
        cal.get("schema") == "quartz-sf19-calibration-v1"
        and cal.get("stockfish_19_sha256") == sf_sha
        and cal.get("stockfish_16_sha256") == csf.STOCKFISH_16_LEGACY_SHA256,
        "SF19 calibration SHA mismatch",
    )
    eff = float(cal["calibrated_anchors"]["1320"])
    require(500.0 <= eff <= 4000.0, f"invalid calibrated anchor: {eff}")
    return dict(
        path=str(cal_path.relative_to(ROOT)) if cal_path.is_relative_to(ROOT) else str(cal_path),
        sha256=digest(cal_path),
        effective_anchor_elo=eff,
        stockfish_full_elo=csf.STOCKFISH_19_CCRL_FULL_ELO,
    )


def _stage_seed_replay(src_run: Path, dst_seed: Path, src_gen: int) -> tuple[int, list[dict]]:
    all_rows: list[dict] = []
    per_round: list[dict] = []
    for r_idx in range(1, src_gen + 1):
        shard = src_run / f"round-{r_idx:05d}" / "new_rows.gz"
        require(shard.is_file() and not shard.is_symlink(), f"missing replay shard: {shard}")
        rows = json.loads(gzip.decompress(shard.read_bytes()))
        require(isinstance(rows, list) and len(rows) > 0, f"empty replay shard: {shard}")
        tagged = []
        for row in rows:
            require(isinstance(row, dict) and "orbit" in row and "visit_probs" in row, "bad replay row")
            tagged.append(dict(row, a9_round=r_idx))
        all_rows.extend(tagged)
        per_round.append(dict(round=r_idx, rows=len(rows), sha256=digest(shard)))
    seed_replay = dst_seed / "seed_replay.gz"
    seed_replay.write_bytes(gzip.compress(encode(all_rows).encode("utf-8"), mtime=0))
    return len(all_rows), per_round


def _verify_and_copy_resume(src_resume: Path, dst_resume: Path, expected_model_sha: str, expected_gen: int) -> dict[str, Any]:
    import torch

    raw = torch.load(src_resume, map_location="cpu", weights_only=True)
    require(isinstance(raw, dict), "resume.pt must be dict")
    require(raw.get("model") == expected_model_sha, "resume model SHA mismatch")
    require(raw.get("generation") == expected_gen, "resume generation mismatch")
    opt = raw.get("optimizer")
    require(
        isinstance(opt, dict) and isinstance(opt.get("state"), dict) and len(opt["state"]) > 0
        and isinstance(opt.get("param_groups"), list) and len(opt["param_groups"]) > 0,
        "invalid optimizer state",
    )
    cpu_rng = raw.get("cpu")
    cuda_rng = raw.get("cuda")
    require(
        isinstance(cpu_rng, torch.Tensor) and cpu_rng.dtype == torch.uint8 and cpu_rng.numel() > 0,
        "invalid CPU RNG state",
    )
    require(
        isinstance(cuda_rng, torch.Tensor) and cuda_rng.dtype == torch.uint8 and cuda_rng.numel() > 0,
        "invalid CUDA RNG state",
    )
    # Re-tag cleanly as generation=0 of the migrated campaign while preserving
    # optimizer state, CPU RNG, CUDA RNG, and full source lineage bit-for-bit.
    migrated = dict(
        generation=0,
        parent_generation=expected_gen,
        parent_resume_sha256=digest(src_resume),
        model=expected_model_sha,
        optimizer=opt,
        cpu=cpu_rng.clone(),
        cuda=cuda_rng.clone(),
        orders=raw.get("orders", []),
    )
    torch.save(migrated, dst_resume)
    check = torch.load(dst_resume, map_location="cpu", weights_only=True)
    require(
        check["model"] == expected_model_sha
        and check["generation"] == 0
        and check["parent_generation"] == expected_gen
        and torch.equal(check["cpu"], cpu_rng)
        and torch.equal(check["cuda"], cuda_rng)
        and len(check["optimizer"]["state"]) == len(opt["state"]),
        "migrated resume reload mismatch",
    )
    for k, state_val in opt["state"].items():
        for sk, sv in state_val.items():
            cv = check["optimizer"]["state"][k][sk]
            if isinstance(sv, torch.Tensor):
                require(torch.equal(sv, cv), f"optimizer tensor mismatch: {k}.{sk}")
            else:
                require(sv == cv, f"optimizer scalar mismatch: {k}.{sk}")
    return dict(
        src_resume_sha256=digest(src_resume),
        dst_resume_sha256=digest(dst_resume),
        optimizer_state_entries=len(opt["state"]),
        param_groups=len(opt["param_groups"]),
        cpu_rng_bytes=int(cpu_rng.numel()),
        cuda_rng_bytes=int(cuda_rng.numel()),
    )


def migrate_sf16_to_sf19(
    *,
    src_name: str = DEFAULT_SRC,
    dst_name: str = DEFAULT_DST,
    expected_src_receipt: str | None = DEFAULT_SRC_RECEIPT,
    expected_src_model: str | None = DEFAULT_SRC_MODEL,
    expected_src_gen: int = 3,
    primary_root: Path | None = None,
    backup_root: Path | None = None,
    run_root: Path | None = None,
    sf_path: Path | None = None,
    cal_path: Path = DEFAULT_CAL_PATH,
    require_distinct_devices: bool = True,
    require_disk_reserve: bool = True,
    report_path: Path | None = DEFAULT_REPORT_PATH,
    dry_run: bool = False,
) -> dict[str, Any]:
    _validate_campaign_name(src_name)
    _validate_campaign_name(dst_name)
    require(src_name != dst_name, "refusing to overwrite sealed SF16 campaign in place")

    p_root = primary_root or (Path(os.environ["V6"]) / "sessions")
    b_root = backup_root or (Path(os.environ["Z"]) / "alpha06/live")
    r_root = run_root or (Path(os.environ["B2"]) / "alpha06-sessions")
    sf_bin = sf_path or Path(os.environ["SF"])

    src_primary = p_root / src_name
    src_backup = b_root / src_name
    src_run = r_root / src_name
    dst_primary = p_root / dst_name
    dst_backup = b_root / dst_name
    dst_run = r_root / dst_name

    require(src_primary.resolve() != dst_primary.resolve(), "primary store collision")
    require(src_backup.resolve() != dst_backup.resolve(), "backup store collision")
    require(src_primary.is_dir() and src_backup.is_dir() and src_run.is_dir(), "missing source campaign")
    if require_distinct_devices:
        require(
            p_root.stat().st_dev != b_root.stat().st_dev,
            "primary and backup stores must reside on distinct filesystems",
        )
    if require_disk_reserve:
        require(
            shutil.disk_usage(p_root).free > MIN_FREE_BYTES
            and shutil.disk_usage(r_root).free > MIN_FREE_BYTES,
            "disk space below 200 GB reserve",
        )

    sf_sha = digest(sf_bin)
    require(
        sf_sha == csf.STOCKFISH_19_SHA256,
        f"target Stockfish binary must be SF19 ({csf.STOCKFISH_19_SHA256}), got {sf_sha}",
    )
    cal_info = _load_calibration(cal_path, sf_sha)

    # Snapshot source store hashes strictly before reading to prove zero mutation.
    pre_primary_hashes = _snapshot_tree_digests(src_primary)
    pre_backup_hashes = _snapshot_tree_digests(src_backup)

    proto_p = src_primary / "protocol.json"
    proto_b = src_backup / "protocol.json"
    require(proto_p.is_file() and proto_b.is_file(), "missing source protocol.json")
    raw_proto_p = proto_p.read_bytes()
    require(raw_proto_p == proto_b.read_bytes(), "source protocol.json diverged across stores")
    src_proto = json.loads(raw_proto_p)
    require(
        src_proto.get("sf") == csf.STOCKFISH_16_LEGACY_SHA256,
        f"source campaign is not sealed under SF16 ({csf.STOCKFISH_16_LEGACY_SHA256})",
    )

    src_head = journal.load(src_primary, src_backup, expected=expected_src_receipt)
    require(src_head is not None and not src_head["degraded"], "source journal missing or degraded")
    require(src_head["generation"] == expected_src_gen, f"expected generation {expected_src_gen}, got {src_head['generation']}")
    src_model = src_head["files"]["model.pt"]
    src_resume = src_head["files"]["resume.pt"]
    src_exposure = src_head["files"]["exposure.gz"]
    src_model_sha = digest(src_model)
    if expected_src_model is not None:
        require(src_model_sha == expected_src_model, f"model SHA mismatch: {src_model_sha}")

    exp_pair = json.loads(gzip.decompress(src_exposure.read_bytes()))
    require(
        isinstance(exp_pair, list) and len(exp_pair) == 2
        and len(set(exp_pair[0]) & set(exp_pair[1])) == 0,
        "exposure orbits corrupted or overlapping",
    )

    src_meta = src_head["metadata"]
    carried_train_ids = list(src_meta.get("train_ids", []))
    carried_eval_ids = list(src_meta.get("eval_ids", []))
    carried_replay_ids = list(src_meta.get("replay_ids", []))
    require(
        not (set(carried_train_ids) & set(carried_eval_ids)),
        "source train/eval opening overlap",
    )

    dst_protocol = dict(
        schema="quartz-sf19-migrated-protocol-v1",
        engine_migration="pending_p3_freeze_or_bound_by_cycle",
        launcher=digest(Path(__file__)),
        cohort=digest(Path(csf.__file__)),
        recovery=digest(Path(rec.__file__)),
        rules=digest(ROOT / "quartz/dead.py"),
        sf=sf_sha,
        sf_version=csf.STOCKFISH_19_VERSION,
        effective_anchor_elo=cal_info["effective_anchor_elo"],
        migrated_from_campaign=src_name,
        migrated_from_generation=src_head["generation"],
        migrated_from_receipt=src_head["receipt"],
        migrated_from_sf=csf.STOCKFISH_16_LEGACY_SHA256,
        migrated_from_protocol_sha256=digest(proto_p),
    )

    summary: dict[str, Any] = dict(
        schema="quartz-p0-sf19-migration-v1",
        dry_run=dry_run,
        source=dict(
            campaign=src_name,
            generation=src_head["generation"],
            seq=src_head["seq"],
            receipt=src_head["receipt"],
            protocol_sha256=digest(proto_p),
            sf_sha256=src_proto["sf"],
            model_sha256=src_model_sha,
            resume_sha256=digest(src_resume),
            exposure_sha256=digest(src_exposure),
            exposure_train_orbits=len(exp_pair[0]),
            exposure_eval_orbits=len(exp_pair[1]),
            carried_train_ids=len(carried_train_ids),
            carried_eval_ids=len(carried_eval_ids),
            carried_replay_ids=len(carried_replay_ids),
        ),
        target=dict(
            campaign=dst_name,
            sf_sha256=sf_sha,
            sf_version=csf.STOCKFISH_19_VERSION,
            calibration=cal_info,
            protocol=dst_protocol,
        ),
    )

    if dry_run:
        return summary

    require(
        not dst_primary.exists() and not dst_backup.exists() and not dst_run.exists(),
        f"destination campaign already exists: {dst_name}",
    )

    dst_seed = dst_run / "seed-n3"
    dst_seed.mkdir(parents=True, exist_ok=False)
    dst_primary.mkdir(parents=True, exist_ok=False)
    dst_backup.mkdir(parents=True, exist_ok=False)

    with ExitStack() as stack:
        lock = stack.enter_context((dst_run / "lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)

        dst_model = dst_seed / "model.pt"
        shutil.copyfile(src_model, dst_model)
        require(digest(dst_model) == src_model_sha, "copied model digest mismatch")

        dst_exposure = dst_seed / "exposure.gz"
        shutil.copyfile(src_exposure, dst_exposure)
        require(digest(dst_exposure) == digest(src_exposure), "copied exposure digest mismatch")

        resume_info = _verify_and_copy_resume(
            src_resume, dst_seed / "resume_seed.pt", src_model_sha, expected_src_gen
        )
        replay_rows, replay_shards = _stage_seed_replay(src_run, dst_seed, expected_src_gen)

        migrated_from = dict(
            campaign=src_name,
            generation=src_head["generation"],
            receipt=src_head["receipt"],
            protocol_sha256=digest(proto_p),
            sf_from=csf.STOCKFISH_16_LEGACY_SHA256,
            sf_to=sf_sha,
            sf_version=csf.STOCKFISH_19_VERSION,
            calibration=cal_info,
            model_sha256=src_model_sha,
            src_resume_sha256=resume_info["src_resume_sha256"],
            dst_resume_sha256=resume_info["dst_resume_sha256"],
            seed_replay_rows=replay_rows,
            seed_replay_shards=replay_shards,
            exposure_sha256=digest(dst_exposure),
        )

        migration_manifest = dst_seed / "migration_manifest.json"
        q.put(migration_manifest, migrated_from)
        for store in (dst_primary, dst_backup):
            q.put(store / "protocol.json", dst_protocol)

        meta = dict(
            protocol=dst_protocol,
            migrated_from=migrated_from,
            train_ids=carried_train_ids,
            eval_ids=carried_eval_ids,
            replay_ids=carried_replay_ids,
            pending_ids=[],
            attempts=[],
            last=None,
        )
        assets = {
            "model.pt": dst_model,
            "resume.pt": dst_seed / "resume_seed.pt",
            "exposure.gz": dst_exposure,
            "seed_replay.gz": dst_seed / "seed_replay.gz",
            "migration_manifest.json": migration_manifest,
        }
        genesis = q.snapshot((dst_primary, dst_backup), None, 0, meta, assets, True)

    # Re-load strictly and verify source immutability.
    reloaded = journal.load(dst_primary, dst_backup, expected=genesis["receipt"])
    require(
        reloaded is not None
        and not reloaded["degraded"]
        and reloaded["generation"] == 0
        and reloaded["seq"] == 0
        and reloaded["opponent_allowed"] is True
        and digest(reloaded["files"]["model.pt"]) == src_model_sha,
        "genesis reload verification failed",
    )
    post_primary_hashes = _snapshot_tree_digests(src_primary)
    post_backup_hashes = _snapshot_tree_digests(src_backup)
    require(
        pre_primary_hashes == post_primary_hashes
        and pre_backup_hashes == post_backup_hashes,
        "source SF16 campaign mutated during migration!",
    )

    summary["target"].update(
        genesis_receipt=genesis["receipt"],
        genesis_seq=genesis["seq"],
        genesis_generation=genesis["generation"],
        opponent_allowed=genesis["opponent_allowed"],
        resume_verification=resume_info,
        seed_replay_rows=replay_rows,
        seed_replay_shards=replay_shards,
        seed_replay_sha256=digest(dst_seed / "seed_replay.gz"),
        source_immutable_verified=True,
        source_files_checked=len(pre_primary_hashes) + len(pre_backup_hashes),
    )
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = report_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, report_path)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", default=DEFAULT_SRC)
    parser.add_argument("--dst", default=DEFAULT_DST)
    parser.add_argument("--expected-src-receipt", default=DEFAULT_SRC_RECEIPT)
    parser.add_argument("--expected-src-model", default=DEFAULT_SRC_MODEL)
    parser.add_argument("--execute", action="store_true", help="Write migrated SF19 campaign")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args(argv)
    try:
        res = migrate_sf16_to_sf19(
            src_name=args.src,
            dst_name=args.dst,
            expected_src_receipt=args.expected_src_receipt or None,
            expected_src_model=args.expected_src_model or None,
            report_path=args.report if args.execute else None,
            dry_run=not args.execute,
        )
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
