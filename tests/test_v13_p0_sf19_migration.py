"""Tests for P0 explicit SF16 -> SF19 campaign migration (tools.v13.a10_migrate)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest
import torch

from quartz import chess_stockfish as csf
from tools.v13 import a10_migrate, a6_cycle as q, a6_state as journal
from tools.v13.dev_replay import digest, encode


def _build_fake_sf16_campaign(tmp_path: Path):
    primary_root = tmp_path / "primary"
    backup_root = tmp_path / "backup"
    run_root = tmp_path / "run"
    src_name = "a9_fake01"
    src_p = primary_root / src_name
    src_b = backup_root / src_name
    src_r = run_root / src_name
    for d in (src_p, src_b, src_r):
        d.mkdir(parents=True)

    proto = {"sf": csf.STOCKFISH_16_LEGACY_SHA256, "engine": "e" * 64}
    for s in (src_p, src_b):
        q.put(s / "protocol.json", proto)

    # Create tiny model + AdamW optimizer + CPU/CUDA RNG states
    layer = torch.nn.Linear(4, 2)
    opt = torch.optim.AdamW(layer.parameters(), lr=1e-4)
    x = torch.randn(3, 4)
    loss = layer(x).sum()
    loss.backward()
    opt.step()

    r3 = src_r / "round-00003"
    r3.mkdir()
    model_path = r3 / "model.pt"
    torch.save({"model_state_dict": layer.state_dict(), "cfg": {"test": True}}, model_path)
    model_sha = digest(model_path)

    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.ByteTensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16])
    resume_path = r3 / "resume.pt"
    torch.save(
        {
            "generation": 3,
            "model": model_sha,
            "optimizer": opt.state_dict(),
            "cpu": cpu_rng,
            "cuda": cuda_rng,
            "orders": [[0, 1, 2]],
        },
        resume_path,
    )

    exp_path = r3 / "exposure.gz"
    exp_path.write_bytes(gzip.compress(encode([["orb_tr_1"], ["orb_ev_1"]]).encode(), mtime=0))

    for r_idx in (1, 2, 3):
        rd = src_r / f"round-{r_idx:05d}"
        rd.mkdir(exist_ok=True)
        rows = [{"orbit": f"orb_tr_{r_idx}", "visit_probs": [[0, 1.0]], "terminal_z": 0.0}]
        (rd / "new_rows.gz").write_bytes(gzip.compress(encode(rows).encode(), mtime=0))

    head = None
    for g in range(4):
        meta = dict(
            protocol="p" * 64,
            train_ids=[f"tr_{i}" for i in range(g)],
            eval_ids=[f"ev_{i}" for i in range(g)],
            replay_ids=[f"tr_{i}" for i in range(g)],
            pending_ids=[],
            attempts=[],
            last=None,
        )
        files = {"model.pt": model_path}
        if g == 3:
            files["resume.pt"] = resume_path
            files["exposure.gz"] = exp_path
        head = q.snapshot((src_p, src_b), head, g, meta, files, True)

    sf_fake = tmp_path / "sf19_fake"
    sf_fake.write_bytes(b"not-real-sf19")
    return dict(
        primary_root=primary_root,
        backup_root=backup_root,
        run_root=run_root,
        src_name=src_name,
        src_receipt=head["receipt"],
        model_sha=model_sha,
        opt=opt,
        cpu_rng=cpu_rng,
        cuda_rng=cuda_rng,
        sf_fake=sf_fake,
        src_p=src_p,
        src_b=src_b,
    )


def test_migration_preserves_state_and_source_is_immutable(tmp_path, monkeypatch):
    env = _build_fake_sf16_campaign(tmp_path)
    orig_digest = a10_migrate.digest

    def fake_digest(p):
        if Path(p) == env["sf_fake"]:
            return csf.STOCKFISH_19_SHA256
        return orig_digest(p)

    monkeypatch.setattr(a10_migrate, "digest", fake_digest)
    pre_p = a10_migrate._snapshot_tree_digests(env["src_p"])
    pre_b = a10_migrate._snapshot_tree_digests(env["src_b"])

    res = a10_migrate.migrate_sf16_to_sf19(
        src_name=env["src_name"],
        dst_name="a10_sf19_test01",
        expected_src_receipt=env["src_receipt"],
        expected_src_model=env["model_sha"],
        primary_root=env["primary_root"],
        backup_root=env["backup_root"],
        run_root=env["run_root"],
        sf_path=env["sf_fake"],
        require_distinct_devices=False,
        require_disk_reserve=False,
        report_path=tmp_path / "report.json",
    )
    assert res["target"]["source_immutable_verified"] is True
    assert res["target"]["seed_replay_rows"] == 3
    assert a10_migrate._snapshot_tree_digests(env["src_p"]) == pre_p
    assert a10_migrate._snapshot_tree_digests(env["src_b"]) == pre_b

    dst_head = journal.load(
        env["primary_root"] / "a10_sf19_test01",
        env["backup_root"] / "a10_sf19_test01",
        expected=res["target"]["genesis_receipt"],
    )
    assert dst_head["generation"] == 0
    assert dst_head["metadata"]["train_ids"] == ["tr_0", "tr_1", "tr_2"]
    assert dst_head["metadata"]["eval_ids"] == ["ev_0", "ev_1", "ev_2"]
    assert dst_head["metadata"]["migrated_from"]["receipt"] == env["src_receipt"]
    assert dst_head["metadata"]["migrated_from"]["sf_from"] == csf.STOCKFISH_16_LEGACY_SHA256
    assert dst_head["metadata"]["migrated_from"]["sf_to"] == csf.STOCKFISH_19_SHA256

    restored = torch.load(dst_head["files"]["resume.pt"], map_location="cpu", weights_only=True)
    assert restored["generation"] == 0
    assert restored["parent_generation"] == 3
    assert restored["model"] == env["model_sha"]
    assert torch.equal(restored["cpu"], env["cpu_rng"])
    assert torch.equal(restored["cuda"], env["cuda_rng"])
    assert len(restored["optimizer"]["state"]) == len(env["opt"].state_dict()["state"])


def test_migration_negative_guards(tmp_path, monkeypatch):
    env = _build_fake_sf16_campaign(tmp_path)
    orig_digest = a10_migrate.digest

    # 1. Refuse in-place overwrite
    with pytest.raises(ValueError, match="overwrite"):
        a10_migrate.migrate_sf16_to_sf19(
            src_name=env["src_name"],
            dst_name=env["src_name"],
            primary_root=env["primary_root"],
            backup_root=env["backup_root"],
            run_root=env["run_root"],
            sf_path=env["sf_fake"],
            require_distinct_devices=False,
            require_disk_reserve=False,
            report_path=None,
        )

    # 2. Refuse wrong Stockfish SHA (not SF19)
    with pytest.raises(ValueError, match="SF19"):
        a10_migrate.migrate_sf16_to_sf19(
            src_name=env["src_name"],
            dst_name="a10_bad_sf",
            expected_src_receipt=env["src_receipt"],
            expected_src_model=env["model_sha"],
            primary_root=env["primary_root"],
            backup_root=env["backup_root"],
            run_root=env["run_root"],
            sf_path=env["sf_fake"],
            require_distinct_devices=False,
            require_disk_reserve=False,
            report_path=None,
        )

    # 3. Refuse tampered expected receipt
    def fake_digest(p):
        if Path(p) == env["sf_fake"]:
            return csf.STOCKFISH_19_SHA256
        return orig_digest(p)

    monkeypatch.setattr(a10_migrate, "digest", fake_digest)
    with pytest.raises(ValueError, match="receipt"):
        a10_migrate.migrate_sf16_to_sf19(
            src_name=env["src_name"],
            dst_name="a10_bad_receipt",
            expected_src_receipt="0" * 64,
            expected_src_model=env["model_sha"],
            primary_root=env["primary_root"],
            backup_root=env["backup_root"],
            run_root=env["run_root"],
            sf_path=env["sf_fake"],
            require_distinct_devices=False,
            require_disk_reserve=False,
            report_path=None,
        )
