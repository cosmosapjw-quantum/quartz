#!/usr/bin/env python3
"""Focused local filesystem/Git fixtures. Fake probe gates are not native science."""

from pathlib import Path
import contextlib, copy, hashlib, importlib.util, io, json, os, subprocess, sys, tarfile, tempfile, time, unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "consolidate156", HERE.parent / "consolidate156.py"
)
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, x):
    Path(p).write_text(json.dumps(x, sort_keys=True) + "\n")
    return sha(p)


class Fixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="archive_fixture_", dir=HERE)
        self.p = Path(self.tmp.name)
        self.ops = self.p / "ops"
        self.ops.mkdir()
        self.live = self.p / "live"
        self.live.mkdir()
        self.source = self.p / "source"
        self.source.mkdir()
        self.payload = self.source / "model.bin"
        self.payload.write_bytes(b"fixture model data\n")
        os.chmod(self.payload, 0o755)
        os.utime(self.payload, ns=(1234567890123456789, 1234567890123456789))

    def tearDown(self):
        self.tmp.cleanup()

    def cli(self, *args, ok=True):
        r = subprocess.run(
            [
                sys.executable,
                "-B",
                str(HERE.parent / "consolidate156.py"),
                *map(str, args),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if ok:
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        else:
            self.assertNotEqual(r.returncode, 0, r.stdout)
        return r

    def archive_verify(self, extras=()):
        rows = [
            {
                "source": str(self.payload),
                "archive_path": "data/model.bin",
                "role": "model",
                "sha256": sha(self.payload),
            }
        ] + list(extras)
        plan = self.ops / "archive_plan.json"
        digest = write(plan, {"schema": "origin156_archive_plan/v1", "files": rows})
        archive = self.ops / "single.tar.gz"
        receipt = self.ops / "archive.json"
        self.cli(
            "archive",
            "--plan",
            plan,
            "--plan-sha256",
            digest,
            "--archive",
            archive,
            "--receipt",
            receipt,
        )
        verify = self.ops / "verified.json"
        restore = self.ops / "restored"
        self.cli(
            "verify",
            "--archive",
            archive,
            "--receipt",
            receipt,
            "--receipt-sha256",
            sha(receipt),
            "--output",
            verify,
            "--restore-dir",
            restore,
        )
        return archive, receipt, verify, restore

    def gates(self, verification):
        value = json.loads(verification.read_text())
        repo = self.live / "repo"
        data = self.live / "data"
        output = self.live / "probes"
        for x in (repo, data, output):
            x.mkdir()
        (data / "model.bin").write_bytes(self.payload.read_bytes())
        os.chmod(data / "model.bin", 0o755)
        retention = self.ops / "retention.json"
        rid = write(
            retention,
            {
                "schema": "origin156_consolidated_M_runtime_retention/v1",
                "runner_sha256": "1" * 64,
                "repository": {"head": "2" * 40},
                "files": [
                    {
                        "scope": "data",
                        "path": "model.bin",
                        "sha256": sha(data / "model.bin"),
                        "bytes": (data / "model.bin").stat().st_size,
                        "mode": 0o755,
                    }
                ],
            },
        )
        receipts = []
        for i in range(46):
            p = output / f"{i}.json"
            h = write(
                p,
                {
                    "status": "implementation_verified",
                    "lane": "fixture_" + str(i // 2),
                    "seed": i % 2,
                    "arm": "cpu_fresh156",
                    "answered_native_searches": 1,
                    "pending_native_search": False,
                    "native_process": {"exit_code": 0},
                },
            )
            receipts.append({"path": str(p), "sha256": h, "bytes": p.stat().st_size})
        summary = {
            "schema": "origin156_consolidated_runtime_invocation/v1",
            "status": "implementation_verified",
            "repo": str(repo),
            "data": str(data),
            "output": str(output),
            "started_unix_ns": max(time.time_ns(), value["finished_unix_ns"] + 1),
            "completed_probes": 46,
            "receipts": receipts,
            "retention_manifest": {"path": str(retention), "sha256": rid},
            "runner_sha256": "1" * 64,
            "repo_head": "2" * 40,
            "new_scientific_fits": 0,
            "new_scientific_games": 0,
            "allocation_credit": False,
            "source_and_input_stat_recheck": True,
            "full_RUN_restore_claimed": False,
        }
        ps = self.ops / "portable.json"
        sh = write(ps, summary)
        closed = self.ops / "original_closed.json"
        closing = {
            "schema": "origin156_final_operational_closure/v1",
            "status": "twenty_stages_published_external_restore_verified_duplicates_removed",
            "publication_stages": 20,
            "drift_watchdog_stages": 20,
            "stage_order": [f"{p}{i:02d}" for p in ("R", "C") for i in range(1, 11)],
            "git_remote_head_verified": True,
            "git_worktree_clean": True,
            "parent_worktree_unchanged": True,
            "restored": {
                "native_status": "implementation_verified",
                "external_status": "implementation_verified",
            },
        }
        ch = write(closed, closing)
        gates = self.ops / "gates.json"
        gh = write(
            gates,
            {
                "schema": "origin156_cleanup_gates/v1",
                "original_closure": {
                    "path": str(closed),
                    "sha256": ch,
                    "require": {"status": closing["status"]},
                },
                "portable_runtime": {
                    "path": str(ps),
                    "sha256": sh,
                    "require": {"status": "implementation_verified"},
                },
            },
        )
        return gates, gh

    def cleanup_plan(self, paths, extra=()):
        request = self.ops / "cleanup_request.json"
        h = write(
            request,
            {
                "schema": "origin156_cleanup_request/v1",
                "paths": paths,
                "protected_roots": list(map(str, extra)),
            },
        )
        plan = self.ops / "cleanup_plan.json"
        self.cli(
            "plan-cleanup",
            "--request",
            request,
            "--request-sha256",
            h,
            "--output",
            plan,
        )
        return plan

    def clean(self, plan, verification, gates, gsha, journal="cleanup.jsonl"):
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            return M.cleanup(
                plan,
                sha(plan),
                verification,
                sha(verification),
                gates,
                gsha,
                self.ops / journal,
            )

    def test_stream_archive_restore_sha_mode_and_expected_link_ctime(self):
        before = M.stamp(self.payload.stat())
        os.link(self.payload, self.source / "alias.bin")
        rows = [
            {
                "source": str(self.payload),
                "archive_path": "data/model.bin",
                "role": "model",
                "expected_stat": before,
            }
        ]
        plan = self.ops / "p.json"
        ph = write(plan, {"schema": "origin156_archive_plan/v1", "files": rows})
        a = self.ops / "one.tar.gz"
        r = self.ops / "one.json"
        self.cli(
            "archive",
            "--plan",
            plan,
            "--plan-sha256",
            ph,
            "--archive",
            a,
            "--receipt",
            r,
        )
        v = self.ops / "v.json"
        d = self.ops / "restore"
        self.cli(
            "verify",
            "--archive",
            a,
            "--receipt",
            r,
            "--receipt-sha256",
            sha(r),
            "--output",
            v,
            "--restore-dir",
            d,
        )
        self.assertEqual((d / "data/model.bin").read_bytes(), self.payload.read_bytes())
        self.assertEqual(M.stamp((d / "data/model.bin").stat())["mode"], 0o755)
        self.assertEqual((d / "data/model.bin").stat().st_mtime_ns, 1234567890123456789)

    def test_no_overwrite_and_source_symlink_refusal(self):
        a, r, v, d = self.archive_verify()
        before = a.read_bytes()
        plan = self.ops / "archive_plan.json"
        self.cli(
            "archive",
            "--plan",
            plan,
            "--plan-sha256",
            sha(plan),
            "--archive",
            a,
            "--receipt",
            self.ops / "second.json",
            ok=False,
        )
        self.assertEqual(a.read_bytes(), before)
        alias = self.p / "alias"
        alias.symlink_to(self.source, target_is_directory=True)
        with self.assertRaisesRegex(M.Refusal, "symlink"):
            M.validate_rows(
                {
                    "schema": "origin156_archive_plan/v1",
                    "files": [
                        {
                            "source": str(alias / "model.bin"),
                            "archive_path": "x",
                            "role": "private",
                        }
                    ],
                }
            )

    def test_source_expected_sha_failure_retains_partial(self):
        plan = self.ops / "bad.json"
        ph = write(
            plan,
            {
                "schema": "origin156_archive_plan/v1",
                "files": [
                    {
                        "source": str(self.payload),
                        "archive_path": "x",
                        "role": "source",
                        "sha256": "0" * 64,
                    }
                ],
            },
        )
        a = self.ops / "bad.tar.gz"
        r = self.ops / "bad.receipt"
        self.cli(
            "archive",
            "--plan",
            plan,
            "--plan-sha256",
            ph,
            "--archive",
            a,
            "--receipt",
            r,
            ok=False,
        )
        self.assertTrue(a.exists())
        self.assertFalse(r.exists())
        self.assertTrue(Path(str(r) + ".failure.json").exists())
        self.assertTrue(self.payload.exists())

    def test_member_path_and_reserved_names_refuse(self):
        for name in (
            "../outside",
            "/absolute",
            "x/../y",
            "MANIFEST156.json",
            "_verification_git156/0.git",
        ):
            with self.subTest(name=name), self.assertRaises(M.Refusal):
                M.validate_rows(
                    {
                        "schema": "origin156_archive_plan/v1",
                        "files": [
                            {
                                "source": str(self.payload),
                                "archive_path": name,
                                "role": "source",
                            }
                        ],
                    }
                )

    def test_member_tamper_fails_even_with_new_outer_sha(self):
        a, r, v, d = self.archive_verify()
        with tarfile.open(a, "r:gz") as t:
            members = [(copy.copy(x), t.extractfile(x).read()) for x in t]
        bad = self.ops / "tampered.tar.gz"
        with tarfile.open(bad, "w:gz", format=tarfile.PAX_FORMAT) as t:
            for info, payload in members:
                if info.name == "data/model.bin":
                    payload = b"X" + payload[1:]
                t.addfile(info, io.BytesIO(payload))
        rr = json.loads(r.read_text())
        rr["archive"] = M.stable(bad)[0]
        br = self.ops / "tampered_receipt.json"
        bh = write(br, rr)
        self.cli(
            "verify",
            "--archive",
            bad,
            "--receipt",
            br,
            "--receipt-sha256",
            bh,
            "--output",
            self.ops / "bad_verified.json",
            "--restore-dir",
            self.ops / "bad_restored",
            ok=False,
        )
        self.assertFalse((self.ops / "bad_verified.json").exists())
        self.assertTrue(bad.exists())

    def test_cross_root_hardlinks_and_literal_symlink_cleanup(self):
        a = self.p / "old_a"
        b = self.p / "old_b"
        a.mkdir()
        b.mkdir()
        (a / "data").write_bytes(b"old shared")
        os.link(a / "data", b / "data")
        keep = self.p / "keep"
        keep.mkdir()
        (keep / "important").write_text("preserve")
        link = self.p / "old_backup_link"
        link.symlink_to(keep, target_is_directory=True)
        archive, receipt, verification, restore = self.archive_verify()
        plan = self.cleanup_plan(
            [
                {"path": str(a), "kind": "directory", "reason": "fixture obsolete"},
                {"path": str(b), "kind": "directory", "reason": "fixture obsolete"},
                {
                    "path": str(link),
                    "kind": "symlink",
                    "reason": "literal obsolete alias",
                },
            ],
            [keep],
        )
        gates, gh = self.gates(verification)
        result = self.clean(plan, verification, gates, gh)
        self.assertEqual(len(result["completed_roots"]), 3)
        self.assertFalse(a.exists())
        self.assertFalse(b.exists())
        self.assertFalse(os.path.lexists(link))
        self.assertEqual((keep / "important").read_text(), "preserve")

    def test_new_file_after_plan_stops_all_deletion(self):
        old = self.p / "old"
        old.mkdir()
        (old / "first").write_text("x")
        a, r, v, d = self.archive_verify()
        plan = self.cleanup_plan(
            [{"path": str(old), "kind": "directory", "reason": "old"}]
        )
        g, gh = self.gates(v)
        (old / "new_unplanned").write_text("new data")
        with self.assertRaisesRegex(M.Refusal, "tree changed"):
            self.clean(plan, v, g, gh)
        self.assertTrue((old / "first").exists())
        self.assertTrue((old / "new_unplanned").exists())

    def test_retained_source_change_stops_deletion(self):
        old = self.p / "old"
        old.mkdir()
        a, r, v, d = self.archive_verify()
        plan = self.cleanup_plan(
            [{"path": str(old), "kind": "directory", "reason": "old"}]
        )
        g, gh = self.gates(v)
        self.payload.write_text("new meaningful work")
        with self.assertRaisesRegex(M.Refusal, "retained source changed"):
            self.clean(plan, v, g, gh)
        self.assertTrue(old.exists())

    def test_gate_freshness_and_duplicate_receipt_refuse(self):
        old = self.p / "old"
        old.mkdir()
        a, r, v, d = self.archive_verify()
        plan = self.cleanup_plan(
            [{"path": str(old), "kind": "directory", "reason": "old"}]
        )
        g, gh = self.gates(v)
        gates = json.loads(g.read_text())
        ps = Path(gates["portable_runtime"]["path"])
        value = json.loads(ps.read_text())
        value["started_unix_ns"] = 0
        gates["portable_runtime"]["sha256"] = write(ps, value)
        gh = write(g, gates)
        with self.assertRaisesRegex(M.Refusal, "fresh runtime"):
            self.clean(plan, v, g, gh)
        value["started_unix_ns"] = time.time_ns()
        value["receipts"][1] = value["receipts"][0]
        gates["portable_runtime"]["sha256"] = write(ps, value)
        gh = write(g, gates)
        with self.assertRaisesRegex(M.Refusal, "duplicate"):
            self.clean(plan, v, g, gh)
        self.assertTrue(old.exists())

    def test_post_unlink_fsync_failure_reports_actual_missing_root(self):
        old = self.p / "old"
        old.mkdir()
        (old / "x").write_text("x")
        a, r, v, d = self.archive_verify()
        plan = self.cleanup_plan(
            [{"path": str(old), "kind": "directory", "reason": "old"}]
        )
        g, gh = self.gates(v)
        real = M.fsync_dir

        def fail_after(path):
            if Path(path) == old.parent and not old.exists():
                raise OSError("injected final parent fsync")
            return real(path)

        with (
            patch.object(M, "fsync_dir", side_effect=fail_after),
            self.assertRaises(OSError),
        ):
            self.clean(plan, v, g, gh)
        last = json.loads((self.ops / "cleanup.jsonl").read_text().splitlines()[-1])
        self.assertEqual(last["kind"], "cleanup_failed")
        self.assertFalse(last["current_root_exists"])
        self.assertTrue(last["current"]["root_unlinked"])
        self.assertTrue(a.exists())

    def test_failed_original_closure_cannot_be_whitelisted_by_require_map(self):
        old = self.p / "old"
        old.mkdir()
        a, r, v, d = self.archive_verify()
        plan = self.cleanup_plan(
            [{"path": str(old), "kind": "directory", "reason": "old"}]
        )
        g, gh = self.gates(v)
        gates = json.loads(g.read_text())
        closed = Path(gates["original_closure"]["path"])
        gates["original_closure"]["sha256"] = write(closed, {"status": "failed"})
        gates["original_closure"]["require"] = {"status": "failed"}
        gh = write(g, gates)
        with self.assertRaisesRegex(M.Refusal, "operational closure"):
            self.clean(plan, v, g, gh)
        self.assertTrue(old.exists())

    def test_runtime_required_data_must_be_archived_and_still_unchanged(self):
        old = self.p / "old"
        old.mkdir()
        a, r, v, d = self.archive_verify()
        plan = self.cleanup_plan(
            [{"path": str(old), "kind": "directory", "reason": "old"}]
        )
        g, gh = self.gates(v)
        live = self.live / "data/model.bin"
        live.write_bytes(b"changed-after-probe")
        with self.assertRaisesRegex(M.Refusal, "runtime input changed"):
            self.clean(plan, v, g, gh)
        ret = self.ops / "retention.json"
        value = json.loads(ret.read_text())
        value["files"][0].update(sha256=sha(live), bytes=live.stat().st_size)
        summary = self.ops / "portable.json"
        s = json.loads(summary.read_text())
        s["retention_manifest"]["sha256"] = write(ret, value)
        gates = json.loads(g.read_text())
        gates["portable_runtime"]["sha256"] = write(summary, s)
        gh = write(g, gates)
        with self.assertRaisesRegex(M.Refusal, "runtime data missing"):
            self.clean(plan, v, g, gh)
        self.assertTrue(old.exists())

    def test_protected_primary_and_live_environment_paths(self):
        primary = self.p / "quartz"
        primary.mkdir()
        (primary / ".git").mkdir()
        (primary / "src").mkdir()
        env = self.p / "live_env"
        env.mkdir()
        with (
            patch.object(M, "PRIMARY", primary),
            patch.object(M, "PERMANENT", [primary / ".git", env]),
        ):
            for p in (primary, primary / ".git", primary / "src", env):
                with self.subTest(p=p), self.assertRaises(M.Refusal):
                    M.safe_targets([{"path": str(p)}])
            for name in (
                "results",
                ".pytest_cache",
                "QUARTZ_CLAUE_SCIENTIST_AGENT_CONTEXT.md",
            ):
                M.safe_targets([{"path": str(primary / name)}])

    def test_planned_parent_identity_is_checked_at_unlink(self):
        old = self.p / "old"
        old.mkdir()
        (old / "x").write_text("x")
        plan = self.cleanup_plan(
            [{"path": str(old), "kind": "directory", "reason": "old"}]
        )
        row = json.loads(plan.read_text())["paths"][0]
        row["parent_identity"]["ino"] += 1
        progress = {"removed_entries": 0, "root_unlinked": False}
        with self.assertRaisesRegex(M.Refusal, "parent identity"):
            M.unlink_planned(row, progress)
        self.assertTrue(old.exists())

    def test_all_refs_detached_tip_restore_and_absent_worktree_unregister(self):
        repo = self.p / "repo"
        repo.mkdir()

        def git(*a):
            return (
                subprocess.check_output(
                    [
                        "git",
                        "-c",
                        "user.name=Fixture",
                        "-c",
                        "user.email=fixture@invalid",
                        "-C",
                        str(repo),
                        *a,
                    ],
                    stderr=subprocess.PIPE,
                )
                .decode()
                .strip()
            )

        git("init", "-q")
        (repo / "tracked").write_text("base")
        git("add", "tracked")
        git("commit", "-qm", "base")
        tree = git("rev-parse", "HEAD^{tree}")
        git("update-ref", "refs/quartz/tree_object", tree)
        wt = self.p / "detached_worktree"
        git("worktree", "add", "--quiet", "--detach", str(wt), "HEAD")
        (wt / "tracked").write_text("detached")
        subprocess.check_call(
            [
                "git",
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@invalid",
                "-C",
                str(wt),
                "commit",
                "-qam",
                "detached",
            ]
        )
        (wt / "private.txt").write_text("unpublished fixture overlay")
        bundle = self.ops / "all.bundle"
        br = self.ops / "bundle.json"
        self.cli("bundle", "--repo", repo, "--bundle", bundle, "--receipt", br)
        extras = [
            {
                "source": str(bundle),
                "archive_path": "git/all.bundle",
                "role": "git_bundle",
            },
            {
                "source": str(br),
                "archive_path": "git/receipt.json",
                "role": "git_bundle_receipt",
            },
            {
                "source": str(wt / "private.txt"),
                "archive_path": "private/overlay.txt",
                "role": "private_overlay",
            },
        ]
        a, r, v, d = self.archive_verify(extras)
        proof = json.loads(v.read_text())["git_bundle_proofs"][0]
        self.assertIn(tree, proof["required_object_ids_verified"])
        plan = self.cleanup_plan(
            [
                {
                    "path": str(wt),
                    "kind": "worktree",
                    "reason": "obsolete fixture worktree",
                }
            ]
        )
        g, gh = self.gates(v)
        # This required runtime source is absent as a standalone tar member: the exact
        # restored Git HEAD:path blob must supply its byte/mode coverage instead.
        runtime_source = self.live / "repo/tracked"
        runtime_source.write_bytes((repo / "tracked").read_bytes())
        mode = M.stamp((repo / "tracked").stat())["mode"]
        os.chmod(runtime_source, mode)
        ret = self.ops / "retention.json"
        rv = json.loads(ret.read_text())
        head = git("rev-parse", "HEAD")
        rv["repository"]["head"] = head
        rv["files"].append(
            {
                "scope": "repo",
                "path": "tracked",
                "sha256": sha(runtime_source),
                "bytes": runtime_source.stat().st_size,
                "mode": mode,
            }
        )
        ps = self.ops / "portable.json"
        pv = json.loads(ps.read_text())
        pv["repo_head"] = head
        pv["retention_manifest"]["sha256"] = write(ret, rv)
        gv = json.loads(g.read_text())
        gv["portable_runtime"]["sha256"] = write(ps, pv)
        gh = write(g, gv)
        result = self.clean(plan, v, g, gh)
        self.assertEqual(result["status"], "planned_cleanup_completed")
        self.assertFalse(wt.exists())
        self.assertNotIn(str(wt), git("worktree", "list", "--porcelain"))
        self.assertTrue((repo / ".git").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
