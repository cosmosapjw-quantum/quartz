#!/usr/bin/env python3
"""Four focused mode-delta fixtures; real temporary Git, synthetic runtime receipts."""

from pathlib import Path
import copy, hashlib, importlib.util, json, os, subprocess, tempfile, unittest

HERE = Path(__file__).resolve().parent
SOURCE = Path(
    os.environ.get("QUARTZ156_CONSOLIDATE_SOURCE", str(HERE / "consolidate156_v2.py"))
)
spec = importlib.util.spec_from_file_location("consolidate156_mode_delta", SOURCE)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, sort_keys=True) + "\n")
    return sha(path)


class GitModeDelta(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="mode_delta156_", dir=HERE)
        self.root = Path(self.temp.name)
        self.repo, self.data, self.output = [
            self.root / name for name in ("repo", "data", "probes")
        ]
        for path in (self.repo, self.data, self.output):
            path.mkdir()
        self.plain, self.script = self.repo / "plain", self.repo / "script"
        self.plain.write_bytes(b"student\n")
        self.plain.chmod(0o664)
        self.script.write_bytes(b"#!/bin/sh\nexit 0\n")
        self.script.chmod(0o775)
        (self.repo / "link").symlink_to("plain")
        self.git(self.repo, "init", "-q")
        self.git(self.repo, "add", "plain", "script", "link")
        self.git(self.repo, "commit", "-qm", "fixture")
        self.head = self.git(self.repo, "rev-parse", "HEAD")
        bundle = self.root / "all.bundle"
        self.git(self.repo, "bundle", "create", str(bundle), "--all")
        self.bare = self.root / "restored.git"
        self.git(self.repo, "clone", "--quiet", "--bare", str(bundle), str(self.bare))
        self.assertEqual(self.git(self.bare, "rev-parse", "HEAD"), self.head)
        self.assertTrue(
            self.git(self.bare, "ls-tree", self.head, "--", "plain").startswith(
                "100644 blob "
            )
        )
        self.assertTrue(
            self.git(self.bare, "ls-tree", self.head, "--", "script").startswith(
                "100755 blob "
            )
        )
        self.payload = self.data / "input"
        self.payload.write_bytes(b"archived data\n")
        self.payload.chmod(0o664)
        self.members = [
            self.member("repo", "plain"),
            self.member("repo", "script"),
            self.member("data", "input"),
        ]
        self.verification = {
            "finished_unix_ns": 1,
            "manifest": {
                "members": [
                    {
                        "archive_path": "data/input",
                        **{k: self.members[2][k] for k in ("sha256", "bytes", "mode")},
                    }
                ]
            },
            "git_bundle_proofs": [
                {
                    "required_object_ids_verified": [self.head],
                    "restored_bare_repository": str(self.bare),
                    "bundle_sha256": sha(bundle),
                }
            ],
        }
        self.receipts = []
        for i in range(46):
            path = self.output / f"{i}.json"
            digest = write(
                path,
                {
                    "status": "implementation_verified",
                    "lane": f"fixture{i // 2}",
                    "seed": i % 2,
                    "arm": "cpu_fresh156",
                    "answered_native_searches": 1,
                    "pending_native_search": False,
                    "native_process": {"exit_code": 0},
                },
            )
            self.receipts.append({"path": str(path), "sha256": digest})
        self.closure = self.root / "closure.json"
        self.closed = {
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
        write(self.closure, self.closed)

    def tearDown(self):
        self.temp.cleanup()

    def git(self, repo, *args):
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
                    *args,
                ],
                stderr=subprocess.PIPE,
            )
            .decode()
            .strip()
        )

    def member(self, scope, name):
        path = {"repo": self.repo, "data": self.data}[scope] / name
        return {
            "scope": scope,
            "path": name,
            "sha256": sha(path),
            "bytes": path.stat().st_size,
            "mode": path.stat().st_mode & 0o7777,
        }

    def validate(self):
        retention, summary, gates = [
            self.root / name
            for name in ("retention.json", "summary.json", "gates.json")
        ]
        rh = write(
            retention,
            {
                "schema": "origin156_consolidated_M_runtime_retention/v1",
                "runner_sha256": "1" * 64,
                "repository": {"head": self.head},
                "files": self.members,
            },
        )
        sh = write(
            summary,
            {
                "schema": "origin156_consolidated_runtime_invocation/v1",
                "status": "implementation_verified",
                "completed_probes": 46,
                "receipts": self.receipts,
                "repo": str(self.repo),
                "data": str(self.data),
                "output": str(self.output),
                "started_unix_ns": 2,
                "new_scientific_fits": 0,
                "new_scientific_games": 0,
                "allocation_credit": False,
                "source_and_input_stat_recheck": True,
                "full_RUN_restore_claimed": False,
                "retention_manifest": {"path": str(retention), "sha256": rh},
                "runner_sha256": "1" * 64,
                "repo_head": self.head,
            },
        )
        gh = write(
            gates,
            {
                "schema": "origin156_cleanup_gates/v1",
                "original_closure": {
                    "path": str(self.closure),
                    "sha256": sha(self.closure),
                    "require": {"status": self.closed["status"]},
                },
                "portable_runtime": {
                    "path": str(summary),
                    "sha256": sh,
                    "require": {"status": "implementation_verified"},
                },
            },
        )
        return M.validate_gates(gates, gh, self.verification, [])

    def test_accepts_0664_and_0775_with_exact_git_executable_semantics(self):
        _, proof = self.validate()
        coverage = proof["runtime_archive_coverage"]
        self.assertEqual(coverage["files"], 3)
        self.assertEqual(coverage["git_fallback_files"], 2)
        self.assertIn("S_IXUSR", coverage["git_mode_semantics"])
        self.assertTrue(coverage["current_filesystem_mode_exact_retention_check"])
        self.assertTrue(coverage["archive_member_mode_exact_check"])

    def test_rejects_executable_bit_mismatch_in_both_directions(self):
        for name, mode in [("plain", 0o775), ("script", 0o664)]:
            with self.subTest(name=name):
                path = self.repo / name
                old_mode = path.stat().st_mode & 0o7777
                old_members = copy.deepcopy(self.members)
                path.chmod(mode)
                self.members = [self.member("repo", name)]
                with self.assertRaisesRegex(M.Refusal, "executable bit mismatch"):
                    self.validate()
                path.chmod(old_mode)
                self.members = old_members

    def test_current_full_mode_blob_bytes_and_archive_mode_remain_exact(self):
        with self.subTest(guard="current full mode"):
            self.plain.chmod(0o644)
            with self.assertRaisesRegex(M.Refusal, "runtime input changed after probe"):
                self.validate()
            self.plain.chmod(0o664)
        with self.subTest(guard="bundled blob bytes"):
            self.plain.write_bytes(b"changed\n")
            original = copy.deepcopy(self.members)
            self.members[0] = self.member("repo", "plain")
            with self.assertRaisesRegex(M.Refusal, "bundled runtime bytes differ"):
                self.validate()
            self.plain.write_bytes(b"student\n")
            self.members = original
        with self.subTest(guard="archive full mode"):
            self.payload.chmod(0o644)
            self.members[2] = self.member("data", "input")
            with self.assertRaisesRegex(
                M.Refusal, "runtime data missing from verified archive"
            ):
                self.validate()

    def test_nonregular_git_mode_and_special_filesystem_bits_refuse(self):
        with self.subTest(guard="Git symlink cannot cover a regular file"):
            path = self.repo / "link"
            path.unlink()
            path.write_bytes(b"plain")
            path.chmod(0o664)
            self.members = [self.member("repo", "link")]
            with self.assertRaisesRegex(M.Refusal, "Git mode is not regular"):
                self.validate()
        with self.subTest(guard="special filesystem permission bits"):
            self.plain.chmod(0o2664)
            self.members = [self.member("repo", "plain")]
            with self.assertRaisesRegex(M.Refusal, "invalid runtime permission mode"):
                self.validate()


if __name__ == "__main__":
    unittest.main(verbosity=2)
