"""Real local package/copy/ledger fixtures; remote Git and physical-device boundary mocked."""

import hashlib, json, sys, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hot_backup156 as h
from fixtures156 import COMMON_BYTES, make_package, write_stage


class HotStorageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="hot156-test-")
        self.base = Path(self.temp.name)
        self.hot, self.external, self.ops, self.run = (
            self.base / n for n in ("hot", "external", "ops", "run")
        )
        self.run.mkdir()
        self.docs = self.base / "repo/docs/research/project"
        self.docs.mkdir(parents=True)
        (self.docs / "common156.py").write_bytes(COMMON_BYTES)
        self.bootstrap = {}
        self.bind = patch.multiple(
            h,
            HOT=self.hot,
            EXTERNAL=self.external,
            LOGICAL=self.external,
            OPS=self.ops,
            BOOTSTRAP=self.bootstrap,
            RUN=self.run,
            D=self.docs,
            ROOT=self.base / "repo",
        )
        self.bind.start()
        self.source = self.base / "source"
        self.source.write_bytes(b"original immutable fixture\n")
        self.digest = hashlib.sha256(self.source.read_bytes()).hexdigest()
        self.dest = self.base / "copy"

    def tearDown(self):
        self.bind.stop()
        self.temp.cleanup()

    def prepare(self, payloads=(b"old reused", b"old missing", b"old third")):
        info = make_package(h, self.external, payloads=payloads)
        self.bootstrap.update(
            {
                k: info["latest"][k]
                for k in ("head", "tree", "manifest_sha", "bundle_sha")
            }
        )
        with (
            patch.object(h, "verify_remote"),
            patch.object(h, "git", return_value=""),
            patch.object(h, "independent_capacity"),
        ):
            h.prepare()
        return info

    def test_independent_regular_copy(self):
        before = h.stamp(self.source)
        row = h.copy_verified(self.source, self.dest, self.digest)
        self.assertEqual(h.stamp(self.source), before)
        self.assertEqual(self.dest.read_bytes(), self.source.read_bytes())
        self.assertEqual(self.dest.stat().st_nlink, 1)
        self.assertNotEqual(self.dest.stat().st_ino, self.source.stat().st_ino)
        self.assertFalse(self.dest.is_symlink())
        self.assertTrue(row["independent_regular_copy"])

    def test_wrong_sha_preserves_original_and_partial(self):
        with self.assertRaisesRegex(RuntimeError, "SHA differs"):
            h.copy_verified(self.source, self.dest, "0" * 64)
        self.assertEqual(self.source.read_bytes(), b"original immutable fixture\n")
        self.assertFalse(self.dest.exists())
        self.assertTrue(self.dest.with_name("copy.partial").exists())

    def test_source_change_during_copy_rejected(self):
        with patch.object(
            h.os, "fsync", side_effect=lambda _: self.source.write_bytes(b"changed")
        ):
            with self.assertRaisesRegex(RuntimeError, "source changed during copy"):
                h.copy_verified(self.source, self.dest, self.digest)
        self.assertFalse(self.dest.exists())

    def test_symlink_and_path_traversal_rejected(self):
        link = self.base / "link"
        link.symlink_to(self.source)
        with self.assertRaisesRegex(RuntimeError, "symlink"):
            h.copy_verified(link, self.dest, self.digest)
        for p in ("../escape", "/absolute", "", "a/../b", None):
            with self.subTest(path=p), self.assertRaises(RuntimeError):
                h.safe(p)

    def test_prepare_R10_arbitrary_count_and_full_HOT_hash(self):
        info = self.prepare()
        self.assertEqual(len(info["sizes"]), 3)
        state = h.load_state()
        self.assertEqual(state["last_external_stage"], "R10")
        self.assertEqual(state["bootstrap"]["head"], info["latest"]["head"])
        self.assertEqual(
            h.package(self.hot, full_cas=True)["publication_text"],
            info["publication_text"],
        )
        for d in info["sizes"]:
            self.assertNotEqual(
                (self.hot / "objects" / d).stat().st_ino,
                (self.external / "objects" / d).stat().st_ino,
            )

    def test_prepare_accepts_zero_CAS(self):
        self.prepare(payloads=())
        self.assertEqual(h.load_state()["external_cas_stats"], {})

    def test_prepare_rejects_unreviewed_R10_identity_before_copy(self):
        info = make_package(h, self.external)
        self.bootstrap.update(
            {
                k: info["latest"][k]
                for k in ("head", "tree", "manifest_sha", "bundle_sha")
            }
        )
        self.bootstrap["head"] = "f" * 40
        with self.assertRaisesRegex(RuntimeError, "reviewed bootstrap"):
            h.prepare()
        self.assertFalse(self.hot.exists())
        self.assertFalse(self.ops.exists())

    def test_prepare_wrong_stage_and_existing_HOT_rejected(self):
        make_package(h, self.external, count=9)
        with self.assertRaisesRegex(RuntimeError, "published R01..R10"):
            h.prepare()
        self.assertFalse(self.hot.exists())
        self.hot.mkdir()
        (self.hot / "keep").write_text("kept")
        with self.assertRaisesRegex(RuntimeError, "already exists"):
            h.prepare()
        self.assertEqual((self.hot / "keep").read_text(), "kept")

    def test_external_alias_and_same_device_rejected(self):
        self.external.mkdir()
        alias = self.base / "alias"
        alias.symlink_to(self.external, target_is_directory=True)
        with patch.object(h, "LOGICAL", alias):
            with self.assertRaisesRegex(RuntimeError, "alias"):
                h.external_identity()
        with self.assertRaisesRegex(RuntimeError, "independent root device"):
            h.independent_capacity(0)

    def test_package_corrupt_authority_and_CAS_rejected(self):
        info = self.prepare()
        p = self.hot / info["latest"]["manifest"]
        old = p.read_bytes()
        p.write_bytes(old + b" ")
        with self.assertRaisesRegex(RuntimeError, "authority SHA"):
            h.package(self.hot)
        p.write_bytes(old)
        d = next(iter(info["sizes"]))
        (self.hot / "objects" / d).write_bytes(b"X" * info["sizes"][d])
        with self.assertRaisesRegex(RuntimeError, "CAS identity"):
            h.package(self.hot, full_cas=True)

    def test_wrong_base_rejected_even_with_rehashed_manifest(self):
        info = make_package(h, self.external)
        rows = info["rows"]
        p = self.external / rows[0]["manifest"]
        m = json.loads(p.read_text())
        m["base"] = "0" * 40
        h.write_json(p, m)
        rows[0]["manifest_sha"] = h.stable_sha(p)[0]
        (self.external / "PUBLICATION156.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )
        with self.assertRaisesRegex(RuntimeError, "unexpected156 base"):
            h.package(self.external)

    def test_STATE_pins_source_and_bootstrap_ledger(self):
        self.prepare()
        p = self.ops / "STATE156.json"
        s = json.loads(p.read_text())
        h.write_json(p, dict(s, adapter_sha256="0" * 64))
        with self.assertRaisesRegex(RuntimeError, "source/state identity"):
            h.load_state()
        h.write_json(
            p,
            dict(
                s,
                bootstrap_publication_text=s["bootstrap_publication_text"].replace(
                    "R01", "R00"
                ),
            ),
        )
        with self.assertRaisesRegex(RuntimeError, "R10 source ledger"):
            h.load_state()

    def test_C01_through_C10_and_extra_files(self):
        self.assertEqual(
            [h.stage_predecessor(s) for s in h.CODING],
            ["R10"] + [f"C{i:02}" for i in range(1, 10)],
        )
        for bad in ("R10", "C00", "C11", "C1", None):
            with self.subTest(stage=bad), self.assertRaises(RuntimeError):
                h.stage_predecessor(bad)
        self.prepare()
        seen = []
        fake = SimpleNamespace(ROOT=h.ROOT, RUN=h.RUN, BASE=h.BASE, BR=h.BRANCH)
        fake.checkpoint = lambda s, n, extra=(): (
            seen.append((s, n, extra, fake.BACKUP)) or {"stage": s}
        )
        loader = SimpleNamespace(exec_module=lambda module: None)
        with (
            patch.object(h, "verify_remote"),
            patch.object(h, "mirror") as mirror,
            patch.object(
                h.importlib.util,
                "spec_from_file_location",
                return_value=SimpleNamespace(loader=loader),
            ),
            patch.object(h.importlib.util, "module_from_spec", return_value=fake),
        ):
            self.assertEqual(
                h.checkpoint("C01", "fixture", extra=("src/mcts/memory156.rs",)),
                {"stage": "C01"},
            )
        self.assertEqual(
            seen, [("C01", "fixture", ("src/mcts/memory156.rs",), self.hot)]
        )
        mirror.assert_called_once_with("C01")
        self.assertEqual((self.docs / "common156.py").read_bytes(), COMMON_BYTES)

    def test_publication_prefix_exact_one_complete_stage(self):
        old = json.dumps({"stage": "R10"}) + "\n"
        new = old + json.dumps({"stage": "C01"}) + "\n"
        h.publication_extension(old, new, "C01")
        for bad in (
            new.replace("R10", "R09"),
            old,
            new.rstrip(),
            new + json.dumps({"stage": "C02"}) + "\n",
        ):
            with self.subTest(text=bad), self.assertRaises(RuntimeError):
                h.publication_extension(old, bad, "C01")
        p = self.base / "pub"
        p.write_text("diverged\n")
        with self.assertRaisesRegex(RuntimeError, "publication changed"):
            h.replace_publication(p, old, new)
        self.assertEqual(p.read_text(), "diverged\n")

    def test_remote_checks_branch_head_tree_base_and_exact_ref(self):
        latest = dict(head="a" * 40, tree="b" * 40)
        replies = {
            ("branch", "--show-current"): h.BRANCH,
            ("rev-parse", "HEAD"): latest["head"],
            ("rev-parse", "HEAD^{tree}"): latest["tree"],
            ("merge-base", "--is-ancestor", h.BASE, latest["head"]): "",
            ("ls-remote", "origin", "refs/heads/" + h.BRANCH): latest["head"]
            + "\trefs/heads/"
            + h.BRANCH,
        }

        def fake(*args):
            return replies[args]

        with patch.object(h, "git", side_effect=fake):
            h.verify_remote(latest)
        for key in [
            ("branch", "--show-current"),
            ("rev-parse", "HEAD"),
            ("rev-parse", "HEAD^{tree}"),
            ("ls-remote", "origin", "refs/heads/" + h.BRANCH),
        ]:
            old = replies[key]
            replies[key] = "wrong"
            with (
                patch.object(h, "git", side_effect=fake),
                self.subTest(key=key),
                self.assertRaises(RuntimeError),
            ):
                h.verify_remote(latest)
            replies[key] = old

    def test_cleanup_only_exact_prior_delta(self):
        old = [dict(bundle="R10-old.bundle", head="a" * 40, bundle_sha="1" * 64)]
        for name in (
            "BASE-old.bundle",
            "C01-new.bundle",
            "unlisted.bundle",
            "../R10-old.bundle",
        ):
            with self.subTest(name=name), self.assertRaises(RuntimeError):
                h.cleanup_candidates(dict(bundle="C01-new.bundle", removed=[name]), old)
        self.assertEqual(
            h.cleanup_candidates(
                dict(bundle="C01-new.bundle", removed=["R10-old.bundle"]), old
            ),
            old,
        )

    def test_mirror_repairs_and_resumes_after_receipt_failure(self):
        info = self.prepare()
        inode = self.external.stat().st_ino
        previous = h.load_state()["external_publication_text"]
        missing = list(info["sizes"])[1]
        (self.external / "objects" / missing).unlink()
        (self.external / "unlisted.bundle").write_bytes(b"preserve")
        raw = b"new object"
        latest = write_stage(h, self.hot, 10, [raw], True)
        new = (self.hot / "PUBLICATION156.jsonl").read_text()
        old_bundle = self.external / info["latest"]["bundle"]
        original = h.replace_publication
        commits = []

        def final_commit(path, old, text):
            for d in h.package(self.hot)["sizes"]:
                self.assertTrue((self.external / "objects" / d).is_file())
            self.assertTrue((self.external / latest["manifest"]).is_file())
            self.assertTrue((self.external / latest["bundle"]).is_file())
            self.assertTrue(old_bundle.exists())
            commits.append(1)
            original(path, old, text)

        with (
            patch.object(h, "verify_remote"),
            patch.object(h, "git", return_value=""),
            patch.object(h, "replace_publication", side_effect=final_commit),
        ):
            with patch.object(
                h, "record_phase", side_effect=OSError("injected receipt failure")
            ):
                with self.assertRaisesRegex(OSError, "injected receipt"):
                    h.mirror("C01")
            self.assertEqual(h.load_state()["external_publication_text"], previous)
            self.assertEqual((self.external / "PUBLICATION156.jsonl").read_text(), new)
            h.mirror("C01")
        self.assertEqual(commits, [1])
        self.assertFalse(old_bundle.exists())
        self.assertEqual(self.external.stat().st_ino, inode)
        self.assertFalse(self.external.is_symlink())
        self.assertTrue((self.external / "unlisted.bundle").exists())
        self.assertTrue(
            (self.external / info["manifests"]["R10"]["base_bundle"]).exists()
        )
        r = json.loads(next(self.ops.glob("MIRROR-C01-*.json")).read_text())
        self.assertEqual(len(r["reused_existing_CAS_not_rehashed"]), 2)
        self.assertEqual(
            set(r["freshly_rehashed_existing_CAS"]),
            {missing, hashlib.sha256(raw).hexdigest()},
        )
        self.assertEqual(h.load_state()["last_external_stage"], "C01")


if __name__ == "__main__":
    unittest.main(verbosity=2)
