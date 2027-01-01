"""V2-only real-Git model-import fixtures. No scientific/runtime query."""

from pathlib import Path
import importlib.util
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "retention_materializer_v2", HERE / "materialize_retention156_v2.py"
)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
RT = M.runtime_helper()


class ModelImportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.repo, self.data = self.base / "repo", self.base / "data"
        self.repo.mkdir()
        self.data.mkdir()
        self.git("init", "-q")
        self.frozen = M.DOCS + "/research156.py"
        self.put(self.repo, self.frozen, b"frozen original source\n")
        self.c10 = {
            "stage": "C10",
            "data_meta_schema": "origin156_run_file_metadata/v1",
            "data": {},
            "data_meta": {},
        }
        lanes = [f"lane{x:02}" for x in range(23)]
        self.deployment = {
            "selection": {
                "lanes": lanes,
                "seeds": list(M.SEEDS),
                "models": 46,
                "student_label": "M",
            },
            "entries": [],
        }
        self.names = []
        for lane in lanes:
            for seed in M.SEEDS:
                raw = f"{lane}/{seed}/original M model bytes".encode()
                data_name = f"learning156/models/{lane}/{seed}/M.bin"
                model_file = f"models/{lane}/{seed}/M.bin"
                self.put(self.data, data_name, raw)
                identity = {"sha256": M.sha(raw), "bytes": len(raw)}
                self.c10["data"][data_name] = identity["sha256"]
                self.c10["data_meta"][data_name] = {
                    "bytes": len(raw),
                    "mode": 0o644,
                    "restore_type": "regular_file_from_verified_bytes",
                }
                self.deployment["entries"].append(
                    {
                        "lane": lane,
                        "seed": seed,
                        "student_label": "M",
                        "model_file": model_file,
                        "model_identity": identity,
                        "source_identities": {
                            "model": {"path": "/historical/" + data_name, **identity}
                        },
                    }
                )
                self.names.append(M.DOCS + "/deployment156/" + model_file)
        self.deployment["model_payload_bytes"] = sum(
            e["model_identity"]["bytes"] for e in self.deployment["entries"]
        )
        self.manifest_name = M.DOCS + "/deployment156/MANIFEST156.json"
        self.put(self.repo, self.manifest_name, M.canonical(self.deployment))
        self.commit("original C10 without ignored deployment models")
        self.c10.update(
            head=self.git("rev-parse", "HEAD"),
            tree=self.git("rev-parse", "HEAD^{tree}"),
        )
        for entry, name in zip(self.deployment["entries"], self.names):
            raw = (
                self.data / f"learning156/models/{entry['lane']}/{entry['seed']}/M.bin"
            ).read_bytes()
            self.put(self.repo, name, raw)
        self.put(
            self.repo,
            "docs/research/consolidation156/new-helper.py",
            b"new maintenance source\n",
        )
        self.commit("exact46 model additions and independent maintenance helper")

    def tearDown(self):
        self.tmp.cleanup()

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.repo, text=True).strip()

    def commit(self, message):
        self.git("add", ".")
        self.git(
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-qm",
            message,
        )

    def put(self, root, name, raw, mode=0o644):
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(raw)
        p.chmod(mode)
        return p

    def validate(self, deployment=None):
        head = self.git("rev-parse", "HEAD")
        c = RT.Closure(self.repo, self.data)
        for name in [self.frozen, self.manifest_name, *self.names]:
            c.add("repo", name)
        M.validate_c10(
            RT, self.c10, self.repo, head, self.git("rev-parse", "HEAD^{tree}")
        )
        result = M.validate_deployment_model_import(
            RT, self.c10, c, head, deployment or self.deployment, c.rows()
        )
        c.git_bound(
            head
        )  # Original production gate, unchanged; actual blobs and tracked modes.
        c.unchanged()
        return result, c

    def test_exact46_additions_keep_original_git_bound_and_full_data_checks(self):
        proof, closure = self.validate()
        self.assertEqual(proof["added_models"], 46)
        self.assertEqual(proof["existing_frozen_dependencies_changed"], 0)
        self.assertEqual(len([x for x in closure.rows() if x["scope"] == "data"]), 46)
        self.assertEqual({r["repo_path"] for r in proof["models"]}, set(self.names))
        self.assertTrue(proof["source_C10_models_full_sha_size_mode_verified"])
        self.assertEqual(
            self.git("show", self.c10["head"] + ":" + self.frozen),
            "frozen original source",
        )

    def test_changed_existing_dependency_refused(self):
        (self.repo / self.frozen).write_bytes(b"changed source\n")
        self.commit("invalid frozen dependency edit")
        with self.assertRaisesRegex(RuntimeError, "changed frozen dependency"):
            self.validate()

    def test_unlisted_model_subtree_addition_refused(self):
        self.put(
            self.repo, M.DOCS + "/deployment156/models/extra/1565101/M.bin", b"unlisted"
        )
        self.commit("invalid extra model")
        with self.assertRaisesRegex(RuntimeError, "non-allowlisted addition"):
            self.validate()

    def test_same_length_C10_source_tampering_refused(self):
        first = next(iter(self.c10["data"]))
        p = self.data / first
        p.write_bytes(b"X" * p.stat().st_size)
        with self.assertRaisesRegex(RuntimeError, "SHA mismatch: data/"):
            self.validate()

    def test_altered_tracked_deployment_model_refused(self):
        p = self.repo / self.names[0]
        p.write_bytes(b"X" * p.stat().st_size)
        self.commit("invalid model bytes")
        with self.assertRaisesRegex(RuntimeError, "imported model bytes/mode differ"):
            self.validate()

    def test_missing46_manifest_entry_refused(self):
        incomplete = {**self.deployment, "entries": self.deployment["entries"][:-1]}
        with self.assertRaisesRegex(
            RuntimeError, "all46 deployment model imports required"
        ):
            self.validate(incomplete)

    def test_regular_mode_mismatch_even_without_git_executable_change_refused(self):
        (self.repo / self.names[0]).chmod(0o600)
        with self.assertRaisesRegex(RuntimeError, "imported model bytes/mode differ"):
            self.validate()

    def test_model_not_added_since_C10_refused(self):
        # A pre-existing tracked payload is not covered by this exact repair.
        self.c10["head"] = self.git("rev-parse", "HEAD")
        self.c10["tree"] = self.git("rev-parse", "HEAD^{tree}")
        with self.assertRaisesRegex(
            RuntimeError, "all46 models must be additions absent at C10"
        ):
            self.validate()


if __name__ == "__main__":
    unittest.main(verbosity=2)
