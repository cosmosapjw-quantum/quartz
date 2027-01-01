"""Tiny independent storage-contract checks; no remote paths or Git commands."""

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
AUTHOR = HERE.parent / "storage_agent"


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


author_tests = module("hot155_author_tests", AUTHOR / "test_hot_backup155.py")
h = author_tests.h


class IndependentPackageChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="proof-hot155-")
        self.root = Path(self.temporary.name)
        (self.root / "objects").mkdir()
        self.payloads = [b"historical-only bytes", b"latest bytes"]
        self.digests = [hashlib.sha256(raw).hexdigest() for raw in self.payloads]
        for digest, raw in zip(self.digests, self.payloads):
            (self.root / "objects" / digest).write_bytes(raw)
        base = "25db97642444e38c74facf7eca6fa0ad120a681f"
        base_name = "BASE-" + base[:12] + ".bundle"
        self.put(base_name, b"tiny synthetic base, not a Git bundle")
        self.put(
            "BASE155.json",
            dict(
                base=base,
                path="/historical/location/" + base_name,
                sha256=self.digest(base_name),
                bytes=(self.root / base_name).stat().st_size,
            ),
        )
        rows = []
        for index, stage in enumerate(("C08", "C09")):
            head = str(index + 1) * 40
            tool_map = {}
            for name in ("common155.py", "restore155.py"):
                rel = "restore_tools/" + head[:12] + "/" + name
                self.put(rel, ("synthetic " + name).encode())
                tool_map[name] = dict(
                    path=rel,
                    sha256=self.digest(rel),
                    bytes=(self.root / rel).stat().st_size,
                )
            bundle = stage + "-" + head[:12] + ".bundle"
            self.put(bundle, ("synthetic " + stage + " bundle").encode())
            fields = dict(
                stage=stage,
                head=head,
                tree="a" * 40,
                bundle=bundle,
                bundle_sha=self.digest(bundle),
                mathharness_sha="b" * 64,
            )
            manifest_name = "MANIFEST-" + stage + ".json"
            self.put(
                manifest_name,
                dict(
                    **fields,
                    base=base,
                    base_info_sha256=self.digest("BASE155.json"),
                    base_bundle=base_name,
                    base_bundle_sha256=self.digest(base_name),
                    data={"data": self.digests[index]},
                    data_meta={"data": {"bytes": len(self.payloads[index])}},
                    data_meta_schema="origin155_run_file_metadata/v1",
                    restore_tools=tool_map,
                ),
            )
            rows.append(
                dict(
                    **fields,
                    remote=head,
                    manifest=manifest_name,
                    manifest_sha=self.digest(manifest_name),
                    data_files=1,
                )
            )
        (self.root / "PUBLICATION155.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows)
        )

    def tearDown(self):
        self.temporary.cleanup()

    def put(self, relative, value):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(
            value if isinstance(value, bytes) else (json.dumps(value) + "\n").encode()
        )

    def digest(self, relative):
        return hashlib.sha256((self.root / relative).read_bytes()).hexdigest()

    def test_actual_package_checks_historical_only_object(self):
        package = h.package(self.root, full_cas=True)
        self.assertEqual(set(package["sizes"]), set(self.digests))
        self.assertEqual(set(package["manifests"]), {"C08", "C09"})
        historical = self.root / "objects" / self.digests[0]
        historical.write_bytes(b"corruption in historical-only bytes")
        with self.assertRaisesRegex(RuntimeError, "CAS identity/independence mismatch"):
            h.package(self.root, full_cas=True)

    def test_late_readback_discovery_and_hardlink_rejection(self):
        self.assertNotIn(Path("READBACK-C09.json"), h.metadata_files(self.root))
        self.put("READBACK-C09.json", {"status": "synthetic late receipt"})
        self.assertIn(Path("READBACK-C09.json"), h.metadata_files(self.root))
        obj = self.root / "objects" / self.digests[1]
        alias = self.root / "live-source-alias"
        alias.hardlink_to(obj)
        with self.assertRaisesRegex(RuntimeError, "CAS identity/independence mismatch"):
            h.package(self.root, full_cas=True)


if __name__ == "__main__":
    suite = unittest.TestSuite(
        [
            unittest.defaultTestLoader.loadTestsFromModule(author_tests),
            unittest.defaultTestLoader.loadTestsFromTestCase(IndependentPackageChecks),
        ]
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(not result.wasSuccessful())
