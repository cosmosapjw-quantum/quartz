"""Resolve only explicitly migrated sources in frozen validators.

Both the live successor and the stored predecessor must match. No global
digest override, checkout substitution or release mutation is involved.
"""

from pathlib import Path
import hashlib
import json
from .dev_cost import digest

ROOT = Path(__file__).resolve().parents[2]
_REAL_ROOT = ROOT
SNAPSHOT = ROOT / "docs/research/quartz-alpha6-20270101/migration"
BASE = "07b28f51ad83d2cddcbd05e878081afaa2d90854"
MANIFEST = "cec99d9749674b87cbb074dfd16a15bb57690cc1ffc80a2e2ebfabc4bd815cab"
ALPHA2 = "35859fa7895a3326d1f317c526c9d13dbe9344cde55eae8cd5ac9d8c5862b72a"


def _check(path, expected):
    if (
        path.is_symlink()
        or not path.is_file()
        or path.resolve() != path
        or not path.is_relative_to(ROOT)
        or digest(path) != expected
    ):
        raise ValueError(f"source migration drift: {path}")


def _manifest():
    path = SNAPSHOT / "manifest.json"
    _check(path, MANIFEST)
    doc = json.loads(path.read_bytes())
    if doc["base"] != BASE:
        raise ValueError("wrong source generation")
    from .a7_sources import successor

    for name, row in doc["files"].items():
        row["current"] = successor(name, row["current"])

    return doc["files"]


def _historical(path, manifest):
    relative = path.relative_to(ROOT).as_posix()
    if relative not in manifest:
        if ROOT == _REAL_ROOT:
            from .a9_sources import alpha2_package_path

            return alpha2_package_path(relative, path)
        return path
    row = manifest[relative]
    original = SNAPSHOT / (relative + ".before")
    _check(path, row["current"])
    _check(original, row["original"])
    return original


def historical_path(path):
    """Return byte-identical pre-migration source for a historical assertion."""
    return _historical(path, _manifest())


def verify():
    table = _manifest()
    for relative in table:
        _historical(ROOT / relative, table)
    return table


def package_sources(members):
    """Build and compare alpha.2 through alpha.4 with the exact original core."""
    table = verify()
    from .a9_sources import alpha2_package_path

    paths = {
        name: (
            _historical(path, table)
            if path.relative_to(ROOT).as_posix() in table
            else alpha2_package_path(name, path)
        )
        for name, path in members.items()
    }
    hashes = {name: digest(path) for name, path in paths.items()}
    expected = json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(expected).hexdigest() != ALPHA2:
        raise ValueError("changed alpha.2 package source inventory")
    return paths


def binding(path):
    """Preserve the path spelling used in the predecessor's frozen inventory."""
    table = _manifest()
    from .a9_sources import ALPHA2_CACHE, alpha2_package_path

    if path.is_relative_to(SNAPSHOT):
        relative = path.relative_to(SNAPSHOT).as_posix().removesuffix(".before")
        current = ROOT / relative
        if relative not in table or path != _historical(current, table):
            raise ValueError("unrecognized historical source")
    elif ROOT == _REAL_ROOT and path.is_relative_to(ALPHA2_CACHE):
        relative = path.relative_to(ALPHA2_CACHE).as_posix()
        expected = alpha2_package_path(relative, ROOT / relative)
        if path != expected:
            raise ValueError("unrecognized historical source")
        path = expected
    else:
        relative = path.relative_to(ROOT).as_posix()
        path = _historical(path, table)
    return relative, digest(path)


if __name__ == "__main__":
    print(json.dumps(verify(), sort_keys=True))
