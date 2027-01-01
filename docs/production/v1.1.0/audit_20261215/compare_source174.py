#!/usr/bin/env python3
"""Compare the source tarball inside the public v1.0.1 release with `git archive` of the tagged commit (2026-12-15 audit).

usage: compare_source174.py RELEASE_SOURCE_TAR GIT_DIR COMMIT
Reads both archives in memory and compares every regular file by SHA-256 after stripping any leading directory
that one side adds. Reads only; writes one JSON next to this script.
"""

import hashlib
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

rel_tar, git_dir, commit = sys.argv[1:4]


def members(tf):
    out = {}
    for m in tf.getmembers():
        if m.isfile():
            out[m.name] = hashlib.sha256(tf.extractfile(m).read()).hexdigest()
    return out


with tarfile.open(rel_tar) as t:
    a = members(t)
g = subprocess.run(
    ["git", "-C", git_dir, "archive", "--format=tar", commit],
    check=True,
    capture_output=True,
).stdout
with tarfile.open(fileobj=io.BytesIO(g)) as t:
    b = members(t)


def strip(d):
    prefixes = {k.split("/", 1)[0] for k in d}
    if len(prefixes) == 1 and all("/" in k for k in d):
        return {k.split("/", 1)[1]: v for k, v in d.items()}
    return d


a, b = strip(a), strip(b)
only_a = sorted(set(a) - set(b))
only_b = sorted(set(b) - set(a))
diff = sorted(k for k in set(a) & set(b) if a[k] != b[k])
res = {
    "release_files": len(a),
    "git_archive_files": len(b),
    "only_in_release": only_a[:30],
    "only_in_git": only_b[:30],
    "n_only_in_release": len(only_a),
    "n_only_in_git": len(only_b),
    "content_differs": diff[:30],
    "n_content_differs": len(diff),
    "commit": commit,
}
Path(__file__).with_name("compare_source174.json").write_text(
    json.dumps(res, indent=1) + "\n"
)
print(json.dumps(res)[:1500])
