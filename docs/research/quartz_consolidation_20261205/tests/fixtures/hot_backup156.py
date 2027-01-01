#!/usr/bin/env python3
"""Independent HOT CAS for C01..C10 after published R10.

The external publication ledger remains authoritative. Frozen common156 is
imported without changing its bytes; only its in-memory BACKUP target changes.
Final external C10 full restore is required before the separate cleanup command.
"""

import argparse
import collections
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import time

ROOT = Path(
    "/home/cosmosapjw/quantum/research/quartz_origin156_amortized_memory_20261205"
)
D = ROOT / "docs/research/quartz_origin156_amortized_memory_20261205"
RUN = ROOT.parent / "quartz_origin156_amortized_memory_run_20261205"
HOT = ROOT.parent / "quartz_origin156_backup_hot_20261205"
OPS = HOT.with_name(HOT.name + "_operations")
EXTERNAL = Path(
    "/mnt/extdrive/QuartzResearch/quartz_origin156_amortized_memory_backups"
)
LOGICAL = EXTERNAL
BASE = "33dab1ff1a06b162fdb64c5401159fb22ff58026"
BRANCH = "research/quartz-origin156-amortized-memory-20261205"
COMMON_SHA = "0ee03cadfc579b39fd24d5860bf1f8f155d9d018ec0e4a4b712c98a02e8cf42e"
ORDER = tuple(
    f"{prefix}{number:02}" for prefix in ("R", "C") for number in range(1, 11)
)
CODING = ORDER[10:]
BOOTSTRAP_STAGE = "R10"
BOOTSTRAP = dict(
    head="659a318b581b3edecd1cf5b333f833a650a7ab98",
    tree="69cf916b415e8cb5b4ea9b47fb4baa7edf8394d2",
    manifest_sha="f045ef1bc6741932380d551943a0021823fcb615589c514953ad97c16bf6c03f",
    bundle_sha="3309cfb7a415b31db4251e47b22dcfbd4b5eb99b807cb6d9aaa494f44f1084a2",
)
SOURCE_SCHEMA = "origin156_hot_storage_state/v1"
CHUNK = 1024 * 1024


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def progress(phase, **values):
    print(json.dumps(dict(event="HOT156", phase=phase, **values)), flush=True)


def safe(value):
    need(isinstance(value, str), "relative path must be a string")
    p = Path(value)
    need(
        p.parts and not p.is_absolute() and ".." not in p.parts and str(p) == value,
        "unsafe relative path: " + str(value),
    )
    return p


def external_identity():
    need(
        LOGICAL == EXTERNAL, "external alias is forbidden; LOGICAL must equal EXTERNAL"
    )
    need(
        EXTERNAL.is_dir()
        and not EXTERNAL.is_symlink()
        and EXTERNAL.resolve() == EXTERNAL,
        "external backup must be its exact real directory, not a symlink",
    )
    s = EXTERNAL.stat()
    return dict(path=str(EXTERNAL), device=s.st_dev, inode=s.st_ino)


def independent_capacity(required_bytes):
    need(
        HOT.parent.stat().st_dev != EXTERNAL.stat().st_dev,
        "HOT must be on the independent root device",
    )
    available = os.statvfs(HOT.parent)
    need(
        available.f_bavail * available.f_frsize > required_bytes + 5_000_000_000,
        "insufficient HOT capacity",
    )


def stage_predecessor(stage):
    need(stage in CODING, "only C01..C10 supported")
    return ORDER[ORDER.index(stage) - 1]


def stamp(path, allow_link=False):
    path = Path(path)
    ls = path.lstat()
    link = os.readlink(path) if stat.S_ISLNK(ls.st_mode) else None
    need(link is None or allow_link, "source symlink is not permitted: " + str(path))
    # A regular lstat already is the complete file stat. Only a permitted
    # source symlink needs a separate referent stat (avoid duplicate FUSE I/O).
    s = path.stat() if link is not None else ls
    need(stat.S_ISREG(s.st_mode), "not a regular file: " + str(path))
    return dict(
        device=s.st_dev,
        inode=s.st_ino,
        bytes=s.st_size,
        mode=s.st_mode,
        mtime_ns=s.st_mtime_ns,
        ctime_ns=s.st_ctime_ns,
        nlink=s.st_nlink,
        link=link,
        link_inode=ls.st_ino,
        link_mtime_ns=ls.st_mtime_ns,
        link_ctime_ns=ls.st_ctime_ns,
    )


def stable_sha(path, allow_link=False):
    before = stamp(path, allow_link)
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        opened = os.fstat(f.fileno())
        need(
            (opened.st_dev, opened.st_ino) == (before["device"], before["inode"]),
            "opened source differs",
        )
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    need(
        stamp(path, allow_link) == before, "source changed while hashing: " + str(path)
    )
    return h.hexdigest(), before


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".partial")
    with temp.open("w") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def copy_verified(source, destination, digest, expected_bytes=None, allow_link=False):
    """New regular file, no hardlink, source stat stable, independent readback SHA."""
    before = stamp(source, allow_link)
    if expected_bytes is not None:
        need(before["bytes"] == expected_bytes, "source size differs from manifest")
    need(
        not destination.exists() and not destination.is_symlink(),
        "copy target already exists",
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".partial")
    h = hashlib.sha256()
    with Path(source).open("rb") as src, temporary.open("xb") as dst:
        opened = os.fstat(src.fileno())
        need(
            (opened.st_dev, opened.st_ino) == (before["device"], before["inode"]),
            "opened copy source differs",
        )
        for block in iter(lambda: src.read(CHUNK), b""):
            h.update(block)
            dst.write(block)
        dst.flush()
        os.fsync(dst.fileno())
    need(stamp(source, allow_link) == before, "source changed during copy")
    need(h.hexdigest() == digest, "source SHA differs from expected digest")
    copied, copied_stamp = stable_sha(temporary)
    need(
        copied == digest and copied_stamp["bytes"] == before["bytes"],
        "copied SHA/size mismatch",
    )
    need(
        copied_stamp["nlink"] == 1
        and (copied_stamp["device"], copied_stamp["inode"])
        != (before["device"], before["inode"]),
        "copy is not independent",
    )
    os.replace(temporary, destination)
    return dict(
        sha256=digest,
        bytes=before["bytes"],
        source=str(source),
        source_stat=before,
        destination_stat=stamp(destination),
        independent_regular_copy=True,
    )


def read_json_verified(path, expected=None):
    digest, before = stable_sha(path)
    need(
        expected is None or digest == expected,
        "JSON authority SHA mismatch: " + str(path),
    )
    result = json.loads(path.read_text())
    need(stamp(path) == before, "JSON changed while reading")
    return result


def package(root, full_cas=False):
    pub = root / "PUBLICATION156.jsonl"
    pub_sha, pub_stamp = stable_sha(pub)
    text = pub.read_text()
    need(
        stamp(pub) == pub_stamp and text.endswith("\n"),
        "publication changed or has incomplete final line",
    )
    rows = [json.loads(s) for s in text.splitlines() if s]
    need(
        rows and len({r["stage"] for r in rows}) == len(rows),
        "duplicate/empty publication history",
    )
    need(
        len(rows) <= len(ORDER)
        and [r["stage"] for r in rows] == list(ORDER[: len(rows)]),
        "publication must be the exact R01..R10,C01..C10 prefix",
    )
    sizes, manifests, authorities = {}, {}, {"PUBLICATION156.jsonl": pub_sha}
    for r in rows:
        need(re.fullmatch("[RC][0-9]{2}", r["stage"]) is not None, "bad stage")
        for field in ("head", "tree", "remote"):
            need(
                isinstance(r[field], str)
                and re.fullmatch("[0-9a-f]{40}", r[field]) is not None,
                "bad publication identity: " + field,
            )
        name = "MANIFEST-" + r["stage"] + ".json"
        need(r["manifest"] == name, "manifest filename mismatch")
        m = read_json_verified(root / name, r["manifest_sha"])
        for key in ("stage", "head", "tree", "bundle", "bundle_sha", "mathharness_sha"):
            need(m[key] == r[key], "publication field differs: " + key)
        need(
            r["remote"] == m["head"] and len(m["data"]) == r["data_files"],
            "publication remote/count mismatch",
        )
        need(m["base"] == BASE, "unexpected156 base")
        need(
            m["data_meta_schema"] == "origin156_run_file_metadata/v1"
            and set(m["data"]) == set(m["data_meta"]),
            "missing restore metadata",
        )
        for rel, digest in m["data"].items():
            safe(rel)
            need(re.fullmatch("[0-9a-f]{64}", digest) is not None, "bad CAS digest")
            size = m["data_meta"][rel]["bytes"]
            need(
                type(size) is int and size >= 0 and sizes.get(digest, size) == size,
                "CAS size conflict",
            )
            mode = m["data_meta"][rel]["mode"]
            need(
                type(mode) is int
                and 0 <= mode <= 0o7777
                and m["data_meta"][rel]["restore_type"]
                == "regular_file_from_verified_bytes",
                "invalid restore mode/type",
            )
            sizes[digest] = size
        need(
            r["cas_unique_objects_verified"] == len(sizes)
            and r["cas_verification_scope"]
            == "current and all historical publication manifests; each unique digest fully hashed once in this checkpoint",
            "published full historical CAS verification scope/count mismatch",
        )
        authorities[name] = r["manifest_sha"]
        need(
            set(m["restore_tools"]) == {"common156.py", "restore156.py"},
            "saved restore tool coverage differs",
        )
        need(
            m["restore_tools"]["common156.py"]["sha256"] == COMMON_SHA,
            "saved common156 is not frozen source",
        )
        for tool in m["restore_tools"].values():
            rel = str(safe(tool["path"]))
            need(
                authorities.get(rel, tool["sha256"]) == tool["sha256"],
                "saved tool identity conflict",
            )
            authorities[rel] = tool["sha256"]
        need(
            authorities.get("BASE156.json", m["base_info_sha256"])
            == m["base_info_sha256"],
            "base identity conflict",
        )
        authorities["BASE156.json"] = m["base_info_sha256"]
        manifests[r["stage"]] = m
    latest, m = rows[-1], manifests[rows[-1]["stage"]]
    base = read_json_verified(root / "BASE156.json", authorities["BASE156.json"])
    need(
        base["base"] == m["base"]
        and Path(base["path"]).name == m["base_bundle"]
        and base["sha256"] == m["base_bundle_sha256"],
        "base bundle binding mismatch",
    )
    for historical in manifests.values():
        need(
            historical["base_bundle"] == m["base_bundle"]
            and historical["base_bundle_sha256"] == m["base_bundle_sha256"],
            "historical base bundle binding differs",
        )
    authorities[m["base_bundle"]] = base["sha256"]
    authorities[latest["bundle"]] = latest["bundle_sha"]
    for rel, digest in authorities.items():
        need(
            stable_sha(root / safe(rel))[0] == digest,
            "metadata/helper/bundle SHA mismatch: " + rel,
        )
    if full_cas:
        for index, (digest, size) in enumerate(sizes.items(), 1):
            actual, info = stable_sha(root / "objects" / digest)
            need(
                actual == digest and info["bytes"] == size and info["nlink"] == 1,
                "HOT CAS identity/independence mismatch",
            )
            if index % 5000 == 0:
                progress("hot_full_CAS", files=index)
    need(
        stable_sha(pub)[0] == pub_sha, "publication changed during package verification"
    )
    return dict(
        publication_text=text,
        publication_sha=pub_sha,
        rows=rows,
        latest=latest,
        manifests=manifests,
        sizes=sizes,
        authorities=authorities,
    )


def metadata_files(root):
    result = []
    for base, directories, files in os.walk(root, followlinks=False):
        if Path(base) == root:
            directories[:] = [
                x for x in directories if x not in ("objects", "hot_operations156")
            ]
        for name in directories:
            need(
                not (Path(base) / name).is_symlink(),
                "metadata directory symlink rejected",
            )
        for name in files:
            path = Path(base) / name
            stamp(path)
            need(
                not name.endswith(".partial"),
                "unfinished metadata file retained: " + str(path),
            )
            result.append(path.relative_to(root))
    return sorted(result)


def git(*args):
    cp = subprocess.run(
        ["git", *args], cwd=ROOT, text=True, capture_output=True, timeout=180
    )
    need(
        cp.returncode == 0,
        "Git verification failed: " + repr(args) + " " + cp.stderr[-1500:],
    )
    return cp.stdout.strip()


def verify_remote(latest):
    need(
        git("branch", "--show-current") == BRANCH, "live branch differs from156 branch"
    )
    need(
        git("rev-parse", "HEAD") == latest["head"],
        "live HEAD differs from published checkpoint",
    )
    need(
        git("rev-parse", "HEAD^{tree}") == latest["tree"],
        "live tree differs from published checkpoint",
    )
    git("merge-base", "--is-ancestor", BASE, latest["head"])
    remote = git("ls-remote", "origin", "refs/heads/" + BRANCH).splitlines()
    need(
        len(remote) == 1
        and remote[0].split() == [latest["head"], "refs/heads/" + BRANCH],
        "remote HEAD/ref mismatch",
    )


def load_state():
    state = read_json_verified(OPS / "STATE156.json")
    need(
        state["schema"] == SOURCE_SCHEMA
        and state["base"] == BASE
        and state["expected_common_sha256"] == COMMON_SHA
        and state["adapter_sha256"] == stable_sha(Path(__file__))[0],
        "HOT source/state identity mismatch",
    )
    need(
        state["hot_path"] == str(HOT)
        and state["external_path"] == str(EXTERNAL)
        and state["external_directory_identity"] == external_identity(),
        "HOT/external directory identity mismatch",
    )
    bootstrap = state["bootstrap"]
    need(
        bootstrap["stage"] == BOOTSTRAP_STAGE
        and all(bootstrap[key] == value for key, value in BOOTSTRAP.items())
        and hashlib.sha256(state["bootstrap_publication_text"].encode()).hexdigest()
        == bootstrap["publication_sha256"]
        and state["external_publication_text"].startswith(
            state["bootstrap_publication_text"]
        ),
        "R10 source ledger binding mismatch",
    )
    need(
        hashlib.sha256(state["external_publication_text"].encode()).hexdigest()
        == state["external_publication_sha"],
        "STATE publication SHA mismatch",
    )
    rows = [
        json.loads(line)
        for line in state["external_publication_text"].splitlines()
        if line
    ]
    need(
        rows
        and [r["stage"] for r in rows] == list(ORDER[: len(rows)])
        and rows[-1]["stage"] == state["last_external_stage"],
        "STATE publication order mismatch",
    )
    r10 = rows[9]
    need(
        all(
            r10[key] == bootstrap[key]
            for key in ("stage", "head", "tree", "manifest_sha", "bundle_sha")
        ),
        "R10 bootstrap identities differ from source ledger",
    )
    return state


def record_phase(name, value, mirror=False):
    receipt = dict(
        schema="origin156_hot_storage_phase/v1",
        phase=name,
        unix_ns=time.time_ns(),
        source_sha256=stable_sha(Path(__file__))[0],
        **value,
    )
    path = OPS / (name + "-" + str(receipt["unix_ns"]) + ".json")
    write_json(path, receipt)
    if mirror:
        digest, info = stable_sha(path)
        copy_verified(
            path, EXTERNAL / "hot_operations156" / path.name, digest, info["bytes"]
        )
    return path


def prepare():
    directory_identity = external_identity()
    need(
        stable_sha(D / "common156.py")[0] == COMMON_SHA,
        "frozen common156 source changed",
    )
    need(
        not HOT.exists()
        and not HOT.is_symlink()
        and not OPS.exists()
        and not OPS.is_symlink(),
        "HOT/operations already exists; preserve and review",
    )
    source = package(EXTERNAL)
    latest = source["latest"]
    need(
        latest["stage"] == BOOTSTRAP_STAGE and len(source["rows"]) == 10,
        "bootstrap requires exactly published R01..R10",
    )
    need(
        all(latest[key] == value for key, value in BOOTSTRAP.items()),
        "published R10 identity differs from reviewed bootstrap",
    )
    verify_remote(latest)
    git("bundle", "verify", str(EXTERNAL / latest["bundle"]))
    git(
        "bundle",
        "verify",
        str(EXTERNAL / source["manifests"][BOOTSTRAP_STAGE]["base_bundle"]),
    )
    independent_capacity(sum(source["sizes"].values()))
    HOT.mkdir()
    OPS.mkdir()
    (HOT / "objects").mkdir()
    # Metadata snapshot is copied as bytes; no absolute provenance paths are rewritten.
    copied_metadata = {}
    for rel in metadata_files(EXTERNAL):
        digest, info = stable_sha(EXTERNAL / rel)
        copied_metadata[str(rel)] = copy_verified(
            EXTERNAL / rel, HOT / rel, digest, info["bytes"]
        )
    current = source["manifests"][BOOTSTRAP_STAGE]
    candidates = collections.defaultdict(list)
    for rel, digest in current["data"].items():
        candidates[digest].append(rel)
    external_names = {p.name for p in (EXTERNAL / "objects").iterdir()}
    need(
        set(source["sizes"]) <= external_names,
        "published R10 external object missing before bootstrap",
    )
    external_stats, seed_rows, rejected = {}, {}, []
    for index, (digest, size) in enumerate(source["sizes"].items(), 1):
        external_stats[digest] = stamp(EXTERNAL / "objects" / digest)
        need(external_stats[digest]["bytes"] == size, "external R10 CAS size differs")
        selected = None
        for rel in candidates.get(digest, []):
            path = RUN / safe(rel)
            if not path.is_file():
                continue
            observed, info = stable_sha(path, allow_link=True)
            if observed == digest and info["bytes"] == size:
                selected = path
                break
            rejected.append(
                dict(
                    path=str(path),
                    expected_sha256=digest,
                    observed_sha256=observed,
                    bytes=info["bytes"],
                )
            )
        selected = selected or EXTERNAL / "objects" / digest
        row = copy_verified(
            selected,
            HOT / "objects" / digest,
            digest,
            size,
            allow_link=selected.is_relative_to(RUN),
        )
        row["source_kind"] = (
            "current_RUN_verified"
            if selected.is_relative_to(RUN)
            else "external_CAS_verified"
        )
        row["history_only"] = digest not in candidates
        seed_rows[digest] = row
        if index % 2000 == 0:
            progress("seed", files=index, total=len(source["sizes"]))
    need(
        package(EXTERNAL)["publication_text"] == source["publication_text"],
        "external publication changed during bootstrap",
    )
    need(
        external_identity() == directory_identity,
        "external directory changed during bootstrap",
    )
    for digest, expected in external_stats.items():
        need(
            stamp(EXTERNAL / "objects" / digest) == expected,
            "external CAS changed during bootstrap",
        )
    verify_remote(latest)
    verified = package(HOT, full_cas=True)
    need(
        verified["publication_text"] == source["publication_text"],
        "HOT publication differs from R10",
    )
    bootstrap = {
        key: latest[key]
        for key in ("stage", "head", "tree", "manifest_sha", "bundle_sha")
    }
    bootstrap["publication_sha256"] = source["publication_sha"]
    state = dict(
        schema=SOURCE_SCHEMA,
        base=BASE,
        adapter_sha256=stable_sha(Path(__file__))[0],
        external_directory_identity=directory_identity,
        external_publication_text=source["publication_text"],
        external_publication_sha=source["publication_sha"],
        bootstrap_publication_text=source["publication_text"],
        bootstrap=bootstrap,
        external_cas_stats=external_stats,
        last_external_stage=BOOTSTRAP_STAGE,
        expected_common_sha256=COMMON_SHA,
        hot_path=str(HOT),
        external_path=str(EXTERNAL),
    )
    write_json(OPS / "STATE156.json", state)
    receipt = record_phase(
        "PREPARE",
        dict(
            status="verified_independent_HOT_R10",
            source_publication=bootstrap,
            copied_metadata=copied_metadata,
            seeded_CAS=seed_rows,
            rejected_RUN_candidates=rejected,
            all_historical_CAS_fully_hashed_in_HOT=True,
            counts=dict(
                collections.Counter(x["source_kind"] for x in seed_rows.values())
            ),
            external_current_CAS_scope="R10 published full-byte verification plus unchanged current stat/size; current CAS seeded from verified RUN is not rehashed externally here.",
            external_alias_used=False,
        ),
        mirror=True,
    )
    progress("prepared", receipt=str(receipt), files=len(seed_rows))


def preseed_run():
    """Prevent the frozen common helper's inherited-object hardlink branch."""
    present = {p.name for p in (HOT / "objects").iterdir()}
    seen, copied = set(), []
    for p in RUN.rglob("*"):
        if (
            not p.is_file()
            or any(x in p.parts for x in ("target", "__pycache__", ".git"))
            or p.suffix == ".partial"
        ):
            continue
        digest, info = stable_sha(p, allow_link=True)
        if digest in seen:
            continue
        seen.add(digest)
        if digest not in present:
            copy_verified(
                p, HOT / "objects" / digest, digest, info["bytes"], allow_link=True
            )
            present.add(digest)
            copied.append(digest)
    return dict(unique_RUN_digests=len(seen), new_independent_CAS=copied)


def publication_extension(old, new, stage):
    stage_predecessor(stage)
    need(
        old.endswith("\n") and new.endswith("\n") and new.startswith(old),
        "external publication prefix mismatch",
    )
    extra = [json.loads(s) for s in new[len(old) :].splitlines() if s]
    need(
        len(extra) == 1 and extra[0]["stage"] == stage,
        "expected exactly one new stage publication",
    )


def replace_publication(path, previous, new):
    need(
        path.read_text() == previous,
        "external publication changed before final ledger commit",
    )
    temp = path.with_name(path.name + ".hot156.partial")
    with temp.open("x") as f:
        f.write(new)
        f.flush()
        os.fsync(f.fileno())
    need(
        path.read_text() == previous,
        "external publication changed during ledger preparation",
    )
    os.replace(temp, path)
    need(path.read_text() == new, "external publication readback differs")


def cleanup_candidates(latest, old_rows):
    """Only exact ledger-listed older delta bundles may be considered."""
    result = []
    for name in latest.get("removed", []):
        need(
            len(safe(name).parts) == 1
            and name.endswith(".bundle")
            and not name.startswith("BASE-")
            and name != latest["bundle"],
            "unscoped bundle deletion rejected",
        )
        matching = [r for r in old_rows if r["bundle"] == name]
        need(len(matching) == 1, "superseded bundle absent from exact old ledger")
        result.append(matching[0])
    return result


def mirror(stage):
    previous_stage = stage_predecessor(stage)
    state = load_state()
    need(
        state["last_external_stage"] == previous_stage,
        "prior external stage not mirrored",
    )
    hot = package(HOT, full_cas=True)
    latest = hot["latest"]
    need(latest["stage"] == stage, "HOT latest stage mismatch")
    previous, new = state["external_publication_text"], hot["publication_text"]
    publication_extension(previous, new, stage)
    external_pub = EXTERNAL / "PUBLICATION156.jsonl"
    actual = external_pub.read_text()
    need(
        actual in (previous, new),
        "external publication diverged; no mutation performed",
    )
    verify_remote(latest)
    git("bundle", "verify", str(HOT / latest["bundle"]))
    old_rows = [json.loads(s) for s in previous.splitlines() if s]
    cleanup = cleanup_candidates(latest, old_rows)
    copied, reused, rehashed, new_stats = [], [], [], {}
    external_names = {p.name for p in (EXTERNAL / "objects").iterdir()}
    for digest, size in hot["sizes"].items():
        target = EXTERNAL / "objects" / digest
        if digest not in external_names:
            copy = copy_verified(HOT / "objects" / digest, target, digest, size)
            new_stats[digest] = copy["destination_stat"]
            copied.append(digest)
        else:
            current = stamp(target)
            prior = state["external_cas_stats"].get(digest)
            need(current["bytes"] == size, "existing external CAS size mismatch")
            if prior == current:
                reused.append(digest)
                new_stats[digest] = current
            else:
                observed, verified_stat = stable_sha(target)
                need(
                    observed == digest and verified_stat["bytes"] == size,
                    "changed/unindexed external CAS SHA mismatch",
                )
                new_stats[digest] = verified_stat
                rehashed.append(digest)
    metadata = {}
    for rel in metadata_files(HOT):
        if str(rel) == "PUBLICATION156.jsonl":
            continue
        digest, info = stable_sha(HOT / rel)
        target = EXTERNAL / rel
        if target.exists() or target.is_symlink():
            need(
                stable_sha(target)[0] == digest
                and target.stat().st_size == info["bytes"],
                "existing metadata differs: " + str(rel),
            )
        else:
            copy_verified(HOT / rel, target, digest, info["bytes"])
        metadata[str(rel)] = dict(sha256=digest, bytes=info["bytes"])
    # New byte material, manifest/base and remote commit are verified before PUB.
    for rel, digest in hot["authorities"].items():
        if rel != "PUBLICATION156.jsonl":
            need(stable_sha(EXTERNAL / rel)[0] == digest, "external authority differs")
    git("bundle", "verify", str(EXTERNAL / latest["bundle"]))
    verify_remote(latest)
    for digest, verified_stamp in new_stats.items():
        need(
            stamp(EXTERNAL / "objects" / digest) == verified_stamp,
            "external CAS changed before publication",
        )
    need(
        external_identity() == state["external_directory_identity"],
        "external directory changed before publication",
    )
    if actual == previous:
        replace_publication(external_pub, previous, new)
    else:
        need(external_pub.read_text() == new, "already-published ledger changed")
    removed = []
    for old in cleanup:
        name = old["bundle"]
        git("merge-base", "--is-ancestor", old["head"], latest["head"])
        path = EXTERNAL / name
        if path.exists() or path.is_symlink():
            need(
                stable_sha(path)[0] == old["bundle_sha"],
                "superseded external bundle SHA differs",
            )
            path.unlink()
            removed.append(name)
    need(
        package(EXTERNAL)["publication_text"] == new,
        "external publication/metadata verification failed",
    )
    state.update(
        external_publication_text=new,
        external_publication_sha=hashlib.sha256(new.encode()).hexdigest(),
        external_cas_stats=new_stats,
        last_external_stage=stage,
    )
    receipt = record_phase(
        "MIRROR-" + stage,
        dict(
            status="external_stage_published",
            head=latest["head"],
            copied_CAS=copied,
            freshly_rehashed_existing_CAS=rehashed,
            reused_existing_CAS_not_rehashed=reused,
            reused_scope="Previously published digest with unchanged size/stat identity; not a new full external byte verification.",
            nonobject_metadata=metadata,
            publication_sha256=state["external_publication_sha"],
            publication_committed_after_material_verification=True,
            removed_superseded_bundles=removed,
            final_external_C10_full_restore_still_required=True,
            external_alias_used=False,
        ),
        mirror=True,
    )
    # Keep the prior ledger in STATE until its completion receipt is mirrored.
    # A failed receipt copy can then retry with previous STATE and actual==new.
    write_json(OPS / "STATE156.json", state)
    progress(
        "mirror_complete",
        stage=stage,
        copied=len(copied),
        reused_without_rehash=len(reused),
        receipt=str(receipt),
    )


def checkpoint(stage, note, extra=()):
    previous_stage = stage_predecessor(stage)
    extra = tuple(extra)
    for name in extra:
        safe(name)
    state = load_state()
    need(
        state["last_external_stage"] == previous_stage,
        "prior external stage not mirrored",
    )
    need(
        (HOT / "PUBLICATION156.jsonl").read_text()
        == state["external_publication_text"],
        "unmirrored HOT stage; use mirror action",
    )
    need(
        (EXTERNAL / "PUBLICATION156.jsonl").read_text()
        == state["external_publication_text"],
        "external publication differs from STATE",
    )
    need(
        stable_sha(D / "common156.py")[0] == COMMON_SHA,
        "frozen common156 source changed",
    )
    prior_row = json.loads(state["external_publication_text"].splitlines()[-1])
    verify_remote(prior_row)
    seeded = preseed_run()
    spec = importlib.util.spec_from_file_location(
        "_origin156_hot_common", D / "common156.py"
    )
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)
    need(
        common.ROOT == ROOT
        and common.RUN == RUN
        and common.BASE == BASE
        and common.BR == BRANCH,
        "loaded common156 runtime paths/base/branch differ",
    )
    common.BACKUP = HOT
    try:
        result = common.checkpoint(stage, note, extra=extra)
    finally:
        need(
            stable_sha(D / "common156.py")[0] == COMMON_SHA,
            "common source changed during checkpoint",
        )
    record_phase(
        "CHECKPOINT-" + stage,
        dict(
            status="unchanged_common_checkpoint_completed_in_HOT",
            publication=result,
            preseed=seeded,
            full_current_and_history_hashing_scope="unchanged common156 checkpoint on HOT",
        ),
    )
    mirror(stage)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("prepare", "checkpoint", "mirror"))
    ap.add_argument("stage", nargs="?")
    ap.add_argument("note", nargs="?")
    ap.add_argument(
        "--extra",
        action="append",
        default=[],
        help="Extra relative file/pathspec passed to frozen common156 checkpoint",
    )
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    if not args.execute:
        ap.error(
            "requires explicit parent go and --execute; no remote execution was pre-authorized"
        )
    try:
        if args.action == "prepare":
            prepare()
        elif args.action == "checkpoint":
            need(args.stage and args.note, "checkpoint requires stage and note")
            checkpoint(args.stage, args.note, extra=args.extra)
        else:
            mirror(args.stage)
    except BaseException as error:
        if OPS.is_dir():
            record_phase(
                "FAILED-" + args.action,
                dict(error=repr(error), retained_partial_bytes=True),
            )
        raise


if __name__ == "__main__":
    main()
