#!/usr/bin/env python3
"""Independent ext4 CAS for C09/C10 checkpoint I/O; external publication remains authoritative.

This storage adapter does not edit common155, restore155, scientific RUN, or the
logical external-backup symlink. There is deliberately no cleanup command.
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

ROOT = Path("/home/cosmosapjw/quantum/research/quartz_origin155_causal_memory_20261205")
D = ROOT / "docs/research/quartz_origin155_causal_memory_20261205"
RUN = ROOT.parent / "quartz_origin155_causal_memory_run_20261205"
HOT = ROOT.parent / "quartz_origin155_backup_hot_20261205"
OPS = HOT.with_name(HOT.name + "_operations")
EXTERNAL = Path("/mnt/extdrive/QuartzResearch/quartz_origin155_causal_memory_backups")
LOGICAL = Path(
    "/home/cosmosapjw/Dropbox/personal_projects/quartz_origin155_causal_memory_backups"
)
BRANCH = "research/quartz-origin155-causal-memory-20261205"
COMMON_SHA = "56c7eddd8e999c501dceb828653e1fcec2cefd4f01f42fc88917aa177445ab49"
C08 = dict(
    head="d77350996bea6a0a225db2e0a00abef35f8d09c6",
    tree="a9a6d415f2e871135db47cc43d5ca2885547e658",
    manifest_sha="7213fc5283635e7b14878ccbbe1918f6c8e005bac5a20419688348759b5bec94",
    bundle_sha="dc574e0bc694799fb5f456414fcd139fce27163de7a7b3488564b8d0f9a4b18f",
)
CHUNK = 1024 * 1024


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def progress(phase, **values):
    print(json.dumps(dict(event="HOT155", phase=phase, **values)), flush=True)


def safe(value):
    p = Path(value)
    need(
        isinstance(value, str)
        and p.parts
        and not p.is_absolute()
        and ".." not in p.parts
        and str(p) == value,
        "unsafe relative path: " + str(value),
    )
    return p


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
    pub = root / "PUBLICATION155.jsonl"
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
    sizes, manifests, authorities = {}, {}, {"PUBLICATION155.jsonl": pub_sha}
    for r in rows:
        need(re.fullmatch("[RC][0-9]{2}", r["stage"]) is not None, "bad stage")
        name = "MANIFEST-" + r["stage"] + ".json"
        need(r["manifest"] == name, "manifest filename mismatch")
        m = read_json_verified(root / name, r["manifest_sha"])
        for key in ("stage", "head", "tree", "bundle", "bundle_sha", "mathharness_sha"):
            need(m[key] == r[key], "publication field differs: " + key)
        need(
            r["remote"] == m["head"] and len(m["data"]) == r["data_files"],
            "publication remote/count mismatch",
        )
        need(
            m["base"] == "25db97642444e38c74facf7eca6fa0ad120a681f",
            "unexpected155 base",
        )
        need(
            m["data_meta_schema"] == "origin155_run_file_metadata/v1"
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
            sizes[digest] = size
        authorities[name] = r["manifest_sha"]
        need(
            set(m["restore_tools"]) == {"common155.py", "restore155.py"},
            "saved restore tool coverage differs",
        )
        for tool in m["restore_tools"].values():
            rel = str(safe(tool["path"]))
            need(
                authorities.get(rel, tool["sha256"]) == tool["sha256"],
                "saved tool identity conflict",
            )
            authorities[rel] = tool["sha256"]
        need(
            authorities.get("BASE155.json", m["base_info_sha256"])
            == m["base_info_sha256"],
            "base identity conflict",
        )
        authorities["BASE155.json"] = m["base_info_sha256"]
        manifests[r["stage"]] = m
    latest, m = rows[-1], manifests[rows[-1]["stage"]]
    base = read_json_verified(root / "BASE155.json", authorities["BASE155.json"])
    need(
        base["base"] == m["base"]
        and Path(base["path"]).name == m["base_bundle"]
        and base["sha256"] == m["base_bundle_sha256"],
        "base bundle binding mismatch",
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
                x for x in directories if x not in ("objects", "hot_operations155")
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
        git("rev-parse", "HEAD") == latest["head"],
        "live HEAD differs from published checkpoint",
    )
    need(
        git("ls-remote", "origin", "refs/heads/" + BRANCH).split()[0] == latest["head"],
        "remote HEAD mismatch",
    )


def record_phase(name, value, mirror=False):
    receipt = dict(
        schema="origin155_hot_storage_phase/v1",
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
            path, EXTERNAL / "hot_operations155" / path.name, digest, info["bytes"]
        )
    return path


def prepare():
    need(
        LOGICAL.is_symlink() and LOGICAL.resolve() == EXTERNAL.resolve(),
        "logical external alias changed",
    )
    need(
        not HOT.exists() and not HOT.is_symlink() and not OPS.exists(),
        "HOT/operations already exists; preserve and review",
    )
    source = package(EXTERNAL)
    latest = source["latest"]
    need(
        latest["stage"] == "C08" and all(latest[k] == v for k, v in C08.items()),
        "bootstrap is not exact published C08",
    )
    need(len(source["sizes"]) == 21572, "C08 historical union size differs")
    verify_remote(latest)
    need(
        HOT.parent.stat().st_dev != EXTERNAL.stat().st_dev,
        "HOT must be on the independent root device",
    )
    need(
        os.statvfs(HOT.parent).f_bavail * os.statvfs(HOT.parent).f_frsize
        > sum(source["sizes"].values()) + 5_000_000_000,
        "insufficient HOT capacity",
    )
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
    current = source["manifests"]["C08"]
    candidates = collections.defaultdict(list)
    for rel, digest in current["data"].items():
        candidates[digest].append(rel)
    external_names = {p.name for p in (EXTERNAL / "objects").iterdir()}
    need(
        set(source["sizes"]) <= external_names,
        "published C08 external object missing before bootstrap",
    )
    external_stats, seed_rows, rejected = {}, {}, []
    for index, (digest, size) in enumerate(source["sizes"].items(), 1):
        external_stats[digest] = stamp(EXTERNAL / "objects" / digest)
        need(external_stats[digest]["bytes"] == size, "external C08 CAS size differs")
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
    verified = package(HOT, full_cas=True)
    need(
        verified["publication_text"] == source["publication_text"],
        "HOT publication differs from C08",
    )
    state = dict(
        external_publication_text=source["publication_text"],
        external_publication_sha=source["publication_sha"],
        external_cas_stats=external_stats,
        last_external_stage="C08",
        c08_binding=C08,
        expected_common_sha256=COMMON_SHA,
        hot_path=str(HOT),
        external_path=str(EXTERNAL),
    )
    write_json(OPS / "STATE155.json", state)
    receipt = record_phase(
        "PREPARE",
        dict(
            status="verified_independent_HOT_C08",
            copied_metadata=copied_metadata,
            seeded_CAS=seed_rows,
            rejected_RUN_candidates=rejected,
            all_historical_CAS_fully_hashed_in_HOT=True,
            counts=dict(
                collections.Counter(x["source_kind"] for x in seed_rows.values())
            ),
            external_current_CAS_scope="C08 published full-byte verification plus unchanged current stat/size; current CAS seeded from verified RUN is not rehashed externally here.",
            logical_external_alias_changed=False,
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
    need(
        old.endswith("\n") and new.startswith(old),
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
    temp = path.with_name(path.name + ".hot155.partial")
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
    need(stage in ("C09", "C10"), "only C09/C10 supported")
    state = read_json_verified(OPS / "STATE155.json")
    hot = package(HOT, full_cas=True)
    latest = hot["latest"]
    need(latest["stage"] == stage, "HOT latest stage mismatch")
    previous, new = state["external_publication_text"], hot["publication_text"]
    publication_extension(previous, new, stage)
    external_pub = EXTERNAL / "PUBLICATION155.jsonl"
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
        if str(rel) == "PUBLICATION155.jsonl":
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
        if rel != "PUBLICATION155.jsonl":
            need(stable_sha(EXTERNAL / rel)[0] == digest, "external authority differs")
    git("bundle", "verify", str(EXTERNAL / latest["bundle"]))
    verify_remote(latest)
    for digest, verified_stamp in new_stats.items():
        need(
            stamp(EXTERNAL / "objects" / digest) == verified_stamp,
            "external CAS changed before publication",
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
            logical_external_alias_changed=False,
        ),
        mirror=True,
    )
    # Keep the prior ledger in STATE until its completion receipt is mirrored.
    # A failed receipt copy can then retry with previous STATE and actual==new.
    write_json(OPS / "STATE155.json", state)
    progress(
        "mirror_complete",
        stage=stage,
        copied=len(copied),
        reused_without_rehash=len(reused),
        receipt=str(receipt),
    )


def checkpoint(stage, note):
    need(stage in ("C09", "C10"), "only C09/C10 supported")
    state = read_json_verified(OPS / "STATE155.json")
    need(
        state["last_external_stage"] == ("C08" if stage == "C09" else "C09"),
        "prior external stage not mirrored",
    )
    need(
        (HOT / "PUBLICATION155.jsonl").read_text()
        == state["external_publication_text"],
        "unmirrored HOT stage; use mirror action",
    )
    need(
        stable_sha(D / "common155.py")[0] == COMMON_SHA,
        "frozen common155 source changed",
    )
    seeded = preseed_run()
    spec = importlib.util.spec_from_file_location(
        "_origin155_hot_common", D / "common155.py"
    )
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)
    common.BACKUP = HOT
    try:
        result = common.checkpoint(stage, note)
    finally:
        need(
            stable_sha(D / "common155.py")[0] == COMMON_SHA,
            "common source changed during checkpoint",
        )
    record_phase(
        "CHECKPOINT-" + stage,
        dict(
            status="unchanged_common_checkpoint_completed_in_HOT",
            publication=result,
            preseed=seeded,
            full_current_and_history_hashing_scope="unchanged common155 checkpoint on HOT",
        ),
    )
    mirror(stage)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("prepare", "checkpoint", "mirror"))
    ap.add_argument("stage", nargs="?")
    ap.add_argument("note", nargs="?")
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
            checkpoint(args.stage, args.note)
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
