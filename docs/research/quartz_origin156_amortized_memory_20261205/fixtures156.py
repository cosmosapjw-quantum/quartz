"""Synthetic hashed packages. Never run their bundle bytes through Git."""

import hashlib, json
from pathlib import Path

COMMON_BYTES = (Path(__file__).resolve().parent.parent / "common156.py").read_bytes()


def digest(b):
    return hashlib.sha256(b).hexdigest()


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def write_stage(h, root, index, payloads, remove_old=False):
    stage = h.ORDER[index]
    pub = root / "PUBLICATION156.jsonl"
    rows = [json.loads(x) for x in pub.read_text().splitlines()] if pub.exists() else []
    assert len(rows) == index
    basefile = root / "BASE156.json"
    basebundle = root / ("BASE-" + h.BASE[:12] + ".bundle")
    if not basefile.exists():
        basebundle.write_bytes(b"synthetic base; never run Git\n")
        put(
            basefile,
            dict(
                base=h.BASE,
                path=str(basebundle),
                sha256=digest(basebundle.read_bytes()),
                bytes=basebundle.stat().st_size,
                source_ref="refs/heads/research/quartz-origin155-causal-memory-20261205",
            ),
        )
    base = json.loads(basefile.read_text())
    head = f"{index + 1:040x}"
    tree = f"{index + 101:040x}"
    bundle = root / f"{stage}-{head[:12]}.bundle"
    bundle.write_bytes(("synthetic " + stage).encode())
    data = {}
    meta = {}
    if payloads:
        raw = payloads[index % len(payloads)]
        key = digest(raw)
        (root / "objects" / key).write_bytes(raw)
        name = "payload-" + stage + ".dat"
        data[name] = key
        meta[name] = dict(
            bytes=len(raw),
            mode=0o640,
            source_type="regular_file",
            symlink_target=None,
            restore_type="regular_file_from_verified_bytes",
        )
    helpers = {}
    for name, raw in [
        ("common156.py", COMMON_BYTES),
        ("restore156.py", b"fixture restore\n"),
    ]:
        rel = "restore_tools/" + stage + "/" + name
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(raw)
        helpers[name] = dict(path=rel, sha256=digest(raw), bytes=len(raw))
    m = dict(
        stage=stage,
        head=head,
        tree=tree,
        base=h.BASE,
        bundle=bundle.name,
        bundle_sha=digest(bundle.read_bytes()),
        base_info_sha256=digest(basefile.read_bytes()),
        base_bundle=basebundle.name,
        base_bundle_sha256=base["sha256"],
        data=data,
        data_meta=meta,
        data_meta_schema="origin156_run_file_metadata/v1",
        restore_tools=helpers,
        mathharness_sha="7" * 64,
    )
    manifest = root / ("MANIFEST-" + stage + ".json")
    put(manifest, m)
    union = set(data.values())
    for r in rows:
        union.update(json.loads((root / r["manifest"]).read_text())["data"].values())
    removed = []
    if remove_old:
        for r in rows:
            p = root / r["bundle"]
            if p.exists():
                p.unlink()
                removed.append(p.name)
    r = {
        k: m[k]
        for k in ("stage", "head", "tree", "bundle", "bundle_sha", "mathharness_sha")
    }
    r.update(
        remote=head,
        manifest=manifest.name,
        manifest_sha=digest(manifest.read_bytes()),
        data_files=len(data),
        removed=removed,
        cas_unique_objects_verified=len(union),
        cas_verification_scope="current and all historical publication manifests; each unique digest fully hashed once in this checkpoint",
    )
    with pub.open("a") as f:
        f.write(json.dumps(r, sort_keys=True) + "\n")
    return r


def make_package(h, root, count=10, payloads=(b"history", b"current", b"third")):
    root.mkdir()
    (root / "objects").mkdir()
    for i in range(count):
        write_stage(h, root, i, payloads, True)
    return h.package(root)


def state_for(h, package, hot, external):
    text = package["publication_text"]
    initial = "".join(text.splitlines(keepends=True)[:10])
    r = package["rows"][9]
    bootstrap = {
        k: r[k] for k in ("stage", "head", "tree", "manifest_sha", "bundle_sha")
    }
    bootstrap["publication_sha256"] = digest(initial.encode())
    s = external.stat()
    return dict(
        schema=h.SOURCE_SCHEMA,
        base=h.BASE,
        adapter_sha256=h.stable_sha(Path(h.__file__))[0],
        expected_common_sha256=h.COMMON_SHA,
        bootstrap_publication_text=initial,
        bootstrap=bootstrap,
        external_directory_identity=dict(
            path=str(external), device=s.st_dev, inode=s.st_ino
        ),
        hot_path=str(hot),
        external_path=str(external),
        external_publication_text=text,
        external_publication_sha=package["publication_sha"],
        last_external_stage=package["latest"]["stage"],
        external_cas_stats={
            d: h.stamp(external / "objects" / d) for d in package["sizes"]
        },
    )
