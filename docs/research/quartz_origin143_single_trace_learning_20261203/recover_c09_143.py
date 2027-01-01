from checkpoint143 import *

st = D / "STAGES143.jsonl"
ledger = [json.loads(l) for l in st.read_text().splitlines()]
pub = BACKUP / "PUBLICATION143.jsonl"
old = [json.loads(l) for l in pub.read_text().splitlines()]
assert (
    len(ledger) == 19
    and len(old) == 18
    and old[-1]["stage"] == "C08"
    and ledger[-1]["stage"] == "C09"
)
assert (
    git("branch", "--show-current") == BR
    and git("rev-parse", "HEAD") == old[-1]["head"]
)
assert not Path(git("rev-parse", "--git-path", "index.lock")).exists()
s = ledger[-1]
wp = D / "MATHHARNESS143.json"
assert sha(wp) == s["weights"]
for path, h in s["evidence"].items():
    assert sha(ROOT / path) == h
files = list(s["evidence"]) + [str(wp.relative_to(ROOT)), str(st.relative_to(ROOT))]
git("add", "--", *files)
assert set(git("diff", "--cached", "--name-only").splitlines()) == set(files)
git("diff", "--cached", "--check")
git("commit", "-m", "research(origin143 C09): " + s["note"][:72])
head = git("rev-parse", "HEAD")
tree = git("rev-parse", "HEAD^{tree}")
bundle = BACKUP / f"C09-{head[:12]}.bundle"
git("bundle", "create", str(bundle), "HEAD", "^" + BASE)
subprocess.run(
    ["git", "bundle", "verify", str(bundle)], cwd=ROOT, check=True, capture_output=True
)
data = {}
for f in RUN.rglob("*"):
    if not f.is_file() or "__pycache__" in f.parts or f.suffix == ".partial":
        continue
    h = sha(f)
    dest = BACKUP / "objects" / h
    dest.parent.mkdir(exist_ok=True)
    if not dest.exists():
        shutil.copy2(f, dest)
    assert sha(dest) == h
    data[str(f.relative_to(RUN))] = h
man = BACKUP / "MANIFEST-C09.json"
write(
    man,
    dict(
        stage="C09", head=head, base=BASE, tree=tree, bundle_sha=sha(bundle), data=data
    ),
)
git("push", "origin", "HEAD:refs/heads/" + BR)
assert git("ls-remote", "origin", "refs/heads/" + BR).split()[0] == head
removed = []
for z in old:
    f = BACKUP / z["bundle"]
    if f.exists():
        assert (
            sha(f) == z["bundle_sha"]
            and sha(BACKUP / z["manifest"]) == z["manifest_sha"]
        )
        m = read(BACKUP / z["manifest"])
        assert all(sha(BACKUP / "objects" / h) == h for h in set(m["data"].values()))
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", z["head"], head],
            cwd=ROOT,
            check=True,
        )
        f.unlink()
        removed.append(f.name)
with pub.open("a") as f:
    f.write(
        json.dumps(
            dict(
                stage="C09",
                head=head,
                tree=tree,
                remote=head,
                bundle=bundle.name,
                bundle_sha=sha(bundle),
                manifest=man.name,
                manifest_sha=sha(man),
                data_files=len(data),
                removed=removed,
            ),
            sort_keys=True,
        )
        + "\n"
    )
print("PUBLISHED143 C09 RECOVERED", head, len(data), len(removed), flush=True)
