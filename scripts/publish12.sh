set -euo pipefail
t=${PWD}_run
s=$t/scripts
y=$t/attempt-7
b=/mnt/extdrive/QuartzResearch/quartz_v12_convergence_backups
a=$b/release
repo=cosmosapjw-quantum/quartz
tag=v1.2.0
branch=release/quartz-v1.2.0-production-20261219
sha=2cf67f9b14be72e47a03e8064bb44ad38b49ecad
py=./venv/bin/python
test "$(git rev-parse HEAD)" = "$sha"
test -z "$(git status --porcelain --untracked-files=no)"
test "$(gh repo view "$repo" --json viewerPermission -q .viewerPermission)" = ADMIN
test "$(git ls-remote origin 'refs/tags/v1.1.0^{}'|cut -f1)" = d62739947d4f12ec414b863e4608133bcf973ce9
"$py" -B "$s/rc_bind.py" P01
"$py" -B - "$y" "$a" <<'PY'
import json,sys,hashlib
from pathlib import Path
y,a=map(Path,sys.argv[1:])
x=json.loads((y/'A02/restore.json').read_text())
assert x['status']=='RC_VERIFIED' and x['rollback'] and x['gpu']
assert json.loads((y/'A02/receipt.json').read_text())['status']=='DONE'
assert x['assets']=={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in a.iterdir()}
assert json.loads((a/'approval.json').read_text())['verdict']=='PRODUCTION_RELEASE_APPROVED'
PY
test -s "$y/P01/notes.md"
remote(){ git ls-remote origin "$1"|cut -f1; }
target=$(remote "refs/heads/$branch")
if test -z "$target";then
    if ! git show-ref --quiet --verify refs/heads/"$branch";then git branch "$branch" "$sha";fi
    test "$(git rev-parse "$branch")" = "$sha"
    git push origin "refs/heads/$branch:refs/heads/$branch"
fi
test "$(remote "refs/heads/$branch")" = "$sha"
if test -z "$(remote "refs/tags/$tag")";then
    if ! git show-ref --quiet --verify "refs/tags/$tag";then
        git tag -a "$tag" "$sha" -m "QUARTZ $tag production server, API 1.1" -m "$(cat "$a/release-assets.sha256")"
    fi
    test "$(git cat-file -t "$tag")" = tag
    test "$(git rev-parse "$tag^{}")" = "$sha"
    git push origin "refs/tags/$tag:refs/tags/$tag"
fi
test "$(remote "refs/tags/$tag^{}")" = "$sha"
test "$(remote "refs/tags/$tag")" = "$(git rev-parse "$tag")"
if ! gh release view "$tag" -R "$repo" --json url;then
    gh release create "$tag" -R "$repo" --verify-tag --target "$sha" --title 'QUARTZ v1.2.0' --notes-file "$y/P01/notes.md" "$a/"*
fi
gh release view "$tag" -R "$repo" --json tagName,url,isDraft,isPrerelease,assets >"$y/P01/github.json"
"$py" -B - "$y" "$branch" "$sha" "$(remote "refs/tags/$tag")" <<'PY'
import json,sys
from pathlib import Path
y=Path(sys.argv[1])
r=json.loads((y/'P01/github.json').read_text())
z=json.loads((y/'A02/restore.json').read_text())
assert r['tagName']=='v1.2.0' and not r['isDraft'] and not r['isPrerelease']
assert len(r['assets'])==len(z['assets'])==5 and all(x['state'].lower()=='uploaded' and x['size']>0 and (not x.get('digest') or x['digest']=='sha256:'+z['assets'][x['name']]) for x in r['assets'])
assert {x['name'] for x in r['assets']}==set(z['assets'])
(y/'P01/publish.json').write_text(json.dumps(dict(branch=sys.argv[2],peeled=sys.argv[3],tag_object=sys.argv[4],tag=r['tagName'],url=r['url'],assets=z['assets']),indent=1))
print(r['url'])
PY
