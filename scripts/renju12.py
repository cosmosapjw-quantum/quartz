"""Count the original comparisons and complete the 200/100 quotas after terminal filtering."""
import sys,runpy,json,hashlib,inspect,collections
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
fn=runpy.run_path('tests/test_adversarial_audit_20261213.py')['test_rapfi_yxshowforbid_dense_board_parity']
src=inspect.getsource(fn)
out=Path(sys.argv[1])
a=src.index('    for batch_tag, pool')
b=src.index('    proc = subprocess.Popen',a)
extra=src[a:b].replace('for idx in range(count):','''for idx in range(10000):
            if sum(name.startswith(batch_tag) for name,_ in boards)==count:break''').replace('{batch_tag}_{idx}', '{batch_tag}_replacement_{idx}')
src=src[:b]+'''    original=list(boards)
    rng=random.Random(2026121907)
'''+extra+'''    assert boards[:len(original)]==original and len(boards)==305
    assert len(set(tuple(v) for _,v in boards))==305
    captures=[]
'''+src[b:]
src=src.replace('            for pos in range(N * N):','            ours_forbidden=[]\n            for pos in range(N * N):')
src=src.replace('                theirs = pos in rapfi_forbids','                if ours:ours_forbidden.append(pos)\n                theirs = pos in rapfi_forbids')
src=src.replace('        assert mismatches == []','            captures.append((name,b,sorted(rapfi_forbids),ours_forbidden))\n        assert mismatches == []')
src+='\n    return original,captures,total_empty,total_forbids,mismatches,rapfi_bin\n'
ns=fn.__globals__.copy()
exec(compile(src,'<counted-Rapfi-comparisons>','exec'),ns)
orig,raw,empty,forbidden,fail,exe=ns[fn.__name__]()
def digest(x):return hashlib.sha256(x).hexdigest()
assert digest(json.dumps(orig).encode())=='3fea0d2604898c92d64ede8fc1cef400d6941cb677ac112f65ace5c6cbf82feb'
assert len(raw)==305 and len(orig)==280
assert all(ours==theirs for _,board,theirs,ours in raw)
assert sum(board.count(0) for _,board,_,_ in raw)==empty
(out.parent/'renju-boards.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in raw))
stats=dict(original=len(orig),supplement=len(raw)-len(orig),boards=len(raw),positions=digest(json.dumps(raw).encode()),rapfi=digest(exe.read_bytes()),mismatches=fail,empty=empty,forbidden=forbidden)
out.write_text(json.dumps(stats))
print(stats)
