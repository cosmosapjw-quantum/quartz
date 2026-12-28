"""One pinned thread. Never train or audit on an arena outcome."""
from pathlib import Path
import sys, os, json, gzip, hashlib, random, time
import subprocess as sp

def run(binary,tables,out):
    b=Path(binary).resolve()
    dst=Path(out)
    dst.mkdir(exist_ok=False)
    affinity=sorted(os.sched_getaffinity(0))
    assert len(affinity)==1
    def digest(f):
        return hashlib.sha256(f.read_bytes()).hexdigest()
    fits=Path(__file__).resolve().parents[1]/'depth/evidence/fits.jsonl.gz'
    with gzip.open(fits,'rt') as stream:
        records={(f['game'],f['seed']):f['model'] for f in map(json.loads,stream)}
    meta=dict(cpu=affinity,binary=digest(b),python=sys.version,fits=digest(fits))
    (dst/'env.json').write_text(json.dumps(meta,indent=2)+'\n')
    def call(cmd,game,seed,n,table,args,file):
        start=time.monotonic()
        with file.open('xb') as f:
            sp.run([b,'--depth-study','reply-'+cmd,game,str(seed),str(n),table,*args],stdout=f,check=True)
        print(file.name,round(time.monotonic()-start,3),flush=True)
    jobs=[(g,s) for g in ('g15','o8') for s in range(291201,291209)]
    files={}
    for g,s in jobs:
        table=Path(tables)/f'{g}-{s}.table'
        assert digest(table)==records[g,s]
        tag=f'{g}-{s}'
        f=dst/(tag+'-fit.json')
        call('fit',g,3101000+1000*(s-291201),64,table,[],f)
        fit=json.loads(f.read_text())
        assert len(fit['examples'])==64
        gate=dst/(tag+'-gate.json')
        gate.write_text(json.dumps(fit['gate'],separators=(',',':'))+'\n')
        files[g,s]=(table,gate)
    games=[(g,s,t) for g,s in jobs for t in (3500,7000)]
    random.Random(987655).shuffle(games)
    for g,s,t in games:
        table,gate=files[g,s]
        path=dst/f'{g}-{s}-{t}.jsonl'
        call('arena',g,1101000+1000*(s-291201),6,table,[gate,str(t)],path)
        assert len(path.read_bytes().splitlines())==36
    for p in dst.glob("*.jsonl"):
        p.with_suffix('.jsonl.gz').write_bytes(gzip.compress(p.read_bytes(),mtime=0))
    print("arena complete",flush=True)
    for g,s in jobs:
        table,gate=files[g,s]
        path=dst/f'{g}-{s}-reference.jsonl'
        call('audit',g,5101000+1000*(s-291201),128,table,[gate],path)
        assert len(path.read_bytes().splitlines())==128
        path.with_suffix('.jsonl.gz').write_bytes(gzip.compress(path.read_bytes(),mtime=0))
    print('reference complete',flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
