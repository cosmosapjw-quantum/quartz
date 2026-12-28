"""Supplementary comparison with the public winning-move interface."""
import gzip,sys,subprocess,json,hashlib,random,os,time
from pathlib import Path

def run(binary,tables,base,dst):
    binary=Path(binary).resolve()
    tables,base,dst=map(Path,(tables,base,dst))
    dst.mkdir(exist_ok=False)
    cpu=sorted(os.sched_getaffinity(0))
    assert len(cpu)==1 and cpu==json.loads((base/'env.json').read_text())['cpu']
    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    (dst/'env.json').write_text(json.dumps(dict(binary=digest(binary),cpu=cpu),indent=2)+'\n')
    with gzip.open(Path(__file__).resolve().parents[1]/'depth/evidence/fits.jsonl.gz') as f:
        jobs=[(r['game'],r['seed'],r['model']) for r in map(json.loads,f)]
    assert len(jobs)==16
    random.Random(996611).shuffle(jobs)
    for game,seed,key in jobs:
        name=f'{game}-{seed}'
        net=tables/(name+'.table')
        assert digest(net)==key
        gate=base/(name+'-gate.json')
        assert json.loads(gate.read_text())==json.loads((base/(name+'-fit.json')).read_text())['gate']
        p=dst/(name+'.jsonl')
        start=time.monotonic()
        with p.open("xb") as f:
            subprocess.run([binary,'--depth-study','reply-guard',game,str(7101000+1000*(seed-291201)),
                            '6',net,gate,'7000'],check=True,stdout=f)
        assert len(p.read_bytes().splitlines())==36
        print(name,round(time.monotonic()-start,3),flush=True)
    for p in dst.glob('*.jsonl'):
        p.with_suffix('.jsonl.gz').write_bytes(gzip.compress(p.read_bytes(),mtime=0))
    print('complete',flush=True)

if __name__=='__main__':
    run(*sys.argv[1:])
