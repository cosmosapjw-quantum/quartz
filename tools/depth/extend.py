"""Sensitivity experiment after observing widespread single visits on Gomoku."""
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import gzip

def run(binary, main, out):
    base=Path(main)
    root=Path(out)
    root.mkdir(exist_ok=False)
    info=json.loads((base/"env.json").read_text())
    assert info['cpu']==sorted(os.sched_getaffinity(0))
    info.update(binary=hashlib.sha256(Path(binary).read_bytes()).hexdigest())
    (root/"env.json").write_text(json.dumps(info,indent=2)+"\n")
    jobs=[(g,seed,method) for g in ['g15','o8'] for seed in range(291201,291209)
          for method in ['value','layers']]
    random.Random(8041).shuffle(jobs)
    for g,s,method in jobs:
        first=time.monotonic()
        p=root/f'{g}-{s}-{method}.jsonl'
        table=base/"tables"/f'{g}-{s}.table'
        with p.open("xb") as f:
            subprocess.run([binary,"--depth-study","arena",g,str(801000+(s-291201)*1000),
                            '6',table,'7000','4','0',method],stdout=f,check=True)
        assert len(p.read_bytes().splitlines())==6*(6 if method=='value' else 8)
        print(p.name,round(time.monotonic()-first,3),flush=True)
    for p in root.glob("*.jsonl"):
        p.with_suffix(".jsonl.gz").write_bytes(gzip.compress(p.read_bytes(),mtime=0))

if __name__=='__main__':
    run(*sys.argv[1:])
