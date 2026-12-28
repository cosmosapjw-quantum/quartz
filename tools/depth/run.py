"""Run with one pinned CPU, OMP/MKL/OPENBLAS_NUM_THREADS=1 and an empty output path."""
import subprocess as sp
import sys, hashlib, json, gzip, time, os
from pathlib import Path
from random import Random


def run(binary, output):
    b = Path(binary).resolve()
    root = Path(output)
    root.mkdir(exist_ok=False)
    tables = root / "tables"
    import torch, numpy
    info = dict(torch=str(torch.__version__), numpy=numpy.__version__, python=sys.version,
                binary=hashlib.sha256(b.read_bytes()).hexdigest(), cpu=sorted(os.sched_getaffinity(0)))
    assert len(info['cpu']) == 1
    (root/"env.json").write_text(json.dumps(info,indent=2)+"\n")
    def call(args, path):
        with path.open('xb') as fd:
            sp.run(args, stdout=fd, check=True)
    call([sys.executable, Path(__file__).with_name("fit.py"), b, tables,
          '291201','8','600','1024'], root/'fits.jsonl')
    cells = [(g, s, t) for g in ('g15','o8') for s in range(291201,291209) for t in (3500,7000)]
    Random(122824).shuffle(cells)
    for g,s,t in cells:
        start=time.monotonic()
        dst=root/f'{g}-{s}-{t}.jsonl'
        call([b, '--depth-study','arena', g, str(601000+1000*(s-291201)), '6',
              tables/f'{g}-{s}.table', str(t),'4','0'], dst)
        assert len(dst.read_bytes().splitlines()) == 36
        print(dst.name, round(time.monotonic()-start,2), flush=True)
    for p in root.glob("*.jsonl"):
        p.with_suffix(".jsonl.gz").write_bytes(gzip.compress(p.read_bytes(),mtime=0))


if __name__=='__main__':
    run(*sys.argv[1:])
