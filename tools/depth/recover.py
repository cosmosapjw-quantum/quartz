"""Recreate binary evaluation data and check content hashes. Keep the output outside Git."""
import sys
import json
import gzip
from pathlib import Path
import torch
from fit import Field,digest


def run(base, dst):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dst.mkdir(exist_ok=False)
    table=Field()
    names=set(dict(table.named_parameters()))
    with gzip.open(base/'fits.jsonl.gz','rt') as f:
        fits=list(map(json.loads,f))
    if len(fits)!=16:
        raise ValueError('incomplete predictor set')
    for r in fits:
        if set(r['weights'])!=names:
            raise ValueError('weights')
        table.load_state_dict({**table.state_dict(),**{k:torch.tensor(x) for k,x in r['weights'].items()}})
        name=dst/(r["game"]+"-"+str(r["seed"])+".table")
        table.export(name)
        if digest(name)!=r['model']:
            raise ValueError(f'predictor bytes changed, possibly due to floating point kernels: {name}')
    print("reproduced", len(fits),"table digests")


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
