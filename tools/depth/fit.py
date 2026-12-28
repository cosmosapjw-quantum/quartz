"""Compile a common PyTorch predictor for the native tree, including a factual terminal-only loss."""
from pathlib import Path
import hashlib
import subprocess
import sys
import time
import resource
import numpy as np
import torch
from torch import nn
import json


class Field(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(24, 24), nn.SiLU(), nn.Linear(24, 8), nn.Tanh())
        self.direct = nn.Linear(8, 1)
        self.variance = nn.Linear(8, 1)
        digits = (torch.arange(65536)[:, None] >> (2 * torch.arange(8))) & 3
        # Evaluate a direction and its reversal in one pass.
        onehot = torch.nn.functional.one_hot(digits, 4)[:, :, 1:].float()
        self.register_buffer('inputs',torch.stack([onehot, onehot.flip(1)],1).flatten(2))

    def encode(self, code):
        return self.encoder(self.inputs[code]).mean(-2)

    def forward(self, code):
        h = self.encode(code)
        mu = h.mean(-2)
        # Exact average of squared residuals when predicting a view from the other three.
        error = (h - (h.sum(-2, keepdim=True)-h)/3).square().mean(-2)
        d = self.direct(mu)
        return torch.cat((d, d + self.variance(error)),1)

    @torch.no_grad()
    def export(self, path):
        params = [self.direct.weight, self.variance.weight, self.direct.bias, self.variance.bias,
                  self.encode(torch.arange(65536))]
        t = torch.cat([a.reshape(-1) for a in params])
        assert torch.isfinite(t).all()
        path.write_bytes(t.numpy().astype('<f4').tobytes())


def cpu():
    t = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time()+t.ru_utime+t.ru_stime


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def fit(binary, folder, game, seed, steps, games):
    key = f'{game}-{seed}'
    data = folder/(key+'.episodes')
    model = folder/(key+'.table')
    w,c=time.perf_counter(),cpu()
    subprocess.run([binary,'--depth-study','generate',game,str(seed),str(games),str(data)],check=True)
    raw=np.fromfile(data,dtype='<i2').reshape(-1,5)
    codes=torch.from_numpy(raw[:,:4].astype(np.int64) & 65535)
    y=torch.from_numpy(raw[:,4].astype(np.float32))[:,None]
    assert (y.abs()==1).all()
    torch.manual_seed(seed+41)
    net=Field()
    opt=torch.optim.AdamW(net.parameters(),lr=.004)
    for _ in range(steps):
        i=torch.randint(len(y),(256,))
        loss=torch.nn.functional.softplus(-y[i]*net(codes[i])).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    net.export(model)
    elapsed,bill=time.perf_counter()-w,cpu()-c
    check=subprocess.check_output([binary,'--depth-study','predict',game,'89121','256',str(model)])
    x,gold=zip(*(json.loads(l) for l in check.splitlines()))
    with torch.no_grad():
        v=net(torch.tensor(x)).numpy()
        rev=(torch.tensor(x)[:,:,None]>>(2*torch.arange(8)))&3
        rev=(rev.flip(-1)<<(2*torch.arange(8))).sum(-1)
        torch.testing.assert_close(net(rev.flip(-1)),torch.tensor(v),rtol=2.e-5,atol=2.e-5)
    dev=float(np.max(np.abs(np.asarray(gold)-v)))
    assert dev < 2.e-5,dev
    record=dict(game=game,seed=seed,steps=steps,games=games,rows=len(y),data=digest(data),model=digest(model),
                loss=float(loss.detach()),clock=elapsed,cpu=bill,parity=dev)
    record["weights"]={k:v.detach().tolist() for k,v in net.named_parameters()}
    data.unlink()
    print(json.dumps(record),flush=True)


if __name__=='__main__':
    binary,base,first,count,steps,games=sys.argv[1:]
    folder=Path(base)
    folder.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    # Common runtime warmup, no study data.
    warm=Field()
    init=torch.optim.AdamW(warm.parameters())
    warm(torch.zeros((8,4),dtype=torch.long)).sum().backward()
    init.step()
    for seed in range(int(first),int(first)+int(count)):
        for game in ['g15','o8']:
            fit(binary,folder,game,seed,int(steps),int(games))
