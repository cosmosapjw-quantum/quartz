import pytest
from tools.v13 import future_host as host


def test_cpu_boundary(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(ValueError, match="CPU-only"):
        host.install()


def test_tier_selection():
    assert host.TIERS == (1, 12, 48)
    for values in ((), (12, 48), (1, 16, 48), (48, 12, 1)):
        with pytest.raises(ValueError):
            host.check_tiers(values)


def test_install_in_fresh_process():
    import os
    import sys
    import subprocess
    from pathlib import Path

    code = """
from tools.v13 import future_host as h
import torch
import numpy as np

assert h.install() == "cpu-fp32"
from tools.v13 import worker_v13 as w, arena_adapter as a
assert w.load_checkpoint_file is a.load_checkpoint_file is h.load_checkpoint_file
assert a.make_worker173 is w.make_worker173 is h.make_worker173

class Probe(torch.nn.Module):
    def forward(self, b):
        assert b['X'].dtype==torch.float32 and b['X'].device.type=='cpu'
        return {'logits':b['A_dst'].float().masked_fill(~b['M'],-1e9),
                'value':b['G'][:,0]}

lane='gomoku7'
row=dict(lane=lane,legal=[2,0],n_actions=49,planes=[0.]*(49*2),player=1,ply=1)
worker=a.make_worker173(Probe().eval(),lane,row)
assert worker.ch==2 and worker.n==49 and worker.L==50
assert worker.run_rows([])[0].shape==(0,51)
for size in (1,2,12,13,48,49):
    rows=[row]*size
    result=worker.run_rows(rows)[0]
    assert result.shape==(size,51)
    assert np.all(result[:,0]==1)
    assert np.allclose(result[:,1],1/(1+np.exp(-2)))
    assert not np.any(result[:,3:])
    assert np.array_equal(result,worker.run_rows(rows,vectorized=False)[0])
p=worker.run_rows([dict(row,legal=[1],player=-1)]*2)[0]
assert np.all(p[:,0]==-1) and np.all(p[:,1]==1) and not np.any(p[:,2:])
assert not torch.cuda.is_initialized()
"""
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=env,
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        timeout=80,
    )
