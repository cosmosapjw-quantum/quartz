"""Regression: cache namespace follows the actual evaluator and encoded features."""
import numpy as np
import torch
from quartz import eval_runtime as er

class Net(torch.nn.Module):
    def __init__(self,v):
        super().__init__()
        self.v=torch.nn.Parameter(torch.tensor(float(v)))
        self.rows=0
    def forward(self,x):
        self.rows+=len(x)
        return torch.zeros((len(x),2)),self.v.expand(len(x))+x.flatten(1).sum(1)

def run(net,features,tag=0):
    def f(m,dev,b):
        with torch.no_grad():
            p,v=m(torch.from_numpy(b))
        return p.softmax(-1).numpy(),v.numpy()
    g=[dict(kind='json_single',gi=0,requests=[(2,features,tag,42,43,1)])]
    return er.run_batched_eval_groups(g,net,'cpu',dict(ch=1,board=2,actions=2),f)[0]['values'][0]

def test_distinct_weights_same_tag_and_fingerprint(monkeypatch):
    monkeypatch.delenv('QUARTZ_DISABLE_NN_CACHE',raising=False)
    er.clear_nn_eval_cache()
    a,b=Net(.1).eval(),Net(.7).eval()
    assert np.isclose(run(a,[0,0,0,0]),.1)
    assert np.isclose(run(b,[0,0,0,0]),.7)
    assert a.rows==b.rows==1
    assert np.isclose(run(a,[0,0,0,0]),.1)
    assert a.rows==1

def test_distinct_input_planes_same_native_fingerprint(monkeypatch):
    monkeypatch.delenv('QUARTZ_DISABLE_NN_CACHE',raising=False)
    er.clear_nn_eval_cache();a=Net(.1).eval()
    assert np.isclose(run(a,[0,0,0,0]),.1)
    assert np.isclose(run(a,[0,0,1,0]),1.1)
    assert a.rows==2

def test_inplace_parameter_update_invalidates(monkeypatch):
    monkeypatch.delenv('QUARTZ_DISABLE_NN_CACHE',raising=False)
    er.clear_nn_eval_cache();a=Net(.1).eval()
    assert np.isclose(run(a,[0,0,0,0]),.1)
    with torch.no_grad():a.v.add_(.5)
    assert np.isclose(run(a,[0,0,0,0]),.6)
    assert a.rows==2
