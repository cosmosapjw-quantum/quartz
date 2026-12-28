from pathlib import Path
import json
import os
import socket
import struct

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from quartz.models_torch import AlphaZeroNet
from quartz.frozen_graph import FrozenPredictor
from quartz.torch_inference_runtime import run_model_batch


def model():
    torch.manual_seed(10)
    return AlphaZeroNet({"ch": 17, "board": 7, "filters": 16,
                         "actions": 49, "blocks": 2, "vh": 16}).eval()


def test_frozen_output_and_order():
    net = model()
    a = np.random.default_rng(340).normal(size=(2,17,7,7)).astype("f")
    p = FrozenPredictor(net, "cpu", (17,7,7), 49)
    old = run_model_batch(p, "cpu", a)
    expected = run_model_batch(net, "cpu", a)
    with torch.no_grad():
        for param in net.parameters():
            param.fill_(1)
    legal = np.zeros((2,49),dtype=bool)
    legal[[0,1],[9,0]] = True
    probs, _ = p.predict(a, legal)
    np.testing.assert_array_equal(probs, legal.astype("f"))
    for one, two, three in zip(old, expected, p.predict(a)):
        np.testing.assert_array_equal(one,two)
        np.testing.assert_array_equal(one,three)
    assert p.stats()["eager"] == {2: 3}


def test_errors():
    net = model()
    for sizes in [(0,), (1,1), (True,), (1,)]:
        with pytest.raises(ValueError):
            FrozenPredictor(net, "cpu", (17,7,7), 49, sizes=sizes)
    p = FrozenPredictor(net, "cpu", (17,7,7), 49)
    with pytest.raises(ValueError):
        FrozenPredictor(net.train(), "cpu", (17,7,7), 49)
    for batch in [np.zeros((0,17,7,7)), np.zeros((2,4,7,7)), np.full((1,17,7,7), np.nan)]:
        with pytest.raises(ValueError):
            p.predict(batch)
    for leg in [np.zeros((1,49), dtype=bool), np.ones((1,49)), np.ones((1,48), dtype=bool)]:
        with pytest.raises(ValueError):
            p.predict(np.zeros((1,17,7,7)), leg)


def test_protocol():
    g = pytest.importorskip("clipr_net.quartz_gpu")
    from tools.v13.clipr_adapter import serve
    if not os.environ.get("CLIPR_WEIGHTS"):
        pytest.skip("optional CLPRW01 weights")
    weights = Path(os.environ["CLIPR_WEIGHTS"])
    row = dict(player=1, n_actions=9, planes=g.encode_mnk_tictactoe_planes((0,)*9),
               legal=[7,2,0,5])
    with serve(weights, device="cpu") as worker:
        def submit(kind):
            with socket.socket(socket.AF_UNIX) as sock:
                sock.settimeout(3)
                sock.connect(worker.sock_path)
                with sock.makefile("rb") as f:
                    h = json.loads(f.readline())
                    r = {**row,"legal":[3,3]} if kind=="repeat" else row
                    sock.sendall(g.encode_v13_request(
                        items=[r], weights_digest=h["weights_digest"] ^ int(kind=="stale"),
                        conn_epoch=h["conn_epoch"]+int(kind=="epoch"), call_seq=7,
                        deadline_mono_ns=1 if kind=="expired" else 0))
                    head = f.read(12)
                    if kind in ("repeat","stale","epoch"):
                        assert head==b""
                        return
                    n = struct.unpack_from("<I",head,8)[0]
                    return g.parse_v13_response(head+f.read(n-12))
        for bad in ("repeat","stale","epoch"):
            submit(bad)
        assert submit("expired")["expired_skipped"]
        assert worker.worker.predictor.stats()["eager"]=={}
        score, probs = submit("ok")["items"][0]
        ref, _ = g.eval_reference_cpu(weights,[row])
        np.testing.assert_allclose(probs,ref[0][1],atol=1e-6,rtol=0)
        assert abs(score-ref[0][0])<=1e-6
        assert worker.worker.predictor.stats()["eager"]=={1:1}
    assert not Path(worker.sock_path).exists()


@pytest.mark.parametrize("name",["clipr_graph","clipr_adaptive"])
def test_recount(name):
    import gzip
    from tools.v13.clipr_recount import audit
    path = Path(__file__).parents[1]/"tools"/"v13"/(name+".json.gz")
    with gzip.open(path) as source:
        data = json.load(source)
    assert audit(data)["calls"]==(1152 if name=="clipr_graph" else 512)
    data["live"]["records"][1][-1][1][1] = 2.0
    with pytest.raises(ValueError):
        audit(data)


def test_slot_selector():
    pytest.importorskip("clipr_net.quartz_gpu")
    from tools.v13.clipr_adaptive import choose_sizes
    assert choose_sizes({5:1,6:6,12:4,4:1},3)==(4,6,12)
    assert choose_sizes({},4)==()
    for hist,k in [({3:-4},3), ({-1:4},3), ({17:4},3), ({1:1},False)]:
        with pytest.raises(ValueError):
            choose_sizes(hist,k)
