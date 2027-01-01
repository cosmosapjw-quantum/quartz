from checkpoint126 import *
import runner126 as run, experiment126 as ex
from quartz.memory126 import Memo126
import torch, numpy as np
from quartz.torch_inference_runtime import run_model_batch


def test_memo():
    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.n = 0
            self.register_buffer("bias", torch.arange(49, dtype=torch.float32))

        def forward(self, x):
            self.n += len(x)
            z = x[:, 2, 0, 0]
            return self.bias[None, :].expand(len(x), 49) * z[:, None], z

    model = Net().eval()
    m = Memo126(model, "test", 3, capacity=2)
    model._quartz_memo126 = m
    b = np.zeros(49, dtype=np.int8)
    m.begin(b, 0)
    x = np.zeros((1, 17, 7, 7), np.float32)
    x[:, 16] = 1
    # Distinct history plane (same board, different encoded bytes).
    y = x.copy()
    y[0, 2, 0, 0] = 1
    p, v = run_model_batch(model, "cpu", x, torch_module=torch)
    q, w = run_model_batch(model, "cpu", x, torch_module=torch)
    assert model.n == 1 and p.tobytes() == q.tobytes() and v.tobytes() == w.tobytes()
    q[0, 0] = 999
    q, w = run_model_batch(model, "cpu", x, torch_module=torch)
    assert q[0, 0] != 999
    q, w = run_model_batch(model, "cpu", y, torch_module=torch)
    assert model.n == 2 and p.tobytes() != q.tobytes()
    r = m.end()
    assert sum(e["hit"] for e in r["events"]) == 2
    # Monotone root change removes old positions; no hit after pruning.
    b[0] = 1
    m.begin(b, 2)
    assert len(m.store) == 0
    x[0, 0, 0, 0] = 1
    run_model_batch(model, "cpu", x, torch_module=torch)
    assert model.n == 3
    assert m.end()["pruned"] == 2
    m.reset_game()
    assert not m.store and m.turn == -1
    model.bias.add_(1)
    try:
        m.begin(np.zeros(49, dtype=np.int8), 0)
    except AssertionError:
        pass
    else:
        raise AssertionError("mutation guard failed")


def native():
    run.setup()
    p = read(D / "PLAN126.json")
    op = read(p["panels"]["dev"]["path"])["openings"][0]
    out = {}
    for a, b in (("C", "W"), ("P", "H")):
        sides = {"X": run.Side126(a, "X1"), "Y": run.Side126(b, "X1")}
        try:
            gs = [run.game(sides, op, c) for c in (True, False)]
            for g in gs:
                run.verify(g, a, b)
            run.parity(*gs)
            out[a + "__" + b] = gs
        finally:
            for s in sides.values():
                s.close()
    write(RUN / "SMOKE126.json", out)
    print("native game smoke PASS", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    test_memo()
    native()
