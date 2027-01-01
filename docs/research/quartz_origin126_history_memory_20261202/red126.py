from checkpoint126 import *
import experiment126 as ex
import numpy as np, torch
from quartz.torch_inference_runtime import run_model_batch


def hook_contract():
    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.n = 0

        def forward(self, x):
            self.n += len(x)
            return torch.zeros((len(x), 49)), torch.zeros(len(x))

    class Probe:
        def __init__(self):
            self.out = None

        def lookup(self, model, device, batch):
            return (batch.tobytes(), self.out)

        def finish(self, key, p, v):
            self.out = (p.copy(), v.copy())

    net = Net().eval()
    net._quartz_memo126 = Probe()
    x = np.zeros((1, 17, 7, 7), np.float32)
    run_model_batch(net, "cpu", x, torch_module=torch)
    run_model_batch(net, "cpu", x, torch_module=torch)
    assert net.n == 1, "missing exact memo126 inference hook"


def history_contract(binary):
    ex.b.RUST_BINARY = str(binary)
    ex.b.MODELS["X1"] = (str(ex.EV), sha(ex.EV))
    # Black has three in a row, root exact certificate returns without NN.
    board = np.zeros(49, dtype=np.int8)
    board[[0, 1, 2]] = 1
    board[[7, 9, 12]] = -1
    side = ex.b.Side(ex.SPECS["W"], "X1")
    try:
        z = side.client.search_move(
            board,
            1,
            side.cfg.get("penalty_mode", "GatedRefresh"),
            state_meta={"moves126": [0, 7, 0, 9, 2, 12]},
        )
        assert isinstance(z, dict) and "error" in z, "missing history126 rejection"
    finally:
        side.close()


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "hook":
        hook_contract()
    else:
        history_contract(ex.OLD if sys.argv[1] == "old" else ex.NEW)
