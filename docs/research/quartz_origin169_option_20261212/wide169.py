"""Live paired GPU pilot with the preselected new 1.32M fixed-data moment learner."""

from common169 import *
import json, torch
import infer169 as engine
from training169 import Reader, relative


class Deploy(Reader):
    def forward(self, b):
        r = self.core(b)
        c = r["capsules"]
        r["value"] = self.core.val_head(
            torch.cat([c.mean(1) + self.delta(relative(c)), b["G"]], 1)
        ).squeeze(-1)
        return r


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    file = RUN / "fit_0_1691_fixed_1.pt"
    key = digest(file)
    x = torch.load(file, map_location="cuda", weights_only=True)
    assert x["cfg"]["moment"] and x["cfg"]["source"] == "fixed"
    net = Deploy(True).cuda()
    net.load_state_dict(x["model_state_dict"])
    net.eval()
    result = dict(
        model=key, source=file.name, cfg=x["cfg"], binary=digest(engine.BIN), lanes={}
    )
    for i, lane in enumerate(FAMILY):
        items = engine.held(lane)
        b = engine.batch(items[:12])
        check = Reader.forward(net, b)
        reply = net(b)
        assert torch.equal(check[1], reply["value"]) and torch.equal(
            check[0], reply["logits"]
        )
        w = engine.Worker(net, lane, items[0])
        compare = engine.parity(w, items)
        # Original held items only exercise pipeline parity, not a new accuracy test.
        row = engine.arena(w, "fast", 169700 + i, int(key[:16], 16))
        result["lanes"][lane] = dict(parity=compare, fast=row)
        result["peak_reserved_MiB"] = torch.cuda.max_memory_reserved() / 2**20
        print(
            lane,
            row["wins_a"],
            row["losses_a"],
            row["censored_in_draws"],
            row["ms_per_move"],
            flush=True,
        )
        (
            D / ("buffer_wide.json" if "Q169_BIN" in os.environ else "wide.json")
        ).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        del w


if __name__ == "__main__":
    main()
