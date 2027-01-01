"""Run the first event/reflected model on both sides of the nine paired arenas."""

from generate168 import D, RUN, OLD, BIN, FAMILY, digest
import json, sys, gzip, subprocess
from pathlib import Path

CHECKPOINT = RUN / "model_168_1_event.pt"


def serve(lane):
    from model168 import torch, make, batch

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    net = make(True)
    net.load_state_dict(torch.load(CHECKPOINT, map_location="cuda", weights_only=True))
    net.eval()
    key = int(digest(CHECKPOINT)[:16], 16)

    def send(**kwargs):
        print(
            json.dumps(dict(weights_digest=key, **kwargs), allow_nan=False), flush=True
        )

    with torch.inference_mode():
        with gzip.open(RUN / f"{lane}_fixed.jsonl.gz") as f:
            probe = json.loads(next(f))
        del probe["visit_probs"]
        for _ in range(4):
            net(batch([probe]))
        torch.cuda.synchronize()
        send()
        for line in sys.stdin:
            req = json.loads(line)
            if req.get("cmd") != "eval_batch":
                break
            items = req["items"]
            rows = [x for x in items if x["legal"]]
            response = [dict(value=0.0, policy=[]) for x in items]
            if rows:
                out = net(batch(rows))
                p, v = (
                    out["logits"].softmax(1).cpu().tolist(),
                    out["value"].cpu().tolist(),
                )
                j = 0
                for i, x in enumerate(items):
                    if x["legal"]:
                        response[i] = dict(
                            value=v[j], policy=list(zip(x["legal"], p[j]))
                        )
                        j += 1
            send(results=response)


def match(lane, seed):
    obs = OLD / "exp_b_observers166" / f"obs_lofgo_no_{FAMILY[lane]}_plastic_ctm.bin"
    cmd = f"{sys.executable} -B {Path(__file__).resolve()} {lane}"
    args = [
        "arena",
        lane,
        2,
        seed,
        8000,
        "signed_switch",
        "plastic_ctm",
        obs,
        cmd,
        "fixed",
        "stat",
        "none",
        cmd,
    ]
    res = subprocess.run(
        [BIN, "--coevol166", *map(str, args)],
        capture_output=True,
        timeout=180,
        check=False,
    )
    if res.stderr:
        print(res.stderr.decode()[-1000:], file=sys.stderr, flush=True)
        assert b"Traceback" not in res.stderr
    res.check_returncode()
    r = json.loads(res.stdout)
    assert r["games"] == 4 and r["gpu_a"]["calls"] and r["gpu_b"]["calls"]
    print(
        lane,
        r["wins_a"],
        r["draws"],
        r["losses_a"],
        r["censored_in_draws"],
        r["gpu_a"]["calls"],
        r["gpu_b"]["calls"],
        flush=True,
    )
    return dict(seed=seed, observer=digest(obs), **r)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        serve(sys.argv[1])
    else:
        res = dict(
            model=digest(CHECKPOINT), binary=digest(BIN), budget_us=8000, lanes={}
        )
        for i, lane in enumerate(FAMILY):
            res["lanes"][lane] = match(lane, 168700 + i)
            (D / "arena.json").write_text(json.dumps(res, indent=2) + "\n")
