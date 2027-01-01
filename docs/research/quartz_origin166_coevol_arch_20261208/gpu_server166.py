#!/usr/bin/env python3
"""Persistent Batched GPU Inference Server for mcts_demo166 --coevol166.

Protocol (JSON lines over stdin/stdout):
  On startup emits: {"status": "ready", "arch": ..., "weights_digest": u64}
  Request: {"cmd": "eval_batch", "items": [{"lane", "player", "ply", "n_actions", "legal", "planes"}, ...]}
  Response: {"weights_digest": u64, "results": [{"value": float, "policy": [[action_idx, prob], ...]}, ...]}
  Quit: {"cmd": "quit"}
"""

import hashlib
import json
import sys
from pathlib import Path

import torch

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D))
import qcn_rt166 as Q


def main():
    ckpt_path = Path(sys.argv[1])
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    blob = torch.load(ckpt_path, map_location=dev, weights_only=False)
    arch = blob["arch"]
    se_mode = blob.get("se_mode", "channel")
    K = blob.get("K", 16)
    d = blob.get("d", 128)
    model = Q.build_gpu_model(arch, se_mode=se_mode, K=K, d=d).to(dev)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    digest_int = int(hashlib.sha256(ckpt_path.read_bytes()).hexdigest()[:16], 16) & (
        (1 << 63) - 1
    )
    print(
        json.dumps({"status": "ready", "arch": arch, "weights_digest": digest_int}),
        flush=True,
    )

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        if req.get("cmd") == "quit":
            break
        items = req.get("items", [])
        if not items:
            print(json.dumps({"weights_digest": digest_int, "results": []}), flush=True)
            continue
        graphs = [Q.parse_item_to_graph(it) for it in items]
        batch = Q.collate_graphs(graphs, dev)
        with (
            torch.no_grad(),
            torch.amp.autocast(
                "cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")
            ),
        ):
            out = model(batch)
            probs = torch.softmax(out["logits"].float(), dim=-1).cpu().tolist()
            vals = out["value"].float().cpu().tolist()
        results = []
        for i, g in enumerate(graphs):
            leg = g["legal"]
            pr = probs[i][: len(leg)]
            s = sum(pr)
            if s > 0:
                pr = [p / s for p in pr]
            else:
                pr = [1.0 / max(len(leg), 1)] * len(leg)
            results.append(
                {
                    "value": float(vals[i]),
                    "policy": [[int(a), float(p)] for a, p in zip(leg, pr)],
                }
            )
        print(
            json.dumps({"weights_digest": digest_int, "results": results}), flush=True
        )


if __name__ == "__main__":
    main()
