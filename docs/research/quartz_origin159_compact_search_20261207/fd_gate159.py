#!/usr/bin/env python3
"""C03 FD agreement gate for the R07 path-sensitivity pilot, resolved by horizon and step size.

The production pilot (train159.pilot, float32, 96 SGD steps, central FD step 0.01) is
re-run in float64 with the same initialisation, the same minibatch indices and the same
learning rate, for horizons T in {4, 16, 48, 96}. For each T the forward-over-reverse
derivative J'(0) is compared with central differences at eps in {1e-2,...,1e-5}, and the
norm of the parameter tangent ||dtheta_T/dalpha|| is recorded. Exact implementation and a
smooth objective imply agreement improving as eps -> 0 at every T; agreement only at short
T indicates trajectory sensitivity, not a coding error.
"""

import json
import sys
import time

import numpy as np
import torch
from torch.func import grad, jvp

import train159 as T

LANES = ("gomoku7", "go9_cn", "chess")
HORIZONS = (4, 16, 48, 96)
EPS = (1e-2, 1e-3, 1e-4, 1e-5)
WIDTH = 32
OUT = T.RUN / "fd_gate159"


def lane_tensors(lane, device):
    actions = T.actions_of(lane)
    data = T.load_lane(lane, actions)
    tr, cal = data["train"], data["calibration"]
    t = lambda a, dtype=torch.float64: torch.tensor(a, dtype=dtype, device=device)
    base = dict(
        x=t(tr["x"]), mask=t(tr["mask"], torch.bool), P=t(tr["P"]), V=t(tr["V"])
    )
    other = dict(P=t(tr["K"]), V=t(tr["KV"]))
    calib = dict(
        x=t(cal["x"]), mask=t(cal["mask"], torch.bool), P=t(cal["P"]), V=t(cal["V"])
    )
    return actions, base, other, calib


def run_factory(base, other, calib, init, batches):
    s = init["b1"].shape[0]
    xc, mc = calib["x"].expand(s, -1, -1), calib["mask"].expand(s, -1, -1)
    pc, vc = calib["P"].expand(s, -1, -1), calib["V"].expand(s, -1)

    def trajectory(alpha, horizon):
        params = {k: v.clone() for k, v in init.items()}
        for idx in batches[:horizon]:
            x, mask = base["x"][idx], base["mask"][idx]
            p = (1 - alpha) * base["P"][idx] + alpha * other["P"][idx]
            v = (1 - alpha) * base["V"][idx] + alpha * other["V"][idx]
            g = grad(lambda q: T.losses(q, x, mask, p, v)[0].sum())(params)
            params = {k: params[k] - T.PILOT["lr"] * g[k] for k in params}
        return params

    def loss(alpha, horizon):
        return T.losses(trajectory(alpha, horizon), xc, mc, pc, vc)[0]

    def flat(alpha, horizon):
        params = trajectory(alpha, horizon)
        return torch.cat([params[k].reshape(s, -1) for k in sorted(params)], 1)

    return loss, flat


def smooth_forward(params, x):
    """Control: the same network with softplus in place of ReLU (C-infinity in alpha)."""
    z = torch.nn.functional.softplus(
        torch.einsum("mbd,mhd->mbh", x, params["w1"]) + params["b1"][:, None, :]
    )
    logits = torch.einsum("mbh,mah->mba", z, params["wp"]) + params["bp"][:, None, :]
    value = torch.tanh(
        torch.einsum("mbh,mh->mb", z, params["wv"]) + params["bv"][:, None]
    )
    return logits, value


def main():
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    OUT.mkdir(parents=True, exist_ok=True)
    control = "softplus" in sys.argv[1:]
    if control:
        T.forward = (
            smooth_forward  # losses() resolves forward from the module namespace
        )
    result = dict(
        schema="origin159_fd_gate/v1",
        lanes={},
        horizons=HORIZONS,
        eps=EPS,
        width=WIDTH,
        dtype="float64",
        activation="softplus" if control else "relu",
        pilot=T.PILOT,
        producer_sha256=T.sha(__file__),
        train_producer_sha256=T.sha(T.__file__),
    )
    start = time.perf_counter()
    for lane in LANES:
        actions, base, other, calib = lane_tensors(lane, device)
        init = {
            k: v.double()
            for k, v in T.init_params(T.SEEDS, WIDTH, actions, device).items()
        }
        n = base["x"].shape[0]
        gens = [
            torch.Generator().manual_seed(int(seed) * 104729 + WIDTH)
            for seed in T.SEEDS
        ]
        batches = [
            torch.stack(
                [torch.randint(0, n, (T.PILOT["batch"],), generator=g) for g in gens]
            ).to(device)
            for _ in range(T.PILOT["steps"])
        ]
        loss, flat = run_factory(base, other, calib, init, batches)
        rows = {}
        for horizon in HORIZONS:
            zero = torch.tensor(0.0, dtype=torch.float64, device=device)
            one = torch.tensor(1.0, dtype=torch.float64, device=device)
            value, deriv = jvp(lambda a: loss(a, horizon), (zero,), (one,))
            _, tangent = jvp(lambda a: flat(a, horizon), (zero,), (one,))
            fd = {}
            with torch.no_grad():
                for eps in EPS:
                    e = torch.tensor(eps, dtype=torch.float64, device=device)
                    fd[str(eps)] = (
                        (loss(e, horizon) - loss(-e, horizon)) / (2 * eps)
                    ).tolist()
            d = deriv.tolist()
            rel = {
                k: [abs(a - b) / max(abs(a), abs(b), 1e-300) for a, b in zip(d, v)]
                for k, v in fd.items()
            }
            rows[str(horizon)] = dict(
                loss=value.tolist(),
                jvp=d,
                fd=fd,
                relative_error=rel,
                tangent_norm=tangent.norm(dim=1).tolist(),
            )
            print(
                "FD159",
                lane,
                horizon,
                "jvp",
                np.round(d, 6).tolist(),
                {k: float(np.max(v)) for k, v in rel.items()},
                "tangent",
                np.round(tangent.norm(dim=1).tolist(), 3).tolist(),
                flush=True,
            )
        result["lanes"][lane] = rows
    result["wall_seconds"] = time.perf_counter() - start
    name = "FD_GATE159_softplus.json" if control else "FD_GATE159.json"
    (OUT / name).write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
