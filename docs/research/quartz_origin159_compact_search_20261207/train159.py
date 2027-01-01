#!/usr/bin/env python3
"""Origin159 batched student trainer (GPU).

Trains width-general QZ139MLP students (256 -> h -> {A, 1}) for one lane as batched
ensembles, exports native model bytes and records typed costs. Target sets:
  F        fresh 512-iteration search targets on the train-on rows (primary)
  Fmix     half train-on, half off-trajectory rows (same row count)
  Kxxx     (1-a) F + a K, K = raw frozen hidden-32 network output; a in {.25,.5,.75,1}
  Kpilot   a chosen by the paid short-SGD path-sensitivity pilot (per width)
  PF/PM    low-budget fresh / memory-reuse pair teachers (64 paid evaluations)
  PJpilot  pair mixture with the pilot coefficient; PJig with the Origin158
           initial-gradient rule recomputed on the calibration rows
The pilot differentiates the calibration loss through an actual SGD path by
forward-over-reverse automatic differentiation (exact tangent recursion).
"""

import argparse
import hashlib
import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.func import grad, jvp

D = Path(__file__).resolve().parent
RUN = D.parents[3] / "quartz_origin159_compact_search_run_20261207"
OUT = RUN / "learning159"
DATA = Path("/home/cosmosapjw/quantum/research/quartz_current_data_20261205/data")
SEEDS = (1595101, 1595103, 1595107)
WIDTHS = (2, 4, 8, 16, 32)
TRAIN = dict(
    optimizer="AdamW",
    lr=3e-3,
    weight_decay=1e-4,
    schedule="cosine_to_zero",
    epochs=200,
    batch=256,
    loss="mean(CE_stored_policy + MSE_stored_value)",
    init="uniform(-1/sqrt(fan_in), 1/sqrt(fan_in))",
)
PILOT = dict(
    optimizer="SGD",
    lr=0.08,
    steps=96,
    batch=256,
    endpoints=[0.0, 1.0],
    rule="cubic Hermite of the seed-mean pilot calibration loss; grid argmin on [0,1]",
    fallback="alpha=0 unless every seed has a negative derivative at 0 and the predicted gain exceeds 2 s.e.",
)
K_GRID = (0.25, 0.5, 0.75, 1.0)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def actions_of(lane):
    raw = (DATA / "frozen_models" / f"{lane}.bin").read_bytes()
    assert raw[:8] == b"QZ139MLP"
    return struct.unpack("<III", raw[8:20])[2]


def dense(legal, values, actions):
    """Aggregate typed-move values into policy classes (float64), as the Origin158 normaliser."""
    n, width = legal.shape
    rows = np.repeat(np.arange(n), width)
    cols = legal.reshape(-1)
    valid = cols >= 0
    out = np.zeros((n, actions), dtype=np.float64)
    np.add.at(
        out, (rows[valid], cols[valid]), values.reshape(-1)[valid].astype(np.float64)
    )
    return out


def mask_of(legal, actions):
    n, width = legal.shape
    rows = np.repeat(np.arange(n), width)
    cols = legal.reshape(-1)
    valid = cols >= 0
    mask = np.zeros((n, actions), dtype=bool)
    mask[rows[valid], cols[valid]] = True
    return mask


def normalise(classes):
    mass = classes.sum(1, keepdims=True)
    assert (mass > 0).all()
    return classes / mass


def load_lane(lane, actions):
    directory = OUT / "data" / lane
    out = {}
    for name in ("train", "train_off", "calibration", "test"):
        a = np.load(directory / f"{name}.npz")
        out[name] = dict(
            x=a["x"].astype(np.float32),
            mask=mask_of(a["legal"], actions),
            P=normalise(dense(a["legal"], a["policy"], actions)),
            V=a["value"].astype(np.float64),
            K=normalise(dense(a["legal"], a["raw_policy"], actions)),
            KV=a["raw_value"].astype(np.float64),
            legal=a["legal"],
        )
    for name in ("train", "calibration"):
        path = directory / f"{name}_pair.npz"
        if path.exists():
            a = np.load(path)
            legal = out[name]["legal"]
            out[name].update(
                PF=normalise(dense(legal, a["policy_F"], actions)),
                VF=a["value_F"].astype(np.float64),
                PM=normalise(dense(legal, a["policy_M"], actions)),
                VM=a["value_M"].astype(np.float64),
            )
    return out


def init_params(models, width, actions, device):
    """PyTorch-default Linear initialisation, one CPU generator per (seed, width)."""
    names = dict(
        w1=(width, 256),
        b1=(width,),
        wp=(actions, width),
        bp=(actions,),
        wv=(width,),
        bv=(),
    )
    fan = dict(w1=256, b1=256, wp=width, bp=width, wv=width, bv=width)
    stacked = {k: [] for k in names}
    for seed in models:
        g = torch.Generator().manual_seed(int(seed) * 1009 + width)
        for key, shape in names.items():
            bound = 1.0 / math.sqrt(fan[key])
            stacked[key].append(
                (torch.rand(shape, generator=g, dtype=torch.float64) * 2 - 1) * bound
            )
    return {
        k: torch.stack(v).to(device=device, dtype=torch.float32)
        for k, v in stacked.items()
    }


def forward(params, x):
    z = torch.relu(
        torch.einsum("mbd,mhd->mbh", x, params["w1"]) + params["b1"][:, None, :]
    )
    logits = torch.einsum("mbh,mah->mba", z, params["wp"]) + params["bp"][:, None, :]
    value = torch.tanh(
        torch.einsum("mbh,mh->mb", z, params["wv"]) + params["bv"][:, None]
    )
    return logits, value


def losses(params, x, mask, p, v):
    logits, value = forward(params, x)
    logp = torch.log_softmax(logits.masked_fill(~mask, -1e9), -1)
    ce = -(p * logp).sum(-1)
    mse = (value - v) ** 2
    return (ce + mse).mean(1), ce.mean(1), mse.mean(1), logits


@torch.no_grad()
def measure(params, x, mask, p, v, chunk=512):
    m = params["b1"].shape[0]
    total = torch.zeros(3, m, device=x.device, dtype=torch.float64)
    agree = torch.zeros(m, device=x.device, dtype=torch.float64)
    n = x.shape[0]
    best = p.argmax(1)
    for start in range(0, n, chunk):
        sl = slice(start, start + chunk)
        xb = x[sl].expand(m, -1, -1)
        loss, ce, mse, logits = losses(
            params,
            xb,
            mask[sl].expand(m, -1, -1),
            p[sl].expand(m, -1, -1),
            v[sl].expand(m, -1),
        )
        k = xb.shape[1]
        total += torch.stack([loss, ce, mse]).double() * k
        agree += (
            (logits.masked_fill(~mask[sl], -1e9).argmax(-1) == best[sl]).double().sum(1)
        )
    return dict(
        loss=(total[0] / n).tolist(),
        ce=(total[1] / n).tolist(),
        mse=(total[2] / n).tolist(),
        top1_agreement=(agree / n).tolist(),
    )


def train_group(width, models, combos, tensors, actions, device):
    """models: list of (combo_name, seed). All combos share the row count."""
    names = sorted({c for c, _ in models})
    x = torch.stack([tensors[c]["x"] for c in names])
    mask = torch.stack([tensors[c]["mask"] for c in names])
    p = torch.stack([tensors[c]["P"] for c in names])
    v = torch.stack([tensors[c]["V"] for c in names])
    combo = torch.tensor([names.index(c) for c, _ in models], device=device)
    params = init_params([s for _, s in models], width, actions, device)
    for value in params.values():
        value.requires_grad_(True)
    optimizer = torch.optim.AdamW(
        list(params.values()), lr=TRAIN["lr"], weight_decay=TRAIN["weight_decay"]
    )
    n = x.shape[1]
    steps_per_epoch = math.ceil(n / TRAIN["batch"])
    total = TRAIN["epochs"] * steps_per_epoch
    generators = [
        torch.Generator().manual_seed(int(s) * 7919 + width * 31 + 5) for _, s in models
    ]
    step = 0
    for _ in range(TRAIN["epochs"]):
        perms = torch.stack([torch.randperm(n, generator=g) for g in generators]).to(
            device
        )
        for k in range(steps_per_epoch):
            idx = perms[:, k * TRAIN["batch"] : (k + 1) * TRAIN["batch"]]
            sel = combo[:, None]
            loss = losses(
                params, x[sel, idx], mask[sel, idx], p[sel, idx], v[sel, idx]
            )[0]
            for group in optimizer.param_groups:
                group["lr"] = TRAIN["lr"] * 0.5 * (1 + math.cos(math.pi * step / total))
            optimizer.zero_grad(set_to_none=True)
            loss.sum().backward()
            optimizer.step()
            step += 1
    return {k: value.detach() for k, value in params.items()}, total


def model_bytes(params, index, width, actions):
    parts = [
        params[k][index].detach().cpu().numpy().astype("<f4").tobytes()
        for k in ("w1", "b1", "wp", "bp", "wv")
    ]
    parts.append(np.asarray([float(params["bv"][index])], dtype="<f4").tobytes())
    return b"QZ139MLP" + struct.pack("<III", 256, width, actions) + b"".join(parts)


def pilot(width, base, other, calibration, actions, device):
    """Exact path sensitivity of the calibration loss to the target mixture coefficient."""
    s = len(SEEDS)
    init = init_params(SEEDS, width, actions, device)
    n = base["x"].shape[0]
    generators = [
        torch.Generator().manual_seed(int(seed) * 104729 + width) for seed in SEEDS
    ]
    batches = [
        torch.stack(
            [torch.randint(0, n, (PILOT["batch"],), generator=g) for g in generators]
        ).to(device)
        for _ in range(PILOT["steps"])
    ]
    xc = calibration["x"].expand(s, -1, -1)
    mc = calibration["mask"].expand(s, -1, -1)
    pc = calibration["P"].expand(s, -1, -1)
    vc = calibration["V"].expand(s, -1)

    def run(alpha):
        params = {k: value.clone() for k, value in init.items()}
        for idx in batches:
            x, mask = base["x"][idx], base["mask"][idx]
            p = (1 - alpha) * base["P"][idx] + alpha * other["P"][idx]
            v = (1 - alpha) * base["V"][idx] + alpha * other["V"][idx]
            g = grad(lambda q: losses(q, x, mask, p, v)[0].sum())(params)
            params = {k: params[k] - PILOT["lr"] * g[k] for k in params}
        return losses(params, xc, mc, pc, vc)[0]

    rows = []
    start = time.perf_counter()
    for alpha in PILOT["endpoints"]:
        value, tangent = jvp(
            run,
            (torch.tensor(alpha, device=device),),
            (torch.tensor(1.0, device=device),),
        )
        rows.append(
            dict(
                alpha=alpha,
                loss=value.double().tolist(),
                derivative=tangent.double().tolist(),
            )
        )
    # independent central finite difference at the first endpoint (same batches, same initialisation)
    eps = 1e-2
    with torch.no_grad():
        plus = run(torch.tensor(PILOT["endpoints"][0] + eps, device=device)).double()
        minus = run(torch.tensor(PILOT["endpoints"][0] - eps, device=device)).double()
    finite = ((plus - minus) / (2 * eps)).tolist()
    c0, d0 = np.mean(rows[0]["loss"]), np.mean(rows[0]["derivative"])
    c1, d1 = np.mean(rows[1]["loss"]), np.mean(rows[1]["derivative"])
    grid = np.linspace(0, 1, 1001)
    hermite = (
        (2 * grid**3 - 3 * grid**2 + 1) * c0
        + (grid**3 - 2 * grid**2 + grid) * d0
        + (-2 * grid**3 + 3 * grid**2) * c1
        + (grid**3 - grid**2) * d1
    )
    best = int(hermite.argmin())
    gain = float(c0 - hermite[best])
    se = float(np.std(rows[0]["loss"], ddof=1) / math.sqrt(s))
    consistent = all(d < 0 for d in rows[0]["derivative"])
    alpha = float(grid[best]) if (consistent and gain > 2 * se) else 0.0
    return dict(
        width=width,
        endpoints=rows,
        finite_difference_at_first_endpoint=finite,
        fd_step=eps,
        hermite_argmin=float(grid[best]),
        predicted_gain=gain,
        seed_standard_error=se,
        seed_consistent_descent=consistent,
        alpha=alpha,
        fallback=alpha == 0.0,
        wall_seconds=time.perf_counter() - start,
        paid_work=dict(
            sgd_steps=PILOT["steps"] * (len(PILOT["endpoints"]) + 2) * s,
            forward_over_reverse_steps=PILOT["steps"] * len(PILOT["endpoints"]) * s,
            calibration_evaluations=(len(PILOT["endpoints"]) + 2) * s,
        ),
    )


def initial_gradient_rule(base, other, reference, actions, device):
    """Origin158 safe-alpha rule on full-network initial calibration gradients (width 32)."""
    init = init_params(SEEDS, 32, actions, device)
    s = len(SEEDS)

    def flat(target):
        x = target["x"].expand(s, -1, -1)
        mask = target["mask"].expand(s, -1, -1)
        g = grad(
            lambda q: losses(
                q, x, mask, target["P"].expand(s, -1, -1), target["V"].expand(s, -1)
            )[0].sum()
        )(init)
        return torch.cat(
            [
                g[k].reshape(s, -1).double()
                for k in ("w1", "b1", "wp", "bp", "wv", "bv")
            ],
            1,
        )

    gf, gm, gr = flat(base), flat(other), flat(reference)
    e, direction = gf - gr, gm - gf
    a = (direction * direction).sum(1)
    b = (e * direction).sum(1)
    caps = [
        1.0
        if float(ai) == 0
        else (0.0 if float(bi) >= 0 else min(1.0, -2 * float(bi) / float(ai)))
        for ai, bi in zip(a, b)
    ]
    vertex = float(-b.sum() / a.sum()) if float(a.sum()) > 0 else 0.0
    return dict(
        A=a.tolist(),
        b=b.tolist(),
        per_seed_caps=caps,
        alpha_vertex=vertex,
        alpha=min(min(caps), max(0.0, vertex)),
        rule="origin158 initial-gradient calibration geometry",
    )


def run_lane(lane, device):
    final = OUT / "models" / lane
    if (final / "TRAIN159.json").exists():
        return dict(lane=lane, reused=True)
    work = OUT / "models" / ("pending_" + lane)
    work.mkdir(parents=True, exist_ok=False)
    actions = actions_of(lane)
    wall0, cpu0 = time.perf_counter(), time.process_time()
    torch.cuda.reset_peak_memory_stats()
    data = load_lane(lane, actions)
    t = lambda a, dtype=torch.float32: torch.tensor(a, dtype=dtype, device=device)

    def pack(x, mask, p, v):
        return dict(x=t(x), mask=t(mask, torch.bool), P=t(p), V=t(v))

    tr, off, cal, test = (
        data["train"],
        data["train_off"],
        data["calibration"],
        data["test"],
    )
    n = tr["x"].shape[0]
    tensors = {"F": pack(tr["x"], tr["mask"], tr["P"], tr["V"])}
    raw = pack(tr["x"], tr["mask"], tr["K"], tr["KV"])
    calibration = pack(cal["x"], cal["mask"], cal["P"], cal["V"])
    held = pack(test["x"], test["mask"], test["P"], test["V"])
    notes = {}
    half = n // 2
    if off["x"].shape[0] >= half and half > 0:
        tensors["Fmix"] = pack(
            np.concatenate([tr["x"][:half], off["x"][: n - half]]),
            np.concatenate([tr["mask"][:half], off["mask"][: n - half]]),
            np.concatenate([tr["P"][:half], off["P"][: n - half]]),
            np.concatenate([tr["V"][:half], off["V"][: n - half]]),
        )
        notes["Fmix"] = dict(on_rows=half, off_rows=n - half)
    else:
        notes["Fmix"] = dict(
            skipped="insufficient off-trajectory rows",
            off_available=int(off["x"].shape[0]),
        )
    for alpha in K_GRID:
        tensors[f"K{int(alpha * 100):03d}"] = dict(
            x=tensors["F"]["x"],
            mask=tensors["F"]["mask"],
            P=(1 - alpha) * tensors["F"]["P"] + alpha * raw["P"],
            V=(1 - alpha) * tensors["F"]["V"] + alpha * raw["V"],
        )
    pilots = {}
    for width in (8, 32):
        pilots[f"K_w{width}"] = pilot(
            width, tensors["F"], raw, calibration, actions, device
        )
        alpha = pilots[f"K_w{width}"]["alpha"]
        tensors[f"Kpilot{width}"] = dict(
            x=tensors["F"]["x"],
            mask=tensors["F"]["mask"],
            P=(1 - alpha) * tensors["F"]["P"] + alpha * raw["P"],
            V=(1 - alpha) * tensors["F"]["V"] + alpha * raw["V"],
        )
    has_pair = "PF" in tr and "PF" in cal
    if has_pair:
        tensors["PF"] = pack(tr["x"], tr["mask"], tr["PF"], tr["VF"])
        tensors["PM"] = pack(tr["x"], tr["mask"], tr["PM"], tr["VM"])
        pilots["pair_w32"] = pilot(
            32, tensors["PF"], tensors["PM"], calibration, actions, device
        )
        rule = initial_gradient_rule(
            pack(cal["x"], cal["mask"], cal["PF"], cal["VF"]),
            pack(cal["x"], cal["mask"], cal["PM"], cal["VM"]),
            calibration,
            actions,
            device,
        )
        pilots["pair_initial_gradient"] = rule
        for name, alpha in (
            ("PJpilot", pilots["pair_w32"]["alpha"]),
            ("PJig", rule["alpha"]),
        ):
            tensors[name] = dict(
                x=tensors["PF"]["x"],
                mask=tensors["PF"]["mask"],
                P=(1 - alpha) * tensors["PF"]["P"] + alpha * tensors["PM"]["P"],
                V=(1 - alpha) * tensors["PF"]["V"] + alpha * tensors["PM"]["V"],
            )
    pilot_wall = time.perf_counter() - wall0
    plan = {
        2: ["F"],
        4: ["F"],
        16: ["F"],
        8: ["F", "Fmix"] + [f"K{int(a * 100):03d}" for a in K_GRID] + ["Kpilot8"],
        32: ["F", "Fmix"]
        + [f"K{int(a * 100):03d}" for a in K_GRID]
        + ["Kpilot32"]
        + (["PF", "PM", "PJpilot", "PJig"] if has_pair else []),
    }
    records, updates = {}, 0
    for width in WIDTHS:
        models = [(c, s) for c in plan[width] if c in tensors for s in SEEDS]
        params, steps = train_group(
            width, models, plan[width], tensors, actions, device
        )
        updates += steps * len(models)
        metrics = {
            split: measure(params, d["x"], d["mask"], d["P"], d["V"])
            for split, d in (
                ("train_F", tensors["F"]),
                ("calibration", calibration),
                ("test", held),
            )
        }
        for index, (combo, seed) in enumerate(models):
            name = f"w{width}_{combo}_s{seed}"
            raw_bytes = model_bytes(params, index, width, actions)
            (work / (name + ".bin")).write_bytes(raw_bytes)
            records[name] = dict(
                width=width,
                target=combo,
                seed=seed,
                bytes=len(raw_bytes),
                sha256=hashlib.sha256(raw_bytes).hexdigest(),
                parameters=(len(raw_bytes) - 20) // 4,
                metrics={
                    split: {k: v[index] for k, v in m.items()}
                    for split, m in metrics.items()
                },
            )
    summary = dict(
        schema="origin159_student_training/v1",
        lane=lane,
        actions=actions,
        rows=dict(
            train=n,
            calibration=int(cal["x"].shape[0]),
            test=int(test["x"].shape[0]),
            train_off=int(off["x"].shape[0]),
        ),
        train=TRAIN,
        pilot_protocol=PILOT,
        pilots=pilots,
        notes=notes,
        models=records,
        inputs={
            name: sha(OUT / "data" / lane / f"{name}.npz")
            for name in ("train", "train_off", "calibration", "test")
        },
        producer_sha256=sha(__file__),
        torch=torch.__version__,
        device=torch.cuda.get_device_name(0),
        cost=dict(
            wall_seconds=time.perf_counter() - wall0,
            process_cpu_seconds=time.process_time() - cpu0,
            pilot_and_setup_wall_seconds=pilot_wall,
            optimizer_updates=updates,
            gpu_peak_memory_bytes=int(torch.cuda.max_memory_allocated()),
            unit="GPU wall seconds on one device; typed separately from native CPU",
        ),
    )
    (work / "TRAIN159.json").write_text(
        json.dumps(summary, sort_keys=True, indent=1) + "\n"
    )
    work.rename(final)
    print(
        "TRAIN159",
        lane,
        len(records),
        f"{summary['cost']['wall_seconds']:.1f}s",
        {k: round(v.get("alpha", -1), 3) for k, v in pilots.items()},
        flush=True,
    )
    return dict(lane=lane, models=len(records))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lane", action="append")
    args = parser.parse_args()
    assert torch.cuda.is_available(), "GPU expected"
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    lanes = args.lane or sorted(
        p.name for p in (OUT / "data").iterdir() if (p / "GEN159.json").exists()
    )
    for lane in lanes:
        run_lane(lane, device)


if __name__ == "__main__":
    main()
