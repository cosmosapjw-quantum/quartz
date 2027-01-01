"""Origin160 batched student trainer (GPU): rows x width sweep with calibration early stopping,
and the truncated-path teacher-mixture selector.

sweep     widths {2,4,8,16,32} x seeds on nested row prefixes (Origin159 train rows first, then
          the Origin160 train2 rows); one training path per (width, rows, seed) gives two models:
          the final weights after 200 epochs (fixed200) and the weights of the epoch with the
          lowest calibration loss, evaluated every 10 epochs (es).
selector  widths {8, 32}: every alpha in {0, 1/4, 1/2, 3/4, 1} of the target (1-alpha) F + alpha K
          (K = raw frozen hidden-32 output, Origin159 recipe) trained for T_s in {10%, 25%} of the
          200-epoch schedule (cosine compressed to T_s); the calibration-loss argmin is compared
          with the full-schedule Origin159 grid.
The optimizer, initialisation, data order generators and loss are those of train159.py.
"""

import argparse
import hashlib
import json
import math
import struct
import time
from pathlib import Path

import numpy as np
import torch

D = Path(__file__).resolve().parent
RUN = D.parents[3] / "quartz_origin160_complete_cost_run_20261207"
OUT = RUN / "learning160"
OUT159 = D.parents[3] / "quartz_origin159_compact_search_run_20261207" / "learning159"
DATA = Path("/home/cosmosapjw/quantum/research/quartz_current_data_20261205/data")
SEEDS = (1595101, 1595103, 1595107)
WIDTHS = (2, 4, 8, 16, 32)
ROWS = (512, 1024, 2048, 4096)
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
EARLY_STOP = dict(
    metric="calibration loss (CE + MSE)",
    every_epochs=10,
    keep="best weights; ties -> earlier epoch",
)
SELECTOR = dict(
    widths=[8, 32],
    alphas=[0.0, 0.25, 0.5, 0.75, 1.0],
    truncation=[0.10, 0.25],
    schedule="cosine compressed to the truncated step count",
    rows=2048,
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def actions_of(lane):
    raw = (DATA / "frozen_models" / f"{lane}.bin").read_bytes()
    assert raw[:8] == b"QZ139MLP"
    return struct.unpack("<III", raw[8:20])[2]


def dense(legal, values, actions):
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


def split_arrays(path, actions):
    a = np.load(path)
    return dict(
        x=a["x"].astype(np.float32),
        mask=mask_of(a["legal"], actions),
        P=normalise(dense(a["legal"], a["policy"], actions)),
        V=a["value"].astype(np.float64),
        K=normalise(dense(a["legal"], a["raw_policy"], actions)),
        KV=a["raw_value"].astype(np.float64),
    )


def init_params(models, width, actions, device):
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


def train_group(
    width, seeds, data, actions, device, epochs_fraction=1.0, calibration=None
):
    """One batched path per seed on a shared target set; optional early-stopping snapshots."""
    x, mask, p, v = data["x"], data["mask"], data["P"], data["V"]
    m = len(seeds)
    params = init_params(seeds, width, actions, device)
    for value in params.values():
        value.requires_grad_(True)
    optimizer = torch.optim.AdamW(
        list(params.values()), lr=TRAIN["lr"], weight_decay=TRAIN["weight_decay"]
    )
    n = x.shape[-2]
    steps_per_epoch = math.ceil(n / TRAIN["batch"])
    epochs = max(1, int(round(TRAIN["epochs"] * epochs_fraction)))
    total = epochs * steps_per_epoch
    generators = [
        torch.Generator().manual_seed(int(s) * 7919 + width * 31 + 5) for s in seeds
    ]
    best = None
    step = 0
    per_model = x.dim() == 3  # selector: one target set per model
    for epoch in range(1, epochs + 1):
        perms = torch.stack([torch.randperm(n, generator=g) for g in generators]).to(
            device
        )
        for k in range(steps_per_epoch):
            idx = perms[:, k * TRAIN["batch"] : (k + 1) * TRAIN["batch"]]
            if per_model:
                sel = torch.arange(m, device=device)[:, None]
                loss = losses(
                    params, x[sel, idx], mask[sel, idx], p[sel, idx], v[sel, idx]
                )[0]
            else:
                loss = losses(params, x[idx], mask[idx], p[idx], v[idx])[0]
            for group in optimizer.param_groups:
                group["lr"] = TRAIN["lr"] * 0.5 * (1 + math.cos(math.pi * step / total))
            optimizer.zero_grad(set_to_none=True)
            loss.sum().backward()
            optimizer.step()
            step += 1
        if calibration is not None and epoch % EARLY_STOP["every_epochs"] == 0:
            with torch.no_grad():
                current = {k: value.detach() for k, value in params.items()}
                cal = torch.tensor(
                    measure(
                        current,
                        calibration["x"],
                        calibration["mask"],
                        calibration["P"],
                        calibration["V"],
                    )["loss"],
                    device=device,
                    dtype=torch.float64,
                )
                if best is None:
                    best = dict(
                        loss=cal.clone(),
                        epoch=torch.full((m,), epoch, device=device),
                        params={k: value.clone() for k, value in current.items()},
                    )
                else:
                    better = cal < best["loss"]
                    best["loss"] = torch.where(better, cal, best["loss"])
                    best["epoch"] = torch.where(
                        better, torch.full_like(best["epoch"], epoch), best["epoch"]
                    )
                    for key, value in current.items():
                        shape = (m,) + (1,) * (value.dim() - 1)
                        best["params"][key] = torch.where(
                            better.view(shape), value, best["params"][key]
                        )
    final = {k: value.detach() for k, value in params.items()}
    return final, best, total


def model_bytes(params, index, width, actions):
    parts = [
        params[k][index].detach().cpu().numpy().astype("<f4").tobytes()
        for k in ("w1", "b1", "wp", "bp", "wv")
    ]
    parts.append(np.asarray([float(params["bv"][index])], dtype="<f4").tobytes())
    return b"QZ139MLP" + struct.pack("<III", 256, width, actions) + b"".join(parts)


def tensors(arrays, device, rows=None):
    t = lambda a, dtype=torch.float32: torch.tensor(
        a if rows is None else a[:rows], dtype=dtype, device=device
    )
    return dict(
        x=t(arrays["x"]),
        mask=t(arrays["mask"], torch.bool),
        P=t(arrays["P"]),
        V=t(arrays["V"]),
    )


def lane_rows(lane, actions):
    first = split_arrays(OUT159 / "data" / lane / "train.npz", actions)
    path2 = OUT / "data" / lane / "train2.npz"
    if path2.exists():
        second = split_arrays(path2, actions)
        first = {k: np.concatenate([first[k], second[k]]) for k in first}
    return first


def sweep_lane(lane, rows_list, device):
    actions = actions_of(lane)
    wall0, cpu0 = time.perf_counter(), time.process_time()
    torch.cuda.reset_peak_memory_stats()
    train = lane_rows(lane, actions)
    cal = tensors(
        split_arrays(OUT159 / "data" / lane / "calibration.npz", actions), device
    )
    test = tensors(split_arrays(OUT159 / "data" / lane / "test.npz", actions), device)
    done = {}
    for rows in rows_list:
        final_dir = OUT / "models" / lane / f"rows{rows}"
        if (final_dir / "TRAIN160.json").exists():
            done[rows] = "reused"
            continue
        if train["x"].shape[0] < rows:
            raise ValueError(
                f"{lane}: {train['x'].shape[0]} rows available, {rows} requested"
            )
        work = OUT / "models" / lane / f"pending_rows{rows}"
        work.mkdir(parents=True, exist_ok=False)
        data = tensors(train, device, rows)
        records, updates = {}, 0
        t0 = time.perf_counter()
        for width in WIDTHS:
            final, best, steps = train_group(
                width, SEEDS, data, actions, device, calibration=cal
            )
            updates += steps * len(SEEDS)
            for variant, params in (("fixed200", final), ("es", best["params"])):
                metrics = {
                    split: measure(params, d["x"], d["mask"], d["P"], d["V"])
                    for split, d in (
                        ("train", data),
                        ("calibration", cal),
                        ("test", test),
                    )
                }
                for index, seed in enumerate(SEEDS):
                    name = f"w{width}_F_r{rows}_{variant}_s{seed}"
                    raw = model_bytes(params, index, width, actions)
                    (work / (name + ".bin")).write_bytes(raw)
                    records[name] = dict(
                        width=width,
                        rows=rows,
                        stopping=variant,
                        seed=seed,
                        bytes=len(raw),
                        sha256=hashlib.sha256(raw).hexdigest(),
                        parameters=(len(raw) - 20) // 4,
                        best_epoch=int(best["epoch"][index])
                        if variant == "es"
                        else TRAIN["epochs"],
                        metrics={
                            s: {k: v[index] for k, v in m.items()}
                            for s, m in metrics.items()
                        },
                    )
        summary = dict(
            schema="origin160_student_training/v1",
            lane=lane,
            actions=actions,
            rows=rows,
            train=TRAIN,
            early_stop=EARLY_STOP,
            models=records,
            optimizer_updates=updates,
            inputs=dict(
                train159=sha(OUT159 / "data" / lane / "train.npz"),
                train2=sha(OUT / "data" / lane / "train2.npz") if rows > 2048 else None,
                calibration=sha(OUT159 / "data" / lane / "calibration.npz"),
                test=sha(OUT159 / "data" / lane / "test.npz"),
            ),
            producer_sha256=sha(__file__),
            torch=torch.__version__,
            device=torch.cuda.get_device_name(0),
            cost=dict(
                wall_seconds=time.perf_counter() - t0,
                unit="GPU wall seconds on one device; typed separately from native CPU",
            ),
        )
        (work / "TRAIN160.json").write_text(
            json.dumps(summary, sort_keys=True, indent=1) + "\n"
        )
        work.rename(final_dir)
        done[rows] = len(records)
        print(
            "TRAIN160",
            lane,
            rows,
            len(records),
            f"{summary['cost']['wall_seconds']:.1f}s",
            flush=True,
        )
    return dict(
        lane=lane,
        done=done,
        wall_seconds=time.perf_counter() - wall0,
        process_cpu_seconds=time.process_time() - cpu0,
        gpu_peak_memory_bytes=int(torch.cuda.max_memory_allocated()),
    )


def selector_lane(lane, device):
    final = OUT / "selector" / f"{lane}.json"
    if final.exists():
        return dict(lane=lane, reused=True)
    actions = actions_of(lane)
    t0 = time.perf_counter()
    tr = split_arrays(OUT159 / "data" / lane / "train.npz", actions)
    cal = tensors(
        split_arrays(OUT159 / "data" / lane / "calibration.npz", actions), device
    )
    base = tensors(tr, device)
    raw = dict(
        P=torch.tensor(tr["K"], dtype=torch.float32, device=device),
        V=torch.tensor(tr["KV"], dtype=torch.float32, device=device),
    )
    alphas = SELECTOR["alphas"]
    out = {}
    for width in SELECTOR["widths"]:
        for fraction in SELECTOR["truncation"]:
            models = [(a, s) for a in alphas for s in SEEDS]
            data = dict(
                x=base["x"].expand(len(models), -1, -1),
                mask=base["mask"].expand(len(models), -1, -1),
                P=torch.stack([(1 - a) * base["P"] + a * raw["P"] for a, _ in models]),
                V=torch.stack([(1 - a) * base["V"] + a * raw["V"] for a, _ in models]),
            )
            params, _, steps = train_group(
                width,
                [s for _, s in models],
                data,
                actions,
                device,
                epochs_fraction=fraction,
            )
            loss = measure(params, cal["x"], cal["mask"], cal["P"], cal["V"])["loss"]
            by_alpha = {
                str(a): float(
                    np.mean([loss[i] for i, (b, _) in enumerate(models) if b == a])
                )
                for a in alphas
            }
            out[f"w{width}_T{int(fraction * 100)}"] = dict(
                width=width,
                truncation=fraction,
                steps=steps,
                calibration_loss=by_alpha,
                selected=float(min(by_alpha, key=by_alpha.get)),
            )
    value = dict(
        schema="origin160_truncated_selector/v1",
        lane=lane,
        protocol=SELECTOR,
        train=TRAIN,
        results=out,
        producer_sha256=sha(__file__),
        gpu_wall_seconds=time.perf_counter() - t0,
        inputs=dict(
            train=sha(OUT159 / "data" / lane / "train.npz"),
            calibration=sha(OUT159 / "data" / lane / "calibration.npz"),
        ),
    )
    final.parent.mkdir(parents=True, exist_ok=True)
    final.write_text(json.dumps(value, sort_keys=True, indent=1) + "\n")
    print(
        "SELECTOR160",
        lane,
        {k: v["selected"] for k, v in out.items()},
        f"{value['gpu_wall_seconds']:.1f}s",
        flush=True,
    )
    return dict(lane=lane)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("sweep", "selector"))
    parser.add_argument("--rows", default="512,1024,2048")
    parser.add_argument("--lane", action="append")
    args = parser.parse_args()
    assert torch.cuda.is_available(), "GPU expected"
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    lanes = args.lane or sorted(
        p.name for p in (OUT159 / "data").iterdir() if (p / "GEN159.json").exists()
    )
    t0, c0 = time.perf_counter(), time.process_time()
    results = []
    for lane in lanes:
        if args.command == "sweep":
            results.append(
                sweep_lane(lane, [int(r) for r in args.rows.split(",")], device)
            )
        else:
            results.append(selector_lane(lane, device))
    stamp = time.strftime("%Y%m%dT%H%M%S")
    (RUN / "cost160").mkdir(parents=True, exist_ok=True)
    (RUN / "cost160" / f"train-{args.command}-{stamp}.json").write_text(
        json.dumps(
            dict(
                schema="origin160_command_cost/v1",
                command="train " + args.command,
                rows=args.rows,
                lanes=lanes,
                wall_s=time.perf_counter() - t0,
                process_cpu_s=time.process_time() - c0,
                results=results,
                unit="GPU wall seconds; host process CPU recorded separately",
            ),
            indent=1,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
