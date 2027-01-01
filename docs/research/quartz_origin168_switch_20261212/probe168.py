"""Post-registration diagnostic. No rank or outcome selection on test data."""

from model168 import *
import harness168 as h


def soften(c):
    # Monotone spectral map; equivalent to one cubic polynomial on centered slots.
    mu = c.mean(1, keepdim=True)
    x = c - mu
    for _ in range(int(math.log2(c.size(1)))):
        norm2 = x.square().sum((1, 2), keepdim=True)
        x = x - ((x @ x.transpose(1, 2)) @ x) / (3 * norm2.clamp_min(1e-20))
        x = x * (norm2 / x.square().sum((1, 2), keepdim=True).clamp_min(1e-20)).sqrt()
    return mu + x


def gain_controls():
    historical = list(
        h.rows(
            {l: h.OLD / "exp_a_counterfactual166" / f"{l}_cf.jsonl.gz" for l in FAMILY},
            False,
        )
    )
    fresh = list(h.rows({l: RUN / f"{l}_cf.jsonl.gz" for l in FAMILY}, True))
    shrink = h.fit(historical)
    pool = {q: dict(estimate=h.fmean(x["y"] for x in historical)) for q in h.Q}
    raw = {
        q: dict(estimate=h.fmean(x["y"] for x in historical if x["q"] == q))
        for q in h.Q
    }
    reports = {}
    for label, model in [("shrink", shrink), ("raw", raw), ("pooled", pool)]:
        blocks = (
            np.array(
                [
                    [
                        (model[x["q"]]["estimate"] - x["y"]) ** 2 - x["y"] ** 2
                        for x in fresh
                        if x["lane"] == l
                    ]
                    for l in FAMILY
                ]
            )
            .reshape(9, 24, 4)
            .mean(-1)
        )
        rng = np.random.default_rng(168)
        draws = blocks[np.arange(9)[None, :, None], rng.integers(0, 24, (4000, 9, 24))]
        reports[label] = dict(
            boot_delta95=np.quantile(draws.mean((1, 2)), [0.025, 0.975]).tolist(),
            **h.evaluate(fresh, model),
        )
    return reports


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    db, _ = dataset()
    net = make(True).eval()
    net.load_state_dict(torch.load(RUN / "model_168_1_event.pt", weights_only=True))
    results = {}
    for lane, g in db.items():
        b = g["test"]
        net.tr.reflected = False
        plain = net(b)
        net.tr.reflected = True
        ref = net(b)
        cut = net.tr.register_forward_hook(lambda _, inp, out: soften(out))
        broad = net(b)
        cut.remove()
        cut = net.tr.register_forward_hook(
            lambda _, inp, out: out.mean(1, keepdim=True).expand_as(out)
        )
        collapsed = net(b)
        cut.remove()

        def read(a):
            return dict(
                max_dv=(a["value"] - ref["value"]).abs().max().item(),
                mean_policy_tv=(a["logits"].softmax(1) - ref["logits"].softmax(1))
                .abs()
                .sum(-1)
                .mean()
                .item()
                / 2,
                ce=-(a["logits"].log_softmax(1) * b["pi"]).sum(1).mean().item(),
                rank=contrast(a["capsules"])[1].mean().item(),
            )

        report = {
            k: read(a)
            for k, a in [
                ("ref", ref),
                ("plain", plain),
                ("broad", broad),
                ("collapsed", collapsed),
            ]
        }
        assert max(x["max_dv"] for x in report.values()) < 1e-5
        assert report["broad"]["rank"] >= report["ref"]["rank"] - 1e-5
        results[lane] = report
    avg = {}
    for k in report:
        lanes = {l: r[k] for l, r in results.items()}
        avg[k] = {
            field: macro(lanes, field) for field in ["rank", "mean_policy_tv", "ce"]
        }
        avg[k]["max_dv"] = max(r["max_dv"] for r in lanes.values())
    output = dict(
        model=digest(RUN / "model_168_1_event.pt"),
        lanes=results,
        summary=avg,
        controls=gain_controls(),
    )
    print(avg, output["controls"], flush=True)
    (D / "probe.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
