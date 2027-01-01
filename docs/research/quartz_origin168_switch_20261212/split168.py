"""Exploratory single learner. Keep the policy and terminal supervision on their own boards."""

from model168 import *
import paired168 as follow


def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    db, counts = follow.dataset()
    log = dict(counts=counts, runs=[], kind="fixed_policy_signed_outcome")
    for seed in (168, 169, 170):
        torch.manual_seed(seed)
        net = make(True)
        opt = torch.optim.AdamW(net.parameters(), lr=0.001)
        rng = np.random.default_rng(seed)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for epoch in range(5):
            jobs = []
            for lane, g in db.items():
                ids = rng.permutation(len(g["fixed"]["X"]))
                jobs.extend((lane, ids[i : i + 32]) for i in range(0, len(ids), 32))
            rng.shuffle(jobs)
            for lane, ids in jobs:
                i = torch.as_tensor(ids, device="cuda")
                a, b = [take(db[lane][k], i) for k in ("fixed", "signed")]
                # Two distinct forwards, no cross-board copying of labels.
                policy = -(a["pi"] * net(a)["logits"].log_softmax(-1)).sum(1).mean()
                val = ((net(b)["value"] - b["z"]).square() * b["end"]).mean()
                opt.zero_grad(set_to_none=True)
                (policy + val).backward()
                torch.nn.utils.clip_grad_norm_(
                    net.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        path = RUN / f"split_{seed}.pt"
        torch.save(net.state_dict(), path)
        row = dict(
            seed=seed,
            seconds=elapsed,
            steps=len(jobs) * 5,
            sha256=digest(path),
            **validate(net, db, counts),
        )
        print(seed, row["mse"], row["ce"], elapsed, flush=True)
        log["runs"].append(row)
        (D / "split.json").write_text(json.dumps(log, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
