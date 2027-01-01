"""Post-hoc matched capacity ablation on frozen data panels."""

from training169 import *


def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    original = json.loads((D / "training.json").read_text())
    out = dict(
        comparator="normalized mean projection, trainable d by d, same zero start",
        runs=[],
    )
    for p in (0, 1):
        db, ledger = data(p)
        assert ledger == original["counts"][str(p)]
        for seed in SEEDS:
            for src in ("fixed", "signed") if (p + seed) % 2 else ("signed", "fixed"):
                row = train(p, seed, src, 2, db, ledger)
                ref = next(
                    r
                    for r in original["runs"]
                    if (r["panel"], r["seed"], r["source"], r["moment"])
                    == (p, seed, src, True)
                )
                assert (
                    row["trainable"] == ref["trainable"]
                    and row["steps"] == ref["steps"]
                )
                out["runs"].append(row)
                out["reserved_MiB"] = torch.cuda.max_memory_reserved() / 2**20
                (D / "control.json").write_text(
                    json.dumps(out, indent=2, allow_nan=False) + "\n"
                )
        del db


if __name__ == "__main__":
    main()
