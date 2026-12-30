"""QUARTZ X11. Paired fixed inputs and policy-only intervention for proved faults."""

from pathlib import Path
import gzip
import json
import tempfile
import math
from . import dev_replay as d

DOC = Path(__file__).resolve().parents[2] / "docs/research/quartz-clipr-20261230"
OLD = DOC.with_name("quartz-v13-dev-20261230")
LANE = "gomoku15_omok"
CERT = "05c43154378b791c6f53d5cc37552ac128a5470719f521a1a4bc1dac7e68a00f"
PANEL = d.OUT / "p01/learn/panel-1s4_ui8m"
MODES = ("visit", "mask", "proof")


def checked(row, proof):
    a = row["chosen_idx"]
    d.require(
        proof["chosen"] == a
        and proof["safe"] == [a]
        and a in row["legal"] == proof["legal"]
        and proof["player"] == row["player"]
        and proof["target"] == [[a, 1.0]]
        and set(proof["visited"]) == set(dict(row["visit_probs"]))
        and a not in proof["visited"],
        "proof mismatch",
    )
    return a


def policy(mode, row, proof):
    d.require(mode in MODES, "mode")
    a = checked(row, proof)
    return (
        row["visit_probs"]
        if mode == "visit"
        else ([[a, 1.0]] if mode == "proof" else [])
    )


def panel():
    from . import dev_learning as l

    d.require(d.digest(DOC / "cert.json") == CERT, "certificate")
    cert = json.loads((DOC / "cert.json").read_text())
    d.require(cert["panel"] == d.digest(PANEL / "panel.json"), "training provenance")
    train, test, audit = l.prepare(PANEL, True)
    d.require(
        audit == json.loads((OLD / "sensitivity.json").read_text())["audit"],
        "panel change",
    )
    train = train[d.A]
    cases = {(r["role"], r["gid"], r["arm"], r["ply"]): r for r in cert["cases"]}
    special = {"train": [], "eval": []}
    with gzip.open(PANEL / (LANE + ".jsonl.gz"), "rt") as f:
        for p in map(json.loads, f):
            for g in p["games"]:
                for r in g["rows"]:
                    if r["chosen_idx"] in dict(r["visit_probs"]):
                        continue
                    c = cases.pop((p["role"], p["gid"], g["arm"], r["ply"]))
                    d.require(
                        g["arm"] == d.A and c["history"] == g["moves"][: r["ply"]],
                        "history",
                    )
                    checked(r, c)
                    special[p["role"]].append((r, c))
    tr, ev = special["train"], special["eval"]
    d.require(not cases and (len(tr), len(ev)) == (9, 6), "incomplete")
    training = train[LANE] + [r for r, c in tr]
    evaluation = test[LANE] + [r for r, c in ev]
    l.Exclusion(LANE, evaluation).batch(training, lambda _: None)
    l.Exclusion(LANE, training).batch(evaluation, lambda _: None)
    return train, test, tr, ev


def main():
    import torch
    from . import dev_learning as l

    train, test, tr, ev = panel()
    dst = Path(tempfile.mkdtemp(dir=d.OUT / "fusion/reader"))
    print(dst, flush=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rep = dict(
        **d.DEV,
        cert=CERT,
        panel=d.digest(PANEL / "panel.json"),
        source=d.digest(Path(__file__)),
        trainer=d.digest(Path(l.__file__)),
        train=d.fingerprint(train),
        test=d.fingerprint(test),
        n_train=sum(map(len, train.values())) + len(tr),
        n_eval=sum(map(len, test.values())),
        heldout=6,
        seeds=l.INIT_SEEDS,
        lr=l.LR,
        batch=l.BATCH_SZ,
        epochs=l.EPOCHS,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        fits=[],
    )
    (dst / "design.json").write_text(d.encode(rep))
    ordinary = {k: l.evaluation_batch(rows) for k, rows in test.items()}
    hard = l.build_batch([dict(r, visit_probs=c["target"]) for r, c in ev])
    source = {
        k: l.build_batch(rows + ([r for r, c in tr] if k == LANE else []))
        for k, rows in train.items()
    }
    old = source[LANE]["pi"].clone()
    gold = l.build_batch([dict(r, visit_probs=policy("proof", r, c)) for r, c in tr])[
        "pi"
    ]
    target = torch.zeros_like(old[-9:])
    target[:, : gold.shape[1]] = gold
    d.require(
        (target * old[-9:]).sum().item() == 0 and target.sum().item() == 9,
        "not disjoint",
    )
    for i, seed in enumerate(l.INIT_SEEDS):
        for mode in MODES[i:] + MODES[:i]:
            source[LANE]["pi"].copy_(old)
            if mode != "visit":
                # Zero pi removes that CE term only. Minibatch denominator and value loss stay unchanged.
                source[LANE]["pi"][-9:] = target if mode == "proof" else 0.0
            path = dst / f"{mode}-{seed}.pt"
            rec = l.fit_masked(
                source,
                ordinary,
                mode="matched_mean",
                use_se=True,
                use_transformer=True,
                seed=seed,
                batch_order_seed=seed,
                save_path=path,
            )
            d.require(d.digest(path) == rec["ckpt_sha256"], "checkpoint")
            m = l.ReaderV13(mode="matched_mean", use_se=True, use_transformer=True)
            m.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=True)[
                    "model_state_dict"
                ],
                strict=True,
            )
            m.cuda().eval()
            audit = l.predictive_metrics(m, ordinary)
            for k in ("macro_ce", "macro_mse"):
                d.require(
                    math.isclose(audit[k], rec["metrics"][k], abs_tol=1e-6),
                    "reload drift",
                )
            with torch.inference_mode():
                lp = m(hard)[0].log_softmax(1)
                logps = (lp * hard["pi"]).sum(1)
                rank = 1 + ((lp > logps[:, None]) & hard["M"]).sum(1)
                hits = (lp.argmax(1) == hard["pi"].argmax(1)).sum().item()
                rec.update(
                    treatment=mode,
                    verified_reload=True,
                    rank=rank.tolist(),
                    hits=hits,
                    proof_ce=-float(logps.mean()),
                    prob=logps.exp().tolist(),
                )
            del m
            rep["fits"].append(rec)
            (dst / "partial.json").write_text(d.encode(rep))
            print(seed, mode, rec["steps"], hits, rec["proof_ce"], flush=True)
    d.require(
        len({r["steps"] for r in rep["fits"]}) == 1 and len(rep["fits"]) == 9, "fits"
    )
    (dst / "reader.json").write_text(json.dumps(rep, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
