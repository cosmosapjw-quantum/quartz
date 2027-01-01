"""Matched policy x exact-value controls with zero policy loss on flat roots."""

from contextlib import closing
from collections import defaultdict
import json
import os
from pathlib import Path
from statistics import mean
from . import a5_value as v, a4_model as m, dev_replay as d
from .dev_replay import require, digest, fingerprint

DST = v.ROOT / "train/fit"
ARMS = tuple(f"{mode}-V{switch}" for mode in m.MODES for switch in (0, 1))


def read(p):
    return json.loads(p.read_text())


def configure():
    import torch

    require(
        torch.cuda.is_available()
        and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8",
        "CUDA",
    )
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def masks(b, offset, count, switch):
    require(switch in (0, 1) and 0 <= offset <= offset + count <= len(b["end"]), "mask")
    pi = b["pi"].clone()
    end = b["end"].clone()
    pi[offset : offset + count] = 0
    end[offset : offset + count] = switch
    return dict(b, pi=pi, end=end)


def build(learn):
    train, test, hard, _ = m.h.f.panel()
    train[m.h.f.LANE].extend(r for r, _ in hard)
    cc, labels = m.old.derive(train, hard)
    require(
        labels == read(m.old.ROOT / "fit/labels.json")
        and fingerprint(test) == read(m.a.DOC / "MODEL.json")["test"],
        "base",
    )
    tr, ev = m.split(learn)
    historic, _ = m.prior.split(learn)
    base = {
        k: rr + [m.prior.apply_pi(r, p["CC"]) for r, p in historic.get(k, [])]
        for k, rr in cc["CC"].items()
    }
    frozen = {
        k: rr + [m.prior.apply_pi(r, p["CC"]) for r, p in tr.get(k, [])]
        for k, rr in base.items()
    }
    require(
        fingerprint(frozen) == read(m.a.DOC / "MODEL.json")["training"], "alpha4 inputs"
    )
    full = v.panel()
    require(fingerprint(full) == read(v.DOC / "VALUE.json")["retained"], "panel")
    extra = defaultdict(list)
    held = defaultdict(list)
    seen = set()
    with closing(learn.PlanesEncoder(d.BIN)) as enc:
        for r in full:
            k = r["lane"]
            state = enc.read(k, r["moves"])
            key = learn.symmetry_orbit_key_v174(k, state)
            require(
                key[2] == r["orbit"]
                and key not in seen
                and state["player"] == r["player"]
                and state["legal"] == [i for i, _, _ in r["bounds"]],
                "encoder",
            )
            seen.add(key)
            state.update(lane=k, ply=len(r["moves"]))
            if r["role"] == "eval":
                held[k].append((state, r))
            elif v.width(r) == 0:
                extra[k].append(
                    dict(
                        state,
                        visit_probs=r["visits"],
                        terminal_z=r["value"],
                        finished=True,
                    )
                )
    common = {k: rr + extra[k] for k, rr in base.items()}
    combined, bat = m.prior.pack(learn, common, tr)
    keys = {
        learn.symmetry_orbit_key_v174(k, r) for k, rr in combined.items() for r in rr
    }
    require(
        all(
            learn.symmetry_orbit_key_v174(k, r) not in keys
            for k, rr in held.items()
            for r, _ in rr
        ),
        "contamination",
    )
    require(
        sum(map(len, combined.values())) == 4629
        and sum(map(len, held.values())) == 771,
        "coverage",
    )
    for k, rr in extra.items():
        start = len(base[k])
        b = bat["CC"][k]
        require(
            b["z"][start : start + len(rr)].tolist() == [r["terminal_z"] for r in rr],
            "value targets",
        )

    def arm(name):
        return {
            k: masks(b, len(base[k]), len(extra[k]), int(name[-1]))
            for k, b in bat[name[:2]].items()
        }

    evals = {
        k: (learn.build_batch([x for x, _ in rr]), [r for _, r in rr])
        for k, rr in held.items()
    }
    return (
        combined,
        arm,
        evals,
        ev,
        {k: learn.evaluation_batch(rr) for k, rr in test.items()},
    )


def summarize(xs):
    require(len(xs) > 0, "empty")
    return dict(
        n=len(xs),
        mse=mean((x["v"] - x["y"]) ** 2 for x in xs),
        bias=mean(x["v"] - x["y"] for x in xs),
        regret=mean(x["r"] for x in xs),
        wrong_sign=sum(x["v"] * x["y"] <= 0 and x["y"] != 0 for x in xs),
        decisive=sum(x["y"] != 0 for x in xs),
    )


def scores(net, ev):
    result = []
    for k, (batch, rr) in ev.items():
        logits, val, *_ = net(batch)
        for r, i, p in zip(rr, logits.argmax(1).tolist(), val.tolist(), strict=True):
            q = r["bounds"][i][1]
            result.append(
                dict(
                    lane=k,
                    gid=r["gid"],
                    id=r["orbit"],
                    y=r["value"],
                    v=p,
                    r=r["value"] - q,
                    spread=v.width(r),
                    side=r["player"],
                    ply=len(r["moves"]),
                    passed=k.startswith("othello") and int(k[-1]) ** 2 in r["moves"],
                )
            )
    return result


def main():
    import torch
    from . import dev_learning as learn

    configure()
    require(
        (learn.LR, learn.BATCH_SZ, learn.EPOCHS) == (0.001, 64, 5)
        and digest(d.BIN) == d.BINARY,
        "fixed",
    )
    DST.mkdir()
    combined, arm, ev, pos, ordinary = build(learn)
    _, _, checked = m.h.exact(learn, combined, m.h.verify.PANEL, DST)
    require(checked == read(m.a.DOC / "MODEL.json")["heldout"], "historical")
    batches, evidence = m.real.prepare(learn, read(DST / "kept.json"), m.h.verify.PANEL)
    result = dict(
        **d.DEV,
        source=digest(Path(__file__)),
        protocol=digest(v.DOC / "PROTOCOL.md"),
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        training=fingerprint(combined),
        data=fingerprint(evidence),
        fits=[],
    )
    print("ready", result, flush=True)
    for j, seed in enumerate(m.SEEDS):
        for name in ARMS[2 * j :] + ARMS[: 2 * j]:
            path = DST / f"{seed}-{name}.pt"
            bat = arm(name)
            net, cfg, run = m.train_reader(learn, bat, seed, path)
            fresh = learn.ReaderV13(**cfg)
            fresh.load_state_dict(
                torch.load(path, weights_only=True, map_location="cpu")[
                    "model_state_dict"
                ],
                strict=True,
            )
            require(
                all(
                    torch.equal(x.cpu(), fresh.state_dict()[k])
                    for k, x in net.state_dict().items()
                ),
                "roundtrip",
            )
            del net, bat
            net = fresh.cuda().eval()
            general = learn.predictive_metrics(net, ordinary)
            with torch.inference_mode():
                current = scores(net, ev)
                challenge = m.challenge(net, learn, pos)
                exact, traces = m.real.score(net, batches, 1)
            dest = path.with_suffix(".pred")
            dest.write_text(
                d.encode(
                    dict(
                        current=current,
                        old=traces,
                        challenge=challenge,
                        general=general,
                    )
                )
            )
            gs = traces["gomoku7"]
            losses = [x for x, y in zip(gs["v"], gs["y"], strict=True) if max(y) == -1]
            require(len(losses) == 253, "gomoku controls")
            run.update(
                arm=name,
                seed=seed,
                verified_reload=True,
                old=exact["macro"],
                flat=summarize([r for r in current if not r["spread"]]),
                vary=summarize([r for r in current if r["spread"]]),
                whole=summarize(current),
                hits=challenge["hits"],
                gomoku_sign=sum(x >= 0 for x in losses),
                gomoku_mean=mean(losses),
                prediction=digest(dest),
            )
            result["fits"].append(run)
            print(
                name,
                seed,
                run["steps"],
                run["old"],
                run["flat"]["mse"],
                run["gomoku_sign"],
                flush=True,
            )
            (DST / "partial.json").write_text(d.encode(result))
            del net, fresh
        group = result["fits"][-6:]
        require(
            len({(x["order"], x["initial"], x["steps"]) for x in group}) == 1
            and group[0]["initial"]
            == next(
                r["initial"]
                for r in read(m.a.DOC / "MODEL.json")["fits"]
                if r["seed"] == seed
            ),
            "matched",
        )
    (DST / "MODEL.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
