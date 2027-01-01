"""Post-hoc ablation on identical inputs. Reuse primary short-only eligibility."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import os
import socket
import tempfile
from . import jan_tree as g
from .jan_tree import d, t, j, o, Meter

PRIMARY = g.ROOT / "tree/tmpr85d62b8"
MODELS = ("Gen2-174", "Combo171")


class Likelihood(j.Allocator):
    def __init__(self, n, cal):
        super().__init__("reopen", n, cal)
        self.bank.update = self.update

    def update(self, quote, flip):
        self.bank.w *= quote if flip else 1 - quote
        self.bank.w /= self.bank.w.sum()
        self.bank.n += 1


def primary(k):
    manifest = json.loads((PRIMARY / "manifest.json").read_text())
    old = PRIMARY / (k + ".jsonl")
    d.require(d.digest(old) == manifest["lanes"][k]["raw"], "primary hash")
    with old.open() as f:
        for line in f:
            z = json.loads(line)
            if z["kind"] != "short":
                break
            yield z


def lane(sess, listener, pool, k, rows, cal, log, model):
    original = model == MODELS[0]
    modes = ("likelihood",) if original else (*j.MODES, "likelihood")
    old = primary(k)
    targets = []
    for r in rows:
        if original:
            a = next(old)
            d.require(a["i"] == r["i"] and a["lane"] == k, "alignment")
            z = a["actual"]
        else:
            z = g.measure(sess, k, r, 2)["actual"]
            t.log(log, dict(kind="short", lane=k, i=r["i"], actual=z))
        if g.eligible(z):
            targets.append((r, z))
    n = len(targets) // 2 * 2
    d.require(n > 0, "empty")
    policies = {
        m: Likelihood(n, cal) if m == "likelihood" else j.Allocator(m, n, cal)
        for m in modes
    }
    for i, (r, pre) in enumerate(targets[:n]):
        for ix in range(len(modes)):
            m = modes[(ix + i) % len(modes)]
            a = g.measure(sess, k, r, 10, pool, listener, policies[m])
            t.log(log, dict(kind=m, lane=k, i=r["i"], **a))
            d.require(t.same(a["short"], pre), "prefix differs")
    if not original:
        for r, _ in targets[:n]:
            z = g.measure(sess, k, r, 10)["actual"]
            t.log(log, dict(kind="long", lane=k, i=r["i"], actual=z))
            d.require(z["blocks"] == 10 and z["sims_total"] == 160, "invalid long")
    return n


def main():
    import torch
    from .worker_v13 import load_checkpoint_file
    from .arena_adapter import PairedArenaSession

    torch.set_num_threads(1)
    exe = Path(os.environ["BIN"])
    inv = d.load_assets()
    lanes = g.inputs()
    cal = j.training()
    old = json.loads((PRIMARY / "manifest.json").read_text())
    d.require(
        d.digest(exe) == old["binary"]
        and d.digest(g.BASE) == old["base"]
        and d.digest(Path(g.__file__)) == old["source"]
        and d.digest(Path(j.__file__)) == old["policy"],
        "drift",
    )
    for model in MODELS:
        path = d.MODELS[model]
        shared = load_checkpoint_file(d.ASSETS / "models" / path)
        out = Path(tempfile.mkdtemp(prefix=model + "-", dir=g.ROOT / "replica"))
        print(out, flush=True)
        manifest = dict(
            old,
            extra=d.digest(Path(__file__)),
            primary=d.digest(PRIMARY / "manifest.json"),
            device=torch.cuda.get_device_name(),
            checkpoint=inv["models"][path],
            model=model,
            lanes={},
        )
        with (
            tempfile.TemporaryDirectory() as td,
            socket.socket(socket.AF_UNIX) as listener,
            ThreadPoolExecutor(1) as pool,
        ):
            sock = str(Path(td) / "live")
            o.bind_serial(listener, sock)
            for k in g.LANES:
                obs = "obs_lofgo_no_" + d.GAMES[k] + "_plastic_ctm.bin"
                p = out / (k + ".jsonl")
                with (
                    closing(
                        PairedArenaSession(
                            lane=k,
                            rc_bin=exe,
                            ref_bin=g.BASE,
                            ref_protocol="v13",
                            ckpt_path=d.ASSETS / "models" / path,
                            obs_path=d.ASSETS / "observers" / obs,
                            shared_model=shared,
                            warmup_requests=0,
                            rc_env={"QUARTZ_TREE_PROBE": sock},
                        )
                    ) as sess,
                    p.open("x") as log,
                ):
                    d.require(
                        sess.ckpt_sha == manifest["checkpoint"]
                        and sess.obs_sha == inv["observers"][obs],
                        "checkpoint",
                    )
                    for gs in (sess.rc_gs, sess.ref_gs):
                        gs.worker = Meter(gs.worker)
                    n = lane(sess, listener, pool, k, lanes[k], cal, log, model)
                    print(k, n, flush=True)
                manifest["lanes"][k] = dict(
                    n=n, observer=inv["observers"][obs], raw=d.digest(p)
                )
        manifest["peak_mib"] = torch.cuda.max_memory_reserved() / 2**20
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        del shared


if __name__ == "__main__":
    main()
