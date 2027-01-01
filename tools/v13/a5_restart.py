"""Two-process, bounded replay of the chess pilot. No new games or Elo updates."""

from contextlib import closing
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import a5_chess as c
from .dev_replay import digest, fingerprint, require

PILOT = "975473cff6ef9b7ba83794060bec7fb7875a95bffce476ea190adf80a4dea9c2"
MID = 9
SOURCE = c.ROOT / "pilot"


def install(path, write):
    """Publish complete bytes only. The caller holds the single-writer lease."""
    require(not path.exists(), "occupied output")
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    d = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(d)
    finally:
        os.close(d)


def publish(path, data):
    raw = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()
    install(path, lambda stream: stream.write(raw))


def exact(x):
    """A typed fingerprint that distinguishes negative zero and reordered tensors."""
    import torch

    if isinstance(x, torch.Tensor):
        t = x.detach().cpu().contiguous()
        return [
            "tensor",
            str(t.dtype),
            list(t.shape),
            sha256(t.numpy().tobytes()).hexdigest(),
        ]
    if isinstance(x, dict):
        return [
            "map",
            [[str(k), exact(v)] for k, v in sorted(x.items(), key=lambda p: str(p[0]))],
        ]
    if isinstance(x, (list, tuple)):
        return [type(x).__name__, [exact(v) for v in x]]
    return [type(x).__name__, x]


def load_rows(learn, pilot):
    ops = c.tr.read(c.arena.OPS)
    require(
        fingerprint(ops) == c.tr.read(c.v.DOC / "VALUE.json")["openings"], "opening"
    )
    games = []
    for section in ("opponent", "self"):
        part = []
        for i, seat in c.schedule(section):
            with gzip.open(SOURCE / f"{section}-{i}-{seat}.gz", "rt") as fp:
                part.append(json.load(fp))
        require(fingerprint(part) == pilot["records"][section]["games"], "roster")
        games += part
    with closing(learn.PlanesEncoder(c.d.BIN)) as enc:
        rows, _, mix = c.gather(games, enc, ops["chess"], learn)
    fit = pilot["fit"]
    require(
        len(rows) == fit["rows"] == 1093
        and mix == fit["target_mix"]
        and fingerprint(rows) == fit["inputs"],
        "row identity",
    )
    return rows


def check_progress(step, losses, order, fit):
    require(
        type(step) is int and step in (MID, fit["steps"]) and len(losses) == step,
        "step",
    )
    require(
        fingerprint(order) == fit["order"]
        and sorted(order) == list(range(fit["rows"])),
        "shuffle",
    )
    require(fingerprint(losses) == fingerprint(fit["losses"][:step]), "loss divergence")


def state(net, optimizer, order, losses):
    import torch

    return dict(
        model=net.state_dict(),
        optimizer=optimizer.state_dict(),
        order=order.cpu(),
        losses=losses,
        step=len(losses),
        cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all(),
    )


def main():
    import torch
    from . import dev_learning as learn
    from .l02_architectures import take

    root = c.v.ROOT / "restart" / os.environ["A5_ATTEMPT"]
    require(
        root.parent == c.v.ROOT / "restart" and root.name not in (".", ".."), "attempt"
    )
    phase = os.environ["A5_PHASE"]
    require(phase in ("first", "second"), "phase")
    if phase == "first":
        root.mkdir()
    snap = root / "step9.pt"
    manifest = root / "step9.json"
    c.tr.configure()
    torch.set_num_threads(1)
    require(
        digest(SOURCE / "PILOT.json") == PILOT
        and digest(c.v.DOC / "PILOT.json") == PILOT,
        "pinned pilot",
    )
    pilot = c.tr.read(SOURCE / "PILOT.json")
    fit = pilot["fit"]
    path = c.arena.paths()["TR"][0]
    require(
        fit == c.tr.read(SOURCE / "fit.json")
        and fit["steps"] == 18
        and fit["parent"] == digest(path)
        and fit["child"] == digest(SOURCE / "gen1.pt")
        and digest(Path(c.__file__)) == pilot["source"],
        "evidence",
    )
    rows = load_rows(learn, pilot)
    binding = dict(
        pilot=PILOT,
        source=digest(Path(__file__)),
        inputs=fit["inputs"],
        parent=fit["parent"],
        order=fit["order"],
        rows=len(rows),
        batch=learn.BATCH_SZ,
        lr=learn.LR,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
    )
    init = torch.load(path, map_location="cpu", weights_only=True)
    torch.manual_seed(4109201 if phase == "first" else 0)
    net = learn.ReaderV13()
    net.load_state_dict(init["model_state_dict"], strict=True)
    net.train().cuda()
    optim = torch.optim.AdamW(net.parameters(), lr=learn.LR)
    batch = learn.build_batch(rows)
    stop = MID if phase == "first" else 18
    if phase == "first":
        order = torch.randperm(len(rows), device="cuda")
        losses = []
    else:
        ticket = c.tr.read(manifest)
        require(
            ticket["pid"] != os.getpid()
            and ticket["binding"] == binding
            and ticket["bytes"] == digest(snap),
            "receipt",
        )
        payload = torch.load(snap, map_location="cpu", weights_only=True)
        require(
            payload["step"] == MID
            and fingerprint(exact(payload)) == ticket["semantic"],
            "snapshot",
        )
        net.load_state_dict(payload["model"], strict=True)
        optim.load_state_dict(payload["optimizer"])
        order = payload["order"].cuda()
        losses = list(payload["losses"])
        torch.set_rng_state(payload["cpu"])
        torch.cuda.set_rng_state_all(payload["cuda"])
        require(
            fingerprint(exact(state(net, optim, order, losses))) == ticket["semantic"],
            "restore",
        )
        check_progress(MID, losses, order.tolist(), fit)
    for indices in order.split(learn.BATCH_SZ)[len(losses) : stop]:
        b = take(batch, indices)
        logits, values, *_ = net(b)
        loss = (
            -(b["pi"] * logits.log_softmax(1)).sum(1) + (values - b["z"]).square()
        ).mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
        losses.append(loss.item())
    check_progress(stop, losses, order.tolist(), fit)
    require(
        optim.state and all(x["step"].item() == stop for x in optim.state.values()),
        "optimizer progress",
    )
    if phase == "first":
        s = state(net, optim, order, losses)
        install(snap, lambda f: torch.save(s, f))
        publish(
            manifest,
            dict(
                binding=binding,
                pid=os.getpid(),
                bytes=digest(snap),
                semantic=fingerprint(exact(s)),
                components={k: fingerprint(exact(v)) for k, v in s.items()},
                optimizer_slots=len(optim.state),
            ),
        )
        print("saved", stop, digest(snap))
        return
    target = torch.load(SOURCE / "gen1.pt", map_location="cpu", weights_only=True)
    actual = dict(model_state_dict=net.state_dict(), cfg=init["cfg"])
    observed, expected = fingerprint(exact(actual)), fingerprint(exact(target))
    equal = [
        k
        for k, t in net.state_dict().items()
        if exact(t) == exact(target["model_state_dict"][k])
    ]
    require(
        observed == expected and len(equal) == len(net.state_dict()), "final mismatch"
    )
    out = dict(
        **c.d.DEV,
        first=ticket,
        second_pid=os.getpid(),
        step=MID,
        steps=stop,
        losses=losses,
        original_checkpoint=fit["child"],
        restored_state_matches=True,
        target_hash=expected,
        resumed_hash=observed,
        equal_tensors=len(equal),
        elements=sum(t.numel() for t in net.state_dict().values()),
        optimizer_slots=len(optim.state),
    )
    publish(root / "RESTART.json", out)
    print("verified", observed, len(equal), len(losses))


if __name__ == "__main__":
    main()
