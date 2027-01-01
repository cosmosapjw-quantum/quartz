"""Opt-in exact evaluator memory for frozen serial CPU Gomoku7 research.

This stores responses, not MCTS statistics. Logical calls remain unchanged.
Each object owns one model and one side/game. Full input bytes are the key.
"""

from __future__ import annotations

import base64
import hashlib
import time
import weakref
import zlib
from collections import OrderedDict
import numpy as np

SHAPE = (1, 17, 7, 7)
CAPACITY = 128


def mask(v):
    return int.from_bytes(
        np.packbits(
            np.asarray(v, dtype=np.uint8).reshape(-1), bitorder="little"
        ).tobytes(),
        "little",
    )


def absolute_masks(x):
    a = x.reshape(17, 49)
    assert np.all((a == 0) | (a == 1)) and np.all(a[16] == a[16, 0])
    p, q = mask(a[0]), mask(a[1])
    assert not p & q
    return (p, q) if a[16, 0] == 1 else (q, p)


def root_masks(board):
    b = np.asarray(board)
    return mask(b == 1), mask(b == -1)


def contains(sup, sub):
    return (sup[0] & sub[0] == sub[0]) and (sup[1] & sub[1] == sub[1])


def state_sha(model):
    h = hashlib.sha256()
    for name, t in model.state_dict().items():
        h.update(repr((name, tuple(t.shape), str(t.dtype))).encode() + b"\0")
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _versions(model):
    return tuple(
        (name, t.data_ptr(), t._version, tuple(t.shape), str(t.dtype))
        for name, t in list(model.named_parameters()) + list(model.named_buffers())
    )


def _b64(raw):
    return base64.b64encode(raw).decode("ascii")


class Memo126:
    """0 trace-only; 1 per-search; 2 game LRU; 3 game reachable LRU."""

    def __init__(self, model, checkpoint_sha, mode, capacity=CAPACITY):
        import torch

        assert mode in (0, 1, 2, 3) and capacity > 0
        assert not hasattr(model, "predict") and not any(
            m.training for m in model.modules()
        )
        self.model = weakref.ref(model)
        self.identity = dict(
            checkpoint_sha=checkpoint_sha,
            state_sha=state_sha(model),
            model_class=type(model).__qualname__,
            torch=str(torch.__version__),
            device="cpu",
            dtype="float32",
            batch_shape=list(SHAPE),
            threads=torch.get_num_threads(),
            mkldnn=bool(torch.backends.mkldnn.enabled),
        )
        assert self.identity["threads"] == 1
        self.versions = _versions(model)
        self.mode = mode
        self.capacity = capacity
        self.store = OrderedDict()
        self.turn = -1
        self.root = (0, 0)
        self.events = []
        self.active = False

    def reset_game(self):
        assert not self.active
        self.store.clear()
        self.turn = -1
        self.root = (0, 0)

    def verify_model(self):
        m = self.model()
        assert m is not None and _versions(m) == self.versions
        assert not any(x.training for x in m.modules())
        assert state_sha(m) == self.identity["state_sha"]

    def begin(self, board, turn):
        assert not self.active and turn > self.turn
        model = self.model()
        assert model is not None and _versions(model) == self.versions
        assert not any(x.training for x in model.modules())
        new = root_masks(board)
        assert contains(new, self.root)
        self.root = new
        self.turn = turn
        self.events = []
        self.evicted = 0
        self.before = len(self.store)
        tick = time.perf_counter_ns()
        if self.mode == 1:
            self.store.clear()
        if self.mode == 3:
            for k in list(self.store):
                if not contains(self.store[k][2], new):
                    del self.store[k]
        self.pruned = self.before - len(self.store)
        self.prune_ns = time.perf_counter_ns() - tick
        self.peak = len(self.store)
        self.active = True

    def lookup(self, model, device, x):
        import torch

        assert self.active and model is self.model() and str(device) == "cpu"
        assert torch.get_num_threads() == 1 and not torch.is_autocast_enabled("cpu")
        assert bool(torch.backends.mkldnn.enabled) == self.identity["mkldnn"]
        assert x.shape == SHAPE and x.dtype == np.float32 and x.flags.c_contiguous
        k = x.tobytes()
        m = absolute_masks(x)
        assert contains(m, self.root)
        if k in self.store:
            p, v, masks, origin = self.store[k]
            assert masks == m
            self.store.move_to_end(k)
            self._event(k, p, v, m, origin, True)
            return (k, m), (p.copy(), v.copy())
        return (k, m), None

    def _event(self, k, p, v, masks, origin, hit):
        self.events.append(
            dict(
                input=_b64(zlib.compress(k, 1)),
                policy=_b64(p.tobytes()),
                value=_b64(v.tobytes()),
                value_shape=list(v.shape),
                masks=list(masks),
                origin=list(origin),
                hit=hit,
            )
        )

    def finish(self, key, p, v):
        k, m = key
        assert p.shape == (1, 49) and v.size == 1 and p.dtype == v.dtype == np.float32
        assert np.all(np.isfinite(p)) and np.all(np.isfinite(v))
        origin = (self.turn, len(self.events))
        self._event(k, p, v, m, origin, False)
        if self.mode:
            self.store[k] = (p.copy(), v.copy(), m, origin)
            self.store.move_to_end(k)
            while len(self.store) > self.capacity:
                self.store.popitem(last=False)
                self.evicted += 1
        self.peak = max(self.peak, len(self.store))

    def end(self):
        assert self.active
        self.active = False
        return dict(
            mode=self.mode,
            turn=self.turn,
            root=list(self.root),
            before=self.before,
            pruned=self.pruned,
            prune_ns=self.prune_ns,
            evicted=self.evicted,
            size=len(self.store),
            peak=self.peak,
            capacity=self.capacity,
            events=self.events,
        )
