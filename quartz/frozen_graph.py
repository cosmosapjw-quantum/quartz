"""Opt-in predictor for the Quartz batch interfaces and the CLIPR lane.

Initialize before other CUDA work starts in this process. Only deterministic
FP32 inference modules with a (logits, scalar values) return type and a
static forward pass are supported. One copy per set of frozen weights.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import threading
import time

import numpy as np


class FrozenPredictor:
    """Private eval snapshot. Empty sizes select eager. Misses also use eager."""

    def __init__(self, model, device, shape, actions, *, sizes=()):
        import torch

        sizes = tuple(sizes)
        shape = tuple(shape)
        if (len(shape) != 3 or any(type(n) is not int or n <= 0 for n in (*shape, actions))
                or any(type(n) is not int or n <= 0 for n in sizes)
                or len(set(sizes)) != len(sizes)):
            raise ValueError("expected a C,H,W shape, action count and unique positive sizes")
        if any(m.training for m in model.modules()):
            raise ValueError("use an evaluation model")
        if any(t.is_floating_point() and t.dtype != torch.float32
               for t in (*model.parameters(), *model.buffers())):
            raise ValueError("only FP32 inference is supported")
        self.shape = shape
        self.actions = actions
        self._torch = torch
        self._device = torch.device(device)
        if self._device.type not in ("cpu", "cuda"):
            raise ValueError("device must be CPU or CUDA")
        if sizes and (self._device.type != "cuda" or torch.version.hip or not torch.cuda.is_available()):
            raise ValueError("captured sizes require NVIDIA CUDA")
        if self._device.type == "cuda" and self._device.index is None:
            self._device = torch.device("cuda", torch.cuda.current_device())
        self._model = deepcopy(model).to(self._device).eval().requires_grad_(False)
        self._slots = {}
        self._lock = threading.Lock()
        self._hits = Counter()
        self._eager = Counter()
        self.capture_ns = 0
        self.extra_allocated = 0
        if sizes:
            self._capture(sizes)

    def _forward(self, x, mask):
        t = self._torch
        logits, values = self._model(x)
        if logits.shape != mask.shape or values.shape != (x.size(0),):
            raise ValueError("expected [B,A] logits and [B] values")
        if logits.dtype != t.float32 or values.dtype != t.float32:
            raise ValueError("FP32 output required")
        probs = t.softmax(logits.masked_fill(~mask, -t.inf), dim=1)
        return t.cat((values[:, None], probs), dim=1)

    def _capture(self, sizes):
        t = self._torch
        with t.inference_mode(), t.cuda.device(self._device), t.autocast("cuda", enabled=False):
            t.cuda.synchronize(self._device)
            before = t.cuda.memory_allocated(self._device)
            start = time.monotonic_ns()
            stream = t.cuda.Stream(device=self._device)
            with t.cuda.stream(stream):
                for size in sizes:
                    x = t.zeros((size, *self.shape), dtype=t.float32, device=self._device)
                    mask = t.ones((size, self.actions), dtype=t.bool, device=self._device)
                    for _ in range(3):
                        self._forward(x, mask)
                    stream.synchronize()
                    graph = t.cuda.CUDAGraph()
                    with t.cuda.graph(graph, stream=stream):
                        y = self._forward(x, mask)
                    self._slots[size] = (x, mask, graph, y)
            stream.synchronize()
            self.capture_ns = time.monotonic_ns() - start
            self.extra_allocated = t.cuda.memory_allocated(self._device) - before

    def stats(self):
        with self._lock:
            return dict(replay=dict(self._hits), eager=dict(self._eager),
                        capture_ns=self.capture_ns, extra_allocated=self.extra_allocated)

    def predict(self, batch, legal=None):
        """Return arrays owning their data, including after repeated replays."""
        t = self._torch
        a = np.ascontiguousarray(batch, dtype=np.float32)
        if a.ndim != 4 or a.shape[1:] != self.shape or len(a) == 0 or not np.isfinite(a).all():
            raise ValueError("expected a finite nonempty batch of the configured shape")
        n = len(a)
        m = (np.ones((n, self.actions), dtype=np.bool_) if legal is None
             else np.ascontiguousarray(legal))
        if m.shape != (n, self.actions) or m.dtype != np.bool_ or not m.any(axis=1).all():
            raise ValueError("expected a nonempty Boolean legal set per position")
        x, mask = (t.from_numpy(v if v.flags.writeable else v.copy()) for v in (a, m))
        with self._lock, t.inference_mode(), t.autocast(self._device.type, enabled=False):
            if n in self._slots:
                static_x, static_mask, graph, y = self._slots[n]
                static_x.copy_(x)
                static_mask.copy_(mask)
                graph.replay()
                self._hits[n] += 1
            else:
                y = self._forward(x.to(self._device), mask.to(self._device))
                self._eager[n] += 1
            result = y.cpu().numpy()
            probs, values = result[:, 1:].copy(), result[:, 0].copy()
        if (not np.isfinite(result).all() or np.any(probs[~m] != 0)
                or not np.allclose(probs.sum(axis=1), 1.0, rtol=0, atol=2e-6)):
            raise RuntimeError("invalid evaluator output")
        return probs, values
