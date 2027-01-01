"""Capture dynamic pinned-host copies and the forward pass in a single graph."""

import torch
from .worker_v13 import Worker170
from worker170 import _predict


class Captured(Worker170):
    """Same single-dispatch semantics as Worker170. The blocking D2H closes every use."""

    @torch.inference_mode()
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for tier in self.tiers:
            # The pinned tensors must outlive every replay. The CPU row packer writes
            # through tier.view and the graph owns the only transfer to the device.
            hosts = tier.cpu
            if (
                not all(x.is_pinned() for x in hosts.values())
                or not hosts["tok_mask"].all()
            ):
                raise ValueError("requires pinned dense graph tiers")
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                for k, x in hosts.items():
                    if k != "tok_mask":
                        tier.dev[k].copy_(x, non_blocking=True)
                output = _predict(self.net, tier.dev)
            tier.pinned_inputs = hosts
            tier.cpu = {}
            tier.graph = graph
            tier.output = output
