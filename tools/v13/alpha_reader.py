"""Inference-only ReaderV13 for the matched-mean, direct-action architecture.

Keep the trained modules and FP32 reduction order. Drop the unused Q prediction
and baseline value. In local_mod mode SE changes only local actions, so the
capsules shared by the value and the global action branches are unchanged.
"""

import math
import torch
from .models_v13 import Q


class Inference(torch.nn.Module):
    def __init__(self, reader):
        super().__init__()
        q = reader.core
        if (
            reader.training
            or reader.mode != "matched_mean"
            or not q.use_direct
            or q.adaptive_k
            or not q.use_transformer
            or q.se.mode != "local_mod"
            or not reader.use_transformer
        ):
            raise ValueError("requires the frozen matched-mean direct SE reader")
        self.reader = reader
        self.eval()

    def forward(self, b):
        if self.training or self.reader.training:
            raise RuntimeError("inference only")
        q = self.reader.core
        x, mask, g = b["X"], b["tok_mask"], b["G"]
        batch, n, _ = x.shape
        h = q.stem(x, b["E"], g, mask)
        query = q.caps_q(g).view(batch, q.K, q.d)
        scale = math.sqrt(q.d)
        scores = torch.bmm(query, q.k_proj(h).transpose(1, 2)) / scale
        att = scores.masked_fill(~mask.unsqueeze(1), -1e9).softmax(-1)
        c = q.tr(Q.squash(torch.bmm(att, q.v_proj(h))))
        mean = c.mean(1)
        rel = mean / (mean.abs().mean(-1, keepdim=True) + 1e-8)
        value = q.val_head(torch.cat((mean + self.reader.delta(rel), g), 1)).squeeze(-1)
        padded = torch.cat((h, h.new_zeros(batch, 1, q.d)), 1)

        def gather(idx):
            safe = idx.masked_fill(idx < 0, n)
            return padded.gather(1, safe.unsqueeze(-1).expand(-1, -1, q.d))

        src, dst = gather(b["A_src"]), gather(b["A_dst"])
        a = q.a_src(src) + q.a_dst(dst) + q.a_type(b["A_type"]) + q.a_g(g).unsqueeze(1)
        p = (torch.bmm(q.g_q(a), q.g_k(c).transpose(1, 2)) / scale).softmax(-1)
        global_a = torch.bmm(p, q.g_v(c))
        local = q.loc_mlp(torch.cat((a, dst - src), -1))
        gain = 1.0 + q.se.gamma * torch.tanh(q.se.fc(mean)).unsqueeze(1)
        parts = (a, global_a, local * gain, g.unsqueeze(1).expand(-1, a.shape[1], -1))
        logits = (
            q.logit_head(torch.cat(parts, -1)).squeeze(-1).masked_fill(~b["M"], -1e9)
        )
        return dict(logits=logits, value=value, capsules=c)
