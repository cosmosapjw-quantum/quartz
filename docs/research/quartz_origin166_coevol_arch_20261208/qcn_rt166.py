#!/usr/bin/env python3
"""Origin166 Game-Agnostic GPU Neural Architectures: Quick-CapsNet Relational Transformer (QCN-RT)
and 6 Controlled Ablation Baselines across All 7 Game Families.

Unified state representation S = (X, E, G, A_src, A_dst, A_type, M):
  - X: (B, N, 16) entity/cell tokens
  - E: (B, N, N) discrete pairwise topology relations in {0..5}
  - G: (B, 16) global rule, komi, parity, history, and geometry descriptors
  - A_src, A_dst: (B, L) token indices in [-1, N-1] (-1 = null/global)
  - A_type: (B, L) structural action type in {0..7}
  - M: (B, L) boolean legality & padding mask (illegal moves strictly masked to -1e9 -> 0.0 prob)

All 7 matched-scale (~0.55M-0.90M params) variants:
  1. resnet_se         : AlphaZero ResNet-SE baseline
  2. token_transformer : Dense O(N^2) Token Transformer (no capsule bottleneck)
  3. qcn_only          : Quick-CapsNet reduced primary capsules + routing (no Transformer / direct readout)
  4. qcn_rt_global     : QCN-RT K=16 + Capsule Transformer (global readout only, no direct local readout)
  5. qcn_rt_direct     : QCN-RT K=16 + Capsule Transformer + Legal-Action Direct Readout
  6. qcn_rt_direct_se  : QCN-RT-Direct + identity-initialized Generalized Capsule SE (channel/group/local_mod)
  7. qcn_rt_adaptive_k : Spectral-entropy adaptive capsule truncation (K_active in {8,16}) + Direct Readout
"""

import math
from functools import lru_cache

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D_X = 16
D_G = 16
N_REL = 6
N_ATYPES = 8

LANE_META = {
    "tictactoe": dict(
        fam=0, rows=3, cols=3, komi=0.0, has_pass=0.0, max_ply=9.0, grid_type="sq"
    ),
    "othello6": dict(
        fam=1, rows=6, cols=6, komi=0.0, has_pass=1.0, max_ply=40.0, grid_type="sq"
    ),
    "othello8": dict(
        fam=1, rows=8, cols=8, komi=0.0, has_pass=1.0, max_ply=64.0, grid_type="sq"
    ),
    "gravity_connect4": dict(
        fam=2, rows=6, cols=7, komi=0.0, has_pass=0.0, max_ply=42.0, grid_type="grav"
    ),
    "hex5": dict(
        fam=3, rows=5, cols=5, komi=0.0, has_pass=0.0, max_ply=25.0, grid_type="hex"
    ),
    "chess": dict(
        fam=4, rows=8, cols=8, komi=0.0, has_pass=0.0, max_ply=80.0, grid_type="chess"
    ),
    "gomoku7": dict(
        fam=5, rows=7, cols=7, komi=0.0, has_pass=0.0, max_ply=49.0, grid_type="sq"
    ),
    "gomoku15_omok": dict(
        fam=5, rows=15, cols=15, komi=0.0, has_pass=0.0, max_ply=90.0, grid_type="sq"
    ),
    "go9_cn": dict(
        fam=6, rows=9, cols=9, komi=1.0, has_pass=1.0, max_ply=90.0, grid_type="sq"
    ),
}


@lru_cache(maxsize=32)
def build_topology_matrix(lane):
    m = LANE_META[lane]
    R, C = m["rows"], m["cols"]
    N = R * C
    E = np.zeros((N, N), dtype=np.int64)
    gtype = m["grid_type"]
    for i in range(N):
        r1, c1 = divmod(i, C)
        E[i, i] = 1  # self
        for j in range(N):
            if i == j:
                continue
            r2, c2 = divmod(j, C)
            dr, dc = r2 - r1, c2 - c1
            adr, adc = abs(dr), abs(dc)
            if gtype == "hex":
                if (dr, dc) in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    E[i, j] = 2
                elif (dr, dc) in ((1, -1), (-1, 1)):
                    E[i, j] = 3
                elif adr <= 2 and adc <= 2 and (dr == 0 or dc == 0 or dr == -dc):
                    E[i, j] = 4
            elif gtype == "grav":
                if adr + adc == 1:
                    E[i, j] = 2
                elif adr == 1 and adc == 1:
                    E[i, j] = 3
                elif dc == 0 and adr <= 3:
                    E[i, j] = 5  # gravity column
                elif (dr == 0 or adr == adc) and max(adr, adc) <= 3:
                    E[i, j] = 4
            elif gtype == "chess":
                if adr + adc == 1:
                    E[i, j] = 2
                elif adr == 1 and adc == 1:
                    E[i, j] = 3
                elif (adr == 2 and adc == 1) or (adr == 1 and adc == 2):
                    E[i, j] = 5  # knight jump
                elif (dr == 0 or dc == 0 or adr == adc) and max(adr, adc) <= 4:
                    E[i, j] = 4  # sliding ray
            else:
                if adr + adc == 1:
                    E[i, j] = 2
                elif adr == 1 and adc == 1:
                    E[i, j] = 3
                elif (dr == 0 or dc == 0 or adr == adc) and max(adr, adc) <= 3:
                    E[i, j] = 4
    return E


def parse_item_to_graph(item):
    """Parse one Rust state dict into canonical S = (X, E, G, A_src, A_dst, A_type, M)."""
    lane = item["lane"]
    meta = LANE_META[lane]
    R, C = meta["rows"], meta["cols"]
    N = R * C
    planes = np.asarray(item["planes"], dtype=np.float32)
    X = np.zeros((N, D_X), dtype=np.float32)
    # Extract up to 12 spatial channels from encode_planes (channel-first flat)
    n_ch = len(planes) // N if N > 0 else 0
    if n_ch > 0:
        grid = planes[: n_ch * N].reshape(n_ch, N).T  # (N, n_ch)
        use_ch = min(n_ch, 12)
        X[:, :use_ch] = grid[:, :use_ch]
    # Add relative normalized board coordinates & center/corner geometry in channels 12..15
    rs = np.arange(N, dtype=np.float32) // C
    cs = np.arange(N, dtype=np.float32) % C
    rn = (2.0 * rs / max(R - 1, 1)) - 1.0
    cn = (2.0 * cs / max(C - 1, 1)) - 1.0
    X[:, 12] = rn
    X[:, 13] = cn
    X[:, 14] = np.sqrt(rn * rn + cn * cn)
    X[:, 15] = ((rs == 0) | (rs == R - 1) | (cs == 0) | (cs == C - 1)).astype(
        np.float32
    )

    # Global vector G (16 dims): exact rule semantics (komi, parity, pass, ply, family one-hot)
    G = np.zeros(D_G, dtype=np.float32)
    G[0] = float(item.get("player", 1))
    G[1] = float(item.get("ply", 0)) / meta["max_ply"]
    G[2] = meta["komi"]
    G[3] = meta["has_pass"]
    G[4] = math.log(N) / 6.0
    G[5] = float(len(item["legal"])) / float(max(item.get("n_actions", N), 1))
    if len(planes) > n_ch * N:
        # Tail global planes (e.g. castling/en-passant/ko scalars if appended)
        tail = planes[n_ch * N :]
        G[6] = float(np.mean(tail))
        G[7] = float(np.std(tail))
    G[8 + meta["fam"]] = 1.0  # 7 family indicators in slots 8..14

    # Legal actions structural tuples (src, dst, type)
    legal = list(item["legal"])
    L = len(legal)
    A_src = np.full(L, -1, dtype=np.int64)
    A_dst = np.full(L, -1, dtype=np.int64)
    A_type = np.zeros(L, dtype=np.int64)
    for k, a in enumerate(legal):
        a = int(a)
        if lane == "chess":
            # Chess move_to_idx: standard 64*64 + promo encoding or from*64 + to
            if a < 4096:
                A_src[k] = (a // 64) % N
                A_dst[k] = a % 64
                A_type[k] = 2
            else:
                base = a - 4096
                A_src[k] = (base // 256) % N
                A_dst[k] = (base // 4) % 64
                A_type[k] = 3 + (base % 4)
        elif lane == "gravity_connect4":
            col = a % C
            # Find lowest empty row in column using plane 0 & 1 occupancy
            occ = (np.abs(X[:, 0]) + np.abs(X[:, 1])) > 0.5
            land = col
            for r in range(R):
                if not occ[r * C + col]:
                    land = r * C + col
                    break
            A_dst[k] = land
            A_type[k] = 1
        elif a >= N:
            # Global PASS action (Go / Othello)
            A_src[k] = -1
            A_dst[k] = -1
            A_type[k] = 7
        else:
            A_dst[k] = a
            A_type[k] = 0
    E = build_topology_matrix(lane)
    return dict(
        X=X,
        E=E,
        G=G,
        A_src=A_src,
        A_dst=A_dst,
        A_type=A_type,
        legal=legal,
        R=R,
        C=C,
        N=N,
    )


def collate_graphs(graphs, device):
    B = len(graphs)
    max_N = max(g["N"] for g in graphs)
    max_L = max(max(len(g["legal"]) for g in graphs), 1)
    X = torch.zeros(B, max_N, D_X, dtype=torch.float32)
    E = torch.zeros(B, max_N, max_N, dtype=torch.long)
    tok_mask = torch.zeros(B, max_N, dtype=torch.bool)
    G = torch.zeros(B, D_G, dtype=torch.float32)
    A_src = torch.full((B, max_L), -1, dtype=torch.long)
    A_dst = torch.full((B, max_L), -1, dtype=torch.long)
    A_type = torch.zeros(B, max_L, dtype=torch.long)
    M = torch.zeros(B, max_L, dtype=torch.bool)
    for b, g in enumerate(graphs):
        n, l = g["N"], len(g["legal"])
        X[b, :n] = torch.from_numpy(g["X"])
        E[b, :n, :n] = torch.from_numpy(g["E"])
        tok_mask[b, :n] = True
        G[b] = torch.from_numpy(g["G"])
        if l > 0:
            A_src[b, :l] = torch.from_numpy(g["A_src"])
            A_dst[b, :l] = torch.from_numpy(g["A_dst"])
            A_type[b, :l] = torch.from_numpy(g["A_type"])
            M[b, :l] = True
    return dict(
        X=X.to(device),
        E=E.to(device),
        tok_mask=tok_mask.to(device),
        G=G.to(device),
        A_src=A_src.to(device),
        A_dst=A_dst.to(device),
        A_type=A_type.to(device),
        M=M.to(device),
        R=graphs[0]["R"],
        C=graphs[0]["C"],
    )


def squash(u, eps=1e-8):
    sq = (u * u).sum(dim=-1, keepdim=True)
    return (sq / (1.0 + sq)) * u / (sq.sqrt() + eps)


class RelationalStem(nn.Module):
    """Strictly S_N-equivariant token + 1-hop typed-relation encoder."""

    def __init__(self, d):
        super().__init__()
        self.d = d
        self.x_in = nn.Sequential(nn.Linear(D_X + D_G, d), nn.GELU(), nn.Linear(d, d))
        self.rel_w = nn.Parameter(torch.randn(N_REL, d, d) * (0.5 / math.sqrt(d)))
        self.norm = nn.LayerNorm(d)

    def forward(self, X, E, G, tok_mask):
        B, N, _ = X.shape
        g_exp = G.unsqueeze(1).expand(B, N, D_G)
        h0 = self.x_in(torch.cat([X, g_exp], dim=-1)) * tok_mask.unsqueeze(-1).float()
        agg = torch.zeros_like(h0)
        tm_pair = tok_mask.unsqueeze(2) & tok_mask.unsqueeze(1)
        for r in range(1, N_REL):
            mask = ((E == r) & tm_pair).float()
            deg = mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
            proj = torch.matmul(h0, self.rel_w[r])
            agg = agg + torch.bmm(mask, proj) / deg
        h = self.norm(h0 + agg) * tok_mask.unsqueeze(-1).float()
        return h


class GeneralizedSE(nn.Module):
    """Identity-initialized Generalized Capsule Squeeze-and-Excitation (§8.4)."""

    def __init__(self, d, K, mode="channel"):
        super().__init__()
        self.mode = mode
        self.gamma = nn.Parameter(
            torch.zeros(1)
        )  # identity init preserves rank at step 0!
        if mode == "channel":
            self.fc = nn.Sequential(
                nn.Linear(d, d // 4), nn.GELU(), nn.Linear(d // 4, d)
            )
        elif mode == "group":
            self.fc = nn.Sequential(nn.Linear(d, K), nn.GELU(), nn.Linear(K, K))
        elif mode == "local_mod":
            self.fc = nn.Sequential(
                nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, d)
            )
        else:
            self.fc = None

    def forward(self, cp, local_feat=None):
        if self.fc is None:
            return cp, local_feat
        s = cp.mean(dim=1)  # (B, d)
        if self.mode == "channel":
            e = 1.0 + self.gamma * torch.tanh(self.fc(s)).unsqueeze(1)
            return cp * e, local_feat
        if self.mode == "group":
            e = 1.0 + self.gamma * torch.tanh(self.fc(s)).unsqueeze(-1)
            return cp * e, local_feat
        if self.mode == "local_mod":
            e = 1.0 + self.gamma * torch.tanh(self.fc(s)).unsqueeze(1)
            return cp, (local_feat * e if local_feat is not None else None)
        return cp, local_feat


class QcnRtNet(nn.Module):
    """Unified QCN-RT family supporting all 5 capsule/transformer ablations:
    qcn_only, qcn_rt_global, qcn_rt_direct, qcn_rt_direct_se, qcn_rt_adaptive_k.
    """

    def __init__(
        self, variant="qcn_rt_direct_se", d=128, K=16, n_layers=3, se_mode="channel"
    ):
        super().__init__()
        self.variant = variant
        self.d = d
        self.K = K
        self.use_transformer = variant != "qcn_only"
        self.use_direct = variant in (
            "qcn_rt_direct",
            "qcn_rt_direct_se",
            "qcn_rt_adaptive_k",
        )
        self.use_se = variant == "qcn_rt_direct_se"
        self.adaptive_k = variant == "qcn_rt_adaptive_k"

        self.stem = RelationalStem(d)
        self.caps_q = nn.Linear(D_G, K * d)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        if self.use_transformer:
            enc = nn.TransformerEncoderLayer(
                d_model=d,
                nhead=4,
                dim_feedforward=2 * d,
                dropout=0.0,
                batch_first=True,
                norm_first=True,
                activation="gelu",
            )
            self.tr = nn.TransformerEncoder(
                enc, num_layers=n_layers, enable_nested_tensor=False
            )
        else:
            # QCN-Only: 2-iteration dynamic routing-by-agreement over K capsules (no Transformer)
            self.route_w = nn.Linear(d, d, bias=False)
            self.route_norm = nn.LayerNorm(d)
        self.se = GeneralizedSE(d, K, mode=se_mode if self.use_se else "none")

        self.a_src = nn.Linear(d, d, bias=False)
        self.a_dst = nn.Linear(d, d, bias=False)
        self.a_coord_src = nn.Linear(4, d, bias=False)
        self.a_coord_dst = nn.Linear(4, d, bias=False)
        self.a_type = nn.Embedding(N_ATYPES, d)
        self.a_g = nn.Linear(D_G, d, bias=False)
        self.g_q = nn.Linear(d, d, bias=False)
        self.g_k = nn.Linear(d, d, bias=False)
        self.g_v = nn.Linear(d, d, bias=False)
        if self.use_direct:
            self.loc_mlp = nn.Sequential(
                nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d)
            )
            self.logit_head = nn.Sequential(
                nn.Linear(3 * d + D_G, d), nn.GELU(), nn.Linear(d, 1)
            )
            self.q_head = nn.Sequential(
                nn.Linear(3 * d + D_G, d // 2),
                nn.GELU(),
                nn.Linear(d // 2, 1),
                nn.Tanh(),
            )
        else:
            self.logit_head = nn.Sequential(
                nn.Linear(2 * d + D_G, d), nn.GELU(), nn.Linear(d, 1)
            )
            self.q_head = nn.Sequential(
                nn.Linear(2 * d + D_G, d // 2),
                nn.GELU(),
                nn.Linear(d // 2, 1),
                nn.Tanh(),
            )
        self.val_head = nn.Sequential(
            nn.Linear(d + D_G, d), nn.GELU(), nn.Linear(d, 1), nn.Tanh()
        )

    def forward(self, batch):
        X, E, tok_mask, G = batch["X"], batch["E"], batch["tok_mask"], batch["G"]
        A_src, A_dst, A_type, M = (
            batch["A_src"],
            batch["A_dst"],
            batch["A_type"],
            batch["M"],
        )
        B, N, _ = X.shape
        h = self.stem(X, E, G, tok_mask)  # (B, N, d)

        # Primary capsule reduction (strictly S_N-invariant)
        zq = self.caps_q(G).view(B, self.K, self.d)
        k_tok = self.k_proj(h)
        v_tok = self.v_proj(h)
        scores = torch.bmm(zq, k_tok.transpose(1, 2)) / math.sqrt(self.d)
        scores = scores.masked_fill(~tok_mask.unsqueeze(1), -1e9)
        att = torch.softmax(scores, dim=-1)
        u = torch.bmm(att, v_tok)
        c = squash(u)  # (B, K, d)

        # Adaptive-K spectral-entropy gate (§13): select top-8 capsules on calm low-entropy states
        caps_used = self.K
        if self.adaptive_k:
            cnorms = c.norm(dim=-1) + 1e-8  # (B, K)
            p_c = cnorms / cnorms.sum(dim=-1, keepdim=True)
            ent = -(p_c * p_c.log()).sum(dim=-1).mean() / math.log(self.K)
            if not self.training and float(ent) < 0.88:
                topk_idx = torch.topk(cnorms, k=self.K // 2, dim=-1).indices
                c = torch.gather(c, 1, topk_idx.unsqueeze(-1).expand(-1, -1, self.d))
                caps_used = self.K // 2

        if self.use_transformer:
            cp = self.tr(c)
        else:
            # 2-step routing-by-agreement refinement
            b_ij = torch.zeros(B, c.size(1), c.size(1), device=c.device, dtype=c.dtype)
            u_hat = self.route_w(c)
            cp = c
            for _ in range(2):
                r_ij = torch.softmax(b_ij, dim=-1)
                cp = squash(torch.bmm(r_ij, u_hat))
                b_ij = b_ij + torch.bmm(cp, u_hat.transpose(1, 2)) / math.sqrt(self.d)
            cp = self.route_norm(cp + c)

        cpp, _ = self.se(cp)
        val = self.val_head(torch.cat([cpp.mean(dim=1), G], dim=-1)).squeeze(-1)

        # Action readout (strictly S_L-equivariant; global-only variants use coordinate geometry ONLY so all board state flows through K capsules)
        L = A_type.size(1)
        src_i = torch.where(A_src >= 0, A_src, torch.full_like(A_src, N))
        dst_i = torch.where(A_dst >= 0, A_dst, torch.full_like(A_dst, N))
        if self.use_direct:
            pad_zero = torch.zeros(B, 1, self.d, device=h.device, dtype=h.dtype)
            h_pad = torch.cat([h, pad_zero], dim=1)  # index N = null
            hs = torch.gather(h_pad, 1, src_i.unsqueeze(-1).expand(-1, -1, self.d))
            hd = torch.gather(h_pad, 1, dst_i.unsqueeze(-1).expand(-1, -1, self.d))
            qa = (
                self.a_src(hs)
                + self.a_dst(hd)
                + self.a_type(A_type)
                + self.a_g(G).unsqueeze(1)
            )
        else:
            coords = X[
                :, :, 12:16
            ]  # per-token geometry only (zero piece/tactical leak past K capsules)
            c_pad = torch.cat(
                [coords, torch.zeros(B, 1, 4, device=X.device, dtype=X.dtype)], dim=1
            )
            cs = torch.gather(c_pad, 1, src_i.unsqueeze(-1).expand(-1, -1, 4))
            cd = torch.gather(c_pad, 1, dst_i.unsqueeze(-1).expand(-1, -1, 4))
            qa = (
                self.a_coord_src(cs)
                + self.a_coord_dst(cd)
                + self.a_type(A_type)
                + self.a_g(G).unsqueeze(1)
            )

        ga_att = torch.softmax(
            torch.bmm(self.g_q(qa), self.g_k(cpp).transpose(1, 2)) / math.sqrt(self.d),
            dim=-1,
        )
        global_a = torch.bmm(ga_att, self.g_v(cpp))
        g_l = G.unsqueeze(1).expand(B, L, D_G)

        if self.use_direct:
            local_a = self.loc_mlp(torch.cat([qa, hd - hs], dim=-1))
            if self.se.mode == "local_mod":
                _, local_a = self.se(cpp, local_a)
            feat = torch.cat([qa, global_a, local_a, g_l], dim=-1)
        else:
            feat = torch.cat([qa, global_a, g_l], dim=-1)

        logits = self.logit_head(feat).squeeze(-1)
        q_pred = self.q_head(feat).squeeze(-1)
        logits = logits.masked_fill(~M, -1e9)
        return dict(
            logits=logits, value=val, q_pred=q_pred, capsules=cpp, caps_used=caps_used
        )


class TokenTransformerNet(nn.Module):
    """Dense O(N^2) Token Transformer baseline without capsule compression."""

    def __init__(self, d=128, n_layers=3):
        super().__init__()
        self.d = d
        self.stem = RelationalStem(d)
        enc = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=4,
            dim_feedforward=2 * d,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.tr = nn.TransformerEncoder(
            enc, num_layers=n_layers, enable_nested_tensor=False
        )
        self.a_src = nn.Linear(d, d, bias=False)
        self.a_dst = nn.Linear(d, d, bias=False)
        self.a_coord_src = nn.Linear(4, d, bias=False)
        self.a_coord_dst = nn.Linear(4, d, bias=False)
        self.a_type = nn.Embedding(N_ATYPES, d)
        self.a_g = nn.Linear(D_G, d, bias=False)
        self.logit_head = nn.Sequential(
            nn.Linear(2 * d + D_G, d), nn.GELU(), nn.Linear(d, 1)
        )
        self.q_head = nn.Sequential(
            nn.Linear(2 * d + D_G, d // 2), nn.GELU(), nn.Linear(d // 2, 1), nn.Tanh()
        )
        self.val_head = nn.Sequential(
            nn.Linear(d + D_G, d), nn.GELU(), nn.Linear(d, 1), nn.Tanh()
        )

    def forward(self, batch):
        X, E, tok_mask, G = batch["X"], batch["E"], batch["tok_mask"], batch["G"]
        A_src, A_dst, A_type, M = (
            batch["A_src"],
            batch["A_dst"],
            batch["A_type"],
            batch["M"],
        )
        B, N, _ = X.shape
        h0 = self.stem(X, E, G, tok_mask)
        h = self.tr(h0, src_key_padding_mask=~tok_mask)
        denom = tok_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        pool = (h * tok_mask.unsqueeze(-1).float()).sum(dim=1) / denom
        val = self.val_head(torch.cat([pool, G], dim=-1)).squeeze(-1)

        L = A_type.size(1)
        h_pad = torch.cat(
            [h, torch.zeros(B, 1, self.d, device=h.device, dtype=h.dtype)], dim=1
        )
        src_i = torch.where(A_src >= 0, A_src, torch.full_like(A_src, N))
        dst_i = torch.where(A_dst >= 0, A_dst, torch.full_like(A_dst, N))
        hs = torch.gather(h_pad, 1, src_i.unsqueeze(-1).expand(-1, -1, self.d))
        hd = torch.gather(h_pad, 1, dst_i.unsqueeze(-1).expand(-1, -1, self.d))
        qa = (
            self.a_src(hs)
            + self.a_dst(hd)
            + self.a_type(A_type)
            + self.a_g(G).unsqueeze(1)
        )
        feat = torch.cat(
            [
                qa,
                pool.unsqueeze(1).expand(B, L, self.d),
                G.unsqueeze(1).expand(B, L, D_G),
            ],
            dim=-1,
        )
        logits = self.logit_head(feat).squeeze(-1).masked_fill(~M, -1e9)
        q_pred = self.q_head(feat).squeeze(-1)
        return dict(
            logits=logits,
            value=val,
            q_pred=q_pred,
            capsules=h[:, : min(N, 16)],
            caps_used=N,
        )


class ResNetSENet(nn.Module):
    """AlphaZero-style 2D ResNet-SE baseline matched to ~0.7M params over dynamic board grids."""

    def __init__(self, ch=96, blocks=4):
        super().__init__()
        self.ch = ch
        self.inp = nn.Sequential(
            nn.Conv2d(D_X + D_G, ch, 3, padding=1, bias=False),
            nn.GroupNorm(8, ch),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList()
        for _ in range(blocks):
            self.blocks.append(
                nn.ModuleDict(
                    {
                        "c1": nn.Conv2d(ch, ch, 3, padding=1, bias=False),
                        "n1": nn.GroupNorm(8, ch),
                        "c2": nn.Conv2d(ch, ch, 3, padding=1, bias=False),
                        "n2": nn.GroupNorm(8, ch),
                        "se": nn.Sequential(
                            nn.Linear(ch, ch // 4),
                            nn.GELU(),
                            nn.Linear(ch // 4, ch),
                            nn.Sigmoid(),
                        ),
                    }
                )
            )
        self.a_src = nn.Linear(ch, ch, bias=False)
        self.a_dst = nn.Linear(ch, ch, bias=False)
        self.a_type = nn.Embedding(N_ATYPES, ch)
        self.logit_head = nn.Sequential(
            nn.Linear(2 * ch + D_G, ch), nn.GELU(), nn.Linear(ch, 1)
        )
        self.q_head = nn.Sequential(
            nn.Linear(2 * ch + D_G, ch // 2),
            nn.GELU(),
            nn.Linear(ch // 2, 1),
            nn.Tanh(),
        )
        self.val_head = nn.Sequential(
            nn.Linear(ch + D_G, ch), nn.GELU(), nn.Linear(ch, 1), nn.Tanh()
        )

    def forward(self, batch):
        X, tok_mask, G = batch["X"], batch["tok_mask"], batch["G"]
        A_src, A_dst, A_type, M = (
            batch["A_src"],
            batch["A_dst"],
            batch["A_type"],
            batch["M"],
        )
        B, N, _ = X.shape
        R, C = batch["R"], batch["C"]
        if R * C != N:
            R = int(math.ceil(math.sqrt(N)))
            C = int(math.ceil(N / R))
        pad_n = R * C - N
        if pad_n > 0:
            Xp = F.pad(X, (0, 0, 0, pad_n))
        else:
            Xp = X
        g_sp = G.unsqueeze(1).expand(B, R * C, D_G)
        feat2d = (
            torch.cat([Xp, g_sp], dim=-1).transpose(1, 2).reshape(B, D_X + D_G, R, C)
        )
        h2 = self.inp(feat2d)
        for blk in self.blocks:
            r = F.gelu(blk["n1"](blk["c1"](h2)))
            r = blk["n2"](blk["c2"](r))
            w = blk["se"](r.mean(dim=(2, 3))).unsqueeze(-1).unsqueeze(-1)
            h2 = F.gelu(h2 + r * w)
        h = h2.reshape(B, self.ch, R * C).transpose(1, 2)[:, :N, :]
        denom = tok_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        pool = (h * tok_mask.unsqueeze(-1).float()).sum(dim=1) / denom
        val = self.val_head(torch.cat([pool, G], dim=-1)).squeeze(-1)

        L = A_type.size(1)
        h_pad = torch.cat(
            [h, torch.zeros(B, 1, self.ch, device=h.device, dtype=h.dtype)], dim=1
        )
        src_i = torch.where(A_src >= 0, A_src, torch.full_like(A_src, N))
        dst_i = torch.where(A_dst >= 0, A_dst, torch.full_like(A_dst, N))
        hs = torch.gather(h_pad, 1, src_i.unsqueeze(-1).expand(-1, -1, self.ch))
        hd = torch.gather(h_pad, 1, dst_i.unsqueeze(-1).expand(-1, -1, self.ch))
        qa = self.a_src(hs) + self.a_dst(hd) + self.a_type(A_type)
        feat = torch.cat(
            [
                qa,
                pool.unsqueeze(1).expand(B, L, self.ch),
                G.unsqueeze(1).expand(B, L, D_G),
            ],
            dim=-1,
        )
        logits = self.logit_head(feat).squeeze(-1).masked_fill(~M, -1e9)
        q_pred = self.q_head(feat).squeeze(-1)
        return dict(
            logits=logits,
            value=val,
            q_pred=q_pred,
            capsules=h[:, : min(N, 16)],
            caps_used=N,
        )


def build_gpu_model(arch, se_mode="channel", K=16, d=128):
    if arch == "resnet_se":
        return ResNetSENet(ch=96, blocks=4)
    if arch == "token_transformer":
        return TokenTransformerNet(d=d, n_layers=3)
    if arch in (
        "qcn_only",
        "qcn_rt_global",
        "qcn_rt_direct",
        "qcn_rt_direct_se",
        "qcn_rt_adaptive_k",
    ):
        return QcnRtNet(variant=arch, d=d, K=K, n_layers=3, se_mode=se_mode)
    raise ValueError(f"unknown gpu arch: {arch}")


def capsule_effective_rank(caps):
    """Roy-Vetterli spectral entropy effective rank of capsule representations (B, K, d)."""
    with torch.no_grad():
        c = caps.float().reshape(-1, caps.size(-1))
        c = c - c.mean(dim=0, keepdim=True)
        s = torch.linalg.svdvals(c)
        p = (s * s) / (s * s).sum().clamp_min(1e-12)
        p = p.clamp_min(1e-12)
        return float(torch.exp(-(p * p.log()).sum()))


def verify_equivariance_all7(model, device):
    """Verify exact S_N token invariance, S_L action equivariance, single-move, and 0.0 illegal mass across all 7 families."""
    model.eval()
    rng = np.random.default_rng(16605)
    max_v_err, max_l_err, max_ill_mass = 0.0, 0.0, 0.0
    tested_lanes = []
    with torch.no_grad():
        for lane, meta in LANE_META.items():
            N = meta["rows"] * meta["cols"]
            # Test normal multi-move AND single-legal-move (L=1) edge case
            for L in (min(12, N), 1):
                item = dict(
                    lane=lane,
                    player=1,
                    ply=5,
                    n_actions=N + 1,
                    legal=list(range(L)),
                    planes=rng.choice([-1, 0, 1], size=4 * N).tolist(),
                )
                g0 = parse_item_to_graph(item)
                b0 = collate_graphs([g0], device)
                # Pad 2 extra illegal mask slots to verify 0.0 illegal probability mass
                b0_pad = dict(b0)
                b0_pad["A_src"] = F.pad(b0["A_src"], (0, 2), value=-1)
                b0_pad["A_dst"] = F.pad(b0["A_dst"], (0, 2), value=-1)
                b0_pad["A_type"] = F.pad(b0["A_type"], (0, 2), value=0)
                b0_pad["M"] = F.pad(b0["M"], (0, 2), value=False)
                out0 = model(b0_pad)
                probs0 = torch.softmax(out0["logits"], dim=-1)
                max_ill_mass = max(max_ill_mass, float(probs0[0, L:].sum()))

                # Random token permutation P and legal-action permutation S
                p_tok = rng.permutation(N)
                inv_p = np.empty_like(p_tok)
                inv_p[p_tok] = np.arange(N)
                p_act = rng.permutation(L)
                gp = dict(g0)
                gp["X"] = g0["X"][p_tok]
                gp["E"] = g0["E"][p_tok][:, p_tok]
                gp["A_src"] = np.where(
                    g0["A_src"][p_act] >= 0,
                    inv_p[np.maximum(g0["A_src"][p_act], 0)],
                    -1,
                )
                gp["A_dst"] = np.where(
                    g0["A_dst"][p_act] >= 0,
                    inv_p[np.maximum(g0["A_dst"][p_act], 0)],
                    -1,
                )
                gp["A_type"] = g0["A_type"][p_act]
                gp["legal"] = [g0["legal"][i] for i in p_act]
                bp = collate_graphs([gp], device)
                outp = model(bp)
                v_err = float((out0["value"] - outp["value"]).abs().max())
                l_err = float(
                    (
                        out0["logits"][0, :L][torch.tensor(p_act, device=device)]
                        - outp["logits"][0, :L]
                    )
                    .abs()
                    .max()
                )
                max_v_err = max(max_v_err, v_err)
                max_l_err = max(max_l_err, l_err)
            tested_lanes.append(lane)
    return dict(
        lanes_tested=tested_lanes,
        max_value_invariance_err=max_v_err,
        max_logit_equivariance_err=max_l_err,
        max_illegal_prob_mass=max_ill_mass,
        pass_=bool(max_v_err < 1e-5 and max_l_err < 1e-5 and max_ill_mass < 1e-9),
    )
