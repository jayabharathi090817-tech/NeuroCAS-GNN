"""Module 05: CAS-GNN baseline architecture (Cross-Attention Fusion + ChebConv -> GATConv + GRL)."""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
from torch_geometric.data import Batch
from torch_geometric.nn import ChebConv, GATConv, global_max_pool, global_mean_pool


class _GradientReversalFn(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambd * grad_output, None


class GradientReversalLayer(nn.Module):
    def forward(self, x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
        return _GradientReversalFn.apply(x, lambd)


def dann_lambda(progress: float, max_lambda: float = 1.0) -> float:
    p = max(0.0, min(1.0, float(progress)))
    return float(max_lambda * (2.0 / (1.0 + math.exp(-10.0 * p)) - 1.0))


class CrossAttentionFusion(nn.Module):
    def __init__(self, num_rois: int, feat_dim: int, hidden_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.proj_fc = nn.Sequential(nn.Linear(num_rois, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.proj_sc = nn.Sequential(nn.Linear(num_rois, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.proj_x = nn.Sequential(nn.Linear(feat_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=4, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor, x_fc: torch.Tensor, x_sc: torch.Tensor) -> torch.Tensor:
        tokens = torch.stack([self.proj_fc(x_fc), self.proj_sc(x_sc), self.proj_x(x)], dim=1)
        fused, _ = self.attn(tokens, tokens, tokens, need_weights=False)
        return self.norm(tokens + fused).mean(dim=1)


class CASGNN(nn.Module):
    def __init__(
        self,
        num_rois: int,
        feature_dim: int,
        num_sites: int,
        hidden_dim: int = 64,
        num_heads: int = 4,
        cheb_k: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.dropout = dropout
        self.fusion = CrossAttentionFusion(num_rois, feature_dim, hidden_dim, dropout=dropout)

        self.cheb = ChebConv(hidden_dim, hidden_dim, K=cheb_k)
        self.norm1 = nn.LayerNorm(hidden_dim)

        head_dim = max(8, hidden_dim // num_heads)
        self.gat = GATConv(hidden_dim, head_dim, heads=num_heads, concat=True, dropout=dropout)
        gat_dim = head_dim * num_heads
        self.norm2 = nn.LayerNorm(gat_dim)

        readout_dim = gat_dim * 2
        self.classifier = nn.Sequential(
            nn.Linear(readout_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )
        self.grl = GradientReversalLayer()
        self.site_head = nn.Sequential(
            nn.Linear(readout_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_sites),
        )

    def forward(self, data: Batch, grl_lambda: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.fusion(data.x, data.x_fc, data.x_sc)
        h = F.dropout(F.gelu(self.norm1(self.cheb(h, data.edge_index, edge_weight=data.edge_weight_pos))), p=self.dropout, training=self.training)
        h = F.dropout(F.gelu(self.norm2(self.gat(h, data.edge_index))), p=self.dropout, training=self.training)
        g_emb = torch.cat([global_mean_pool(h, data.batch), global_max_pool(h, data.batch)], dim=-1)
        return self.classifier(g_emb), self.site_head(self.grl(g_emb, grl_lambda)), g_emb
