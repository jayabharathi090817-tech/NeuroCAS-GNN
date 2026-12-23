"""Module 06: Proposed NeuroCAS-GNN architecture (Gated Fusion + Signed Parallel Cheb/GAT + Attention Readout + CORAL)."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch
from torch_geometric.nn import ChebConv, GATConv, global_add_pool, global_mean_pool
from torch_geometric.utils import softmax as pyg_softmax

from module05_cas_gnn import GradientReversalLayer


class AttentionReadout(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 32) -> None:
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, 1))

    def forward(self, x: torch.Tensor, batch: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        attn = pyg_softmax(self.gate(x).squeeze(-1), batch)
        return global_add_pool(x * attn.unsqueeze(-1), batch), attn


def coral_loss(embeddings: torch.Tensor, site_ids: torch.Tensor) -> torch.Tensor:
    unique_sites = torch.unique(site_ids)
    if unique_sites.numel() < 2:
        return embeddings.new_tensor(0.0)
    covs, d = [], embeddings.size(1)
    for s in unique_sites:
        z = embeddings[site_ids == s]
        if z.size(0) < 2:
            continue
        zc = z - z.mean(dim=0, keepdim=True)
        covs.append((zc.T @ zc) / max(1, z.size(0) - 1))
    if len(covs) < 2:
        return embeddings.new_tensor(0.0)
    loss, pairs = embeddings.new_tensor(0.0), 0
    for i in range(len(covs)):
        for j in range(i + 1, len(covs)):
            diff = covs[i] - covs[j]
            loss = loss + (diff * diff).sum() / (4.0 * d * d)
            pairs += 1
    return loss / max(1, pairs)


class SubjectAdaptiveGatedFusion(nn.Module):
    def __init__(self, num_rois: int, feat_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.enc_fc = nn.Sequential(nn.Linear(num_rois, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.enc_sc = nn.Sequential(nn.Linear(num_rois, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.enc_x = nn.Sequential(nn.Linear(feat_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.gate = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 3))
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor, x_fc: torch.Tensor, x_sc: torch.Tensor) -> torch.Tensor:
        h_fc, h_sc, h_x = self.enc_fc(x_fc), self.enc_sc(x_sc), self.enc_x(x)
        w = F.softmax(self.gate(torch.cat([h_fc, h_sc, h_x], dim=-1)), dim=-1)
        return self.norm(w[:, 0:1] * h_fc + w[:, 1:2] * h_sc + w[:, 2:3] * h_x)


class SignedParallelInterBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int = 4, cheb_k: int = 2, dropout: float = 0.3) -> None:
        super().__init__()
        self.dropout = dropout
        self.cheb_pos = ChebConv(hidden_dim, hidden_dim, K=cheb_k)
        self.cheb_neg = ChebConv(hidden_dim, hidden_dim, K=cheb_k)
        head_dim = max(8, hidden_dim // num_heads)
        self.gat = GATConv(hidden_dim, head_dim, heads=num_heads, concat=True, dropout=dropout)
        self.fuse = nn.Sequential(
            nn.Linear(hidden_dim * 2 + head_dim * num_heads, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, w_pos: torch.Tensor, w_neg: torch.Tensor) -> torch.Tensor:
        h_pos = F.gelu(self.cheb_pos(h, edge_index, edge_weight=w_pos))
        h_neg = F.gelu(self.cheb_neg(h, edge_index, edge_weight=w_neg))
        h_gat = F.gelu(self.gat(h, edge_index))
        combined = F.dropout(self.fuse(torch.cat([h_pos, h_neg, h_gat], dim=-1)), p=self.dropout, training=self.training)
        return self.norm(h + combined)


class NeuroCASGNN(nn.Module):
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
        self.fusion = SubjectAdaptiveGatedFusion(num_rois, feature_dim, hidden_dim)
        self.block1 = SignedParallelInterBlock(hidden_dim, num_heads=num_heads, cheb_k=cheb_k, dropout=dropout)
        self.block2 = SignedParallelInterBlock(hidden_dim, num_heads=num_heads, cheb_k=cheb_k, dropout=dropout)
        self.attn_readout = AttentionReadout(hidden_dim, hidden_dim=max(16, hidden_dim // 2))

        readout_dim = hidden_dim * 2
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
        h = self.block1(h, data.edge_index, data.edge_weight_pos, data.edge_weight_neg)
        h = self.block2(h, data.edge_index, data.edge_weight_pos, data.edge_weight_neg)
        g_attn, _ = self.attn_readout(h, data.batch)
        g_emb = torch.cat([g_attn, global_mean_pool(h, data.batch)], dim=-1)
        return self.classifier(g_emb), self.site_head(self.grl(g_emb, grl_lambda)), g_emb
