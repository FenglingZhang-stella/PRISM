"""Attention and gated fusion of active prediction branches."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiBranchFusion(nn.Module):
    def __init__(self, hidden_dim: int, n_branches: int, n_heads: int, dropout: float):
        super().__init__()
        self.n_branches = n_branches
        self.mha = nn.MultiheadAttention(
            hidden_dim, n_heads, dropout=dropout, batch_first=True
        )
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * n_branches, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_branches),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self, branch_features: list[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if len(branch_features) != self.n_branches:
            raise ValueError("Unexpected number of branch features")
        branches = torch.stack(branch_features, dim=2)
        batch, spots, n_branches, hidden = branches.shape
        flat = branches.view(batch * spots, n_branches, hidden)
        query = flat.mean(dim=1, keepdim=True)
        attention, _ = self.mha(query, flat, flat)
        attention = attention.view(batch, spots, hidden)
        weights = F.softmax(self.gate(torch.cat(branch_features, dim=-1)), dim=-1)
        fused = sum(
            weights[..., i : i + 1] * branch_features[i]
            for i in range(n_branches)
        )
        return self.norm(fused + attention), weights
