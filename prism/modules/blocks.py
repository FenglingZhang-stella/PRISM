"""Network blocks shared by two or more prediction components."""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv


def normalize_coords(coords: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    mins = coords.amin(dim=1, keepdim=True)
    maxs = coords.amax(dim=1, keepdim=True)
    return (coords - mins) / (maxs - mins).clamp_min(eps)


class FourierPositionalEncoding(nn.Module):
    def __init__(self, num_bands: int = 16, max_freq: float = 10.0):
        super().__init__()
        self.register_buffer("freqs", torch.linspace(1.0, max_freq, num_bands), persistent=False)

    @property
    def out_dim(self) -> int:
        return 4 * self.freqs.numel()

    def forward(self, coords_01: torch.Tensor) -> torch.Tensor:
        x = coords_01.unsqueeze(-1) * self.freqs.view(1, 1, 1, -1) * (2 * math.pi)
        return torch.cat([torch.sin(x), torch.cos(x)], dim=-1).flatten(start_dim=2)


class GeneHead(nn.Module):
    def __init__(self, dim: int, n_genes: int, hidden: Tuple[int, ...], dropout: float):
        super().__init__()
        layers: list[nn.Module] = [nn.LayerNorm(dim)]
        in_dim = dim
        for out_dim in hidden:
            layers.extend(
                [
                    nn.Linear(in_dim, out_dim),
                    nn.LayerNorm(out_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
            )
            in_dim = out_dim
        layers.append(nn.Linear(in_dim, n_genes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.conv = GCNConv(
            in_dim,
            out_dim,
            add_self_loops=True,
            normalize=True,
            cached=False,
            bias=True,
        )
        self.norm = nn.LayerNorm(out_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.has_residual = in_dim == out_dim

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.act(self.norm(self.conv(x, edge_index))))
        return h + x if self.has_residual else h
