"""Niche Context (N) aggregates spatial and feature neighbors."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from prism.modules.blocks import GCNLayer, GeneHead
from prism.config import ModelConfig


def _knn_from_distance(distance: torch.Tensor, k: int) -> torch.Tensor:
    k = min(k, distance.shape[1] - 1)
    return distance.topk(k + 1, largest=False).indices[:, 1:]


def _spatial_knn(coords: torch.Tensor, k: int) -> torch.Tensor:
    if coords.dim() == 3:
        if coords.shape[0] != 1:
            raise ValueError("Niche Context requires batch_size=1")
        coords = coords.squeeze(0)
    if coords.shape[0] <= 1:
        return torch.zeros(coords.shape[0], 1, dtype=torch.long, device=coords.device)
    coords = coords.float()
    coords = (coords - coords.min(dim=0, keepdim=True).values) / (
        coords.max(dim=0, keepdim=True).values
        - coords.min(dim=0, keepdim=True).values
        + 1e-6
    )
    return torch.cat([_knn_from_distance(torch.cdist(query, coords, p=2.0), k)
                      for query in coords.split(1024)])


def _feature_knn(features: torch.Tensor, k: int) -> torch.Tensor:
    if features.dim() == 3:
        if features.shape[0] != 1:
            raise ValueError("Niche Context requires batch_size=1")
        features = features.squeeze(0)
    if features.shape[0] <= 1:
        return torch.zeros(
            features.shape[0], 1, dtype=torch.long, device=features.device
        )
    features = F.normalize(features.float(), p=2, dim=-1)
    return torch.cat([_knn_from_distance(1.0 - query @ features.t(), k)
                      for query in features.split(1024)])


def _edge_index(neighbours: torch.Tensor) -> torch.Tensor:
    n, k = neighbours.shape
    source = torch.arange(n, device=neighbours.device).unsqueeze(1).expand(n, k)
    return torch.stack([source.reshape(-1), neighbours.reshape(-1)], dim=0)


def _conv_stack(cfg: ModelConfig) -> nn.ModuleList:
    return nn.ModuleList(
        [GCNLayer(cfg.hidden_dim, cfg.hidden_dim, cfg.dropout) for _ in range(cfg.gat_layers)]
    )


class NicheContextBranch(nn.Module):
    def __init__(self, cfg: ModelConfig, n_genes: int):
        super().__init__()
        self.cfg = cfg
        self.spatial_gats = _conv_stack(cfg)
        self.feature_gats = _conv_stack(cfg)
        self.niche_gate = nn.Sequential(
            nn.Linear(cfg.hidden_dim * 2, cfg.niche_gate_hidden),
            nn.GELU(),
            nn.Linear(cfg.niche_gate_hidden, 2),
        )
        self.niche_head = GeneHead(
            cfg.hidden_dim, n_genes, cfg.decoder_hidden, cfg.decoder_dropout
        )
        self.linear_head = (
            GeneHead(cfg.hidden_dim, n_genes, cfg.decoder_hidden, cfg.decoder_dropout)
            if cfg.use_niche_residual
            else None
        )

    def _run_layers(
        self, x: torch.Tensor, edge_index: torch.Tensor, layers: nn.ModuleList
    ) -> torch.Tensor:
        outputs: list[torch.Tensor] = []
        for layer in layers:
            x = layer(x, edge_index)
            outputs.append(x)
        if self.cfg.use_niche_jk and len(outputs) > 1:
            return torch.stack(outputs, dim=0).mean(dim=0)
        return outputs[-1]

    def forward(
        self,
        tile_h: torch.Tensor,
        coords: torch.Tensor,
        tile_raw: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if tile_h.shape[0] != 1:
            raise ValueError("Niche Context requires batch_size=1")
        x = tile_h.squeeze(0)
        spatial_edge = _edge_index(_spatial_knn(coords.squeeze(0), self.cfg.spatial_knn))
        feature_edge = _edge_index(
            _feature_knn(tile_raw.squeeze(0), self.cfg.feature_knn)
        )
        spatial_h = self._run_layers(x, spatial_edge, self.spatial_gats)
        feature_h = self._run_layers(x, feature_edge, self.feature_gats)
        weights = F.softmax(
            self.niche_gate(torch.cat([spatial_h, feature_h], dim=-1)), dim=-1
        )
        features = (
            weights[:, 0:1] * spatial_h + weights[:, 1:2] * feature_h
        ).unsqueeze(0)
        prediction = self.niche_head(features)
        if self.linear_head is not None:
            prediction = prediction + self.linear_head(tile_h)
        return features, prediction
