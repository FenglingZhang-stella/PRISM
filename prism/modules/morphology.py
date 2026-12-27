"""Morphological Context (M) encodes local H&E patches."""

from __future__ import annotations

import torch
import torch.utils.checkpoint
import torch.nn as nn
import torch.nn.functional as F

from prism.modules.blocks import GeneHead
from prism.config import ModelConfig


class _DenseLayer(nn.Module):
    def __init__(self, in_channels: int, growth: int, bn_size: int, drop_rate: float):
        super().__init__()
        intermediate = bn_size * growth
        self.norm1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, intermediate, 1, bias=False)
        self.norm2 = nn.BatchNorm2d(intermediate)
        self.conv2 = nn.Conv2d(intermediate, growth, 3, padding=1, bias=False)
        self.drop_rate = drop_rate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(F.relu(self.norm1(x), inplace=True))
        out = self.conv2(F.relu(self.norm2(out), inplace=True))
        if self.drop_rate > 0 and self.training:
            out = F.dropout(out, p=self.drop_rate, training=True)
        return out


class _DenseBlock(nn.Module):
    def __init__(
        self,
        n_layers: int,
        in_channels: int,
        growth: int,
        bn_size: int,
        drop_rate: float,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                _DenseLayer(
                    in_channels + i * growth, growth, bn_size, drop_rate
                )
                for i in range(n_layers)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = [x]
        for layer in self.layers:
            features.append(layer(torch.cat(features, dim=1)))
        return torch.cat(features, dim=1)


class _Transition(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.norm = nn.BatchNorm2d(in_channels)
        self.conv = nn.Conv2d(in_channels, out_channels, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(self.conv(F.relu(self.norm(x), inplace=True)), 2)


class MorphologicalEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        in_channels = cfg.densenet_init_features
        growth = cfg.densenet_growth
        self.stem = nn.Sequential(
            nn.Conv2d(3, in_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2),
        )
        body: list[nn.Module] = []
        for index, n_layers in enumerate(cfg.densenet_block_layers):
            body.append(
                _DenseBlock(
                    n_layers,
                    in_channels,
                    growth,
                    cfg.densenet_bn_size,
                    cfg.dropout,
                )
            )
            in_channels += n_layers * growth
            if index < len(cfg.densenet_block_layers) - 1:
                out_channels = max(
                    1, int(round(in_channels * cfg.densenet_compression))
                )
                body.append(_Transition(in_channels, out_channels))
                in_channels = out_channels
        self.body = nn.Sequential(*body)
        self.final_bn = nn.BatchNorm2d(in_channels)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Sequential(
            nn.Linear(in_channels, cfg.morphological_dim),
            nn.LayerNorm(cfg.morphological_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.uint8:
            x = x.float().div_(255)
        hidden = self.body(self.stem(x))
        hidden = F.relu(self.final_bn(hidden), inplace=True)
        return self.proj(self.pool(hidden).flatten(1))


class MorphologicalContextBranch(nn.Module):
    def __init__(self, cfg: ModelConfig, n_genes: int):
        super().__init__()
        self.encoder = MorphologicalEncoder(cfg)
        self.morphological_chunk_size = int(cfg.morphological_chunk_size)
        self.to_hidden = nn.Sequential(
            nn.Linear(cfg.morphological_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.morphological_head = GeneHead(
            cfg.hidden_dim, n_genes, cfg.decoder_hidden, cfg.decoder_dropout
        )

    def _encode(self, flat_tiles: torch.Tensor) -> torch.Tensor:
        """Encode tiles in chunks; move each chunk to the encoder device.

        Keeping the full ``[N,3,H,W]`` tensor on GPU is the main OOM source for
        large slides; streaming chunks keeps peak activation memory bounded.
        """
        chunk = self.morphological_chunk_size
        device = next(self.parameters()).device
        n = int(flat_tiles.shape[0])
        if chunk <= 0 or n <= chunk:
            block = flat_tiles.to(device, non_blocking=True)
            return self.encoder(block)

        parts: list[torch.Tensor] = []
        for start in range(0, n, chunk):
            block = flat_tiles[start : start + chunk].to(device, non_blocking=True)
            if self.training:
                parts.append(
                    torch.utils.checkpoint.checkpoint(
                        self.encoder, block, use_reentrant=False
                    )
                )
            else:
                parts.append(self.encoder(block))
        return torch.cat(parts, dim=0)

    def forward(self, tiles: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, spots, channels, height, width = tiles.shape
        embedding = self._encode(
            tiles.reshape(batch * spots, channels, height, width)
        ).view(batch, spots, -1)
        features = self.to_hidden(embedding)
        return features, self.morphological_head(features)
