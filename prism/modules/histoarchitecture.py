"""Histoarchitectural Context (H) models long-range interactions."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from prism.modules.blocks import FourierPositionalEncoding, GeneHead, normalize_coords
from prism.config import ModelConfig
from prism.modules.perceiver_io import PerceiverIO


class HistoarchitecturalContextBranch(nn.Module):
    def __init__(self, cfg: ModelConfig, n_genes: int, use_slide_embedding: bool):
        super().__init__()
        hidden = cfg.hidden_dim
        self.use_slide_embedding = use_slide_embedding
        self.fourier = FourierPositionalEncoding(cfg.fourier_bands, cfg.fourier_max_freq)
        self.pos_proj = nn.Sequential(
            nn.Linear(self.fourier.out_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.content_norm = nn.LayerNorm(hidden)
        self.film: Optional[nn.Linear]
        if use_slide_embedding:
            self.film = nn.Linear(hidden, 2 * hidden)
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)
        else:
            self.film = None
        self.token_fuse = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.encoder = PerceiverIO(
            depth=cfg.histoarchitectural_depth,
            dim=hidden,
            queries_dim=hidden,
            num_latents=cfg.num_latents,
            latent_dim=hidden,
            cross_heads=cfg.heads,
            latent_heads=cfg.heads,
            cross_dim_head=cfg.dim_head,
            latent_dim_head=cfg.dim_head,
        )
        self.histoarchitectural_head = GeneHead(
            hidden, n_genes, cfg.decoder_hidden, cfg.decoder_dropout
        )

    def forward(
        self,
        tile_h: torch.Tensor,
        coords: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        slide_h: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pos = self.pos_proj(self.fourier(normalize_coords(coords)))
        if self.film is not None:
            if slide_h is None:
                raise ValueError("use_slide_embedding=True requires slide_h")
            gamma, beta = self.film(slide_h).chunk(2, dim=-1)
            content = self.content_norm(tile_h * (1.0 + gamma) + beta)
        else:
            content = self.content_norm(tile_h)
        tokens = self.token_fuse(torch.cat([content, pos], dim=-1))
        features = self.encoder(tokens, mask=mask, queries=tokens)
        return features, self.histoarchitectural_head(features)
