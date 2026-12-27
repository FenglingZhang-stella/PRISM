"""Target-nucleus mask-guided feature encoder for raw H&E tiles."""

from __future__ import annotations

import torch
import torch.utils.checkpoint
import torch.nn as nn
import torch.nn.functional as F

from prism.config import ModelConfig


class _NucleusCNN(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(128, cfg.nucleus_dim, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(cfg.nucleus_dim),
            nn.GELU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(cfg.nucleus_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, images: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        if images.dtype == torch.uint8:
            images = images.float().div_(255)
        features = self.features(images)
        masks = F.adaptive_max_pool2d(masks.float(), features.shape[-2:])
        area = masks.sum(dim=(-2, -1))
        if torch.any(area <= 0):
            raise ValueError("Every target nucleus mask must contain at least one pixel")
        pooled = (features * masks).sum(dim=(-2, -1)) / area
        return self.proj(pooled)


class NucleusMaskEncoder(nn.Module):
    """Encode one target nucleus per RGB tile, streaming cells in chunks."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.encoder = _NucleusCNN(cfg)
        self.chunk_size = int(cfg.nucleus_chunk_size)

    def _encode(self, images: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        device = next(self.parameters()).device
        chunk = self.chunk_size
        n_cells = int(images.shape[0])
        if chunk <= 0 or n_cells <= chunk:
            return self.encoder(
                images.to(device, non_blocking=True),
                masks.to(device, non_blocking=True),
            )

        parts: list[torch.Tensor] = []
        for start in range(0, n_cells, chunk):
            image_block = images[start : start + chunk].to(device, non_blocking=True)
            mask_block = masks[start : start + chunk].to(device, non_blocking=True)
            if self.training:
                parts.append(
                    torch.utils.checkpoint.checkpoint(
                        self.encoder,
                        image_block,
                        mask_block,
                        use_reentrant=False,
                    )
                )
            else:
                parts.append(self.encoder(image_block, mask_block))
        return torch.cat(parts, dim=0)

    def forward(self, tiles: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        if tiles.ndim != 5 or tiles.shape[2] != 3:
            raise ValueError("Nucleus encoder expects tiles [B,N,3,H,W]")
        if masks.ndim != 5 or masks.shape[2] != 1:
            raise ValueError("Nucleus encoder expects masks [B,N,1,H,W]")
        if tiles.shape[:2] != masks.shape[:2] or tiles.shape[-2:] != masks.shape[-2:]:
            raise ValueError(
                f"Tile/mask shape mismatch: tiles={tuple(tiles.shape)}, "
                f"masks={tuple(masks.shape)}"
            )
        batch, cells = tiles.shape[:2]
        encoded = self._encode(
            tiles.reshape(batch * cells, 3, *tiles.shape[-2:]),
            masks.reshape(batch * cells, 1, *masks.shape[-2:]),
        )
        return encoded.view(batch, cells, -1)
