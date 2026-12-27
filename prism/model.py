"""Multi-scale PRISM with optional target nucleus context."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from prism.modules.blocks import GeneHead
from prism.modules import (
    NicheContextBranch,
    NucleusMaskEncoder,
    HistoarchitecturalContextBranch,
    MorphologicalContextBranch,
)
from prism.modules.fusion import MultiBranchFusion
from prism.config import EmbeddingConfig, ModelConfig


def _projection(in_dim: int, out_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, out_dim),
        nn.LayerNorm(out_dim),
        nn.GELU(),
        nn.Dropout(dropout),
    )


@dataclass
class EncodedFeatures:
    tile_h: torch.Tensor
    feature_raw: torch.Tensor
    slide_h: Optional[torch.Tensor] = None


class FeatureEncoder(nn.Module):
    """Split ``[slide, tile]`` embeddings and project them for model branches."""

    def __init__(
        self,
        embedding_cfg: EmbeddingConfig,
        model_cfg: ModelConfig,
    ):
        super().__init__()
        self.input_dim = embedding_cfg.feat_dim
        self.slide_dim = embedding_cfg.slide_dim
        self.tile_dim = embedding_cfg.tile_dim
        self.use_slide_embedding = embedding_cfg.use_slide_embedding
        self.use_nucleus_context = model_cfg.use_nucleus_context
        self.tile_proj = _projection(
            self.tile_dim, model_cfg.hidden_dim, model_cfg.dropout
        )
        self.slide_proj = (
            _projection(self.slide_dim, model_cfg.hidden_dim, model_cfg.dropout)
            if self.use_slide_embedding
            else None
        )
        self.nucleus_gate = (
            nn.Sequential(
                nn.Linear(model_cfg.hidden_dim * 2, model_cfg.hidden_dim),
                nn.GELU(),
                nn.Linear(model_cfg.hidden_dim, model_cfg.hidden_dim),
                nn.Sigmoid(),
            )
            if self.use_nucleus_context
            else None
        )
        self.fused_norm = (
            nn.LayerNorm(model_cfg.hidden_dim)
            if self.use_nucleus_context
            else None
        )

    def forward(
        self,
        embedding: torch.Tensor,
        nucleus_h: Optional[torch.Tensor] = None,
    ) -> EncodedFeatures:
        if embedding.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expected embedding dim {self.input_dim}, got {embedding.shape[-1]}"
            )
        if self.slide_dim == 0:
            slide_raw = None
            tile_raw = embedding
        else:
            slide_raw = embedding[..., : self.slide_dim]
            tile_raw = embedding[..., self.slide_dim :]
        tile_h = self.tile_proj(tile_raw)
        feature_raw = tile_raw
        if self.use_nucleus_context:
            if nucleus_h is None:
                raise ValueError("Nucleus context is enabled but nucleus features are missing")
            if nucleus_h.shape != tile_h.shape:
                raise ValueError(
                    f"Nucleus/context shape mismatch: {tuple(nucleus_h.shape)} "
                    f"!= {tuple(tile_h.shape)}"
                )
            if self.nucleus_gate is None or self.fused_norm is None:
                raise RuntimeError("Nucleus fusion modules were not initialized")
            gate = self.nucleus_gate(torch.cat([tile_h, nucleus_h], dim=-1))
            tile_h = self.fused_norm(gate * tile_h + (1.0 - gate) * nucleus_h)
            feature_raw = tile_h
        slide_h = None
        if self.slide_proj is not None:
            if slide_raw is None:
                raise ValueError("use_slide_embedding=True requires a non-zero slide_dim")
            slide_h = self.slide_proj(slide_raw[:, :1, :]).expand(
                -1, embedding.shape[1], -1
            )
        return EncodedFeatures(
            tile_h=tile_h,
            feature_raw=feature_raw,
            slide_h=slide_h,
        )


@dataclass
class ModelOutput:
    pred_final: torch.Tensor
    pred_histoarchitectural: Optional[torch.Tensor] = None
    pred_niche: Optional[torch.Tensor] = None
    pred_morphological: Optional[torch.Tensor] = None
    branch_weight: Optional[torch.Tensor] = None


class PRISM(nn.Module):
    def __init__(
        self,
        model_cfg: ModelConfig,
        embedding_cfg: EmbeddingConfig,
        n_genes: int,
    ):
        super().__init__()
        self.embedding_cfg = embedding_cfg
        self.n_genes = n_genes
        self.active_branches = tuple(model_cfg.active_branches)
        active = set(self.active_branches)

        self.feat_encoder: Optional[FeatureEncoder] = None
        if active & {"histoarchitectural_context", "niche_context"}:
            self.feat_encoder = FeatureEncoder(
                embedding_cfg, model_cfg
            )

        self.nucleus_encoder: Optional[NucleusMaskEncoder] = None
        if model_cfg.use_nucleus_context:
            self.nucleus_encoder = NucleusMaskEncoder(model_cfg)

        self.histoarchitectural_context: Optional[HistoarchitecturalContextBranch] = None
        if "histoarchitectural_context" in active:
            self.histoarchitectural_context = HistoarchitecturalContextBranch(
                model_cfg, n_genes, embedding_cfg.use_slide_embedding
            )

        self.niche_context: Optional[NicheContextBranch] = None
        if "niche_context" in active:
            self.niche_context = NicheContextBranch(model_cfg, n_genes)

        self.morphological_context: Optional[MorphologicalContextBranch] = None
        if "morphological_context" in active:
            self.morphological_context = MorphologicalContextBranch(model_cfg, n_genes)

        self.final_head: Optional[GeneHead] = None
        self.branch_fusion: Optional[MultiBranchFusion] = None

        if len(active) > 1:
            self.branch_fusion = MultiBranchFusion(
                model_cfg.hidden_dim,
                len(active),
                model_cfg.branch_fusion_heads,
                model_cfg.dropout,
            )
            self.final_head = GeneHead(
                model_cfg.hidden_dim,
                n_genes,
                model_cfg.decoder_hidden,
                model_cfg.decoder_dropout,
            )

    def forward(
        self,
        embedding: Optional[torch.Tensor] = None,
        coords: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        tiles: Optional[torch.Tensor] = None,
        nucleus_masks: Optional[torch.Tensor] = None,
    ) -> ModelOutput:
        nucleus_h = None
        if self.nucleus_encoder is not None:
            if tiles is None or nucleus_masks is None:
                raise ValueError(
                    "Nucleus context requires tiles and target nucleus masks"
                )
            nucleus_h = self.nucleus_encoder(tiles, nucleus_masks)

        encoded: Optional[EncodedFeatures] = None
        if self.feat_encoder is not None:
            if embedding is None:
                raise ValueError("Histoarchitectural Context and Niche Context branches require foundation embedding")
            encoded = self.feat_encoder(embedding, nucleus_h=nucleus_h)

        features: list[torch.Tensor] = []
        pred_histoarchitectural = histoarchitectural_feat = None
        if self.histoarchitectural_context is not None:
            if encoded is None or coords is None:
                raise ValueError("Histoarchitectural Context requires embedding and coords")
            histoarchitectural_feat, pred_histoarchitectural = self.histoarchitectural_context(
                encoded.tile_h, coords, mask, slide_h=encoded.slide_h
            )
            features.append(histoarchitectural_feat)

        pred_niche = niche_feat = None
        if self.niche_context is not None:
            if encoded is None or coords is None:
                raise ValueError("Niche Context requires embedding and coords")
            niche_feat, pred_niche = self.niche_context(
                encoded.tile_h, coords, encoded.feature_raw
            )
            features.append(niche_feat)

        pred_morphological = morphological_feat = None
        if self.morphological_context is not None:
            if tiles is None:
                raise ValueError("Morphological Context requires tiles [B,N,3,H,W]")
            morphological_feat, pred_morphological = self.morphological_context(tiles)
            features.append(morphological_feat)

        if len(self.active_branches) == 1:
            pred_final = {
                "histoarchitectural_context": pred_histoarchitectural,
                "niche_context": pred_niche,
                "morphological_context": pred_morphological,
            }[self.active_branches[0]]
            if pred_final is None:
                raise RuntimeError("Active branch did not produce a prediction")
            return ModelOutput(
                pred_final=pred_final,
                pred_histoarchitectural=pred_histoarchitectural,
                pred_niche=pred_niche,
                pred_morphological=pred_morphological,
            )

        if self.branch_fusion is None or self.final_head is None:
            raise RuntimeError("Fusion modules were not initialized")
        fused, branch_weight = self.branch_fusion(features)
        return ModelOutput(
            pred_final=self.final_head(fused),
            pred_histoarchitectural=pred_histoarchitectural,
            pred_niche=pred_niche,
            pred_morphological=pred_morphological,
            branch_weight=branch_weight,
        )
