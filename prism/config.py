"""Embedding, model architecture, and training hyperparameters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Tuple, get_args

import yaml


BranchName = Literal["histoarchitectural_context", "niche_context", "morphological_context"]
# The trained fusion gate expects features in H, N, M order.
BRANCH_ORDER = get_args(BranchName)


@dataclass(frozen=True)
class EmbeddingConfig:
    use_slide_embedding: bool
    tile_dim: int = 1536

    @property
    def slide_dim(self) -> int:
        return 768 if self.use_slide_embedding else 0

    @property
    def feat_dim(self) -> int:
        return self.slide_dim + self.tile_dim


@dataclass
class ModelConfig:
    active_branches: Tuple[BranchName, ...] = BRANCH_ORDER

    hidden_dim: int = 512
    heads: int = 8
    dim_head: int = 64
    dropout: float = 0.1
    decoder_hidden: Tuple[int, ...] = (256, 128)
    decoder_dropout: float = 0.1

    num_latents: int = 128
    histoarchitectural_depth: int = 4
    fourier_bands: int = 16
    fourier_max_freq: float = 10.0

    gat_layers: int = 3
    spatial_knn: int = 6
    feature_knn: int = 10
    use_niche_jk: bool = True
    use_niche_residual: bool = False
    niche_gate_hidden: int = 64

    # Fuse a target-nucleus mask-pooled RGB feature into the foundation
    # embedding before the Histoarchitectural Context and Niche Context branches.
    use_nucleus_context: bool = False
    nucleus_dim: int = 256
    nucleus_chunk_size: int = 128

    morphological_dim: int = 256
    densenet_init_features: int = 32
    densenet_growth: int = 12
    densenet_block_layers: Tuple[int, ...] = (4, 4, 4)
    densenet_bn_size: int = 4
    densenet_compression: float = 0.5
    # Micro-batch size for the Morphological Context encoder (0 = no chunking).
    morphological_chunk_size: int = 256

    branch_fusion_heads: int = 4

    def __post_init__(self) -> None:
        if isinstance(self.active_branches, str):
            self.active_branches = (self.active_branches,)
        else:
            self.active_branches = tuple(self.active_branches)
        active = set(self.active_branches)
        unknown = active.difference(BRANCH_ORDER)
        if unknown:
            raise ValueError(f"Unknown branches: {sorted(unknown)}")
        if not self.active_branches:
            raise ValueError("At least one branch must be active")
        if len(active) != len(self.active_branches):
            raise ValueError("active_branches must not contain duplicates")
        self.active_branches = tuple(name for name in BRANCH_ORDER if name in active)
        if self.use_nucleus_context and not active.intersection({"histoarchitectural_context", "niche_context"}):
            raise ValueError(
                "use_nucleus_context requires Histoarchitectural Context or Niche Context"
            )
        if self.nucleus_dim <= 0 or self.nucleus_chunk_size < 0:
            raise ValueError("nucleus_dim must be positive and nucleus_chunk_size >= 0")


def load_config(resolution, path=None):
    path = path or Path(__file__).resolve().parents[1] / "configs" / f"{resolution}.yaml"
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    validate_config(config, resolution)
    train = config["train"]
    if train["branch_reduction"] not in ("mean", "sum") or train["selection"] not in ("gene_pcc", "gene_cell_mean"):
        raise ValueError("Invalid branch reduction or checkpoint selection")
    if train["grad_accum_steps"] < 1 or train["epochs"] < 1:
        raise ValueError("epochs and grad_accum_steps must be positive")
    return config


def validate_config(config, resolution):
    cell = resolution == "cell"
    if config["resolution"] != resolution or config["model"]["use_nucleus_context"] != cell:
        raise ValueError("Resolution and nucleus encoder settings do not match")
    expr = config["expression"]
    name, factor = ("scaled_log1p", "scale") if cell else ("log_cpm", "target_sum")
    if expr["transform"] != name or expr[factor] <= 0:
        raise ValueError(f"Expected {name} with a positive {factor}")
