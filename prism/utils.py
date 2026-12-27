from pathlib import Path
import numpy as np
import torch

from .config import EmbeddingConfig, ModelConfig, validate_config
from .metrics import nonnegative_expression
from .model import PRISM


def build_model(config, genes):
    return PRISM(ModelConfig(**config["model"]),
                 EmbeddingConfig(use_slide_embedding=config["resolution"] == "spot"),
                 len(genes))


def load_model(path, resolution, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    validate_config(config, resolution)
    genes = checkpoint["genes"]
    model = build_model(config, genes)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model.eval().to(device), config, genes


def save_predictions(output, ids, genes, raw, config):
    output = Path(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    cell = config["resolution"] == "cell"
    scale = config["expression"].get("scale", 1.0) if cell else 1.0
    expression = nonnegative_expression(raw) / scale
    with output.open("xb") as stream:
        np.savez_compressed(
            stream, ids=np.asarray(ids, dtype=str), genes=np.asarray(genes, dtype=str),
            resolution=config["resolution"], raw=raw, expression=expression,
            unit="log1p_count" if cell else "log1p_cpm",
            scale=scale, target_sum=config["expression"].get("target_sum", 0),
        )
