"""Evaluate nonnegative predictions against aligned counts on the model scale."""
import argparse
import json
from pathlib import Path

import numpy as np

from prism.config import load_config
from prism.dataset import align_counts, counts_path, expression, read_positions
from prism.metrics import mean_gene_pcc, mean_spot_pcc, nonnegative_expression


def evaluate(resolution, sample, prediction):
    ids = read_positions(sample).index
    with np.load(prediction, allow_pickle=False) as data:
        if "resolution" in data and str(data["resolution"]) != resolution:
            raise ValueError("Prediction resolution differs from the requested resolution")
        if not np.array_equal(ids.to_numpy(dtype=str), data["ids"]):
            raise ValueError("Prediction IDs or row order differ from coordinates")
        genes = data["genes"].tolist()
        pred = nonnegative_expression(data["raw"].astype(np.float64))
        config = load_config(resolution)["expression"]
        factor = "target_sum" if resolution == "spot" else "scale"
        if factor in data:
            config[factor] = float(data[factor])
    counts = align_counts(counts_path(sample), ids, genes)
    true = expression(counts, config).astype(np.float64)
    if pred.shape != true.shape:
        raise ValueError("Prediction and expression shapes differ")
    return {
        "resolution": resolution, "positions": len(ids),
        "mean_gene_pcc": mean_gene_pcc(true, pred),
        f"mean_{resolution}_pcc": mean_spot_pcc(true, pred),
        "rmse_model_scale": float(np.sqrt(np.mean((pred - true)**2))),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", required=True, choices=["spot", "cell"])
    parser.add_argument("--sample", required=True, type=Path)
    parser.add_argument("--prediction", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.resolution, args.sample, args.prediction)
    for key, value in report.items():
        if key.endswith("_pcc") and not np.isfinite(value):
            report[key] = None
    print(json.dumps(report, indent=2, allow_nan=False))
