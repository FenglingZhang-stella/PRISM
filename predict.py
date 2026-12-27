"""Predict from a sample directory or an image with optional cached features."""
import argparse
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

from prism.dataset import inputs, load_sample, model_inputs, region_indices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", choices=["spot", "cell"], required=True)
    parser.add_argument("--checkpoint", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--sample", type=Path)
    source.add_argument("--image", type=Path)
    parser.add_argument("--coords", type=Path)
    parser.add_argument("--mask", type=Path)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"])
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    if args.sample and (args.mask or args.coords or args.features):
        parser.error("Use --image with individual input files")
    import torch
    from prism.utils import load_model, save_predictions

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, config, genes = load_model(args.checkpoint, args.resolution, device)
    if args.sample:
        sample = load_sample(args.resolution, args.sample)
    else:
        sample = inputs(args.resolution, args.image, args.coords, args.mask, args.features)
    rgb, coords, labels, features = sample
    raw = np.empty((len(coords), len(genes)), dtype=np.float32)
    regions = region_indices(coords, args.resolution)
    with torch.inference_mode():
        for rows in tqdm(regions, desc="Prediction", unit="region"):
            region = (rgb, coords.iloc[rows], labels, features[rows])
            raw[rows] = model(**model_inputs(region, device)).pred_final[0].cpu().numpy()
    save_predictions(args.output, coords.index, genes, raw, config)
    print(f"Saved predictions to {args.output}")


if __name__ == "__main__":
    main()
