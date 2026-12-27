"""Build one portable PRISM sample from an H&E region and aligned tables."""
import argparse
from pathlib import Path
import shutil

import numpy as np
import tifffile

from prism.dataset import align_counts, inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", required=True, choices=["spot", "cell"])
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    for name in ("mask", "coords", "counts", "features"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new sample directory")
    if args.resolution == "cell" and args.counts and not args.mask:
        parser.error("Training counts need a matched mask with the same instance IDs")
    _, positions, labels, features = inputs(args.resolution, args.image, args.coords, args.mask, args.features)
    counts = align_counts(args.counts, positions.index) if args.counts else None
    out = args.output
    out.mkdir(parents=True)
    shutil.copyfile(args.image, out / ("image" + args.image.suffix.lower()))
    positions.to_csv(out / "coords.csv", index_label="id")
    if labels is not None:
        tifffile.imwrite(out / "mask.tif", labels, compression="deflate", metadata=None)
    if counts is not None:
        counts.to_csv(out / "counts.csv", index_label="id")
    np.savez_compressed(out / "features.npz", ids=positions.index.to_numpy(dtype=str), features=features)
    print(f"Prepared {len(positions)} positions in {out}")


if __name__ == "__main__":
    main()
