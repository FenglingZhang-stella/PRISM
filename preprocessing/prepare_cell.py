import numpy as np
import pandas as pd
import tifffile

from .segmentation import segment


def mask_centroids(labels):
    # Compact each stripe separately so sparse instance IDs never size an array.
    chunks = []
    for top in range(0, labels.shape[0], 128):
        block = labels[top:top + 128]
        if block.min() < 0:
            raise ValueError("Instance labels must be nonnegative")
        y, x = np.nonzero(block)
        if not len(x):
            continue
        ids, inverse = np.unique(block[y, x], return_inverse=True)
        chunks.append(pd.DataFrame({
            "area": np.bincount(inverse),
            "pixel_x": np.bincount(inverse, weights=x),
            "pixel_y": np.bincount(inverse, weights=y + top),
        }, index=ids))
    if not chunks:
        raise ValueError("No nuclei detected")
    sums = pd.concat(chunks).groupby(level=0).sum()
    centers = sums[["pixel_x", "pixel_y"]].div(sums["area"], axis=0)
    centers.index = centers.index.astype(str)
    centers.index.name = "id"
    return centers


def prepare_cell(rgb, positions, mask):
    if mask is None:
        labels = segment(rgb)
    elif isinstance(mask, np.ndarray):
        labels = mask
    else:
        labels = tifffile.imread(mask, out="memmap")
    if labels.shape != (rgb.height, rgb.width) or labels.dtype.kind not in "iu":
        raise ValueError("Expected an integer H x W instance mask aligned with the image")
    centers = mask_centroids(labels)
    if positions is None:
        return centers, labels
    if not {"pixel_x", "pixel_y"} <= set(positions):
        raise ValueError("Cell coordinates require pixel_x and pixel_y")
    missing = positions.index.difference(centers.index)
    if len(missing):
        raise ValueError(f"Cell ID {missing[0]} has no instance in the mask")
    pixels = positions[["pixel_x", "pixel_y"]].to_numpy(dtype=float)
    offset = np.linalg.norm(pixels - centers.loc[positions.index].to_numpy(), axis=1)
    # Allow one pixel for rounding the crop center. Graph coordinates may use a different origin.
    bad = np.flatnonzero(~np.isfinite(offset) | (offset > 1.0))
    if bad.size:
        i = bad[0]
        raise ValueError(f"Cell {positions.index[i]} is {offset[i]:.2f} pixels from its mask centroid "
                         "(maximum 1 pixel). Check image registration and pixel coordinates.")
    return positions, labels
