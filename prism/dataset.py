"""One complete spot slide or one cell region per forward pass."""

import json

import numpy as np
import pandas as pd
import tifffile

from .images import read_image


def read_table(path):
    frame = pd.read_csv(path, dtype={"id": str, "spot_id": str}, keep_default_na=False)
    if "id" not in frame and "spot_id" in frame:
        frame = frame.rename(columns={"spot_id": "id"})
    if "id" not in frame or frame.empty or frame.id.eq("").any():
        raise ValueError(f"{path} requires a nonempty id column")
    return frame.set_index("id", verify_integrity=True)


def region_metadata(folder):
    path = folder / "region_meta.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def counts_path(folder):
    return folder / region_metadata(folder).get("counts_file", "counts.csv")


def read_positions(folder):
    meta = region_metadata(folder)
    if not meta:
        return read_table(folder / "coords.csv")
    df = pd.read_csv(folder / meta["selection_file"], dtype={"id_histology": str})
    if "selected" in df:
        df = df.loc[df.selected == 1]
    if df.empty or df.id_histology.isna().any():
        raise ValueError(f"Expected selected cells with instance IDs in {folder}")
    df = df.set_index("id_histology", verify_integrity=True).rename_axis("id")
    positions = df[["x_local", "y_local"]].rename(columns={"x_local": "x", "y_local": "y"})
    bounds = meta["bounds_global_he"]
    # Round in the original H&E coordinate system before translating to this window.
    centers = np.rint(df[["he_x", "he_y"]].to_numpy(dtype=np.float32))
    positions[["pixel_x", "pixel_y"]] = centers - [bounds["x0"], bounds["y0"]]
    return positions


def expression(counts, config):
    values = counts.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Expected finite, nonnegative counts")
    if config["transform"] == "log_cpm":
        total = values.sum(axis=1, keepdims=True)
        total[total == 0] = 1
        return np.log1p(values / total * config["target_sum"]).astype(np.float32)
    return (config["scale"] * np.log1p(values)).astype(np.float32)


def align_counts(path, ids, genes=None):
    counts = read_table(path)
    if set(counts.index) != set(ids):
        raise ValueError(f"Count IDs do not match coordinates in {path}")
    if genes is not None and set(counts.columns) != set(genes):
        raise ValueError(f"Gene panel mismatch in {path}")
    return counts.loc[ids, genes if genes is not None else counts.columns]


def sample_paths(folder):
    images = [p for p in folder.glob("image.*") if p.suffix.lower() in
              (".tif", ".tiff", ".jpg", ".jpeg", ".png")]
    if len(images) != 1:
        raise ValueError(f"Expected one image.* in {folder}")
    mask = folder / "mask.tif"
    return images[0], folder / "coords.csv", mask if mask.exists() else None, folder / "features.npz"


def inputs(resolution, image, coords, mask=None, features=None):
    positions = read_table(coords) if coords is not None else None
    return _prepare(resolution, read_image(image), positions, mask, features)


def _prepare(resolution, rgb, positions, mask, features):
    from preprocessing.prepare_cell import prepare_cell
    from preprocessing.prepare_spot import prepare_spot
    from preprocessing.extract_features import extract_features

    if resolution == "cell":
        positions, labels = prepare_cell(rgb, positions, mask)
    else:
        if mask is not None:
            raise ValueError("Spot mode does not accept an instance mask")
        labels = None
    positions = prepare_spot(positions)
    ids = positions.index.to_numpy(dtype=str)
    xy = positions[["x", "y"]].to_numpy(dtype=np.float32)
    pixels = positions[["pixel_x", "pixel_y"]].to_numpy(dtype=np.float32)
    if not np.isfinite(xy).all() or not np.isfinite(pixels).all():
        raise ValueError("Coordinates must be finite")
    centers = np.rint(pixels).astype(int)
    if (centers < 0).any() or (centers >= rgb.size).any():
        raise ValueError("A center falls outside the H&E image")
    if features is None:
        vectors = extract_features(rgb, pixels, resolution)
    elif isinstance(features, np.ndarray):
        vectors = features.astype(np.float32, copy=False)
    else:
        with np.load(features, allow_pickle=False) as data:
            if not np.array_equal(data["ids"].astype(str), ids):
                raise ValueError("Feature IDs or row order do not match coordinates")
            vectors = data["features"].astype(np.float32)
    width = 2304 if resolution == "spot" else 1536
    if vectors.shape != (len(ids), width) or not np.isfinite(vectors).all():
        raise ValueError(f"Expected {len(ids)} finite feature vectors of length {width}")
    return rgb, positions, labels, vectors


def load_sample(resolution, folder):
    meta = region_metadata(folder)
    if not meta:
        return inputs(resolution, *sample_paths(folder))
    if resolution != "cell" or meta["cell_crop_size"] != 256:
        raise ValueError("Expected a Cell region with 256-pixel crops")
    positions = read_positions(folder)
    ids = np.load(folder / meta["cell_id_file"], allow_pickle=False).reshape(-1)
    if not np.array_equal(ids.astype(str), positions.index):
        raise ValueError("Region feature IDs or row order differ from selection")
    features = np.load(folder / meta["tile_embedding_file"], mmap_mode="r", allow_pickle=False)
    rgb = read_image(folder / meta["he_image_path"])
    labels = tifffile.imread(folder / meta["nucleus_segmentation_path"], out="memmap")
    if labels.shape != (rgb.height, rgb.width):
        raise ValueError("H&E and mask dimensions differ")
    x0, y0, x1, y1 = (meta["bounds_global_he"][key] for key in ("x0", "y0", "x1", "y1"))
    if not (0 <= x0 < x1 <= rgb.width and 0 <= y0 < y1 <= rgb.height):
        raise ValueError("Region bounds fall outside the H&E image")
    window = rgb.crop((x0, y0, x1, y1))
    return _prepare(resolution, window, positions, labels[y0:y1, x0:x1], features)


def region_indices(positions, resolution, max_cells=1000):
    """Keep each slide intact for Spot. Bisect Cell regions along the longer axis."""
    rows = np.arange(len(positions))
    if resolution == "spot":
        return [rows]
    if max_cells < 1:
        raise ValueError("max_cells must be positive")
    pixels = positions[["pixel_x", "pixel_y"]].to_numpy(dtype=float)
    pending = [rows]
    regions = []
    while pending:
        group = pending.pop()
        if len(group) <= max_cells:
            regions.append(np.sort(group))
            continue
        xy = pixels[group]
        axis = np.ptp(xy, axis=0).argmax()
        ordered = group[np.argsort(xy[:, axis], kind="stable")]
        mid = len(ordered) // 2
        pending.extend((ordered[mid:], ordered[:mid]))
    return regions


def model_inputs(sample, device):
    import torch

    rgb, positions, labels, vectors = sample
    if labels is not None and len(positions) > 1000:
        raise ValueError("Use region_indices to build one Cell graph per region (up to 1000 cells)")
    radius = 56 if labels is None else 128
    size = 2 * radius
    centers = np.rint(positions[["pixel_x", "pixel_y"]].to_numpy(np.float32)).astype(int)
    tiles = np.empty((len(centers), 3, size, size), dtype=np.uint8)
    masks = None
    if labels is not None:
        masks = np.zeros((len(centers), 1, size, size), dtype=bool)
        height, width = labels.shape
    for i, (x, y) in enumerate(centers):
        patch = rgb.crop((x-radius, y-radius, x+radius, y+radius))
        tiles[i] = np.asarray(patch).transpose(2, 0, 1)
        if masks is not None:
            x0, y0 = max(0, x-radius), max(0, y-radius)
            x1, y1 = min(width, x+radius), min(height, y+radius)
            dx, dy = x0 - (x-radius), y0 - (y-radius)
            masks[i, 0, dy:dy+y1-y0, dx:dx+x1-x0] = labels[y0:y1, x0:x1] == int(positions.index[i])
            if not masks[i].any():
                raise ValueError(f"No pixels for nucleus {positions.index[i]} in its patch")
    return dict(
        embedding=torch.from_numpy(vectors).unsqueeze(0).to(device),
        coords=torch.tensor(positions[["x", "y"]].values, dtype=torch.float32, device=device)[None],
        mask=torch.ones((1, len(centers)), dtype=torch.bool, device=device),
        tiles=torch.from_numpy(tiles)[None],
        nucleus_masks=torch.from_numpy(masks)[None] if masks is not None else None,
    )
