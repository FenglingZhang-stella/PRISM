# Prepare a PRISM sample

Use the [Spot example](../examples/demo/spot/) or [Cell example](../examples/demo/cell/) as a template. Keep the image and all files for one slide or region in the same directory. Run the commands on this page from the PRISM root.

## Files to provide

| File | Spot | Cell | Contents |
| --- | --- | --- | --- |
| `image.jpg` or `image.tif` | Required | Required | One 8-bit RGB H&E image. The loader also accepts `.jpeg`, `.png` and `.tiff`. |
| `coords.csv` | Required | Required for a prepared sample | One row per location, in feature order. |
| `features.npz` | Required for cached inputs | Required for cached inputs | Two arrays named `ids` and `features`. |
| `mask.tif` | Omit | Required for a prepared sample | Integer instance labels in the same pixel grid as the image. |
| `counts.csv` | For training or evaluation | For training or evaluation | Measured, nonnegative raw counts with one column per gene. |

For TIFF inputs, use uncompressed images and masks to avoid extra codec dependencies. The demo folders also contain visual previews and `released_predictions.npz`. These are reference outputs. Leave them out of new samples.

## Coordinates and masks

Pixel coordinates use the top-left image origin. `pixel_x` is the column and `pixel_y` is the row, both zero-based. The optional pair `x,y` gives spatial coordinates for graph construction. If you omit both, the loader uses the pixel coordinates.

**Spot** · First two rows from [coords.csv](../examples/demo/spot/coords.csv). Spot IDs can be strings. The grid coordinates and image pixels serve different purposes.

```csv
id,x,y,pixel_x,pixel_y
B4_10x14,10,14,2555.02,3792.05
B4_10x15,10,15,2562.55,4090.9
```

**Cell** · First two rows from [coords.csv](../examples/demo/cell/coords.csv). Each `id` is a positive integer matching a label in `mask.tif`. Label `0` denotes background. A binary foreground mask cannot distinguish multiple nuclei.

```csv
id,x,y,pixel_x,pixel_y
480012,1175.654891304348,128.6485507246398,1176,128
480015,1557.6968130921632,137.47372954349703,1558,136
```

The Cell loader checks that the image and mask have the same height and width, and that each pixel center lies within one pixel of its label’s centroid. Use the integer TIFF for computation. The colored PNG is only a preview.

| [Instance labels](../examples/demo/cell/mask_preview.png) | [Outlines on H&E](../examples/demo/cell/cell_overlay.png) |
| :---: | :---: |
| <img src="../examples/demo/cell/mask_preview.png" alt="Colored instance labels" width="245"> | <img src="../examples/demo/cell/cell_overlay.png" alt="The same nuclei on H&E" width="245"> |

## Counts and features

The first two rows and first five genes from the [Cell count table](../examples/demo/cell/counts.csv) illustrate the layout.

```csv
id,GATA3,SERPINA3,MYH11,TPD52,KRT5
480012,11,5,0,0,0
480015,9,2,0,3,0
```

For example, the row for `480012` refers to mask label `480012` and the feature vector with that ID. The [loader](../prism/dataset.py) aligns counts by ID and checks gene names. Use unique IDs and gene names. Include the full target panel in every count file. When evaluating a checkpoint, match its gene set.

Provide raw counts. Spot training computes `log1p(1e6 × count / row_total)` using the genes in the supplied matrix. Cell training computes `5 × log1p(count)` with the default configuration. Changing the Spot panel also changes the normalization denominator.

| Array | Shape | Convention |
| --- | --- | --- |
| `ids` | `(N,)` | Unicode strings in exactly the same row order as `coords.csv` |
| `features` for Spot | `(N, 2304)` | Repeat the same 768-dimensional slide vector in each row, followed by that spot’s 1536-dimensional tile vector |
| `features` for Cell | `(N, 1536)` | One 1536-dimensional tile vector per nucleus |

`N` is the number of coordinate rows. Use finite numeric arrays. For pretrained inference, use the same encoder and feature convention as the checkpoint.

### Check a prepared sample

Run this example with the supplied files first. Change `resolution` and `sample` together when checking your own directory.

```python
from pathlib import Path
import numpy as np
from prism.dataset import align_counts, load_sample

resolution = "cell"
sample = Path("examples/demo") / resolution

# Validate the image, coordinate bounds, feature dimensions and Cell mask.
image, coords, labels, features = load_sample(resolution, sample)

# Confirm that the feature rows have exactly the same IDs as the coordinates.
with np.load(sample / "features.npz", allow_pickle=False) as cache:
    np.testing.assert_array_equal(cache["ids"].astype(str), coords.index.to_numpy(str))

# Measurements are optional for inference. Align them by ID when available.
if (sample / "counts.csv").is_file():
    counts = align_counts(sample / "counts.csv", coords.index)
    print(counts.iloc[:2, :5])

print("Image size", image.size, "Feature matrix", features.shape)
```

To check several training and validation folders together, use [`train.py --check-only`](../README.md#train-on-your-own-samples). For large Cell inputs, the command-line tools process spatial groups of up to 1,000 cells and preserve the original row order on export.

<details>
<summary><strong>Optional tools for uncached images</strong></summary>

The demos already include features and the Cell instance mask. For new images, `python -m preprocessing` can assemble a prepared sample. Pass `--features` to reuse an aligned cache and `--mask` to reuse a Cell instance mask.

**Feature extraction.** Use a separate [Prov-GigaPath environment](https://github.com/prov-gigapath/prov-gigapath/tree/3505f87e197d167522be491bb3f18fb5a08ca584) with Python 3.9 and CUDA 11.8. From the Prov-GigaPath checkout, run

```bash
# Install the encoder in its own environment.
conda env create -f environment.yaml
conda activate gigapath
python -m pip install -e .
```

Return to the PRISM root. The weights directory must contain `pytorch_model.bin`. Spot extraction also uses `slide_encoder.pth` and requires a CUDA device.

```bash
# Install the optional dependencies only in the encoder environment.
python -m pip install -r preprocessing/requirements-optional.txt
export GIGAPATH_WEIGHTS=/path/to/gigapath/weights

# Build a new Spot directory from an image and coordinates.
python -m preprocessing --resolution spot --image image.tif \
  --coords coords.csv --output prepared/spot
```

**Nuclear segmentation.** If you have no mask, install [HoVer-Net](https://github.com/vqdang/hover_net/tree/67e2ce5e3f1a64a2ece77ad1c24233653a9e0901) separately using its `environment.yml`. Use an original-mode checkpoint without a type classification head. For matched training counts, supply the original mask with the correct IDs.

```bash
# Point the segmentation subprocess to its separate Python environment.
export HOVERNET_ROOT=/path/to/hover_net
export HOVERNET_PYTHON=/path/to/hovernet/bin/python
export HOVERNET_WEIGHTS=/path/to/hovernet_checkpoint.tar

# Segment an image and extract Cell features for inference.
python -m preprocessing --resolution cell --image region.tif --output prepared/cell
```

</details>

[Back to PRISM](../README.md) · [Optional dependencies](requirements-optional.txt)
