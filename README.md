# PRISM

## Introduction

PRISM predicts spatial gene expression from hematoxylin and eosin (H&E) images at **spot and single-cell resolution**. It takes an image and a set of tissue locations and returns an expression matrix with one row per spot or cell and one column per gene.
<img width="2370" height="677" alt="image" src="https://github.com/user-attachments/assets/a6dce1f9-9a68-45da-bb60-0f3c8498c83c" />

Two cells with similar shapes can lie in very different tissue environments. PRISM combines features from a frozen Prov-GigaPath encoder with three complementary views of each location.

- **[Morphological Context (M)](prism/modules/morphology.py)** uses a lightweight DenseNet to learn local features directly from the H&E patch.
- **[Niche Context (N)](prism/modules/niche.py)** builds two graphs. One connects nearby locations and the other connects locations with similar image features. A learned gate combines their representations.
- **[Histoarchitectural Context (H)](prism/modules/histoarchitecture.py)** uses Perceiver IO to relate each location to the wider tissue region through a shared set of latent tokens.

For single cells, a [nuclear encoder](prism/modules/nucleus.py) uses the instance mask to isolate the target nucleus within its patch. The [fusion layer](prism/modules/fusion.py) learns how much each active branch contributes at each location and combines their features before predicting expression.

[![PRISM architecture showing feature extraction, the three context branches and adaptive fusion](assets/framework.png)](assets/framework.png)

[Graphical abstract](assets/graphical_abstract.png) · [Installation](#installation-tutorial) · [Datasets](#dataset-download) · [Tutorial](#tutorial) · [Reproducibility](#reproducibility)

## Repository structure

```text
PRISM/
├── assets/                         # Graphical abstract, architecture and prediction plots
├── checkpoints/                    # Place separately downloaded weights here
│   ├── spot.pth                    # Spot model
│   ├── cell.pth                    # Single-cell model
│   └── crc.pth                     # Fine-tuned single-cell model
├── configs/
│   ├── spot.yaml                   # Spot model and training settings
│   └── cell.yaml                   # Cell model and training settings
├── examples/
│   ├── demo/
│   │   ├── spot/                   # H&E, coordinates, features, counts and predictions
│   │   └── cell/                   # Cell inputs, nuclear mask, previews and predictions
│   └── tutorials/
│       ├── 01_spot_level.ipynb     # Spot training, validation and inference
│       └── 02_cell_level.ipynb     # Single-cell training, validation and inference
├── preprocessing/
│   ├── README.md                   # Input formats and annotated examples
│   ├── __main__.py                 # Assemble a sample from individual input files
│   ├── prepare_spot.py             # Check spot coordinates
│   ├── prepare_cell.py             # Match cell IDs and centers to nuclear masks
│   ├── extract_features.py         # Extract Prov-GigaPath features
│   ├── segmentation.py             # Run optional nuclear segmentation
│   └── requirements-optional.txt   # Extra dependencies for feature extraction
├── prism/
│   ├── modules/                    # Context branches, nuclear encoder and fusion
│   ├── config.py                   # Load and validate model settings
│   ├── dataset.py                  # Align measurements and build spatial regions
│   ├── images.py                   # Read images and crop patches
│   ├── model.py                    # Assemble PRISM and its prediction heads
│   ├── trainer.py                  # Train, validate and select checkpoints
│   ├── losses.py                   # Compute prediction and auxiliary losses
│   ├── metrics.py                  # Compute expression correlations
│   ├── utils.py                    # Load weights and save predictions
│   └── visualization.py            # Draw expression and correlation plots
├── reproducibility/
│   ├── *.csv, *.npz, *.jpg         # Tables, spatial data and images for the comparison
│   ├── plot.py                     # Regenerate the comparison figure
│   └── comparison.png              # Reference figure
├── train.py                        # Check inputs or train a model
├── predict.py                      # Predict expression with a checkpoint
├── evaluate.py                     # Compare predictions with measurements
├── environment.yml                 # Conda environment
├── requirements.txt                # Python dependencies
├── LICENCE                         # Licence and attributions
└── README.md                       # This guide
```

## Installation Tutorial

Run the commands from the PRISM root. The [Conda environment](environment.yml) uses Python 3.11 and installs the [pinned packages](requirements.txt), including PyTorch 2.3.0, PyTorch Geometric 2.6.1 and JupyterLab.

```bash
# Create the environment and check the installed packages.
conda env create -f environment.yml
conda activate prism
python -m pip check
```

If you already have a clean Python 3.11 environment, run `python -m pip install -r requirements.txt` instead. The tutorials run on CPU and automatically select CUDA when available. Our reference environment used an RTX A6000 and [PyTorch with CUDA 12.1](https://pytorch.org/get-started/previous-versions/).

## Dataset Download

**The tutorials include prepared [Spot](examples/demo/spot/) and [Cell](examples/demo/cell/) examples.** You can go straight to the [tutorial](#tutorial) without downloading the full datasets.

The following public datasets were used for model training, comparison and fine-tuning in the study.

| Dataset | How we used it | Download |
| --- | --- | --- |
| HER2ST | Paired H&E sections and spatial expression measurements from HER2-positive breast tumors for spot-level prediction. | [Zenodo · 4751624](https://zenodo.org/records/4751624) |
| Cutaneous squamous cell carcinoma (cSCC) | Spatial measurements and corresponding histology for comparing combinations of context branches. | [GEO · GSE144240](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE144240) |
| Xenium human breast cancer | Single-cell expression profiles paired with post-Xenium H&E images for training and testing across sections. | [10x Genomics · Breast cancer preview](https://www.10xgenomics.com/products/xenium-in-situ/preview-dataset-human-breast) · [Predesigned panel](https://www.10xgenomics.com/datasets/ffpe-human-breast-with-pre-designed-panel-1-standard) |
| Visium HD human colorectal cancer | H&E images and high-resolution spatial counts aggregated to cells for fine-tuning and evaluation. | [10x Genomics · Colorectal cancer](https://www.10xgenomics.com/platforms/visium/product-family/dataset-human-crc) |


### Prepare your own data

Use one directory per section or cell region. The [input guide](preprocessing/README.md) shows real rows from the examples and a short script to check your files.

```text
spot/                      cell/
├── image.jpg              ├── image.tif
├── coords.csv             ├── coords.csv
├── features.npz           ├── features.npz
└── counts.csv             ├── counts.csv
                           └── mask.tif
```

Keep the rows of `features.npz` in the same order as `coords.csv`. For Cell, each coordinate ID must match a nucleus label in `mask.tif`. Include raw counts in `counts.csv` for training and evaluation. Inference only needs the image, positions, features and, for Cell, the mask.

## Pretrained Models

Pretrained PRISM checkpoints are available on
[GitHub Releases](https://github.com/FenglingZhang-stella/PRISM/releases)

Download the required checkpoints and place them in
the `checkpoints/` directory at the repository root.

The model architecture and gene order are automatically
restored from each checkpoint during inference.
## Tutorial

Open [01 · Spot-level prediction](examples/tutorials/01_spot_level.ipynb) or [02 · Single-cell prediction](examples/tutorials/02_cell_level.ipynb). Both notebooks include the training progress, validation output and prediction plots from an example run.

```bash
# Start JupyterLab from the PRISM root and open examples/tutorials/.
jupyter lab
```

### Step 1. Load the example and check alignment

Choose a workflow in the first code cell, then run the notebook from the top.

- **Train from scratch.** Leave `train_from_scratch = True` to train for three epochs, evaluate the best checkpoint and then explore the released model.
- **Use a released model.** Set `train_from_scratch = False` and create a `checkpoints/` directory next to `train.py`. Place `spot.pth` or `cell.pth` there. The notebook skips steps 2–4.
- **Explore saved predictions.** Set `train_from_scratch = False` and leave out the checkpoint. Step 5 reads the bundled prediction matrix.

The notebook loads the prepared sample and displays the coordinate table alongside the first rows of the count matrix. Use the [demo previews](examples/demo/README.md) to check that the spot centers or nuclear outlines align with the tissue.

| Spot centers on H&E | Nuclear instance mask | Nuclei on H&E |
| :---: | :---: | :---: |
| <img src="examples/demo/spot/spot_overlay.png" alt="Spot centers over tissue" height="170"> | <img src="examples/demo/cell/mask_preview.png" alt="Colored nuclear instance labels" height="170"> | <img src="examples/demo/cell/cell_overlay.png" alt="Nuclear contours over tissue" height="170"> |

To inspect either sample in a separate Python session, run the following from the repository root.

```python
from pathlib import Path
from prism.dataset import align_counts, load_sample

# Change "cell" to "spot" to inspect the other example.
resolution = "cell"
sample = Path("examples/demo") / resolution
image, coords, mask, features = load_sample(resolution, sample)

# Match measurement rows to coordinate IDs before comparing them.
counts = align_counts(sample / "counts.csv", coords.index)
print(coords.head(2))
print(counts.iloc[:2, :5])
```

### Step 2. Split the data and choose branches

The notebooks reserve the lower portion of the image for validation using `pixel_y`. They build separate graphs for the training and validation regions. Edit the following settings in step 2 before running the configuration cells.

```python
# Hold out approximately one fifth of the positions.
validation_fraction = 0.20

# Both training tutorials start with all three branches.
branches = ["morphological_context", "niche_context", "histoarchitectural_context"]

# Use the short tutorial schedule. False selects the schedule in configs/.
use_demo_schedule = True
```

To train a two-branch model, remove one name from `branches`. For Cell, keep N or H active because the nuclear encoder supplies features to these branches.

### Step 3. Train PRISM

Run the training cell. The [trainer](prism/trainer.py) uses AdamW with a one-epoch warm-up followed by cosine decay in the tutorial. Separate progress bars track training and validation. Each run writes to a new directory under `outputs/spot/` or `outputs/cell/`.

This excerpt from the training cell uses the two graphs created in step 2.

```python
# Fit one training graph and evaluate on the separate validation graph.
if train_from_scratch:
    train_model(model, config, genes, [train_batch], [val_batch], output)

    # Read the history for this run and inspect the selected epoch.
    history = pd.read_csv(output / "history.csv")
    display(history[["epoch", "lr", "loss", "best_epoch"]])
```

<details>
<summary><strong>Inside the model · How PRISM combines the active branches</strong></summary>

In this excerpt from [MultiBranchFusion.forward](prism/modules/fusion.py), each position has one feature vector per active branch. The attention operation models interactions between the branches. The gate assigns a weight to each branch at that position.

```python
# Group the branch vectors belonging to the same spot or cell.
branches = torch.stack(branch_features, dim=2)
batch, spots, n_branches, hidden = branches.shape
flat = branches.view(batch * spots, n_branches, hidden)

# Query all active branches with their mean feature vector.
query = flat.mean(dim=1, keepdim=True)
attention, _ = self.mha(query, flat, flat)
attention = attention.view(batch, spots, hidden)

# Normalize the branch weights and add the attention output.
weights = F.softmax(self.gate(torch.cat(branch_features, dim=-1)), dim=-1)
fused = sum(
    weights[..., i : i + 1] * branch_features[i]
    for i in range(n_branches)
)
return self.norm(fused + attention), weights
```

</details>

### Step 4. Validate and export held-out predictions

Open the epoch history in the notebook to see which epoch was selected. Spot uses the mean gene-wise Pearson correlation. Cell averages the gene-wise and cell-wise correlations. Step 4 reloads `best.pth` and writes the validation results for the held-out region.

```text
outputs/<resolution>/<run>/
├── history.csv                # Training and validation history
├── best.pth                   # Checkpoint selected on the validation region
├── last.pth                   # Final training epoch
├── validation.csv             # Evaluation of the selected checkpoint
└── held_out/
    ├── predictions.csv        # Labeled expression matrix for held-out positions
    └── predictions.npz        # Raw outputs, expression, IDs and gene names
```

### Step 5. Predict with a released model

Step 5 uses the **full example**. It reports whether it ran inference or read `released_predictions.npz`. The [loader](prism/utils.py) restores the architecture and gene order from the checkpoint. The released Spot model uses M + N + H. The released Cell model uses N + H with the nuclear encoder. You can keep the training settings in step 2 unchanged.

For command-line inference, place the matching weights in `checkpoints/` and choose a new output path for each run.

```bash
# Predict one expression profile per spot.
python predict.py --resolution spot --sample examples/demo/spot \
  --checkpoint checkpoints/spot.pth --output outputs/spot/predictions.npz

# Predict one expression profile per cell.
python predict.py --resolution cell --sample examples/demo/cell \
  --checkpoint checkpoints/cell.pth --output outputs/cell/predictions.npz

# Compare the Cell predictions with measured counts from the same sample.
python evaluate.py --resolution cell --sample examples/demo/cell \
  --prediction outputs/cell/predictions.npz
```

For the fine-tuned model, use `--resolution cell --checkpoint checkpoints/crc.pth` with the corresponding prepared input. Load only trusted weights.

The notebook writes `released/predictions.csv` inside the run directory. To convert a saved NumPy archive to CSV yourself, use the example below.

```python
from pathlib import Path
import numpy as np
import pandas as pd

# For a fresh CLI run, use Path("outputs/cell/predictions.npz").
path = Path("examples/demo/cell/released_predictions.npz")
with np.load(path, allow_pickle=False) as data:
    # Preserve the exact row and column order recorded at inference.
    expression = pd.DataFrame(data["expression"], index=data["ids"], columns=data["genes"])

# Export one row per cell with gene names as column headers.
Path("outputs").mkdir(exist_ok=True)
expression.to_csv("outputs/cell_expression.csv", index_label="id")
```

The archive preserves signed regression outputs in `raw`. The exported `expression` matrix clips negative predictions to zero and removes the training scale factor. Its units are `log1p(CPM)` for Spot and `log1p(count)` for Cell.

### Step 6. Visualize the predictions

The final cell saves `released/expression_comparison.png` for the genes with the greatest variation across positions. Each violin spans that gene’s own 0–1 range. This display scaling leaves the exported expression matrix unchanged. With measured counts, the notebook also plots the distribution of gene-wise correlations.

| [Spot predictions](assets/spot_predictions.png) | [Cell predictions](assets/cell_predictions.png) |
| :---: | :---: |
| [![Spot expression distributions](assets/spot_predictions.png)](assets/spot_predictions.png) | [![Cell expression distributions](assets/cell_predictions.png)](assets/cell_predictions.png) |

### Train on your own samples

Start with [spot.yaml](configs/spot.yaml) or [cell.yaml](configs/cell.yaml). Keep the same gene panel across samples. For independent evaluation, group regions from each patient or slide into a single split and reserve a separate test set. Replace the example paths below with your prepared directories.

```bash
# Check the training and validation inputs before fitting.
python train.py --resolution cell --config configs/cell.yaml \
  --train samples/train_a samples/train_b --val samples/validation --check-only

# Train on the same split and save the checkpoints in a new directory.
python train.py --resolution cell --config configs/cell.yaml \
  --train samples/train_a samples/train_b --val samples/validation \
  --output outputs/cell_run

# Apply the selected model to an independent test sample.
python predict.py --resolution cell --sample samples/test \
  --checkpoint outputs/cell_run/best.pth --output outputs/test/predictions.npz
```

## Reproducibility

The [reproducibility folder](reproducibility/) contains the source tables, spatial data, tissue images and [plotting script](reproducibility/plot.py) for the comparison figure. Run the following command from the repository root.

```bash
# Rebuild the figure in a new output directory.
python reproducibility/plot.py --output-dir outputs/reproducibility
```

The script writes `comparison.png` and `comparison.pdf`. Compare them with the [reference image](reproducibility/comparison.png) below.

[![Comparison of expression prediction methods using the supplied tables and images](reproducibility/comparison.png)](reproducibility/comparison.png)

The script redraws the figure from saved results. Repeating the full training and benchmarking experiments requires the complete prepared datasets, original splits, training configurations and outputs from the comparison methods.

[Input guide](preprocessing/README.md) · [Demo gallery](examples/demo/README.md) · [Licence and attributions](LICENCE)
