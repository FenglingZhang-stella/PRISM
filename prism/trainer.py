"""Train on one spatial graph at a time and select weights by validation PCC."""
import csv
import math
import sys
import time
import warnings

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from tqdm.auto import tqdm

from .dataset import (align_counts, counts_path, expression, load_sample, model_inputs,
                      read_positions, read_table, region_indices)
from .losses import compute_loss
from .metrics import finite_mean, mean_gene_pcc, mean_spot_pcc, nonnegative_expression
from .utils import build_model


class RegionBatches:
    """Load one source at a time and crop only the current graph."""

    def __init__(self, folders, config, genes, device, shuffle=False):
        self.folders = folders
        self.config = config
        self.genes = genes
        self.device = device
        self.shuffle = shuffle
        self.regions = {}
        for folder in folders:
            coords = read_positions(folder)
            self.regions[folder] = region_indices(coords, config["resolution"])

    def __len__(self):
        return sum(map(len, self.regions.values()))

    def __iter__(self):
        order = torch.randperm(len(self.folders)) if self.shuffle else range(len(self.folders))
        for index in order:
            folder = self.folders[index]
            rgb, coords, labels, vectors = load_sample(self.config["resolution"], folder)
            counts = align_counts(counts_path(folder), coords.index, self.genes)
            regions = self.regions[folder]
            steps = torch.randperm(len(regions)) if self.shuffle else range(len(regions))
            for i in steps:
                rows = regions[i]
                region = (rgb, coords.iloc[rows], labels, vectors[rows])
                target = expression(counts.iloc[rows], self.config["expression"])
                yield model_inputs(region, self.device), torch.from_numpy(target)[None].to(self.device)


def check_validation_targets(targets, selection):
    """Match the per-slide Spot and pooled Cell PCC definitions before fitting."""
    gene_ok = position_ok = False
    n = 0
    lo = hi = None
    for values in targets:
        if selection == "gene_pcc":
            gene_ok |= len(values) >= 3 and np.any(np.ptp(values, axis=0) > 0)
        else:
            n += len(values)
            lo = values.min(0) if lo is None else np.minimum(lo, values.min(0))
            hi = values.max(0) if hi is None else np.maximum(hi, values.max(0))
            position_ok |= values.shape[1] >= 3 and np.any(np.ptp(values, axis=1) > 0)
    if selection == "gene_cell_mean":
        gene_ok = n >= 3 and np.any(hi > lo)
        if not position_ok:
            raise ValueError("Validation cell PCC is undefined. Check gene count and variation within cells.")
    if not gene_ok:
        raise ValueError("Validation gene PCC is undefined. Check for all-zero or constant targets and too few positions.")


@torch.no_grad()
def validate(model, batches, selection, *, details=None, desc="Validation"):
    model.eval()
    targets, predictions, scores, positions = [], [], [], []
    squared_error, size = 0.0, 0
    with tqdm(batches, desc=desc, unit="region", miniters=1) as progress:
        for batch, target in progress:
            pred = nonnegative_expression(model(**batch).pred_final[0].cpu().numpy())
            truth = target[0].cpu().numpy()
            if selection == "gene_cell_mean":
                targets.append(truth)
                predictions.append(pred)
            scores.append(mean_gene_pcc(truth, pred))
            positions.append(mean_spot_pcc(truth, pred))
            squared_error += np.square(truth.astype(float) - pred).sum()
            size += truth.size
            progress.set_postfix(gene_pcc=f"{scores[-1]:.4f}", position_pcc=f"{positions[-1]:.4f}", refresh=False)
    if not size:
        raise ValueError("Validation has no observations")
    position = finite_mean(positions)
    if selection == "gene_pcc":
        gene = score = finite_mean(scores)
    else:
        gene = mean_gene_pcc(np.concatenate(targets), np.concatenate(predictions))
        score = 0.5 * (gene + position)
    if details is not None:
        details.update(val_gene_pcc=gene, val_position_pcc=position, val_rmse=math.sqrt(squared_error / size))
    return score


def fit(config, train, val, output, device, check_only):
    torch.manual_seed(config["train"]["seed"])
    genes = read_table(counts_path(train[0])).columns.tolist()
    train_batches = RegionBatches(train, config, genes, device, shuffle=True)
    val_batches = RegionBatches(val, config, genes, device)
    check_validation_targets(
        (expression(align_counts(counts_path(folder), read_positions(folder).index, genes),
                    config["expression"]) for folder in val),
        config["train"]["selection"],
    )
    if check_only:
        for batches in (train_batches, val_batches):
            for _ in tqdm(batches, desc="Checking", unit="region"):
                pass
        return
    model = build_model(config, genes).to(device)
    train_model(model, config, genes, train_batches, val_batches, output)


def train_model(model, config, genes, train_batches, val_batches, output):
    cfg = config["train"]
    selection = cfg["selection"]
    if isinstance(val_batches, (list, tuple)):
        check_validation_targets((target[0].cpu().numpy() for _, target in val_batches), selection)
    output.mkdir(parents=True)
    optimizer = AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    warmup = cfg["warmup_epochs"]
    minimum = cfg["lr_min_ratio"]

    def schedule(epoch):
        if epoch < warmup:
            return (epoch + 1) / warmup
        progress = (epoch - warmup) / max(1, cfg["epochs"] - warmup)
        return minimum + (1 - minimum) * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = LambdaLR(optimizer, schedule)
    accumulation = cfg["grad_accum_steps"]
    best, best_epoch = -math.inf, None
    position_name = f"val_{config['resolution']}_pcc"
    fields = ["epoch", "lr", "loss", "mse_final", "corr_loss", "branch_morphological",
              "branch_niche", "branch_histoarchitectural", "val_gene_pcc", position_name,
              "val_rmse", selection, "best_score", "best_epoch", "seconds"]
    with (output / "history.csv").open("x", newline="") as stream:
        log = csv.DictWriter(stream, fieldnames=fields)
        log.writeheader()
        stream.flush()
        epochs = tqdm(range(1, cfg["epochs"] + 1), desc="Training", unit="epoch", disable=not sys.stderr.isatty())
        for epoch in epochs:
            started = time.monotonic()
            title = f"Epoch {epoch}/{cfg['epochs']}"
            lr = optimizer.param_groups[0]["lr"]
            model.train()
            optimizer.zero_grad(set_to_none=True)
            totals = {}
            with tqdm(train_batches, desc=f"{title} Train", unit="region", miniters=1) as progress:
                for i, (batch, target) in enumerate(progress):
                    parts = {}
                    loss = compute_loss(
                        model(**batch), target, batch["mask"], fusion=len(model.active_branches) > 1,
                        corr_weight=cfg["corr_weight"], branch_reduction=cfg["branch_reduction"],
                        branch_distill_alpha=cfg["branch_distill_alpha"],
                        branch_loss_weight=cfg["branch_loss_weight"], components=parts,
                    )
                    group_size = min(accumulation, len(train_batches) - (i // accumulation) * accumulation)
                    (loss / group_size).backward()
                    if (i + 1) % accumulation == 0 or i + 1 == len(train_batches):
                        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"], error_if_nonfinite=True)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                    parts["loss"] = loss.detach()
                    for name, value in parts.items():
                        totals[name] = totals.get(name, 0.0) + value.item()
                    progress.set_postfix(loss=f"{totals['loss'] / (i + 1):.5f}", lr=f"{lr:.2g}", refresh=False)
                    del loss, batch, target
            scheduler.step()
            row = {name: total / len(train_batches) for name, total in totals.items()}
            score = validate(model, val_batches, selection, details=row, desc=f"{title} Validation")
            row[position_name] = row.pop("val_position_pcc")
            state = dict(epoch=epoch, model_state=model.state_dict(), config=config, genes=genes)
            if not math.isfinite(score):
                warnings.warn(f"{title} has undefined {selection}. Skipping checkpoint selection.", RuntimeWarning)
            elif score > best:
                best, best_epoch = score, epoch
                torch.save(state, output / "best.pth")
            if epoch == cfg["epochs"]:
                torch.save(state, output / "last.pth")
            row.update(epoch=epoch, lr=lr, best_score=best if best_epoch else None, best_epoch=best_epoch,
                       seconds=round(time.monotonic() - started, 2))
            row[selection] = score
            log.writerow(row)
            stream.flush()
            tqdm.write(f"{title}  {selection} {score:.5f}  RMSE {row['val_rmse']:.5f}  Best epoch {best_epoch}")
    if best_epoch is None:
        raise RuntimeError(f"No finite validation {selection} in any epoch. Only last.pth was saved.")
