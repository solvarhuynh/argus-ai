"""Train and score the A8 baselines using the frozen fit and validation splits."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader

from ..common import sha256_file
from ..data.manifest import load_manifest, load_split_ids
from ..evaluation.segmentation import (
    LOGIT_EDGES,
    best_pooled_dice,
    best_region_iou,
    evaluate_pixels,
    logit_histogram,
    predicted_mask,
    region_hit_rates,
    scores_by_defect_size,
    select_pixel_threshold,
    threshold_sensitivity,
    threshold_table,
)
from .segmentation_data import MASK_THRESHOLD, PairTransform, SegmentationDataset, restore_to_original
from .segmentation_model import UNet, a9_loss, loss_parts


def load_sets(root: Path, manifest: Path, splits: Path, canvas: tuple[int, int], *, hflip: bool = False):
    records = load_manifest(manifest)
    fit, val = (load_split_ids(splits, subset) for subset in ("train", "val"))
    if len(set(fit + val)) != len(fit) + len(val):
        raise ValueError("fit and validation IDs must be unique and disjoint")
    transform = PairTransform(canvas)
    return (
        SegmentationDataset(root, records, fit, subset="train", transform=PairTransform(canvas, hflip=hflip)),
        SegmentationDataset(root, records, val, subset="val", transform=transform),
    )


def original_mask(dataset: SegmentationDataset, index: int) -> np.ndarray:
    record = dataset.records[index]
    with Image.open(dataset.root / record.mask_path) as source:
        mask = np.asarray(source.convert("L")) > MASK_THRESHOLD
    if mask.shape != (record.height, record.width) or bool(mask.any()) != bool(record.label):
        raise ValueError(f"{record.sample_id}: mask differs from audited dimensions or label")
    return mask


def train_mask_baseline(fit: SegmentationDataset) -> torch.Tensor:
    height, width = fit.canvas
    counts = np.zeros((height, width), dtype=np.float64)
    for i, record in enumerate(fit.records):
        mask = original_mask(fit, i)
        if record.label:
            resized = ImageOps.pad(Image.fromarray(mask), (width, height), method=Image.Resampling.NEAREST)
            counts += np.asarray(resized)
    p = np.clip(counts / len(fit), 1e-6, 1 - 1e-6)
    return torch.from_numpy(np.log(p / (1 - p)))[None]


def original_predictions(val, predictions):
    count = 0
    for index, logits in enumerate(predictions):
        if index >= len(val):
            raise ValueError("received more predictions than validation images")
        record = val.records[index]
        original = restore_to_original(logits, (record.width, record.height))
        count += 1
        yield index, original, original_mask(val, index)
    if count != len(val):
        raise ValueError("expected one prediction per validation image")


def validation_best_dice(val, predictions) -> float:
    pooled = np.zeros((2, LOGIT_EDGES.size + 1), dtype=np.int64)
    for _, original, mask in original_predictions(val, predictions):
        pooled += logit_histogram(original, mask)
    return best_pooled_dice(pooled)


def score_validation(val: SegmentationDataset, predictions, *, n_boot: int = 1000) -> dict:
    histograms, defective = [], []
    for index, original, mask in original_predictions(val, predictions):
        histograms.append(logit_histogram(original, mask))
        if val.records[index].label:
            defective.append((original, mask))

    histograms = np.stack(histograms)
    try:
        chosen = select_pixel_threshold(histograms, defective)
    except ValueError as error:
        if str(error) != "every threshold exceeds the false-alarm limit":
            raise
        return {
            "threshold": None,
            "targets_met": False,
            "missed_targets": [str(error)],
            "highest_grid_threshold": threshold_table(histograms, defective, [float(LOGIT_EDGES[-1])])[0],
        }
    threshold = chosen["threshold"]
    sensitivity = threshold_sensitivity(histograms, defective, threshold)
    result = next(row for row in sensitivity["rows"] if row["threshold"] == threshold)
    return {
        **evaluate_pixels(histograms, threshold, n_boot=n_boot),
        **result,
        **region_hit_rates([best_region_iou(predicted_mask(logits, threshold), mask) for logits, mask in defective]),
        "threshold_sensitivity": sensitivity,
        "by_defect_size": scores_by_defect_size(defective, threshold),
    }


def train_epoch(model, loader, device, optimizer=None) -> float:
    training = optimizer is not None
    model.train(training)
    bce_sum = dice_sum = images = defect_images = 0
    with torch.set_grad_enabled(training):
        for pixels, masks in loader:
            bce, dice = loss_parts(model(pixels.to(device)), masks.to(device))
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss = 0.5 * (bce.mean() + dice.sum() / max(1, dice.numel()))
                loss.backward()
                optimizer.step()
            bce_sum += bce.detach().sum().item()
            dice_sum += dice.detach().sum().item()
            images += bce.numel()
            defect_images += dice.numel()
    return 0.5 * (bce_sum / images + dice_sum / max(1, defect_images))


def model_predictions(model, loader, device):
    model.eval()
    for pixels, _ in loader:
        with torch.inference_mode():
            logits = model(pixels.to(device)).cpu()
        yield from logits


def train_a9_epoch(model, loader, device, optimizer, loss_name: str) -> float:
    model.train()
    total = 0.0
    for pixels, masks in loader:
        optimizer.zero_grad(set_to_none=True)
        loss = a9_loss(model(pixels.to(device)), masks.to(device), loss_name)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(pixels)
    return total / len(loader.dataset)


def fit_model(
    fit, val, config: dict, output: Path, device: torch.device, *, resume: bool = False, signature: dict, sync_checkpoint=None,
):
    seed = config["seed"]
    torch.manual_seed(seed)
    model = UNet(config["model"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=0.0001)
    generator = torch.Generator().manual_seed(seed)
    fit_loader = DataLoader(fit, batch_size=config["batch_size"], shuffle=True, generator=generator)
    val_loader = DataLoader(val, batch_size=config["batch_size"])
    last = output / "last.pt"
    history = []
    best_epoch = 0
    best_loss = float("inf")
    a9 = config.get("checkpoint_metric") == "max_pooled_dice"
    if resume:
        checkpoint = torch.load(last, map_location="cpu", weights_only=True)
        if checkpoint["signature"] != signature:
            raise ValueError("checkpoint config, data or provenance differs")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        generator.set_state(checkpoint["generator"])
        if "cpu_rng" in checkpoint:
            torch.set_rng_state(checkpoint["cpu_rng"])
        history = checkpoint["history"]
        best_epoch, best_loss = checkpoint["best_epoch"], checkpoint["best_loss"]
    elif last.exists() or any(output.glob("best-*.pt")):
        raise FileExistsError(f"checkpoint already exists in {output}; use resume or a new output directory")
    for epoch in range(len(history) + 1, config["epochs"] + 1):
        if len(history) - best_epoch >= config["patience"]:
            break
        started = time.monotonic()
        train_loss = train_a9_epoch(model, fit_loader, device, optimizer, config["loss"]) if a9 else (
            train_epoch(model, fit_loader, device, optimizer)
        )
        trained = time.monotonic()
        if a9:
            dice = validation_best_dice(val, model_predictions(model, val_loader, device))
            ranking_loss = -dice
            row = {
                "epoch": epoch, "train_loss": train_loss, "validation_best_pooled_dice": dice,
                "train_seconds": trained - started, "validation_seconds": time.monotonic() - trained,
            }
        else:
            ranking_loss = train_epoch(model, val_loader, device)
            row = {"epoch": epoch, "train_loss": train_loss, "validation_loss": ranking_loss}
        if not np.isfinite([train_loss, ranking_loss]).all():
            raise ValueError(f"non-finite loss at epoch {epoch}")
        history.append(row)
        print(history[-1], flush=True)
        if ranking_loss < best_loss:
            best_epoch, best_loss = epoch, ranking_loss
            save_checkpoint(model.state_dict(), output / f"best-{best_epoch}.pt")
        save_checkpoint({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "signature": signature,
            "generator": generator.get_state(), "history": history, "best_epoch": best_epoch, "best_loss": best_loss,
            "cpu_rng": torch.get_rng_state(),
        }, last)
        # Prune only after last.pt points at a saved best checkpoint.
        for previous_best in output.glob("best-*.pt"):
            if previous_best.name != f"best-{best_epoch}.pt":
                previous_best.unlink()
        if sync_checkpoint is not None:
            sync_checkpoint()
    best = output / f"best-{best_epoch}.pt"
    model.load_state_dict(torch.load(best, map_location=device, weights_only=True))
    return model_predictions(model, val_loader, device), {"history": history, "best_epoch": best_epoch, "checkpoint": str(best)}


def save_checkpoint(state, path: Path) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def experiment_config(model: str, seed: int, *, smoke: bool = False, epochs: int = 20) -> dict:
    return {
        "model": model, "seed": seed, "canvas": [640, 256], "smoke": smoke,
        "epochs": 1 if smoke else epochs, "batch_size": 4, "patience": 5, "lr": 0.0003,
        "n_boot": 0 if smoke else 1000,
    }


def smoke_subset(dataset: SegmentationDataset, subset: str) -> SegmentationDataset:
    records = dataset.records
    ids = [record.sample_id for record in records if record.label][:4]
    ids += [record.sample_id for record in records if not record.label][:4]
    by_id = {record.sample_id: record for record in records}
    return SegmentationDataset(dataset.root, by_id, ids, subset=subset, transform=dataset.transform)


def run(config, root, manifest, splits, output, provenance, *, device="cpu", resume=False, expected_hashes=None, sync_checkpoint=None):
    start = time.monotonic()
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    output.mkdir(parents=True, exist_ok=True)
    signature = {
        "config": config, "source": provenance,
        "data_sha256": {path.name: sha256_file(path) for path in (manifest, splits / "train.txt", splits / "val.txt")},
    }
    if expected_hashes is not None and signature["data_sha256"] != expected_hashes:
        raise ValueError("segmentation fit/validation hashes differ from the local audit")
    fit, val = load_sets(root, manifest, splits, tuple(config["canvas"]), hflip=config.get("hflip", False))
    if config["smoke"]:
        fit, val = smoke_subset(fit, "train"), smoke_subset(val, "val")
        signature["smoke_ids"] = {"train": fit.ids, "val": val.ids}
    training = {}
    if config["model"] == "B0":
        logits = train_mask_baseline(fit)
        predictions = (logits for _ in range(len(val)))
    else:
        predictions, training = fit_model(
            fit, val, config, output, device, resume=resume, signature=signature, sync_checkpoint=sync_checkpoint,
        )
    validation = score_validation(val, predictions, n_boot=config["n_boot"])
    memory = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    return {
        **signature, "training": training, "validation": validation, "device": str(device),
        "elapsed_seconds": time.monotonic() - start, "peak_cuda_bytes": memory,
    }
