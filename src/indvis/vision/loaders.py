"""Classification dataset and train/val loaders built from the audited manifest."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from ..common import portable_path
from ..data.manifest import ManifestRecord, load_manifest, load_split_ids
from .transforms import build_transform

# Only train/val are loadable here: the official test split must not be touched
# until the final evaluation.
ALLOWED_SPLITS = ("train", "val")


def load_classification_sample(
    root: Path, record: ManifestRecord, canvas: tuple[int, int], transform, check_image_size: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read an audited sample with the shared classification preprocessing."""
    path = root / record.image_path
    try:
        with Image.open(path) as image:
            image.load()
            image = image.convert("RGB")
            if check_image_size and image.size != (record.width, record.height):
                raise ValueError(
                    f"{record.sample_id}: image size {image.size} differs from the audited manifest "
                    f"{(record.width, record.height)}; the dataset changed since the audit"
                )
            pixels = transform(image)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"image missing for sample {record.sample_id}: {path}") from exc

    if pixels.shape != (3, *canvas):
        raise RuntimeError(f"{record.sample_id}: transform produced {tuple(pixels.shape)}, expected {(3, *canvas)}")
    if not torch.isfinite(pixels).all():
        raise RuntimeError(f"{record.sample_id}: transform produced non-finite values")
    return pixels, torch.tensor(float(record.label), dtype=torch.float32)


class ClassificationDataset(Dataset):
    """(image, label) pairs resolved through the audited manifest."""

    def __init__(
        self,
        root: str | Path,
        records: dict[str, ManifestRecord],
        ids: list[str],
        canvas: tuple[int, int],
        transform,
        subset: str,
        check_image_size: bool = True,
    ) -> None:
        if subset not in ALLOWED_SPLITS:
            raise ValueError(
                f"subset {subset!r} is not loadable at this milestone (allowed: {ALLOWED_SPLITS}). "
                "The official test split is reserved for the final evaluation."
            )
        missing = [sample_id for sample_id in ids if sample_id not in records]
        if missing:
            raise KeyError(f"{len(missing)} id(s) from the {subset} split are absent from the manifest: {missing[:5]}")
        if not ids:
            raise ValueError(f"split {subset!r} is empty")
        self.root = Path(root)
        self.records = [records[sample_id] for sample_id in ids]
        self.ids = list(ids)
        self.canvas = (int(canvas[0]), int(canvas[1]))
        self.transform = transform
        self.subset = subset
        self.check_image_size = check_image_size

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return load_classification_sample(self.root, self.records[index], self.canvas, self.transform, self.check_image_size)


def _worker_init(worker_id: int) -> None:
    # Deterministic augmentation across runs with the same seed.
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed + worker_id)
    torch.manual_seed(seed + worker_id)


def build_dataloaders(
    root: str | Path,
    manifest_path: str | Path,
    split_dir: str | Path,
    canvas: tuple[int, int],
    batch_size: int,
    num_workers: int,
    seed: int,
    augmentation: dict | None = None,
    limit_train: int | None = None,
    limit_val: int | None = None,
    device: str = "cpu",
) -> tuple[DataLoader, DataLoader, dict[str, object]]:
    """Train/val loaders plus a small stats dict for logging and run metadata."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    augmentation = augmentation or {}

    records = load_manifest(manifest_path)
    train_ids = load_split_ids(split_dir, "train")
    val_ids = load_split_ids(split_dir, "val")

    # Guard: split files must agree with the audited "official split" field.
    for subset, ids in (("train", train_ids), ("val", val_ids)):
        wrong = [sample_id for sample_id in ids if records[sample_id].split != "train"]
        if wrong:
            raise ValueError(
                f"{subset} split contains {len(wrong)} sample(s) that are not part of the official train set "
                f"(e.g. {wrong[:3]}); refusing to train on the reserved test data"
            )

    if limit_train is not None:
        if limit_train <= 0:
            raise ValueError(f"limit_train must be positive, got {limit_train}")
        train_ids = train_ids[:limit_train]
    if limit_val is not None:
        if limit_val <= 0:
            raise ValueError(f"limit_val must be positive, got {limit_val}")
        val_ids = val_ids[:limit_val]

    train_transform = build_transform(canvas, train=True, **augmentation)
    val_transform = build_transform(canvas, train=False, **augmentation)

    train_dataset = ClassificationDataset(root, records, train_ids, canvas, train_transform, "train")
    val_dataset = ClassificationDataset(root, records, val_ids, canvas, val_transform, "val")

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.startswith("cuda"),
        drop_last=False,
        generator=generator,
        worker_init_fn=_worker_init,
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.startswith("cuda"),
        drop_last=False,
        persistent_workers=num_workers > 0,
    )

    train_positives = sum(records[sample_id].label for sample_id in train_ids)
    val_positives = sum(records[sample_id].label for sample_id in val_ids)
    stats: dict[str, object] = {
        "manifest": portable_path(manifest_path),
        "train_samples": len(train_ids),
        "train_positives": int(train_positives),
        "val_samples": len(val_ids),
        "val_positives": int(val_positives),
        "train_prevalence": train_positives / len(train_ids),
        "val_prevalence": val_positives / len(val_ids),
        "canvas": list(canvas),
        "augmentation": dict(augmentation),
    }
    return train_loader, val_loader, stats
