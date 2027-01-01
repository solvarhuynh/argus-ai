"""Load aligned image-mask pairs from the frozen train and validation splits."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.transforms import functional as TF

from ..data.manifest import ManifestRecord
from .loaders import ClassificationDataset, load_classification_sample
from .transforms import IMAGENET_MEAN, IMAGENET_STD, ResizePad

DEFAULT_CANVAS = (640, 256)
MASK_THRESHOLD = 127


class PairTransform:
    """Resize and pad both inputs alike; sample spatial augmentation once per pair."""

    def __init__(
        self,
        canvas: tuple[int, int] = DEFAULT_CANVAS,
        *,
        hflip: bool = False,
        rotation_degrees: float = 0.0,
        brightness: float = 0.0,
    ) -> None:
        if not math.isfinite(rotation_degrees) or rotation_degrees < 0:
            raise ValueError("rotation_degrees must be finite and nonnegative")
        if not 0 <= brightness <= 1:
            raise ValueError("brightness must be in [0, 1]")
        self.resize_image = ResizePad(canvas)
        self.canvas = (self.resize_image.height, self.resize_image.width)
        self.hflip = hflip
        self.rotation_degrees = rotation_degrees
        self.brightness = brightness

    def __call__(self, image: Image.Image, mask: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
        if image.size != mask.size:
            raise ValueError(f"image size {image.size} differs from mask size {mask.size}")
        if self.hflip and torch.rand(()).item() < 0.5:
            image = ImageOps.mirror(image)
            mask = ImageOps.mirror(mask)
        if self.rotation_degrees:
            angle = (2 * torch.rand(()).item() - 1) * self.rotation_degrees
            sample = np.asarray(image.resize((16, 16), Image.Resampling.BILINEAR))
            fill = tuple(int(value) for value in np.median(sample.reshape(-1, 3), axis=0))
            image = image.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=fill)
            mask = mask.rotate(angle, resample=Image.Resampling.NEAREST, fillcolor=0)
        if self.brightness:
            factor = 1 + (2 * torch.rand(()).item() - 1) * self.brightness
            image = TF.adjust_brightness(image, factor)

        height, width = self.canvas
        image = self.resize_image(image)
        mask = ImageOps.pad(mask, (width, height), method=Image.Resampling.NEAREST, color=0)
        pixels = TF.normalize(TF.to_tensor(image), IMAGENET_MEAN, IMAGENET_STD)
        target = TF.pil_to_tensor(mask).gt(MASK_THRESHOLD).float()
        return pixels, target


class SegmentationDataset(ClassificationDataset):
    """Return an RGB tensor and a single-channel binary mask for each sample."""

    def __init__(
        self,
        root: str | Path,
        records: dict[str, ManifestRecord],
        ids: list[str],
        *,
        subset: str = "train",
        transform: PairTransform | None = None,
    ) -> None:
        transform = transform if transform is not None else PairTransform()
        super().__init__(root, records, ids, transform.canvas, transform, subset)
        for record in self.records:
            if record.split != "train":
                raise ValueError(f"{record.sample_id}: segmentation accepts only official train IDs; test is reserved")

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        record = self.records[index]
        if not record.mask_path:
            raise FileNotFoundError(f"{record.sample_id}: mask_path is missing from the manifest")
        mask_path = self.root / record.mask_path
        try:
            with Image.open(mask_path) as source:
                mask = source.convert("L")
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"{record.sample_id}: mask file not found: {mask_path}") from exc
        if mask.size != (record.width, record.height):
            raise ValueError(f"{record.sample_id}: mask size {mask.size} differs from audited image size")
        if (mask.getextrema()[1] > MASK_THRESHOLD) != bool(record.label):
            raise ValueError(f"{record.sample_id}: image label does not match mask")

        # Reuse the classification reader without moving pair augmentation into the train loader.
        target = None

        def transform_image(image: Image.Image) -> torch.Tensor:
            nonlocal target
            pixels, target = self.transform(image, mask)
            return pixels

        pixels, _ = load_classification_sample(self.root, record, self.canvas, transform_image)
        assert target is not None
        return pixels, target
