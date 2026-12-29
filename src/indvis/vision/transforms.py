"""Image preprocessing and augmentation.

Preprocessing decision (documented in ``docs/experiment-plan.md``):

* Images are portrait panels of varying size (median 229 x 637 px, i.e. width x
  height). Squashing them to a square distorts exactly the geometry that defines
  a scratch, so every image is **resized with the aspect ratio preserved and then
  padded** onto a fixed canvas.
* Padding uses the image's own median colour instead of black: a black border is
  an artificial high-contrast edge that the network could latch onto.
* Normalisation uses ImageNet statistics for both model families so the choice of
  model does not change the input distribution.
* Augmentation is applied to training samples only. No random crop (defects are
  small and could be cropped away), no vertical flip (defect orientation is
  physically meaningful).
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps
from torchvision import transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ResizePad:
    """Aspect-ratio-preserving resize followed by padding to a fixed canvas."""

    def __init__(self, canvas: tuple[int, int]) -> None:
        height, width = canvas
        if height <= 0 or width <= 0:
            raise ValueError(f"canvas must be positive, got {canvas}")
        self.height = int(height)
        self.width = int(width)

    def __call__(self, image: Image.Image) -> Image.Image:
        # Median colour of a downscaled copy is cheap and avoids a black border.
        sample = np.asarray(image.resize((32, 32), Image.BILINEAR))
        pad_colour = tuple(int(value) for value in np.median(sample.reshape(-1, sample.shape[-1]), axis=0))
        return ImageOps.pad(image, (self.width, self.height), method=Image.BICUBIC, color=pad_colour)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"ResizePad(canvas=({self.height}, {self.width}))"


class RandomRotate:
    """Small rotation about the centre, filling the corners with the image median colour."""

    def __init__(self, degrees: float) -> None:
        if degrees < 0:
            raise ValueError(f"rotation degrees must be >= 0, got {degrees}")
        self.degrees = float(degrees)

    def __call__(self, image: Image.Image) -> Image.Image:
        if self.degrees == 0:
            return image
        sample = np.asarray(image.resize((16, 16), Image.BILINEAR))
        fill = tuple(int(value) for value in np.median(sample.reshape(-1, sample.shape[-1]), axis=0))
        angle = float(np.random.uniform(-self.degrees, self.degrees))
        return image.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=fill)


def build_transform(
    canvas: tuple[int, int],
    train: bool = False,
    hflip: bool = False,
    rotation_degrees: float = 0.0,
    color_jitter: float = 0.0,
) -> T.Compose:
    """Training transform when ``train=True``; deterministic preprocessing otherwise."""
    ops: list = []
    if train:
        if hflip:
            ops.append(T.RandomHorizontalFlip(p=0.5))
        if rotation_degrees > 0:
            ops.append(RandomRotate(rotation_degrees))
        if color_jitter > 0:
            ops.append(T.ColorJitter(brightness=color_jitter, contrast=color_jitter))
    ops.append(ResizePad(canvas))
    ops.append(T.ToTensor())
    ops.append(T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    return T.Compose(ops)
