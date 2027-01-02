"""Audit frozen train/val image-mask pairs and save an A6 alignment gallery."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps
from scipy.ndimage import binary_dilation, label

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from indvis.common import resolve_path  # noqa: E402
from indvis.data.manifest import load_manifest, load_split_ids  # noqa: E402
from indvis.evaluation.segmentation import evaluate_pixels, logit_histogram  # noqa: E402
from indvis.vision.segmentation_data import (  # noqa: E402
    DEFAULT_CANVAS,
    MASK_THRESHOLD,
    PairTransform,
    SegmentationDataset,
    restore_to_original,
)
from indvis.vision.transforms import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402


def save_overlay(clean: SegmentationDataset, augmented: SegmentationDataset, indices: list[int], path: Path) -> None:
    height, width = clean.canvas
    header = 24
    gallery = Image.new("RGB", (len(indices) * width, 2 * (height + header)), "#161b22")
    draw = ImageDraw.Draw(gallery)
    mean = torch.tensor(IMAGENET_MEAN)[:, None, None]
    std = torch.tensor(IMAGENET_STD)[:, None, None]
    for column, index in enumerate(indices):
        for row, (dataset, caption) in enumerate(((clean, "original orientation"), (augmented, "flip + rotation"))):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(3)
                pixels, target = dataset[index]
            rgb = ((pixels * std + mean).clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()
            mask = target[0].numpy().astype(bool)
            rgb[binary_dilation(mask, iterations=2) & ~mask] = (255, 32, 32)
            x, y = column * width, row * (height + header)
            draw.text((x + 5, y + 5), f"{dataset.ids[index]} | {caption}", fill="white")
            gallery.paste(Image.fromarray(rgb), (x, y + header))
    gallery.save(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/raw/KolektorSDD2")
    parser.add_argument("--manifest", default="data/manifests/dataset_manifest.jsonl")
    parser.add_argument("--splits", default="data/splits")
    parser.add_argument("--canvas", nargs=2, type=int, default=DEFAULT_CANVAS, metavar=("H", "W"))
    parser.add_argument("--out", default="runs/a6")
    args = parser.parse_args(argv)
    torch.set_num_threads(2)

    root, out = resolve_path(args.data_root), resolve_path(args.out)
    records = load_manifest(resolve_path(args.manifest))
    fit = load_split_ids(resolve_path(args.splits), "train")
    val = load_split_ids(resolve_path(args.splits), "val")
    ids = fit + val
    if len(set(ids)) != len(ids):
        raise ValueError("train and validation IDs must be unique and disjoint")
    transform = PairTransform(tuple(args.canvas))
    clean = SegmentationDataset(root, records, ids, transform=transform)
    height, width = clean.canvas
    original_pixels = sum(record.width * record.height for record in clean.records)
    original_defect_pixels = canvas_defect_pixels = 0
    original_regions = lost_regions = 0
    raw_areas, canvas_areas, comparison_areas = [], [], []
    # A perfect prediction, resized back to the original image, limits the Dice each canvas can reach.
    round_trips = {"canvas": [], "448x160": []}
    # Keep per-image stress measurements for choosing informative overlay examples.
    rotation_stress = []

    for index, record in enumerate(clean.records):
        _, target = clean[index]
        if not record.label:
            continue
        canvas_area = int(torch.count_nonzero(target))
        canvas_defect_pixels += canvas_area
        canvas_areas.append(canvas_area)

        with Image.open(root / record.mask_path) as source:
            binary = source.convert("L").point(lambda value: 255 if value > MASK_THRESHOLD else 0)
        area = binary.histogram()[255]
        original_defect_pixels += area
        raw_areas.append(area)
        # Give each 8-connected region its own ID so nearest-neighbor preserves its identity.
        regions, count = label(np.asarray(binary) != 0, structure=np.ones((3, 3), dtype=bool))
        resized_regions = ImageOps.pad(Image.fromarray(regions), (width, height), method=Image.Resampling.NEAREST, color=0)
        original_regions += count
        lost_regions += count - int(np.count_nonzero(np.unique(np.asarray(resized_regions))))
        comparison = ImageOps.pad(binary, (160, 448), method=Image.Resampling.NEAREST, color=0)
        comparison_areas.append(comparison.histogram()[255])
        comparison_target = torch.from_numpy(np.array(comparison) / 255.0)[None]
        for name, perfect in (("canvas", target), ("448x160", comparison_target)):
            restored = restore_to_original(perfect * 2 - 1, binary.size)
            round_trips[name].append(logit_histogram(restored, np.asarray(binary) // 255))
        rotated = min(
            binary.rotate(angle, resample=Image.Resampling.NEAREST, fillcolor=0).histogram()[255]
            for angle in (-3, 3)
        )
        left, top, right, bottom = binary.getbbox()
        edge_distance = min(left, top, record.width - right, record.height - bottom)
        rotation_stress.append((rotated / area, edge_distance, area, index))

    if not raw_areas:
        raise ValueError("the audited splits contain no defective samples")
    metrics = {
        "canvas_hw": [height, width],
        "fit_images": len(fit),
        "validation_images": len(val),
        "defective_images": len(raw_areas),
        "missing_masks": 0,
        "original_defect_pixels": original_defect_pixels,
        "original_pixels": original_pixels,
        "original_defect_fraction": original_defect_pixels / original_pixels,
        "smallest_original_defect_px": min(raw_areas),
        "lost_defects_on_canvas": canvas_areas.count(0),
        "original_connected_regions": original_regions,
        "lost_connected_regions_on_canvas": lost_regions,
        "smallest_remaining_defect_px": min((area for area in canvas_areas if area), default=0),
        "canvas_defect_fraction": canvas_defect_pixels / (len(ids) * height * width),
        "smallest_remaining_defect_px_at_448x160": min((area for area in comparison_areas if area), default=0),
        **{
            f"dice_ceiling_{name}": {key: scores[key] for key in ("dice", "mean_image_dice")}
            for name, scores in (
                (name, evaluate_pixels(np.stack(counts), 0.0, n_boot=0)) for name, counts in round_trips.items()
            )
        },
        "lost_defects_at_rotation_plus_minus_3deg": sum(fraction == 0 for fraction, *_ in rotation_stress),
        "minimum_retained_area_fraction_at_rotation_plus_minus_3deg": min(row[0] for row in rotation_stress),
    }

    smallest = sorted(rotation_stress, key=lambda row: row[2])[:2]
    chosen = [row[3] for row in smallest]
    nearest_edge = sorted(rotation_stress, key=lambda row: (row[1], row[0]))
    chosen.extend(row[3] for row in nearest_edge if row[3] not in chosen)
    chosen = chosen[:4]
    augmented = SegmentationDataset(root, records, ids, transform=PairTransform(tuple(args.canvas), hflip=True, rotation_degrees=3))
    out.mkdir(parents=True, exist_ok=True)
    save_overlay(clean, augmented, chosen, out / "overlay.png")
    result = json.dumps(metrics, indent=2) + "\n"
    (out / "metrics.json").write_text(result, encoding="utf-8")
    print(result, end="")
    return int(lost_regions != 0)


if __name__ == "__main__":
    sys.exit(main())
