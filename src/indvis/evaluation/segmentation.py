"""Segmentation metrics on original-size masks, for images that are mostly defect-free.

* The headline ``dice`` and ``iou`` pool the pixels of every image before dividing, so a false
  alarm on a good image costs points.
* ``mean_image_dice`` averages one Dice per **defective** image, so small defects count as much
  as large ones. A defective image with no predicted pixel scores 0.
* A good image has no defect to overlap, so its own Dice is undefined and is never counted as 1.
  Otherwise predicting nothing at all would score the share of good images (0.894 on validation).
  ``good_image_false_alarm_rate`` reports those images instead.

Scores are logits, and ``logit >= threshold`` means defect. Each image is reduced to pixel counts
per logit bin because ranking all 51 million validation pixels does not fit in a small machine.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import label

from .metrics import _safe_div

# Candidate thresholds. Logits closer than 0.01, or beyond +-16, are treated as tied.
LOGIT_EDGES = np.arange(-1600, 1601) / 100
REGION_IOU_LIMITS = (0.1, 0.3)
# Targets agreed before the first U-Net run (docs/project-spec.md, section 6).
MAX_GOOD_IMAGE_FALSE_ALARM_RATE = 0.05
MIN_REGION_HIT_RATE = 0.90
MIN_POOLED_DICE = 0.60
# Defect pixels per image: small < 1500 <= medium < 3700 <= large. Rounded tertiles (1487, 3711) of the
# 209 defective training images, fixed before any U-Net result.
DEFECT_SIZE_EDGES = (1500, 3700)


def _check_mask(mask: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    mask = np.asarray(mask)
    if mask.shape != shape:
        raise ValueError(f"mask shape {mask.shape} differs from prediction shape {shape}")
    if not np.isin(mask, (0, 1)).all():
        raise ValueError("mask must contain only 0 and 1")
    return mask.astype(bool)


def predicted_mask(logits: np.ndarray, threshold: float) -> np.ndarray:
    # float64 on both sides: a float32 comparison would round the threshold and disagree with the bins.
    return np.asarray(logits, dtype=np.float64) >= threshold


def logit_histogram(logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Pixel counts of one image as ``[background, defect] x logit bin``."""
    logits = np.asarray(logits, dtype=np.float64)
    mask = _check_mask(mask, logits.shape)
    if not np.isfinite(logits).all():
        raise ValueError("logits contain NaN or infinity")
    # Bin i holds the pixels that pass the first i thresholds.
    bins = np.searchsorted(LOGIT_EDGES, logits, side="right")
    size = LOGIT_EDGES.size + 1
    return np.stack([np.bincount(bins[mask == value], minlength=size) for value in (False, True)])


def _threshold_position(threshold: float) -> int:
    position = int(np.searchsorted(LOGIT_EDGES, threshold))
    if position == LOGIT_EDGES.size or LOGIT_EDGES[position] != threshold:
        raise ValueError(f"threshold {threshold} is not one of LOGIT_EDGES")
    return position


def _check_histograms(histograms: np.ndarray) -> np.ndarray:
    histograms = np.asarray(histograms)
    if histograms.ndim != 3 or histograms.shape[1:] != (2, LOGIT_EDGES.size + 1):
        raise ValueError(f"expected one logit_histogram per image, got shape {histograms.shape}")
    if not histograms.any(axis=(0, 2)).all():
        raise ValueError("segmentation metrics are undefined without defect pixels or without background pixels")
    return histograms


def _pixels_at_or_above(histograms: np.ndarray) -> np.ndarray:
    """Pixels predicted as defect at each threshold, on the last axis."""
    return histograms[..., ::-1].cumsum(axis=-1)[..., ::-1][..., 1:]


def _pixel_roc_auc(histogram: np.ndarray) -> np.ndarray:
    """Chance that a defect pixel outscores a background pixel; pixels in one bin are ties."""
    background, defect = histogram[..., 0, :].astype(float), histogram[..., 1, :].astype(float)
    below = background.cumsum(axis=-1) - background
    wins = (defect * (below + background / 2)).sum(axis=-1)
    return wins / (background.sum(axis=-1) * defect.sum(axis=-1))


def best_pooled_dice(histogram: np.ndarray) -> float:
    """Best pooled Dice on the A7 grid, before the operating-point constraints."""
    fp, tp = _pixels_at_or_above(histogram)
    positive = histogram[1].sum()
    if not positive:
        raise ValueError("validation needs defective pixels")
    return float((2 * tp / (tp + fp + positive)).max())


def evaluate_pixels(histograms: np.ndarray, threshold: float, n_boot: int = 1000, seed: int = 42) -> dict[str, object]:
    """Pixel metrics at a frozen threshold from ``LOGIT_EDGES``, with 95% intervals over images."""
    histograms = _check_histograms(histograms)
    position = _threshold_position(threshold)

    passed = _pixels_at_or_above(histograms)
    defect_pixels = histograms[:, 1].sum(axis=-1)
    defective = defect_pixels > 0
    # Denominator of Dice: predicted pixels + true pixels.
    sizes = passed.sum(axis=1) + defect_pixels[:, None]
    image_dice = 2 * passed[defective, 1] / sizes[defective]
    false_positive, true_positive = passed[:, 0, position], passed[:, 1, position]
    good_alarms = false_positive[~defective] > 0

    tp, fp, positives = int(true_positive.sum()), int(false_positive.sum()), int(defect_pixels.sum())
    result: dict[str, object] = {
        "threshold": float(threshold),
        "images": len(histograms),
        "defective_images": int(defective.sum()),
        "dice": _safe_div(2 * tp, tp + fp + positives),
        "iou": _safe_div(tp, fp + positives),
        "pixel_precision": _safe_div(tp, tp + fp),
        "pixel_recall": _safe_div(tp, positives),
        "mean_image_dice": float(image_dice[:, position].mean()),
        "mean_best_image_dice": float(image_dice.max(axis=1).mean()),
        "pixel_roc_auc": float(_pixel_roc_auc(histograms.sum(axis=0))),
        "good_image_false_alarm_rate": float(good_alarms.mean()) if good_alarms.size else None,
    }
    if n_boot <= 0:
        return result

    # weights[b, i] is how often image i was drawn in resample b.
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(histograms), np.full(len(histograms), 1 / len(histograms)), size=n_boot)
    weights = weights[(weights @ histograms.sum(axis=-1) > 0).all(axis=1)]
    pooled_tp, pooled_fp, pooled_positives = (weights @ counts for counts in (true_positive, false_positive, defect_pixels))
    flat = histograms.reshape(len(histograms), -1).astype(float)
    samples = {
        "dice": 2 * pooled_tp / (pooled_tp + pooled_fp + pooled_positives),
        "iou": pooled_tp / (pooled_fp + pooled_positives),
        "mean_image_dice": weights[:, defective] @ image_dice[:, position] / weights[:, defective].sum(axis=1),
        "pixel_roc_auc": _pixel_roc_auc((weights.astype(float) @ flat).reshape(-1, *histograms.shape[1:])),
    }
    result["bootstrap_ci_95"] = {name: np.percentile(values, [2.5, 97.5]).tolist() for name, values in samples.items()}
    return result


def best_region_iou(predicted: np.ndarray, mask: np.ndarray) -> float:
    """Highest IoU between one predicted region and one annotated region (8-connected)."""
    predicted = np.asarray(predicted, dtype=bool)
    mask = _check_mask(mask, predicted.shape)
    if not mask.any():
        raise ValueError("region IoU is undefined for an image without a defect")
    overlap = predicted & mask
    if not overlap.any():
        return 0.0
    eight = np.ones((3, 3), dtype=bool)
    predicted_regions, mask_regions = label(predicted, eight)[0], label(mask, eight)[0]
    pairs, shared = np.unique(np.stack([predicted_regions[overlap], mask_regions[overlap]]), axis=1, return_counts=True)
    areas = np.bincount(predicted_regions.ravel())[pairs[0]] + np.bincount(mask_regions.ravel())[pairs[1]]
    return float((shared / (areas - shared)).max())


def region_hit_rates(region_ious: list[float]) -> dict[str, float]:
    """Share of defective images whose ``best_region_iou`` reaches each limit."""
    if not len(region_ious):
        raise ValueError("no defective images")
    return {f"region_hit_rate_iou_{limit}": float(np.mean(np.asarray(region_ious) >= limit)) for limit in REGION_IOU_LIMITS}


class _ThresholdCounts:
    """Validation counts at any position of ``LOGIT_EDGES``; region hits are only computed when asked for."""

    def __init__(self, histograms: np.ndarray, defective: list[tuple[np.ndarray, np.ndarray]]) -> None:
        histograms = _check_histograms(histograms)
        defect_pixels = histograms[:, 1].sum(axis=-1)
        if sorted(int(np.sum(mask)) for _, mask in defective) != sorted(defect_pixels[defect_pixels > 0].tolist()):
            raise ValueError("defective must hold the same defective images as histograms")
        passed = _pixels_at_or_above(histograms)
        good = passed[defect_pixels == 0, 0]
        if not len(good):
            raise ValueError("the false-alarm limit needs good images")
        false_positive, true_positive = passed.sum(axis=0)
        self.defective, self.good_images = defective, len(good)
        self.alarms = (good > 0).sum(axis=0)
        self.dice = 2 * true_positive / (true_positive + false_positive + defect_pixels.sum())

    def row(self, position: int) -> dict[str, object]:
        alarms, good = int(self.alarms[position]), self.good_images
        found = sum(
            best_region_iou(predicted_mask(logits, LOGIT_EDGES[position]), mask) >= REGION_IOU_LIMITS[0]
            for logits, mask in self.defective
        )
        total = len(self.defective)
        missed = []
        if alarms / good > MAX_GOOD_IMAGE_FALSE_ALARM_RATE:
            missed.append(f"false alarms on {alarms}/{good} good images ({alarms / good:.1%}), limit {MAX_GOOD_IMAGE_FALSE_ALARM_RATE:.0%}")
        if found / total < MIN_REGION_HIT_RATE:
            missed.append(f"found {found}/{total} defective images ({found / total:.1%}), target {MIN_REGION_HIT_RATE:.0%}")
        return {
            "threshold": float(LOGIT_EDGES[position]),
            "dice": float(self.dice[position]),
            "defective_images_found": found,
            "defective_images": total,
            "good_images_with_false_alarm": alarms,
            "good_images": good,
            "targets_met": not missed,
            "missed_targets": missed,
        }


def select_pixel_threshold(histograms: np.ndarray, defective: list[tuple[np.ndarray, np.ndarray]]) -> dict[str, object]:
    """Pick the validation threshold by the rule agreed before training.

    ``defective`` holds the original-size ``(logits, mask)`` of every defective image in ``histograms``.
    Among thresholds that meet both the false-alarm limit and the hit-rate target, take the highest
    pooled Dice. If none does, keep the false-alarm limit, take the highest hit rate, then Dice;
    ``targets_met`` is then False and ``missed_targets`` says why. Remaining ties go to the highest threshold.
    """
    counts = _ThresholdCounts(histograms, defective)
    allowed = np.flatnonzero(counts.alarms / counts.good_images <= MAX_GOOD_IMAGE_FALSE_ALARM_RATE)
    if not allowed.size:
        raise ValueError("every threshold exceeds the false-alarm limit")
    best = None
    # Best Dice first, so the first threshold that reaches the hit-rate target is the answer.
    # shortcut: a model that misses the target is checked at every threshold, minutes on 37 defects; use a coarser grid if run often.
    for position in allowed[np.lexsort((-allowed, -counts.dice[allowed]))]:
        row = counts.row(position)
        if row["targets_met"]:
            return row
        if best is None or row["defective_images_found"] > best["defective_images_found"]:
            best = row
    return best


def threshold_table(
    histograms: np.ndarray, defective: list[tuple[np.ndarray, np.ndarray]], thresholds: list[float]
) -> list[dict[str, object]]:
    """The counts behind ``select_pixel_threshold`` at chosen thresholds, so a reviewer can follow the choice."""
    counts = _ThresholdCounts(histograms, defective)
    return [counts.row(_threshold_position(threshold)) for threshold in thresholds]


def threshold_sensitivity(
    histograms: np.ndarray, defective: list[tuple[np.ndarray, np.ndarray]], selected_threshold: float
) -> dict[str, object]:
    """Report the selected validation threshold and its immediate neighbors on the fixed grid."""
    position = _threshold_position(selected_threshold)
    start = max(0, position - 1)
    stop = min(LOGIT_EDGES.size, position + 2)
    rows = threshold_table(histograms, defective, LOGIT_EDGES[start:stop].tolist())
    for row in rows:
        if row["dice"] < MIN_POOLED_DICE:
            row["missed_targets"].append(f"pooled Dice {row['dice']:.4f}, target {MIN_POOLED_DICE:.2f}")
        row["targets_met"] = not row["missed_targets"]

    passing_interval = None
    if rows[position - start]["targets_met"]:
        passing = [row["threshold"] for row in rows if row["targets_met"]]
        passing_interval = [passing[0], passing[-1]]
    return {"selected_threshold": float(selected_threshold), "rows": rows, "local_passing_interval": passing_interval}


def scores_by_defect_size(defective: list[tuple[np.ndarray, np.ndarray]], threshold: float) -> dict[str, dict[str, object]]:
    """Hit rate and mean per-image Dice for small, medium and large defects.

    One entry is one **image**, grouped by its total defect area in original pixels, so the groups
    add up to the overall hit rate. Good images are not part of any group.
    """
    groups: dict[str, list[tuple[float, bool]]] = {"small": [], "medium": [], "large": []}
    for logits, mask in defective:
        predicted = predicted_mask(logits, threshold)
        mask = _check_mask(mask, predicted.shape)
        found = best_region_iou(predicted, mask) >= REGION_IOU_LIMITS[0]
        dice = 2 * np.count_nonzero(predicted & mask) / (np.count_nonzero(predicted) + np.count_nonzero(mask))
        groups[list(groups)[np.searchsorted(DEFECT_SIZE_EDGES, np.count_nonzero(mask), side="right")]].append((dice, found))
    return {
        name: {
            "images": len(rows),
            "found": sum(bool(found) for _, found in rows),
            "mean_image_dice": float(np.mean([dice for dice, _ in rows])) if rows else None,
        }
        for name, rows in groups.items()
    }
