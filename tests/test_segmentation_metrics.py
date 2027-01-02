"""Segmentation metrics on small hand-drawn masks."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from indvis.evaluation.segmentation import (
    LOGIT_EDGES,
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
from indvis.vision.segmentation_data import PairTransform, restore_to_original


def histograms(*pairs):
    return np.stack([logit_histogram(np.asarray(logits, dtype=float), np.asarray(mask)) for logits, mask in pairs])


def evaluate(*pairs, threshold=0.0, n_boot=0):
    return evaluate_pixels(histograms(*pairs), threshold, n_boot=n_boot)


def test_hand_computed_scores():
    metrics = evaluate(
        ([[1, 1, 1, -1]], [[1, 1, 0, 0]]),  # TP 2, FP 1, FN 0: Dice 4/5
        ([[1, -1, -1, -1]], [[1, 1, 1, 0]]),  # TP 1, FP 0, FN 2: Dice 2/4
        ([[1, -1, -1, -1]], [[0, 0, 0, 0]]),  # good image with one false pixel
        ([[-1, -1, -1, -1]], [[0, 0, 0, 0]]),
    )
    # Pooled: TP 3, FP 2, FN 2.
    assert metrics["dice"] == pytest.approx(6 / 10)
    assert metrics["iou"] == pytest.approx(3 / 7)
    assert metrics["pixel_precision"] == pytest.approx(3 / 5)
    assert metrics["pixel_recall"] == pytest.approx(3 / 5)
    assert metrics["mean_image_dice"] == pytest.approx((0.8 + 0.5) / 2)
    assert metrics["good_image_false_alarm_rate"] == 0.5
    assert (metrics["images"], metrics["defective_images"]) == (4, 2)


def test_predicting_nothing_scores_zero_however_many_good_images_there_are():
    blank = [[-1, -1]]
    metrics = evaluate((blank, [[1, 0]]), *[(blank, [[0, 0]])] * 9)
    assert metrics["dice"] == metrics["iou"] == metrics["mean_image_dice"] == 0
    assert metrics["good_image_false_alarm_rate"] == 0


def test_false_alarm_on_a_good_image_lowers_only_the_pooled_dice():
    defect = ([[1, -1]], [[1, 0]])
    clean, noisy = ([[-1, -1]], [[0, 0]]), ([[1, 1]], [[0, 0]])
    assert evaluate(defect, clean)["dice"] == 1
    metrics = evaluate(defect, noisy)
    assert metrics["dice"] == pytest.approx(2 / 4)
    assert metrics["mean_image_dice"] == 1


def test_metrics_need_a_defect():
    with pytest.raises(ValueError, match="without defect"):
        evaluate(([[1, -1]], [[0, 0]]))
    with pytest.raises(ValueError, match="without background"):
        evaluate(([[1, -1]], [[1, 1]]))
    with pytest.raises(ValueError, match="without a defect"):
        best_region_iou(np.ones((2, 2)), np.zeros((2, 2)))


def test_scores_match_sklearn():
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    masks = rng.random((6, 20, 15)) < 0.1
    logits = np.round(rng.normal(size=masks.shape) + 2 * masks, 2)  # on the grid, so bins lose nothing
    threshold = 0.5
    metrics = evaluate(*zip(logits, masks, strict=True), threshold=threshold)
    truth, predicted = masks.ravel(), logits.ravel() >= threshold
    assert metrics["dice"] == pytest.approx(sklearn_metrics.f1_score(truth, predicted))
    assert metrics["iou"] == pytest.approx(sklearn_metrics.jaccard_score(truth, predicted))
    assert metrics["pixel_roc_auc"] == pytest.approx(sklearn_metrics.roc_auc_score(truth, logits.ravel()))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_bins_agree_with_the_mask_at_every_threshold(dtype):
    logits = LOGIT_EDGES[::7].astype(dtype)[None]
    for threshold in LOGIT_EDGES[::50]:
        predicted = predicted_mask(logits, threshold)
        background = (np.zeros((1, 1)), np.zeros((1, 1)))
        recall = evaluate((logits, np.ones(logits.shape)), background, threshold=threshold)["pixel_recall"]
        assert recall == pytest.approx(predicted.mean())
    assert predicted_mask(np.array([0.5]), 0.5).all()


def select(defective, good):
    blank = np.zeros(np.shape(good[0]), dtype=int)
    defective = [(np.asarray(logits, dtype=float), np.asarray(mask)) for logits, mask in defective]
    return select_pixel_threshold(histograms(*defective, *[(logits, blank) for logits in good]), defective)


QUIET = [[-5] * 10]


def test_threshold_has_the_highest_dice_and_the_highest_value_on_a_tie():
    chosen = select([([[3, 2, 1, -1]], [[1, 1, 0, 0]])], [[[-5] * 4]])
    assert chosen["threshold"] == 2  # anything in (1, 2] scores 1
    assert chosen["dice"] == 1 and chosen["targets_met"]
    with pytest.raises(ValueError, match="LOGIT_EDGES"):
        evaluate(([[1, -1]], [[1, 0]]), threshold=0.123)


def test_threshold_gives_up_dice_to_find_enough_defects():
    large = ([[5] * 10], [[1] * 10])
    # Finding the one-pixel defect at logit 1 also admits nine false pixels.
    small = ([[1] * 10], [[1] + [0] * 9])
    chosen = select([large, small], [QUIET])
    assert chosen["threshold"] == 1  # threshold 5 has Dice 20/21 but finds 1 of 2
    assert chosen["dice"] == pytest.approx(22 / 31)
    assert chosen["defective_images_found"] == 2 and chosen["targets_met"]


def test_threshold_allows_exactly_five_percent_false_alarms():
    defect = ([[3] * 5 + [-5] * 5], [[1] * 5 + [0] * 5])
    noisy = [[4] + [-5] * 9]
    at_limit = select([defect], [noisy] + [QUIET] * 19)
    assert (at_limit["threshold"], at_limit["good_images_with_false_alarm"], at_limit["good_images"]) == (3, 1, 20)
    assert at_limit["targets_met"]
    # One good image fewer puts the same alarm over 5%, and nothing is found above it.
    over = select([defect], [noisy] + [QUIET] * 18)
    assert over["good_images_with_false_alarm"] == over["defective_images_found"] == 0
    assert not over["targets_met"]


def test_missed_target_keeps_the_alarm_limit_and_finds_the_most_defects():
    large = ([[5] * 10], [[1] * 10])
    small = ([[3] * 10], [[1] + [0] * 9])
    hidden = ([[-9] * 10], [[1] * 10])  # only found together with every good image
    chosen = select([large, small, hidden], [QUIET])
    assert chosen["threshold"] == 3  # threshold 5 has the higher Dice but finds one fewer
    assert (chosen["defective_images_found"], chosen["good_images_with_false_alarm"]) == (2, 0)
    assert chosen["targets_met"] is False


@pytest.mark.parametrize("found,total,met", [(9, 10, True), (8, 10, False), (34, 37, True), (33, 37, False)])
def test_hit_rate_target_includes_ninety_percent(found, total, met):
    seen, missed = ([[3, -5]], [[1, 0]]), ([[-9, -9]], [[1, 0]])
    chosen = select([seen] * found + [missed] * (total - found), [[[-5, -5]]])
    assert (chosen["defective_images_found"], chosen["targets_met"]) == (found, met)
    assert len(chosen["missed_targets"]) == (not met)


def test_threshold_table_gives_the_reason_for_each_miss():
    defect = ([[3] * 5 + [-5] * 5], [[1] * 5 + [0] * 5])
    noisy, blank = [[1] + [-5] * 9], np.zeros((1, 10))
    pairs = [(np.array(defect[0], dtype=float), np.array(defect[1]))]
    low, middle, high = threshold_table(histograms(*pairs, (noisy, blank), (QUIET, blank)), pairs, [0.0, 2.0, 4.0])
    assert low["missed_targets"] == ["false alarms on 1/2 good images (50.0%), limit 5%"]
    assert middle["targets_met"] and middle["missed_targets"] == [] and middle["dice"] == 1
    assert high["missed_targets"] == ["found 0/1 defective images (0.0%), target 90%"]


def test_threshold_sensitivity_shows_why_neighbors_fail_without_changing_selection():
    defective = [(np.array([[1.0, -5.0]]), np.array([[1, 0]]))]
    counts = histograms(*defective, ([[0.99, -5]], [[0, 0]]))
    chosen = select_pixel_threshold(counts, defective)
    report = threshold_sensitivity(counts, defective, chosen["threshold"])
    assert report["selected_threshold"] == chosen["threshold"] == 1.0
    low, middle, high = report["rows"]
    assert [row["threshold"] for row in report["rows"]] == [0.99, 1.0, 1.01]
    assert low["good_images_with_false_alarm"] == 1 and not low["targets_met"]
    assert middle == chosen
    assert high["defective_images_found"] == 0
    assert high["missed_targets"][-1] == "pooled Dice 0.0000, target 0.60"
    assert report["local_passing_interval"] == [1.0, 1.0]


def test_threshold_sensitivity_reports_passing_span_at_grid_boundary():
    defective = [(np.array([[16.0, -5.0]]), np.array([[1, 0]]))]
    counts = histograms(*defective, ([[-5, -5]], [[0, 0]]))
    report = threshold_sensitivity(counts, defective, 16.0)
    assert [row["threshold"] for row in report["rows"]] == [15.99, 16.0]
    assert report["local_passing_interval"] == [15.99, 16.0]


def test_threshold_sensitivity_reports_no_passing_span_when_dice_fails():
    defective = [(np.ones((1, 4)), np.array([[1, 0, 0, 0]]))]
    counts = histograms(*defective, ([[-5] * 4], [[0] * 4]))
    chosen = select_pixel_threshold(counts, defective)
    report = threshold_sensitivity(counts, defective, chosen["threshold"])
    assert chosen["targets_met"]
    assert report["rows"][1]["missed_targets"] == ["pooled Dice 0.4000, target 0.60"]
    assert report["local_passing_interval"] is None


def test_scores_by_defect_size_put_the_limits_in_the_larger_group():
    def image(area, hit):
        mask = np.zeros((100, 100), dtype=int)
        mask.flat[:area] = 1
        return (np.where(mask == 1, 1.0, -1.0) if hit else np.full(mask.shape, -1.0)), mask

    scores = scores_by_defect_size([image(1499, False), image(1499, True), image(1500, True), image(3699, True)], 0.0)
    assert scores["small"] == {"images": 2, "found": 1, "mean_image_dice": 0.5}  # a missed defect counts as 0
    assert scores["medium"] == {"images": 2, "found": 2, "mean_image_dice": 1.0}
    assert scores["large"] == {"images": 0, "found": 0, "mean_image_dice": None}
    assert scores_by_defect_size([image(3700, True)], 0.0)["large"]["images"] == 1
    # One of five defect pixels predicted: IoU 0.2 already counts as found.
    assert scores_by_defect_size([(np.array([[1, -1, -1, -1, -1]]), np.ones((1, 5)))], 0.0)["small"]["found"] == 1


def test_ninety_percent_is_enough_to_stop_at_the_higher_dice():
    seen, faint = ([[3] * 10], [[1] * 10]), ([[1] * 10], [[1] + [0] * 9])
    chosen = select([seen] * 9 + [faint], [QUIET])
    # Threshold 1 finds all ten, but 9 of 10 already meets the target with a better Dice.
    assert (chosen["threshold"], chosen["defective_images_found"]) == (3, 9)


def test_threshold_selection_rejects_unusable_input():
    defect = (np.array([[1.0, -1.0]]), np.array([[1, 0]]))
    with pytest.raises(ValueError, match="needs good images"):
        select_pixel_threshold(histograms(defect), [defect])
    with pytest.raises(ValueError, match="same defective images"):
        select_pixel_threshold(histograms(defect, ([[-1, -1]], [[0, 0]])), [])
    with pytest.raises(ValueError, match="every threshold"):
        select([defect], [[[20, 20]]])


def test_best_image_dice_uses_a_threshold_per_image():
    metrics = evaluate(([[5, 4]], [[1, 0]]), ([[-4, -5]], [[1, 0]]))
    assert metrics["mean_best_image_dice"] == 1
    assert metrics["mean_image_dice"] == pytest.approx((2 / 3 + 0) / 2)


def test_bootstrap_resamples_images_reproducibly():
    good, bad = ([[1, -1]], [[1, 0]]), ([[-1, 1]], [[1, 0]])
    first = evaluate(good, good, bad, bad, n_boot=200)
    assert first == evaluate(good, good, bad, bad, n_boot=200)
    low, high = first["bootstrap_ci_95"]["dice"]
    assert low < first["dice"] < high
    # Identical images leave nothing to vary, whatever the number of pixels.
    assert evaluate(good, good, n_boot=50)["bootstrap_ci_95"]["dice"] == [1, 1]


def test_region_iou_matches_single_regions():
    mask = np.zeros((10, 30), dtype=int)
    mask[0, :10] = 1
    mask[5, :10] = 1
    predicted = np.zeros_like(mask)
    predicted[0, 5:15] = 1  # 5 shared of 15; pooling both annotated regions would give 5/25
    predicted[9, 20:] = 1  # a separate false region must not dilute the match
    assert best_region_iou(predicted, mask) == pytest.approx(5 / 15)
    assert best_region_iou(np.zeros_like(mask), mask) == 0
    assert best_region_iou(mask, mask) == 1


def test_diagonal_pixels_form_one_region():
    assert best_region_iou(np.ones((2, 2)), np.eye(2)) == pytest.approx(2 / 4)


def test_region_hit_rates_include_the_limit():
    assert region_hit_rates([0.0999, 0.1, 0.2999, 0.3]) == {"region_hit_rate_iou_0.1": 0.75, "region_hit_rate_iou_0.3": 0.25}


@pytest.mark.parametrize("size", [(184, 602), (241, 602), (229, 637), (230, 660), (300, 200)])
def test_restoring_undoes_resize_and_padding(size):
    mask = np.zeros(size[::-1], dtype=np.uint8)
    mask[20:60, :30] = 255  # touches the edge, where a padding mistake shows
    _, target = PairTransform()(Image.new("RGB", size), Image.fromarray(mask))
    restored = restore_to_original(target * 2 - 1, size)
    assert restored.shape == mask.shape
    assert evaluate((restored, mask > 0))["dice"] > 0.97


@pytest.mark.parametrize("logits,mask,message", [
    ([[1.0, 2.0]], [[1]], "shape"),
    ([[np.nan, 1.0]], [[0, 1]], "NaN"),
    ([[np.inf, 1.0]], [[0, 1]], "NaN"),
    ([[1.0, 2.0]], [[0, 255]], "only 0 and 1"),
])
def test_invalid_inputs_are_rejected(logits, mask, message):
    with pytest.raises(ValueError, match=message):
        logit_histogram(np.array(logits), np.array(mask))
    with pytest.raises(ValueError, match=r"\(1, H, W\)"):
        restore_to_original(torch.zeros(2, 2), (2, 2))
