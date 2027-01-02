"""A6 image-mask geometry and dataset checks using synthetic data."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from PIL import Image

from indvis.data.manifest import ManifestRecord, load_manifest
from indvis.vision.segmentation_data import PairTransform, SegmentationDataset
from indvis.vision.transforms import IMAGENET_MEAN, IMAGENET_STD


def off_center_pair():
    mask = np.zeros((96, 48), dtype=np.uint8)
    mask[15:53, 4:25] = 255
    image = np.repeat(mask[:, :, None], 3, axis=2)
    return Image.fromarray(image), Image.fromarray(mask)


@pytest.mark.parametrize("hflip,rotation", [(True, 0), (False, 18), (True, 18)])
def test_image_and_mask_stay_aligned_after_augmentation_and_resize(hflip, rotation):
    image, mask = off_center_pair()
    canvas = (72, 48)
    torch.manual_seed(3)
    pixels, target = PairTransform(canvas, hflip=hflip, rotation_degrees=rotation)(image, mask)
    _, baseline = PairTransform(canvas)(image, mask)

    assert pixels.shape == (3, *canvas) and target.shape == (1, *canvas)
    assert not torch.equal(target, baseline)
    bright = (pixels[0] * IMAGENET_STD[0] + IMAGENET_MEAN[0]) > 0.5
    foreground = target[0].bool()
    assert (bright & foreground).sum() / (bright | foreground).sum() > 0.95


def test_binary_threshold_preserves_127_as_background_and_128_as_defect():
    mask = Image.fromarray(np.array([[0, 127], [128, 255]], dtype=np.uint8))
    _, target = PairTransform((2, 2))(Image.new("RGB", mask.size), mask)
    assert target.dtype == torch.float32
    assert target.tolist() == [[[0.0, 0.0], [1.0, 1.0]]]


def test_brightness_changes_only_the_image():
    image, mask = off_center_pair()
    baseline_image, baseline_mask = PairTransform((96, 48))(image, mask)
    torch.manual_seed(3)
    pixels, target = PairTransform((96, 48), brightness=0.5)(image, mask)
    assert not torch.equal(pixels, baseline_image)
    assert torch.equal(target, baseline_mask)


def test_transform_is_reproducible_with_seed_and_deterministic_without_augmentation():
    image, mask = off_center_pair()
    augmented = PairTransform((72, 48), hflip=True, rotation_degrees=18, brightness=0.4)
    clean = PairTransform((72, 48))
    for transform, second_seed in ((augmented, 3), (clean, 42)):
        torch.manual_seed(3)
        first = transform(image, mask)
        torch.manual_seed(second_seed)
        second = transform(image, mask)
        assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))


def test_old_manifest_records_can_omit_mask_path():
    row = {"sample_id": "a", "split": "train", "image_path": "a.png", "width": 3, "height": 4, "label": 0}
    assert ManifestRecord.from_dict(row).mask_path == ""


def test_dataset_returns_empty_mask_for_good_image(tiny_classification_data):
    data = tiny_classification_data
    records = load_manifest(data["manifest"])
    sample_id = data["val_ids"][-1]
    image, mask = SegmentationDataset(data["root"], records, [sample_id], subset="val")[0]
    assert image.shape == (3, 640, 256)
    assert mask.shape == (1, 640, 256)
    assert mask.dtype == torch.float32
    assert torch.count_nonzero(mask) == 0


@pytest.mark.parametrize("problem,message", [
    ("no mask path", "mask_path is missing"),
    ("file missing", "mask file not found"),
    ("wrong size", "mask size"),
    ("label mismatch", "label does not match"),
])
def test_dataset_rejects_invalid_mask(tiny_classification_data, problem, message):
    data = tiny_classification_data
    records = load_manifest(data["manifest"])
    sample_id = data["train_ids"][0]
    record = records[sample_id]
    path = data["root"] / record.mask_path
    if problem == "no mask path":
        records[sample_id] = replace(record, mask_path="")
    elif problem == "file missing":
        path.unlink()
    elif problem == "wrong size":
        Image.new("L", (1, 1), 255).save(path)  # white, so the label check alone would accept it
    else:
        records[sample_id] = replace(record, label=0)

    dataset = SegmentationDataset(data["root"], records, [sample_id])
    error_type = FileNotFoundError if problem in {"no mask path", "file missing"} else ValueError
    with pytest.raises(error_type, match=f"{sample_id}: .*{message}"):
        dataset[0]


@pytest.mark.parametrize("subset", ["train", "val", "test"])
def test_dataset_rejects_official_test_ids_even_with_training_subset(tiny_classification_data, subset):
    data = tiny_classification_data
    with pytest.raises(ValueError, match="test"):
        SegmentationDataset(data["root"], load_manifest(data["manifest"]), data["test_ids"], subset=subset)
