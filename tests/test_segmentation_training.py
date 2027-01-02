import numpy as np
import pytest
import torch
from PIL import Image

from indvis.data.manifest import ManifestRecord
from indvis.vision.segmentation_data import PairTransform, SegmentationDataset
from indvis.vision.segmentation_model import UNet, loss_parts
from indvis.vision.segmentation_run import fit_model, score_validation, train_mask_baseline


@pytest.mark.parametrize("experiment", ["B1", "B2"])
def test_unet_outputs_logits_and_backpropagates(experiment):
    model = UNet(experiment, pretrained=False)
    image = torch.randn(2, 3, 64, 48)
    target = torch.zeros(2, 1, 64, 48)
    target[0, :, 24:40, 10:20] = 1
    logits = model(image)
    assert logits.shape == target.shape
    bce, dice = loss_parts(logits, target)
    assert bce.shape == (2,) and dice.shape == (1,)
    (bce.mean() + dice.mean()).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


def test_no_defect_batch_uses_only_bce():
    logits = torch.zeros((2, 1, 8, 8), requires_grad=True)
    bce, dice = loss_parts(logits, torch.zeros_like(logits))
    assert dice.numel() == 0
    (bce.mean() + dice.sum()).backward()
    assert (logits.grad > 0).all()


def test_train_average_includes_good_masks_and_validation_uses_original_geometry(tmp_path):
    masks = [np.pad(np.ones((4, 4), dtype=np.uint8) * 255, ((1, 1), (0, 0))), np.zeros((6, 4), np.uint8)]
    records = {}
    for i, mask in enumerate(masks):
        Image.fromarray(mask).save(tmp_path / f"{i}_GT.png")
        records[str(i)] = ManifestRecord(str(i), "train", f"{i}.png", 4, 6, int(i == 0), f"{i}_GT.png")
    dataset = SegmentationDataset(tmp_path, records, ["0", "1"], transform=PairTransform((8, 8)))
    average = train_mask_baseline(dataset)
    assert average.max() == 0  # frequency 0.5 gives a zero logit

    defect = torch.full((1, 8, 8), -3.0)
    defect[:, 1:7, 1:6] = 3.0
    result = score_validation(dataset, iter([defect, torch.full_like(defect, -3)]), n_boot=0)
    assert result["defective_images_found"] == 1
    assert result["good_images_with_false_alarm"] == 0
    assert result["targets_met"]


def test_resumed_training_matches_an_uninterrupted_run(tmp_path):
    rng = np.random.default_rng(0)
    records = {}
    for i in range(4):
        mask = np.zeros((32, 32), np.uint8)
        mask[8:20, 8:20] = 255 * (i % 2)
        Image.fromarray(rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)).save(tmp_path / f"{i}.png")
        Image.fromarray(mask).save(tmp_path / f"{i}_GT.png")
        records[str(i)] = ManifestRecord(str(i), "train", f"{i}.png", 32, 32, i % 2, f"{i}_GT.png")
    data = SegmentationDataset(tmp_path, records, list(records), transform=PairTransform((32, 32)))

    def fit(name, epochs, resume=False, signature=None):
        config = {"model": "B1", "seed": 1, "lr": 0.001, "batch_size": 2, "epochs": epochs, "patience": 5}
        (tmp_path / name).mkdir(exist_ok=True)
        predictions, training = fit_model(
            data, data, config, tmp_path / name, torch.device("cpu"), resume=resume, signature=signature or {"run": "same"}
        )
        return torch.stack(list(predictions)), training["history"]

    straight, straight_history = fit("straight", 3)
    fit("stopped", 1)
    resumed, resumed_history = fit("stopped", 3, resume=True)
    assert resumed_history == straight_history
    assert torch.equal(resumed, straight)
    with pytest.raises(ValueError, match="provenance differs"):
        fit("stopped", 4, resume=True, signature={"run": "other"})
    with pytest.raises(FileExistsError):
        fit("stopped", 3)
