from pathlib import Path

import numpy as np
import pytest
import torch

from test_scripts import load_script


@pytest.fixture
def ensemble_script(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return load_script("evaluate_segmentation_ensemble")


def test_average_logits_averages_before_masking(ensemble_script):
    pixels = torch.zeros(3, 16, 16)

    def model_with_score(score):
        return lambda image: torch.full((len(image), 1, 16, 16), score)

    result = ensemble_script.average_logits(
        [model_with_score(2.0), model_with_score(-1.0), model_with_score(5.0)], pixels, (8, 4)
    )
    assert result.shape == (4, 8)
    assert np.array_equal(result, np.full((4, 8), 2.0))


def test_second_official_test_rejected_before_scoring(ensemble_script, tmp_path):
    ledger = tmp_path / ensemble_script.LEDGER
    ledger.parent.mkdir(parents=True)
    ledger.write_text('{"status":"started"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="already started"):
        ensemble_script.official_preflight(tmp_path, tmp_path / "not-read.yaml", {"git_dirty": False})


def test_replay_rejects_a_changed_result(ensemble_script):
    expected = {"dice": 0.674373, "images": 350, "defective_images_found": 34, "good_images_with_false_alarm": 5, "targets_met": True}
    ensemble_script.verify_validation(expected, expected)
    with pytest.raises(ValueError, match="validation replay differs"):
        ensemble_script.verify_validation(expected | {"defective_images_found": 33}, expected)


def test_classifier_preserves_frozen_id_order(ensemble_script, monkeypatch, tmp_path):
    monkeypatch.setattr(
        ensemble_script, "load_classification_sample",
        lambda _root, record, _canvas, _transform: (torch.tensor([record]), None),
    )
    model = torch.nn.Flatten(start_dim=0)
    decisions = ensemble_script.classifier_decisions(model, {"bad": 2.0, "good": -2.0}, ["good", "bad"], 0.5, tmp_path)
    assert list(decisions.items()) == [("good", False), ("bad", True)]
