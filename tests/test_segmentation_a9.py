import json
from pathlib import Path

import numpy as np
import pytest
import torch

from indvis.evaluation.segmentation import best_pooled_dice, logit_histogram
from indvis.vision.segmentation_a9 import SEEDS, VARIANTS, a9_config, select_a9
from indvis.vision.segmentation_model import a9_loss
from test_scripts import load_script


@pytest.mark.parametrize("name", ["bce_dice", "dice", "weighted_bce"])
def test_a9_all_good_batch_still_penalizes_positive_logits(name):
    logits = torch.zeros(2, 1, 8, 8, requires_grad=True)
    loss = a9_loss(logits, torch.zeros_like(logits), name)
    loss.backward()
    assert loss.isfinite() and (logits.grad > 0).all()


def test_weighted_bce_uses_frozen_positive_weight():
    logits = torch.zeros(1, 1, 1, 2, requires_grad=True)
    a9_loss(logits, torch.tensor([[[[1.0, 0.0]]]]), "weighted_bce").backward()
    assert logits.grad.flatten().tolist() == [-4.75, 0.25]


def test_pooled_checkpoint_dice_matches_direct_mask():
    logits = np.array([[5.0, 4.0, -2.0]])
    truth = np.array([[1, 0, 1]])
    # Predicting only the highest score gives Dice 2/3, covering every pixel gives 4/5.
    assert best_pooled_dice(logit_histogram(logits, truth)) == pytest.approx(0.8)


def fake_matrix(variant_scores):
    return [
        {
            "config": a9_config(variant, seed), "source": {"git_commit": "same", "git_dirty": False},
            "data_sha256": {"val.txt": "same"},
            "validation": {"dice": score, "threshold": 0.0, "targets_met": score >= 0.60, "defective_images_found": 31},
        }
        for variant in VARIANTS[:4]
        for seed, score in zip(SEEDS, variant_scores.get(variant, [0.3, 0.3, 0.3]), strict=True)
    ]


def test_select_a9_requires_two_paired_wins_and_flags_negative_validation():
    records = fake_matrix({"b2": [0.5, 0.5, 0.5], "b3-dice": [0.9, 0.4, 0.4], "b3-weighted-bce": [0.55, 0.52, 0.49]})
    result = select_a9(records)
    assert result["variant"] == "b3-weighted-bce"
    assert result["paired_wins"]["b3-dice"] == 1
    assert result["needs_test_decision"]
    with pytest.raises(ValueError, match="all three seeds"):
        select_a9(records[:-1])


def test_select_a9_requires_hflip_after_both_b3_variants_miss():
    records = fake_matrix({"b2": [0.55, 0.51, 0.49]})
    with pytest.raises(ValueError, match="three hflip seeds"):
        select_a9(records)


def test_a9_refuses_a_second_test_before_opening_the_frozen_plan(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    script = load_script("evaluate_segmentation_a9")
    ledger = tmp_path / "ledger.jsonl"
    ledger.touch()
    monkeypatch.setattr(script, "LEDGER", ledger)
    monkeypatch.setattr(script, "RECORD", tmp_path / "absent.json")
    monkeypatch.setattr(script, "PLAN", tmp_path / "never-read.yaml")
    monkeypatch.setattr("sys.argv", ["eval", "--split", "test", "--checkpoint", "absent.pt", "--run-dir", str(tmp_path / "run")])
    assert script.main() == 2
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("invalid", ["threshold", "checkpoint"])
def test_a9_preflight_mismatch_leaves_test_unreserved(invalid, tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    script = load_script("evaluate_segmentation_a9")
    plan = tmp_path / "freeze.yaml"
    plan.write_text(json.dumps({
        "config": a9_config("b2", 42),
        "threshold": 0.0,
        "checkpoint_sha256": "0" * 64,
    }))
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"wrong checkpoint")
    ledger = tmp_path / "ledger.jsonl"
    run_dir = tmp_path / "run"
    monkeypatch.setattr(script, "PLAN", plan)
    monkeypatch.setattr(script, "LEDGER", ledger)
    monkeypatch.setattr(script, "RECORD", tmp_path / "record.json")
    monkeypatch.setattr(script, "verify_reviewed_plan", lambda *_: None)
    threshold = "0.1" if invalid == "threshold" else "0.0"
    monkeypatch.setattr(
        "sys.argv",
        [
            "eval", "--split", "test", "--plan", str(plan), "--checkpoint", str(checkpoint),
            "--threshold", threshold, "--run-dir", str(run_dir),
        ],
    )
    assert script.main() == 2
    assert not ledger.exists() and not run_dir.exists()
    message = "threshold differs" if invalid == "threshold" else "SHA-256 differs"
    assert message in capsys.readouterr().err
