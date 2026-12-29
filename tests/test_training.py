"""Model shapes, the training loop and end-to-end run artefacts (synthetic, CPU)."""

from __future__ import annotations

import json

import pytest
import torch
import yaml

from indvis.evaluation.metrics import average_precision
from indvis.vision.config import ConfigError, load_config
from indvis.vision.loaders import build_dataloaders
from indvis.vision.models import build_model
from indvis.vision.train import TrainPaths, _write_predictions, predict, resolve_pos_weight, run_training, train_one_epoch


def make_config(tmp_path, **overrides) -> dict:
    base = {
        "experiment": "unit-test",
        "seed": 0,
        "model": {"name": "small_cnn", "pretrained": False},
        "data": {"canvas": [96, 32], "num_workers": 0},
        "train": {
            "epochs": 2,
            "batch_size": 8,
            "optimizer": "adamw",
            "lr": 0.003,
            "weight_decay": 0.0,
            "scheduler": "cosine",
            "patience": 3,
            "amp": False,
            "grad_clip": 1.0,
            "pos_weight": "none",
        },
        "eval": {"threshold_policy": "max_f1", "recall_target": 0.95, "bootstrap_n": 0},
        "output": {"run_dir": str(tmp_path / "runs")},
    }
    for dotted, value in overrides.items():
        section, _, key = dotted.partition("__")
        if key:
            base.setdefault(section, {})[key] = value
        else:
            base[section] = value
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(base), encoding="utf-8")
    return load_config(path)


def _paths(fixture) -> TrainPaths:
    return TrainPaths(data_root=fixture["root"], manifest=fixture["manifest"], splits=fixture["splits"])


@pytest.mark.parametrize("name", ["small_cnn", "resnet18"])
def test_model_forward_returns_one_logit_per_image(name):
    model = build_model(name, pretrained=False)
    logits = model(torch.randn(2, 3, 96, 32))
    assert logits.shape == (2,)
    assert torch.isfinite(logits).all()


def test_pos_weight_auto_uses_training_statistics_only():
    stats = {"train_samples": 1981, "train_positives": 209}
    assert resolve_pos_weight("auto", stats) == pytest.approx((1981 - 209) / 209)
    assert resolve_pos_weight("none", stats) is None
    assert resolve_pos_weight(2.5, stats) == 2.5


def test_training_loop_can_overfit_a_tiny_slice(tiny_classification_data):
    """Debugging check from the plan: a learnable subset must be learned."""
    train_loader, val_loader, _ = build_dataloaders(
        root=tiny_classification_data["root"],
        manifest_path=tiny_classification_data["manifest"],
        split_dir=tiny_classification_data["splits"],
        canvas=(96, 32),
        batch_size=8,
        num_workers=0,
        seed=0,
        limit_train=16,
    )
    model = build_model("small_cnn", pretrained=False)
    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    device = torch.device("cpu")

    for _ in range(30):
        train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device,
            amp=False, grad_clip=1.0, expected_shape=(3, 96, 32),
        )

    result = predict(model, train_loader, criterion, device, amp=False)
    predictions = torch.tensor(result["scores"]) >= 0.5
    truth = torch.tensor(result["labels"]) == 1.0
    accuracy = float((predictions == truth).float().mean())
    assert average_precision(result["scores"], result["labels"]) == pytest.approx(1.0)
    assert accuracy >= 0.9


def test_prediction_file_keeps_the_ranking_of_close_scores(tmp_path):
    # Rounded to 6 decimals these tie, which changed the AP recomputed from a real run (0.905 -> 0.879).
    path = tmp_path / "predictions.csv"
    scores = [0.99999991, 0.99999992]
    _write_predictions(["a", "b"], [0.0, 1.0], scores, 0.5, path)
    assert [float(line.split(",")[2]) for line in path.read_text(encoding="utf-8").splitlines()[1:]] == scores


def test_run_training_writes_reproducible_artifacts(tiny_classification_data, tmp_path):
    config = make_config(tmp_path)
    run_dir = tmp_path / "run"
    summary = run_training(config, _paths(tiny_classification_data), device="cpu", run_dir=run_dir, limit_train=16, limit_val=8)

    for name in ("best.pt", "metrics.json", "history.jsonl", "predictions_val.csv"):
        assert (run_dir / name).is_file(), f"missing artefact: {name}"

    document = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert document["source"]["split_files_sha256"] == {}  # synthetic fixture has no splits.json
    at = summary["validation"]["at_threshold"]
    assert at["tp"] + at["fp"] + at["tn"] + at["fn"] == summary["validation"]["n"] == 8
    assert 0.0 <= summary["validation"]["average_precision"] <= 1.0
    assert set(summary["validation"]["threshold_alternatives"]) == {"max_f1", "recall_floor"}
    assert summary["training"]["duration_s"] > 0


def test_majority_baseline_is_the_all_pass_floor(tiny_classification_data, tmp_path):
    config = make_config(
        tmp_path,
        model={"name": "majority", "pretrained": False},
        train={"epochs": 0, "batch_size": 8, "amp": False},
        eval={"threshold_policy": "fixed", "threshold": 0.5, "bootstrap_n": 0},
    )
    summary = run_training(
        config, _paths(tiny_classification_data), device="cpu", run_dir=tmp_path / "majority", limit_val=8
    )
    at = summary["validation"]["at_threshold"]
    assert at["recall"] == 0.0
    assert at["specificity"] == 1.0
    assert at["false_accept_rate"] == 1.0
    assert summary["validation"]["average_precision"] == pytest.approx(summary["validation"]["prevalence"])


def test_config_validation_rejects_impossible_settings(tmp_path):
    with pytest.raises(ConfigError, match="canvas"):
        make_config(tmp_path, data={"canvas": [100, 30], "num_workers": 0})
    with pytest.raises(ConfigError, match="epochs"):
        make_config(tmp_path, model={"name": "majority", "pretrained": False}, train={"epochs": 3})


def test_small_cnn_downsamples_by_16():
    features = build_model("small_cnn").features(torch.zeros(1, 3, 448, 160))
    assert features.shape == (1, 256, 28, 10)


def test_dropout_zero_is_respected():
    layers = [layer for layer in build_model("small_cnn", dropout=0.0).modules() if isinstance(layer, torch.nn.Dropout)]
    assert [layer.p for layer in layers] == [0.0]


def test_fixed_threshold_works_for_a_trained_model(tiny_classification_data, tmp_path):
    config = make_config(
        tmp_path,
        train__epochs=1,
        eval={"threshold_policy": "fixed", "threshold": 0.3, "bootstrap_n": 0},
    )
    summary = run_training(config, _paths(tiny_classification_data), run_dir=tmp_path / "fixed")
    assert summary["validation"]["at_threshold"]["threshold"] == 0.3


def test_predict_reports_ids_only_for_sequential_loaders(tiny_classification_data):
    train_loader, val_loader, _ = build_dataloaders(
        root=tiny_classification_data["root"],
        manifest_path=tiny_classification_data["manifest"],
        split_dir=tiny_classification_data["splits"],
        canvas=(96, 32),
        batch_size=8,
        num_workers=0,
        seed=0,
    )
    model = build_model("small_cnn")
    criterion = torch.nn.BCEWithLogitsLoss()
    device = torch.device("cpu")
    assert predict(model, val_loader, criterion, device, amp=False)["ids"] == tiny_classification_data["val_ids"]
    assert predict(model, train_loader, criterion, device, amp=False)["ids"] is None


def test_history_survives_an_interrupted_run(tiny_classification_data, tmp_path, monkeypatch):
    from indvis.vision import train as train_module

    original, calls = train_module.train_one_epoch, []

    def interrupted(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("container timed out")
        return original(*args, **kwargs)

    monkeypatch.setattr(train_module, "train_one_epoch", interrupted)
    with pytest.raises(RuntimeError, match="timed out"):
        run_training(make_config(tmp_path), _paths(tiny_classification_data), run_dir=tmp_path / "cut")
    assert len((tmp_path / "cut" / "history.jsonl").read_text(encoding="utf-8").splitlines()) == 1


def test_caller_provenance_is_recorded(tiny_classification_data, tmp_path):
    """A Modal container has no .git, so the launching machine supplies the commit."""
    config = make_config(tmp_path, train__epochs=1)
    provenance = {"git_commit": "abc123", "git_dirty": True}
    run_training(config, _paths(tiny_classification_data), run_dir=tmp_path / "remote", provenance=provenance)
    source = json.loads((tmp_path / "remote" / "metrics.json").read_text(encoding="utf-8"))["source"]
    assert source["git_commit"] == "abc123" and source["git_dirty"] is True


def test_history_records_the_learning_rate_used_in_each_epoch(tiny_classification_data, tmp_path):
    run_training(make_config(tmp_path), _paths(tiny_classification_data), run_dir=tmp_path / "lr")
    rows = [json.loads(line) for line in (tmp_path / "lr" / "history.jsonl").read_text(encoding="utf-8").splitlines()]
    # cosine over two epochs: full learning rate first, then half of it
    assert [row["lr"] for row in rows] == pytest.approx([0.003, 0.0015])
