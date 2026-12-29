"""Experiment config: committed files stay valid, mistakes fail before training starts."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from indvis.vision.config import ConfigError, config_fingerprint, load_config

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs" / "classification"


def write(tmp_path, document: dict) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return path


@pytest.mark.parametrize("path", sorted(CONFIG_DIR.glob("*.yaml")), ids=lambda path: path.stem)
def test_committed_configs_are_valid(path):
    assert load_config(path)["experiment"]


def test_a0_fingerprint_still_matches_the_archived_run():
    config = load_config(CONFIG_DIR / "a0_majority.yaml")
    assert config_fingerprint(config) == "8cabb4ba8436d4c69d1dd07117fd2d4942dbbd6cbfc6e4a8242575970232d914"


@pytest.mark.parametrize(
    ("document", "message"),
    [
        ({"trian": {"lr": 0.1}}, "trian"),
        ({"train": {"learning_rate": 0.1}}, "train.learning_rate"),
        ({"data": {"augmentation": {"vflip": True}}}, "data.augmentation.vflip"),
    ],
)
def test_unknown_yaml_keys_are_rejected(tmp_path, document, message):
    with pytest.raises(ConfigError, match=message):
        load_config(write(tmp_path, document))


def test_unknown_checkpoint_metric_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="eval.checkpoint_metric"):
        load_config(write(tmp_path, {"eval": {"checkpoint_metric": "accuracy"}}))


def test_fixed_policy_requires_a_threshold_for_every_model(tmp_path):
    with pytest.raises(ConfigError, match="eval.threshold"):
        load_config(write(tmp_path, {"eval": {"threshold_policy": "fixed"}}))


def test_resnet_dropout_is_rejected_instead_of_ignored(tmp_path):
    with pytest.raises(ConfigError, match="model.dropout"):
        load_config(write(tmp_path, {"model": {"name": "resnet18", "dropout": 0.5}}))
