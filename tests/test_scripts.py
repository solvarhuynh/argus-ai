"""Dataset scripts end to end on synthetic data."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def audit_config(synthetic_dataset, tmp_path):
    def build(train_images: int = 11) -> Path:
        config = yaml.safe_load((REPO_ROOT / "configs" / "dataset.yaml").read_text(encoding="utf-8"))
        config["dataset"].update(
            root=str(synthetic_dataset),
            archive=str(tmp_path / "absent.zip"),
            expected={"train": {"images": train_images, "defective": 4}, "test": {"images": 3, "defective": 1}},
        )
        config["audit"].update(
            manifest=str(tmp_path / "out/manifest.jsonl"),
            summary=str(tmp_path / "out/summary.json"),
            report=str(tmp_path / "out/report.md"),
            figures_dir=str(tmp_path / "out/figures"),
        )
        config["splits"]["output_dir"] = str(tmp_path / "out/splits")
        path = tmp_path / "dataset.yaml"
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        return path

    return build


def test_audit_report_embeds_the_example_figures(audit_config, tmp_path):
    assert load_script("audit_dataset").main(["--config", str(audit_config())]) == 0
    report = (tmp_path / "out/report.md").read_text(encoding="utf-8")
    assert "![defective](figures/train_defective_examples.png)" in report
    assert "![normal](figures/train_normal_examples.png)" in report


def test_audit_fails_when_counts_differ_from_the_official_numbers(audit_config):
    assert load_script("audit_dataset").main(["--config", str(audit_config(train_images=12)), "--no-figures"]) != 0


def test_strict_audit_rejects_unexplained_anomalies(audit_config):
    assert load_script("audit_dataset").main(["--config", str(audit_config()), "--no-figures", "--strict"]) != 0


def test_strict_audit_accepts_proven_copies(audit_config, synthetic_dataset):
    for name in ("10009.png", "10010_GT.png", "10012.png", "10012_GT.png", "10013.png", "10013_GT.png",
                 "10014.png", "10014_GT.png"):
        (synthetic_dataset / "train" / name).unlink()
    config = audit_config()
    document = yaml.safe_load(config.read_text(encoding="utf-8"))
    document["dataset"]["expected"]["train"] = {"images": 10, "defective": 3}
    config.write_text(yaml.safe_dump(document), encoding="utf-8")
    assert load_script("audit_dataset").main(["--config", str(config), "--no-figures", "--strict"]) == 0


def test_audit_summary_reports_the_pinned_archive_hash(audit_config, tmp_path):
    assert load_script("audit_dataset").main(["--config", str(audit_config()), "--no-figures"]) == 0
    dataset = json.loads((tmp_path / "out/summary.json").read_text(encoding="utf-8"))["dataset"]
    assert dataset["archive_sha256"].startswith("edcdb486809b24f1")
    assert dataset["archive_verified"] is False


def test_extract_refuses_an_archive_with_the_wrong_hash(tmp_path):
    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("train/1.png", b"x")
    extract = load_script("extract_dataset")
    args = ["--zip", str(archive), "--dest", str(tmp_path / "out")]
    assert extract.main(args) != 0
    assert not (tmp_path / "out" / "train").exists()

    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    assert extract.main([*args, "--sha256", digest]) == 0
    assert (tmp_path / "out" / "train" / "1.png").is_file()


def test_compare_runs_averages_seeds_and_skips_uncommitted_code(tmp_path, capsys):
    def archive(name: str, seed: int, ap: float, dirty: bool = False) -> None:
        validation = {
            "average_precision": ap,
            "roc_auc": 0.9,
            "recall_at_fpr_1pct": 0.5,
            "recall_at_fpr_5pct": 0.7,
            "at_threshold": {"f1": 0.6},
        }
        record = {
            "summary": {"experiment": "A2", "seed": seed, "validation": validation},
            "source": {"git_dirty": dirty},
        }
        (tmp_path / f"{name}.json").write_text(json.dumps(record), encoding="utf-8")

    script = load_script("compare_runs")
    archive("one", 1, 0.8)
    archive("two", 2, 0.9)
    archive("dirty", 3, 0.1, dirty=True)
    assert "| A2 | 2 | 0.850 ± 0.071 | 0.900 ± 0.000 |" in script.build_table(tmp_path)
    assert "skipped dirty.json" in capsys.readouterr().err

    archive("again", 2, 0.9)
    with pytest.raises(ValueError, match="archived twice"):
        script.build_table(tmp_path)


def test_defect_features_measure_area_contrast_and_edge_distance():
    script = load_script("analyze_errors")
    gray = np.full((60, 40), 100.0)
    gray[::2] += 4.0  # background: mean 102, standard deviation 2
    mask = np.zeros((60, 40), dtype=bool)
    mask[20:30, 5:9] = True
    gray[mask] = 112.0
    features = script.defect_features(gray, mask)
    assert features["area_px"] == 40
    assert features["contrast"] == pytest.approx(5.0, rel=0.05)
    assert features["edge_px"] == 5

    mask[20:30, 0:9] = True
    assert script.defect_features(gray, mask)["edge_px"] == 0


def test_miss_table_counts_misses_over_defects_and_runs():
    defects = [
        {"area_px": 10 * i, "contrast": float(i), "edge_px": 0 if i <= 2 else 5, "wrong_runs": wrong}
        for i, wrong in enumerate((2, 1, 0, 0, 0, 0), start=1)
    ]
    table = load_script("analyze_errors").miss_table(defects, runs=2)
    assert "| area_px low (10 to 20) | 2 | 2 | 3/4 = 75% |" in table
    assert "| touches the edge | 2 | 2 | 3/4 = 75% |" in table
    assert "| does not touch the edge | 4 | 0 | 0/8 = 0% |" in table
