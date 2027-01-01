"""Check the A5 entry point with synthetic images and an isolated test ledger."""

from __future__ import annotations

import csv
import json
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
import yaml
from torch import nn

from indvis.common import sha256_file
from test_scripts import load_script


class AlwaysFail(nn.Module):
    def forward(self, images):
        return torch.zeros(images.shape[0])


@pytest.fixture
def a5(tmp_path, monkeypatch, tiny_classification_data):
    script = load_script("evaluate_classifier")
    data = tiny_classification_data
    checkpoint = tmp_path / "best.pt"
    torch.save({"model": {}}, checkpoint)
    reference = tmp_path / "validation.csv"
    with reference.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", "label", "score"])
        writer.writerows((sample_id, int(index < 3), 0.5) for index, sample_id in enumerate(data["val_ids"]))
    plan = tmp_path / "a5.yaml"
    plan.write_text(yaml.safe_dump({
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "threshold": 0.5,
        "reference_validation": str(reference),
        "reference_validation_sha256": sha256_file(reference),
        "manifest_sha256": sha256_file(data["manifest"]),
        "splits": {
            subset: {
                "sha256": sha256_file(data["splits"] / f"{subset}.txt"),
                "images": len(data[f"{subset}_ids"]),
                "defective": positives,
            }
            for subset, positives in (("val", 3), ("test", 1))
        },
    }), encoding="utf-8")
    for name, value in {
        "PLAN": plan, "MANIFEST": data["manifest"], "SPLITS": data["splits"], "DATA_ROOT": data["root"],
        "LEDGER": tmp_path / "ledger/resnet18.jsonl", "RECORD": tmp_path / "record.json", "CANVAS": (32, 16),
    }.items():
        monkeypatch.setattr(script, name, value)
    monkeypatch.setattr(script, "build_model", lambda *args, **kwargs: AlwaysFail())
    return script


def test_a5_scores_test_once_across_output_directories(a5, tmp_path, monkeypatch, capsys):
    real_load = a5.load_classification_sample
    test_reads = []

    def load(root, record, *args):
        if record.split == "test":
            events = a5.LEDGER.read_text().splitlines()
            assert json.loads(events[0])["status"] == "started"
            test_reads.append(record.sample_id)
        return real_load(root, record, *args)

    monkeypatch.setattr(a5, "load_classification_sample", load)
    run = tmp_path / "first"
    assert a5.main(["--split", "test", "--run-dir", str(run)]) == 0
    report = json.loads((run / "metrics.json").read_text())
    assert report["val"]["at_threshold"]["tp"] == 3
    assert report["test"]["at_threshold"]["tp"] == report["test"]["at_threshold"]["fp"] == 1
    assert report["test"]["threshold_selection"]["policy"] == "fixed"
    assert [json.loads(line)["status"] for line in a5.LEDGER.read_text().splitlines()] == ["started", "completed"]

    assert a5.main(["--split", "test", "--run-dir", str(tmp_path / "second")]) == 2
    assert "official test already started" in capsys.readouterr().err
    assert len(test_reads) == 2
    assert not (tmp_path / "second").exists()


def test_a5_validation_run_keeps_test_unopened(a5, tmp_path, monkeypatch):
    real_load = a5.load_classification_sample

    def load(root, record, *args):
        assert record.split == "train"
        return real_load(root, record, *args)

    monkeypatch.setattr(a5, "load_classification_sample", load)
    assert a5.main(["--run-dir", str(tmp_path / "validation")]) == 0
    assert not a5.LEDGER.exists()


def test_a5_rejects_changed_threshold_before_reserving(a5, tmp_path, capsys):
    assert a5.main(["--split", "test", "--threshold", "0.4", "--run-dir", str(tmp_path / "invalid")]) == 2
    assert "threshold differs" in capsys.readouterr().err
    assert not a5.LEDGER.exists()


def test_a5_rejects_changed_split_before_reserving(a5, tmp_path, capsys):
    with (a5.SPLITS / "test.txt").open("a", encoding="utf-8") as handle:
        handle.write("another-id\n")
    assert a5.main(["--split", "test", "--run-dir", str(tmp_path / "invalid")]) == 2
    assert "SHA-256 differs" in capsys.readouterr().err
    assert not a5.LEDGER.exists()


def test_a5_failure_after_reservation_still_blocks_retry(a5, tmp_path, monkeypatch, capsys):
    real_load = a5.load_classification_sample

    def load(root, record, *args):
        if record.split == "test":
            raise OSError("simulated read failure")
        return real_load(root, record, *args)

    monkeypatch.setattr(a5, "load_classification_sample", load)
    assert a5.main(["--split", "test", "--run-dir", str(tmp_path / "first")]) == 2
    events = [json.loads(line) for line in a5.LEDGER.read_text().splitlines()]
    assert [event["status"] for event in events] == ["started", "failed"]
    assert a5.main(["--split", "test", "--run-dir", str(tmp_path / "retry")]) == 2
    assert "official test already started" in capsys.readouterr().err


def test_a5_committed_record_blocks_test_without_a_ledger(a5, tmp_path, capsys):
    a5.RECORD.write_text("{}", encoding="utf-8")
    assert a5.main(["--split", "test", "--run-dir", str(tmp_path / "other-clone")]) == 2
    assert "official test already started" in capsys.readouterr().err
    assert not a5.LEDGER.exists()
    assert not (tmp_path / "other-clone").exists()


def test_a5_reservation_is_exclusive(a5):
    a5.LEDGER.parent.mkdir()

    def reserve(_):
        try:
            a5.write_event(a5.LEDGER, "started", {}, create=True)
        except ValueError as exc:
            assert "official test already started" in str(exc)
            return False
        return True

    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(reserve, range(2))) == [False, True]
