"""Replay the frozen A9 ensemble on validation, or run its single official test."""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluate_classifier import CANVAS as CLASSIFIER_CANVAS  # noqa: E402
from evaluate_classifier import EvaluationImages, evaluation_ids, verify_sha256, write_event  # noqa: E402

from indvis.common import git_provenance, sha256_file  # noqa: E402
from indvis.data.manifest import load_manifest  # noqa: E402
from indvis.evaluation.segmentation import (  # noqa: E402
    LOGIT_EDGES,
    MIN_POOLED_DICE,
    best_region_iou,
    evaluate_pixels,
    logit_histogram,
    predicted_mask,
    region_hit_rates,
    threshold_table,
)
from indvis.vision.loaders import load_classification_sample  # noqa: E402
from indvis.vision.models import build_model  # noqa: E402
from indvis.vision.segmentation_data import restore_to_original  # noqa: E402
from indvis.vision.segmentation_model import UNet  # noqa: E402
from indvis.vision.segmentation_run import original_mask  # noqa: E402
from indvis.vision.transforms import build_transform  # noqa: E402

LOCK = Path("configs/a9_ensemble_evaluation.yaml")
LEDGER = Path("runs/a9/ledger/unet.jsonl")
RECORD = Path("reports/experiments/segmentation/a9/unet-frozen-test.json")
A5_PLAN = Path("configs/a5_evaluation.yaml")
MANIFEST = Path("data/manifests/dataset_manifest.jsonl")
DATA_ROOT = Path("data/raw/KolektorSDD2")
SEGMENTATION_CANVAS = (640, 256)


def classifier_decisions(model, records, ids, threshold, data_root):
    dataset = EvaluationImages(records, ids)
    transform = dataset.transform

    def images():
        for i in range(0, len(ids), 16):
            records_batch = [records[sid] for sid in ids[i:i + 16]]
            yield torch.stack([
                load_classification_sample(data_root, record, CLASSIFIER_CANVAS, transform)[0]
                for record in records_batch
            ])

    model.eval()
    with torch.inference_mode():
        flags = [flag for batch in images() for flag in (model(batch).float().sigmoid() >= threshold).tolist()]
    return dict(zip(ids, flags, strict=True))


def average_logits(models, pixels, image_size):
    return np.mean([restore_to_original(model(pixels[None])[0], image_size) for model in models], axis=0)


def score_frozen(models, records, ids, gate, data_root, threshold, *, n_boot):
    dataset = SimpleNamespace(root=data_root, records=[records[sid] for sid in ids])
    transform = build_transform(SEGMENTATION_CANVAS)
    histograms, defective, region_ious = [], [], []
    absent, false_alarms = [], []
    with torch.inference_mode():
        for i, record in enumerate(dataset.records):
            mask = original_mask(dataset, i)
            if gate[record.sample_id]:
                pixels, _ = load_classification_sample(data_root, record, SEGMENTATION_CANVAS, transform)
                logits = average_logits(models, pixels, (record.width, record.height))
            else:
                logits = np.full(mask.shape, -1000.0, dtype=np.float32)
            histograms.append(logit_histogram(logits, mask))
            predicted = predicted_mask(logits, threshold)
            if record.label:
                defective.append((logits, mask))
                iou = best_region_iou(predicted, mask)
                region_ious.append(iou)
                if iou < 0.1:
                    absent.append(record.sample_id)
            elif predicted.any():
                false_alarms.append(record.sample_id)

    bins = np.stack(histograms)
    result = threshold_table(bins, defective, [threshold])[0] | evaluate_pixels(bins, threshold, n_boot=n_boot)
    if result["dice"] < MIN_POOLED_DICE:
        result["targets_met"] = False
        result["missed_targets"].append(f"pooled Dice {result['dice']:.4f}, target {MIN_POOLED_DICE:.2f}")
    if n_boot:
        rng = np.random.default_rng(42)
        flags = {
            "region_hit_rate_iou_0.1": np.asarray(region_ious) >= 0.1,
            "good_image_false_alarm_rate": np.concatenate((
                np.ones(len(false_alarms), dtype=bool), np.zeros(result["good_images"] - len(false_alarms), dtype=bool),
            )),
        }
        for key, values in flags.items():
            estimates = rng.choice(values, (n_boot, len(values)), replace=True).mean(axis=1)
            result["bootstrap_ci_95"][key] = np.percentile(estimates, [2.5, 97.5]).tolist()
    return result | region_hit_rates(region_ious) | {
        "detector_forwarded_images": sum(gate.values()), "missing_defect_ids": absent, "false_alarm_ids": false_alarms,
    }


def verify_validation(metrics, expected):
    keys = ("images", "defective_images_found", "good_images_with_false_alarm", "targets_met")
    if any(metrics[key] != expected[key] for key in keys) or not math.isclose(metrics["dice"], expected["dice"], abs_tol=0.001):
        raise ValueError("validation replay differs from the agreed ensemble result")


def checkpoint_state(path, *, ema):
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if ema:
        if state["steps"] != 2000 or state["signature"]["seed"] != 43:
            raise ValueError("expected the 2,000-step EMA checkpoint from seed 43")
        return state["ema"]
    return state


def official_preflight(root, lock_path, source):
    if (root / LEDGER).exists() or (root / RECORD).exists():
        raise ValueError("official A9 test has already started")
    if source["git_dirty"] is not False:
        raise ValueError("the official A9 test needs a clean checkout")
    tracked = subprocess.run(["git", "show", f"HEAD:{LOCK.as_posix()}"], cwd=ROOT, check=True, capture_output=True).stdout
    if lock_path.resolve() != (ROOT / LOCK).resolve() or lock_path.read_bytes() != tracked:
        raise ValueError("the reviewed ensemble configuration must be committed")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--artifact-root", type=Path, default=ROOT)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.artifact_root.resolve()
    run_dir = args.run_dir.resolve()
    lock_path = ROOT / LOCK
    source = git_provenance(ROOT)
    started = False
    try:
        if args.split == "test":
            official_preflight(root, lock_path, source)
        plan = yaml.safe_load(lock_path.read_text(encoding="utf-8"))
        threshold = float(plan["pixel_threshold"])
        if threshold not in LOGIT_EDGES or plan["canvas"] != list(SEGMENTATION_CANVAS):
            raise ValueError("the locked canvas or pixel threshold is invalid")
        if [item["seed"] for item in plan["checkpoints"]] != [42, 43, 44]:
            raise ValueError("expected exactly the three frozen ensemble seeds")

        verify_sha256(ROOT / A5_PLAN, plan["a5_config_sha256"])
        a5 = yaml.safe_load((ROOT / A5_PLAN).read_text(encoding="utf-8"))
        classifier_path = root / a5["checkpoint"]
        reference = root / a5["reference_validation"]
        for path, expected in (
            (root / MANIFEST, a5["manifest_sha256"]),
            (classifier_path, a5["checkpoint_sha256"]),
            (reference, a5["reference_validation_sha256"]),
        ):
            verify_sha256(path, expected)
        for item in plan["checkpoints"]:
            verify_sha256(root / item["path"], item["sha256"])
        records = load_manifest(root / MANIFEST)
        val_ids = evaluation_ids(records, "val", a5)
        torch.set_num_threads(2)
        classifier = build_model("resnet18", pretrained=False)
        classifier.load_state_dict(torch.load(classifier_path, map_location="cpu", weights_only=True)["model"], strict=True)
        models = []
        for item in plan["checkpoints"]:
            model = UNet("B2", pretrained=False)
            model.load_state_dict(checkpoint_state(root / item["path"], ema=item["seed"] == 43), strict=True)
            models.append(model.eval())

        val_gate = classifier_decisions(classifier, records, val_ids, a5["threshold"], root / DATA_ROOT)
        with reference.open(newline="", encoding="utf-8") as handle:
            expected_gate = {row["sample_id"]: float(row["score"]) >= a5["threshold"] for row in csv.DictReader(handle)}
        if val_gate != expected_gate:
            raise ValueError("classifier decisions differ from the frozen A5 validation reference")
        metrics = score_frozen(models, records, val_ids, val_gate, root / DATA_ROOT, threshold, n_boot=0)
        verify_validation(metrics, plan["validation"])
        run_dir.mkdir(parents=True, exist_ok=False)
        results = {"source": source | {"plan_sha256": sha256_file(lock_path)}, "val": metrics}

        if args.split == "test":
            test_ids = evaluation_ids(records, "test", a5)
            if set(val_ids) & set(test_ids):
                raise ValueError("validation and test IDs overlap")
            (root / LEDGER).parent.mkdir(parents=True, exist_ok=True)
            write_event(root / LEDGER, "started", results["source"] | {"run_dir": str(run_dir)}, create=True)
            started = True
            test_gate = classifier_decisions(classifier, records, test_ids, a5["threshold"], root / DATA_ROOT)
            results["test"] = score_frozen(models, records, test_ids, test_gate, root / DATA_ROOT, threshold, n_boot=1000)
        serialized = json.dumps(results, allow_nan=False, indent=2) + "\n"
        (run_dir / "metrics.json").write_text(serialized, encoding="utf-8")
        if started:
            (root / RECORD).parent.mkdir(parents=True, exist_ok=True)
            with (root / RECORD).open("x", encoding="utf-8") as handle:
                handle.write(serialized)
            write_event(root / LEDGER, "completed", {"record": str(root / RECORD)})
        print(json.dumps({key: metrics[key] for key in ("dice", "defective_images_found", "good_images_with_false_alarm", "targets_met")}))
        return 0
    except (Exception, KeyboardInterrupt) as error:
        if started:
            write_event(root / LEDGER, "failed", {"error": str(error)})
        print(f"ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
