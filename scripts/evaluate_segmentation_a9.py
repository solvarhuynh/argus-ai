"""Replay frozen A9 validation or consume the one official segmentation test run."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluate_classifier import evaluation_ids, verify_sha256, write_event  # noqa: E402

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
    scores_by_defect_size,
    threshold_table,
)
from indvis.vision.loaders import load_classification_sample  # noqa: E402
from indvis.vision.segmentation_a9 import a9_config  # noqa: E402
from indvis.vision.segmentation_model import UNet  # noqa: E402
from indvis.vision.segmentation_run import model_predictions, original_predictions  # noqa: E402
from indvis.vision.transforms import build_transform  # noqa: E402

PLAN = ROOT / "configs/a9_evaluation.yaml"
DATA = ROOT / "data/raw/KolektorSDD2"
LEDGER = ROOT / "runs/a9/ledger/unet.jsonl"
RECORD = ROOT / "reports/experiments/segmentation/a9/unet-frozen-test.json"
SPLITS = ROOT / "data/splits"
MANIFEST = ROOT / "data/manifests/dataset_manifest.jsonl"


class FrozenImages(Dataset):
    def __init__(self, records, ids, canvas):
        self.root = DATA
        self.records = [records[sample_id] for sample_id in ids]
        self.canvas = canvas
        self.transform = build_transform(canvas)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return load_classification_sample(self.root, self.records[index], self.canvas, self.transform)


def score_frozen(model, data, threshold, device, gallery, *, n_boot=1000):
    loader = DataLoader(data, batch_size=4)
    histograms, defective, hits, alarms = [], [], [], []
    examples = {}
    for index, logits, truth in original_predictions(data, model_predictions(model, loader, device)):
        histograms.append(logit_histogram(logits, truth))
        prediction = predicted_mask(logits, threshold)
        record = data.records[index]
        if record.label:
            defective.append((logits, truth))
            iou = best_region_iou(prediction, truth)
            hits.append(iou)
            case = "found" if iou >= 0.1 else ("missed-small" if truth.sum() < 1500 else "missed")
        else:
            alarms.append(bool(prediction.any()))
            case = "false-alarm" if alarms[-1] else "correct-good"
        if case not in examples:
            examples[case] = record.sample_id
            with Image.open(data.root / record.image_path) as image:
                pixels = np.array(image.convert("RGB"))
            pixels[truth, 0] = 255
            pixels[prediction, 1] = 255
            gallery.mkdir(parents=True, exist_ok=True)
            Image.fromarray(pixels).save(gallery / f"{case}-{record.sample_id}.png")
    bins = np.stack(histograms)
    result = threshold_table(bins, defective, [threshold])[0]
    if result["dice"] < MIN_POOLED_DICE:
        result["missed_targets"].append(f"pooled Dice {result['dice']:.4f}, target {MIN_POOLED_DICE:.2f}")
        result["targets_met"] = False
    result |= evaluate_pixels(bins, threshold, n_boot=n_boot)
    if n_boot:
        rng = np.random.default_rng(42)
        for name, flags in (("region_hit_rate_iou_0.1", np.asarray(hits) >= 0.1), ("good_image_false_alarm_rate", alarms)):
            samples = rng.choice(flags, size=(n_boot, len(flags)), replace=True).mean(axis=1)
            result["bootstrap_ci_95"][name] = np.percentile(samples, [2.5, 97.5]).tolist()
    return result | region_hit_rates(hits) | {"by_defect_size": scores_by_defect_size(defective, threshold), "gallery": examples}


def verify_reviewed_plan(plan, provenance):
    if provenance["git_dirty"] is not False:
        raise ValueError("the official A9 test needs a clean checkout")
    if not plan["review"]["hoang"] or not plan["review"]["nghia"]:
        raise ValueError("the frozen A9 plan needs both reviewers")
    if not plan["validation"]["targets_met"] and not plan["review"].get("accept_negative_validation", False):
        raise ValueError("both reviewers must explicitly approve opening test after validation missed a target")
    tracked = subprocess.run(["git", "show", "HEAD:configs/a9_evaluation.yaml"], cwd=ROOT, capture_output=True, check=True).stdout
    if PLAN.read_bytes() != tracked:
        raise ValueError("the approved A9 plan must be committed")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--plan", type=Path, default=PLAN, help="validation draft or the committed test plan")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    started = False
    try:
        if args.split == "test" and (LEDGER.exists() or RECORD.exists()):
            raise ValueError("official A9 test has already started")
        if args.split == "test" and args.plan.resolve() != PLAN.resolve():
            raise ValueError("official A9 test requires the committed plan")
        plan = yaml.safe_load(args.plan.read_text(encoding="utf-8"))
        provenance = git_provenance(ROOT)
        if args.split == "test":
            verify_reviewed_plan(plan, provenance)
        config = plan["config"]
        if config != a9_config(config["variant"], config["seed"]):
            raise ValueError("invalid frozen A9 config")
        threshold = float(plan["threshold"])
        if threshold not in LOGIT_EDGES or (args.threshold is not None and args.threshold != threshold):
            raise ValueError("threshold differs from the frozen A9 plan or fixed logit grid")
        verify_sha256(args.checkpoint, plan["checkpoint_sha256"])
        verify_sha256(MANIFEST, plan["manifest_sha256"])
        records = load_manifest(MANIFEST)
        val_ids = evaluation_ids(records, "val", plan, split_dir=SPLITS)
        if args.split == "test":
            test_ids = evaluation_ids(records, "test", plan, split_dir=SPLITS)
            if set(val_ids) & set(test_ids):
                raise ValueError("validation and test IDs overlap")

        torch.set_num_threads(2)
        device = torch.device(args.device)
        model = UNet("B2", pretrained=False).to(device)
        model.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location=device), strict=True)
        args.run_dir.mkdir(parents=True, exist_ok=False)
        canvas = tuple(config["canvas"])
        results = {
            "source": provenance | {"plan_sha256": sha256_file(args.plan), "checkpoint_sha256": plan["checkpoint_sha256"]},
            "val": score_frozen(model, FrozenImages(records, val_ids, canvas), threshold, device, args.run_dir / "val-gallery", n_boot=0),
        }
        for key in ("good_images_with_false_alarm", "defective_images_found", "targets_met"):
            if results["val"][key] != plan["validation"][key]:
                raise ValueError(f"frozen validation replay differs: {key}")
        if not math.isclose(results["val"]["dice"], plan["validation"]["dice"], rel_tol=0, abs_tol=0.001):
            raise ValueError("frozen validation replay differs: Dice")

        output = args.run_dir / "metrics.json"
        if args.split == "test":
            LEDGER.parent.mkdir(parents=True, exist_ok=True)
            write_event(LEDGER, "started", results["source"] | {"threshold": threshold, "run_dir": str(args.run_dir)}, create=True)
            started = True
            results["test"] = score_frozen(model, FrozenImages(records, test_ids, canvas), threshold, device, args.run_dir / "test-gallery")
        serialized = json.dumps(results, allow_nan=False, indent=2) + "\n"
        output.write_text(serialized, encoding="utf-8")
        if started:
            RECORD.parent.mkdir(parents=True, exist_ok=True)
            with RECORD.open("x", encoding="utf-8") as stream:
                stream.write(serialized)
            write_event(LEDGER, "completed", {"record": str(RECORD)})
        print(output)
        return 0
    except (Exception, KeyboardInterrupt) as error:
        if started:
            write_event(LEDGER, "failed", {"error": str(error)})
        print(f"ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
