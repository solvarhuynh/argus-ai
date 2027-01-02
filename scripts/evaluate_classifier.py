"""Verify the frozen A5 classifier on validation, or score the official test split once."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from indvis.common import git_provenance, portable_path, resolve_path, sha256_file  # noqa: E402
from indvis.data.manifest import load_manifest, load_split_ids  # noqa: E402
from indvis.evaluation.metrics import evaluate_predictions  # noqa: E402
from indvis.vision.loaders import load_classification_sample  # noqa: E402
from indvis.vision.models import build_model  # noqa: E402
from indvis.vision.train import _write_predictions, predict  # noqa: E402
from indvis.vision.transforms import build_transform  # noqa: E402

PLAN = REPO_ROOT / "configs/a5_evaluation.yaml"
MANIFEST = REPO_ROOT / "data/manifests/dataset_manifest.jsonl"
SPLITS = REPO_ROOT / "data/splits"
DATA_ROOT = REPO_ROOT / "data/raw/KolektorSDD2"
LEDGER = REPO_ROOT / "runs/a5/ledger/resnet18.jsonl"
# Committed with the result, so other clones refuse a second test run too; the ledger is local only.
RECORD = REPO_ROOT / "reports/experiments/a5/resnet18-frozen.json"
MODEL_FAMILY = "resnet18"
CANVAS = (448, 160)


class EvaluationImages(Dataset):
    """Read a previously validated selection of evaluation IDs."""

    def __init__(self, records, ids):
        self.records = records
        self.ids = ids
        self.transform = build_transform(CANVAS)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        return load_classification_sample(DATA_ROOT, self.records[self.ids[index]], CANVAS, self.transform)


def verify_sha256(path: Path, expected: str) -> None:
    if sha256_file(path) != expected:
        raise ValueError(f"{path}: SHA-256 differs from the frozen A5 plan")


def evaluation_ids(records, split: str, plan: dict, *, split_dir: Path | None = None) -> list[str]:
    split_dir = SPLITS if split_dir is None else split_dir
    expected = plan["splits"][split]
    verify_sha256(split_dir / f"{split}.txt", expected["sha256"])
    ids = load_split_ids(split_dir, split)
    official_split = "test" if split == "test" else "train"
    if len(ids) != expected["images"] or len(ids) != len(set(ids)):
        raise ValueError(f"{split}: unexpected sample count or duplicate IDs")
    if any(sample_id not in records or records[sample_id].split != official_split for sample_id in ids):
        raise ValueError(f"{split}: IDs do not match the official partition")
    if sum(records[sample_id].label for sample_id in ids) != expected["defective"]:
        raise ValueError(f"{split}: unexpected number of defective samples")
    return ids


def write_event(ledger: Path, status: str, details: dict, *, create: bool = False) -> None:
    event = {"time": datetime.now(UTC).isoformat(), "status": status, **details}
    try:
        with ledger.open("x" if create else "a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as exc:
        raise ValueError(f"official test already started for {MODEL_FAMILY}. See {ledger}") from exc


def score_split(model, records, ids: list[str], threshold: float, split: str, run_dir: Path) -> dict:
    loader = DataLoader(EvaluationImages(records, ids), batch_size=16, shuffle=False, num_workers=0)
    prediction = predict(model, loader, nn.BCEWithLogitsLoss(), torch.device("cpu"), amp=False)
    _write_predictions(ids, prediction["labels"], prediction["scores"], threshold, run_dir / f"predictions_{split}.csv")
    return evaluate_predictions(
        prediction["scores"], prediction["labels"], threshold_policy="fixed", fixed_threshold=threshold,
    )


def verify_validation_decisions(run_dir: Path, plan: dict) -> None:
    reference = resolve_path(plan["reference_validation"])
    verify_sha256(reference, plan["reference_validation_sha256"])
    threshold = plan["threshold"]
    with reference.open(encoding="utf-8", newline="") as handle:
        expected = [(row["sample_id"], int(row["label"]), float(row["score"]) >= threshold) for row in csv.DictReader(handle)]
    with (run_dir / "predictions_val.csv").open(encoding="utf-8", newline="") as handle:
        actual = [(row["sample_id"], int(row["label"]), bool(int(row["predicted"]))) for row in csv.DictReader(handle)]
    if actual != expected:
        raise ValueError("validation decisions differ from the frozen A14 reference")


def write_report(run_dir: Path, results: dict, threshold: float) -> None:
    lines = [
        "# A5 — Frozen classifier evaluation", "",
        f"FAIL when sigmoid score ≥ `{threshold}`. Operating-point metrics use this frozen threshold.", "",
        "Recall at fixed FPR measures ranking on each split independently.", "",
        "| Metric | Validation | Official test |", "|---|---:|---:|",
    ]
    for key, label, at_threshold in (
        ("average_precision", "Average precision", False),
        ("roc_auc", "ROC-AUC", False),
        ("recall_at_fpr_1pct", "Recall at FPR ≤ 1%", False),
        ("recall_at_fpr_5pct", "Recall at FPR ≤ 5%", False),
        ("f1", "F1 at frozen threshold", True),
        ("recall", "Recall at frozen threshold", True),
        ("false_reject_rate", "FPR at frozen threshold", True),
        ("tp", "True positives", True),
        ("fp", "False positives", True),
        ("tn", "True negatives", True),
        ("fn", "False negatives", True),
    ):
        values = []
        for split in ("val", "test"):
            if split not in results:
                values.append("—")
                continue
            metrics = results[split]
            value = metrics["at_threshold"][key] if at_threshold else metrics[key]
            ci_key = "specificity" if key == "false_reject_rate" else key
            ci = metrics["bootstrap_ci_95"].get(ci_key)
            if ci and key == "false_reject_rate":
                ci = [1 - ci[1], 1 - ci[0]]
            formatted = str(int(value)) if key in {"tp", "fp", "tn", "fn"} else f"{value:.3f}"
            values.append(f"{formatted} [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else formatted)
        lines.append(f"| {label} | {' | '.join(values)} |")
    lines.extend([
        "", "Intervals are 95% bootstrap confidence intervals.",
        "Filter the prediction CSV for label=1 and predicted=0 to review missed defects.",
    ])
    if "test" in results:
        metrics = results["test"]
        lines.extend([
            "", "## Test targets", "",
            f"- F1 ≥ 0.95: {'met' if metrics['at_threshold']['f1'] >= 0.95 else 'below target'}.",
            f"- Recall at FPR ≤ 5% ≥ 0.95: {'met' if metrics['recall_at_fpr_5pct'] >= 0.95 else 'below target'}.",
        ])
    (run_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--checkpoint", type=Path, help="path to the frozen checkpoint")
    parser.add_argument("--threshold", type=float, help="expected frozen threshold")
    parser.add_argument("--run-dir", type=Path, required=True, help="new output directory")
    args = parser.parse_args(argv)
    split = args.split
    started = False
    run_dir = resolve_path(args.run_dir)
    if split == "test":
        for evidence in (LEDGER, RECORD):
            if evidence.exists():
                print(f"ERROR: official test already started for {MODEL_FAMILY}. See {evidence}", file=sys.stderr)
                return 2
    try:
        plan = yaml.safe_load(PLAN.read_text(encoding="utf-8"))
        threshold = plan["threshold"]
        if args.threshold is not None and args.threshold != threshold:
            raise ValueError("threshold differs from the frozen A5 plan")
        checkpoint_path = resolve_path(args.checkpoint or plan["checkpoint"])
        verify_sha256(checkpoint_path, plan["checkpoint_sha256"])
        verify_sha256(MANIFEST, plan["manifest_sha256"])
        records = load_manifest(MANIFEST)
        val_ids = evaluation_ids(records, "val", plan)
        if split == "test":
            test_ids = evaluation_ids(records, "test", plan)
            if set(val_ids) & set(test_ids):
                raise ValueError("validation and test IDs overlap")

        torch.set_num_threads(4)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model = build_model(MODEL_FAMILY, pretrained=False)
        model.load_state_dict(checkpoint["model"], strict=True)
        run_dir.mkdir(parents=True, exist_ok=False)
        details = {
            "model_family": MODEL_FAMILY, "checkpoint": portable_path(checkpoint_path),
            "checkpoint_sha256": plan["checkpoint_sha256"], "threshold": threshold,
            "plan_sha256": sha256_file(PLAN), "run_dir": portable_path(run_dir),
            "manifest_sha256": plan["manifest_sha256"],
            "split_files_sha256": {name: plan["splits"][name]["sha256"] for name in ("val", split)},
            "device": "cpu", "amp": False, "torch": torch.__version__, **git_provenance(),
        }
        results = {"val": score_split(model, records, val_ids, threshold, "val", run_dir)}
        verify_validation_decisions(run_dir, plan)
        if split == "test":
            LEDGER.parent.mkdir(parents=True, exist_ok=True)
            write_event(LEDGER, "started", details, create=True)
            started = True
            results["test"] = score_split(model, records, test_ids, threshold, "test", run_dir)

        (run_dir / "metrics.json").write_text(
            json.dumps({"source": details, **results}, indent=2) + "\n", encoding="utf-8",
        )
        write_report(run_dir, results, threshold)
        if started:
            write_event(LEDGER, "completed", {"run_dir": details["run_dir"]})
    except (Exception, KeyboardInterrupt) as exc:
        if started:
            write_event(LEDGER, "failed", {"run_dir": portable_path(run_dir), "error": str(exc)})
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"A5 {split}: {run_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
