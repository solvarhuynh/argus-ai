"""Summarize a full A9 validation matrix and draft the test lock for review."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from indvis.vision.segmentation_a9 import select_a9  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    records = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(args.records.glob("*-seed*.json"))
               if not path.stem.endswith("-smoke")]
    choice = select_a9(records)
    args.out.mkdir(parents=True, exist_ok=True)
    lines = [
        "# A9 validation",
        "",
        ("| Variant | Seed | Logit | Dice | Found | False alarms | Pixel recall | Small | Medium | Large | "
         "Train s | Validation sweep s | VRAM MiB |"),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    by_variant = {}
    for record in records:
        c, v = record["config"], record["validation"]
        by_variant.setdefault(c["variant"], []).append(v)
        epochs = record["training"]["history"]
        runtime = (f'{sum(row["train_seconds"] for row in epochs):.1f} | '
                   f'{sum(row["validation_seconds"] for row in epochs):.1f} | {record["peak_cuda_bytes"] / 2**20:.0f}')
        if v["threshold"] is None:
            lines.append(f'| {c["variant"]} | {c["seed"]} | — | — | — | — | — | — | — | — | {runtime} |')
            continue
        sizes = v["by_defect_size"]
        buckets = " | ".join(f'{sizes[k]["found"]}/{sizes[k]["images"]}' for k in ("small", "medium", "large"))
        lines.append(
            f'| {c["variant"]} | {c["seed"]} | {v["threshold"]:.2f} | {v["dice"]:.3f} | '
            f'{v["defective_images_found"]}/{v["defective_images"]} | {v["good_images_with_false_alarm"]}/{v["good_images"]} | '
            f'{v["pixel_recall"]:.1%} | {buckets} | {runtime} |'
        )
    lines.extend(["", f'Selected configuration: `{choice["variant"]}`.'])
    for variant, rows in by_variant.items():
        valid = [row for row in rows if row["threshold"] is not None]
        counts = f'{sum(row["targets_met"] for row in rows)}/{len(rows)} meet the targets'
        wins = choice["paired_wins"][variant]
        means = []
        for metric in ("dice", "region_hit_rate_iou_0.1", "good_image_false_alarm_rate", "pixel_recall"):
            values = [row[metric] for row in valid]
            if values:
                spread = f" ± {statistics.stdev(values):.3f}" if len(values) > 1 else ""
                means.append(f"{metric} {statistics.mean(values):.3f}{spread}")
        lines.append(f'- {variant}: {counts}, {wins}/3 paired wins vs B2, {len(valid)}/3 valid thresholds. {", ".join(means)}.')
    candidate = choice["candidate"]
    if candidate is None:
        lines.append("\nNo checkpoint has an eligible threshold. Keep the test split closed.")
    else:
        audit = yaml.safe_load((ROOT / "configs/a5_evaluation.yaml").read_text(encoding="utf-8"))
        validation = candidate["validation"]
        draft = {
            "config": candidate["config"],
            "training_commit": candidate["source"]["git_commit"],
            "checkpoint_sha256": candidate["training"]["checkpoint_sha256"],
            "threshold": validation["threshold"],
            "manifest_sha256": candidate["data_sha256"]["dataset_manifest.jsonl"],
            "splits": audit["splits"],
            "validation": {key: validation[key] for key in (
                "targets_met", "dice", "defective_images_found", "good_images_with_false_alarm",
            )},
            "review": {"hoang": False, "nghia": False, "accept_negative_validation": False},
        }
        if draft["splits"]["val"]["sha256"] != candidate["data_sha256"]["val.txt"]:
            raise ValueError("validation split differs from the frozen audit")
        (args.out / "a9_evaluation.draft.yaml").write_text(yaml.safe_dump(draft, sort_keys=False), encoding="utf-8")
        if choice["needs_test_decision"]:
            lines.append("\nNo selected seed meets all targets. Hoàng and Nghĩa must decide before opening test.")
    (args.out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
