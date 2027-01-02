"""Summarize validation runs from reports/experiments/segmentation."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=Path("reports/experiments/segmentation"))
    args = parser.parse_args()

    groups = {}
    lines = ["| Model | Seed | Logit | Dice | Found | False alarms | Outcome |", "|---|---:|---:|---:|---:|---:|---|"]
    for path in sorted(args.records.glob("*.json")):
        run = json.loads(path.read_text())
        config, val = run["config"], run["validation"]
        if run["source"]["git_dirty"] is not False or config["smoke"]:
            continue
        model, seed = config["model"], config["seed"]
        group = groups.setdefault(model, {})
        if seed in group:
            raise ValueError(f"duplicate official run for {model} seed {seed}")
        group[seed] = val
        if val["threshold"] is None:
            lines.append(f"| {model} | {seed} | — | — | — | — | {'; '.join(val['missed_targets'])} |")
            continue
        found = f"{val['defective_images_found']}/{val['defective_images']}"
        alarms = f"{val['good_images_with_false_alarm']}/{val['good_images']}"
        reason = "Pass" if val["targets_met"] else "; ".join(val["missed_targets"])
        lines.append(f"| {model} | {seed} | {val['threshold']:.2f} | {val['dice']:.3f} | {found} | {alarms} | {reason} |")

    print("\n".join(lines))
    for model, runs in sorted(groups.items()):
        valid = [row for row in runs.values() if row["threshold"] is not None]
        passed = sum(row["targets_met"] for row in runs.values())
        print(f"\n{model}: {passed}/{len(runs)} runs pass; {len(valid)}/{len(runs)} have a threshold.")
        for key in ("dice", "region_hit_rate_iou_0.1", "good_image_false_alarm_rate"):
            values = [row[key] for row in valid]
            if values:
                spread = f" ± {statistics.stdev(values):.3f}" if len(values) > 1 else ""
                print(f"- {key}: {statistics.mean(values):.3f}{spread}")


if __name__ == "__main__":
    main()
