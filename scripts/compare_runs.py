"""Print a markdown table comparing the archived runs in reports/experiments.

    python scripts/compare_runs.py

Runs of the same experiment with different seeds share one row: mean ± standard deviation.
Records produced by uncommitted code (``git_dirty``) are not official and are left out.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

COLUMNS = {
    "AP": lambda validation: validation["average_precision"],
    "ROC-AUC": lambda validation: validation["roc_auc"],
    "Recall@FPR≤1%": lambda validation: validation["recall_at_fpr_1pct"],
    "Recall@FPR≤5%": lambda validation: validation["recall_at_fpr_5pct"],
    "F1": lambda validation: validation["at_threshold"]["f1"],
}


def build_table(records_dir: Path) -> str:
    groups: dict[str, dict[int, dict]] = {}
    for path in sorted(records_dir.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["source"]["git_dirty"] is not False:
            print(f"skipped {path.name}: produced by uncommitted or unknown code", file=sys.stderr)
            continue
        summary = record["summary"]
        seeds = groups.setdefault(summary["experiment"], {})
        if summary["seed"] in seeds:
            raise ValueError(f"{path.name}: seed {summary['seed']} of {summary['experiment']} is archived twice")
        seeds[summary["seed"]] = summary["validation"]

    lines = ["| experiment | seeds | " + " | ".join(COLUMNS) + " |", "|---" * (len(COLUMNS) + 2) + "|"]
    for experiment, seeds in sorted(groups.items()):
        cells = []
        for read in COLUMNS.values():
            values = [read(validation) for validation in seeds.values()]
            spread = f" ± {statistics.stdev(values):.3f}" if len(values) > 1 else ""
            cells.append(f"{statistics.mean(values):.3f}{spread}")
        lines.append(f"| {experiment} | {len(seeds)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--records", type=Path, default=REPO_ROOT / "reports" / "experiments")
    print(build_table(parser.parse_args().records))
